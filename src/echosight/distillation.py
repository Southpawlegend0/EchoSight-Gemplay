"""EchoSight -> Gemini distillation pipeline core for Gemma 4 12B SFT training data.

Implements the 3-stage resumable workflow from ``echosight_distillation_spec.md``:
  1. prepare_session(session_dir, work_dir, ...)
  2. submit_batch(work_dir, ...)
  3. collect_batch(work_dir, ...)

Both the standalone CLI (``echosight_pipeline.py``) and the Control Hub's
``3. Distill`` tab share this module so behavior stays 100% consistent.
"""

from __future__ import annotations

import argparse
import base64
import datetime as dt
import importlib.util
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from pydantic import BaseModel, Field, ValidationError, field_validator, model_validator

from echosight.config import (
    find_ffmpeg,
    is_non_game_fg_window,
    jpeg_encode_params,
    redact_url,
    validate_endpoint_url,
)

# ---------------------------------------------------------------------------
# Constants & Key Classifications (aligned with echosight.win32_input)
# ---------------------------------------------------------------------------

DEFAULT_MODEL = "gemini-3.8-flash"
DEFAULT_LOCAL_BASE_URL = "http://127.0.0.1:8080/v1"
DEFAULT_LOCAL_MODEL = "gemma-4-12b-unified"
DEFAULT_LOCAL_BATCH_SIZE = 2
DEFAULT_VIDEO_FPS = 5.0  # Strict causal frame alignment (5.0 Hz matches capture; 1.0 available for low-cost drafts)
DEFAULT_MUX_WORKERS = max(1, min(6, (os.cpu_count() or 4) // 2))
DEFAULT_UPLOAD_WORKERS = 4
_FFMPEG_PRESET = "veryfast"
_FFMPEG_THREADS_PER_WORKER = max(2, (os.cpu_count() or 4) // max(1, DEFAULT_MUX_WORKERS))
UPLOAD_MAX_AGE_HOURS = 40.0  # Gemini Files API TTL is ~48h; re-upload before expiry
CHUNK_DURATION_SECONDS = 60  # 60 s = 300 frames at 5 Hz (keeps 5.0 fps token cost bounded)
MAX_TARGETS_PER_CHUNK = 36
IDLE_CHUNK_SKIP_THRESHOLD = 0.95  # Skip >95% idle AFK chunks
DEFAULT_MAX_IDLE_RATIO = 0.08  # Keep pure zero-input windows at ~5-10% (target 8%)
MAX_IDLE_TARGETS_PER_CHUNK = 3
HIGH_RES_MIN_UI_EVENTS = 4  # Minimum click/UI windows (when UI keys present) before upgrading to HIGH
HIGH_RES_MIN_CLICK_ONLY_EVENTS = 8  # Pure LMB/RMB click chunks with 0 UI keys need >=8 clicks (or >=5%)
HIGH_RES_MIN_UI_RATIO = 0.05  # Or >=5% of valid windows with click/UI activity
PAN_DX_THRESHOLD = 150
PAN_DY_THRESHOLD = 100
DEFAULT_POLL_INTERVAL_S = 30
TARGET_TEACHER_WIDTH = 1920
TARGET_TEACHER_HEIGHT = 1080
TARGET_STUDENT_WIDTH = 1280
TARGET_STUDENT_HEIGHT = 720
GEMMA4_THOUGHT_START = "<|channel>thought\n"
GEMMA4_THOUGHT_END = "\n<channel|>"
BATCH_SUCCESS_STATES = frozenset(
    {
        "JOB_STATE_SUCCEEDED",
        "JOB_STATE_PARTIALLY_SUCCEEDED",
    }
)
BATCH_TERMINAL_STATES = frozenset(
    {
        "JOB_STATE_SUCCEEDED",
        "JOB_STATE_PARTIALLY_SUCCEEDED",
        "JOB_STATE_FAILED",
        "JOB_STATE_CANCELLED",
        "JOB_STATE_EXPIRED",
    }
)

MOUSE_CLICK_KEYS = frozenset({"LMB", "RMB", "MMB", "X1", "X2"})
# Exclude MMB (zoom/camera/ping) and X1/X2 (side/PTT) from UI HIGH-res routing so FPS zoom doesn't spike cost.
UI_HIGH_RES_CLICK_KEYS = frozenset({"LMB", "RMB"})
MENU_UI_KEYS = frozenset(
    {
        "Tab",
        "Esc",
        "Enter",
        "Backspace",
        "B",
        "I",
        "M",
        "J",
        "K",
        "O",
        "P",
        "N",
        "F1",
        "F2",
        "F3",
        "F4",
        "F5",
        "F6",
        "F7",
        "F8",
    }
)
INTERACT_KEYS = frozenset(
    {"E", "F", "Q", "R", "T", "G", "C", "V", "X", "Z", "1", "2", "3", "4", "5", "6", "7", "8", "9", "0"}
)
UI_SESSION_TAGS = frozenset({"menu_ui", "building", "crafting", "inventory", "ui"})

# Canonical event_type taxonomy (from Teacher_systemprompt.md) for downstream Gemma 4 training
EVENT_TYPE_GROUPS: dict[str, tuple[str, ...]] = {
    "movement": (
        "movement_std",
        "movement_parkour",
        "movement_ladder",
        "movement_wallrun",
        "movement_glide",
        "movement_grapple",
        "movement_vault",
        "movement_drive",
    ),
    "combat": (
        "combat_detect",
        "combat_engage",
        "combat_reload",
        "combat_cover",
        "combat_evade",
        "combat_heal",
        "stealth_hide",
    ),
    "world": (
        "world_interact",
        "world_loot",
        "world_craft",
        "world_build",
        "world_manage",
        "puzzle_solve",
        "audio_react",
    ),
    "state": (
        "state_hazard",
        "state_recover",
        "state_death",
        "state_menu",
        "none",
    ),
}
EVENT_TYPE_TAGS: tuple[str, ...] = tuple(
    tag for group_tags in EVENT_TYPE_GROUPS.values() for tag in group_tags
)
EVENT_TYPE_SET: frozenset[str] = frozenset(EVENT_TYPE_TAGS)
EVENT_TYPE_TO_CATEGORY: dict[str, str] = {
    tag: category
    for category, group_tags in EVENT_TYPE_GROUPS.items()
    for tag in group_tags
}

# Canonical screen/UI modes (enum-enforced across Gemini Batch and local OpenAI-compatible teachers)
UI_MODE_TAGS: tuple[str, ...] = (
    "gameplay",
    "build_mode",
    "inventory",
    "crafting",
    "menu",
    "dialogue",
    "map",
    "radial_wheel",
    "loading",
    "cutscene",
)
UI_MODE_SET: frozenset[str] = frozenset(UI_MODE_TAGS)

ProgressCallback = Callable[[str], None]

# ---------------------------------------------------------------------------
# Pydantic Schemas (Teacher Response Validation)
# ---------------------------------------------------------------------------


class TargetAnnotation(BaseModel):
    """Single teacher annotation returned by Gemini or a local teacher for one target window."""

    window_idx: int = Field(description="Exact integer window_idx from the requested target list.")
    ui_mode: str = Field(
        description=(
            "Canonical screen mode tag: gameplay, build_mode, inventory, crafting, menu, "
            "dialogue, map, radial_wheel, loading, or cutscene."
        )
    )
    event_type: str = Field(
        description=(
            "Canonical event_type tag from the 27-tag taxonomy "
            "(movement_*, combat_*, stealth_hide, world_*, puzzle_solve, audio_react, state_*, or none)."
        )
    )
    threat_level: str = Field(
        default="T?",
        description=(
            "Canonical threat level: T0 (safe/calm), T1 (alert/possible threat), T2 (recent threat), "
            "T3 (active combat), T4 (actively taking damage / imminent lethal danger), or T? (ambiguous)."
        ),
    )
    audio_cue: bool = Field(
        default=False,
        description=(
            "True if a gameplay-relevant sound (footsteps, growl, gunfire, reload, hit confirm, UI chime) "
            "at or before frame_t informed the thought."
        ),
    )
    needs_thought: bool = Field(
        default=True,
        description=(
            "True for decision, combat (non-T4), UI, building, audio, hazard, or transition windows needing "
            "reasoning; False for routine reflex/steady-state movement, idle, or ANY T4 (taking damage) window."
        ),
    )
    thought: str = Field(
        description=(
            "1-2 short first-person agent sentences (<=35 words, Observation -> Intent) grounded strictly "
            "in visuals/audio at or before frame_t, with no meta/captioner phrasing."
        )
    )

    @field_validator("ui_mode", "event_type")
    @classmethod
    def _reject_blank(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("Field must not be empty or whitespace-only.")
        return v

    @model_validator(mode="after")
    def _validate_thought_and_t4_lockout(self) -> TargetAnnotation:
        if self.threat_level == "T4":
            self.needs_thought = False
        cleaned = (self.thought or "").strip()
        if self.needs_thought and not cleaned:
            raise ValueError("Field 'thought' must not be empty or whitespace-only when needs_thought is True.")
        self.thought = cleaned
        return self

    @field_validator("ui_mode")
    @classmethod
    def _validate_ui_mode(cls, v: str) -> str:
        normalized = v.strip().lower()
        if normalized not in UI_MODE_SET:
            raise ValueError(
                f"Invalid ui_mode {v!r}; must be one of the {len(UI_MODE_TAGS)} canonical modes: "
                f"{', '.join(UI_MODE_TAGS)}"
            )
        return normalized

    @field_validator("event_type")
    @classmethod
    def _validate_event_type(cls, v: str) -> str:
        normalized = v.strip().lower()
        if normalized not in EVENT_TYPE_SET:
            raise ValueError(
                f"Invalid event_type {v!r}; must be one of the {len(EVENT_TYPE_TAGS)} canonical tags: "
                f"{', '.join(EVENT_TYPE_TAGS)}"
            )
        return normalized


    @field_validator("threat_level")
    @classmethod
    def _validate_threat_level(cls, v: str) -> str:
        normalized = (v or "T?").strip().upper()
        if normalized not in ("T0", "T1", "T2", "T3", "T4", "T?"):
            raise ValueError(f"Invalid threat_level {v!r}; must be one of T0, T1, T2, T3, T4, T?")
        return normalized


class ChunkAnnotationResponse(BaseModel):
    """Top-level flat structured JSON returned per chunk."""

    chunk_id: str = Field(description="Exact chunk_id echoed from the request.")
    annotations: list[TargetAnnotation] = Field(
        description="One annotation per requested target window_idx in this chunk."
    )


RESPONSE_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "chunk_id": {"type": "string"},
        "annotations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "window_idx": {"type": "integer"},
                    "ui_mode": {"type": "string", "enum": list(UI_MODE_TAGS)},
                    "event_type": {"type": "string", "enum": list(EVENT_TYPE_TAGS)},
                    "threat_level": {"type": "string", "enum": ["T0", "T1", "T2", "T3", "T4", "T?"]},
                    "audio_cue": {"type": "boolean"},
                    "needs_thought": {"type": "boolean"},
                    "thought": {"type": "string"},
                },
                "required": [
                    "window_idx",
                    "ui_mode",
                    "event_type",
                    "threat_level",
                    "audio_cue",
                    "needs_thought",
                    "thought",
                ],
                "additionalProperties": False,
            },
        },
    },
    "required": ["chunk_id", "annotations"],
    "additionalProperties": False,
}

# ---------------------------------------------------------------------------
# Data Structures & Utility Helpers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TickRecord:
    """Normalized record for one 200 ms observation window from ticks.jsonl."""

    window_idx: int
    t_start: float
    t_end: float
    frame_t: float
    frame_rel: str
    audio_sample_start: int
    audio_sample_end: int
    action_token: str
    subticks: list[dict[str, Any]]
    dxgi_frame_ts: float | None
    stale_dxgi: bool
    total_dx: int
    total_dy: int
    total_dz: int
    active_keys: frozenset[str]
    is_idle: bool
    has_click: bool
    has_ui_key: bool
    has_interact_key: bool


def _emit(msg: str, on_progress: ProgressCallback | None = None, *, is_error: bool = False) -> None:
    if on_progress is not None:
        on_progress(msg)
    elif is_error:
        print(msg, file=sys.stderr)
    else:
        print(msg)


def _check_cancelled(cancel_event: threading.Event | None) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise InterruptedError("Operation cancelled by user.")


def _sleep_interruptible(seconds: float, cancel_event: threading.Event | None) -> None:
    if cancel_event is None:
        time.sleep(seconds)
        return
    if cancel_event.wait(timeout=seconds):
        raise InterruptedError("Operation cancelled by user.")


def _utc_now_iso() -> str:
    return dt.datetime.now(dt.UTC).isoformat()


def _replace_with_retry(src: Path, dst: Path, *, retries: int = 5, delay_s: float = 0.05) -> None:
    """Atomically replace dst with src, retrying transient Windows PermissionError locks."""
    for attempt in range(retries):
        try:
            src.replace(dst)
            return
        except PermissionError:
            if attempt + 1 >= retries:
                raise
            time.sleep(delay_s * (attempt + 1))


def format_gemma4_thought_assistant(thought: str, action_token: str) -> str:
    """Format an assistant reasoning + action turn using native Gemma 4 channel tags."""
    clean = thought.strip()
    if not clean:
        return f"{GEMMA4_THOUGHT_START}<channel|>{action_token}"
    return f"{GEMMA4_THOUGHT_START}{clean}{GEMMA4_THOUGHT_END}{action_token}"


def _ensure_contained(path: Path, base_dir: Path, *, label: str = "path", strict_child: bool = True) -> Path:
    """Resolve *path* and verify it remains strictly inside *base_dir* (prevents traversal, M-3)."""
    base_resolved = base_dir.resolve()
    target_resolved = path.resolve()
    if not target_resolved.is_relative_to(base_resolved) or (strict_child and target_resolved == base_resolved):
        raise ValueError(f"Refusing {label} outside {base_resolved}: {path}")
    return target_resolved


def _probe_jpeg_dimensions(jpeg_path: Path) -> tuple[int, int] | None:
    """Read (width, height) from a JPEG SOF marker without importing OpenCV/Pillow."""
    try:
        data = jpeg_path.read_bytes()
    except OSError:
        return None
    if len(data) < 4 or data[0:2] != b"\xff\xd8":
        return None
    idx = 2
    n = len(data)
    while idx + 4 <= n:
        if data[idx] != 0xFF:
            idx += 1
            continue
        while idx < n and data[idx] == 0xFF:
            idx += 1
        if idx >= n:
            break
        marker = data[idx]
        idx += 1
        if marker in (0xD8, 0xD9, 0x01) or (0xD0 <= marker <= 0xD7):
            continue
        if idx + 2 > n:
            break
        seg_len = int.from_bytes(data[idx : idx + 2], "big")
        if seg_len < 2 or idx + seg_len > n:
            break
        if marker in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
            if seg_len >= 7:
                height = int.from_bytes(data[idx + 3 : idx + 5], "big")
                width = int.from_bytes(data[idx + 5 : idx + 7], "big")
                if width > 0 and height > 0:
                    return width, height
            break
        idx += seg_len
    return None


_URL_IN_TEXT_RE = re.compile(r"https?://[^\s'\"<>)]+")
_BEARER_IN_TEXT_RE = re.compile(r"(?i)\bBearer\s+[^\s'\"]+")
_QUERY_SECRET_RE = re.compile(r"(?i)([?&](?:api_?key|key|token|access_token|secret)=)[^&\s'\"]+")


def _sanitize_error_text(exc: BaseException | str, *, secret: str | None = None) -> str:
    """Redact credentials, Bearer tokens, and query-bearing URLs from exception/error strings (F-02)."""
    text = str(exc)
    if secret:
        cleaned_secret = secret.strip()
        if len(cleaned_secret) >= 4:
            text = text.replace(cleaned_secret, "[REDACTED]")
    text = _BEARER_IN_TEXT_RE.sub("Bearer [REDACTED]", text)
    text = _QUERY_SECRET_RE.sub(r"\1[REDACTED]", text)
    text = _URL_IN_TEXT_RE.sub(lambda m: redact_url(m.group(0)), text)
    return text


def _collect_manifest_game_tokens(manifest: dict[str, Any]) -> list[str]:
    """Collect game name, slug, and session folder tokens from a manifest for Safety Guard checks (F-03)."""
    tokens: list[str] = []
    for key in ("game", "game_slug"):
        if manifest.get(key):
            tokens.append(str(manifest[key]))
    if manifest.get("session_dir"):
        tokens.append(Path(str(manifest["session_dir"])).name)
    for s_entry in manifest.get("sessions", []):
        if isinstance(s_entry, dict):
            for key in ("game", "game_slug"):
                if s_entry.get(key):
                    tokens.append(str(s_entry[key]))
            if s_entry.get("session_dir"):
                tokens.append(Path(str(s_entry["session_dir"])).name)
    for c_entry in manifest.get("chunks", []):
        if isinstance(c_entry, dict):
            for key in ("game", "game_slug"):
                if c_entry.get(key):
                    tokens.append(str(c_entry[key]))
            if c_entry.get("session_dir"):
                tokens.append(Path(str(c_entry["session_dir"])).name)
    return tokens


def _enforce_upload_safety_gate(games: Sequence[str]) -> None:
    """Block cloud uploads for protected/online games or while anti-cheat activity is running (H-11)."""
    from echosight.config import ConfigStore
    from echosight.safety_guard import check_game_name_safety, scan_for_protected_activity

    custom_bl: list[str] = []
    ignored: list[str] = []
    try:
        cfg = ConfigStore().load()
        custom_bl = list(cfg.online_safety_custom_blocklist)
        ignored = list(cfg.online_safety_ignored_entries)
    except Exception:
        pass

    for game_name in games:
        reason = check_game_name_safety(str(game_name or ""), custom_blocklist=custom_bl, ignored_entries=ignored)
        if reason:
            raise RuntimeError(f"Safety Guard blocked cloud upload for game {game_name!r}: {reason.detail}")

    hits = scan_for_protected_activity(custom_blocklist=custom_bl, ignored_entries=ignored)
    if hits:
        first = hits[0]
        raise RuntimeError(
            f"Safety Guard blocked cloud upload: protected activity detected ({first.kind}: {first.detail}). "
            "Close protected/online titles before uploading."
        )


def _session_fingerprint(session_dir: Path) -> dict[str, Any]:
    """Build a lightweight fingerprint for a raw session's ticks.jsonl + meta.json to prevent stale work-dir reuse."""
    resolved = session_dir.resolve()
    ticks_path = resolved / "ticks.jsonl"
    meta_path = resolved / "meta.json"
    t_stat = ticks_path.stat() if ticks_path.exists() else None
    m_stat = meta_path.stat() if meta_path.exists() else None
    return {
        "session_dir": str(resolved),
        "ticks_size": int(t_stat.st_size) if t_stat is not None else -1,
        "ticks_mtime_ns": int(t_stat.st_mtime_ns) if t_stat is not None else -1,
        "meta_size": int(m_stat.st_size) if m_stat is not None else -1,
        "meta_mtime_ns": int(m_stat.st_mtime_ns) if m_stat is not None else -1,
    }


def _is_upload_fresh(file_rec: dict[str, Any] | None, *, max_age_hours: float = UPLOAD_MAX_AGE_HOURS) -> bool:
    """Return True if a cached Files API upload record has a URI and is within the safe TTL window."""
    if not isinstance(file_rec, dict) or not file_rec.get("uri"):
        return False
    uploaded_str = file_rec.get("uploaded_utc")
    if not isinstance(uploaded_str, str) or not uploaded_str.strip():
        return False
    try:
        uploaded_dt = dt.datetime.fromisoformat(uploaded_str)
        if uploaded_dt.tzinfo is None:
            uploaded_dt = uploaded_dt.replace(tzinfo=dt.UTC)
        age_hours = (dt.datetime.now(dt.UTC) - uploaded_dt).total_seconds() / 3600.0
        return 0.0 <= age_hours <= max_age_hours
    except ValueError:
        return False


def _write_json_atomic(path: Path, data: Any) -> None:
    """Atomically write JSON to disk using a sibling temp file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2, ensure_ascii=False)
            fh.write("\n")
        _replace_with_retry(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _write_text_atomic(path: Path, text: str) -> None:
    """Atomically write UTF-8 text to disk using a sibling temp file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
        _replace_with_retry(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _load_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _format_mmss(seconds: float) -> str:
    s = max(0.0, float(seconds))
    mins = int(s // 60)
    rem = s - (mins * 60)
    return f"{mins:02d}:{rem:04.1f}"


def _sanitize_filename(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("_") or "item"


def check_environment_status(configured_api_key: str = "") -> dict[str, Any]:
    """Probe local tool & credential readiness for the Distill UI and diagnostics."""
    ffmpeg_path = find_ffmpeg()
    has_genai = importlib.util.find_spec("google.genai") is not None
    has_pydantic = importlib.util.find_spec("pydantic") is not None
    has_cv2 = importlib.util.find_spec("cv2") is not None
    env_key = os.environ.get("GEMINI_API_KEY", "").strip()
    saved_key = configured_api_key.strip()

    if env_key:
        api_key_source = "ENV"
    elif saved_key:
        api_key_source = "SAVED"
    else:
        api_key_source = "MISSING"

    return {
        "ffmpeg_ok": ffmpeg_path is not None,
        "ffmpeg_path": ffmpeg_path or "",
        "genai_ok": has_genai,
        "pydantic_ok": has_pydantic,
        "cv2_ok": has_cv2,
        "api_key_ok": api_key_source != "MISSING",
        "api_key_source": api_key_source,
    }


def load_work_dir_summary(work_dir: Path) -> dict[str, Any]:
    """Inspect an existing distillation work directory for UI status display."""
    work_dir = Path(work_dir)
    manifest = _load_json(work_dir / "chunks_manifest.json")
    state = _load_json(work_dir / "batch_state.json")
    retry_path = work_dir / "retry_chunks.txt"
    train_path = work_dir / "train_gemma4.jsonl"

    retry_chunks: list[str] = []
    if retry_path.exists():
        retry_chunks = [ln.strip() for ln in retry_path.read_text(encoding="utf-8").splitlines() if ln.strip()]

    exported_rows = 0
    if train_path.exists():
        with train_path.open("r", encoding="utf-8") as fh:
            exported_rows = sum(1 for ln in fh if ln.strip())

    frames_720p_dir = work_dir / "frames_720p"
    frames_720p_count = sum(1 for _ in frames_720p_dir.glob("*.jpg")) if frames_720p_dir.exists() else 0

    return {
        "exists": work_dir.exists(),
        "manifest": manifest if isinstance(manifest, dict) else None,
        "state": state if isinstance(state, dict) else None,
        "retry_chunks": retry_chunks,
        "exported_rows": exported_rows,
        "frames_720p_count": frames_720p_count,
    }


def _parse_action_token_fallback(token: str) -> tuple[int, int, int, frozenset[str]]:
    """Lightweight parser for Lumine action tokens when subticks are empty/absent."""
    text = token.strip()
    start_tag = "<|action_start|>"
    end_tag = "<|action_end|>"
    if start_tag in text:
        text = text[text.find(start_tag) + len(start_tag) :]
    if end_tag in text:
        text = text[: text.find(end_tag)]
    parts = [p.strip() for p in text.split(";")]
    dx = dy = dz = 0
    if parts and parts[0]:
        nums = parts[0].split()
        if len(nums) == 3:
            try:
                dx, dy, dz = int(nums[0]), int(nums[1]), int(nums[2])
            except ValueError:
                pass
    keys: set[str] = set()
    for seg in parts[1:]:
        if seg and seg != "None":
            keys.update(seg.split())
    return dx, dy, dz, frozenset(keys)


def load_session_meta(session_dir: Path) -> dict[str, Any]:
    """Load meta.json from an EchoSight session directory with sensible defaults."""
    meta_path = session_dir / "meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"Missing meta.json in session directory: {session_dir}")
    meta = _load_json(meta_path)
    if not isinstance(meta, dict):
        raise ValueError(f"Expected JSON object in {meta_path}")
    return meta


def load_ticks(session_dir: Path) -> list[TickRecord]:
    """Parse ticks.jsonl sequentially and flag stale DXGI frames automatically."""
    ticks_path = session_dir / "ticks.jsonl"
    if not ticks_path.exists():
        raise FileNotFoundError(f"Missing ticks.jsonl in session directory: {session_dir}")

    records: list[TickRecord] = []
    prev_dxgi_ts: float | None = None

    with ticks_path.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Malformed JSON in {ticks_path}:{line_no}: {exc}") from exc

            if not isinstance(row, dict) or "window_idx" not in row:
                continue

            raw_ts = row.get("dxgi_frame_ts")
            dxgi_ts = float(raw_ts) if raw_ts is not None else None
            stale_dxgi = dxgi_ts is not None and prev_dxgi_ts is not None and dxgi_ts == prev_dxgi_ts
            if dxgi_ts is not None:
                prev_dxgi_ts = dxgi_ts

            t_start = float(row.get("t_start", 0.0))
            t_end = float(row.get("t_end", t_start + 0.2))
            raw_frame_t = row.get("frame_t")
            frame_t = float(raw_frame_t) if raw_frame_t is not None else round(max(0.0, t_start - 0.1), 6)

            raw_frame_rel = row.get("frame_rel")
            if isinstance(raw_frame_rel, str) and raw_frame_rel.strip():
                frame_rel = raw_frame_rel.strip().replace("\\", "/")
            else:
                # Recorder writes frame_rel=null before first frame or on JPEG queue drop.
                frame_rel = ""
                stale_dxgi = True

            # C-2: Redact alt-tabbed non-game windows (browsers, password managers, Hub) so they
            # never get muxed into MP4s or uploaded to Gemini!
            if is_non_game_fg_window(row.get("fg_window")):
                frame_rel = ""
                stale_dxgi = True

            subticks = row.get("subticks")
            if not isinstance(subticks, list):
                subticks = []

            action_token = str(row.get("action_token") or "")
            if subticks:
                total_dx = sum(int(st.get("dx", 0)) for st in subticks)
                total_dy = sum(int(st.get("dy", 0)) for st in subticks)
                total_dz = sum(int(st.get("dz", 0)) for st in subticks)
                active_keys: set[str] = set()
                for st in subticks:
                    for key in st.get("keys", []):
                        if key and str(key) != "None":
                            active_keys.add(str(key))
                key_set = frozenset(active_keys)
            else:
                total_dx, total_dy, total_dz, key_set = _parse_action_token_fallback(action_token)

            is_idle = total_dx == 0 and total_dy == 0 and total_dz == 0 and len(key_set) == 0
            has_click = bool(key_set & MOUSE_CLICK_KEYS)
            has_ui_key = bool(key_set & MENU_UI_KEYS)
            has_interact_key = bool(key_set & INTERACT_KEYS)

            records.append(
                TickRecord(
                    window_idx=int(row["window_idx"]),
                    t_start=t_start,
                    t_end=t_end,
                    frame_t=frame_t,
                    frame_rel=frame_rel,
                    audio_sample_start=int(row.get("audio_sample_start", 0)),
                    audio_sample_end=int(row.get("audio_sample_end", 0)),
                    action_token=action_token,
                    subticks=subticks,
                    dxgi_frame_ts=dxgi_ts,
                    stale_dxgi=stale_dxgi,
                    total_dx=total_dx,
                    total_dy=total_dy,
                    total_dz=total_dz,
                    active_keys=key_set,
                    is_idle=is_idle,
                    has_click=has_click,
                    has_ui_key=has_ui_key,
                    has_interact_key=has_interact_key,
                )
            )

    return records


def _extract_audio_path(session_dir: Path, meta: dict[str, Any]) -> Path | None:
    """Resolve the continuous stereo WAV path safely via discover_wav_segments (M-3)."""
    from echosight.wav_utils import discover_wav_segments

    segs = discover_wav_segments(session_dir, meta)
    return segs[0][1] if segs else None


def _has_multi_segment_audio(meta: dict[str, Any], session_dir: Path | None = None) -> bool:
    """Return True if session has >1 WAV segment (including crash-recovered *_part*.wav, H-13)."""
    if session_dir is not None:
        from echosight.wav_utils import discover_wav_segments

        return len(discover_wav_segments(session_dir, meta)) > 1
    segs = meta.get("audio_segments")
    return isinstance(segs, list) and len(segs) > 1


# ---------------------------------------------------------------------------
# Event Compression, Chunking & Target Selection
# ---------------------------------------------------------------------------


def split_into_chunks(
    records: Sequence[TickRecord],
    video_hz: int,
    chunk_duration_s: int = CHUNK_DURATION_SECONDS,
) -> list[list[TickRecord]]:
    """Split ticks into fixed-duration chunks (default 60 s = 300 frames at 5 Hz)."""
    chunk_size = max(1, int(max(1, chunk_duration_s) * max(1, video_hz)))
    return [list(records[i : i + chunk_size]) for i in range(0, len(records), chunk_size)]


def compress_chunk_events(chunk: Sequence[TickRecord]) -> str:
    """Compress 30 Hz inputs inside a chunk into concise event-bucket text lines."""
    if not chunk:
        return "(empty chunk)"

    chunk_t0 = chunk[0].t_start
    lines: list[str] = []
    prev_keys: frozenset[str] = frozenset()
    stale_run_start: int | None = None
    stale_run_end: int | None = None
    stale_run_t0: float = 0.0

    def _flush_stale() -> None:
        nonlocal stale_run_start, stale_run_end, stale_run_t0
        if stale_run_start is None:
            return
        local_s = _format_mmss(stale_run_t0 - chunk_t0)
        if stale_run_end is not None and stale_run_end != stale_run_start:
            lines.append(f"[{local_s}] w{stale_run_start}-w{stale_run_end}: STALE_DXGI")
        else:
            lines.append(f"[{local_s}] w{stale_run_start}: STALE_DXGI")
        stale_run_start = None
        stale_run_end = None

    for rec in chunk:
        if rec.stale_dxgi:
            if stale_run_start is None:
                stale_run_start = rec.window_idx
                stale_run_end = rec.window_idx
                stale_run_t0 = rec.t_start
            else:
                stale_run_end = rec.window_idx
            prev_keys = rec.active_keys
            continue

        _flush_stale()

        pressed = sorted(rec.active_keys - prev_keys)
        big_pan = abs(rec.total_dx) > PAN_DX_THRESHOLD or abs(rec.total_dy) > PAN_DY_THRESHOLD
        scrolled = rec.total_dz != 0

        events: list[str] = []
        if pressed:
            events.append("press:" + "+".join(pressed))
        if big_pan:
            events.append(f"pan({rec.total_dx:+d},{rec.total_dy:+d})")
        if scrolled:
            events.append(f"scroll({rec.total_dz:+d})")

        if events:
            local_ts = _format_mmss(rec.t_start - chunk_t0)
            lines.append(f"[{local_ts}] w{rec.window_idx}: " + ", ".join(events))

        prev_keys = rec.active_keys

    _flush_stale()
    return "\n".join(lines) if lines else "(no notable key/pan/scroll events; low-amplitude input only)"


def detect_arbiter_recovery_windows(
    session_dir: Path,
    chunk: Sequence[TickRecord],
) -> set[int]:
    """Replay DeterministicArbiter on a chunk's frames/inputs to flag recovery windows.

    Returns window_idx values where `ctrl` is `STALL`, `LOOP_WARN`, `RECOVERY_1`, or `MENU_STUCK`.
    Gracefully skips unreadable/missing frames so unit tests and frame-less callers stay unaffected.
    """
    if not chunk:
        return set()
    try:
        import numpy as np
        from PIL import Image

        from echosight.arbiter import ArbiterConfig, DeterministicArbiter, TickObservation, downsample_gray
    except Exception:
        return set()

    arb = DeterministicArbiter(ArbiterConfig())
    flagged: set[int] = set()
    prev_dx, prev_dy = 0, 0
    prev_keys: tuple[str, ...] = ()
    prev_sig = ""
    for rec in chunk:
        if not rec.frame_rel:
            continue
        fpath = session_dir / rec.frame_rel
        if not fpath.is_file():
            continue
        try:
            with Image.open(fpath) as pil_img:
                img = np.asarray(pil_img.convert("L"), dtype=np.uint8)
        except Exception:
            continue
        gray = downsample_gray(img)
        obs = TickObservation(
            t_s=float(rec.t_start),
            frame_gray_small=gray,
            audio_stereo=np.zeros((0, 2), dtype=np.int16),
            cursor_visible=None,
            stale_dxgi=bool(rec.stale_dxgi),
            last_dx=prev_dx,
            last_dy=prev_dy,
            last_keys=prev_keys,
            last_action_sig=prev_sig,
        )
        dec = arb.safe_step(obs)
        if dec.ctrl in ("STALL", "LOOP_WARN", "RECOVERY_1", "MENU_STUCK"):
            flagged.add(int(rec.window_idx))
        prev_dx = int(rec.total_dx)
        prev_dy = int(rec.total_dy)
        prev_keys = tuple(sorted(rec.active_keys))
        prev_sig = rec.action_token
    return flagged


def select_target_windows(
    chunk: Sequence[TickRecord],
    max_targets: int = MAX_TARGETS_PER_CHUNK,
    max_idle_targets: int = MAX_IDLE_TARGETS_PER_CHUNK,
    *,
    recovery_window_indices: frozenset[int] | set[int] | None = None,
) -> list[TickRecord]:
    """Select up to `max_targets` spaced, non-stale target windows prioritizing recovery, clicks & UI keys."""
    valid = [r for r in chunk if not r.stale_dxgi]
    if not valid or max_targets <= 0:
        return []

    prev_keys_by_idx: dict[int, frozenset[str]] = {}
    prev_keys: frozenset[str] = frozenset()
    for r in chunk:
        prev_keys_by_idx[r.window_idx] = prev_keys
        prev_keys = r.active_keys

    rec_set = recovery_window_indices or frozenset()

    def _priority(rec: TickRecord) -> tuple[int, int]:
        if rec.window_idx in rec_set:
            return (5, 0)
        pressed = rec.active_keys - prev_keys_by_idx.get(rec.window_idx, frozenset())
        if pressed & MOUSE_CLICK_KEYS:
            return (4, 3)
        if pressed & MENU_UI_KEYS:
            return (4, 2)
        if rec.has_click or rec.has_ui_key:
            return (4, 1)
        if pressed & INTERACT_KEYS:
            return (3, 2)
        if rec.total_dz != 0:
            return (3, 1)
        if pressed:
            return (2, 2)
        if abs(rec.total_dx) > PAN_DX_THRESHOLD or abs(rec.total_dy) > PAN_DY_THRESHOLD:
            return (2, 1)
        if not rec.is_idle:
            return (1, 0)
        return (0, 0)

    active_candidates = [r for r in valid if not r.is_idle]
    idle_candidates = [r for r in valid if r.is_idle]

    pos_by_idx = {r.window_idx: pos for pos, r in enumerate(chunk)}
    selected: list[TickRecord] = []
    selected_ids: set[int] = set()

    max_idle_cap = min(max_idle_targets, max_targets // 2) if active_candidates else max_targets
    idle_quota = min(max_idle_cap, len(idle_candidates), max_targets)
    active_quota = max_targets - idle_quota if len(active_candidates) >= (max_targets - idle_quota) else max_targets

    ranked_active = sorted(
        active_candidates,
        key=lambda r: (_priority(r), abs(r.total_dx) + abs(r.total_dy), -r.window_idx),
        reverse=True,
    )

    base_spacing = max(1, len(chunk) // max(1, max_targets))
    spacings = sorted({base_spacing, max(1, base_spacing // 2), max(1, base_spacing // 4), 1}, reverse=True)
    for min_gap in spacings:
        if len(selected) >= active_quota:
            break
        for rec in ranked_active:
            if len(selected) >= active_quota:
                break
            if rec.window_idx in selected_ids:
                continue
            pos = pos_by_idx[rec.window_idx]
            if all(abs(pos - pos_by_idx[sid]) >= min_gap for sid in selected_ids):
                selected.append(rec)
                selected_ids.add(rec.window_idx)

    if idle_candidates and len(selected) < max_targets:
        remaining_slots = min(idle_quota, max_targets - len(selected))
        if remaining_slots > 0:
            step = max(1, len(idle_candidates) // remaining_slots)
            for idx in range(0, len(idle_candidates), step):
                if len(selected) >= max_targets:
                    break
                rec = idle_candidates[idx]
                if rec.window_idx in selected_ids:
                    continue
                pos = pos_by_idx[rec.window_idx]
                if all(abs(pos - pos_by_idx[sid]) >= max(1, base_spacing // 2) for sid in selected_ids):
                    selected.append(rec)
                    selected_ids.add(rec.window_idx)
            if len(selected) < max_targets and not any(r.is_idle for r in selected):
                for idx in range(0, len(idle_candidates), step):
                    if len(selected) >= max_targets or sum(1 for r in selected if r.is_idle) >= remaining_slots:
                        break
                    rec = idle_candidates[idx]
                    if rec.window_idx not in selected_ids:
                        selected.append(rec)
                        selected_ids.add(rec.window_idx)

    selected.sort(key=lambda r: r.window_idx)
    return selected


def determine_media_resolution(
    chunk: Sequence[TickRecord],
    tag: str,
    *,
    min_ui_events: int = HIGH_RES_MIN_UI_EVENTS,
    min_click_only_events: int = HIGH_RES_MIN_CLICK_ONLY_EVENTS,
    min_ui_ratio: float = HIGH_RES_MIN_UI_RATIO,
) -> tuple[str, str]:
    """Route UI/click-dense chunks to MEDIA_RESOLUTION_HIGH and plain gameplay chunks to LOW (P2-1).

    MMB/X1/X2 are excluded from UI HIGH-res routing (e.g. zoom or PTT), and gameplay chunks with
    zero UI-key windows require ``min_click_only_events`` LMB/RMB clicks (or ``min_ui_ratio``).
    """
    valid = [r for r in chunk if not r.stale_dxgi]
    click_windows = sum(1 for r in valid if r.active_keys & UI_HIGH_RES_CLICK_KEYS)
    ui_windows = sum(1 for r in valid if r.has_ui_key)
    ui_or_click = sum(1 for r in valid if (r.active_keys & UI_HIGH_RES_CLICK_KEYS) or r.has_ui_key)
    valid_count = len(valid)
    ratio = (ui_or_click / float(valid_count)) if valid_count > 0 else 0.0
    tag_norm = tag.strip().lower()

    if tag_norm in UI_SESSION_TAGS:
        return "MEDIA_RESOLUTION_HIGH", f"tag={tag_norm}"
    min_count = max(1, min_ui_events) if ui_windows > 0 else max(1, min_click_only_events)
    if ui_or_click >= min_count or (ui_or_click > 0 and ratio >= min_ui_ratio):
        return (
            "MEDIA_RESOLUTION_HIGH",
            f"clicks={click_windows}, ui_key_windows={ui_windows} ({ratio * 100:.1f}%)",
        )
    if ui_or_click > 0:
        return "MEDIA_RESOLUTION_LOW", f"sparse_ui(clicks={click_windows}, ui={ui_windows}, {ratio * 100:.1f}%)"
    return "MEDIA_RESOLUTION_LOW", "plain_movement"


def compute_chunk_audio_level_tags(
    chunk: Sequence[TickRecord],
    session_dir: Path,
    *,
    meta: dict[str, Any] | None = None,
    audio_path: Path | None = None,
    onset_db_threshold: float = 8.0,
) -> tuple[dict[int, str], list[str]]:
    """Compute deterministic perceptual ``L<0-9>/R<0-9>`` tags (+ onset dB) for a chunk from raw WAV.

    Returns ``(level_by_window, notable_event_lines)``. Gracefully returns ``({}, [])`` when no
    readable WAV exists.
    """
    if not chunk:
        return {}, []
    if audio_path is None and not (meta is not None and _has_multi_segment_audio(meta, session_dir=session_dir)):
        return {}, []

    chunk_s0 = min(max(0, r.audio_sample_start) for r in chunk)
    chunk_s1 = max(max(0, r.audio_sample_end) for r in chunk)
    if chunk_s1 <= chunk_s0:
        return {}, []

    try:
        from echosight.capture_audio import compute_stereo_rms, fold_to_stereo_int16, rms_to_meter_level
        from echosight.wav_utils import _SegmentedWavReader, read_wav_header_info, read_wav_slice_int16

        channels = 1
        if meta is not None and _has_multi_segment_audio(meta, session_dir=session_dir):
            reader = _SegmentedWavReader(session_dir, meta)
            try:
                if reader.segment_count <= 0:
                    return {}, []
                channels = reader.channels
                buf = reader.read_slice(chunk_s0, chunk_s1)
            finally:
                reader.close()
        elif audio_path is not None and audio_path.exists():
            import wave

            _sr, hdr_ch, _sw, _nf = read_wav_header_info(audio_path)
            channels = max(1, hdr_ch)
            with wave.open(str(audio_path), "rb") as wf:
                buf = read_wav_slice_int16(wf, chunk_s0, chunk_s1)
        else:
            return {}, []
    except Exception:
        return {}, []

    if buf.size == 0:
        return {}, []
    if buf.ndim == 1:
        buf = buf.reshape(-1, channels) if channels > 1 else buf.reshape(-1, 1)

    chunk_t0 = chunk[0].t_start
    level_by_window: dict[int, str] = {}
    notable_events: list[str] = []
    ema_db: float | None = None

    for rec in chunk:
        lo = max(0, min(buf.shape[0], rec.audio_sample_start - chunk_s0))
        hi = max(lo, min(buf.shape[0], rec.audio_sample_end - chunk_s0))
        if hi <= lo:
            continue
        seg = buf[lo:hi]
        if channels > 2:
            seg = fold_to_stereo_int16(seg.reshape(-1), channels)
        rms_l, rms_r = compute_stereo_rms(seg)
        lvl_l = int(max(0, min(9, round(rms_to_meter_level(rms_l) * 9.0))))
        lvl_r = int(max(0, min(9, round(rms_to_meter_level(rms_r) * 9.0))))
        peak_rms = max(rms_l, rms_r)
        cur_db = -120.0 if peak_rms <= 1e-6 else 20.0 * math.log10(peak_rms)

        is_onset = False
        clamped_db = max(-55.0, cur_db)
        if ema_db is not None and (clamped_db - ema_db) >= onset_db_threshold and cur_db > -45.0:
            onset_db = int(round(clamped_db - ema_db))
            tag_str = f"L{lvl_l}/R{lvl_r} +{onset_db}dB"
            is_onset = True
            ema_db = clamped_db
        else:
            tag_str = f"L{lvl_l}/R{lvl_r}"
            ema_db = clamped_db if ema_db is None else (0.7 * ema_db + 0.3 * clamped_db)

        level_by_window[rec.window_idx] = tag_str
        if is_onset or (abs(lvl_l - lvl_r) >= 3 and max(lvl_l, lvl_r) >= 3):
            local_ts = _format_mmss(rec.t_start - chunk_t0)
            notable_events.append(f"[{local_ts}] w{rec.window_idx}: audio:{tag_str}")

    return level_by_window, notable_events


def _resolve_game_profile(game: str) -> Any | None:
    """Best-effort load of configs/game_profiles/*.yaml for *game*."""
    try:
        from echosight.game_profiles import load_game_profile

        return load_game_profile(game)
    except Exception:
        return None


def _compute_thought_source(chunk_meta: dict[str, Any], t_start: float, t_end: float) -> str:
    """Deterministically tag row provenance as 'human_hinted' or 'teacher_only'."""
    mic_narr = chunk_meta.get("mic_narration")
    if not isinstance(mic_narr, list) or not mic_narr:
        return "teacher_only"
    chunk_t0 = float(chunk_meta.get("t_start", 0.0) or 0.0)
    for utt in mic_narr:
        if not isinstance(utt, dict):
            continue
        if utt.get("session_t_start") is not None:
            u_start = float(utt["session_t_start"])
            u_end = float(utt.get("session_t_end", u_start))
        else:
            u_start = chunk_t0 + float(utt.get("t_start", 0.0) or 0.0)
            u_end = chunk_t0 + float(utt.get("t_end", utt.get("t_start", 0.0)) or 0.0)
        if u_start <= t_end and u_end >= (t_start - 1.5):
            return "human_hinted"
    return "teacher_only"


# ---------------------------------------------------------------------------
# FFmpeg Video Muxing (1080p, 5 FPS H.264 + mono AAC)
# ---------------------------------------------------------------------------


def _ffmpeg_escape_concat_path(path: Path) -> str:
    return str(path.resolve()).replace("\\", "/").replace("'", "'\\''")


def _write_segmented_audio_slice(
    session_dir: Path,
    meta: dict[str, Any],
    start_frame: int,
    end_frame: int,
    out_wav: Path,
) -> bool:
    """Slice [start_frame, end_frame) across multi-segment WAVs into a temporary WAV for ffmpeg."""
    import wave

    from echosight.wav_utils import _SegmentedWavReader

    reader = _SegmentedWavReader(session_dir, meta)
    try:
        samples = reader.read_slice(start_frame, end_frame)
        if samples.size == 0:
            return False
        with wave.open(str(out_wav), "wb") as wf:
            wf.setnchannels(reader.channels)
            wf.setsampwidth(2)
            wf.setframerate(reader.sample_rate)
            wf.writeframes(samples.tobytes())
        return True
    finally:
        reader.close()


def mux_chunk_mp4(
    *,
    ffmpeg_bin: str,
    session_dir: Path,
    chunk: Sequence[TickRecord],
    video_hz: int,
    audio_path: Path | None,
    audio_sample_rate: int,
    out_mp4: Path,
    frame_shape: Sequence[int] | None = None,
    meta: dict[str, Any] | None = None,
    cancel_event: threading.Event | None = None,
) -> None:
    """Mux a chunk's 5 Hz JPEGs + continuous stereo WAV slice into a 1080p 5 FPS MP4."""
    if not chunk:
        raise ValueError("Cannot mux an empty chunk.")

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    frame_duration = 1.0 / max(1, video_hz)

    # Resolve valid frame paths with strict containment (P0-3); repeat previous/first valid for null frames (H2)
    valid_paths: list[Path | None] = []
    first_valid: Path | None = None
    missing_explicit: list[str] = []
    for rec in chunk:
        if rec.frame_rel:
            fp = _ensure_contained(session_dir / rec.frame_rel, session_dir, label="frame_rel")
            if fp.is_file():
                valid_paths.append(fp)
                if first_valid is None:
                    first_valid = fp
            else:
                missing_explicit.append(rec.frame_rel)
                valid_paths.append(None)
        else:
            valid_paths.append(None)

    if missing_explicit:
        sample = ", ".join(missing_explicit[:3])
        raise FileNotFoundError(
            f"Missing {len(missing_explicit)} frame(s) in {session_dir} (first: {sample})"
        )
    if first_valid is None:
        raise FileNotFoundError(f"No valid frames found for chunk in {session_dir}")

    resolved_frames: list[Path] = []
    last_good = first_valid
    for vp in valid_paths:
        if vp is not None:
            last_good = vp
        resolved_frames.append(last_good)

    concat_fd, concat_name = tempfile.mkstemp(prefix=".concat_", suffix=".txt", dir=str(out_mp4.parent))
    concat_path = Path(concat_name)
    tmp_mp4 = out_mp4.with_name(f".{out_mp4.stem}.tmp{out_mp4.suffix}")
    tmp_audio: Path | None = None

    try:
        with os.fdopen(concat_fd, "w", encoding="utf-8", newline="\n") as fh:
            for frame_path in resolved_frames:
                fh.write(f"file '{_ffmpeg_escape_concat_path(frame_path)}'\n")
                fh.write(f"duration {frame_duration:.6f}\n")
            fh.write(f"file '{_ffmpeg_escape_concat_path(resolved_frames[-1])}'\n")

        cmd: list[str] = [
            ffmpeg_bin,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_path),
        ]

        expected_duration_s = len(chunk) * frame_duration
        has_audio = False
        audio_channels = 1
        s_start = max(0, chunk[0].audio_sample_start)
        s_end = max(s_start, chunk[-1].audio_sample_end)
        if s_end > s_start and meta is not None and _has_multi_segment_audio(meta, session_dir=session_dir):
            tmp_audio_fd, tmp_audio_name = tempfile.mkstemp(
                prefix=".seg_audio_", suffix=".wav", dir=str(out_mp4.parent)
            )
            os.close(tmp_audio_fd)
            tmp_audio = Path(tmp_audio_name)
            if _write_segmented_audio_slice(session_dir, meta, s_start, s_end, tmp_audio):
                try:
                    from echosight.wav_utils import read_wav_header_info

                    _hdr_sr, hdr_ch, _sw, _nf = read_wav_header_info(tmp_audio)
                    if hdr_ch > 0:
                        audio_channels = hdr_ch
                except Exception:
                    pass
                cmd.extend(["-i", str(tmp_audio)])
                has_audio = True
        elif audio_path is not None and audio_path.exists() and s_end > s_start:
            # Prefer actual WAV header sample rate & channel count over meta.json (P1-12)
            effective_sr = int(audio_sample_rate)
            try:
                from echosight.wav_utils import read_wav_header_info

                hdr_sr, hdr_ch, _sw, _nf = read_wav_header_info(audio_path)
                if hdr_sr > 0:
                    effective_sr = hdr_sr
                if hdr_ch > 0:
                    audio_channels = hdr_ch
            except Exception:
                pass
            if effective_sr > 0:
                audio_ss = s_start / float(effective_sr)
                audio_dur = (s_end - s_start) / float(effective_sr)
                cmd.extend(
                    [
                        "-ss",
                        f"{audio_ss:.6f}",
                        "-t",
                        f"{audio_dur:.6f}",
                        "-i",
                        str(audio_path),
                    ]
                )
                has_audio = True

        # Probe actual JPEG dimensions first; fall back to meta frame_shape (P1-12)
        needs_scale = True
        probed_dims = _probe_jpeg_dimensions(first_valid)
        if probed_dims is not None:
            if probed_dims[0] == TARGET_TEACHER_WIDTH and probed_dims[1] == TARGET_TEACHER_HEIGHT:
                needs_scale = False
        elif frame_shape and len(frame_shape) == 2:
            if int(frame_shape[0]) == TARGET_TEACHER_WIDTH and int(frame_shape[1]) == TARGET_TEACHER_HEIGHT:
                needs_scale = False

        if needs_scale:
            vf = (
                f"scale={TARGET_TEACHER_WIDTH}:{TARGET_TEACHER_HEIGHT}:"
                "force_original_aspect_ratio=decrease,"
                f"pad={TARGET_TEACHER_WIDTH}:{TARGET_TEACHER_HEIGHT}:(ow-iw)/2:(oh-ih)/2"
            )
            cmd.extend(["-vf", vf])

        cmd.extend(
            [
                "-fps_mode",
                "cfr",
                "-r",
                str(int(video_hz)),
                "-t",
                f"{expected_duration_s:.6f}",
                "-c:v",
                "libx264",
                "-preset",
                _FFMPEG_PRESET,
                "-threads",
                str(_FFMPEG_THREADS_PER_WORKER),
                "-crf",
                "24",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
            ]
        )

        if has_audio:
            if audio_channels >= 2:
                cmd.extend(["-map", "0:v:0", "-map", "1:a:0", "-c:a", "aac", "-ac", "2", "-b:a", "96k"])
            else:
                cmd.extend(["-map", "0:v:0", "-map", "1:a:0", "-c:a", "aac", "-ac", "1", "-b:a", "64k"])
        else:
            cmd.extend(["-an"])

        cmd.append(str(tmp_mp4))

        popen_kwargs: dict[str, Any] = {
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
            "text": True,
        }
        if sys.platform == "win32":
            popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)

        proc = subprocess.Popen(cmd, **popen_kwargs)  # noqa: S603
        stderr = ""
        try:
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    proc.terminate()
                    try:
                        proc.communicate(timeout=3.0)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.communicate(timeout=3.0)
                    raise InterruptedError("Operation cancelled by user.")
                try:
                    _stdout, stderr = proc.communicate(timeout=0.1)
                    break
                except subprocess.TimeoutExpired:
                    continue
        except InterruptedError:
            raise
        except Exception:
            if proc.poll() is None:
                proc.kill()
                try:
                    proc.communicate(timeout=3.0)
                except Exception:
                    pass
            raise

        if proc.returncode != 0:
            raise RuntimeError(
                f"ffmpeg failed for {out_mp4.name} (rc={proc.returncode}): {(stderr or '').strip()}"
            )

        _replace_with_retry(tmp_mp4, out_mp4)
    finally:
        if concat_path.exists():
            concat_path.unlink(missing_ok=True)
        if tmp_mp4.exists():
            tmp_mp4.unlink(missing_ok=True)
        if tmp_audio is not None and tmp_audio.exists():
            tmp_audio.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Subcommand 1: prepare
# ---------------------------------------------------------------------------


def _media_fingerprint(fp: Any) -> Any:
    """Return *fp* without narration-only toggle keys so MP4s and uploads stay reusable."""
    if isinstance(fp, dict):
        return {k: v for k, v in fp.items() if k != "include_mic_narration"}
    return fp


def prepare_session(
    session_dir: Path,
    work_dir: Path,
    *,
    max_targets: int = MAX_TARGETS_PER_CHUNK,
    idle_skip_threshold: float = IDLE_CHUNK_SKIP_THRESHOLD,
    chunk_duration_s: int = CHUNK_DURATION_SECONDS,
    include_mic_narration: bool = False,
    ffmpeg_bin: str | None = None,
    mux_workers: int = DEFAULT_MUX_WORKERS,
    on_progress: ProgressCallback | None = None,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    """Prepare active chunks, event summaries, target lists, and 1080p MP4s for one session."""
    session_dir = session_dir.resolve()
    work_dir = work_dir.resolve()
    chunks_dir = work_dir / "chunks"
    chunks_dir.mkdir(parents=True, exist_ok=True)

    meta = load_session_meta(session_dir)
    records = load_ticks(session_dir)
    if not records:
        raise ValueError(f"No rows found in {session_dir / 'ticks.jsonl'}")

    game = str(meta.get("game") or meta.get("game_slug") or "game")
    game_slug = str(meta.get("game_slug") or _sanitize_filename(game).lower())
    tag = str(meta.get("tag") or "gameplay")
    _enforce_upload_safety_gate([game, game_slug, session_dir.name])
    video_hz = int(meta.get("video_hz", 5))
    input_hz = int(meta.get("input_hz", 30))
    audio_sample_rate = int(meta.get("audio_sample_rate", 96000))
    audio_filename = str(meta.get("audio_filename") or "audio_stereo.wav")
    audio_path = _extract_audio_path(session_dir, meta)
    frame_shape = meta.get("frame_shape")

    if audio_path is not None:
        try:
            from echosight.wav_utils import read_wav_header_info

            hdr_sr, _ch, _sw, _nf = read_wav_header_info(audio_path)
            if hdr_sr > 0:
                audio_sample_rate = hdr_sr
        except Exception:
            pass

    if audio_path is None and not _has_multi_segment_audio(meta):
        _emit(
            f"Warning: continuous audio file not found in {session_dir}; muxing video-only MP4s.",
            on_progress,
            is_error=True,
        )

    resolved_ffmpeg = ffmpeg_bin or find_ffmpeg()
    if not resolved_ffmpeg:
        raise RuntimeError(
            "ffmpeg was not found on PATH. Install it (e.g. 'winget install Gyan.FFmpeg') and retry."
        )

    fingerprint = _session_fingerprint(session_dir)
    fingerprint["chunk_duration_s"] = int(chunk_duration_s)
    mic_transcripts: list[dict[str, Any]] = []
    if include_mic_narration:
        from echosight.mic_transcribe import transcribe_session_mic

        mic_transcripts = transcribe_session_mic(
            session_dir,
            on_progress=lambda msg: _emit(msg, on_progress),
        )
    prev_manifest = _load_json(work_dir / "chunks_manifest.json")
    same_session = isinstance(prev_manifest, dict) and (
        _media_fingerprint(prev_manifest.get("session_fingerprint")) == _media_fingerprint(fingerprint)
    )
    prev_chunk_bounds: dict[str, tuple[int, int]] = {}
    if same_session:
        for prev_c in prev_manifest.get("chunks", []):
            if isinstance(prev_c, dict) and "chunk_id" in prev_c:
                prev_chunk_bounds[str(prev_c["chunk_id"])] = (
                    int(prev_c.get("window_start", -1)),
                    int(prev_c.get("window_end", -1)),
                )
    elif isinstance(prev_manifest, dict):
        # Work directory belonged to a different/modified session: invalidate stale artifacts (H5)
        _emit("Detected new or modified session in work_dir; invalidating stale cached artifacts.", on_progress)
        for old_mp4 in chunks_dir.glob("*.mp4"):
            old_mp4.unlink(missing_ok=True)
        for old_out in work_dir.glob("batch_output_*.jsonl"):
            old_out.unlink(missing_ok=True)
        for stale_file in ("batch_state.json", "retry_chunks.txt", "train_gemma4.jsonl", "batch_requests.jsonl"):
            (work_dir / stale_file).unlink(missing_ok=True)
        old_f720 = work_dir / "frames_720p"
        if old_f720.exists():
            shutil.rmtree(old_f720, ignore_errors=True)

    raw_chunks = split_into_chunks(records, video_hz=video_hz, chunk_duration_s=chunk_duration_s)
    active_chunks: list[dict[str, Any]] = []
    skipped_chunks: list[dict[str, Any]] = []
    mux_jobs: list[tuple[int, str, Sequence[TickRecord], Path, str]] = []
    reused_mp4s = 0
    muxed_mp4s = 0

    for idx, chunk in enumerate(raw_chunks):
        _check_cancelled(cancel_event)
        chunk_id = f"chunk_{idx:03d}"
        idle_count = sum(1 for r in chunk if r.is_idle)
        stale_count = sum(1 for r in chunk if r.stale_dxgi)
        idle_ratio = idle_count / float(len(chunk))
        t_start = chunk[0].t_start
        t_end = chunk[-1].t_end

        if idle_ratio > idle_skip_threshold:
            skipped_chunks.append(
                {
                    "chunk_id": chunk_id,
                    "reason": "idle_afk",
                    "num_windows": len(chunk),
                    "idle_ratio": round(idle_ratio, 4),
                    "stale_count": stale_count,
                    "window_start": chunk[0].window_idx,
                    "window_end": chunk[-1].window_idx,
                }
            )
            _emit(f"[{idx + 1}/{len(raw_chunks)}] Skipped {chunk_id} (idle {idle_ratio * 100:.1f}%)", on_progress)
            continue

        rec_wins = detect_arbiter_recovery_windows(session_dir, chunk)
        targets = select_target_windows(
            chunk, max_targets=max_targets, recovery_window_indices=rec_wins
        )
        if not targets:
            skipped_chunks.append(
                {
                    "chunk_id": chunk_id,
                    "reason": "no_valid_targets",
                    "num_windows": len(chunk),
                    "idle_ratio": round(idle_ratio, 4),
                    "stale_count": stale_count,
                    "window_start": chunk[0].window_idx,
                    "window_end": chunk[-1].window_idx,
                }
            )
            _emit(f"[{idx + 1}/{len(raw_chunks)}] Skipped {chunk_id} (no valid targets)", on_progress)
            continue

        media_resolution, route_reason = determine_media_resolution(chunk, tag=tag)
        event_summary = compress_chunk_events(chunk)
        level_by_window, notable_audio_events = compute_chunk_audio_level_tags(
            chunk,
            session_dir,
            meta=meta,
            audio_path=audio_path,
        )
        mp4_rel = f"chunks/{chunk_id}.mp4"
        mp4_path = work_dir / mp4_rel
        cur_bounds = (chunk[0].window_idx, chunk[-1].window_idx)

        if same_session and prev_chunk_bounds.get(chunk_id) == cur_bounds and mp4_path.exists() and mp4_path.stat().st_size > 0:
            reused_mp4s += 1
            _emit(f"[{idx + 1}/{len(raw_chunks)}] Reusing {chunk_id}.mp4 ({media_resolution})", on_progress)
        else:
            mux_jobs.append((idx, chunk_id, chunk, mp4_path, media_resolution))

        frame_step_s = 1.0 / max(1, video_hz)
        pos_by_window = {r.window_idx: pos for pos, r in enumerate(chunk)}
        target_entries = []
        for t in targets:
            clip_t = round(pos_by_window[t.window_idx] * frame_step_s, 3)
            t_entry: dict[str, Any] = {
                "window_idx": t.window_idx,
                "t_start": round(t.t_start, 6),
                "t_end": round(t.t_end, 6),
                "local_t": clip_t,
                "local_ts": _format_mmss(clip_t),
                "frame_t": round(t.frame_t, 6),
                "frame_rel": t.frame_rel,
                "is_idle": t.is_idle,
                "has_click": t.has_click,
                "has_ui_key": t.has_ui_key,
            }
            if t.window_idx in level_by_window:
                t_entry["audio_level"] = level_by_window[t.window_idx]
            target_entries.append(t_entry)

        chunk_entry: dict[str, Any] = {
            "chunk_id": chunk_id,
            "session_dir": str(session_dir),
            "game": game,
            "game_slug": game_slug,
            "tag": tag,
            "video_hz": video_hz,
            "mp4_rel": mp4_rel,
            "window_start": chunk[0].window_idx,
            "window_end": chunk[-1].window_idx,
            "num_windows": len(chunk),
            "t_start": round(t_start, 6),
            "t_end": round(t_end, 6),
            "duration_s": round(len(chunk) * frame_step_s, 3),
            "idle_ratio": round(idle_ratio, 4),
            "stale_count": stale_count,
            "media_resolution": media_resolution,
            "route_reason": route_reason,
            "event_summary": event_summary,
            "targets": target_entries,
        }
        if notable_audio_events:
            chunk_entry["stereo_audio_events"] = notable_audio_events
        if mic_transcripts:
            from echosight.mic_transcribe import select_narration_for_span

            chunk_narr = select_narration_for_span(
                mic_transcripts,
                span_t_start=t_start,
                span_t_end=t_end,
                pad_before_s=1.5,
                pad_after_s=3.0,
            )
            if chunk_narr:
                chunk_entry["mic_narration"] = chunk_narr
        active_chunks.append(chunk_entry)

    if mux_jobs:
        workers = min(len(mux_jobs), max(1, int(mux_workers)))
        total_mux = len(mux_jobs)
        if workers == 1:
            for done_i, (_idx, chunk_id, chunk, mp4_path, media_resolution) in enumerate(mux_jobs, start=1):
                _check_cancelled(cancel_event)
                _emit(
                    f"[{done_i}/{total_mux}] Muxing {chunk_id}.mp4 ({len(chunk)} frames, {media_resolution})...",
                    on_progress,
                )
                mux_chunk_mp4(
                    ffmpeg_bin=resolved_ffmpeg,
                    session_dir=session_dir,
                    chunk=chunk,
                    video_hz=video_hz,
                    audio_path=audio_path,
                    audio_sample_rate=audio_sample_rate,
                    out_mp4=mp4_path,
                    frame_shape=frame_shape if isinstance(frame_shape, list) else None,
                    meta=meta,
                    cancel_event=cancel_event,
                )
                muxed_mp4s += 1
        else:
            _emit(
                f"Muxing {total_mux} chunk(s) in parallel ({workers} ffmpeg workers, preset={_FFMPEG_PRESET})...",
                on_progress,
            )
            done_count = 0

            def _run_mux(job: tuple[int, str, Sequence[TickRecord], Path, str]) -> tuple[str, str]:
                _check_cancelled(cancel_event)
                _idx, cid, ch, mp, mres = job
                mux_chunk_mp4(
                    ffmpeg_bin=resolved_ffmpeg,
                    session_dir=session_dir,
                    chunk=ch,
                    video_hz=video_hz,
                    audio_path=audio_path,
                    audio_sample_rate=audio_sample_rate,
                    out_mp4=mp,
                    frame_shape=frame_shape if isinstance(frame_shape, list) else None,
                    meta=meta,
                    cancel_event=cancel_event,
                )
                return cid, mres

            with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="EchoSightMux") as pool:
                futures = [pool.submit(_run_mux, job) for job in mux_jobs]
                try:
                    for fut in as_completed(futures):
                        cid, mres = fut.result()
                        muxed_mp4s += 1
                        done_count += 1
                        _emit(f"[{done_count}/{total_mux}] Muxed {cid}.mp4 ({mres})", on_progress)
                except BaseException:
                    for fut in futures:
                        fut.cancel()
                    raise

    # Prune any leftover MP4s from previous runs when chunk count shrinks (P2-4 / H5)
    active_mp4_names = {Path(c["mp4_rel"]).name for c in active_chunks}
    for existing_mp4 in chunks_dir.glob("*.mp4"):
        if existing_mp4.name not in active_mp4_names:
            existing_mp4.unlink(missing_ok=True)

    audio_segments: list[dict[str, Any]] = []
    if audio_path is not None or _has_multi_segment_audio(meta):
        try:
            from echosight.wav_utils import _SegmentedWavReader

            reader = _SegmentedWavReader(session_dir, meta)
            try:
                audio_segments = reader.segment_descriptors
            finally:
                reader.close()
        except Exception:
            audio_segments = list(meta.get("audio_segments") or [])

    profile = _resolve_game_profile(game)
    manifest: dict[str, Any] = {
        "schema_version": 3,
        "created_utc": _utc_now_iso(),
        "session_dir": str(session_dir),
        "session_fingerprint": fingerprint,
        "game": game,
        "game_slug": game_slug,
        "tag": tag,
        "video_hz": video_hz,
        "input_hz": input_hz,
        "chunk_duration_s": int(chunk_duration_s),
        "audio_filename": audio_path.name if audio_path is not None else audio_filename,
        "audio_sample_rate": audio_sample_rate,
        "audio_segments": audio_segments,
        "include_mic_narration": bool(include_mic_narration),
        "mic_transcript_count": len(mic_transcripts),
        "total_windows": len(records),
        "total_stale_dxgi": sum(1 for r in records if r.stale_dxgi),
        "chunks": active_chunks,
        "skipped_chunks": skipped_chunks,
    }
    if profile is not None:
        manifest["profile_slug"] = profile.slug
    _write_json_atomic(work_dir / "chunks_manifest.json", manifest)

    _emit(
        f"Prepared {len(active_chunks)} active chunk(s) "
        f"(muxed={muxed_mp4s}, reused={reused_mp4s}, skipped={len(skipped_chunks)}) -> "
        f"{work_dir / 'chunks_manifest.json'}",
        on_progress,
    )
    return manifest


def prepare_multi_session(
    session_dirs: Sequence[Path],
    work_dir: Path,
    *,
    max_targets: int = MAX_TARGETS_PER_CHUNK,
    idle_skip_threshold: float = IDLE_CHUNK_SKIP_THRESHOLD,
    chunk_duration_s: int = CHUNK_DURATION_SECONDS,
    include_mic_narration: bool = False,
    ffmpeg_bin: str | None = None,
    mux_workers: int = DEFAULT_MUX_WORKERS,
    on_progress: ProgressCallback | None = None,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    """Queue multiple raw sessions into one unified Batch work directory (P2-2)."""
    resolved_sessions = [Path(s).resolve() for s in session_dirs]
    if not resolved_sessions:
        raise ValueError("At least one session_dir is required.")
    if len(resolved_sessions) == 1:
        return prepare_session(
            resolved_sessions[0],
            work_dir,
            max_targets=max_targets,
            idle_skip_threshold=idle_skip_threshold,
            chunk_duration_s=chunk_duration_s,
            include_mic_narration=include_mic_narration,
            ffmpeg_bin=ffmpeg_bin,
            mux_workers=mux_workers,
            on_progress=on_progress,
            cancel_event=cancel_event,
        )

    work_dir = work_dir.resolve()
    chunks_dir = work_dir / "chunks"
    chunks_dir.mkdir(parents=True, exist_ok=True)

    resolved_ffmpeg = ffmpeg_bin or find_ffmpeg()
    if not resolved_ffmpeg:
        raise RuntimeError(
            "ffmpeg was not found on PATH. Install it (e.g. 'winget install Gyan.FFmpeg') and retry."
        )

    combined_fp = {
        "multi_session": True,
        "chunk_duration_s": int(chunk_duration_s),
        "sessions": [_session_fingerprint(s) for s in resolved_sessions],
    }
    prev_manifest = _load_json(work_dir / "chunks_manifest.json")
    same_batch = isinstance(prev_manifest, dict) and (
        _media_fingerprint(prev_manifest.get("session_fingerprint")) == _media_fingerprint(combined_fp)
    )
    if isinstance(prev_manifest, dict) and not same_batch:
        _emit("Detected changed multi-session batch in work_dir; invalidating stale artifacts.", on_progress)
        for old_mp4 in chunks_dir.glob("*.mp4"):
            old_mp4.unlink(missing_ok=True)
        for old_out in work_dir.glob("batch_output_*.jsonl"):
            old_out.unlink(missing_ok=True)
        for stale_file in ("batch_state.json", "retry_chunks.txt", "train_gemma4.jsonl", "batch_requests.jsonl"):
            (work_dir / stale_file).unlink(missing_ok=True)

    all_chunks: list[dict[str, Any]] = []
    all_skipped: list[dict[str, Any]] = []
    multi_mux_jobs: list[tuple[Path, str, Sequence[TickRecord], int, Path | None, int, Path, list[Any] | None, dict[str, Any], str]] = []
    session_entries: list[dict[str, Any]] = []
    total_windows = 0
    total_stale = 0
    total_mic_tx = 0
    games_seen: list[str] = []

    for s_idx, sdir in enumerate(resolved_sessions):
        _check_cancelled(cancel_event)
        meta = load_session_meta(sdir)
        records = load_ticks(sdir)
        if not records:
            continue
        game = str(meta.get("game") or meta.get("game_slug") or "game")
        game_slug = str(meta.get("game_slug") or _sanitize_filename(game).lower())
        tag = str(meta.get("tag") or "gameplay")
        _enforce_upload_safety_gate([game, game_slug, sdir.name])
        video_hz = int(meta.get("video_hz", 5))
        audio_sample_rate = int(meta.get("audio_sample_rate", 96000))
        audio_filename = str(meta.get("audio_filename") or "audio_stereo.wav")
        audio_path = _extract_audio_path(sdir, meta)
        frame_shape = meta.get("frame_shape")
        if audio_path is not None:
            try:
                from echosight.wav_utils import read_wav_header_info

                hdr_sr, _ch, _sw, _nf = read_wav_header_info(audio_path)
                if hdr_sr > 0:
                    audio_sample_rate = hdr_sr
            except Exception:
                pass
        if game not in games_seen:
            games_seen.append(game)

        session_key = f"s{s_idx:03d}_{_sanitize_filename(sdir.name)}"
        session_entries.append(
            {
                "session_key": session_key,
                "session_dir": str(sdir),
                "game": game,
                "game_slug": game_slug,
                "tag": tag,
                "video_hz": video_hz,
                "audio_filename": audio_path.name if audio_path is not None else audio_filename,
                "audio_sample_rate": audio_sample_rate,
            }
        )
        total_windows += len(records)
        total_stale += sum(1 for r in records if r.stale_dxgi)

        session_mic_tx: list[dict[str, Any]] = []
        if include_mic_narration:
            from echosight.mic_transcribe import transcribe_session_mic

            session_mic_tx = transcribe_session_mic(
                sdir,
                on_progress=lambda msg: _emit(msg, on_progress),
            )
            total_mic_tx += len(session_mic_tx)

        raw_chunks = split_into_chunks(records, video_hz=video_hz, chunk_duration_s=chunk_duration_s)
        for c_idx, chunk in enumerate(raw_chunks):
            _check_cancelled(cancel_event)
            chunk_id = f"{session_key}_chunk_{c_idx:03d}"
            idle_ratio = sum(1 for r in chunk if r.is_idle) / float(len(chunk))
            stale_count = sum(1 for r in chunk if r.stale_dxgi)
            if idle_ratio > idle_skip_threshold:
                all_skipped.append(
                    {
                        "chunk_id": chunk_id,
                        "session_dir": str(sdir),
                        "reason": "idle_afk",
                        "num_windows": len(chunk),
                        "idle_ratio": round(idle_ratio, 4),
                        "stale_count": stale_count,
                    }
                )
                continue
            rec_wins = detect_arbiter_recovery_windows(sdir, chunk)
            targets = select_target_windows(
                chunk, max_targets=max_targets, recovery_window_indices=rec_wins
            )
            if not targets:
                all_skipped.append(
                    {
                        "chunk_id": chunk_id,
                        "session_dir": str(sdir),
                        "reason": "no_valid_targets",
                        "num_windows": len(chunk),
                        "idle_ratio": round(idle_ratio, 4),
                        "stale_count": stale_count,
                    }
                )
                continue

            media_resolution, route_reason = determine_media_resolution(chunk, tag=tag)
            event_summary = compress_chunk_events(chunk)
            level_by_window, notable_audio_events = compute_chunk_audio_level_tags(
                chunk,
                sdir,
                meta=meta,
                audio_path=audio_path,
            )
            mp4_rel = f"chunks/{chunk_id}.mp4"
            mp4_path = work_dir / mp4_rel
            if not (same_batch and mp4_path.exists() and mp4_path.stat().st_size > 0):
                multi_mux_jobs.append(
                    (
                        sdir,
                        chunk_id,
                        chunk,
                        video_hz,
                        audio_path,
                        audio_sample_rate,
                        mp4_path,
                        frame_shape if isinstance(frame_shape, list) else None,
                        meta,
                        media_resolution,
                    )
                )

            frame_step_s = 1.0 / max(1, video_hz)
            pos_by_window = {r.window_idx: pos for pos, r in enumerate(chunk)}
            target_entries = []
            for t in targets:
                t_entry: dict[str, Any] = {
                    "window_idx": t.window_idx,
                    "t_start": round(t.t_start, 6),
                    "t_end": round(t.t_end, 6),
                    "local_t": round(pos_by_window[t.window_idx] * frame_step_s, 3),
                    "local_ts": _format_mmss(pos_by_window[t.window_idx] * frame_step_s),
                    "frame_t": round(t.frame_t, 6),
                    "frame_rel": t.frame_rel,
                    "is_idle": t.is_idle,
                    "has_click": t.has_click,
                    "has_ui_key": t.has_ui_key,
                }
                if t.window_idx in level_by_window:
                    t_entry["audio_level"] = level_by_window[t.window_idx]
                target_entries.append(t_entry)
            s_profile = _resolve_game_profile(game)
            chunk_entry: dict[str, Any] = {
                "chunk_id": chunk_id,
                "session_key": session_key,
                "session_dir": str(sdir),
                "game": game,
                "game_slug": game_slug,
                "tag": tag,
                "video_hz": video_hz,
                "mp4_rel": mp4_rel,
                "window_start": chunk[0].window_idx,
                "window_end": chunk[-1].window_idx,
                "num_windows": len(chunk),
                "t_start": round(chunk[0].t_start, 6),
                "t_end": round(chunk[-1].t_end, 6),
                "duration_s": round(len(chunk) * frame_step_s, 3),
                "idle_ratio": round(idle_ratio, 4),
                "stale_count": stale_count,
                "media_resolution": media_resolution,
                "route_reason": route_reason,
                "event_summary": event_summary,
                "targets": target_entries,
            }
            if notable_audio_events:
                chunk_entry["stereo_audio_events"] = notable_audio_events
            if s_profile is not None:
                chunk_entry["profile_slug"] = s_profile.slug
            if session_mic_tx:
                from echosight.mic_transcribe import select_narration_for_span

                chunk_narr = select_narration_for_span(
                    session_mic_tx,
                    span_t_start=chunk[0].t_start,
                    span_t_end=chunk[-1].t_end,
                    pad_before_s=1.5,
                    pad_after_s=3.0,
                )
                if chunk_narr:
                    chunk_entry["mic_narration"] = chunk_narr
            all_chunks.append(chunk_entry)

    if multi_mux_jobs:
        workers = min(len(multi_mux_jobs), max(1, int(mux_workers)))
        total_mux = len(multi_mux_jobs)
        if workers == 1:
            for done_i, job in enumerate(multi_mux_jobs, start=1):
                _check_cancelled(cancel_event)
                j_sdir, j_cid, j_chunk, j_vhz, j_aud, j_sr, j_mp4, j_shape, j_meta, j_res = job
                _emit(f"[{done_i}/{total_mux}] Muxing {j_cid}.mp4 ({j_res})...", on_progress)
                mux_chunk_mp4(
                    ffmpeg_bin=resolved_ffmpeg,
                    session_dir=j_sdir,
                    chunk=j_chunk,
                    video_hz=j_vhz,
                    audio_path=j_aud,
                    audio_sample_rate=j_sr,
                    out_mp4=j_mp4,
                    frame_shape=j_shape,
                    meta=j_meta,
                    cancel_event=cancel_event,
                )
        else:
            _emit(
                f"Muxing {total_mux} multi-session chunk(s) in parallel ({workers} ffmpeg workers, preset={_FFMPEG_PRESET})...",
                on_progress,
            )
            done_count = 0

            def _run_multi_mux(
                job: tuple[Path, str, Sequence[TickRecord], int, Path | None, int, Path, list[Any] | None, dict[str, Any], str],
            ) -> tuple[str, str]:
                _check_cancelled(cancel_event)
                j_sdir, j_cid, j_chunk, j_vhz, j_aud, j_sr, j_mp4, j_shape, j_meta, j_res = job
                mux_chunk_mp4(
                    ffmpeg_bin=resolved_ffmpeg,
                    session_dir=j_sdir,
                    chunk=j_chunk,
                    video_hz=j_vhz,
                    audio_path=j_aud,
                    audio_sample_rate=j_sr,
                    out_mp4=j_mp4,
                    frame_shape=j_shape,
                    meta=j_meta,
                    cancel_event=cancel_event,
                )
                return j_cid, j_res

            with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="EchoSightMux") as pool:
                futures = [pool.submit(_run_multi_mux, job) for job in multi_mux_jobs]
                try:
                    for fut in as_completed(futures):
                        cid, mres = fut.result()
                        done_count += 1
                        _emit(f"[{done_count}/{total_mux}] Muxed {cid}.mp4 ({mres})", on_progress)
                except BaseException:
                    for fut in futures:
                        fut.cancel()
                    raise

    primary_game = games_seen[0] if len(games_seen) == 1 else "multi_game"
    manifest = {
        "schema_version": 3,
        "multi_session": True,
        "created_utc": _utc_now_iso(),
        "session_dir": str(resolved_sessions[0]),
        "sessions": session_entries,
        "session_fingerprint": combined_fp,
        "game": primary_game,
        "game_slug": _sanitize_filename(primary_game).lower(),
        "tag": "multi",
        "video_hz": 5,
        "input_hz": 30,
        "chunk_duration_s": int(chunk_duration_s),
        "include_mic_narration": bool(include_mic_narration),
        "mic_transcript_count": total_mic_tx,
        "total_windows": total_windows,
        "total_stale_dxgi": total_stale,
        "chunks": all_chunks,
        "skipped_chunks": all_skipped,
    }
    _write_json_atomic(work_dir / "chunks_manifest.json", manifest)
    _emit(
        f"Prepared multi-session batch: {len(all_chunks)} active chunk(s) across {len(session_entries)} session(s).",
        on_progress,
    )
    return manifest


# ---------------------------------------------------------------------------
# Prompt Construction & Batch Request JSONL Builder
# ---------------------------------------------------------------------------


def _format_event_type_taxonomy() -> str:
    """Format the canonical event_type tag taxonomy for the teacher system prompt."""
    return "\n".join(
        f"  - {category}: {', '.join(tags)}" for category, tags in EVENT_TYPE_GROUPS.items()
    )


def build_teacher_system_instruction(
    game: str,
    tag: str,
    *,
    has_audio: bool = True,
    has_images: bool = True,
    has_mic_narration: bool = False,
    include_game_profile: bool = True,
) -> str:
    """Build the system instruction addressing causal alignment, audio grounding, agent POV, and taxonomies."""
    taxonomy_block = _format_event_type_taxonomy()
    ui_modes_str = ", ".join(UI_MODE_TAGS)
    profile_block = ""
    if include_game_profile:
        profile = _resolve_game_profile(game)
        if profile is not None:
            profile_block = (
                "\nGame controls & goal reference:\n"
                f"{profile.format_prompt_block()}\n"
            )
    if has_audio and has_images:
        rule_1 = (
            "1. Causal grounding & audio: Anchor every thought strictly on what is visible in the video "
            "and audible in the audio AT OR BEFORE each target's clip timestamp (video_time). Each frame "
            "is captured immediately before the 200 ms action window begins — NEVER cite outcomes that only "
            "appear after video_time. Whenever a gameplay-relevant sound occurs (footsteps, growl, gunfire, "
            "reload click, hit confirm, UI chime), explicitly cite it in `thought` and set `audio_cue: true`. "
            "When `audio=L<0-9>/R<0-9>` meter tags are provided, they show deterministic perceptual stereo "
            "loudness (-55..-3 dBFS mapped to 0..9; `+XdB` marks a sharp onset) — use them alongside the audio "
            "track to ground loudness and left/right directionality."
        )
    elif has_images:
        rule_1 = (
            "1. Causal grounding (NO audio attached): Anchor every thought strictly on what is visible in the "
            "provided frames AT OR BEFORE each target's clip timestamp (video_time). Each frame is captured "
            "immediately before the 200 ms action window begins — NEVER cite outcomes that only appear after "
            "video_time. NO audio track is attached to this request: always set `audio_cue: false` and do NOT "
            "invent sounds or use `audio_react` unless unmistakable on-screen captions/HUD cues indicate audio."
        )
    else:
        rule_1 = (
            "1. Causal grounding (text-only, NO audio or images attached): Anchor every thought strictly on "
            "the compressed input events AT OR BEFORE each target's clip timestamp (video_time). Do NOT invent "
            "visual details or sounds, always set `audio_cue: false`, and do NOT use `audio_react`."
        )
    return (
        f"You are labeling recorded {game} gameplay (tag: {tag}) to distill concise reasoning traces "
        "for a real-time 5 Hz vision-audio game agent.\n"
        f"{profile_block}"
        "Critical rules:\n"
        f"{rule_1}\n"
        "2. Agent POV, brevity & action consistency: Write `thought` in pure first-person present tense "
        "using 1-2 short sentences (<=35 words) in an Observation -> Immediate Intent pattern. NEVER use "
        "meta or video-captioner phrasing ('In this frame', 'The player', 'At 00:14', 'Based on the video', "
        "'window_idx'). Do NOT transcribe raw mouse deltas or key token syntax, but ensure the stated "
        "intent is consistent with the compressed input summary at that video_time. "
        "Mouse sign convention: negative dX = turn/look/move LEFT, positive dX = turn/look/move RIGHT; "
        "negative dY = UP, positive dY = DOWN.\n"
        "3. Watch for STALE_DXGI notes in the input summary; treat stale timestamps as frozen frames "
        "and never speculate about motion during them.\n"
        "4. Beware transient HUD/UI warning banners (e.g., placement ghost warnings, reload/cooldown "
        "flashes) that appear immediately after a completed action. Verify actual world state, "
        "resource, inventory, ammo, health, or XP changes rather than trusting a flashing banner alone.\n"
        "5. Classify `event_type` using ONLY one of these 27 canonical tags:\n"
        f"{taxonomy_block}\n"
        "   Tagging rules: pick the single most specific active event (priority: state_death / state_menu > "
        "combat_* / stealth_hide / state_hazard / state_recover > audio_react / world_* / puzzle_solve > "
        "specialized movement_* > movement_std > none). Use `world_build` for placing/snapping structures "
        "in build mode, `world_craft` for bench/recipe crafting, `world_manage` for inventory/equipment/base "
        "management, `audio_react` when reacting primarily to an off-screen or directional sound cue, "
        "`state_menu` for pause/menus/map/loading screens, and `none` for idle/waiting/ambient look.\n"
        f"   Classify `ui_mode` using ONLY one of: {ui_modes_str}.\n"
        "   Classify `threat_level` as T0 (safe), T1 (alert/possible threat), T2 (recent threat), "
        "T3 (active combat), T4 (actively taking damage / imminent lethal danger), or T? (ambiguous).\n"
        "   Set `needs_thought: false` for routine steady-state reflex windows (`movement_std` or `none` "
        "with no decision/transition) and ALWAYS `false` when `threat_level` is `T4` (taking damage forces "
        "L0 reflex lockout); `thought` may be `\"\"` when `needs_thought: false`. Set `needs_thought: true` "
        "for non-T4 combat, transitions, UI, building, audio cues, hazards, or recovery.\n"
        "6. Return valid JSON matching the provided schema with exactly one annotation per requested "
        "window_idx, echoing chunk_id verbatim."
        + (
            "\n7. Optional human think-aloud narration: Treat provided narration lines strictly as "
            "teacher-only intent/strategy hints — they are NOT in-game audio. NEVER set `audio_cue: true` "
            "or `audio_react` because of human narration. NEVER leak future facts mentioned in narration "
            "into an earlier `thought` if the game visuals/audio have not revealed them yet. Rewrite "
            "relevant intent cleanly in canonical first-person agent POV — NEVER echo conversational "
            "filler, recording/PTT remarks, or unrelated chatter."
            if has_mic_narration
            else ""
        )
    )


def build_chunk_prompt(chunk_info: dict[str, Any], manifest: dict[str, Any]) -> str:
    """Build the user prompt listing event-bucketed inputs and strictly clip-relative timestamps (P0-5)."""
    game = str(chunk_info.get("game") or manifest["game"])
    tag = str(chunk_info.get("tag") or manifest["tag"])
    video_hz = int(chunk_info.get("video_hz") or manifest.get("video_hz", 5))
    target_lines = [
        f"- window_idx={t['window_idx']} | video_time={t['local_ts']} (clip_t={t['local_t']:.1f}s)"
        f"{' | audio=' + str(t['audio_level']) if t.get('audio_level') else ''}"
        f"{' | IDLE' if t.get('is_idle') else ''}"
        f"{' | CLICK' if t.get('has_click') else ''}"
        f"{' | UI' if t.get('has_ui_key') else ''}"
        for t in chunk_info["targets"]
    ]
    audio_events_block = ""
    stereo_events = chunk_info.get("stereo_audio_events")
    if isinstance(stereo_events, list) and stereo_events:
        audio_events_block = (
            "Stereo audio peaks/onsets (deterministic L/R meters, 0=silent..9=loud):\n"
            + "\n".join(str(line) for line in stereo_events[:40])
            + "\n\n"
        )
    narr_block = ""
    mic_narr = chunk_info.get("mic_narration")
    if isinstance(mic_narr, list) and mic_narr:
        from echosight.mic_transcribe import format_narration_prompt_block

        formatted_narr = format_narration_prompt_block(mic_narr)
        if formatted_narr:
            narr_block = f"{formatted_narr}\n\n"
    return (
        f"Game: {game} | Tag: {tag} | Chunk: {chunk_info['chunk_id']}\n"
        f"Clip duration: {chunk_info['duration_s']:.1f}s ({chunk_info['num_windows']} frames at "
        f"{video_hz} Hz; windows {chunk_info['window_start']}..{chunk_info['window_end']}).\n"
        f"Stale DXGI frames in chunk: {chunk_info['stale_count']}.\n\n"
        "Compressed 30 Hz input events (clip-relative video_time):\n"
        f"{chunk_info['event_summary']}\n\n"
        f"{audio_events_block}"
        f"{narr_block}"
        "Annotate every target window_idx below using ONLY visuals/audio at or before its video_time:\n"
        + "\n".join(target_lines)
    )


def build_batch_request_line(
    *,
    chunk_info: dict[str, Any],
    manifest: dict[str, Any],
    file_uri: str,
    mime_type: str = "video/mp4",
    model: str = DEFAULT_MODEL,
    video_fps: float = DEFAULT_VIDEO_FPS,
) -> dict[str, Any]:
    """Build one REST camelCase JSONL line for the Gemini file-based Batch API."""
    del model  # Model is specified on client.batches.create(model=...).
    chunk_game = str(chunk_info.get("game") or manifest["game"])
    chunk_tag = str(chunk_info.get("tag") or manifest["tag"])
    has_narr = bool(chunk_info.get("mic_narration"))
    system_text = build_teacher_system_instruction(chunk_game, chunk_tag, has_mic_narration=has_narr)
    user_text = build_chunk_prompt(chunk_info, manifest)
    media_resolution = str(chunk_info.get("media_resolution") or "MEDIA_RESOLUTION_HIGH")
    fps_val = float(video_fps)
    if fps_val <= 0:
        raise ValueError(f"video_fps must be > 0, got {video_fps}")

    return {
        "key": chunk_info["chunk_id"],
        "request": {
            "systemInstruction": {"parts": [{"text": system_text}]},
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {
                            "fileData": {
                                "fileUri": file_uri,
                                "mimeType": mime_type,
                            },
                            "videoMetadata": {
                                "fps": fps_val,
                            },
                            "mediaProcessing": "STATIC",
                        },
                        {
                            "text": user_text,
                        },
                    ],
                }
            ],
            "generationConfig": {
                "mediaResolution": media_resolution,
                "thinkingConfig": {
                    "thinkingLevel": "LOW",
                },
                "responseMimeType": "application/json",
                "responseJsonSchema": RESPONSE_JSON_SCHEMA,
            },
        },
    }


# ---------------------------------------------------------------------------
# Gemini Client Helpers
# ---------------------------------------------------------------------------


def _make_genai_client(api_key: str | None = None) -> Any:
    try:
        from google import genai
    except ImportError as exc:
        raise RuntimeError(
            "google-genai is not installed. Install it with: pip install google-genai"
        ) from exc
    cleaned = (api_key or "").strip()
    if cleaned:
        return genai.Client(api_key=cleaned)
    return genai.Client()


def _enum_name(val: Any) -> str:
    if val is None:
        return ""
    name = getattr(val, "name", None)
    if isinstance(name, str):
        return name
    return str(val)


def _upload_file_only(
    client: Any,
    file_path: Path,
    mime_type: str,
    display_name: str,
    *,
    on_progress: ProgressCallback | None = None,
) -> tuple[dict[str, str], str]:
    """Upload a file via Files API and return `(file_rec, initial_state_name)` immediately."""
    _emit(f"Uploading {file_path.name} ({file_path.stat().st_size / (1024 * 1024):.1f} MB)...", on_progress)
    try:
        from google.genai import types

        upload_cfg: Any = types.UploadFileConfig(display_name=display_name, mime_type=mime_type)
    except ImportError:
        upload_cfg = {"display_name": display_name, "mime_type": mime_type}

    uploaded = client.files.upload(file=str(file_path), config=upload_cfg)
    state_name = _enum_name(getattr(uploaded, "state", None))
    rec = {
        "name": str(uploaded.name),
        "uri": str(uploaded.uri),
        "mime_type": str(getattr(uploaded, "mime_type", None) or mime_type),
        "uploaded_utc": _utc_now_iso(),
    }
    return rec, state_name


def _upload_and_wait_active(
    client: Any,
    file_path: Path,
    mime_type: str,
    display_name: str,
    *,
    on_progress: ProgressCallback | None = None,
    cancel_event: threading.Event | None = None,
) -> dict[str, str]:
    """Upload a file via Files API and poll until state is ACTIVE."""
    rec, state_name = _upload_file_only(
        client,
        file_path,
        mime_type=mime_type,
        display_name=display_name,
        on_progress=on_progress,
    )

    poll_s = 1.0
    while state_name and state_name not in ("ACTIVE", "FAILED"):
        _sleep_interruptible(poll_s, cancel_event)
        poll_s = min(3.0, poll_s + 0.5)
        uploaded = client.files.get(name=rec["name"])
        state_name = _enum_name(getattr(uploaded, "state", None))
        if getattr(uploaded, "uri", None):
            rec["uri"] = str(uploaded.uri)

    if state_name == "FAILED":
        raise RuntimeError(f"Uploaded file {file_path.name} entered FAILED state ({rec['name']}).")

    return rec


# ---------------------------------------------------------------------------
# Subcommand 2: submit
# ---------------------------------------------------------------------------


def estimate_batch_cost(
    work_dir: Path,
    *,
    max_chunks: int | None = None,
    model: str = DEFAULT_MODEL,
    video_fps: float = DEFAULT_VIDEO_FPS,
    only_retry: bool = False,
) -> dict[str, Any]:
    """Estimate chunk counts, media tiers, token budgets, and Batch USD cost without uploading (P0-3)."""
    work_dir = work_dir.resolve()
    manifest_path = work_dir / "chunks_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing {manifest_path}; run 'prepare' first.")
    manifest = _load_json(manifest_path)

    candidates = list(manifest.get("chunks", []))
    if only_retry:
        retry_path = work_dir / "retry_chunks.txt"
        if not retry_path.exists():
            raise FileNotFoundError(f"Missing {retry_path}; nothing to retry.")
        retry_keys = {ln.strip() for ln in retry_path.read_text(encoding="utf-8").splitlines() if ln.strip()}
        candidates = [c for c in candidates if c["chunk_id"] in retry_keys]
    if max_chunks is not None:
        if max_chunks <= 0:
            raise ValueError("--max-chunks must be a positive integer.")
        candidates = candidates[:max_chunks]

    high_chunks = 0
    low_chunks = 0
    total_duration_s = 0.0
    total_targets = 0
    est_input_tokens = 0
    est_output_tokens = 0
    fps_val = max(0.1, float(video_fps))

    for c in candidates:
        dur = float(c.get("duration_s", 0.0))
        total_duration_s += dur
        sampled_frames = max(1, int(round(dur * fps_val)))
        res = str(c.get("media_resolution") or "MEDIA_RESOLUTION_HIGH")
        if res == "MEDIA_RESOLUTION_HIGH":
            high_chunks += 1
            tokens_per_frame = 258
        else:
            low_chunks += 1
            tokens_per_frame = 66
        audio_tokens = int(round(dur * 32))
        prompt_text_tokens = max(250, len(str(c.get("event_summary", ""))) // 4 + 250)
        est_input_tokens += sampled_frames * tokens_per_frame + audio_tokens + prompt_text_tokens
        nt = len(c.get("targets", []))
        total_targets += nt
        # Include estimated thinkingLevel="LOW" thinking tokens (~400/chunk) in output billing (H-16)
        est_output_tokens += nt * 65 + 120 + 400

    # Batch API rates for gemini-3.8-flash: promo ($0.375 / $1.875 per 1M) vs standard ($0.75 / $3.75 per 1M)
    est_usd_promo = (est_input_tokens / 1_000_000.0) * 0.375 + (est_output_tokens / 1_000_000.0) * 1.875
    est_usd_standard = (est_input_tokens / 1_000_000.0) * 0.75 + (est_output_tokens / 1_000_000.0) * 3.75

    return {
        "model": model,
        "video_fps": fps_val,
        "chunks_count": len(candidates),
        "high_res_chunks": high_chunks,
        "low_res_chunks": low_chunks,
        "total_duration_s": round(total_duration_s, 1),
        "total_targets": total_targets,
        "est_input_tokens": est_input_tokens,
        "est_output_tokens": est_output_tokens,
        "est_usd_promo": round(est_usd_promo, 4),
        "est_usd_standard": round(est_usd_standard, 4),
    }


def submit_batch(
    work_dir: Path,
    *,
    max_chunks: int | None = None,
    model: str = DEFAULT_MODEL,
    video_fps: float = DEFAULT_VIDEO_FPS,
    only_retry: bool = False,
    dry_run: bool = False,
    allow_cloud: bool = True,
    api_key: str | None = None,
    client: Any | None = None,
    upload_workers: int = DEFAULT_UPLOAD_WORKERS,
    on_progress: ProgressCallback | None = None,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    """Upload active chunk MP4s, write batch_requests.jsonl, and create a Gemini batch job."""
    if not allow_cloud and not dry_run:
        raise RuntimeError(
            "Cloud API uploads are blocked in Local mode (allow_cloud=False). "
            "Switch Teacher Mode to 'Cloud' or 'Both' to submit to Gemini Cloud."
        )
    if float(video_fps) <= 0:
        raise ValueError(f"video_fps must be > 0, got {video_fps}")
    work_dir = work_dir.resolve()
    manifest_path = work_dir / "chunks_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing {manifest_path}; run 'prepare' first.")
    manifest = _load_json(manifest_path)

    # Pre-upload Safety Guard gate (P0-3 / H-11 / F-03): check game, game_slug, and session_dir.name
    _enforce_upload_safety_gate(_collect_manifest_game_tokens(manifest))

    if dry_run:
        est = estimate_batch_cost(
            work_dir,
            max_chunks=max_chunks,
            model=model,
            video_fps=video_fps,
            only_retry=only_retry,
        )
        _emit(
            f"[DRY-RUN] {est['chunks_count']} chunk(s) (HIGH={est['high_res_chunks']}, "
            f"LOW={est['low_res_chunks']}, {est['total_duration_s']:.1f}s, {est['total_targets']} targets) | "
            f"model={model} @ {video_fps} fps | est tokens: in={est['est_input_tokens']:,}, "
            f"out={est['est_output_tokens']:,} | est cost: ${est['est_usd_promo']:.4f} (promo) / "
            f"${est['est_usd_standard']:.4f} (std)",
            on_progress,
        )
        return {"dry_run": True, **est}

    state_path = work_dir / "batch_state.json"
    state: dict[str, Any] = _load_json(state_path, default={}) or {}
    manifest_fp = manifest.get("session_fingerprint")
    if (
        manifest_fp
        and state.get("session_fingerprint")
        and _media_fingerprint(state.get("session_fingerprint")) != _media_fingerprint(manifest_fp)
    ):
        state = {}
    if manifest_fp:
        state["session_fingerprint"] = manifest_fp
    uploaded_files: dict[str, dict[str, Any]] = state.setdefault("uploaded_files", {})
    jobs: list[dict[str, Any]] = state.setdefault("jobs", [])

    retry_keys: set[str] = set()
    if only_retry:
        retry_path = work_dir / "retry_chunks.txt"
        if not retry_path.exists():
            raise FileNotFoundError(f"Missing {retry_path}; nothing to retry.")
        retry_keys = {line.strip() for line in retry_path.read_text(encoding="utf-8").splitlines() if line.strip()}
        if not retry_keys:
            raise ValueError(f"{retry_path} is empty; nothing to retry.")

    candidates = list(manifest.get("chunks", []))
    if retry_keys:
        candidates = [c for c in candidates if c["chunk_id"] in retry_keys]
    if max_chunks is not None:
        if max_chunks <= 0:
            raise ValueError("--max-chunks must be a positive integer.")
        candidates = candidates[:max_chunks]

    if not candidates:
        raise ValueError("No eligible chunks found to submit.")

    api = client or _make_genai_client(api_key=api_key)

    # Pre-flight model validation before uploading large MP4s (P0-3 / L1)
    models_api = getattr(api, "models", None)
    if models_api is not None and hasattr(models_api, "get"):
        try:
            models_api.get(model=model)
        except Exception as exc:
            safe_err = _sanitize_error_text(exc, secret=api_key)
            raise RuntimeError(f"Pre-flight model check failed for {model!r}: {safe_err}") from None

    to_upload: list[tuple[str, list[int], Path, str]] = []
    for chunk_info in candidates:
        _check_cancelled(cancel_event)
        chunk_id = chunk_info["chunk_id"]
        chunk_bounds = [int(chunk_info["window_start"]), int(chunk_info["window_end"])]
        file_rec = uploaded_files.get(chunk_id)
        # Invalidate legacy uploads missing window_bounds (H5 / P2-4)
        reuse_ok = (
            _is_upload_fresh(file_rec)
            and file_rec is not None
            and file_rec.get("window_bounds") == chunk_bounds
        )
        if not reuse_ok:
            mp4_path = _ensure_contained(work_dir / chunk_info["mp4_rel"], work_dir, label="mp4_rel")
            if not mp4_path.is_file():
                raise FileNotFoundError(f"Missing chunk MP4: {mp4_path}; re-run 'prepare'.")
            to_upload.append((chunk_id, chunk_bounds, mp4_path, f"{manifest['game_slug']}_{chunk_id}"))
        else:
            reused_name = file_rec.get("name", chunk_id) if file_rec is not None else chunk_id
            _emit(f"Reusing uploaded file for {chunk_id}: {reused_name}", on_progress)

    # Phase A: Upload all uncached MP4s concurrently so Google transcodes them in parallel
    pending_active: dict[str, tuple[list[int], Path, dict[str, Any]]] = {}
    state_lock = threading.Lock()
    if to_upload:
        workers = min(len(to_upload), max(1, int(upload_workers)))
        if workers > 1:
            _emit(f"Uploading {len(to_upload)} chunk(s) in parallel ({workers} workers)...", on_progress)

        def _upload_one(item: tuple[str, list[int], Path, str]) -> tuple[str, list[int], Path, dict[str, Any], str]:
            _check_cancelled(cancel_event)
            cid, bounds, mp4_p, disp = item
            rec, st_name = _upload_file_only(
                api,
                mp4_p,
                mime_type="video/mp4",
                display_name=disp,
                on_progress=on_progress,
            )
            return cid, bounds, mp4_p, rec, st_name

        def _record_uploaded(cid: str, bounds: list[int], mp4_p: Path, rec: dict[str, Any], st_name: str) -> None:
            if st_name == "FAILED":
                raise RuntimeError(f"Uploaded file {mp4_p.name} entered FAILED state ({rec['name']}).")
            rec["window_bounds"] = bounds
            with state_lock:
                if not st_name or st_name == "ACTIVE":
                    uploaded_files[cid] = rec
                    _write_json_atomic(state_path, state)
                else:
                    pending_active[cid] = (bounds, mp4_p, rec)

        if workers == 1:
            for item in to_upload:
                _record_uploaded(*_upload_one(item))
        else:
            with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="EchoSightUpload") as pool:
                futures = [pool.submit(_upload_one, item) for item in to_upload]
                try:
                    for fut in as_completed(futures):
                        _record_uploaded(*fut.result())
                except BaseException:
                    for fut in futures:
                        fut.cancel()
                    raise

    # Phase B: Batch-poll all PROCESSING files together instead of waiting 5 s per file serially
    poll_s = 1.0
    while pending_active:
        _sleep_interruptible(poll_s, cancel_event)
        poll_s = min(3.0, poll_s + 0.5)
        newly_active: list[str] = []
        for cid, (bounds, mp4_p, rec) in list(pending_active.items()):
            _check_cancelled(cancel_event)
            updated = api.files.get(name=rec["name"])
            st_name = _enum_name(getattr(updated, "state", None))
            if getattr(updated, "uri", None):
                rec["uri"] = str(updated.uri)
            if st_name == "FAILED":
                raise RuntimeError(f"Uploaded file {mp4_p.name} entered FAILED state ({rec['name']}).")
            if not st_name or st_name == "ACTIVE":
                rec["window_bounds"] = bounds
                uploaded_files[cid] = rec
                newly_active.append(cid)
        if newly_active:
            for cid in newly_active:
                pending_active.pop(cid, None)
            _write_json_atomic(state_path, state)
            if pending_active:
                _emit(
                    f"Activated {len(newly_active)} file(s); {len(pending_active)} still processing...",
                    on_progress,
                )

    request_lines: list[str] = []
    submitted_chunk_ids: list[str] = []
    for chunk_info in candidates:
        chunk_id = chunk_info["chunk_id"]
        file_rec = uploaded_files[chunk_id]
        req_obj = build_batch_request_line(
            chunk_info=chunk_info,
            manifest=manifest,
            file_uri=file_rec["uri"],
            mime_type=file_rec.get("mime_type", "video/mp4"),
            model=model,
            video_fps=video_fps,
        )
        request_lines.append(json.dumps(req_obj, ensure_ascii=False))
        submitted_chunk_ids.append(chunk_id)

    jsonl_path = work_dir / "batch_requests.jsonl"
    _write_text_atomic(jsonl_path, "\n".join(request_lines) + "\n")

    uploaded_jsonl = _upload_and_wait_active(
        api,
        jsonl_path,
        mime_type="text/plain",
        display_name=f"{manifest['game_slug']}_batch_requests",
        on_progress=on_progress,
        cancel_event=cancel_event,
    )

    display_name = f"echosight-{manifest['game_slug']}-{dt.datetime.now(dt.UTC).strftime('%Y%m%d-%H%M%S')}"
    batch_job = api.batches.create(
        model=model,
        src=uploaded_jsonl["name"],
        config={"display_name": display_name},
    )

    job_name = str(batch_job.name)
    job_entry = {
        "job_name": job_name,
        "model": model,
        "video_fps": float(video_fps),
        "display_name": display_name,
        "batch_input_file_name": uploaded_jsonl["name"],
        "chunk_ids": submitted_chunk_ids,
        "created_utc": _utc_now_iso(),
        "state": _enum_name(getattr(batch_job, "state", None)) or "JOB_STATE_PENDING",
        "collected": False,
    }
    jobs.append(job_entry)
    state["job_name"] = job_name
    state["batch_input_file_name"] = uploaded_jsonl["name"]
    state["model"] = model
    state["video_fps"] = float(video_fps)
    state["submitted_chunks"] = submitted_chunk_ids
    state["updated_utc"] = _utc_now_iso()
    _write_json_atomic(state_path, state)

    _emit(
        f"Submitted batch job {job_name} for {len(submitted_chunk_ids)} chunk(s) "
        f"(model={model}, video_fps={video_fps}) -> {state_path}",
        on_progress,
    )
    return state


# ---------------------------------------------------------------------------
# Subcommand 3: collect
# ---------------------------------------------------------------------------


def _extract_response_text(result_row: dict[str, Any]) -> str | None:
    response = result_row.get("response")
    if not isinstance(response, dict):
        return None
    candidates = response.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        return None
    content = candidates[0].get("content") if isinstance(candidates[0], dict) else None
    parts = content.get("parts") if isinstance(content, dict) else None
    if not isinstance(parts, list):
        return None

    chunks: list[str] = []
    for part in parts:
        if not isinstance(part, dict):
            continue
        if part.get("thought") is True:
            continue
        text = part.get("text")
        if isinstance(text, str):
            chunks.append(text)
    return "".join(chunks).strip() if chunks else None


def _downsample_idle_rows(rows: list[dict[str, Any]], max_idle_ratio: float) -> list[dict[str, Any]]:
    if max_idle_ratio >= 1.0 or not rows:
        return rows
    if max_idle_ratio <= 0.0:
        return [r for r in rows if not r["meta"]["is_idle"]]

    active_rows = [r for r in rows if not r["meta"]["is_idle"]]
    idle_rows = [r for r in rows if r["meta"]["is_idle"]]
    if not idle_rows:
        return rows
    if not active_rows:
        return idle_rows

    max_idle_allowed = int((len(active_rows) * max_idle_ratio) / (1.0 - max_idle_ratio))
    if len(idle_rows) <= max_idle_allowed:
        return rows
    if max_idle_allowed <= 0:
        return active_rows

    keep_indices: set[int] = {
        int(i * len(idle_rows) / max_idle_allowed) for i in range(max_idle_allowed)
    }
    kept_idle = {idle_rows[i]["meta"]["window_idx"] for i in keep_indices if i < len(idle_rows)}
    return [r for r in rows if not r["meta"]["is_idle"] or r["meta"]["window_idx"] in kept_idle]


def _extract_usage_metadata(result_row: dict[str, Any]) -> dict[str, int]:
    """Extract token usage counts from a Batch response row if present (P2-2)."""
    response = result_row.get("response")
    if not isinstance(response, dict):
        return {}
    usage = response.get("usageMetadata")
    if not isinstance(usage, dict):
        return {}
    out: dict[str, int] = {}
    for key in ("promptTokenCount", "candidatesTokenCount", "thoughtsTokenCount", "totalTokenCount"):
        val = usage.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            out[key] = int(val)
    return out


def _downscale_referenced_frames(
    *,
    session_dir: Path,
    work_dir: Path,
    tick_by_window: dict[int, TickRecord],
    referenced_indices: Iterable[int],
    out_subdir: str = "frames_720p",
) -> int:
    """Downscale ONLY referenced frames (target + 3 history frames) to 1280x720 atomically (P0-4)."""
    try:
        import cv2
        import numpy as np
    except ImportError as exc:
        raise RuntimeError(
            "opencv-python and numpy are required for --downscale-720p."
        ) from exc

    out_dir = _ensure_contained(work_dir / out_subdir, work_dir, label="frames_720p")
    out_dir.mkdir(parents=True, exist_ok=True)
    encode_params = jpeg_encode_params(cv2, 90)
    written = 0

    for idx in sorted(set(referenced_indices)):
        dst = out_dir / f"{idx:06d}.jpg"
        if dst.exists() and dst.stat().st_size > 0:
            continue
        tick = tick_by_window.get(idx)
        if tick is not None:
            if not tick.frame_rel:
                continue
            rel = tick.frame_rel
        else:
            rel = f"frames/{idx:06d}.jpg"
        src = _ensure_contained(session_dir / rel, session_dir, label="frame_rel")
        if not src.is_file():
            continue
        raw = np.fromfile(str(src), dtype=np.uint8)
        img = cv2.imdecode(raw, cv2.IMREAD_COLOR) if raw.size > 0 else None
        if img is None:
            continue
        h, w = img.shape[:2]
        if w != TARGET_STUDENT_WIDTH or h != TARGET_STUDENT_HEIGHT:
            img = cv2.resize(img, (TARGET_STUDENT_WIDTH, TARGET_STUDENT_HEIGHT), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", img, encode_params)
        if ok:
            fd, tmp_name = tempfile.mkstemp(prefix=f".{dst.name}.", suffix=".tmp", dir=str(out_dir))
            tmp_path = Path(tmp_name)
            try:
                with os.fdopen(fd, "wb") as fh:
                    fh.write(buf.tobytes())
                _replace_with_retry(tmp_path, dst)
                written += 1
            except Exception:
                tmp_path.unlink(missing_ok=True)
                raise

    return written


def _cleanup_remote_files(
    client: Any,
    state: dict[str, Any],
    collected_jobs: Sequence[dict[str, Any]],
    *,
    protected_chunk_ids: set[str] | None = None,
    on_progress: ProgressCallback | None = None,
) -> int:
    """Delete uploaded Files API artifacts for collected jobs only, preserving in-flight & retryable chunks (M3/H-15)."""
    deleted = 0
    uploaded_files: dict[str, dict[str, Any]] = state.get("uploaded_files", {})
    collected_names = {str(j.get("job_name")) for j in collected_jobs if j.get("job_name")}

    # Chunks still needed by uncollected/in-flight jobs or retry_list must NOT be deleted
    in_flight_chunks: set[str] = set(protected_chunk_ids or ())
    in_flight_inputs: set[str] = set()
    for job in state.get("jobs", []):
        jname = str(job.get("job_name") or "")
        if not job.get("collected") and jname not in collected_names:
            in_flight_chunks.update(str(cid) for cid in job.get("chunk_ids", []))
            if job.get("batch_input_file_name"):
                in_flight_inputs.add(str(job["batch_input_file_name"]))

    to_delete: list[str] = []
    chunks_to_drop: set[str] = set()
    for job in collected_jobs:
        if job.get("batch_input_file_name"):
            inp = str(job["batch_input_file_name"])
            if inp not in in_flight_inputs:
                to_delete.append(inp)
        if job.get("result_file_name"):
            to_delete.append(str(job["result_file_name"]))
        for cid in job.get("chunk_ids", []):
            cid_str = str(cid)
            if cid_str not in in_flight_chunks:
                rec = uploaded_files.get(cid_str)
                if rec and rec.get("name"):
                    to_delete.append(str(rec["name"]))
                    chunks_to_drop.add(cid_str)

    seen: set[str] = set()
    for file_name in to_delete:
        if not file_name or file_name in seen:
            continue
        seen.add(file_name)
        try:
            client.files.delete(name=file_name)
            deleted += 1
        except Exception as exc:
            safe_err = _sanitize_error_text(exc)
            _emit(f"Warning: failed to delete remote file {file_name}: {safe_err}", on_progress, is_error=True)

    for cid_str in chunks_to_drop:
        uploaded_files.pop(cid_str, None)
    for job in collected_jobs:
        if job.get("batch_input_file_name") in seen:
            job["batch_input_file_name"] = None
    if state.get("batch_input_file_name") in seen:
        state["batch_input_file_name"] = None
    return deleted


def validate_distill_work_dir(
    work_dir: Path,
    *,
    raw_data_root: Path | None = None,
    session_dir: Path | None = None,
) -> tuple[bool, str]:
    """Return ``(is_safe, reason)`` ensuring *work_dir* is not inside a raw session or ``frames/`` folder."""
    resolved = work_dir.resolve()
    if resolved == resolved.parent:
        return False, f"Work Directory cannot be a filesystem root:\n{resolved}"
    if resolved.name.lower() == "frames":
        return (
            False,
            f"Work Directory cannot be a 'frames' folder:\n{resolved}\n\n"
            "Choose a separate folder under your formatted/distill directory.",
        )
    for marker in ("meta.json", "ticks.jsonl"):
        if (resolved / marker).is_file():
            return (
                False,
                f"Work Directory appears to be a raw session folder (found {marker}):\n{resolved}\n\n"
                "Choose a separate folder under your formatted/distill directory.",
            )
    if session_dir is not None:
        s_res = session_dir.resolve()
        if resolved == s_res or resolved.is_relative_to(s_res):
            return (
                False,
                f"Work Directory cannot be inside the raw Session Directory:\n{resolved}\n\n"
                "Choose a separate folder under your formatted/distill directory.",
            )
    if raw_data_root is not None:
        r_res = raw_data_root.resolve()
        if resolved == r_res or resolved.is_relative_to(r_res):
            return (
                False,
                f"Work Directory cannot be inside your raw data root ({r_res}):\n{resolved}\n\n"
                "Choose a separate folder under your formatted/distill directory.",
            )
    return True, ""


def clear_distill_work_dir(
    work_dir: Path,
    *,
    backup_train_jsonl: bool = True,
) -> dict[str, Any]:
    """Remove prepared chunks and batch state from *work_dir* without touching raw sessions.

    Non-empty ``train_gemma4.jsonl`` / ``train_gemma4_local.jsonl`` files are backed up with a
    timestamped ``.backup_*.jsonl`` suffix when *backup_train_jsonl* is True so paid annotations
    cannot be wiped accidentally.
    """
    resolved = work_dir.resolve()
    if not resolved.exists() or not resolved.is_dir():
        return {"removed_files": 0, "freed_mb": 0.0, "backups": []}
    if resolved == resolved.parent:
        raise ValueError(f"Refusing to clear filesystem root: {resolved}")

    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    removed_files = 0
    freed_bytes = 0
    backups: list[str] = []

    def _remove_file(p: Path) -> None:
        nonlocal removed_files, freed_bytes
        if not p.is_file():
            return
        try:
            sz = p.stat().st_size
            p.unlink()
            removed_files += 1
            freed_bytes += sz
        except OSError:
            pass

    chunks_dir = resolved / "chunks"
    if chunks_dir.is_dir():
        for mp4 in list(chunks_dir.glob("*.mp4")):
            _remove_file(mp4)
        try:
            if not any(chunks_dir.iterdir()):
                chunks_dir.rmdir()
        except OSError:
            pass

    frames_720p = resolved / "frames_720p"
    if frames_720p.is_dir():
        for fp in list(frames_720p.rglob("*")):
            if fp.is_file():
                try:
                    freed_bytes += fp.stat().st_size
                    removed_files += 1
                except OSError:
                    pass
        shutil.rmtree(frames_720p, ignore_errors=True)

    for fname in ("chunks_manifest.json", "batch_requests.jsonl", "batch_state.json", "retry_chunks.txt"):
        _remove_file(resolved / fname)
    for out_f in list(resolved.glob("batch_output_*.jsonl")):
        _remove_file(out_f)

    for train_name in ("train_gemma4.jsonl", "train_gemma4_local.jsonl"):
        tp = resolved / train_name
        if not tp.is_file():
            continue
        try:
            sz = tp.stat().st_size
        except OSError:
            continue
        if backup_train_jsonl and sz > 0:
            stem = train_name[:-6] if train_name.endswith(".jsonl") else train_name
            bak = resolved / f"{stem}.backup_{stamp}.jsonl"
            counter = 1
            while bak.exists():
                bak = resolved / f"{stem}.backup_{stamp}_{counter}.jsonl"
                counter += 1
            _replace_with_retry(tp, bak)
            backups.append(bak.name)
        else:
            _remove_file(tp)

    return {
        "removed_files": removed_files,
        "freed_mb": round(freed_bytes / (1024.0 * 1024.0), 2),
        "backups": backups,
    }


def check_mic_narration_interlock(
    manifest: dict[str, Any] | None,
    *,
    include_mic_enabled: bool,
) -> tuple[str, str]:
    """Validate Think-Aloud mic narration toggle vs prepared ``chunks_manifest.json``.

    Returns ``(action, message)`` where *action* is ``"ok"``, ``"block"``, or ``"confirm"``.
    """
    if not isinstance(manifest, dict):
        return "ok", ""

    from echosight.mic_transcribe import has_mic_narration_source

    manifest_has_mic = bool(manifest.get("include_mic_narration", False))
    tx_count = int(manifest.get("mic_transcript_count", 0) or 0)

    session_dirs: list[Path] = []
    raw_multi = manifest.get("session_dirs")
    if isinstance(raw_multi, list):
        for item in raw_multi:
            if item:
                session_dirs.append(Path(str(item)))
    raw_single = manifest.get("session_dir")
    if raw_single:
        p = Path(str(raw_single))
        if p not in session_dirs:
            session_dirs.append(p)

    source_has_mic = any(s.is_dir() and has_mic_narration_source(s) for s in session_dirs)

    if include_mic_enabled and not manifest_has_mic:
        return (
            "block",
            "Think-Aloud narration is enabled, but these chunks were prepared WITHOUT transcripts.\n\n"
            "Click 'Clear Chunks' and re-run '1. Prepare Chunks' (or turn the Think-Aloud switch OFF "
            "to submit without narration).",
        )
    if include_mic_enabled and manifest_has_mic and tx_count == 0 and source_has_mic:
        return (
            "confirm",
            "This session has recorded Think-Aloud PTT audio, but chunks_manifest.json has 0 transcripts "
            "(local ASR may be unavailable or returned no text).\n\n"
            "Submit WITHOUT narration hints anyway?",
        )
    if not include_mic_enabled and source_has_mic:
        return (
            "confirm",
            "This session has recorded Think-Aloud PTT audio, but the Think-Aloud switch is currently OFF.\n\n"
            "Submit WITHOUT narration hints anyway?",
        )
    return "ok", ""


def collect_batch(
    work_dir: Path,
    *,
    poll: bool = False,
    poll_interval_s: int = DEFAULT_POLL_INTERVAL_S,
    cleanup: bool = False,
    downscale_720p: bool = False,
    max_idle_ratio: float = DEFAULT_MAX_IDLE_RATIO,
    allow_cloud: bool = True,
    api_key: str | None = None,
    client: Any | None = None,
    on_progress: ProgressCallback | None = None,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    """Poll batch job(s), validate JSONL output with Pydantic, join verbatim actions, and export train_gemma4.jsonl."""
    work_dir = work_dir.resolve()
    manifest = _load_json(work_dir / "chunks_manifest.json")
    if not isinstance(manifest, dict):
        raise FileNotFoundError(f"Missing chunks_manifest.json in {work_dir}")
    state_path = work_dir / "batch_state.json"
    state = _load_json(state_path)
    if not isinstance(state, dict) or not (state.get("job_name") or state.get("jobs")):
        raise FileNotFoundError(f"Missing job_name in {state_path}; run 'submit' first.")

    jobs: list[dict[str, Any]] = state.setdefault("jobs", [])
    if not jobs and state.get("job_name"):
        jobs.append(
            {
                "job_name": str(state["job_name"]),
                "batch_input_file_name": state.get("batch_input_file_name"),
                "chunk_ids": list(state.get("submitted_chunks", [])),
                "state": state.get("last_state", "JOB_STATE_PENDING"),
                "collected": False,
            }
        )

    remote_jobs = [j for j in jobs if j.get("backend") != "local"]
    # Hard code-level isolation (F-01): never initialize Gemini client, poll, or cleanup when allow_cloud=False
    if not allow_cloud:
        uncollected_remote = [j for j in remote_jobs if not j.get("collected")]
        if uncollected_remote:
            _emit(
                f"Local mode (allow_cloud=False): skipping {len(uncollected_remote)} uncollected cloud job(s).",
                on_progress,
            )
        pending_jobs: list[dict[str, Any]] = []
        poll = False
        cleanup = False
        api: Any | None = None
    else:
        pending_jobs = [j for j in remote_jobs if not j.get("collected")]
        if not pending_jobs and remote_jobs:
            latest_remote = remote_jobs[-1]
            if str(latest_remote.get("state") or "") not in BATCH_TERMINAL_STATES:
                pending_jobs = [latest_remote]
        api = (client or _make_genai_client(api_key=api_key)) if (pending_jobs or cleanup) else None

    newly_collected: list[dict[str, Any]] = []
    still_pending: list[dict[str, Any]] = []
    failed_jobs: list[tuple[dict[str, Any], str, str]] = []

    for job_entry in pending_jobs:
        jname = str(job_entry["job_name"])
        while True:
            _check_cancelled(cancel_event)
            job = api.batches.get(name=jname)
            state_name = _enum_name(getattr(job, "state", None))
            _emit(f"Batch {jname}: {state_name}", on_progress)
            if state_name in BATCH_TERMINAL_STATES or not poll:
                break
            _sleep_interruptible(max(1, poll_interval_s), cancel_event)

        job_entry["state"] = state_name
        state["last_state"] = state_name
        state["updated_utc"] = _utc_now_iso()

        if state_name not in BATCH_TERMINAL_STATES:
            still_pending.append(job_entry)
            continue

        if state_name not in BATCH_SUCCESS_STATES:
            err = getattr(job, "error", None)
            err_str = _sanitize_error_text(err, secret=api_key) if err else "no error detail"
            state["last_error"] = err_str
            job_entry["completed_utc"] = _utc_now_iso()
            job_entry["collected"] = True
            failed_jobs.append((job_entry, state_name, err_str))
            continue

        dest = getattr(job, "dest", None)
        result_file_name = getattr(dest, "file_name", None) if dest is not None else None
        if not result_file_name:
            raise RuntimeError(f"Batch job {jname} ended with {state_name} but dest.file_name is empty.")

        _emit(f"Downloading batch output {result_file_name}...", on_progress)
        raw_bytes = api.files.download(file=result_file_name)
        raw_text = raw_bytes.decode("utf-8") if isinstance(raw_bytes, (bytes, bytearray)) else str(raw_bytes)
        raw_out_path = work_dir / f"batch_output_{_sanitize_filename(jname)}.jsonl"
        _write_text_atomic(raw_out_path, raw_text)
        job_entry["result_file_name"] = result_file_name
        job_entry["output_file"] = raw_out_path.name
        job_entry["completed_utc"] = _utc_now_iso()
        job_entry["collected"] = True
        newly_collected.append(job_entry)
        # Flush state immediately after each downloaded job so mid-loop errors never lose progress (M2)
        _write_json_atomic(state_path, state)

    if still_pending and not newly_collected and not failed_jobs:
        _write_json_atomic(state_path, state)
        return {
            "status": "pending",
            "state": still_pending[-1]["state"],
            "job_name": still_pending[-1]["job_name"],
        }

    if failed_jobs and not newly_collected and not any(
        (work_dir / f"batch_output_{_sanitize_filename(str(j['job_name']))}.jsonl").exists() for j in jobs
    ):
        _write_json_atomic(state_path, state)
        failed_chunks = sorted({str(cid) for j, _, _ in failed_jobs for cid in j.get("chunk_ids", [])})
        _write_text_atomic(work_dir / "retry_chunks.txt", "\n".join(failed_chunks) + ("\n" if failed_chunks else ""))
        j_fail, st_fail, err_fail = failed_jobs[-1]
        raise RuntimeError(f"Batch job {j_fail['job_name']} ended with state {st_fail}: {err_fail}")

    chunk_by_id: dict[str, dict[str, Any]] = {c["chunk_id"]: c for c in manifest.get("chunks", [])}
    all_submitted_ids: set[str] = set(state.get("submitted_chunks", []))
    for job_entry in jobs:
        all_submitted_ids.update(job_entry.get("chunk_ids", []))

    # Only read batch_output_*.jsonl files belonging to jobs in this session's state (H5),
    # ordered oldest -> newest by completion/creation time so newer collected retries always
    # overwrite older outputs in hybrid cloud+local runs (M1 / F-08).
    ordered_candidates: list[tuple[tuple[str, int], dict[str, Any], Path]] = []
    seen_paths: set[Path] = set()
    for orig_idx, job_entry in enumerate(jobs):
        out_name = job_entry.get("output_file") or f"batch_output_{_sanitize_filename(str(job_entry.get('job_name', '')))}.jsonl"
        p = _ensure_contained(work_dir / str(out_name), work_dir, label="output_file")
        if p.exists() and p not in seen_paths:
            sort_ts = str(job_entry.get("completed_utc") or job_entry.get("created_utc") or "")
            ordered_candidates.append(((sort_ts, orig_idx), job_entry, p))
            seen_paths.add(p)
    ordered_candidates.sort(key=lambda item: item[0])
    ordered_output_paths: list[tuple[dict[str, Any], Path]] = [(je, p) for _sk, je, p in ordered_candidates]

    latest_job_pos_by_chunk: dict[str, int] = {}
    for pos, (je, _p) in enumerate(ordered_output_paths):
        for cid in je.get("chunk_ids", []):
            latest_job_pos_by_chunk[str(cid)] = pos

    latest_out_path = ordered_output_paths[-1][1] if ordered_output_paths else None
    seen_ok_all: set[str] = set()
    retry_keys_latest: set[str] = set()
    # Keyed by (session_dir_str, window_idx) so multi-session batches never collide on window_idx
    annotations_by_key: dict[tuple[str, int], tuple[str, TargetAnnotation, str]] = {}
    covered_by_chunk: dict[str, set[int]] = {}
    total_usage: dict[str, int] = {
        "promptTokenCount": 0,
        "candidatesTokenCount": 0,
        "thoughtsTokenCount": 0,
        "totalTokenCount": 0,
    }

    for job_pos, (job_entry, out_path) in enumerate(ordered_output_paths):
        is_latest = out_path == latest_out_path
        job_teacher_model = str(job_entry.get("model") or state.get("model") or DEFAULT_MODEL)
        src_text = out_path.read_text(encoding="utf-8")
        job_usage: dict[str, int] = {
            "promptTokenCount": 0,
            "candidatesTokenCount": 0,
            "thoughtsTokenCount": 0,
            "totalTokenCount": 0,
        }
        for line_no, raw_line in enumerate(src_text.splitlines(), start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                if is_latest:
                    _emit(f"Warning: malformed output JSONL line {line_no}: {exc}", on_progress, is_error=True)
                continue

            row_usage = _extract_usage_metadata(row)
            for uk, uv in row_usage.items():
                job_usage[uk] = job_usage.get(uk, 0) + uv
                total_usage[uk] = total_usage.get(uk, 0) + uv

            chunk_key = str(row.get("key") or "")
            is_chunk_latest = is_latest or latest_job_pos_by_chunk.get(chunk_key) == job_pos
            if row.get("error"):
                if is_chunk_latest:
                    _emit(f"Warning: chunk {chunk_key} returned error: {_sanitize_error_text(row['error'])}", on_progress, is_error=True)
                    if chunk_key:
                        retry_keys_latest.add(chunk_key)
                continue

            text_payload = _extract_response_text(row)
            if not text_payload:
                if is_chunk_latest:
                    _emit(f"Warning: chunk {chunk_key} returned empty response text.", on_progress, is_error=True)
                    if chunk_key:
                        retry_keys_latest.add(chunk_key)
                continue

            try:
                parsed = ChunkAnnotationResponse.model_validate_json(text_payload)
            except ValidationError as exc:
                if is_chunk_latest:
                    _emit(f"Warning: chunk {chunk_key} failed Pydantic validation: {exc}", on_progress, is_error=True)
                    if chunk_key:
                        retry_keys_latest.add(chunk_key)
                continue

            chunk_meta = chunk_by_id.get(chunk_key)
            if chunk_meta is None:
                if is_chunk_latest:
                    _emit(f"Warning: unexpected chunk key in batch output: {chunk_key}", on_progress, is_error=True)
                continue
            if parsed.chunk_id != chunk_key:
                if is_chunk_latest:
                    _emit(
                        f"Warning: chunk_id mismatch for key {chunk_key} (got {parsed.chunk_id!r}); queueing retry.",
                        on_progress,
                        is_error=True,
                    )
                    retry_keys_latest.add(chunk_key)
                continue

            chunk_session_dir = str(chunk_meta.get("session_dir") or manifest["session_dir"])
            allowed_windows = {int(t["window_idx"]) for t in chunk_meta["targets"]}
            valid_count = 0
            row_cov: set[int] = set()
            chunk_cov = covered_by_chunk.setdefault(chunk_key, set())
            for ann in parsed.annotations:
                if ann.window_idx not in allowed_windows:
                    continue
                # Newest output file always overwrites older outputs (M1 / F-08)
                annotations_by_key[(chunk_session_dir, ann.window_idx)] = (chunk_key, ann, job_teacher_model)
                row_cov.add(ann.window_idx)
                chunk_cov.add(ann.window_idx)
                valid_count += 1

            if valid_count == 0:
                if is_chunk_latest:
                    retry_keys_latest.add(chunk_key)
            else:
                # Track completeness per chunk's latest attempt as well as union coverage (M1 / F-08)
                missing_wins = allowed_windows - chunk_cov
                latest_missing = allowed_windows - row_cov
                if missing_wins or (is_chunk_latest and latest_missing):
                    if is_chunk_latest:
                        miss_n = len(missing_wins) if missing_wins else len(latest_missing)
                        _emit(
                            f"Warning: chunk {chunk_key} missing {miss_n}/{len(allowed_windows)} "
                            f"target window(s); queueing retry.",
                            on_progress,
                            is_error=True,
                        )
                        retry_keys_latest.add(chunk_key)
                else:
                    seen_ok_all.add(chunk_key)
                    retry_keys_latest.discard(chunk_key)

        if any(job_usage.values()):
            job_entry["usage_metadata"] = job_usage

    if any(total_usage.values()):
        state["usage_metadata"] = total_usage

    retry_list = sorted(retry_keys_latest | (all_submitted_ids - seen_ok_all))
    _write_text_atomic(
        work_dir / "retry_chunks.txt",
        ("\n".join(retry_list) + "\n") if retry_list else "",
    )

    is_multi = bool(manifest.get("multi_session"))
    session_ticks_cache: dict[str, dict[int, TickRecord]] = {}
    session_meta_cache: dict[str, dict[str, Any]] = {}
    session_wav_readers: dict[str, Any] = {}

    def _get_session_context(sdir_str: str) -> tuple[dict[int, TickRecord], dict[str, Any], Any]:
        if sdir_str not in session_ticks_cache:
            sdir = Path(sdir_str)
            s_meta = load_session_meta(sdir)
            s_ticks = load_ticks(sdir)
            session_meta_cache[sdir_str] = s_meta
            session_ticks_cache[sdir_str] = {t.window_idx: t for t in s_ticks}
            reader = None
            try:
                from echosight.wav_utils import _SegmentedWavReader

                r = _SegmentedWavReader(sdir, s_meta)
                if r.segment_count > 0:
                    reader = r
                else:
                    r.close()
            except Exception:
                reader = None
            session_wav_readers[sdir_str] = reader
        return session_ticks_cache[sdir_str], session_meta_cache[sdir_str], session_wav_readers[sdir_str]

    sft_rows: list[dict[str, Any]] = []
    skipped_stale = 0
    referenced_by_session: dict[str, tuple[str, set[int]]] = {}

    try:
        for sdir_str, w_idx in sorted(annotations_by_key):
            chunk_key, ann, teacher_model = annotations_by_key[(sdir_str, w_idx)]
            tick_by_window, s_meta, wav_reader = _get_session_context(sdir_str)
            tick = tick_by_window.get(w_idx)
            if tick is None:
                continue
            if tick.stale_dxgi:
                skipped_stale += 1
                continue

            chunk_meta = chunk_by_id.get(chunk_key, {})
            game = str(chunk_meta.get("game") or s_meta.get("game") or manifest["game"])
            tag = str(chunk_meta.get("tag") or s_meta.get("tag") or manifest["tag"])
            audio_filename = str(s_meta.get("audio_filename") or manifest.get("audio_filename") or "audio_stereo.wav")
            audio_sample_rate = (
                wav_reader.sample_rate
                if wav_reader is not None
                else int(s_meta.get("audio_sample_rate") or manifest.get("audio_sample_rate", 96000))
            )

            # Native Gemma 4 format (P0-1): system stays free of literal <|think|>
            system_prompt = f"You are EchoSight, an autonomous {game} agent."
            session_key = str(chunk_meta.get("session_key") or "")
            frame_prefix = f"frames_720p/{session_key}" if (is_multi and session_key) else "frames_720p"

            history_indices = [max(0, w_idx - offset) for offset in (3, 2, 1, 0)]
            image_refs = [{"type": "image", "path": f"{frame_prefix}/{i:06d}.jpg"} for i in history_indices]
            if wav_reader is not None:
                audio_ref = wav_reader.resolve_slice_ref(
                    tick.audio_sample_start,
                    tick.audio_sample_end,
                    fallback_filename=audio_filename,
                )
            else:
                audio_ref = {
                    "type": "audio_slice",
                    "path": audio_filename,
                    "sample_start": tick.audio_sample_start,
                    "sample_end": tick.audio_sample_end,
                    "sample_rate": audio_sample_rate,
                }
            thought_clean = ann.thought.strip()
            event_type = ann.event_type.strip()
            event_category = EVENT_TYPE_TO_CATEGORY.get(event_type, "")
            needs_thought_flag = bool(ann.needs_thought) and ann.threat_level.strip().upper() != "T4"
            thought_source = _compute_thought_source(chunk_meta, tick.t_start, tick.t_end)

            sft_rows.append(
                {
                    "system": system_prompt,
                    "user": [*image_refs, audio_ref, {"type": "text", "text": f"Tag: {tag}."}],
                    "assistant": format_gemma4_thought_assistant(thought_clean, tick.action_token),
                    "meta": {
                        "window_idx": w_idx,
                        "chunk_id": chunk_key,
                        "session_dir": sdir_str,
                        "ui_mode": ann.ui_mode.strip(),
                        "event_type": event_type,
                        "event_category": event_category,
                        "threat_level": ann.threat_level.strip().upper(),
                        "audio_cue": bool(ann.audio_cue),
                        "needs_thought": needs_thought_flag,
                        "thought_source": thought_source,
                        "teacher_model": teacher_model,
                        "game": game,
                        "tag": tag,
                        "is_idle": tick.is_idle,
                        "frame_t": tick.frame_t,
                        "t_start": tick.t_start,
                        "t_end": tick.t_end,
                        "enable_thinking": needs_thought_flag,
                    },
                }
            )
    finally:
        for r in session_wav_readers.values():
            if r is not None:
                r.close()

    final_rows = _downsample_idle_rows(sft_rows, max_idle_ratio=max_idle_ratio)
    train_path = work_dir / "train_gemma4.jsonl"
    _write_text_atomic(
        train_path,
        "\n".join(json.dumps(r, ensure_ascii=False) for r in final_rows) + ("\n" if final_rows else ""),
    )

    downscaled_count = 0
    if downscale_720p and final_rows:
        _emit("Downscaling referenced target + history frames to 1280x720...", on_progress)
        for row in final_rows:
            sdir_str = str(row["meta"].get("session_dir") or manifest["session_dir"])
            chunk_meta = chunk_by_id.get(str(row["meta"].get("chunk_id") or ""), {})
            session_key = str(chunk_meta.get("session_key") or "")
            out_subdir = f"frames_720p/{session_key}" if (is_multi and session_key) else "frames_720p"
            _, ref_set = referenced_by_session.setdefault(sdir_str, (out_subdir, set()))
            w_idx = int(row["meta"]["window_idx"])
            for offset in (3, 2, 1, 0):
                ref_set.add(max(0, w_idx - offset))
        for sdir_str, (out_subdir, ref_set) in referenced_by_session.items():
            tick_map = session_ticks_cache.get(sdir_str) or {t.window_idx: t for t in load_ticks(Path(sdir_str))}
            downscaled_count += _downscale_referenced_frames(
                session_dir=Path(sdir_str),
                work_dir=work_dir,
                tick_by_window=tick_map,
                referenced_indices=ref_set,
                out_subdir=out_subdir,
            )

    # Allow --cleanup to delete remote files for succeeded collected jobs while protecting retry_list (H-15)
    deleted_remote = 0
    if allow_cloud and cleanup and api is not None:
        jobs_to_clean = [
            j
            for j in (newly_collected if newly_collected else [j for j in remote_jobs if j.get("collected")])
            if str(j.get("state") or "") in BATCH_SUCCESS_STATES
        ]
        if jobs_to_clean:
            _emit("Cleaning up remote Files API artifacts for collected job(s)...", on_progress)
            deleted_remote = _cleanup_remote_files(
                api,
                state,
                collected_jobs=jobs_to_clean,
                protected_chunk_ids=set(retry_list),
                on_progress=on_progress,
            )

    # Mark any local jobs as collected once merged into train_gemma4.jsonl
    for j in jobs:
        if j.get("backend") == "local" and not j.get("collected"):
            j["collected"] = True

    _write_json_atomic(state_path, state)

    idle_kept = sum(1 for r in final_rows if r["meta"]["is_idle"])
    idle_pct = (100.0 * idle_kept / len(final_rows)) if final_rows else 0.0
    raw_event_counts: dict[str, int] = {}
    for r in final_rows:
        et = str(r["meta"].get("event_type") or "")
        if et:
            raw_event_counts[et] = raw_event_counts.get(et, 0) + 1
    event_type_counts = dict(sorted(raw_event_counts.items(), key=lambda kv: (-kv[1], kv[0])))

    _emit(
        f"Collected {len(final_rows)} training row(s) (idle={idle_kept} [{idle_pct:.1f}%], "
        f"skipped_stale={skipped_stale}, retry_chunks={len(retry_list)}) -> {train_path}",
        on_progress,
    )
    if event_type_counts:
        top_tags = ", ".join(f"{k}={v}" for k, v in list(event_type_counts.items())[:8])
        _emit(f"Event tags ({len(event_type_counts)} unique): {top_tags}", on_progress)
    if downscale_720p:
        _emit(f"Downscaled {downscaled_count} new referenced frame(s) -> {work_dir / 'frames_720p'}", on_progress)
    if cleanup:
        _emit(f"Deleted {deleted_remote} remote Files API artifact(s).", on_progress)

    return {
        "status": "partial" if failed_jobs else "succeeded",
        "failed_jobs": len(failed_jobs),
        "rows_exported": len(final_rows),
        "idle_rows": idle_kept,
        "event_type_counts": event_type_counts,
        "retry_chunks": retry_list,
        "downscaled_frames": downscaled_count,
        "deleted_remote": deleted_remote,
        "usage_metadata": total_usage if any(total_usage.values()) else {},
        "train_path": str(train_path),
    }


# ---------------------------------------------------------------------------
# Local OpenAI-Compatible Teacher Distillation (llama-server / Unsloth Studio)
# ---------------------------------------------------------------------------


def _strip_json_fences(text: str) -> str:
    """Strip optional markdown ```json ... ``` wrappers emitted by some local servers."""
    s = text.strip()
    if s.startswith("```"):
        lines = s.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        s = "\n".join(lines).strip()
    return s


def _encode_frame_data_url(jpeg_path: Path, *, max_width: int = TARGET_STUDENT_WIDTH) -> str | None:
    """Read a frame JPEG (downscaling if wider than max_width) and return a base64 data URL."""
    if not jpeg_path.is_file():
        return None
    raw_bytes = jpeg_path.read_bytes()
    dims = _probe_jpeg_dimensions(jpeg_path)
    if dims is not None and dims[0] > max_width:
        try:
            import cv2
            import numpy as np

            arr = np.frombuffer(raw_bytes, dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if img is not None:
                h, w = img.shape[:2]
                if w > max_width:
                    scale = max_width / float(w)
                    resized = cv2.resize(img, (max_width, max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
                    ok, enc = cv2.imencode(".jpg", resized, jpeg_encode_params(cv2, 85))
                    if ok:
                        raw_bytes = enc.tobytes()
        except Exception:
            pass
    b64 = base64.b64encode(raw_bytes).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _filter_event_summary_for_targets(
    event_summary: str,
    target_windows: Sequence[int],
    *,
    window_pad: int = 25,
) -> str:
    """Keep causal event-summary lines within [min - window_pad, max] of the mini-batch's targets (F-10)."""
    if not event_summary.strip() or not target_windows:
        return event_summary
    lo = min(target_windows) - window_pad
    hi = max(target_windows)
    kept: list[str] = []
    win_re = re.compile(r"\bw(\d+)(?:-w(\d+))?:")
    for line in event_summary.splitlines():
        m = win_re.search(line)
        if not m:
            kept.append(line)
            continue
        w0 = int(m.group(1))
        w1 = int(m.group(2)) if m.group(2) else w0
        if w1 >= lo and w0 <= hi:
            kept.append(line)
    return "\n".join(kept) if kept else "(no notable prior key/pan/scroll events before target window)"


def _build_local_chat_payload(
    *,
    chunk_info: dict[str, Any],
    manifest: dict[str, Any],
    targets: Sequence[dict[str, Any]],
    model: str,
    session_dir: Path,
    tick_by_window: dict[int, TickRecord],
    include_images: bool = True,
    max_image_width: int = TARGET_STUDENT_WIDTH,
) -> dict[str, Any]:
    """Build an OpenAI-compatible /v1/chat/completions payload with strict JSON-schema output."""
    game = str(chunk_info.get("game") or manifest["game"])
    tag = str(chunk_info.get("tag") or manifest["tag"])
    video_hz = int(chunk_info.get("video_hz") or manifest.get("video_hz", 5))
    has_narr = bool(chunk_info.get("mic_narration"))
    system_text = build_teacher_system_instruction(
        game,
        tag,
        has_audio=False,
        has_images=include_images,
        has_mic_narration=has_narr,
    )

    target_indices = [int(t["window_idx"]) for t in targets]
    filtered_summary = _filter_event_summary_for_targets(
        str(chunk_info.get("event_summary") or ""),
        target_indices,
    )
    target_lines = [
        f"- window_idx={t['window_idx']} | video_time={t['local_ts']} (clip_t={t['local_t']:.1f}s)"
        f"{' | IDLE' if t.get('is_idle') else ''}"
        f"{' | CLICK' if t.get('has_click') else ''}"
        f"{' | UI' if t.get('has_ui_key') else ''}"
        for t in targets
    ]
    modality_note = (
        f"Capture rate: {video_hz} Hz (frames shown are the chronological 4-frame history w-3..w "
        "immediately preceding each target window; NO audio attached).\n"
        if include_images
        else f"Capture rate: {video_hz} Hz (text-only pass; NO images or audio attached).\n"
    )
    local_narr_block = ""
    if has_narr:
        from echosight.mic_transcribe import format_narration_prompt_block

        formatted_narr = format_narration_prompt_block(chunk_info.get("mic_narration") or [])
        if formatted_narr:
            local_narr_block = f"{formatted_narr}\n\n"
    user_text = (
        f"Game: {game} | Tag: {tag} | Chunk: {chunk_info['chunk_id']}\n"
        f"{modality_note}"
        f"Stale DXGI frames in chunk: {chunk_info['stale_count']}.\n\n"
        "Compressed 30 Hz input events at or before these targets:\n"
        f"{filtered_summary}\n\n"
        f"{local_narr_block}"
        "Annotate every target window_idx below using ONLY evidence at or before its video_time:\n"
        + "\n".join(target_lines)
    )

    user_parts: list[dict[str, Any]] = []
    if include_images:
        frame_indices: list[int] = []
        seen_idx: set[int] = set()
        for w_idx in target_indices:
            for offset in (3, 2, 1, 0):
                cand = max(0, w_idx - offset)
                if cand not in seen_idx:
                    seen_idx.add(cand)
                    frame_indices.append(cand)
        for f_idx in sorted(frame_indices):
            tick = tick_by_window.get(f_idx)
            if tick is None or not tick.frame_rel:
                continue
            try:
                frame_path = _ensure_contained(session_dir / tick.frame_rel, session_dir, label="frame_rel")
            except ValueError:
                continue
            data_url = _encode_frame_data_url(frame_path, max_width=max_image_width)
            if data_url:
                user_parts.append({"type": "text", "text": f"[Frame w{f_idx}]"})
                user_parts.append({"type": "image_url", "image_url": {"url": data_url}})

    user_parts.append({"type": "text", "text": user_text})

    return {
        "model": model,
        "temperature": 0.2,
        "max_tokens": max(512, 220 * len(targets)),
        "messages": [
            {"role": "system", "content": system_text},
            {"role": "user", "content": user_parts},
        ],
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "chunk_annotations",
                "strict": True,
                "schema": RESPONSE_JSON_SCHEMA,
            },
        },
    }


def _default_local_post(
    url: str,
    payload: dict[str, Any],
    *,
    api_key: str | None = None,
    timeout_s: float = 180.0,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    """POST a chat completion request to a local OpenAI-compatible server via closeable httpx.Client (F-08)."""
    try:
        import httpx
    except ImportError as exc:
        raise RuntimeError("httpx is required for local distillation (pip install httpx).") from exc

    norm_url, insecure_remote_http = validate_endpoint_url(url)
    headers = {"Content-Type": "application/json"}
    key = (api_key or os.environ.get("ECHOSIGHT_LOCAL_API_KEY") or "").strip()
    if insecure_remote_http and key:
        raise RuntimeError(
            f"Blocked insecure remote http:// request with API key to {redact_url(norm_url)} (use https:// or loopback)."
        )
    if key:
        headers["Authorization"] = f"Bearer {key}"

    _check_cancelled(cancel_event)
    done_event = threading.Event()
    timeout = httpx.Timeout(connect=10.0, read=float(timeout_s), write=30.0, pool=10.0)
    with httpx.Client(timeout=timeout) as client:
        watcher: threading.Thread | None = None
        if cancel_event is not None:

            def _watch_cancel() -> None:
                while not done_event.is_set():
                    if cancel_event.wait(0.05):
                        try:
                            client.close()
                        except Exception:
                            pass
                        return

            watcher = threading.Thread(target=_watch_cancel, daemon=True)
            watcher.start()
        try:
            _check_cancelled(cancel_event)
            resp = client.post(norm_url, json=payload, headers=headers)
        except Exception:
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("Operation cancelled by user.") from None
            raise
        finally:
            done_event.set()
            if watcher is not None:
                watcher.join(timeout=0.5)
    resp.raise_for_status()
    data = resp.json()
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object from {redact_url(norm_url)}, got {type(data).__name__}")
    return data


def _extract_openai_chat_text(response_obj: dict[str, Any]) -> tuple[str, dict[str, int]]:
    """Extract assistant content text and normalized usage counts from an OpenAI chat response."""
    usage_raw = response_obj.get("usage")
    usage: dict[str, int] = {}
    if isinstance(usage_raw, dict):
        if isinstance(usage_raw.get("prompt_tokens"), int):
            usage["promptTokenCount"] = usage_raw["prompt_tokens"]
        if isinstance(usage_raw.get("completion_tokens"), int):
            usage["candidatesTokenCount"] = usage_raw["completion_tokens"]
        if isinstance(usage_raw.get("total_tokens"), int):
            usage["totalTokenCount"] = usage_raw["total_tokens"]

    choices = response_obj.get("choices")
    if not isinstance(choices, list) or not choices:
        return "", usage
    msg = choices[0].get("message") if isinstance(choices[0], dict) else None
    if not isinstance(msg, dict):
        return "", usage
    content = msg.get("content")
    if isinstance(content, str):
        return _strip_json_fences(content), usage
    if isinstance(content, list):
        texts = [str(p.get("text") or "") for p in content if isinstance(p, dict) and p.get("type") == "text"]
        return _strip_json_fences("\n".join(texts)), usage
    return "", usage


def distill_local(
    work_dir: Path,
    *,
    base_url: str = DEFAULT_LOCAL_BASE_URL,
    model: str = DEFAULT_LOCAL_MODEL,
    api_key: str | None = None,
    batch_size: int = DEFAULT_LOCAL_BATCH_SIZE,
    max_chunks: int | None = None,
    only_retry: bool = False,
    max_idle_ratio: float = DEFAULT_MAX_IDLE_RATIO,
    downscale_720p: bool = False,
    auto_collect: bool = True,
    include_images: bool = True,
    timeout_s: float = 180.0,
    on_progress: ProgressCallback | None = None,
    cancel_event: threading.Event | None = None,
    http_post: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Distill prepared chunks using a local OpenAI-compatible endpoint (llama-server / Unsloth).

    Batches ``batch_size`` targets per request with strict JSON-schema constrained output,
    writes results into the same ``batch_output_*.jsonl`` + ``batch_state.json`` format used
    by Gemini Batch, and delegates final merge/export to ``collect_batch``.
    """
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")

    work_dir = work_dir.resolve()
    manifest_path = work_dir / "chunks_manifest.json"
    manifest = _load_json(manifest_path)
    if not manifest or not manifest.get("chunks"):
        raise FileNotFoundError(f"Missing or empty {manifest_path}; run 'prepare' first.")

    # Single-player offline safety guardrail applies to local distillation too (F-03)
    _enforce_upload_safety_gate(_collect_manifest_game_tokens(manifest))

    chunks: list[dict[str, Any]] = list(manifest["chunks"])
    if only_retry:
        retry_path = work_dir / "retry_chunks.txt"
        if not retry_path.exists():
            raise FileNotFoundError(f"No {retry_path} found for --retry.")
        retry_keys = {ln.strip() for ln in retry_path.read_text(encoding="utf-8").splitlines() if ln.strip()}
        chunks = [c for c in chunks if c["chunk_id"] in retry_keys]
    if max_chunks is not None:
        if max_chunks <= 0:
            raise ValueError("--max-chunks must be a positive integer.")
        chunks = chunks[:max_chunks]
    if not chunks:
        raise RuntimeError("No chunks selected for local distillation.")

    norm_base, insecure_remote_http = validate_endpoint_url(base_url)
    effective_key = (api_key or os.environ.get("ECHOSIGHT_LOCAL_API_KEY") or "").strip()
    if insecure_remote_http and effective_key:
        raise RuntimeError(
            f"Blocked insecure remote http:// request with API key to {redact_url(norm_base)} "
            "(use https:// or a loopback endpoint)."
        )
    parsed_base = urlsplit(norm_base)
    ep_path = parsed_base.path.rstrip("/")
    if not ep_path.endswith("/chat/completions"):
        ep_path = f"{ep_path}/chat/completions"
    endpoint = urlunsplit((parsed_base.scheme, parsed_base.netloc, ep_path, parsed_base.query, ""))
    sanitized_endpoint = redact_url(endpoint)

    post_fn = http_post or _default_local_post
    teacher_label = model if model.startswith("local/") else f"local/{model}"
    run_id = f"{dt.datetime.now(dt.UTC).strftime('%Y%m%dT%H%M%S_%fZ')}_{uuid.uuid4().hex[:6]}"
    job_name = f"local/{_sanitize_filename(model)}_{run_id}"
    out_filename = f"batch_output_{_sanitize_filename(job_name)}.jsonl"
    out_path = work_dir / out_filename

    _emit(
        f"Starting local distillation: {len(chunks)} chunk(s), batch_size={batch_size}, "
        f"model={teacher_label} -> {sanitized_endpoint}",
        on_progress,
    )

    session_ticks_cache: dict[str, dict[int, TickRecord]] = {}
    output_lines: list[str] = []
    succeeded_chunks = 0
    failed_chunks = 0

    for idx, chunk in enumerate(chunks, start=1):
        _check_cancelled(cancel_event)
        chunk_id = str(chunk["chunk_id"])
        sdir_str = str(chunk.get("session_dir") or manifest["session_dir"])
        sdir = Path(sdir_str)
        if sdir_str not in session_ticks_cache:
            session_ticks_cache[sdir_str] = {t.window_idx: t for t in load_ticks(sdir)}
        tick_by_window = session_ticks_cache[sdir_str]

        targets = list(chunk.get("targets", []))
        chunk_annotations_by_win: dict[int, dict[str, Any]] = {}
        chunk_usage: dict[str, int] = {
            "promptTokenCount": 0,
            "candidatesTokenCount": 0,
            "totalTokenCount": 0,
        }
        chunk_err: str | None = None

        for b_start in range(0, len(targets), batch_size):
            _check_cancelled(cancel_event)
            sub_targets = targets[b_start : b_start + batch_size]
            payload = _build_local_chat_payload(
                chunk_info=chunk,
                manifest=manifest,
                targets=sub_targets,
                model=model,
                session_dir=sdir,
                tick_by_window=tick_by_window,
                include_images=include_images,
            )
            if include_images:
                img_count = sum(
                    1
                    for part in payload["messages"][1]["content"]
                    if isinstance(part, dict) and part.get("type") == "image_url"
                )
                if img_count > 8:
                    _emit(
                        f"Warning: {chunk_id} mini-batch sends {img_count} images (consider lowering --batch-size "
                        "to avoid context overflow on local servers).",
                        on_progress,
                    )
            try:
                if http_post is None:
                    raw_resp = _default_local_post(
                        endpoint,
                        payload,
                        api_key=api_key,
                        timeout_s=timeout_s,
                        cancel_event=cancel_event,
                    )
                else:
                    raw_resp = post_fn(endpoint, payload, api_key=api_key, timeout_s=timeout_s)
                text_out, sub_usage = _extract_openai_chat_text(raw_resp)
                for uk, uv in sub_usage.items():
                    chunk_usage[uk] = chunk_usage.get(uk, 0) + uv
                if not text_out:
                    raise ValueError("Empty assistant response from local server.")
                parsed = ChunkAnnotationResponse.model_validate_json(text_out)
                if parsed.chunk_id != chunk_id:
                    raise ValueError(f"chunk_id mismatch: expected {chunk_id!r}, got {parsed.chunk_id!r}")
                allowed = {int(t["window_idx"]) for t in sub_targets}
                for ann in parsed.annotations:
                    if ann.window_idx in allowed:
                        chunk_annotations_by_win[ann.window_idx] = ann.model_dump()
            except InterruptedError:
                raise
            except Exception as exc:
                safe_exc = _sanitize_error_text(exc, secret=effective_key)
                chunk_err = f"mini-batch {b_start}..{b_start + len(sub_targets) - 1}: {safe_exc}"
                _emit(f"Warning: local distill {chunk_id} failed ({chunk_err})", on_progress, is_error=True)

        chunk_annotations = [chunk_annotations_by_win[k] for k in sorted(chunk_annotations_by_win)]
        if chunk_annotations:
            merged_payload = {"chunk_id": chunk_id, "annotations": chunk_annotations}
            output_lines.append(
                json.dumps(
                    {
                        "key": chunk_id,
                        "response": {
                            "usageMetadata": chunk_usage,
                            "candidates": [
                                {"content": {"parts": [{"text": json.dumps(merged_payload, ensure_ascii=False)}]}}
                            ],
                        },
                    },
                    ensure_ascii=False,
                )
            )
            succeeded_chunks += 1
        else:
            output_lines.append(
                json.dumps({"key": chunk_id, "error": chunk_err or "no valid annotations"}, ensure_ascii=False)
            )
            failed_chunks += 1

        # Incremental atomic flush per chunk so cancellation/crash keeps completed outputs (F-08)
        _write_text_atomic(out_path, "\n".join(output_lines) + "\n")
        _emit(
            f"Local distill [{idx}/{len(chunks)}] {chunk_id}: {len(chunk_annotations)}/{len(targets)} target(s).",
            on_progress,
        )

    _write_text_atomic(out_path, "\n".join(output_lines) + ("\n" if output_lines else ""))

    state_path = work_dir / "batch_state.json"
    state: dict[str, Any] = _load_json(state_path, default={}) or {}
    manifest_fp = manifest.get("session_fingerprint")
    if (
        manifest_fp
        and state.get("session_fingerprint")
        and _media_fingerprint(state.get("session_fingerprint")) != _media_fingerprint(manifest_fp)
    ):
        state = {}
    if manifest_fp:
        state["session_fingerprint"] = manifest_fp
    jobs: list[dict[str, Any]] = list(state.get("jobs", []))
    chunk_ids = [str(c["chunk_id"]) for c in chunks]
    now_iso = _utc_now_iso()
    job_state = "JOB_STATE_SUCCEEDED" if succeeded_chunks > 0 else "JOB_STATE_FAILED"

    jobs.append(
        {
            "job_name": job_name,
            "backend": "local",
            "base_url": sanitized_endpoint,
            "model": teacher_label,
            "chunk_ids": chunk_ids,
            "state": job_state,
            "output_file": out_filename,
            "collected": bool(auto_collect),
            "created_utc": now_iso,
            "completed_utc": now_iso,
        }
    )
    submitted_set = set(state.get("submitted_chunks", []))
    submitted_set.update(chunk_ids)
    state["jobs"] = jobs
    state["job_name"] = job_name
    state["last_state"] = job_state
    state["submitted_chunks"] = sorted(submitted_set)
    state["updated_utc"] = now_iso
    _write_json_atomic(state_path, state)

    if not auto_collect:
        _emit(
            f"Local batch complete ({succeeded_chunks}/{len(chunks)} chunk(s) ok); "
            "auto-collect is OFF — run 'collect' to merge and export train_gemma4.jsonl.",
            on_progress,
        )
        return {
            "status": "ready_to_collect" if succeeded_chunks > 0 else "failed",
            "backend": "local",
            "teacher_model": teacher_label,
            "local_chunks_ok": succeeded_chunks,
            "local_chunks_failed": failed_chunks,
            "rows_exported": 0,
            "output_file": str(out_path),
        }

    result = collect_batch(
        work_dir,
        poll=False,
        cleanup=False,
        allow_cloud=False,
        downscale_720p=downscale_720p,
        max_idle_ratio=max_idle_ratio,
        on_progress=on_progress,
        cancel_event=cancel_event,
    )
    result["backend"] = "local"
    result["teacher_model"] = teacher_label
    result["local_chunks_ok"] = succeeded_chunks
    result["local_chunks_failed"] = failed_chunks
    return result


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="echosight_pipeline.py",
        description="Distill EchoSight gameplay captures into Gemma 4 12B SFT data via Gemini Batch API.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_prep = sub.add_parser("prepare", help="Chunk one or more sessions, compress events, select targets, mux 1080p MP4s.")
    p_prep.add_argument("session_dir", type=Path, nargs="+", help="One or more raw EchoSight session directories.")
    p_prep.add_argument("--out", required=True, type=Path, help="Working directory for chunks and manifests.")
    p_prep.add_argument("--max-targets", type=int, default=MAX_TARGETS_PER_CHUNK, help="Max targets per chunk (default: 36).")
    p_prep.add_argument(
        "--chunk-seconds",
        type=int,
        default=CHUNK_DURATION_SECONDS,
        help=f"Chunk duration in seconds (default: {CHUNK_DURATION_SECONDS}s).",
    )
    p_prep.add_argument(
        "--idle-skip-threshold",
        type=float,
        default=IDLE_CHUNK_SKIP_THRESHOLD,
        help="Skip chunks with idle ratio strictly greater than this threshold (default: 0.95).",
    )
    p_prep.add_argument(
        "--include-mic-narration",
        action="store_true",
        help="Transcribe local mic_thinkaloud.wav spans into teacher-only prompt hints (never sent to training).",
    )

    p_sub = sub.add_parser("submit", help="Upload chunk MP4s and submit a file-based Gemini Batch job.")
    p_sub.add_argument("work_dir", type=Path, help="Work directory created by 'prepare'.")
    p_sub.add_argument("--max-chunks", type=int, default=None, help="Limit number of chunks submitted (e.g. 2 for pilot).")
    p_sub.add_argument("--model", type=str, default=DEFAULT_MODEL, help=f"Gemini model ID (default: {DEFAULT_MODEL}).")
    p_sub.add_argument(
        "--video-fps",
        type=float,
        default=DEFAULT_VIDEO_FPS,
        help=f"Teacher video sampling FPS (default: {DEFAULT_VIDEO_FPS}; 1.0 available for low-cost drafts).",
    )
    p_sub.add_argument("--retry", action="store_true", help="Submit only chunk keys listed in retry_chunks.txt.")
    p_sub.add_argument("--dry-run", action="store_true", help="Estimate chunks, tokens, and USD cost without uploading.")

    p_col = sub.add_parser("collect", help="Poll/collect batch outputs, validate, and export train_gemma4.jsonl.")
    p_col.add_argument("work_dir", type=Path, help="Work directory created by 'prepare' / 'submit'.")
    p_col.add_argument("--poll", action="store_true", help="Poll until batch job reaches a terminal state.")
    p_col.add_argument(
        "--poll-interval",
        type=int,
        default=DEFAULT_POLL_INTERVAL_S,
        help=f"Seconds between poll checks when --poll is set (default: {DEFAULT_POLL_INTERVAL_S}).",
    )
    p_col.add_argument("--cleanup", action="store_true", help="Delete uploaded Files API artifacts after collection.")
    p_col.add_argument(
        "--downscale-720p",
        action="store_true",
        help="Downscale only referenced target+history frames to 1280x720 into <work_dir>/frames_720p/.",
    )
    p_col.add_argument(
        "--max-idle-ratio",
        type=float,
        default=DEFAULT_MAX_IDLE_RATIO,
        help=f"Max fraction of pure zero-input rows in final mix (default: {DEFAULT_MAX_IDLE_RATIO}, target 5-10%%).",
    )

    p_loc = sub.add_parser(
        "distill-local",
        help="Distill prepared chunks via a local OpenAI-compatible server (llama-server / Unsloth Studio).",
    )
    p_loc.add_argument("work_dir", type=Path, help="Work directory created by 'prepare'.")
    p_loc.add_argument(
        "--base-url",
        type=str,
        default=DEFAULT_LOCAL_BASE_URL,
        help=f"Local OpenAI-compatible base URL (default: {DEFAULT_LOCAL_BASE_URL}).",
    )
    p_loc.add_argument(
        "--model",
        type=str,
        default=DEFAULT_LOCAL_MODEL,
        help=f"Local model name/ID (default: {DEFAULT_LOCAL_MODEL}).",
    )
    p_loc.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_LOCAL_BATCH_SIZE,
        help=f"Target windows per local request (default: {DEFAULT_LOCAL_BATCH_SIZE}, recommended 1-4).",
    )
    p_loc.add_argument("--max-chunks", type=int, default=None, help="Limit number of chunks to distill.")
    p_loc.add_argument("--retry", action="store_true", help="Distill only chunk keys listed in retry_chunks.txt.")
    p_loc.add_argument(
        "--no-images",
        action="store_true",
        help="Send text-only event summaries (for text-only local refinement/audit passes).",
    )
    p_loc.add_argument(
        "--downscale-720p",
        action="store_true",
        help="Downscale referenced target+history frames to 1280x720 into <work_dir>/frames_720p/.",
    )
    p_loc.add_argument(
        "--no-auto-collect",
        action="store_true",
        help="Write local batch output without automatically exporting train_gemma4.jsonl (collect manually later).",
    )
    p_loc.add_argument(
        "--max-idle-ratio",
        type=float,
        default=DEFAULT_MAX_IDLE_RATIO,
        help=f"Max fraction of pure zero-input rows in final mix (default: {DEFAULT_MAX_IDLE_RATIO}).",
    )
    p_loc.add_argument(
        "--timeout",
        type=float,
        default=180.0,
        help="Per-request HTTP timeout in seconds (default: 180).",
    )

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "prepare":
            if len(args.session_dir) == 1:
                prepare_session(
                    args.session_dir[0],
                    args.out,
                    max_targets=args.max_targets,
                    idle_skip_threshold=args.idle_skip_threshold,
                    chunk_duration_s=args.chunk_seconds,
                    include_mic_narration=args.include_mic_narration,
                )
            else:
                prepare_multi_session(
                    args.session_dir,
                    args.out,
                    max_targets=args.max_targets,
                    idle_skip_threshold=args.idle_skip_threshold,
                    chunk_duration_s=args.chunk_seconds,
                    include_mic_narration=args.include_mic_narration,
                )
            return 0
        if args.command == "submit":
            submit_batch(
                args.work_dir,
                max_chunks=args.max_chunks,
                model=args.model,
                video_fps=args.video_fps,
                only_retry=args.retry,
                dry_run=args.dry_run,
            )
            return 0
        if args.command == "collect":
            collect_batch(
                args.work_dir,
                poll=args.poll,
                poll_interval_s=args.poll_interval,
                cleanup=args.cleanup,
                downscale_720p=args.downscale_720p,
                max_idle_ratio=args.max_idle_ratio,
            )
            return 0
        if args.command == "distill-local":
            distill_local(
                args.work_dir,
                base_url=args.base_url,
                model=args.model,
                batch_size=args.batch_size,
                max_chunks=args.max_chunks,
                only_retry=args.retry,
                max_idle_ratio=args.max_idle_ratio,
                downscale_720p=args.downscale_720p,
                auto_collect=not args.no_auto_collect,
                include_images=not args.no_images,
                timeout_s=args.timeout,
            )
            return 0
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    return 0
