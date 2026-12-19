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
import datetime as dt
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, ValidationError

# ---------------------------------------------------------------------------
# Constants & Key Classifications (aligned with echosight.win32_input)
# ---------------------------------------------------------------------------

DEFAULT_MODEL = "gemini-3.8-flash"
DEFAULT_VIDEO_FPS = 1.0  # Toggleable (1.0 = spec default/cheaper; 5.0 = strict causal accuracy)
UPLOAD_MAX_AGE_HOURS = 40.0  # Gemini Files API TTL is ~48h; re-upload before expiry
CHUNK_DURATION_SECONDS = 180  # 3 minutes = 900 frames at 5 Hz
MAX_TARGETS_PER_CHUNK = 36
IDLE_CHUNK_SKIP_THRESHOLD = 0.95  # Skip >95% idle AFK chunks
DEFAULT_MAX_IDLE_RATIO = 0.08  # Keep pure zero-input windows at ~5-10% (target 8%)
MAX_IDLE_TARGETS_PER_CHUNK = 3
PAN_DX_THRESHOLD = 150
PAN_DY_THRESHOLD = 100
DEFAULT_POLL_INTERVAL_S = 30
TARGET_TEACHER_WIDTH = 1920
TARGET_TEACHER_HEIGHT = 1080
TARGET_STUDENT_WIDTH = 1280
TARGET_STUDENT_HEIGHT = 720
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

ProgressCallback = Callable[[str], None]

# ---------------------------------------------------------------------------
# Pydantic Schemas (Teacher Response Validation)
# ---------------------------------------------------------------------------


class TargetAnnotation(BaseModel):
    """Single teacher annotation returned by Gemini for one target window."""

    window_idx: int = Field(description="Exact integer window_idx from the requested target list.")
    ui_mode: str = Field(
        description="Short label for current screen mode, e.g. 'gameplay', 'build_mode', 'inventory', 'menu', 'dialogue', 'map'."
    )
    event_type: str = Field(
        description="Short label for the immediate event/intent, e.g. 'place_structure', 'menu_click', 'combat_attack', 'move', 'turn', 'interact', 'wait'."
    )
    thought: str = Field(
        description="Concise 1-3 sentence first-person agent reasoning grounded strictly in visuals/audio at or before frame_t."
    )


class ChunkAnnotationResponse(BaseModel):
    """Top-level flat structured JSON returned per 3-minute chunk."""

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
                    "ui_mode": {"type": "string"},
                    "event_type": {"type": "string"},
                    "thought": {"type": "string"},
                },
                "required": ["window_idx", "ui_mode", "event_type", "thought"],
            },
        },
    },
    "required": ["chunk_id", "annotations"],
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


def _session_fingerprint(session_dir: Path) -> dict[str, Any]:
    """Build a lightweight fingerprint for a raw session's ticks.jsonl to prevent stale work-dir reuse."""
    resolved = session_dir.resolve()
    ticks_path = resolved / "ticks.jsonl"
    stat = ticks_path.stat() if ticks_path.exists() else None
    return {
        "session_dir": str(resolved),
        "ticks_size": int(stat.st_size) if stat is not None else -1,
        "ticks_mtime_ns": int(stat.st_mtime_ns) if stat is not None else -1,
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


def find_ffmpeg() -> str | None:
    """Locate ffmpeg on PATH, falling back to standard Windows WinGet install locations."""
    found = shutil.which("ffmpeg")
    if found:
        return found
    local_app = os.environ.get("LOCALAPPDATA", "").strip()
    if local_app:
        winget_link = Path(local_app) / "Microsoft" / "WinGet" / "Links" / "ffmpeg.exe"
        if winget_link.exists():
            return str(winget_link)
        pkg_root = Path(local_app) / "Microsoft" / "WinGet" / "Packages"
        if pkg_root.exists():
            for cand in sorted(pkg_root.glob("Gyan.FFmpeg*/*/bin/ffmpeg.exe"), reverse=True):
                if cand.is_file():
                    return str(cand)
    return None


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
    """Resolve the continuous stereo WAV path without splitting into small files."""
    preferred = meta.get("audio_filename")
    candidates: list[Path] = []
    if isinstance(preferred, str) and preferred.strip():
        candidates.append(session_dir / Path(preferred.strip()).name)
    candidates.extend([session_dir / "audio_stereo.wav", session_dir / "audio_raw.wav"])
    for cand in candidates:
        if cand.exists():
            return cand
    return None


def _has_multi_segment_audio(meta: dict[str, Any]) -> bool:
    segs = meta.get("audio_segments")
    return isinstance(segs, list) and len(segs) > 1


# ---------------------------------------------------------------------------
# Event Compression, Chunking & Target Selection
# ---------------------------------------------------------------------------


def split_into_chunks(records: Sequence[TickRecord], video_hz: int) -> list[list[TickRecord]]:
    """Split ticks into 3-minute chunks (180 s * video_hz = 900 frames at 5 Hz)."""
    chunk_size = max(1, int(CHUNK_DURATION_SECONDS * max(1, video_hz)))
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


def select_target_windows(
    chunk: Sequence[TickRecord],
    max_targets: int = MAX_TARGETS_PER_CHUNK,
    max_idle_targets: int = MAX_IDLE_TARGETS_PER_CHUNK,
) -> list[TickRecord]:
    """Select up to `max_targets` spaced, non-stale target windows prioritizing clicks & UI keys."""
    valid = [r for r in chunk if not r.stale_dxgi]
    if not valid or max_targets <= 0:
        return []

    prev_keys_by_idx: dict[int, frozenset[str]] = {}
    prev_keys: frozenset[str] = frozenset()
    for r in chunk:
        prev_keys_by_idx[r.window_idx] = prev_keys
        prev_keys = r.active_keys

    def _priority(rec: TickRecord) -> tuple[int, int]:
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

    idle_quota = min(max_idle_targets, len(idle_candidates), max_targets)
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


def determine_media_resolution(chunk: Sequence[TickRecord], tag: str) -> tuple[str, str]:
    """Route UI/click chunks to MEDIA_RESOLUTION_HIGH and plain movement chunks to LOW."""
    click_windows = sum(1 for r in chunk if not r.stale_dxgi and r.has_click)
    ui_windows = sum(1 for r in chunk if not r.stale_dxgi and r.has_ui_key)
    tag_norm = tag.strip().lower()

    if click_windows > 0 or ui_windows > 0:
        return "MEDIA_RESOLUTION_HIGH", f"clicks={click_windows}, ui_key_windows={ui_windows}"
    if tag_norm in UI_SESSION_TAGS:
        return "MEDIA_RESOLUTION_HIGH", f"tag={tag_norm}"
    return "MEDIA_RESOLUTION_LOW", "plain_movement"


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

    from echosight.format_dataset import _SegmentedWavReader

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

    # Resolve valid frame paths; repeat previous (or first) valid frame for null/dropped frames (H2)
    valid_paths: list[Path | None] = []
    first_valid: Path | None = None
    missing_explicit: list[str] = []
    for rec in chunk:
        if rec.frame_rel:
            fp = session_dir / rec.frame_rel
            if fp.exists():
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
        s_start = max(0, chunk[0].audio_sample_start)
        s_end = max(s_start, chunk[-1].audio_sample_end)
        if s_end > s_start and meta is not None and _has_multi_segment_audio(meta):
            tmp_audio_fd, tmp_audio_name = tempfile.mkstemp(
                prefix=".seg_audio_", suffix=".wav", dir=str(out_mp4.parent)
            )
            os.close(tmp_audio_fd)
            tmp_audio = Path(tmp_audio_name)
            if _write_segmented_audio_slice(session_dir, meta, s_start, s_end, tmp_audio):
                cmd.extend(["-i", str(tmp_audio)])
                has_audio = True
        elif audio_path is not None and audio_path.exists() and audio_sample_rate > 0 and s_end > s_start:
            audio_ss = s_start / float(audio_sample_rate)
            audio_dur = (s_end - s_start) / float(audio_sample_rate)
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

        # RecorderService stores frame_shape as [width, height]
        needs_scale = True
        if frame_shape and len(frame_shape) == 2:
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
                "-crf",
                "24",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
            ]
        )

        if has_audio:
            cmd.extend(["-map", "0:v:0", "-map", "1:a:0", "-c:a", "aac", "-ac", "1", "-b:a", "64k"])
        else:
            cmd.extend(["-an"])

        cmd.append(str(tmp_mp4))

        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)  # noqa: S603
        try:
            while proc.poll() is None:
                if cancel_event is not None and cancel_event.is_set():
                    proc.terminate()
                    try:
                        proc.wait(timeout=3.0)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=3.0)
                    raise InterruptedError("Operation cancelled by user.")
                time.sleep(0.1)
            _stdout, stderr = proc.communicate()
        except InterruptedError:
            raise
        except Exception:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=3.0)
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


def prepare_session(
    session_dir: Path,
    work_dir: Path,
    *,
    max_targets: int = MAX_TARGETS_PER_CHUNK,
    idle_skip_threshold: float = IDLE_CHUNK_SKIP_THRESHOLD,
    ffmpeg_bin: str | None = None,
    on_progress: ProgressCallback | None = None,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    """Prepare 3-minute active chunks, event summaries, target lists, and 1080p MP4s."""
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
    video_hz = int(meta.get("video_hz", 5))
    input_hz = int(meta.get("input_hz", 30))
    audio_sample_rate = int(meta.get("audio_sample_rate", 96000))
    audio_filename = str(meta.get("audio_filename") or "audio_stereo.wav")
    audio_path = _extract_audio_path(session_dir, meta)
    frame_shape = meta.get("frame_shape")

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
    prev_manifest = _load_json(work_dir / "chunks_manifest.json")
    same_session = isinstance(prev_manifest, dict) and prev_manifest.get("session_fingerprint") == fingerprint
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

    raw_chunks = split_into_chunks(records, video_hz=video_hz)
    active_chunks: list[dict[str, Any]] = []
    skipped_chunks: list[dict[str, Any]] = []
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

        targets = select_target_windows(chunk, max_targets=max_targets)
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
        mp4_rel = f"chunks/{chunk_id}.mp4"
        mp4_path = work_dir / mp4_rel
        cur_bounds = (chunk[0].window_idx, chunk[-1].window_idx)

        if same_session and prev_chunk_bounds.get(chunk_id) == cur_bounds and mp4_path.exists() and mp4_path.stat().st_size > 0:
            reused_mp4s += 1
            _emit(f"[{idx + 1}/{len(raw_chunks)}] Reusing {chunk_id}.mp4 ({media_resolution})", on_progress)
        else:
            _emit(f"[{idx + 1}/{len(raw_chunks)}] Muxing {chunk_id}.mp4 ({len(chunk)} frames, {media_resolution})...", on_progress)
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

        frame_step_s = 1.0 / max(1, video_hz)
        pos_by_window = {r.window_idx: pos for pos, r in enumerate(chunk)}
        target_entries = []
        for t in targets:
            clip_t = round(pos_by_window[t.window_idx] * frame_step_s, 3)
            target_entries.append(
                {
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
            )

        active_chunks.append(
            {
                "chunk_id": chunk_id,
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
        )

    manifest = {
        "schema_version": 2,
        "created_utc": _utc_now_iso(),
        "session_dir": str(session_dir),
        "session_fingerprint": fingerprint,
        "game": game,
        "game_slug": game_slug,
        "tag": tag,
        "video_hz": video_hz,
        "input_hz": input_hz,
        "audio_filename": audio_path.name if audio_path is not None else audio_filename,
        "audio_sample_rate": audio_sample_rate,
        "total_windows": len(records),
        "total_stale_dxgi": sum(1 for r in records if r.stale_dxgi),
        "chunks": active_chunks,
        "skipped_chunks": skipped_chunks,
    }
    _write_json_atomic(work_dir / "chunks_manifest.json", manifest)

    _emit(
        f"Prepared {len(active_chunks)} active chunk(s) "
        f"(muxed={muxed_mp4s}, reused={reused_mp4s}, skipped={len(skipped_chunks)}) -> "
        f"{work_dir / 'chunks_manifest.json'}",
        on_progress,
    )
    return manifest


# ---------------------------------------------------------------------------
# Prompt Construction & Batch Request JSONL Builder
# ---------------------------------------------------------------------------


def build_teacher_system_instruction(game: str, tag: str) -> str:
    """Build the system instruction addressing causal frame lead and UI false positives."""
    return (
        f"You are labeling recorded {game} gameplay (tag: {tag}) to distill concise reasoning traces "
        "for a real-time 5 Hz vision-audio game agent.\n"
        "Critical rules:\n"
        "1. Anchor every thought strictly on what is visible in the video and audible in the audio "
        "AT OR BEFORE each target's frame_t (~93-106 ms BEFORE t_start). Do not cite outcomes that "
        "only happen after t_start.\n"
        "2. Do NOT transcribe raw mouse deltas or key token syntax. Explain the player's perception "
        "and immediate intent in 1-3 concise first-person sentences.\n"
        "3. Watch for STALE_DXGI notes in the input summary; treat stale timestamps as frozen frames "
        "and never speculate about motion during them.\n"
        "4. Continuous UI false positives (e.g., Palworld Build Mode): red banners like 'Overlaps' "
        "or 'Insufficient materials' often flash IMMEDIATELY AFTER a successful placement because the "
        "next ghost spawns. Verify resource, inventory, ammo, or XP deltas (or the newly placed "
        "object) rather than trusting a flashing red banner alone.\n"
        "5. Return valid JSON matching the provided schema with exactly one annotation per requested "
        "window_idx, echoing chunk_id verbatim."
    )


def build_chunk_prompt(chunk_info: dict[str, Any], manifest: dict[str, Any]) -> str:
    """Build the user prompt listing event-bucketed inputs and target timestamps."""
    target_lines = [
        f"- window_idx={t['window_idx']} | video_time={t['local_ts']} (local_t={t['local_t']:.1f}s, frame_t={t['frame_t']:.3f}s)"
        f"{' | IDLE' if t.get('is_idle') else ''}"
        f"{' | CLICK' if t.get('has_click') else ''}"
        f"{' | UI' if t.get('has_ui_key') else ''}"
        for t in chunk_info["targets"]
    ]
    return (
        f"Game: {manifest['game']} | Tag: {manifest['tag']} | Chunk: {chunk_info['chunk_id']}\n"
        f"Clip duration: {chunk_info['duration_s']:.1f}s ({chunk_info['num_windows']} frames at "
        f"{manifest['video_hz']} Hz; windows {chunk_info['window_start']}..{chunk_info['window_end']}).\n"
        f"Stale DXGI frames in chunk: {chunk_info['stale_count']}.\n\n"
        "Compressed 30 Hz input events (video-relative timestamps):\n"
        f"{chunk_info['event_summary']}\n\n"
        "Annotate every target window_idx below (remember frame_t leads t_start by ~93-106 ms):\n"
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
    system_text = build_teacher_system_instruction(manifest["game"], manifest["tag"])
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
    _emit(f"Uploading {file_path.name} ({file_path.stat().st_size / (1024 * 1024):.1f} MB)...", on_progress)
    try:
        from google.genai import types

        upload_cfg: Any = types.UploadFileConfig(display_name=display_name, mime_type=mime_type)
    except ImportError:
        upload_cfg = {"display_name": display_name, "mime_type": mime_type}

    uploaded = client.files.upload(file=str(file_path), config=upload_cfg)

    state_name = _enum_name(getattr(uploaded, "state", None))
    while state_name and state_name not in ("ACTIVE", "FAILED"):
        _sleep_interruptible(5.0, cancel_event)
        uploaded = client.files.get(name=uploaded.name)
        state_name = _enum_name(getattr(uploaded, "state", None))

    if state_name == "FAILED":
        raise RuntimeError(f"Uploaded file {file_path.name} entered FAILED state ({uploaded.name}).")

    return {
        "name": str(uploaded.name),
        "uri": str(uploaded.uri),
        "mime_type": str(getattr(uploaded, "mime_type", None) or mime_type),
        "uploaded_utc": _utc_now_iso(),
    }


# ---------------------------------------------------------------------------
# Subcommand 2: submit
# ---------------------------------------------------------------------------


def submit_batch(
    work_dir: Path,
    *,
    max_chunks: int | None = None,
    model: str = DEFAULT_MODEL,
    video_fps: float = DEFAULT_VIDEO_FPS,
    only_retry: bool = False,
    api_key: str | None = None,
    client: Any | None = None,
    on_progress: ProgressCallback | None = None,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    """Upload active chunk MP4s, write batch_requests.jsonl, and create a Gemini batch job."""
    work_dir = work_dir.resolve()
    manifest_path = work_dir / "chunks_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing {manifest_path}; run 'prepare' first.")
    manifest = _load_json(manifest_path)

    state_path = work_dir / "batch_state.json"
    state: dict[str, Any] = _load_json(state_path, default={}) or {}
    manifest_fp = manifest.get("session_fingerprint")
    if manifest_fp and state.get("session_fingerprint") and state.get("session_fingerprint") != manifest_fp:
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

    request_lines: list[str] = []
    submitted_chunk_ids: list[str] = []
    for chunk_info in candidates:
        _check_cancelled(cancel_event)
        chunk_id = chunk_info["chunk_id"]
        chunk_bounds = [int(chunk_info["window_start"]), int(chunk_info["window_end"])]
        file_rec = uploaded_files.get(chunk_id)
        reuse_ok = (
            _is_upload_fresh(file_rec)
            and (
                file_rec is not None
                and (file_rec.get("window_bounds") is None or file_rec.get("window_bounds") == chunk_bounds)
            )
        )
        if not reuse_ok:
            mp4_path = work_dir / chunk_info["mp4_rel"]
            if not mp4_path.exists():
                raise FileNotFoundError(f"Missing chunk MP4: {mp4_path}; re-run 'prepare'.")
            file_rec = _upload_and_wait_active(
                api,
                mp4_path,
                mime_type="video/mp4",
                display_name=f"{manifest['game_slug']}_{chunk_id}",
                on_progress=on_progress,
                cancel_event=cancel_event,
            )
            file_rec["window_bounds"] = chunk_bounds
            uploaded_files[chunk_id] = file_rec
            _write_json_atomic(state_path, state)
        else:
            reused_name = file_rec.get("name", chunk_id) if file_rec is not None else chunk_id
            _emit(f"Reusing uploaded file for {chunk_id}: {reused_name}", on_progress)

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


def _downscale_referenced_frames(
    *,
    session_dir: Path,
    work_dir: Path,
    tick_by_window: dict[int, TickRecord],
    referenced_indices: Iterable[int],
) -> int:
    """Downscale ONLY referenced frames (target + 3 history frames) to 1280x720."""
    try:
        import cv2
        import numpy as np
    except ImportError as exc:
        raise RuntimeError(
            "opencv-python and numpy are required for --downscale-720p."
        ) from exc

    out_dir = work_dir / "frames_720p"
    out_dir.mkdir(parents=True, exist_ok=True)
    encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), 90]
    written = 0

    for idx in sorted(set(referenced_indices)):
        dst = out_dir / f"{idx:06d}.jpg"
        if dst.exists() and dst.stat().st_size > 0:
            continue
        tick = tick_by_window.get(idx)
        src = session_dir / (tick.frame_rel if tick is not None else f"frames/{idx:06d}.jpg")
        if not src.exists():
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
            dst.write_bytes(buf.tobytes())
            written += 1

    return written


def _cleanup_remote_files(
    client: Any,
    state: dict[str, Any],
    collected_jobs: Sequence[dict[str, Any]],
    *,
    on_progress: ProgressCallback | None = None,
) -> int:
    """Delete uploaded Files API artifacts for collected jobs only, preserving any still-pending jobs (M3)."""
    deleted = 0
    uploaded_files: dict[str, dict[str, Any]] = state.get("uploaded_files", {})
    collected_names = {str(j.get("job_name")) for j in collected_jobs if j.get("job_name")}

    # Chunks still needed by uncollected/in-flight jobs must NOT be deleted
    in_flight_chunks: set[str] = set()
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
            _emit(f"Warning: failed to delete remote file {file_name}: {exc}", on_progress, is_error=True)

    for cid_str in chunks_to_drop:
        uploaded_files.pop(cid_str, None)
    for job in collected_jobs:
        if job.get("batch_input_file_name") in seen:
            job["batch_input_file_name"] = None
    if state.get("batch_input_file_name") in seen:
        state["batch_input_file_name"] = None
    return deleted


def collect_batch(
    work_dir: Path,
    *,
    poll: bool = False,
    poll_interval_s: int = DEFAULT_POLL_INTERVAL_S,
    cleanup: bool = False,
    downscale_720p: bool = False,
    max_idle_ratio: float = DEFAULT_MAX_IDLE_RATIO,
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

    pending_jobs = [j for j in jobs if not j.get("collected")]
    if not pending_jobs:
        # Re-check the latest job if all were already marked collected
        pending_jobs = [jobs[-1]]

    api = client or _make_genai_client(api_key=api_key)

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
            err_str = str(err) if err else "no error detail"
            state["last_error"] = err_str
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
        job_entry["collected"] = True
        newly_collected.append(job_entry)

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
    # ordered oldest -> newest so newer retries always overwrite older outputs (M1).
    ordered_output_paths: list[Path] = []
    seen_paths: set[Path] = set()
    for job_entry in jobs:
        out_name = job_entry.get("output_file") or f"batch_output_{_sanitize_filename(str(job_entry.get('job_name', '')))}.jsonl"
        p = work_dir / str(out_name)
        if p.exists() and p.resolve() not in seen_paths:
            ordered_output_paths.append(p)
            seen_paths.add(p.resolve())

    latest_out_path = ordered_output_paths[-1].resolve() if ordered_output_paths else None
    seen_ok_all: set[str] = set()
    retry_keys_latest: set[str] = set()
    annotations_by_window: dict[int, tuple[str, TargetAnnotation]] = {}

    for out_path in ordered_output_paths:
        is_latest = out_path.resolve() == latest_out_path
        src_text = out_path.read_text(encoding="utf-8")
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

            chunk_key = str(row.get("key") or "")
            if row.get("error"):
                if is_latest:
                    _emit(f"Warning: chunk {chunk_key} returned error: {row['error']}", on_progress, is_error=True)
                    if chunk_key:
                        retry_keys_latest.add(chunk_key)
                continue

            text_payload = _extract_response_text(row)
            if not text_payload:
                if is_latest:
                    _emit(f"Warning: chunk {chunk_key} returned empty response text.", on_progress, is_error=True)
                    if chunk_key:
                        retry_keys_latest.add(chunk_key)
                continue

            try:
                parsed = ChunkAnnotationResponse.model_validate_json(text_payload)
            except ValidationError as exc:
                if is_latest:
                    _emit(f"Warning: chunk {chunk_key} failed Pydantic validation: {exc}", on_progress, is_error=True)
                    if chunk_key:
                        retry_keys_latest.add(chunk_key)
                continue

            chunk_meta = chunk_by_id.get(chunk_key)
            if chunk_meta is None:
                if is_latest:
                    _emit(f"Warning: unexpected chunk key in batch output: {chunk_key}", on_progress, is_error=True)
                continue
            if parsed.chunk_id != chunk_key:
                if is_latest:
                    _emit(
                        f"Warning: chunk_id mismatch for key {chunk_key} (got {parsed.chunk_id!r}); queueing retry.",
                        on_progress,
                        is_error=True,
                    )
                    retry_keys_latest.add(chunk_key)
                continue

            allowed_windows = {int(t["window_idx"]) for t in chunk_meta["targets"]}
            valid_count = 0
            for ann in parsed.annotations:
                if ann.window_idx not in allowed_windows:
                    continue
                # Newest output file always overwrites older outputs (M1)
                annotations_by_window[ann.window_idx] = (chunk_key, ann)
                valid_count += 1

            if valid_count == 0:
                if is_latest:
                    retry_keys_latest.add(chunk_key)
            else:
                seen_ok_all.add(chunk_key)
                retry_keys_latest.discard(chunk_key)

    retry_list = sorted(retry_keys_latest | (all_submitted_ids - seen_ok_all))
    _write_text_atomic(
        work_dir / "retry_chunks.txt",
        ("\n".join(retry_list) + "\n") if retry_list else "",
    )

    session_dir = Path(manifest["session_dir"])
    ticks = load_ticks(session_dir)
    tick_by_window = {t.window_idx: t for t in ticks}
    game = manifest["game"]
    tag = manifest["tag"]
    audio_filename = manifest.get("audio_filename", "audio_stereo.wav")
    audio_sample_rate = int(manifest.get("audio_sample_rate", 96000))

    system_prompt = f"<|think|>You are EchoSight, an autonomous {game} agent."
    sft_rows: list[dict[str, Any]] = []
    skipped_stale = 0

    for w_idx in sorted(annotations_by_window):
        chunk_key, ann = annotations_by_window[w_idx]
        tick = tick_by_window.get(w_idx)
        if tick is None:
            continue
        if tick.stale_dxgi:
            skipped_stale += 1
            continue

        history_indices = [max(0, w_idx - offset) for offset in (3, 2, 1, 0)]
        image_refs = [{"type": "image", "path": f"frames_720p/{i:06d}.jpg"} for i in history_indices]
        audio_ref = {
            "type": "audio_slice",
            "path": audio_filename,
            "sample_start": tick.audio_sample_start,
            "sample_end": tick.audio_sample_end,
            "sample_rate": audio_sample_rate,
        }
        thought_clean = ann.thought.strip()

        sft_rows.append(
            {
                "system": system_prompt,
                "user": [*image_refs, audio_ref, {"type": "text", "text": f"Tag: {tag}."}],
                "assistant": f"<thought>{thought_clean}</thought>\n{tick.action_token}",
                "meta": {
                    "window_idx": w_idx,
                    "chunk_id": chunk_key,
                    "ui_mode": ann.ui_mode.strip(),
                    "event_type": ann.event_type.strip(),
                    "game": game,
                    "tag": tag,
                    "is_idle": tick.is_idle,
                    "frame_t": tick.frame_t,
                    "t_start": tick.t_start,
                    "t_end": tick.t_end,
                },
            }
        )

    final_rows = _downsample_idle_rows(sft_rows, max_idle_ratio=max_idle_ratio)
    train_path = work_dir / "train_gemma4.jsonl"
    _write_text_atomic(
        train_path,
        "\n".join(json.dumps(r, ensure_ascii=False) for r in final_rows) + ("\n" if final_rows else ""),
    )

    downscaled_count = 0
    if downscale_720p and final_rows:
        _emit("Downscaling referenced target + history frames to 1280x720...", on_progress)
        referenced: set[int] = set()
        for row in final_rows:
            w_idx = int(row["meta"]["window_idx"])
            for offset in (3, 2, 1, 0):
                referenced.add(max(0, w_idx - offset))
        downscaled_count = _downscale_referenced_frames(
            session_dir=session_dir,
            work_dir=work_dir,
            tick_by_window=tick_by_window,
            referenced_indices=referenced,
        )

    deleted_remote = 0
    if cleanup and newly_collected:
        _emit("Cleaning up remote Files API artifacts for collected job(s)...", on_progress)
        deleted_remote = _cleanup_remote_files(api, state, collected_jobs=newly_collected, on_progress=on_progress)

    _write_json_atomic(state_path, state)

    idle_kept = sum(1 for r in final_rows if r["meta"]["is_idle"])
    idle_pct = (100.0 * idle_kept / len(final_rows)) if final_rows else 0.0
    _emit(
        f"Collected {len(final_rows)} training row(s) (idle={idle_kept} [{idle_pct:.1f}%], "
        f"skipped_stale={skipped_stale}, retry_chunks={len(retry_list)}) -> {train_path}",
        on_progress,
    )
    if downscale_720p:
        _emit(f"Downscaled {downscaled_count} new referenced frame(s) -> {work_dir / 'frames_720p'}", on_progress)
    if cleanup:
        _emit(f"Deleted {deleted_remote} remote Files API artifact(s).", on_progress)

    return {
        "status": "succeeded",
        "rows_exported": len(final_rows),
        "idle_rows": idle_kept,
        "retry_chunks": retry_list,
        "downscaled_frames": downscaled_count,
        "deleted_remote": deleted_remote,
        "train_path": str(train_path),
    }


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="echosight_pipeline.py",
        description="Distill EchoSight gameplay captures into Gemma 4 12B SFT data via Gemini Batch API.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_prep = sub.add_parser("prepare", help="Chunk session, compress events, select targets, mux 1080p MP4s.")
    p_prep.add_argument("session_dir", type=Path, help="Path to raw EchoSight session directory.")
    p_prep.add_argument("--out", required=True, type=Path, help="Working directory for chunks and manifests.")
    p_prep.add_argument("--max-targets", type=int, default=MAX_TARGETS_PER_CHUNK, help="Max targets per chunk (default: 36).")
    p_prep.add_argument(
        "--idle-skip-threshold",
        type=float,
        default=IDLE_CHUNK_SKIP_THRESHOLD,
        help="Skip chunks with idle ratio strictly greater than this threshold (default: 0.95).",
    )

    p_sub = sub.add_parser("submit", help="Upload chunk MP4s and submit a file-based Gemini Batch job.")
    p_sub.add_argument("work_dir", type=Path, help="Work directory created by 'prepare'.")
    p_sub.add_argument("--max-chunks", type=int, default=None, help="Limit number of chunks submitted (e.g. 2 for pilot).")
    p_sub.add_argument("--model", type=str, default=DEFAULT_MODEL, help=f"Gemini model ID (default: {DEFAULT_MODEL}).")
    p_sub.add_argument(
        "--video-fps",
        type=float,
        default=DEFAULT_VIDEO_FPS,
        help=f"Teacher video sampling FPS (default: {DEFAULT_VIDEO_FPS}; use 5.0 for strict causal frame accuracy).",
    )
    p_sub.add_argument("--retry", action="store_true", help="Submit only chunk keys listed in retry_chunks.txt.")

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

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "prepare":
            prepare_session(
                args.session_dir,
                args.out,
                max_targets=args.max_targets,
                idle_skip_threshold=args.idle_skip_threshold,
            )
            return 0
        if args.command == "submit":
            submit_batch(
                args.work_dir,
                max_chunks=args.max_chunks,
                model=args.model,
                video_fps=args.video_fps,
                only_retry=args.retry,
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
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    return 0
