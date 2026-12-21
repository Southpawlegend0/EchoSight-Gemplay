"""Shared utilities for the EchoSight Local Distillation Pipeline.

Designed to work identically in:
  - repo checkout (`local_teacher/`)
  - Windows deployment (`C:\\EchoSight\\`)
  - Hermes Docker container (`/workspace`)
"""

from __future__ import annotations

import json
import os
import re
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, TypeVar

T = TypeVar("T")

PASS1_DEFAULT_MODEL = "unsloth/Muse-Glimmer-1.5-30B-GGUF"
PASS2_DEFAULT_MODEL = "unsloth/Qwen4-35B-A3B-GGUF"
FORBIDDEN_PASS1_MODEL_PATTERNS = ("qwen4-35b", "qwen4_35b", "qwen4 35b")

LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1", "host.docker.internal"})

DEFAULT_HERO_CRITERIA = [
    "failure_or_recovery",
    "audio_visual_conflict",
    "dense_combat_chain",
]

# 27 canonical tags from Teacher_systemprompt.md (used when --strict-tags is enabled)
CANONICAL_EVENT_TAGS: tuple[str, ...] = (
    "movement_std",
    "movement_parkour",
    "movement_ladder",
    "movement_wallrun",
    "movement_glide",
    "movement_grapple",
    "movement_vault",
    "movement_drive",
    "combat_detect",
    "combat_engage",
    "combat_reload",
    "combat_cover",
    "combat_evade",
    "combat_heal",
    "stealth_hide",
    "world_interact",
    "world_loot",
    "world_craft",
    "world_build",
    "world_manage",
    "puzzle_solve",
    "audio_react",
    "state_hazard",
    "state_recover",
    "state_death",
    "state_menu",
    "none",
)

GAME_ALIASES: dict[str, str] = {
    "cyberpunk2077": "cyberpunk",
    "cyberpunk_2077": "cyberpunk",
    "cp2077": "cyberpunk",
    "palworld": "palworld",
}


class NonRetryableAPIError(RuntimeError):
    """Raised for permanent HTTP errors (400/401/403/404) that should not be retried."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.status_code = status_code


@dataclass(frozen=True)
class StationConfig:
    station_id: str
    game: str
    raw_subdir: str
    enabled: bool = True


@dataclass(frozen=True)
class ClipItem:
    clip_id: str
    station_id: str
    game: str
    raw_dir: Path
    mp4_path: Path | None
    wav_path: Path | None
    input_jsonl_path: Path | None
    meta_json_path: Path | None = None
    narration_jsonl_path: Path | None = None
    mic_wav_path: Path | None = None
    mic_ptt_path: Path | None = None


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")


def default_workspace_root() -> Path:
    """Resolve workspace root from env or relative to scripts/_common.py."""
    env_ws = os.environ.get("ECHOSIGHT_WORKSPACE")
    if env_ws:
        return Path(env_ws).resolve()
    return Path(__file__).resolve().parent.parent


def _read_dotenv(workspace: Path | None = None) -> dict[str, str]:
    """Read key=value pairs from <workspace>/.env if present (never overrides os.environ)."""
    ws = workspace or default_workspace_root()
    env_path = ws / ".env"
    if not env_path.exists():
        return {}
    out: dict[str, str] = {}
    for raw in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k:
            out[k] = v
    return out


def default_api_base(workspace: Path | None = None) -> str:
    """Return default Unsloth Studio OpenAI-compatible API base URL."""
    env_base = os.environ.get("UNSLOTH_API_BASE") or _read_dotenv(workspace).get("UNSLOTH_API_BASE")
    if env_base:
        return env_base.rstrip("/")
    if Path("/.dockerenv").exists():
        return "http://host.docker.internal:8888/v1"
    return "http://127.0.0.1:8888/v1"


def get_api_key(workspace: Path | None = None) -> str:
    val = os.environ.get("UNSLOTH_API_KEY", "").strip()
    if val:
        return val
    return _read_dotenv(workspace).get("UNSLOTH_API_KEY", "").strip()


def redact_secrets(text: str, *, extra_secrets: tuple[str, ...] = ()) -> str:
    """Redact API keys, bearer tokens, and URL query tokens before logging errors."""
    redacted = re.sub(r"(?i)(bearer\s+)[^\s\"']+", r"\1[REDACTED]", text)
    redacted = re.sub(r"\bsk-[a-zA-Z0-9_-]{6,}\b", "[REDACTED_KEY]", redacted)
    redacted = re.sub(r"(?i)([?&](?:api_key|key|token|auth)=)[^&\s\"']+", r"\1[REDACTED]", redacted)
    for secret in extra_secrets:
        if secret and len(secret) >= 4:
            redacted = redacted.replace(secret, "[REDACTED_KEY]")
    return redacted


def slugify_label(text: str) -> str:
    """Normalize an event/SFX label to clean lowercase snake_case."""
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", text.strip().lower()).strip("_")
    return cleaned or "unknown"


def normalize_model_token(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", name.strip().lower())


def assert_pass1_model_allowed(model_name: str, workspace: Path | None = None) -> None:
    """Hard guardrail from soul.md: never call Pass 2 executor during Pass 1."""
    lowered = model_name.strip().lower()
    norm = normalize_model_token(model_name)
    for forbidden in FORBIDDEN_PASS1_MODEL_PATTERNS:
        if forbidden in lowered or normalize_model_token(forbidden) in norm:
            raise ValueError(
                f"FORBIDDEN during Pass 1: model '{model_name}' is a Pass 2 executor "
                "and risks VRAM contention on the R9700. Use 'muse-glimmer-1.5' instead."
            )
    if workspace is not None:
        manifest = load_manifest(workspace)
        p2 = str(manifest.get("pass2_model") or "").strip()
        if p2 and normalize_model_token(p2) in norm:
            raise ValueError(
                f"FORBIDDEN during Pass 1: model '{model_name}' matches manifest pass2_model '{p2}'."
            )


def ensure_workspace_dirs(workspace: Path) -> dict[str, Path]:
    dirs = {
        "config": workspace / "config",
        "raw": workspace / "queue" / "raw",
        "pass1_audio": workspace / "queue" / "pass1_audio",
        "pass1_visual": workspace / "queue" / "pass1_visual",
        "pass1_narration": workspace / "queue" / "pass1_narration",
        "pass2_final": workspace / "queue" / "pass2_final",
        "receipts": workspace / "receipts",
    }
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)
    return dirs


def load_manifest(workspace: Path) -> dict[str, Any]:
    manifest_path = workspace / "config" / "stations_manifest.json"
    if not manifest_path.exists():
        return {
            "version": 1,
            "pass1_model": PASS1_DEFAULT_MODEL,
            "pass2_model": PASS2_DEFAULT_MODEL,
            "batch_size": 10,
            "stop_at": "",
            "hero_criteria": list(DEFAULT_HERO_CRITERIA),
            "stations": [],
        }
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def get_manifest_batch_defaults(workspace: Path) -> tuple[int, str | None]:
    """Read (batch_size, stop_at) defaults saved by EchoSight Hub into stations_manifest.json.

    Preserves explicit batch_size == 0 (meaning process all pending clips).
    """
    manifest = load_manifest(workspace)
    raw_bs = manifest.get("batch_size")
    batch_size = 10 if raw_bs is None else max(0, int(raw_bs))
    stop_at = str(manifest.get("stop_at", "") or "").strip() or None
    return batch_size, stop_at


def get_stations(
    workspace: Path,
    station_filter: str | None = None,
    include_disabled: bool = False,
) -> list[StationConfig]:
    manifest = load_manifest(workspace)
    stations: list[StationConfig] = []
    for entry in manifest.get("stations", []):
        station = StationConfig(
            station_id=str(entry["station_id"]),
            game=str(entry.get("game", "unknown")),
            raw_subdir=str(entry.get("raw_subdir", entry["station_id"])),
            enabled=bool(entry.get("enabled", True)),
        )
        if station_filter and station_filter != "all":
            if station.station_id != station_filter:
                continue
        elif not include_disabled and not station.enabled:
            continue
        stations.append(station)
    return stations


def infer_game_from_clip_id(clip_id: str, fallback: str = "unknown") -> str:
    lowered = clip_id.lower()
    if lowered.startswith("palworld") or "palworld" in lowered:
        return "palworld"
    if lowered.startswith(("cp2077", "cyberpunk")) or "cyberpunk" in lowered:
        return "cyberpunk"
    return GAME_ALIASES.get(fallback.lower(), fallback)


def _strip_compound_suffix(path: Path, suffix: str) -> str:
    name = path.name
    if name.lower().endswith(suffix):
        return name[: -len(suffix)]
    return path.stem


def _is_ignored_temp_file(path: Path) -> bool:
    name = path.name.lower()
    return name.startswith(".") or ".tmp" in name


def discover_clips(
    workspace: Path,
    station_filter: str | None = None,
    require_ext: str | None = None,
) -> list[ClipItem]:
    """Discover clips across enabled stations and flat queue/raw/.

    Supports `require_ext` values:
      - None: any clip with .mp4 or .wav
      - ".mp4": requires .mp4
      - ".wav": requires .wav
      - "pair": requires BOTH .mp4 and .wav (complete Pass 1 pair)
    """
    raw_root = workspace / "queue" / "raw"
    if not raw_root.exists():
        return []

    search_roots: list[tuple[str, str, Path]] = []
    stations = get_stations(workspace, station_filter=station_filter)
    for st in stations:
        sub = raw_root / st.raw_subdir if st.raw_subdir else raw_root
        if sub.exists() and sub.is_dir():
            search_roots.append((st.station_id, st.game, sub))

    # Also support flat files directly in queue/raw when no specific station is filtered
    if not station_filter or station_filter == "all":
        if any(
            p.is_file() and not _is_ignored_temp_file(p) and p.suffix.lower() in {".mp4", ".wav", ".jsonl"}
            for p in raw_root.iterdir()
        ):
            search_roots.append(("default", "unknown", raw_root))

    clips_by_id: dict[str, ClipItem] = {}
    for station_id, game, folder in search_roots:
        stems: dict[str, dict[str, Path]] = {}
        for item in sorted(folder.iterdir()):
            if not item.is_file() or _is_ignored_temp_file(item):
                continue
            lname = item.name.lower()
            if lname.endswith(".input.jsonl"):
                cid = _strip_compound_suffix(item, ".input.jsonl")
                stems.setdefault(cid, {})["input"] = item
            elif lname.endswith(".narration.jsonl"):
                cid = _strip_compound_suffix(item, ".narration.jsonl")
                stems.setdefault(cid, {})["narration"] = item
            elif lname.endswith(".mic_ptt.jsonl"):
                cid = _strip_compound_suffix(item, ".mic_ptt.jsonl")
                stems.setdefault(cid, {})["mic_ptt"] = item
            elif lname.endswith(".mic.wav"):
                # Strictly isolated from game-audio `.wav` so audio_worker.py never reads mic audio
                cid = _strip_compound_suffix(item, ".mic.wav")
                stems.setdefault(cid, {})["mic_wav"] = item
            elif lname.endswith(".meta.json"):
                cid = _strip_compound_suffix(item, ".meta.json")
                stems.setdefault(cid, {})["meta"] = item
            elif item.suffix.lower() == ".mp4":
                cid = item.stem
                stems.setdefault(cid, {})["mp4"] = item
            elif item.suffix.lower() == ".wav":
                cid = item.stem
                stems.setdefault(cid, {})["wav"] = item

        for cid, files in sorted(stems.items()):
            if cid in clips_by_id:
                continue
            if require_ext == "pair" and ("mp4" not in files or "wav" not in files):
                continue
            if require_ext == ".wav" and "wav" not in files:
                continue
            if require_ext == ".mp4" and "mp4" not in files:
                continue
            resolved_game = game if game != "unknown" else infer_game_from_clip_id(cid)
            clips_by_id[cid] = ClipItem(
                clip_id=cid,
                station_id=station_id,
                game=resolved_game,
                raw_dir=folder,
                mp4_path=files.get("mp4"),
                wav_path=files.get("wav"),
                input_jsonl_path=files.get("input"),
                meta_json_path=files.get("meta"),
                narration_jsonl_path=files.get("narration"),
                mic_wav_path=files.get("mic_wav"),
                mic_ptt_path=files.get("mic_ptt"),
            )

    return [clips_by_id[cid] for cid in sorted(clips_by_id)]


def atomic_write_text(path: Path, content: str) -> None:
    """Write text atomically using a unique mkstemp temp file (concurrent-writer safe)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content)
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def atomic_write_json(path: Path, data: Any, *, minified: bool = False) -> None:
    if minified:
        text = json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n"
    else:
        text = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    atomic_write_text(path, text)


def atomic_write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    lines = [json.dumps(rec, ensure_ascii=False, separators=(",", ":")) for rec in records]
    content = ("\n".join(lines) + "\n") if lines else ""
    atomic_write_text(path, content)


def read_jsonl(path: Path) -> tuple[list[dict[str, Any]], int]:
    """Read a JSONL file, returning (parsed_records, malformed_line_count)."""
    if not path.exists():
        return [], 0
    records: list[dict[str, Any]] = []
    malformed = 0
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            if isinstance(obj, dict):
                records.append(obj)
            else:
                malformed += 1
        except json.JSONDecodeError:
            malformed += 1
    return records, malformed


@contextmanager
def _token_file_lock(lock_path: Path, *, timeout_s: float = 15.0, stale_s: float = 60.0) -> Iterator[None]:
    """Atomic O_CREAT | O_EXCL lockfile with owner-token verification on unlink."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    token = f"{os.getpid()}:{uuid.uuid4().hex}\n"
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            try:
                os.write(fd, token.encode("ascii"))
            finally:
                os.close(fd)
            break
        except FileExistsError:
            try:
                st = lock_path.stat()
                if (time.time() - st.st_mtime) > stale_s:
                    stale_content = lock_path.read_text(encoding="ascii", errors="ignore")
                    # Re-verify before breaking stale lock so we don't delete a freshly acquired lock
                    if lock_path.exists() and lock_path.read_text(encoding="ascii", errors="ignore") == stale_content:
                        lock_path.unlink(missing_ok=True)
                        continue
            except OSError:
                pass
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Timed out waiting for lock: {lock_path}") from None
            time.sleep(0.05)
    try:
        yield
    finally:
        try:
            if lock_path.exists() and lock_path.read_text(encoding="ascii", errors="ignore") == token:
                lock_path.unlink(missing_ok=True)
        except OSError:
            pass


def append_error(workspace: Path, clip_id: str, stage: str, error: str) -> Path:
    """Append a compact, secret-redacted error entry to receipts/errors.jsonl under lock."""
    receipts_dir = workspace / "receipts"
    receipts_dir.mkdir(parents=True, exist_ok=True)
    err_path = receipts_dir / "errors.jsonl"
    entry = {
        "clip_id": clip_id,
        "stage": stage,
        "error": redact_secrets(error)[:500],
        "ts": utc_now_iso(),
    }
    line = json.dumps(entry, ensure_ascii=False, separators=(",", ":")) + "\n"
    with _token_file_lock(receipts_dir / ".errors.lock"):
        with err_path.open("a", encoding="utf-8") as fh:
            fh.write(line)
    return err_path


def run_with_single_retry(
    fn: Callable[[], T],
    *,
    workspace: Path,
    clip_id: str,
    stage: str,
    retry_delay_s: float = 1.0,
) -> T | None:
    """Execute fn(); retry transient errors once; skip retry on permanent errors (P2-8)."""
    last_exc: Exception | None = None
    for attempt in range(2):
        try:
            return fn()
        except (ValueError, FileNotFoundError, NonRetryableAPIError) as exc:
            last_exc = exc
            break
        except Exception as exc:
            last_exc = exc
            if attempt == 0 and retry_delay_s > 0:
                time.sleep(retry_delay_s)
    append_error(workspace, clip_id, stage, f"{type(last_exc).__name__}: {last_exc}")
    return None


@contextmanager
def batch_lock(workspace: Path, *, timeout_s: float = 15.0, stale_s: float = 60.0) -> Iterator[None]:
    """Atomic O_CREAT | O_EXCL lockfile around active_batch.json state mutations (P1-9)."""
    receipts_dir = workspace / "receipts"
    with _token_file_lock(receipts_dir / ".batch.lock", timeout_s=timeout_s, stale_s=stale_s):
        yield


def _heartbeat_path(workspace: Path, stage: str | None = None) -> Path:
    if stage:
        return workspace / "receipts" / f"worker.{slugify_label(stage)}.heartbeat"
    return workspace / "receipts" / "worker.heartbeat"


def touch_worker_heartbeat(workspace: Path, stage: str, *, batch_id: str | None = None) -> Path:
    """Write/refresh stage-scoped receipts/worker.<stage>.heartbeat so parallel workers don't race."""
    hb_path = _heartbeat_path(workspace, stage)
    atomic_write_json(
        hb_path,
        {
            "pid": os.getpid(),
            "stage": stage,
            "batch_id": batch_id,
            "epoch": round(time.time(), 2),
            "timestamp": utc_now_iso(),
        },
        minified=True,
    )
    return hb_path


def clear_worker_heartbeat(workspace: Path, stage: str | None = None) -> None:
    if stage is not None:
        _heartbeat_path(workspace, stage).unlink(missing_ok=True)
    else:
        receipts_dir = workspace / "receipts"
        if receipts_dir.exists():
            for p in receipts_dir.glob("worker.*.heartbeat"):
                p.unlink(missing_ok=True)
        (receipts_dir / "worker.heartbeat").unlink(missing_ok=True)


class StopClock:
    """Clean Cron stop-window helper supporting --stop-at HH:MM and --max-minutes N."""

    def __init__(self, *, stop_at: str | None = None, max_minutes: float | None = None) -> None:
        self._start_mono = time.monotonic()
        self._max_seconds = float(max_minutes) * 60.0 if max_minutes and max_minutes > 0 else None
        self._stop_deadline: float | None = None
        if stop_at:
            parts = stop_at.strip().split(":")
            if len(parts) != 2 or not all(p.isdigit() for p in parts):
                raise ValueError(f"Invalid --stop-at format {stop_at!r}; expected HH:MM (24-hour)")
            hour, minute = int(parts[0]), int(parts[1])
            if not (0 <= hour <= 23 and 0 <= minute <= 59):
                raise ValueError(f"Invalid --stop-at time {stop_at!r}; hour must be 00-23, minute 00-59")
            now = datetime.now()
            target = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
            if target <= now:
                target = target + timedelta(days=1)
            self._stop_deadline = target.timestamp()

    def check(self) -> tuple[bool, str | None]:
        if self._max_seconds is not None and (time.monotonic() - self._start_mono) >= self._max_seconds:
            return True, "max_minutes_reached"
        if self._stop_deadline is not None and time.time() >= self._stop_deadline:
            return True, "stop_at_window_reached"
        return False, None


def load_completed_clip_ids(workspace: Path) -> set[str]:
    """Return all clip_ids already finalized in receipts/completed_clips.jsonl."""
    records, _ = read_jsonl(workspace / "receipts" / "completed_clips.jsonl")
    return {str(r["clip_id"]) for r in records if r.get("clip_id")}


def append_completed_clip_ids(workspace: Path, batch_id: str, clip_ids: list[str]) -> Path:
    """Append finalized clip_ids to receipts/completed_clips.jsonl under lock (deduplicated)."""
    receipts_dir = workspace / "receipts"
    receipts_dir.mkdir(parents=True, exist_ok=True)
    path = receipts_dir / "completed_clips.jsonl"
    with _token_file_lock(receipts_dir / ".completed.lock"):
        existing = load_completed_clip_ids(workspace)
        ts = utc_now_iso()
        with path.open("a", encoding="utf-8") as fh:
            for cid in clip_ids:
                if cid in existing:
                    continue
                existing.add(cid)
                fh.write(
                    json.dumps({"clip_id": cid, "batch_id": batch_id, "completed_at": ts}, separators=(",", ":"))
                    + "\n"
                )
    return path


def load_active_batch(workspace: Path) -> dict[str, Any] | None:
    """Load receipts/active_batch.json if an open (non-completed) batch exists (TOCTOU-safe)."""
    path = workspace / "receipts" / "active_batch.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict) or data.get("state") == "completed":
        return None
    return data


def update_active_batch_state(workspace: Path, state: str, **extra: Any) -> dict[str, Any] | None:
    with batch_lock(workspace):
        path = workspace / "receipts" / "active_batch.json"
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (FileNotFoundError, OSError, json.JSONDecodeError):
            return None
        data["state"] = state
        data["updated_at"] = utc_now_iso()
        data.update(extra)
        atomic_write_json(path, data)
        return data


def claim_or_resume_active_batch(
    workspace: Path,
    *,
    batch_size: int = 10,
    station_filter: str | None = None,
    require_ext: str | None = "pair",
    dry_run: bool = False,
) -> tuple[dict[str, Any] | None, list[ClipItem]]:
    """Lock the next N complete (.mp4 + .wav) unprocessed clips, or resume the active batch.

    Never moves or modifies files in queue/raw/. Uses an atomic lockfile so parallel
    Audio + Vision workers cannot race on batch creation (P0-4, P1-9).
    When `dry_run=True`, performs a read-only preview without mutating receipts.
    """
    ensure_workspace_dirs(workspace)
    with batch_lock(workspace):
        all_candidates = discover_clips(workspace, station_filter=station_filter, require_ext=None)
        complete_clips = [c for c in all_candidates if c.mp4_path is not None and c.wav_path is not None]
        orphans = [c for c in all_candidates if c.mp4_path is None or c.wav_path is None]

        # If caller explicitly asked for single extension in unit tests/special cases, honor require_ext
        if require_ext in {".mp4", ".wav"}:
            pool = [
                c
                for c in all_candidates
                if (require_ext == ".mp4" and c.mp4_path is not None)
                or (require_ext == ".wav" and c.wav_path is not None)
            ]
        else:
            pool = complete_clips
            if not dry_run:
                for orph in orphans:
                    missing = ".mp4" if orph.mp4_path is None else ".wav"
                    append_error(
                        workspace,
                        orph.clip_id,
                        "hopper_claim",
                        f"Skipped incomplete orphan clip (missing {missing})",
                    )

        by_id = {c.clip_id: c for c in pool}
        active = load_active_batch(workspace)
        if active is not None:
            locked_ids = [str(cid) for cid in active.get("clip_ids", [])]
            selected = [by_id[cid] for cid in locked_ids if cid in by_id]
            return active, selected

        completed = load_completed_clip_ids(workspace)
        pending = [c for c in pool if c.clip_id not in completed]
        if not pending:
            return None, []

        chosen = pending[:batch_size] if batch_size > 0 else pending
        batch_id = f"{datetime.now(UTC).strftime('batch_%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:4]}"
        batch_obj: dict[str, Any] = {
            "batch_id": batch_id,
            "state": "pass1_running",
            "batch_size": batch_size,
            "station_filter": station_filter or "all",
            "clip_ids": [c.clip_id for c in chosen],
            "hopper_remaining": max(0, len(pending) - len(chosen)),
            "created_at": utc_now_iso(),
            "updated_at": utc_now_iso(),
        }
        if not dry_run:
            atomic_write_json(workspace / "receipts" / "active_batch.json", batch_obj)
        return batch_obj, chosen


def verify_and_write_pass1_receipt(
    workspace: Path,
    *,
    station_filter: str | None = None,
    model_name: str = PASS1_DEFAULT_MODEL,
    clip_ids_filter: list[str] | None = None,
) -> dict[str, Any]:
    """Deterministically verify Pass 1 outputs (existence + valid JSONL + non-empty visual).

    Always validates EVERY clip_id in active_batch.json (never drops missing .mp4 IDs or
    allows a partial --station filter to pass the gate early — P1-9).
    """
    dirs = ensure_workspace_dirs(workspace)
    active = load_active_batch(workspace)
    if clip_ids_filter is not None:
        target_ids = list(clip_ids_filter)
    elif active is not None:
        target_ids = [str(cid) for cid in active.get("clip_ids", [])]
    else:
        mp4_clips = discover_clips(workspace, station_filter=station_filter, require_ext=".mp4")
        target_ids = [c.clip_id for c in mp4_clips]

    audio_dir = dirs["pass1_audio"]
    visual_dir = dirs["pass1_visual"]

    matched = 0
    missing_audio: list[str] = []
    missing_visual: list[str] = []
    malformed_audio: list[str] = []
    malformed_visual: list[str] = []
    failed_clips: list[str] = []

    for cid in target_ids:
        a_path = audio_dir / f"{cid}.audio.jsonl"
        v_path = visual_dir / f"{cid}.visual.jsonl"
        ok_a = False
        ok_v = False

        if not a_path.exists():
            missing_audio.append(cid)
        else:
            _, bad_a = read_jsonl(a_path)
            if bad_a > 0:
                malformed_audio.append(cid)
            else:
                ok_a = True

        if not v_path.exists():
            missing_visual.append(cid)
        else:
            v_rows, bad_v = read_jsonl(v_path)
            if bad_v > 0 or len(v_rows) == 0:
                malformed_visual.append(cid)
            else:
                ok_v = True

        if ok_a and ok_v:
            matched += 1
        else:
            failed_clips.append(cid)

    ready = len(target_ids) > 0 and len(failed_clips) == 0
    receipt = {
        "stage": "pass1",
        "timestamp": utc_now_iso(),
        "batch_id": active.get("batch_id") if active else None,
        "pass1_model": model_name,
        "station_filter": station_filter or "all",
        "total_mp4_clips": len(target_ids),
        "audio_jsonl_count": len(target_ids) - len(missing_audio),
        "visual_jsonl_count": len(target_ids) - len(missing_visual),
        "matched_clips": matched,
        "missing_audio": missing_audio,
        "missing_visual": missing_visual,
        "malformed_audio": malformed_audio,
        "malformed_visual": malformed_visual,
        "failed_clip_ids": failed_clips,
        "ready_for_pass2_swap": ready,
    }
    atomic_write_json(dirs["receipts"] / "pass1_done.json", receipt)
    if active is not None:
        update_active_batch_state(workspace, "ready_for_pass2_swap" if ready else "pass1_running")
    return receipt


def _validate_http_url(url: str, *, has_auth_key: bool = False) -> str:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in {"http", "https"}:
        raise ValueError(f"Unsupported API URL scheme: {parsed.scheme!r} (must be http or https)")
    if parsed.scheme == "http" and has_auth_key:
        host = (parsed.hostname or "").lower()
        if host not in LOOPBACK_HOSTS:
            raise ValueError(
                f"Refusing to send UNSLOTH_API_KEY over plaintext http:// to non-loopback host {host!r}. "
                "Use https:// or a loopback endpoint."
            )
    return url


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Block HTTP redirects so Authorization headers cannot leak to another host."""

    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> Any:
        raise NonRetryableAPIError(f"Refusing HTTP {code} redirect to {redact_secrets(str(newurl))}", status_code=code)


class UnslothOpenAIClient:
    """Minimal zero-dependency OpenAI-compatible client for Unsloth Studio."""

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        timeout_s: float = 300.0,
    ) -> None:
        self.api_key = api_key if api_key is not None else get_api_key()
        self.base_url = _validate_http_url(
            (base_url or default_api_base()).rstrip("/"),
            has_auth_key=bool(self.api_key),
        )
        self.timeout_s = timeout_s
        self._opener = urllib.request.build_opener(_NoRedirectHandler())

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _redact(self, text: str) -> str:
        return redact_secrets(text, extra_secrets=(self.api_key,) if self.api_key else ())

    def list_models(self) -> list[str]:
        url = _validate_http_url(f"{self.base_url}/models", has_auth_key=bool(self.api_key))
        req = urllib.request.Request(url, headers=self._headers(), method="GET")  # noqa: S310
        try:
            with self._opener.open(req, timeout=self.timeout_s) as resp:  # noqa: S310
                payload = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = self._redact(exc.read().decode("utf-8", errors="replace"))[:400]
            msg = f"Unsloth API /models HTTP {exc.code}: {detail}"
            if exc.code in {400, 401, 403, 404}:
                raise NonRetryableAPIError(msg, status_code=exc.code) from exc
            raise RuntimeError(msg) from exc
        data = payload.get("data", [])
        return [str(m.get("id", "")) for m in data if isinstance(m, dict) and m.get("id")]

    def resolve_model_id(self, alias: str) -> str | None:
        """Resolve a short alias to the exact /v1/models ID; raise on auth/network errors (P1-4)."""
        models = self.list_models()
        target_exact = alias.strip().lower()
        for m in models:
            if m.lower() == target_exact:
                return m
        target_norm = normalize_model_token(alias)
        for m in models:
            if target_norm and target_norm in normalize_model_token(m):
                return m
        return None

    def is_model_loaded(self, model_name: str) -> bool:
        return self.resolve_model_id(model_name) is not None

    def chat_completions(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        temperature: float = 0.1,
        max_tokens: int = 2048,
        response_format: dict[str, Any] | None = None,
        extra_body: dict[str, Any] | None = None,
    ) -> str:
        url = _validate_http_url(f"{self.base_url}/chat/completions", has_auth_key=bool(self.api_key))
        body: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if response_format is not None:
            body["response_format"] = response_format
        if extra_body:
            body.update(extra_body)

        encoded = json.dumps(body, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(url, data=encoded, headers=self._headers(), method="POST")  # noqa: S310
        try:
            with self._opener.open(req, timeout=self.timeout_s) as resp:  # noqa: S310
                payload = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = self._redact(exc.read().decode("utf-8", errors="replace"))[:400]
            msg = f"Unsloth API HTTP {exc.code}: {detail}"
            if exc.code in {400, 401, 403, 404}:
                raise NonRetryableAPIError(msg, status_code=exc.code) from exc
            raise RuntimeError(msg) from exc

        choices = payload.get("choices", [])
        if not choices:
            raise RuntimeError(f"Unsloth API returned empty choices: {payload}")
        content = choices[0].get("message", {}).get("content", "")
        if isinstance(content, list):
            parts = [p.get("text", "") for p in content if isinstance(p, dict)]
            return "".join(parts).strip()
        return str(content).strip()
