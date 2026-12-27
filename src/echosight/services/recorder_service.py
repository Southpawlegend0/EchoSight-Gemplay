"""Canonical passive recorder service with real-time TelemetryBus hooks and session indexing."""

from __future__ import annotations

import datetime as dt
import json
import os
import re
import shutil
import tempfile
import threading
import time
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from echosight import __version__
from echosight.action_format import SubTick, format_subticks_as_action_token
from echosight.capture_audio import MicThinkAloudRecorder, WasapiLoopbackRecorder
from echosight.capture_video import AsyncFrameWriter, ScreenCapturer
from echosight.config import CaptureConfig, parse_resolution, safe_disk_usage_gb, sanitize_slug
from echosight.services.telemetry import TelemetryBus, TelemetrySnapshot
from echosight.win32_input import (
    CAPTURE_PROBE_LOCK,
    HotkeyWatcher,
    RawMouseListener,
    get_cursor_state,
    get_display_scaling_percent,
    get_foreground_window_info,
    get_os_calibration_meta,
    high_res_timer,
    is_enhance_pointer_precision_enabled,
    play_chime,
    poll_active_keys,
    sleep_until,
)

_TRAILING_NUM_RE = re.compile(r"^(.*?)_(\d+)$")
_DATE_PREFIX_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})(?:$|_)")
_DATE_EXACT_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_LEGACY_STAMP_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})_(.+)_(\d+)$")
_SESSION_DIR_LOCK = threading.Lock()

AUDIO_SILENT_WARN_S = 10.0
AUDIO_LOW_WARN_S = 15.0
AUDIO_GAP_WARN_S = 15.0
AUDIO_SILENT_PEAK_DBFS = -45.0
AUDIO_SILENT_RMS_DBFS = -60.0
AUDIO_LOW_PEAK_DBFS = -20.0
AUDIO_LOW_RMS_DBFS = -42.0


def classify_audio_health(
    elapsed_s: float,
    session_peak_dbfs: float,
    session_rms_dbfs: float,
    seconds_since_audible: float,
) -> tuple[str, str]:
    """Classify recording audio health into `(status, short_hud_note)` (`ok`/`silent`/`low`/`gap`)."""
    if elapsed_s >= AUDIO_SILENT_WARN_S and (
        session_peak_dbfs < AUDIO_SILENT_PEAK_DBFS or session_rms_dbfs < AUDIO_SILENT_RMS_DBFS
    ):
        note = (
            f"Silent audio {session_peak_dbfs:.0f}dB"
            if session_peak_dbfs > -100.0
            else "Silent audio!"
        )
        return "silent", note
    if elapsed_s >= AUDIO_LOW_WARN_S and (
        session_peak_dbfs < AUDIO_LOW_PEAK_DBFS and session_rms_dbfs < AUDIO_LOW_RMS_DBFS
    ):
        return "low", f"Low audio {session_peak_dbfs:.0f}dB"
    if elapsed_s >= AUDIO_GAP_WARN_S and seconds_since_audible >= AUDIO_GAP_WARN_S:
        return "gap", f"Audio quiet {int(seconds_since_audible)}s"
    return "ok", ""


def advance_tick_deadline(
    next_tick: float,
    now: float,
    input_period_s: float,
    stall_threshold_s: float,
) -> tuple[float, bool]:
    """Advance 30 Hz tick deadline, resyncing to `now` after an OS scheduler stall."""
    if now - next_tick > stall_threshold_s:
        return now + input_period_s, True
    return next_tick + input_period_s, False


@dataclass(frozen=True)
class SessionSummary:
    session_dir: Path
    game: str
    tag: str
    stamp: str
    duration_s: float
    windows: int
    frames_written: int
    size_mb: float
    resolution: str
    started_utc: str = ""
    date: str = ""


@dataclass(frozen=True)
class BucketStats:
    name: str
    duration_s: float
    sessions: int
    windows: int
    size_mb: float
    pct_of_total: float


@dataclass(frozen=True)
class DatasetStats:
    total_duration_s: float
    total_sessions: int
    total_windows: int
    total_size_mb: float
    by_game: list[BucketStats] = field(default_factory=list)
    by_task: list[BucketStats] = field(default_factory=list)
    by_game_task: dict[str, list[BucketStats]] = field(default_factory=dict)
    by_date: list[BucketStats] = field(default_factory=list)


@dataclass(frozen=True)
class ReorganizeResult:
    moved: list[tuple[Path, Path]]
    already_organized: int
    skipped: list[tuple[Path, str]]


def format_duration(seconds: float, compact: bool = False) -> str:
    """Format a duration in seconds as a clean human-readable string."""
    total_s = max(0.0, float(seconds))
    if total_s < 60.0:
        if compact:
            return f"{total_s:.1f}s"
        return f"{total_s:.1f}s" if total_s < 10.0 else f"{int(round(total_s))}s"
    whole = int(round(total_s))
    hours, rem = divmod(whole, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours}h {minutes:02d}m {secs:02d}s"
    return f"{minutes}m {secs:02d}s"


def _extract_session_date(stamp: str, started_utc: str = "", parent_name: str = "") -> str:
    """Extract YYYY-MM-DD date from session folder name, parent date folder, or UTC timestamp."""
    m = _DATE_PREFIX_RE.match(stamp)
    if m:
        return m.group(1)
    if _DATE_EXACT_RE.match(parent_name):
        return parent_name
    if len(started_utc) >= 10 and _DATE_EXACT_RE.match(started_utc[:10]):
        return started_utc[:10]
    return "unknown"


def _infer_game_and_tag(sdir: Path, raw_root: Path, meta: dict) -> tuple[str, str]:
    """Resolve (game, tag) from meta.json, falling back to folder hierarchy or legacy stamp."""
    game = str(meta.get("game", "")).strip()
    tag = str(meta.get("tag", "")).strip()

    try:
        rel_parts = sdir.relative_to(raw_root).parts
    except ValueError:
        rel_parts = ()

    # Nested layout: <raw_root>/<Game>/<Task>/<YYYY-MM-DD>/<stamp>
    if len(rel_parts) >= 4 and _DATE_EXACT_RE.match(rel_parts[-2]):
        if not game:
            game = rel_parts[-4]
        if not tag:
            tag = rel_parts[-3]
    elif len(rel_parts) >= 2:
        if not game:
            game = rel_parts[0]

    if not game:
        game = sdir.parent.name or "untitled"

    # Extract tag from legacy `<YYYY-MM-DD>_<game>_<tag>_<num>` folder name if still missing
    if not tag:
        m = _LEGACY_STAMP_RE.match(sdir.name)
        if m:
            middle = m.group(2)
            g_slug = sanitize_slug(game, "untitled").lower()
            prefix = f"{g_slug}_"
            if middle.lower().startswith(prefix) and len(middle) > len(prefix):
                tag = middle[len(prefix) :]
            elif "_" in middle:
                tag = middle.split("_", 1)[1]

    if not tag:
        tag = "session"
    return game, tag


def _sanitize_slug(text: str, fallback: str) -> str:
    return sanitize_slug(text, fallback=fallback)


def session_sort_key(stamp: str, started_utc: str = "") -> tuple[str, str, int]:
    """Natural sort key so `_100` sorts newer than `_99` and UTC timestamps break ties."""
    date_fallback = _extract_session_date(stamp, started_utc=started_utc)
    time_key = started_utc if started_utc else (date_fallback if date_fallback != "unknown" else "")
    m = _TRAILING_NUM_RE.match(stamp)
    if m:
        prefix, num_str = m.group(1), m.group(2)
        return (time_key, prefix, int(num_str))
    return (time_key, stamp, 0)


def build_session_dir(raw_root: Path, game: str, tag: str = "") -> Path:
    """Atomically reserve a descriptive, auto-numbered session directory:

    D:\\EchoSightData\\raw\\<Game>\\<task>\\YYYY-MM-DD\\YYYY-MM-DD_<game>_<task>_01
    """
    game_dir_name = sanitize_slug(game, "untitled")
    game_slug = game_dir_name.lower()
    tag_slug = sanitize_slug(tag, "session").lower() if tag.strip() else "session"
    date_str = dt.datetime.now().strftime("%Y-%m-%d")

    # Enforce Windows MAX_PATH (< 250 chars including longest child file `audio_stereo_part99.wav`)
    max_child_suffix = len("audio_stereo_part99.wav") + 1
    max_session_path = 250 - max_child_suffix

    def _estimate_len(g_dir: str, t_dir: str, g_leaf: str, t_leaf: str) -> int:
        leaf = f"{date_str}_{g_leaf}_{t_leaf}_99"
        return len(str(raw_root / g_dir / t_dir / date_str / leaf))

    if _estimate_len(game_dir_name, tag_slug, game_slug, tag_slug) > max_session_path:
        game_dir_name = game_dir_name[:24].rstrip("_-") or "untitled"
        tag_slug = tag_slug[:24].rstrip("_-") or "session"
        game_slug = game_dir_name.lower()[:16].rstrip("_-") or "untitled"
        leaf_tag = tag_slug[:16].rstrip("_-") or "session"
        if _estimate_len(game_dir_name, tag_slug, game_slug, leaf_tag) > max_session_path:
            game_slug = game_slug[:8] or "g"
            leaf_tag = leaf_tag[:8] or "t"
    else:
        leaf_tag = tag_slug

    parent = raw_root / game_dir_name / tag_slug / date_str
    with _SESSION_DIR_LOCK:
        parent.mkdir(parents=True, exist_ok=True)

    prefix = f"{date_str}_{game_slug}_{leaf_tag}_"
    idx = 1
    while True:
        candidate = parent / f"{prefix}{idx:02d}"
        try:
            candidate.mkdir(parents=False, exist_ok=False)
            return candidate
        except FileExistsError:
            idx += 1


def _dir_size_mb(path: Path) -> float:
    total = 0
    try:
        for p in path.rglob("*"):
            if p.is_file():
                total += p.stat().st_size
    except OSError:
        pass
    return round(total / (1024 * 1024), 2)


_SKIP_SCAN_DIRS = frozenset({"frames", "audio", "frames_720p", "chunks", "__pycache__", ".git"})


def _scandir_session_dirs(raw_root: Path) -> list[Path]:
    """Fast os.scandir traversal finding directories containing ticks.jsonl while skipping frames/."""
    if not raw_root.exists():
        return []
    found: list[Path] = []
    stack: list[Path] = [raw_root]
    while stack:
        current = stack.pop()
        try:
            with os.scandir(current) as it:
                subdirs: list[Path] = []
                has_ticks = False
                for entry in it:
                    if entry.name == "ticks.jsonl" and entry.is_file(follow_symlinks=False):
                        has_ticks = True
                    elif entry.is_dir(follow_symlinks=False):
                        if entry.name.lower() not in _SKIP_SCAN_DIRS and not entry.name.startswith(".staging_"):
                            subdirs.append(Path(entry.path))
                if has_ticks:
                    found.append(current)
                else:
                    stack.extend(subdirs)
        except OSError:
            continue
    return found


def _write_json_atomic(path: Path, data: dict) -> None:
    """Atomically write JSON with Windows PermissionError retry (P1-5)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2)
            fh.write("\n")
        for attempt in range(5):
            try:
                os.replace(tmp_path, path)
                return
            except PermissionError:
                if attempt >= 4:
                    raise
                time.sleep(0.05 * (attempt + 1))
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def list_recent_sessions(raw_root: Path, limit: int | None = 80) -> list[SessionSummary]:
    """Scan raw_root for recorded sessions, newest first. Pass limit=None for all sessions."""
    if not raw_root.exists():
        return []

    found: list[SessionSummary] = []
    for sdir in _scandir_session_dirs(raw_root):
        meta_path = sdir / "meta.json"
        meta: dict = {}
        if meta_path.exists():
            try:
                loaded = json.loads(meta_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    meta = loaded
            except Exception:
                meta = {}
        shape = meta.get("frame_shape")
        res_str = f"{shape[0]}x{shape[1]}" if isinstance(shape, list) and len(shape) == 2 else "—"
        started_utc = str(meta.get("started_utc", ""))
        game, tag = _infer_game_and_tag(sdir, raw_root, meta)
        date_str = _extract_session_date(sdir.name, started_utc=started_utc, parent_name=sdir.parent.name)
        meta_bytes = meta.get("total_bytes")
        if isinstance(meta_bytes, (int, float)) and meta_bytes >= 0:
            size_mb = round(float(meta_bytes) / (1024 * 1024), 2)
        else:
            size_mb = _dir_size_mb(sdir)
        found.append(
            SessionSummary(
                session_dir=sdir,
                game=game,
                tag=tag,
                stamp=sdir.name,
                duration_s=float(meta.get("duration_s", 0.0)),
                windows=int(meta.get("windows_recorded", 0)),
                frames_written=int(meta.get("frames_written", 0)),
                size_mb=size_mb,
                resolution=res_str,
                started_utc=started_utc,
                date=date_str,
            )
        )
    found.sort(key=lambda s: session_sort_key(s.stamp, s.started_utc), reverse=True)
    return found if limit is None else found[:limit]


def _build_buckets(
    grouped: dict[str, list[SessionSummary]],
    total_duration_s: float,
    sort_by_name_desc: bool = False,
) -> list[BucketStats]:
    buckets: list[BucketStats] = []
    for name, items in grouped.items():
        dur = sum(s.duration_s for s in items)
        pct = (dur / total_duration_s * 100.0) if total_duration_s > 0 else 0.0
        buckets.append(
            BucketStats(
                name=name,
                duration_s=round(dur, 3),
                sessions=len(items),
                windows=sum(s.windows for s in items),
                size_mb=round(sum(s.size_mb for s in items), 2),
                pct_of_total=round(pct, 1),
            )
        )
    if sort_by_name_desc:
        buckets.sort(key=lambda b: b.name, reverse=True)
    else:
        buckets.sort(key=lambda b: (-b.duration_s, b.name.lower()))
    return buckets


def summarize_sessions(sessions: list[SessionSummary]) -> DatasetStats:
    """Compute overall, per-game, per-task, per-(game, task), and per-date duration & % stats."""
    total_dur = round(sum(s.duration_s for s in sessions), 3)
    total_win = sum(s.windows for s in sessions)
    total_mb = round(sum(s.size_mb for s in sessions), 2)

    games: dict[str, list[SessionSummary]] = defaultdict(list)
    tasks: dict[str, list[SessionSummary]] = defaultdict(list)
    dates: dict[str, list[SessionSummary]] = defaultdict(list)
    game_tasks: dict[str, dict[str, list[SessionSummary]]] = defaultdict(lambda: defaultdict(list))

    for s in sessions:
        g_key = s.game or "untitled"
        t_key = s.tag or "session"
        d_key = s.date or _extract_session_date(s.stamp, s.started_utc, s.session_dir.parent.name)
        games[g_key].append(s)
        tasks[t_key].append(s)
        dates[d_key].append(s)
        game_tasks[g_key][t_key].append(s)

    by_game_task = {
        g: _build_buckets(tmap, total_duration_s=total_dur)
        for g, tmap in game_tasks.items()
    }

    return DatasetStats(
        total_duration_s=total_dur,
        total_sessions=len(sessions),
        total_windows=total_win,
        total_size_mb=total_mb,
        by_game=_build_buckets(games, total_duration_s=total_dur),
        by_task=_build_buckets(tasks, total_duration_s=total_dur),
        by_game_task=by_game_task,
        by_date=_build_buckets(dates, total_duration_s=total_dur, sort_by_name_desc=True),
    )


def reorganize_sessions(raw_root: Path, dry_run: bool = False) -> ReorganizeResult:
    """Move existing session directories under raw_root into <raw_root>/<Game>/<task>/<YYYY-MM-DD>/<stamp>.

    Preserves the full session folder name, skips collisions safely, and prunes empty legacy parent dirs.
    """
    moved: list[tuple[Path, Path]] = []
    skipped: list[tuple[Path, str]] = []
    already_organized = 0

    if not raw_root.exists():
        return ReorganizeResult(moved=moved, already_organized=0, skipped=skipped)

    session_dirs = sorted(_scandir_session_dirs(raw_root))
    old_parents: set[Path] = set()

    for sdir in session_dirs:
        meta_path = sdir / "meta.json"
        meta: dict = {}
        if meta_path.exists():
            try:
                loaded = json.loads(meta_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    meta = loaded
            except Exception:
                meta = {}

        game_raw, tag_raw = _infer_game_and_tag(sdir, raw_root, meta)
        game_dir_name = sanitize_slug(game_raw, "untitled")
        tag_slug = sanitize_slug(tag_raw, "session").lower()
        date_str = _extract_session_date(
            sdir.name,
            started_utc=str(meta.get("started_utc", "")),
            parent_name=sdir.parent.name,
        )

        target_parent = raw_root / game_dir_name / tag_slug / date_str
        target_dir = target_parent / sdir.name

        try:
            resolved_src = sdir.resolve()
            resolved_dst = target_dir.resolve()
            if resolved_src == resolved_dst:
                already_organized += 1
                continue
            if resolved_dst.is_relative_to(resolved_src):
                skipped.append((sdir, f"Target is inside source directory: {target_dir}"))
                continue
        except OSError:
            pass

        if target_dir.exists():
            skipped.append((sdir, f"Target already exists: {target_dir}"))
            continue

        if not dry_run:
            try:
                target_parent.mkdir(parents=True, exist_ok=True)
                old_parents.add(sdir.parent)
                shutil.move(str(sdir), str(target_dir))
            except OSError as exc:
                skipped.append((sdir, str(exc)))
                continue
        moved.append((sdir, target_dir))

    if not dry_run:
        # Prune any now-empty legacy folders beneath raw_root (deepest first)
        raw_resolved = raw_root.resolve()
        for parent in sorted(old_parents, key=lambda p: len(p.parts), reverse=True):
            cur = parent
            while cur != raw_root:
                try:
                    if cur.resolve() == raw_resolved:
                        break
                    if cur.exists() and cur.is_dir() and not any(cur.iterdir()):
                        cur.rmdir()
                    else:
                        break
                except OSError:
                    break
                cur = cur.parent

    return ReorganizeResult(moved=moved, already_organized=already_organized, skipped=skipped)


def _disk_free_gb(path: Path) -> float:
    usage = safe_disk_usage_gb(path)
    return round(usage[0], 1) if usage is not None else 0.0


class RecorderService:
    """Thread-safe canonical passive recorder used by both CLI and EchoSight Control Hub."""

    def __init__(
        self,
        telemetry: TelemetryBus | None = None,
        on_log: Callable[[str], None] | None = None,
        on_session_saved: Callable[[Path], None] | None = None,
    ) -> None:
        self.telemetry = telemetry or TelemetryBus()
        self._on_log = on_log or (lambda msg: None)
        self._on_session_saved = on_session_saved or (lambda _p: None)

        self._lock = threading.Lock()
        self._recording = False
        self._stop_requested = threading.Event()
        self._kill_requested = threading.Event()
        self._worker: threading.Thread | None = None
        self._last_session_dir: Path | None = None

    @property
    def is_recording(self) -> bool:
        with self._lock:
            return self._recording

    @property
    def last_session_dir(self) -> Path | None:
        return self._last_session_dir

    @property
    def was_killed(self) -> bool:
        return self._kill_requested.is_set()

    def start(
        self,
        game: str,
        cfg: CaptureConfig,
        tag: str = "",
        max_seconds: float | None = None,
        safety_tripped: threading.Event | None = None,
    ) -> bool:
        if safety_tripped is not None and safety_tripped.is_set():
            return False
        with self._lock:
            if self._recording:
                return False
            self._recording = True
            self._stop_requested.clear()
            self._kill_requested.clear()

        self._worker = threading.Thread(
            target=self._run,
            args=(game, tag, cfg, max_seconds, safety_tripped),
            name="EchoSightRecorderEngine",
            daemon=True,
        )
        self._worker.start()
        return True

    def stop(self) -> None:
        self._stop_requested.set()

    def join(self, timeout: float | None = 5.0) -> None:
        if self._worker is not None:
            self._worker.join(timeout=timeout)

    def _run(
        self,
        game: str,
        tag: str,
        cfg: CaptureConfig,
        max_seconds: float | None,
        safety_tripped: threading.Event | None = None,
    ) -> None:
        if safety_tripped is not None and safety_tripped.is_set():
            with self._lock:
                self._recording = False
            return
        capturer: ScreenCapturer | None = None
        mouse_listener: RawMouseListener | None = None
        writer: AsyncFrameWriter | None = None
        audio_rec: WasapiLoopbackRecorder | None = None
        mic_rec: MicThinkAloudRecorder | None = None
        window_idx = 0
        latest_frame_t = 0.0
        frame_shape: list[int] | None = None
        native_frame_shape: list[int] | None = None
        session_start_mono = time.perf_counter()
        audio_info_name = cfg.audio_device_name
        clean_tag = sanitize_slug(tag, "session").lower() if tag.strip() else "session"
        game_slug = sanitize_slug(game, "untitled").lower()
        audio_filename = "audio_stereo.wav" if cfg.audio_channel_mode == "stereo" else "audio_raw.wav"
        toggle_enabled = bool(getattr(cfg, "toggle_hotkey_enabled", True))
        mic_enabled = bool(getattr(cfg, "mic_thinkaloud_enabled", False)) and getattr(cfg, "mic_mode", "ptt") != "disabled"
        mic_mode = str(getattr(cfg, "mic_mode", "ptt"))
        mic_ptt_key = str(getattr(cfg, "mic_ptt_key", "X2") or "X2").strip() or "X2"
        mic_toggle_state = False
        audio_disconnect_logged = False
        video_stall_logged = False
        audio_health_logged = ""
        audio_silent_chime_played = False
        last_tick_stall_log_t = -10.0
        error_note: str | None = None
        session_dir: Path | None = None
        ticks_created = False
        meta: dict = {}
        meta_path: Path | None = None
        meta_lock = threading.Lock()
        rollover_pending = threading.Event()
        mic_ready = threading.Event()
        last_meta_checkpoint_mono = 0.0

        def _checkpoint_meta() -> None:
            if meta_path is None or not meta:
                return
            with meta_lock:
                if audio_rec is not None:
                    meta["audio_segments"] = audio_rec.segments
                    meta["audio_dropped_chunks"] = audio_rec.dropped_chunks
                    meta["audio_silence_padded_frames"] = audio_rec.silence_padded_frames
                    meta["audio_skipped_silence_frames"] = audio_rec.skipped_silence_frames
                    meta["audio_discontinuities"] = audio_rec.discontinuities
                    meta["audio_clock_jump_detected"] = audio_rec.clock_jump_detected
                    meta["audio_adc_vs_qpc_drift_ms"] = audio_rec.adc_vs_qpc_drift_ms
                    aud_stats = audio_rec.get_audio_health_stats()
                    meta["audio_peak_dbfs"] = aud_stats["session_peak_dbfs"]
                    meta["audio_rms_dbfs"] = aud_stats["session_rms_dbfs"]
                    elapsed_ckpt = max(0.0, time.perf_counter() - session_start_mono)
                    aud_status, _aud_note = classify_audio_health(
                        elapsed_ckpt,
                        aud_stats["session_peak_dbfs"],
                        aud_stats["session_rms_dbfs"],
                        aud_stats["seconds_since_audible"],
                    )
                    meta["audio_health"] = aud_status
                meta["windows_recorded"] = window_idx
                meta["frame_shape"] = frame_shape
                meta["native_frame_shape"] = native_frame_shape
                try:
                    _write_json_atomic(meta_path, dict(meta))
                except OSError:
                    pass

        def _handle_raw_key_edge(key_name: str, is_down: bool, edge_mono: float) -> None:
            nonlocal mic_toggle_state
            if not mic_enabled or mic_rec is None or not mic_ready.is_set():
                return
            if key_name != mic_ptt_key:
                return
            if mic_mode == "ptt":
                mic_rec.set_ptt_active(
                    is_down,
                    event_mono=edge_mono,
                    window_idx=window_idx,
                    frame_t=latest_frame_t,
                )
            elif mic_mode == "toggle" and is_down:
                mic_toggle_state = not mic_rec.is_ptt_active
                mic_rec.set_ptt_active(
                    mic_toggle_state,
                    event_mono=edge_mono,
                    window_idx=window_idx,
                    frame_t=latest_frame_t,
                )

        try:
            session_dir = build_session_dir(cfg.raw_data_root, game=game, tag=clean_tag)
            (session_dir / "frames").mkdir(parents=True, exist_ok=True)
            self._last_session_dir = session_dir

            target_size = parse_resolution(cfg.capture_resolution)
            capturer = ScreenCapturer(
                monitor_idx=cfg.monitor_idx,
                target_fps=cfg.video_hz,
                device_idx=cfg.device_idx,
            )
            mouse_listener = RawMouseListener(on_key_edge=_handle_raw_key_edge)
            writer = AsyncFrameWriter(jpeg_quality=cfg.jpeg_quality, target_size=target_size)
            audio_rec = WasapiLoopbackRecorder(
                output_wav_path=session_dir / audio_filename,
                device_name=cfg.audio_device_name,
                channel_mode=cfg.audio_channel_mode,
                on_rollover=rollover_pending.set,
            )
            if mic_enabled:
                mic_rec = MicThinkAloudRecorder(
                    output_wav_path=session_dir / "mic_thinkaloud.wav",
                    device_name=cfg.mic_device,
                    target_sample_rate=cfg.mic_sample_rate,
                    preroll_ms=cfg.mic_preroll_ms,
                    postroll_ms=cfg.mic_postroll_ms,
                )
            hotkeys = HotkeyWatcher(
                toggle_vk=cfg.toggle_hotkey_vk,
                kill_vk=cfg.kill_hotkey_vk,
                debounce_s=0.4,
            )
            hotkeys.reset()

            ticks_path = session_dir / "ticks.jsonl"
            meta_path = session_dir / "meta.json"

            with CAPTURE_PROBE_LOCK:
                capturer.start()
                # Wait briefly for the first non-None DXGI frame before starting the 30 Hz clock
                capturer.get_latest_frame()
                mouse_listener.start()
                writer.start()
                audio_info = audio_rec.start()

            audio_info_name = audio_info.name
            mouse_listener.reset_deltas()
            # Anchor session clock directly to audio recorder start so audio indices stay aligned
            session_start_mono = audio_rec.start_monotonic or time.perf_counter()

            mic_info_name = ""
            if mic_rec is not None:
                try:
                    mic_info = mic_rec.start(session_start_mono=session_start_mono)
                    mic_info_name = mic_info.name
                    mic_ready.set()
                    self._on_log(
                        f"[REC] Think-Aloud Mic: {mic_info_name} ({mic_mode.upper()} on {mic_ptt_key}, "
                        f"{mic_ptt_key} masked from action_token)"
                    )
                except Exception as exc:
                    self._on_log(f"[WARN] Think-Aloud Mic failed to start ({exc}); continuing without mic.")
                    mic_rec = None
                    mic_enabled = False

            if cfg.audio_chimes_enabled:
                play_chime("start")

            scaling_pct = get_display_scaling_percent()
            epp_enabled = is_enhance_pointer_precision_enabled()
            os_cal = get_os_calibration_meta(monitor_idx=cfg.monitor_idx)
            display_hdr_enabled = os_cal.get("hdr_enabled")
            if display_hdr_enabled is True:
                self._on_log(
                    "[WARN] Windows HDR is ON on the capture display — DXGI 8-bit capture washes out HDR colors. "
                    "Switch Windows/game to SDR for capture & live play."
                )

            meta = {
                "echosight_version": __version__,
                "game": game,
                "game_slug": game_slug,
                "tag": clean_tag,
                "started_utc": dt.datetime.now(dt.UTC).isoformat(),
                "video_hz": cfg.video_hz,
                "input_hz": cfg.input_hz,
                "subticks_per_window": cfg.subticks_per_window,
                "capture_resolution": cfg.capture_resolution,
                "jpeg_quality": cfg.jpeg_quality,
                "jpeg_chroma": writer.jpeg_chroma,
                "device_idx": cfg.device_idx,
                "monitor_idx": cfg.monitor_idx,
                "display_scaling_pct": scaling_pct,
                "display_hdr_enabled": display_hdr_enabled,
                "enhance_pointer_precision": epp_enabled,
                "os_calibration": os_cal,
                "audio_device": audio_info.name,
                "audio_device_index": audio_info.index,
                "audio_filename": audio_filename,
                "audio_segments": audio_rec.segments,
                "audio_source_channels": audio_info.channels,
                "audio_recorded_channels": audio_rec.output_channels,
                "audio_channel_mode": cfg.audio_channel_mode,
                "audio_sample_rate": audio_info.sample_rate,
                "audio_alignment": "causal_preceding_200ms",
                "audio_dropped_chunks": 0,
                "audio_silence_padded_frames": 0,
                "audio_skipped_silence_frames": 0,
                "audio_discontinuities": [],
                "audio_clock_jump_detected": False,
                "audio_adc_vs_qpc_drift_ms": 0.0,
                "mic_thinkaloud_enabled": mic_enabled,
                "mic_device": mic_info_name,
                "mic_mode": mic_mode if mic_enabled else "disabled",
                "mic_ptt_key": mic_ptt_key if mic_enabled else "",
                "mic_filename": "mic_thinkaloud.wav" if mic_enabled else "",
                "mic_sample_rate": cfg.mic_sample_rate if mic_enabled else 0,
                "frame_shape": None,
                "native_frame_shape": None,
                "windows_recorded": 0,
                "frames_written": 0,
                "frames_dropped": 0,
                "capture_fps_actual": 0.0,
                "duration_s": 0.0,
                "total_bytes": 0,
                "mouse_dpi": None,
                "notes": "",
            }
            _write_json_atomic(meta_path, meta)
            last_meta_checkpoint_mono = time.perf_counter()

            self._on_log(f"[REC] Started session: {session_dir}")
            self._on_log(
                f"[REC] Audio: {audio_info.name} ({audio_info.channels}ch -> {audio_rec.output_channels}ch @ {audio_info.sample_rate} Hz)"
            )

            # Causal pre-roll: wait one video_period_s (200 ms) so Window 0 owns a genuine 200 ms preceding audio slice
            prev_audio_idx = 0
            preroll_deadline = session_start_mono + cfg.video_period_s
            while time.perf_counter() < preroll_deadline:
                if self._stop_requested.is_set() or (safety_tripped is not None and safety_tripped.is_set()):
                    break
                toggle_edge, kill_down = hotkeys.poll()
                if kill_down:
                    self._on_log("[REC] F10 emergency stop triggered during pre-roll.")
                    self._kill_requested.set()
                    self._stop_requested.set()
                    break
                if toggle_enabled and toggle_edge:
                    self._on_log("[REC] F9 toggle pressed during pre-roll — stopping session.")
                    self._stop_requested.set()
                    break
                time.sleep(0.01)

            mouse_listener.reset_deltas()
            next_tick = time.perf_counter()
            cached_extra_bytes = 0

            cached_fg_window: dict[str, str] = {"title": "", "exe": ""}
            cached_pid_map: dict[int, str] = {}
            cached_free_gb: float | None = None
            last_disk_check_mono = 0.0
            with high_res_timer(1), ticks_path.open("w", encoding="utf-8") as ticks_fp:
                ticks_created = True
                while not self._stop_requested.is_set() and not (
                    safety_tripped is not None and safety_tripped.is_set()
                ):
                    window_t_start = time.perf_counter()
                    # Causal observation: Frame_t + Audio leading UP TO Frame_t (prev_audio_idx -> cur_audio_idx)
                    cur_audio_idx = audio_rec.expected_sample_index(now_mono=window_t_start)
                    # H-5: If a >60 s silence cap pulled cur_audio_idx backward, reset prev_audio_idx
                    if cur_audio_idx < prev_audio_idx:
                        prev_audio_idx = cur_audio_idx
                    causal_audio_start = prev_audio_idx
                    causal_audio_end = max(causal_audio_start, cur_audio_idx)
                    prev_audio_idx = causal_audio_end

                    # Non-blocking peek so 30 Hz sub-ticks never bunch up
                    frame, frame_ts, dxgi_ts = capturer.peek_latest_frame_with_dxgi()
                    frame_rel: str | None = None
                    if frame is not None:
                        if native_frame_shape is None:
                            native_frame_shape = [int(frame.shape[1]), int(frame.shape[0])]
                        if frame_shape is None:
                            if target_size is not None:
                                frame_shape = [int(target_size[0]), int(target_size[1])]
                            else:
                                frame_shape = [int(frame.shape[1]), int(frame.shape[0])]
                        candidate_rel = f"frames/{window_idx:06d}.jpg"
                        if writer.enqueue(session_dir / candidate_rel, frame):
                            frame_rel = candidate_rel

                    subticks: list[SubTick] = []
                    for _ in range(cfg.subticks_per_window):
                        now_mono = time.perf_counter()
                        next_tick, stalled = advance_tick_deadline(
                            next_tick, now_mono, cfg.input_period_s, cfg.video_period_s
                        )
                        if stalled and now_mono - last_tick_stall_log_t >= 5.0:
                            last_tick_stall_log_t = now_mono
                            self._on_log("[WARN] OS scheduler stall detected; resyncing 30 Hz tick clock.")
                        sleep_until(next_tick)

                        toggle_edge, kill_down = hotkeys.poll()
                        if kill_down:
                            self._on_log("[REC] F10 emergency stop triggered.")
                            self._kill_requested.set()
                            self._stop_requested.set()
                            break
                        if toggle_enabled and toggle_edge:
                            self._on_log("[REC] F9 toggle pressed — stopping session.")
                            self._stop_requested.set()
                            break
                        if self._stop_requested.is_set() or (safety_tripped is not None and safety_tripped.is_set()):
                            break

                        dx, dy, dz = mouse_listener.pop_deltas()
                        keys = poll_active_keys()
                        # Mandatory §2.3 collision guard: mask mic_ptt_key (e.g. X2) out of action_token when active
                        if mic_enabled and mic_ptt_key in keys:
                            keys = tuple(k for k in keys if k != mic_ptt_key)
                        subticks.append(
                            SubTick(
                                t_monotonic=max(0.0, time.perf_counter() - session_start_mono),
                                dx=dx,
                                dy=dy,
                                dz=dz,
                                keys=keys,
                            )
                        )

                    if (
                        self._stop_requested.is_set()
                        or (safety_tripped is not None and safety_tripped.is_set())
                        or len(subticks) != cfg.subticks_per_window
                    ):
                        break

                    window_t_end = time.perf_counter()
                    action_token = format_subticks_as_action_token(subticks)

                    if frame_ts > 0.0:
                        rel_frame_t: float | None = round(max(0.0, frame_ts - session_start_mono), 6)
                        latest_frame_t = float(rel_frame_t)
                    else:
                        rel_frame_t = None

                    cursor_state = get_cursor_state()
                    if window_idx % 25 == 0:
                        from echosight.safety_guard import _list_running_process_map

                        cached_pid_map = _list_running_process_map()
                    cached_fg_window = get_foreground_window_info(pid_to_exe=cached_pid_map)
                    raw_edges = mouse_listener.pop_input_edges()
                    rel_edges = [
                        {
                            "t": round(max(0.0, float(ev["t_mono"]) - session_start_mono), 6),
                            "key": ev["key"],
                            "state": ev["state"],
                        }
                        for ev in raw_edges
                        if not (mic_enabled and ev.get("key") == mic_ptt_key)
                    ]

                    record: dict = {
                        "window_idx": window_idx,
                        "t_start": round(max(0.0, window_t_start - session_start_mono), 6),
                        "t_end": round(max(0.0, window_t_end - session_start_mono), 6),
                        "frame_t": rel_frame_t,
                        "frame_rel": frame_rel,
                        "audio_sample_start": causal_audio_start,
                        "audio_sample_end": causal_audio_end,
                        "action_token": action_token,
                        "subticks": [st.to_dict() for st in subticks],
                        "cursor_x": cursor_state["cursor_x"],
                        "cursor_y": cursor_state["cursor_y"],
                        "cursor_visible": cursor_state["cursor_visible"],
                        "fg_window": cached_fg_window,
                    }
                    if rel_edges:
                        record["input_edges"] = rel_edges
                    if mic_enabled and mic_rec is not None:
                        if mic_rec.consume_auto_capped_count() > 0:
                            mic_toggle_state = False
                            self._on_log(
                                f"[REC] Think-Aloud PTT auto-released after "
                                f"{int(mic_rec.max_ptt_duration_s)}s safety cap (avoiding stuck mic)."
                            )
                        record["mic_ptt_active"] = mic_rec.is_ptt_active
                    if dxgi_ts is not None:
                        record["dxgi_frame_ts"] = dxgi_ts

                    ticks_fp.write(json.dumps(record) + "\n")
                    window_idx += 1

                    elapsed_s = max(0.001, window_t_end - session_start_mono)
                    rms_l, rms_r, audio_active = audio_rec.get_rms_levels()
                    aud_stats = audio_rec.get_audio_health_stats(now_mono=window_t_end)
                    aud_status, aud_note = classify_audio_health(
                        elapsed_s,
                        aud_stats["session_peak_dbfs"],
                        aud_stats["session_rms_dbfs"],
                        aud_stats["seconds_since_audible"],
                    )
                    audio_alive = audio_rec.is_stream_active()
                    # M-13 & H-10: Throttle disk_usage to every 5 s and auto-stop cleanly below 1.0 GB
                    if cached_free_gb is None or (window_t_end - last_disk_check_mono) >= 5.0:
                        disk_tuple = safe_disk_usage_gb(cfg.raw_data_root)
                        cached_free_gb = disk_tuple[0] if disk_tuple is not None else None
                        last_disk_check_mono = window_t_end
                    free_gb = round(cached_free_gb, 2) if cached_free_gb is not None else 0.0

                    if cached_free_gb is not None and cached_free_gb < 1.0:
                        self._on_log(
                            f"[CRITICAL] Disk space critically low ({cached_free_gb:.2f} GB < 1.0 GB) — auto-stopping recording!"
                        )
                        if cfg.audio_chimes_enabled:
                            play_chime("kill")
                        self._stop_requested.set()

                    if window_idx % 5 == 0 or window_idx == 1:
                        ticks_size = 0
                        try:
                            ticks_size = ticks_path.stat().st_size
                        except OSError:
                            pass
                        cached_extra_bytes = audio_rec.bytes_written + ticks_size

                    video_stalled = (
                        (not capturer.is_capture_alive())
                        or (capturer.last_grab_age_s() > 2.0)
                    )
                    health = "OK"
                    note = "Recording healthy"
                    if cached_free_gb is not None and cached_free_gb < 1.0:
                        health = "ERROR"
                        note = f"Critical low disk ({cached_free_gb:.2f} GB)"
                    elif not audio_alive:
                        health = "WARN"
                        note = "Audio device disconnected"
                        if not audio_disconnect_logged:
                            audio_disconnect_logged = True
                            self._on_log("[WARN] Audio loopback stream became inactive (device disconnected?).")
                    elif video_stalled:
                        health = "WARN"
                        note = "Video capture stalled"
                        if not video_stall_logged:
                            video_stall_logged = True
                            self._on_log("[WARN] DXGI video capture stalled or stopped delivering frames.")
                    elif writer.dropped_count > 0:
                        health = "WARN"
                        note = f"{writer.dropped_count} dropped frames"
                    elif cached_free_gb is not None and cached_free_gb < 10.0:
                        health = "WARN"
                        note = f"Low disk ({cached_free_gb:.1f} GB)"
                    elif aud_status != "ok":
                        health = "WARN"
                        note = aud_note
                        if audio_health_logged != aud_status:
                            audio_health_logged = aud_status
                            if aud_status == "silent":
                                self._on_log(
                                    f"[WARN] Silent/dead audio detected after {elapsed_s:.0f}s "
                                    f"(peak={aud_stats['session_peak_dbfs']:.1f} dBFS, "
                                    f"rms={aud_stats['session_rms_dbfs']:.1f} dBFS) on {audio_info_name} — "
                                    "check game volume, Windows mixer, or switch loopback device!"
                                )
                                if cfg.audio_chimes_enabled and not audio_silent_chime_played:
                                    audio_silent_chime_played = True
                                    play_chime("alert")
                            elif aud_status == "low":
                                self._on_log(
                                    f"[WARN] Very quiet audio detected "
                                    f"(peak={aud_stats['session_peak_dbfs']:.1f} dBFS, "
                                    f"rms={aud_stats['session_rms_dbfs']:.1f} dBFS) on {audio_info_name} — "
                                    "check game/Sonar volume or switch loopback device."
                                )
                            elif aud_status == "gap":
                                self._on_log(
                                    f"[WARN] Game audio silent for {aud_stats['seconds_since_audible']:.0f}s "
                                    f"on {audio_info_name} (output switched or game muted?)."
                                )
                    else:
                        audio_health_logged = ""

                    mic_lvl = 0.0
                    mic_active_now = False
                    if mic_enabled and mic_rec is not None:
                        mic_lvl, mic_active_now = mic_rec.get_mic_level()

                    total_mb = round((writer.bytes_written + cached_extra_bytes) / (1024 * 1024), 1)
                    self.telemetry.publish(
                        TelemetrySnapshot(
                            state="RECORDING",
                            health=health,
                            health_note=note,
                            game=game,
                            tag=clean_tag,
                            session_dir=session_dir,
                            elapsed_s=elapsed_s,
                            windows=window_idx,
                            frames_written=writer.written_count,
                            frames_dropped=writer.dropped_count,
                            actual_video_hz=round(window_idx / elapsed_s, 2),
                            clock_drift_ms=round((elapsed_s - (window_idx + 1) * cfg.video_period_s) * 1000.0, 2),
                            audio_rms_l=rms_l,
                            audio_rms_r=rms_r,
                            audio_active=audio_active,
                            audio_peak_dbfs=aud_stats["recent_peak_dbfs"],
                            audio_device=audio_info_name,
                            mic_enabled=mic_enabled,
                            mic_ptt_active=mic_active_now,
                            mic_rms=mic_lvl,
                            session_size_mb=total_mb,
                            disk_free_gb=free_gb,
                            last_action_token=action_token,
                        )
                    )

                    if window_idx % 25 == 0:
                        ticks_fp.flush()
                    if rollover_pending.is_set() or (window_t_end - last_meta_checkpoint_mono) >= 30.0:
                        rollover_pending.clear()
                        _checkpoint_meta()
                        last_meta_checkpoint_mono = window_t_end

                    if max_seconds is not None and elapsed_s >= max_seconds:
                        break

            stop_mono = time.perf_counter()
            duration_s = max(0.0, stop_mono - session_start_mono)
            # M-14: Stop mic_rec BEFORE audio_rec so mic never keeps recording during audio_rec drain
            if mic_rec is not None:
                mic_ready.clear()
                mic_rec.stop(stop_mono=stop_mono)
                ptt_events = mic_rec.get_utterance_events()
                ptt_events_path = session_dir / "mic_ptt_events.jsonl"
                ptt_events_path.write_text(
                    "\n".join(json.dumps(ev) for ev in ptt_events) + ("\n" if ptt_events else ""),
                    encoding="utf-8",
                )
            audio_rec.stop()
            writer.stop()

            ticks_final_bytes = 0
            try:
                ticks_final_bytes = ticks_path.stat().st_size
            except OSError:
                pass
            meta["frame_shape"] = frame_shape
            meta["native_frame_shape"] = native_frame_shape
            meta["windows_recorded"] = window_idx
            meta["frames_written"] = writer.written_count
            meta["frames_dropped"] = writer.dropped_count
            meta["capture_fps_actual"] = round(window_idx / max(0.001, duration_s), 2)
            meta["duration_s"] = round(duration_s, 3)
            meta["total_bytes"] = int(writer.bytes_written + audio_rec.bytes_written + ticks_final_bytes)
            meta["ended_utc"] = dt.datetime.now(dt.UTC).isoformat()
            meta["audio_segments"] = audio_rec.segments
            meta["audio_dropped_chunks"] = audio_rec.dropped_chunks
            meta["audio_silence_padded_frames"] = audio_rec.silence_padded_frames
            meta["audio_skipped_silence_frames"] = audio_rec.skipped_silence_frames
            meta["audio_discontinuities"] = audio_rec.discontinuities
            meta["audio_clock_jump_detected"] = audio_rec.clock_jump_detected
            meta["audio_adc_vs_qpc_drift_ms"] = audio_rec.adc_vs_qpc_drift_ms
            final_aud = audio_rec.get_audio_health_stats()
            final_aud_status, _final_aud_note = classify_audio_health(
                duration_s,
                final_aud["session_peak_dbfs"],
                final_aud["session_rms_dbfs"],
                final_aud["seconds_since_audible"],
            )
            meta["audio_peak_dbfs"] = final_aud["session_peak_dbfs"]
            meta["audio_rms_dbfs"] = final_aud["session_rms_dbfs"]
            meta["audio_health"] = final_aud_status
            if mic_rec is not None:
                meta["mic_utterances"] = len(mic_rec.get_utterance_events())
            if writer.errors:
                meta["writer_errors"] = list(writer.errors[:20])
            _write_json_atomic(meta_path, meta)

            if cfg.audio_chimes_enabled:
                play_chime("kill" if self._kill_requested.is_set() else "stop")

            self._on_log(
                f"[SAVED] {session_dir} | {duration_s:.1f}s | {window_idx} windows | "
                f"frames={writer.written_count} (dropped={writer.dropped_count})"
            )
            self._on_session_saved(session_dir)
        except Exception as exc:
            error_note = str(exc)[:48] or "Recording failed"
            self._on_log(f"[ERROR] Recording failed: {exc}")
            if session_dir is not None and not ticks_created:
                try:
                    frames_sub = session_dir / "frames"
                    if frames_sub.exists() and not any(frames_sub.iterdir()):
                        frames_sub.rmdir()
                    if session_dir.exists() and not any(session_dir.iterdir()):
                        session_dir.rmdir()
                except OSError:
                    pass
        finally:
            if mic_rec is not None:
                try:
                    mic_rec.stop()
                except Exception:
                    pass
            if audio_rec is not None:
                try:
                    audio_rec.stop()
                except Exception:
                    pass
            if writer is not None:
                try:
                    writer.stop()
                except Exception:
                    pass
            if mouse_listener is not None:
                try:
                    mouse_listener.stop()
                except Exception:
                    pass
            if capturer is not None:
                try:
                    capturer.stop()
                except Exception:
                    pass
            with self._lock:
                self._recording = False
                self._stop_requested.clear()
            if error_note is not None:
                self.telemetry.publish(
                    TelemetrySnapshot(state="IDLE", health="ERROR", health_note=error_note)
                )
            else:
                self.telemetry.publish(TelemetrySnapshot(state="IDLE", health="OK", health_note="Ready"))
