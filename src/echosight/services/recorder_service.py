"""Canonical passive recorder service with real-time TelemetryBus hooks and session indexing."""

from __future__ import annotations

import datetime as dt
import json
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from echosight.action_format import SubTick, format_subticks_as_action_token
from echosight.capture_audio import WasapiLoopbackRecorder
from echosight.capture_video import AsyncFrameWriter, ScreenCapturer
from echosight.config import CaptureConfig, parse_resolution, safe_disk_usage_gb, sanitize_slug
from echosight.services.telemetry import TelemetryBus, TelemetrySnapshot
from echosight.win32_input import (
    CAPTURE_PROBE_LOCK,
    HotkeyWatcher,
    RawMouseListener,
    get_display_scaling_percent,
    is_enhance_pointer_precision_enabled,
    play_chime,
    poll_active_keys,
    sleep_until,
)

_TRAILING_NUM_RE = re.compile(r"^(.*?)_(\d+)$")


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


def _sanitize_slug(text: str, fallback: str) -> str:
    return sanitize_slug(text, fallback=fallback)


def session_sort_key(stamp: str, started_utc: str = "") -> tuple[str, str, int]:
    """Natural sort key so `_100` sorts newer than `_99` and UTC timestamps break ties."""
    m = _TRAILING_NUM_RE.match(stamp)
    if m:
        prefix, num_str = m.group(1), m.group(2)
        return (started_utc, prefix, int(num_str))
    return (started_utc, stamp, 0)


def build_session_dir(raw_root: Path, game: str, tag: str = "") -> Path:
    """Atomically reserve a descriptive, auto-numbered session directory:

    D:\\EchoSightData\\raw\\<Game>\\YYYY-MM-DD_<game>_<tag>_01
    """
    game_dir_name = sanitize_slug(game, "untitled")
    game_slug = game_dir_name.lower()
    tag_slug = sanitize_slug(tag, "session").lower() if tag.strip() else "session"
    date_str = dt.datetime.now().strftime("%Y-%m-%d")

    parent = raw_root / game_dir_name
    parent.mkdir(parents=True, exist_ok=True)

    prefix = f"{date_str}_{game_slug}_{tag_slug}_"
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


def list_recent_sessions(raw_root: Path, limit: int = 80) -> list[SessionSummary]:
    """Scan raw_root for recorded sessions, newest first."""
    if not raw_root.exists():
        return []

    found: list[SessionSummary] = []
    for ticks_file in raw_root.rglob("ticks.jsonl"):
        sdir = ticks_file.parent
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
        found.append(
            SessionSummary(
                session_dir=sdir,
                game=str(meta.get("game", sdir.parent.name)),
                tag=str(meta.get("tag", "")),
                stamp=sdir.name,
                duration_s=float(meta.get("duration_s", 0.0)),
                windows=int(meta.get("windows_recorded", 0)),
                frames_written=int(meta.get("frames_written", 0)),
                size_mb=_dir_size_mb(sdir),
                resolution=res_str,
                started_utc=str(meta.get("started_utc", "")),
            )
        )
    found.sort(key=lambda s: session_sort_key(s.stamp, s.started_utc), reverse=True)
    return found[:limit]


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
    ) -> bool:
        with self._lock:
            if self._recording:
                return False
            self._recording = True
            self._stop_requested.clear()
            self._kill_requested.clear()

        self._worker = threading.Thread(
            target=self._run,
            args=(game, tag, cfg, max_seconds),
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

    def _run(self, game: str, tag: str, cfg: CaptureConfig, max_seconds: float | None) -> None:
        capturer: ScreenCapturer | None = None
        mouse_listener: RawMouseListener | None = None
        writer: AsyncFrameWriter | None = None
        audio_rec: WasapiLoopbackRecorder | None = None
        window_idx = 0
        frame_shape: list[int] | None = None
        native_frame_shape: list[int] | None = None
        session_start_mono = time.perf_counter()
        audio_info_name = cfg.audio_device_name
        clean_tag = sanitize_slug(tag, "session").lower() if tag.strip() else "session"
        game_slug = sanitize_slug(game, "untitled").lower()
        audio_filename = "audio_stereo.wav" if cfg.audio_channel_mode == "stereo" else "audio_raw.wav"
        toggle_enabled = bool(getattr(cfg, "toggle_hotkey_enabled", True))
        audio_disconnect_logged = False

        try:
            session_dir = build_session_dir(cfg.raw_data_root, game=game, tag=clean_tag)
            (session_dir / "frames").mkdir(parents=True, exist_ok=True)
            self._last_session_dir = session_dir

            target_size = parse_resolution(cfg.capture_resolution)
            capturer = ScreenCapturer(monitor_idx=cfg.monitor_idx, target_fps=cfg.video_hz)
            mouse_listener = RawMouseListener()
            writer = AsyncFrameWriter(jpeg_quality=cfg.jpeg_quality, target_size=target_size)
            audio_rec = WasapiLoopbackRecorder(
                output_wav_path=session_dir / audio_filename,
                device_name=cfg.audio_device_name,
                channel_mode=cfg.audio_channel_mode,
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

            if cfg.audio_chimes_enabled:
                play_chime("start")

            scaling_pct = get_display_scaling_percent()
            epp_enabled = is_enhance_pointer_precision_enabled()

            meta: dict = {
                "game": game,
                "game_slug": game_slug,
                "tag": clean_tag,
                "started_utc": dt.datetime.now(dt.UTC).isoformat(),
                "video_hz": cfg.video_hz,
                "input_hz": cfg.input_hz,
                "subticks_per_window": cfg.subticks_per_window,
                "capture_resolution": cfg.capture_resolution,
                "jpeg_quality": cfg.jpeg_quality,
                "monitor_idx": cfg.monitor_idx,
                "display_scaling_pct": scaling_pct,
                "enhance_pointer_precision": epp_enabled,
                "audio_device": audio_info.name,
                "audio_filename": audio_filename,
                "audio_segments": audio_rec.segments,
                "audio_source_channels": audio_info.channels,
                "audio_recorded_channels": audio_rec.output_channels,
                "audio_channel_mode": cfg.audio_channel_mode,
                "audio_sample_rate": audio_info.sample_rate,
                "audio_alignment": "causal_preceding_200ms",
                "audio_dropped_chunks": 0,
                "audio_silence_padded_frames": 0,
                "frame_shape": None,
                "native_frame_shape": None,
                "windows_recorded": 0,
                "frames_written": 0,
                "frames_dropped": 0,
                "duration_s": 0.0,
                "mouse_dpi": None,
                "notes": "",
            }
            meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

            self._on_log(f"[REC] Started session: {session_dir}")
            self._on_log(
                f"[REC] Audio: {audio_info.name} ({audio_info.channels}ch -> {audio_rec.output_channels}ch @ {audio_info.sample_rate} Hz)"
            )

            # Causal pre-roll: wait one video_period_s (200 ms) so Window 0 owns a genuine 200 ms preceding audio slice
            prev_audio_idx = 0
            preroll_deadline = session_start_mono + cfg.video_period_s
            while time.perf_counter() < preroll_deadline:
                if self._stop_requested.is_set():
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

            with ticks_path.open("w", encoding="utf-8") as ticks_fp:
                while not self._stop_requested.is_set():
                    window_t_start = time.perf_counter()
                    # Causal observation: Frame_t + Audio leading UP TO Frame_t (prev_audio_idx -> cur_audio_idx)
                    cur_audio_idx = audio_rec.expected_sample_index(now_mono=window_t_start)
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
                        frame_rel = f"frames/{window_idx:06d}.jpg"
                        writer.enqueue(session_dir / frame_rel, frame)

                    subticks: list[SubTick] = []
                    for _ in range(cfg.subticks_per_window):
                        next_tick += cfg.input_period_s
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
                        if self._stop_requested.is_set():
                            break

                        dx, dy, dz = mouse_listener.pop_deltas()
                        keys = poll_active_keys()
                        subticks.append(
                            SubTick(
                                t_monotonic=max(0.0, time.perf_counter() - session_start_mono),
                                dx=dx,
                                dy=dy,
                                dz=dz,
                                keys=keys,
                            )
                        )

                    if self._stop_requested.is_set() or len(subticks) != cfg.subticks_per_window:
                        break

                    window_t_end = time.perf_counter()
                    action_token = format_subticks_as_action_token(subticks)

                    if frame_ts > 0.0:
                        rel_frame_t: float | None = round(max(0.0, frame_ts - session_start_mono), 6)
                    else:
                        rel_frame_t = None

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
                    }
                    if dxgi_ts is not None:
                        record["dxgi_frame_ts"] = dxgi_ts

                    ticks_fp.write(json.dumps(record) + "\n")
                    window_idx += 1

                    elapsed_s = max(0.001, window_t_end - session_start_mono)
                    rms_l, rms_r, audio_active = audio_rec.get_rms_levels()
                    audio_alive = audio_rec.is_stream_active()
                    free_gb = _disk_free_gb(cfg.raw_data_root)

                    if window_idx % 5 == 0 or window_idx == 1:
                        ticks_size = 0
                        try:
                            ticks_size = ticks_path.stat().st_size
                        except OSError:
                            pass
                        cached_extra_bytes = audio_rec.bytes_written + ticks_size

                    health = "OK"
                    note = "Recording healthy"
                    if not audio_alive:
                        health = "WARN"
                        note = "Audio device disconnected"
                        if not audio_disconnect_logged:
                            audio_disconnect_logged = True
                            self._on_log("[WARN] Audio loopback stream became inactive (device disconnected?).")
                    elif writer.dropped_count > 0:
                        health = "WARN"
                        note = f"{writer.dropped_count} dropped frames"
                    elif free_gb > 0 and free_gb < 10.0:
                        health = "WARN"
                        note = f"Low disk ({free_gb:.1f} GB)"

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
                            audio_device=audio_info_name,
                            session_size_mb=total_mb,
                            disk_free_gb=free_gb,
                            last_action_token=action_token,
                        )
                    )

                    if window_idx % 25 == 0:
                        ticks_fp.flush()

                    if max_seconds is not None and elapsed_s >= max_seconds:
                        break

            duration_s = max(0.0, time.perf_counter() - session_start_mono)
            audio_rec.stop()
            writer.stop()

            meta["frame_shape"] = frame_shape
            meta["native_frame_shape"] = native_frame_shape
            meta["windows_recorded"] = window_idx
            meta["frames_written"] = writer.written_count
            meta["frames_dropped"] = writer.dropped_count
            meta["duration_s"] = round(duration_s, 3)
            meta["ended_utc"] = dt.datetime.now(dt.UTC).isoformat()
            meta["audio_segments"] = audio_rec.segments
            meta["audio_dropped_chunks"] = audio_rec.dropped_chunks
            meta["audio_silence_padded_frames"] = audio_rec.silence_padded_frames
            if writer.errors:
                meta["writer_errors"] = list(writer.errors[:20])
            meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

            if cfg.audio_chimes_enabled:
                play_chime("kill" if self._kill_requested.is_set() else "stop")

            self._on_log(
                f"[SAVED] {session_dir} | {duration_s:.1f}s | {window_idx} windows | "
                f"frames={writer.written_count} (dropped={writer.dropped_count})"
            )
            self._on_session_saved(session_dir)
        except Exception as exc:
            self._on_log(f"[ERROR] Recording failed: {exc}")
            self.telemetry.publish(
                TelemetrySnapshot(state="IDLE", health="ERROR", health_note=str(exc)[:48])
            )
        finally:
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
            self.telemetry.publish(TelemetrySnapshot(state="IDLE", health="OK", health_note="Ready"))
