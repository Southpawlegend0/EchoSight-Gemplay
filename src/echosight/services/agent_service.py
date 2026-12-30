"""Live closed-loop GemPlay agent service shared by Tab 5 and the EchoSight Control Hub.

Wires the existing EchoSight modules into a single thread-safe user-mode service:
  - `ScreenCapturer` (`dxcam`, native capture -> single-pass 864x480 / 1056x576 RGB)
  - `LiveAudioRing` (rolling WASAPI loopback: raw stereo -> Arbiter, 16 kHz mono F32 -> runner)
  - `DeterministicArbiter` (`[THREAT CTRL CUR AUD THINK]`, cursor overlay, KV lifecycle)
  - `EchoSightSWARunner` (`echosight_runner.exe`, Pinned Zone A + SWA ring + `draft-mtp`)
  - `InputInjector` (`SendInput`, hardware scan codes, relative `dX/dY/dZ`)

Safety defaults:
  - `dry_run=True` disables all `SendInput` calls.
  - Under live mode (`dry_run=False`), starts **PAUSED** until the user presses **F9** in-game.
  - Pressing **F9** again pauses and releases all held keys; **F10** emergency-kills & releases.
  - Alt-tabbing out of the target game immediately pauses and releases all held keys.
  - Runs `safety_guard` at startup and every 1 s in-loop (single-player offline titles only).
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import queue
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from echosight.action_format import ActionWindow, parse_threat_and_action_token
from echosight.arbiter import (
    ArbiterConfig,
    DeterministicArbiter,
    TickObservation,
    downsample_gray,
    paint_high_contrast_cursor,
)
from echosight.capture_audio import (
    _StatefulMonoResampler,
    compute_stereo_rms,
    fold_to_stereo_int16,
    resolve_loopback_device,
    rms_to_meter_level,
)
from echosight.capture_video import ScreenCapturer
from echosight.config import DEFAULT_AUDIO_DEVICE, is_non_game_fg_window
from echosight.game_profiles import GameProfile, build_stateful_zone_a_prompt, load_game_profile
from echosight.keys import KEY_BY_NAME, normalize_key_name
from echosight.safety_guard import (
    SafetyMatch,
    check_game_name_safety,
    scan_for_protected_activity,
)
from echosight.services.telemetry import TelemetryBus, TelemetrySnapshot
from echosight.swa_runner import EchoSightSWARunner, SWARunnerConfig, target_resolution_for_tokens
from echosight.win32_input import (
    VK_F9,
    VK_F10,
    ForegroundWindowCache,
    HotkeyWatcher,
    InputInjector,
    get_cursor_state,
    high_res_timer,
    play_chime,
    release_all_active_injectors,
)

logger = logging.getLogger(__name__)

_SUBTICKS = 6
_SUBTICK_PERIOD_S = 1.0 / 30.0
_LIVE_CAPTURE_FPS = 30
_LOG_FLUSH_INTERVAL_TICKS = 10
_SAFETY_SCAN_INTERVAL_S = 1.0
_PLAYER_IDLE_POLL_S = 0.025
DEFAULT_BLOCKED_KEYS: frozenset[str] = frozenset(
    {
        "Alt",
        "RAlt",
        "RCtrl",
        "X1",
        "X2",
        "F1",
        "F2",
        "F3",
        "F4",
        "F5",
        "F6",
        "F7",
        "F8",
        "F11",
        "F12",
    }
)


def _alnum_lower(text: str) -> str:
    return "".join(ch for ch in text.lower() if ch.isalnum())


def build_zeroshot_zone_a_prompt(profile: GameProfile | None, fallback_game: str = "Palworld") -> str:
    """Build the descriptive zero-shot Zone A system prompt (with header legend & 3 examples)."""
    return build_stateful_zone_a_prompt(
        profile,
        fallback_game=fallback_game,
        include_zeroshot_examples=True,
    )


def is_target_game_fg(
    fg_window: dict[str, str],
    target_token: str,
    game_name: str,
    *,
    allow_any_game_window: bool = False,
) -> bool:
    """Return True strictly when *fg_window* is a non-desktop game window matching *target_token*."""
    if is_non_game_fg_window(fg_window, game_name):
        return False
    if allow_any_game_window:
        return bool(fg_window.get("exe") or fg_window.get("title"))
    tok = _alnum_lower(target_token)
    if not tok:
        return False
    exe_norm = _alnum_lower(str(fg_window.get("exe") or ""))
    title_norm = _alnum_lower(str(fg_window.get("title") or ""))
    return tok in exe_norm or tok in title_norm


def parse_and_sanitize_action(
    raw_text: str,
    *,
    max_delta: int = 120,
    max_wheel: int = 3,
    blocked_keys: frozenset[str] = DEFAULT_BLOCKED_KEYS | {"Esc"},
) -> tuple[str | None, ActionWindow | None, str]:
    """Parse Gemma output into a safe, clamped ActionWindow.

    Returns `(threat, action_window_or_None, mode)` where mode is `"strict"`, `"relaxed"`, or `"miss"`.
    """
    threat: str | None = None
    win: ActionWindow | None = None
    mode = "miss"

    try:
        threat, win = parse_threat_and_action_token(raw_text, strict=True)
        mode = "strict"
    except ValueError:
        try:
            threat, win = parse_threat_and_action_token(raw_text, strict=False)
            mode = "relaxed"
        except ValueError:
            return None, None, "miss"

    if win is None:
        return None, None, "miss"

    max_d = max(1, int(max_delta))
    max_w = max(0, int(max_wheel))
    dx = max(-max_d, min(max_d, int(win.dx)))
    dy = max(-max_d, min(max_d, int(win.dy)))
    dz = max(-max_w, min(max_w, int(win.dz)))

    clean_slices: list[tuple[str, ...]] = []
    for sl in win.slices:
        kept: list[str] = []
        seen: set[str] = set()
        for raw_k in sl:
            norm = normalize_key_name(raw_k)
            if norm is None or norm not in KEY_BY_NAME or norm in blocked_keys or norm in seen:
                continue
            seen.add(norm)
            kept.append(norm)
        clean_slices.append(tuple(kept))

    return threat, ActionWindow(dx=dx, dy=dy, dz=dz, slices=tuple(clean_slices)), mode


def split_delta_across_slices(total: int, n_slices: int = _SUBTICKS) -> list[int]:
    """Split an integer mouse delta across `n_slices` so the sum matches `total` exactly."""
    if n_slices <= 0:
        return []
    sign = -1 if total < 0 else 1
    mag = abs(int(total))
    base, rem = divmod(mag, n_slices)
    return [sign * (base + (1 if i < rem else 0)) for i in range(n_slices)]


def format_compact_action(win: ActionWindow) -> str:
    slices = [" ".join(s) if s else "None" for s in win.slices]
    return f"({win.dx:+d},{win.dy:+d},z={win.dz:+d}) " + " | ".join(slices)


def default_agent_log_path(raw_data_root: str | Path, game_slug: str) -> Path:
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_slug = _alnum_lower(game_slug) or "game"
    return Path(raw_data_root) / "agent_logs" / f"{safe_slug}_{stamp}.jsonl"


@dataclass(frozen=True)
class AgentRunConfig:
    game: str = "palworld"
    dry_run: bool = True
    target_window: str = ""
    allow_any_game_window: bool = False
    allow_esc: bool = False
    max_delta: int = 120
    max_wheel: int = 3
    max_tokens: int = 44
    capture_fps: int = _LIVE_CAPTURE_FPS
    gameplay_img_tokens: int = 192
    hires_menu_tokens: int = 266
    no_audio: bool = False
    enable_thought_tiers: bool = False
    zeroshot_prompt: bool = False
    overrun_smooth_slices: int = 6
    jsonl_log_path: Path | None = None
    monitor_idx: int = 0
    device_idx: int = 0
    audio_device_name: str = DEFAULT_AUDIO_DEVICE
    audio_chimes_enabled: bool = True
    toggle_hotkey_vk: int = VK_F9
    kill_hotkey_vk: int = VK_F10
    online_safety_guard_enabled: bool = True
    online_safety_custom_blocklist: tuple[str, ...] = ()
    online_safety_ignored_entries: tuple[str, ...] = ()
    swa_config: SWARunnerConfig = field(default_factory=SWARunnerConfig)


@dataclass(frozen=True)
class AgentStatus:
    running: bool = False
    armed: bool = False
    dry_run: bool = True
    phase: str = "IDLE"  # IDLE | STARTING | PAUSED | AUTO_PAUSED | RUNNING | DRY_RUN | ERROR
    ticks: int = 0
    strict: int = 0
    relaxed: int = 0
    miss: int = 0
    ttft_ms: float = 0.0
    e2e_ms: float = 0.0
    tok_s: float = 0.0
    n_past: int = 0
    last_header: str = ""
    last_action: str = ""
    note: str = ""


class LiveAudioRing:
    """Non-recording rolling WASAPI loopback ring (raw stereo for Arbiter + 16 kHz mono F32 for runner)."""

    def __init__(
        self,
        device_name: str,
        *,
        out_sr: int = 16000,
        window_ms: int = 200,
        frames_per_buffer: int = 480,
    ) -> None:
        self.device_name = device_name
        self.out_sr = out_sr
        self.window_ms = max(40, int(window_ms))
        self.frames_per_buffer = max(128, int(frames_per_buffer))
        self.target_mono_len = int(round(self.out_sr * (self.window_ms / 1000.0)))
        self._pa: Any | None = None
        self._stream: Any | None = None
        self._stop = threading.Event()
        self._queue: queue.SimpleQueue[bytes | None] = queue.SimpleQueue()
        self._worker: threading.Thread | None = None
        self._lock = threading.Lock()
        self._in_sr = 48000
        self._target_stereo_len = int(round(48000 * 0.2))
        self._mono_ring = np.zeros(self.target_mono_len, dtype=np.float32)
        self._mono_pos = 0
        self._stereo_ring = np.zeros((self._target_stereo_len, 2), dtype=np.int16)
        self._stereo_pos = 0
        self._zeros_mono = np.zeros(self.target_mono_len, dtype=np.float32)
        self._zeros_stereo = np.zeros((max(1, self._target_stereo_len), 2), dtype=np.int16)
        self._last_audio_mono = 0.0
        self.active = False

    def _write_ring_1d(self, ring: np.ndarray, pos: int, data: np.ndarray) -> int:
        n = int(data.shape[0])
        cap = int(ring.shape[0])
        if n <= 0 or cap <= 0:
            return pos
        if n >= cap:
            ring[:] = data[-cap:]
            return 0
        end = pos + n
        if end <= cap:
            ring[pos:end] = data
            return 0 if end == cap else end
        first = cap - pos
        ring[pos:] = data[:first]
        ring[: n - first] = data[first:]
        return n - first

    def _read_ring(self, ring: np.ndarray, pos: int) -> np.ndarray:
        if pos == 0:
            return ring.copy()
        out = np.empty_like(ring)
        tail = ring.shape[0] - pos
        out[:tail] = ring[pos:]
        out[tail:] = ring[:pos]
        return out

    def start(self) -> str:
        import pyaudiowpatch as pyaudio

        self._pa = pyaudio.PyAudio()
        info = resolve_loopback_device(self._pa, self.device_name)
        self._in_sr = max(1, int(info.sample_rate))
        self._target_stereo_len = max(1, int(round(self._in_sr * (self.window_ms / 1000.0))))
        with self._lock:
            self._mono_ring = np.zeros(self.target_mono_len, dtype=np.float32)
            self._mono_pos = 0
            self._stereo_ring = np.zeros((self._target_stereo_len, 2), dtype=np.int16)
            self._stereo_pos = 0
            self._zeros_stereo = np.zeros((self._target_stereo_len, 2), dtype=np.int16)
        resampler = _StatefulMonoResampler(self._in_sr, self.out_sr)
        frame_bytes = max(1, info.channels * 2)
        self._stop.clear()

        def _consumer() -> None:
            inv_scale = np.float32(1.0 / 32768.0)
            while True:
                try:
                    raw = self._queue.get(timeout=0.1)
                except queue.Empty:
                    if self._stop.is_set():
                        break
                    continue
                if raw is None:
                    break
                usable = (len(raw) // frame_bytes) * frame_bytes
                if usable <= 0:
                    continue
                pcm = np.frombuffer(raw[:usable], dtype=np.int16)
                stereo = fold_to_stereo_int16(pcm, info.channels)
                mono_i16 = resampler.process(pcm, info.channels)
                mono_f32 = mono_i16.astype(np.float32) * inv_scale if mono_i16.size > 0 else None
                now = time.perf_counter()
                with self._lock:
                    self._last_audio_mono = now
                    if stereo.size > 0:
                        self._stereo_pos = self._write_ring_1d(self._stereo_ring, self._stereo_pos, stereo)
                    if mono_f32 is not None and mono_f32.size > 0:
                        self._mono_pos = self._write_ring_1d(self._mono_ring, self._mono_pos, mono_f32)

        self._worker = threading.Thread(target=_consumer, name="EchoSightAgentAudio", daemon=True)
        self._worker.start()

        def _callback(in_data: bytes, frame_count: int, time_info: dict, status: int):
            self._queue.put_nowait(in_data)
            return (None, pyaudio.paContinue)

        self._stream = self._pa.open(
            format=pyaudio.paInt16,
            channels=info.channels,
            rate=info.sample_rate,
            input=True,
            input_device_index=info.index,
            frames_per_buffer=self.frames_per_buffer,
            stream_callback=_callback,
        )
        self._stream.start_stream()
        self.active = True
        return f"{info.name} ({info.sample_rate} Hz, {info.channels} ch)"

    def snapshot(self) -> tuple[np.ndarray, np.ndarray, float, float, bool]:
        """Return `(stereo_int16, mono_f32, meter_l, meter_r, has_recent_audio)`."""
        if not self.active:
            return self._zeros_stereo, self._zeros_mono, 0.0, 0.0, False

        now = time.perf_counter()
        with self._lock:
            if self._last_audio_mono <= 0.0 or (now - self._last_audio_mono) > 0.35:
                return self._zeros_stereo, self._zeros_mono, 0.0, 0.0, False
            stereo = self._read_ring(self._stereo_ring, self._stereo_pos)
            mono_f32 = self._read_ring(self._mono_ring, self._mono_pos)

        rms_l, rms_r = compute_stereo_rms(stereo)
        ml = rms_to_meter_level(rms_l)
        mr = rms_to_meter_level(rms_r)
        return stereo, mono_f32, ml, mr, True

    def stop(self) -> None:
        self.active = False
        self._stop.set()
        if self._stream is not None:
            try:
                self._stream.stop_stream()
            except Exception:
                pass
            try:
                self._stream.close()
            except Exception:
                pass
            self._stream = None
        self._queue.put(None)
        if self._worker is not None:
            self._worker.join(timeout=1.5)
            self._worker = None
        if self._pa is not None:
            try:
                self._pa.terminate()
            except Exception:
                pass
            self._pa = None


class _ActionChunkPlayer:
    """Dedicated 30 Hz action chunk worker overlapping SendInput playback with GPU inference.

    Safety invariants:
      - `cancel_and_release()` acquires `_dispatch_lock`, advances `_generation`, clears any pending
        chunk, and calls `injector.release_all()` atomically so no stale slice can fire afterward.
      - Polls F9/F10 hotkeys and target foreground window on every 33 ms slice AND periodically
        while idle (during ~260 ms inference ticks) so pause, kill, and alt-tab release keys
        immediately without waiting for GPU completion.
    """

    def __init__(
        self,
        *,
        injector: Any,
        hotkeys: Any,
        hotkey_lock: threading.Lock,
        stop_requested: threading.Event,
        is_fg_ok_fn: Callable[[], bool],
        overrun_smooth_slices: int = 6,
    ) -> None:
        self._injector = injector
        self._hotkeys = hotkeys
        self._hotkey_lock = hotkey_lock
        self._stop_requested = stop_requested
        self._is_fg_ok_fn = is_fg_ok_fn
        self._overrun_smooth_slices = max(0, int(overrun_smooth_slices))

        self._cond = threading.Condition()
        self._dispatch_lock = threading.Lock()
        self._generation = 0
        self._pending_win: ActionWindow | None = None
        self._armed = False
        self._stopped = False

        self._pause_event = threading.Event()
        self._kill_event = threading.Event()
        self._alt_tab_event = threading.Event()
        self._worker = threading.Thread(
            target=self._run, name="EchoSightActionPlayer", daemon=True
        )
        self._worker.start()

    @property
    def kill_triggered(self) -> bool:
        return self._kill_event.is_set()

    def consume_pause_triggered(self) -> bool:
        if self._pause_event.is_set():
            self._pause_event.clear()
            return True
        return False

    def consume_alt_tab_triggered(self) -> bool:
        if self._alt_tab_event.is_set():
            self._alt_tab_event.clear()
            return True
        return False

    def set_armed(self, armed: bool) -> None:
        with self._cond:
            self._armed = bool(armed)
            if not armed:
                self._generation += 1
                self._pending_win = None
            self._cond.notify_all()
        if not armed:
            self.cancel_and_release()

    def submit(self, win: ActionWindow) -> None:
        """Queue/preempt the latest ActionWindow for immediate 30 Hz slice execution."""
        with self._cond:
            if self._stopped or not self._armed or self._stop_requested.is_set():
                return
            self._generation += 1
            self._pending_win = win
            self._cond.notify_all()

    def cancel_and_release(self) -> None:
        """Immediately abort active/pending chunk and release all held keys atomically."""
        with self._dispatch_lock:
            with self._cond:
                self._generation += 1
                self._pending_win = None
                self._cond.notify_all()
            self._injector.release_all()

    def stop(self, timeout: float = 2.0) -> None:
        with self._dispatch_lock:
            with self._cond:
                self._stopped = True
                self._armed = False
                self._generation += 1
                self._pending_win = None
                self._cond.notify_all()
            try:
                self._injector.release_all()
            except Exception:
                pass
        self._worker.join(timeout=timeout)

    def _poll_safety_controls(self) -> bool:
        """Poll F9/F10 and target fg window; return False and release keys on any trip."""
        if self._stop_requested.is_set():
            self.cancel_and_release()
            return False
        with self._hotkey_lock:
            toggle_edge, kill_down = self._hotkeys.poll()
        if kill_down:
            self._kill_event.set()
            self._stop_requested.set()
            self.cancel_and_release()
            return False
        if toggle_edge:
            self._pause_event.set()
            with self._cond:
                self._armed = False
            self.cancel_and_release()
            return False
        if not self._is_fg_ok_fn():
            self._alt_tab_event.set()
            self.cancel_and_release()
            return False
        return True

    def _cancellable_wait_until(self, target_mono: float, my_gen: int) -> bool:
        """Wait until `target_mono`, aborting immediately on generation change or stop."""
        while True:
            rem = target_mono - time.perf_counter()
            if rem <= 0.0:
                return True
            if self._stop_requested.is_set():
                return False
            if rem > 0.004:
                with self._cond:
                    if self._stopped or not self._armed or self._generation != my_gen:
                        return False
                    self._cond.wait(timeout=rem - 0.002)
                    if self._stopped or not self._armed or self._generation != my_gen:
                        return False
            else:
                # Short precision spin (<4 ms) with cancellation check
                while time.perf_counter() < target_mono:
                    if self._stopped or not self._armed or self._generation != my_gen or self._stop_requested.is_set():
                        return False
                return True

    def _run(self) -> None:
        while True:
            with self._cond:
                while not self._stopped and self._pending_win is None:
                    wait_s = _PLAYER_IDLE_POLL_S if self._armed else 0.05
                    self._cond.wait(timeout=wait_s)
                    if self._stopped:
                        return
                    if self._pending_win is None and self._armed:
                        break
                if self._stopped:
                    return
                win = self._pending_win
                self._pending_win = None
                my_gen = self._generation
                is_armed = self._armed

            if win is None:
                if is_armed:
                    self._poll_safety_controls()
                continue

            dxs = split_delta_across_slices(win.dx, _SUBTICKS)
            dys = split_delta_across_slices(win.dy, _SUBTICKS)
            t0 = time.perf_counter()
            aborted = False
            for i in range(_SUBTICKS):
                if not self._poll_safety_controls():
                    aborted = True
                    break
                with self._dispatch_lock:
                    if (
                        self._stopped
                        or not self._armed
                        or self._generation != my_gen
                        or self._stop_requested.is_set()
                    ):
                        aborted = True
                        break
                    dz_i = win.dz if i == 0 else 0
                    self._injector.apply_tick(dxs[i], dys[i], dz_i, win.slices[i])
                if i < _SUBTICKS - 1:
                    if not self._cancellable_wait_until(t0 + (i + 1) * _SUBTICK_PERIOD_S, my_gen):
                        aborted = True
                        break

            # Smooth >200 ms inference overruns (e.g. 12B @ ~3.2 Hz): if no new chunk arrives
            # by the end of slice 5 (200 ms), hold only sustained keys (present in both k5 & k6
            # so single-slice taps release cleanly) and decay mouse deltas 0.5x -> 0.
            if not aborted and self._overrun_smooth_slices > 0:
                sustained_keys = tuple(k for k in win.slices[-1] if k in win.slices[-2])
                over_dx = dxs[-1]
                over_dy = dys[-1]
                for extra in range(self._overrun_smooth_slices):
                    if not self._cancellable_wait_until(
                        t0 + (_SUBTICKS + extra) * _SUBTICK_PERIOD_S, my_gen
                    ):
                        break
                    if not self._poll_safety_controls():
                        break
                    over_dx = int(over_dx / 2)
                    over_dy = int(over_dy / 2)
                    with self._dispatch_lock:
                        if (
                            self._stopped
                            or not self._armed
                            or self._generation != my_gen
                            or self._stop_requested.is_set()
                        ):
                            break
                        self._injector.apply_tick(over_dx, over_dy, 0, sustained_keys)
                    if over_dx == 0 and over_dy == 0 and not sustained_keys:
                        break


class AgentService:
    """Thread-safe closed-loop GemPlay agent service with TelemetryBus integration."""

    def __init__(
        self,
        telemetry: TelemetryBus | None = None,
        on_log: Callable[[str], None] | None = None,
        *,
        runner_factory: Callable[[SWARunnerConfig], Any] | None = None,
        capturer_factory: Callable[[int, int, int], Any] | None = None,
        audio_factory: Callable[[str], Any] | None = None,
        injector_factory: Callable[[bool], Any] | None = None,
        hotkey_factory: Callable[..., Any] | None = None,
        fg_window_fn: Callable[[], dict[str, str]] | None = None,
        cursor_fn: Callable[[], dict[str, int | bool]] | None = None,
        safety_scan_fn: Callable[..., list[SafetyMatch]] | None = None,
    ) -> None:
        self.telemetry = telemetry or TelemetryBus()
        self._on_log = on_log or (lambda _m: None)
        self._runner_factory = runner_factory or EchoSightSWARunner
        self._capturer_factory = capturer_factory or (
            lambda monitor_idx, target_fps, device_idx: ScreenCapturer(
                monitor_idx=monitor_idx,
                target_fps=target_fps,
                device_idx=device_idx,
                output_color="RGB",
            )
        )
        self._audio_factory = audio_factory or (
            lambda device_name: LiveAudioRing(device_name, out_sr=16000, window_ms=200)
        )
        self._injector_factory = injector_factory or (lambda dry_run: InputInjector(dry_run=dry_run))
        self._hotkey_factory = hotkey_factory or HotkeyWatcher
        self._fg_cache = ForegroundWindowCache(refresh_ttl_s=10.0)
        self._fg_window_fn = fg_window_fn or self._fg_cache.get
        self._cursor_fn = cursor_fn or get_cursor_state
        self._safety_scan_fn = safety_scan_fn or scan_for_protected_activity

        self._lock = threading.Lock()
        self._running = False
        self._stop_requested = threading.Event()
        self._worker: threading.Thread | None = None
        self._active_player: _ActionChunkPlayer | None = None
        self._status = AgentStatus()

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._running

    def status(self) -> AgentStatus:
        with self._lock:
            return self._status

    def _set_status(self, **kwargs: Any) -> None:
        with self._lock:
            self._status = replace(self._status, **kwargs)

    def start(
        self,
        cfg: AgentRunConfig,
        *,
        existing_runner: Any | None = None,
        on_stopped: Callable[[], None] | None = None,
    ) -> bool:
        with self._lock:
            if self._running:
                return False
            self._running = True
            self._stop_requested.clear()
            self._status = AgentStatus(
                running=True,
                armed=bool(cfg.dry_run),
                dry_run=bool(cfg.dry_run),
                phase="STARTING",
                note="Starting...",
            )

        self._worker = threading.Thread(
            target=self._run,
            args=(cfg, existing_runner, on_stopped),
            name="EchoSightAgentEngine",
            daemon=True,
        )
        self._worker.start()
        return True

    def stop(self) -> None:
        self._stop_requested.set()
        with self._lock:
            player = self._active_player
        if player is not None:
            try:
                player.cancel_and_release()
            except Exception:
                pass

    def join(self, timeout: float | None = 5.0) -> None:
        if self._worker is not None:
            self._worker.join(timeout=timeout)

    def _run(
        self,
        cfg: AgentRunConfig,
        existing_runner: Any | None,
        on_stopped: Callable[[], None] | None,
    ) -> None:
        profile = load_game_profile(cfg.game)
        game_name = profile.game_name if profile is not None else cfg.game
        target_window = (cfg.target_window or (profile.slug if profile else cfg.game)).strip()
        zone_a = build_stateful_zone_a_prompt(
            profile,
            fallback_game=game_name,
            include_zeroshot_examples=bool(cfg.zeroshot_prompt),
        )
        blocked_keys = set(DEFAULT_BLOCKED_KEYS)
        if not cfg.allow_esc:
            blocked_keys.add("Esc")
        blocked_frozen = frozenset(blocked_keys)

        is_live = not cfg.dry_run
        injector = self._injector_factory(bool(cfg.dry_run))
        hotkeys = self._hotkey_factory(
            toggle_vk=cfg.toggle_hotkey_vk,
            kill_vk=cfg.kill_hotkey_vk,
            debounce_s=0.35,
        )
        hotkey_lock = threading.Lock()
        arbiter = DeterministicArbiter(ArbiterConfig())
        live_fps = max(1, int(cfg.capture_fps))
        capturer = self._capturer_factory(cfg.monitor_idx, live_fps, cfg.device_idx)
        audio = self._audio_factory(cfg.audio_device_name)

        runner: Any | None = None
        owns_runner = False
        log_fp = None
        log_writes_since_flush = 0
        error_note: str | None = None
        safety_tripped = False
        player: _ActionChunkPlayer | None = None
        safety_stop = threading.Event()
        safety_hit_event = threading.Event()
        safety_hits_lock = threading.Lock()
        safety_hits_box: list[SafetyMatch] = []
        safety_thread: threading.Thread | None = None
        cap_is_rgb = getattr(capturer, "output_color", "BGR") == "RGB"
        timer_cm = high_res_timer(1)
        timer_entered = False

        def _release_now() -> None:
            if player is not None:
                player.cancel_and_release()
            else:
                injector.release_all()

        def _flush_log() -> None:
            nonlocal log_writes_since_flush
            if log_fp is not None and log_writes_since_flush > 0:
                try:
                    log_fp.flush()
                except Exception:
                    pass
                log_writes_since_flush = 0

        try:
            if cfg.online_safety_guard_enabled:
                name_hit = check_game_name_safety(
                    game_name,
                    custom_blocklist=cfg.online_safety_custom_blocklist,
                    ignored_entries=cfg.online_safety_ignored_entries,
                )
                proc_hits = self._safety_scan_fn(
                    custom_blocklist=cfg.online_safety_custom_blocklist,
                    ignored_entries=cfg.online_safety_ignored_entries,
                )
                all_hits = ([name_hit] if name_hit is not None else []) + list(proc_hits)
                if all_hits:
                    safety_tripped = True
                    msg = "; ".join(m.detail for m in all_hits[:3])
                    self._on_log(f"[GEMPLAY] Safety Guard blocked start: {msg}")
                    error_note = "Safety Guard blocked"
                    return

            if cfg.jsonl_log_path is not None:
                cfg.jsonl_log_path.parent.mkdir(parents=True, exist_ok=True)
                log_fp = cfg.jsonl_log_path.open("a", encoding="utf-8")
                self._on_log(f"[GEMPLAY] Logging ticks to {cfg.jsonl_log_path}")

            self.telemetry.publish(
                TelemetrySnapshot(
                    state="AGENT_LIVE",
                    health="OK",
                    health_note="Starting capture...",
                    game=game_name,
                )
            )

            capturer.start()
            timer_cm.__enter__()
            timer_entered = True
            if not cfg.no_audio:
                try:
                    aud_desc = audio.start()
                    self._on_log(f"[GEMPLAY] Audio loopback active: {aud_desc}")
                except Exception as exc:
                    self._on_log(f"[GEMPLAY] Audio loopback unavailable ({exc}); sending silence.")
            else:
                self._on_log("[GEMPLAY] Audio disabled; sending silence.")

            if self._stop_requested.is_set():
                return

            if existing_runner is not None and getattr(existing_runner, "is_running", False):
                runner = existing_runner
                owns_runner = False
                self._on_log(f"[GEMPLAY] Reusing running SWA server for {game_name}...")
            else:
                startup_cap = max(int(cfg.gameplay_img_tokens), int(cfg.hires_menu_tokens))
                run_swa_cfg = replace(cfg.swa_config, image_max_tokens=startup_cap)
                self._on_log(
                    f"[GEMPLAY] Launching SWA runner ({run_swa_cfg.device} • "
                    f"img={cfg.gameplay_img_tokens}/{cfg.hires_menu_tokens})..."
                )
                self.telemetry.publish(
                    TelemetrySnapshot(
                        state="AGENT_LIVE",
                        health="OK",
                        health_note="Loading Gemma 4...",
                        game=game_name,
                    )
                )
                runner = self._runner_factory(run_swa_cfg)
                owns_runner = True

            if self._stop_requested.is_set():
                return

            init_res = runner.init_zone_a(zone_a)
            if not init_res.get("ok"):
                raise RuntimeError(f"Zone A INIT failed: {init_res.get('error', 'unknown')}")

            if is_live:
                player = _ActionChunkPlayer(
                    injector=injector,
                    hotkeys=hotkeys,
                    hotkey_lock=hotkey_lock,
                    stop_requested=self._stop_requested,
                    is_fg_ok_fn=lambda: is_target_game_fg(
                        self._fg_window_fn(),
                        target_window,
                        game_name,
                        allow_any_game_window=cfg.allow_any_game_window,
                    ),
                    overrun_smooth_slices=cfg.overrun_smooth_slices,
                )
                with self._lock:
                    self._active_player = player

            if cfg.online_safety_guard_enabled:
                def _safety_monitor() -> None:
                    while not safety_stop.wait(_SAFETY_SCAN_INTERVAL_S):
                        if self._stop_requested.is_set():
                            return
                        try:
                            hits = self._safety_scan_fn(
                                custom_blocklist=cfg.online_safety_custom_blocklist,
                                ignored_entries=cfg.online_safety_ignored_entries,
                            )
                        except Exception:
                            continue
                        if hits:
                            with safety_hits_lock:
                                safety_hits_box.extend(hits)
                            safety_hit_event.set()
                            self._stop_requested.set()
                            _release_now()
                            return

                safety_thread = threading.Thread(
                    target=_safety_monitor, name="EchoSightAgentSafetyGuard", daemon=True
                )
                safety_thread.start()

            mode_label = "LIVE (SendInput)" if is_live else "DRY-RUN (log only)"
            self._on_log(
                f"[GEMPLAY] Ready — {game_name} | {mode_label} | cap={live_fps}fps | "
                f"max_delta=±{cfg.max_delta} | max_tok={cfg.max_tokens} | "
                f"zone_a_pos={init_res.get('zone_a_pos')}"
            )
            if is_live:
                self._on_log("[GEMPLAY] Starts PAUSED — focus game window and press F9 to ARM (F10 = kill).")
            else:
                self._on_log("[GEMPLAY] Running DRY-RUN ticks (press F10 or Stop to exit).")

            armed = not is_live
            start_mono = time.perf_counter()
            tick_idx = 0
            last_dx = 0
            last_dy = 0
            last_keys: tuple[str, ...] = ()
            last_sig = ""
            last_threat: str | None = None
            last_thought_norm = ""
            force_reset_next = False
            last_n_past = int(init_res.get("zone_a_pos", 0))
            last_dxgi_ts: float | None = None
            last_pause_note = ""
            stats = {"strict": 0, "relaxed": 0, "miss": 0}
            with hotkey_lock:
                hotkeys.reset()

            if is_live:
                self._set_status(armed=False, phase="PAUSED", note="Paused — press F9 in-game")
                self.telemetry.publish(
                    TelemetrySnapshot(
                        state="AGENT_LIVE",
                        health="OK",
                        health_note="Paused — F9 arm",
                        game=game_name,
                    )
                )
            else:
                self._set_status(armed=True, phase="DRY_RUN", note="Dry-run active")

            def _apply_pause(now_t: float, source: str) -> None:
                nonlocal armed
                armed = False
                if player is not None:
                    player.set_armed(False)
                else:
                    injector.release_all()
                _flush_log()
                if cfg.audio_chimes_enabled and is_live:
                    play_chime("stop")
                self._on_log(f"[GEMPLAY] F9 pressed{source} — PAUSED & released all keys.")
                self._set_status(armed=False, phase="PAUSED", note="Paused — F9 arm")
                self.telemetry.publish(
                    TelemetrySnapshot(
                        state="AGENT_LIVE",
                        health="OK",
                        health_note="Paused — F9 arm",
                        game=game_name,
                        elapsed_s=now_t - start_mono,
                        windows=tick_idx,
                    )
                )

            while not self._stop_requested.is_set():
                now = time.perf_counter()
                if safety_hit_event.is_set():
                    break
                if player is not None and player.kill_triggered:
                    _release_now()
                    if cfg.audio_chimes_enabled and is_live:
                        play_chime("kill")
                    self._on_log("[GEMPLAY] F10 emergency kill-switch — released all keys & stopped.")
                    break
                if player is not None and player.consume_pause_triggered():
                    _apply_pause(now, " during chunk")

                with hotkey_lock:
                    toggle_edge, kill_down = hotkeys.poll()
                if kill_down:
                    _release_now()
                    if cfg.audio_chimes_enabled and is_live:
                        play_chime("kill")
                    self._on_log("[GEMPLAY] F10 emergency kill-switch — released all keys & stopped.")
                    break

                if toggle_edge:
                    if armed:
                        _apply_pause(now, "")
                    else:
                        armed = True
                        if player is not None:
                            player.set_armed(True)
                        if cfg.audio_chimes_enabled and is_live:
                            play_chime("start")
                        last_pause_note = ""
                        phase = "RUNNING" if is_live else "DRY_RUN"
                        self._on_log(f"[GEMPLAY] F9 pressed — {'ARMED' if is_live else 'RESUMED'}.")
                        self._set_status(armed=True, phase=phase, note="Armed" if is_live else "Dry-run active")

                if not armed:
                    time.sleep(0.03)
                    continue

                fg_window = self._fg_window_fn()
                if is_live and not is_target_game_fg(
                    fg_window,
                    target_window,
                    game_name,
                    allow_any_game_window=cfg.allow_any_game_window,
                ):
                    _release_now()
                    note = f"{fg_window.get('exe') or '?'} | {fg_window.get('title') or '?'}"
                    if note != last_pause_note:
                        last_pause_note = note
                        self._on_log(f"[GEMPLAY] Auto-paused — focus {target_window!r} (active: {note})")
                        self._set_status(armed=True, phase="AUTO_PAUSED", note=f"Focus {target_window}")
                        self.telemetry.publish(
                            TelemetrySnapshot(
                                state="AGENT_LIVE",
                                health="WARN",
                                health_note=f"Focus {target_window}"[:18],
                                game=game_name,
                                elapsed_s=now - start_mono,
                                windows=tick_idx,
                            )
                        )
                    time.sleep(0.05)
                    continue
                last_pause_note = ""

                frame_bgr, _frame_mono, dxgi_ts = capturer.peek_latest_frame_with_dxgi()
                if frame_bgr is None:
                    time.sleep(0.02)
                    continue

                stale_dxgi = dxgi_ts is not None and last_dxgi_ts is not None and dxgi_ts == last_dxgi_ts
                last_dxgi_ts = dxgi_ts
                native_h, native_w = frame_bgr.shape[:2]
                cursor = self._cursor_fn()
                stereo_i16, mono_f32, meter_l, meter_r, has_aud = audio.snapshot()

                # P1-4: Resize first to predicted model input resolution before
                # grayscale downsampling, optional BGR->RGB conversion, and cursor paint.
                predicted_tok = (
                    cfg.hires_menu_tokens if bool(cursor["cursor_visible"]) else cfg.gameplay_img_tokens
                )
                pred_w, pred_h = target_resolution_for_tokens(predicted_tok)
                if native_w != pred_w or native_h != pred_h:
                    small_frame = cv2.resize(frame_bgr, (pred_w, pred_h), interpolation=cv2.INTER_AREA)
                else:
                    small_frame = frame_bgr

                obs = TickObservation(
                    t_s=now,
                    frame_gray_small=downsample_gray(small_frame, is_rgb=cap_is_rgb),
                    audio_stereo=stereo_i16,
                    cursor_visible=bool(cursor["cursor_visible"]),
                    cursor_x=int(cursor["cursor_x"]),
                    cursor_y=int(cursor["cursor_y"]),
                    fg_window=fg_window,
                    target_game=game_name,
                    stale_dxgi=stale_dxgi,
                    last_dx=last_dx,
                    last_dy=last_dy,
                    last_keys=last_keys,
                    last_action_sig=last_sig,
                    model_threat=last_threat,
                    n_past=last_n_past,
                    n_ctx=cfg.swa_config.ctx_size,
                )
                dec = arbiter.safe_step(obs)
                use_thought = (
                    bool(cfg.enable_thought_tiers)
                    and dec.think in ("L1", "L2")
                    and dec.threat_base != "T4"
                )
                header = dec.format_header() if use_thought else dec.format_header(think_override="L0")
                tick_max_tokens = (
                    max(8, int(cfg.max_tokens)) + max(16, int(dec.thought_max_tokens)) + 24
                    if use_thought
                    else max(8, int(cfg.max_tokens))
                )

                if is_live and dec.flush_action_chunk:
                    _release_now()

                img_tok_target = cfg.hires_menu_tokens if dec.allow_inspect_hi_res else cfg.gameplay_img_tokens
                target_w, target_h = target_resolution_for_tokens(img_tok_target)
                cur_h, cur_w = small_frame.shape[:2]
                if cur_w != target_w or cur_h != target_h:
                    src_for_resize = small_frame if (cur_w >= target_w and cur_h >= target_h) else frame_bgr
                    small_frame = cv2.resize(src_for_resize, (target_w, target_h), interpolation=cv2.INTER_AREA)

                frame_in = small_frame if cap_is_rgb else cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)
                if dec.paint_cursor:
                    frame_in = paint_high_contrast_cursor(
                        frame_in,
                        int(cursor["cursor_x"]),
                        int(cursor["cursor_y"]),
                        src_width=native_w,
                        src_height=native_h,
                    )
                frame_in = np.ascontiguousarray(frame_in, dtype=np.uint8)

                do_reset = (dec.kv_action == "RESET_ZONE_B") or force_reset_next
                force_reset_next = False
                res = runner.tick(
                    [frame_in],
                    mono_f32,
                    header,
                    max_tokens=tick_max_tokens,
                    l0_prefill=(not use_thought),
                    reset_first=do_reset,
                    stop_str="<|action_end|>",
                )
                if safety_hit_event.is_set() or self._stop_requested.is_set():
                    _release_now()
                    if player is not None and player.kill_triggered:
                        if cfg.audio_chimes_enabled and is_live:
                            play_chime("kill")
                        self._on_log("[GEMPLAY] F10 emergency kill-switch during tick — stopped.")
                    break
                if player is not None and player.consume_pause_triggered():
                    _apply_pause(time.perf_counter(), " during tick")
                    continue
                if not res.get("ok"):
                    _release_now()
                    _flush_log()
                    self._on_log(f"[GEMPLAY] T{tick_idx:04d} runner error: {res}")
                    time.sleep(0.1)
                    continue

                raw_text = str(res.get("text") or "")
                if use_thought and "<|channel>thought" in raw_text:
                    th_body = raw_text.split("<|channel>thought", 1)[1].split("<channel|>", 1)[0]
                    th_norm = " ".join(th_body.lower().split())
                    if th_norm and th_norm == last_thought_norm and dec.ctrl in ("LOOP_WARN", "RECOVERY_1", "MENU_STUCK"):
                        force_reset_next = True
                        last_thought_norm = ""
                        self._on_log(f"[GEMPLAY] T{tick_idx:04d} repeated recovery thought — scheduling RSTB next tick.")
                    else:
                        last_thought_norm = th_norm
                ttft_ms = float(res.get("ttft_ms", 0.0))
                decode_ms = float(res.get("decode_ms", 0.0))
                e2e_ms = float(res.get("e2e_ms", 0.0))
                tok_s = float(res.get("tok_s", 0.0))
                prompt_tok = int(res.get("prompt_tok", 0))
                draft_acc = int(res.get("draft_acc", 0))
                draft_tot = int(res.get("draft_tot", 0))
                last_n_past = int(res.get("n_past", last_n_past))
                mtp_str = f" mtp={draft_acc}/{draft_tot}" if draft_tot > 0 else ""

                parsed_threat, win, parse_mode = parse_and_sanitize_action(
                    raw_text,
                    max_delta=cfg.max_delta,
                    max_wheel=cfg.max_wheel,
                    blocked_keys=blocked_frozen,
                )
                stats[parse_mode] += 1
                if parsed_threat is not None:
                    last_threat = parsed_threat

                compact = ""
                if win is None or dec.flush_action_chunk:
                    _release_now()
                    last_dx, last_dy, last_keys, last_sig = 0, 0, (), ""
                    reason = "FLUSH" if (win is not None and dec.flush_action_chunk) else "MISS"
                    compact = f"{reason}: {raw_text.replace(chr(10), ' ')[:52]}"
                    self._on_log(
                        f"[GEMPLAY] T{tick_idx:04d} {header} {reason} | "
                        f"{ttft_ms:.0f}/{e2e_ms:.0f}ms {tok_s:.0f}t/s{mtp_str} ctx={last_n_past} | "
                        f"raw={raw_text.replace(chr(10), ' ')[:90]!r}"
                    )
                else:
                    compact = format_compact_action(win)
                    self._on_log(
                        f"[GEMPLAY] T{tick_idx:04d} {header} {parse_mode.upper()} | "
                        f"{ttft_ms:.0f}/{e2e_ms:.0f}ms {tok_s:.0f}t/s{mtp_str} ctx={last_n_past} | {compact}"
                    )
                    last_dx, last_dy = win.dx, win.dy
                    last_keys = tuple(dict.fromkeys(k for sl in win.slices for k in sl))
                    last_sig = f"{win.dx},{win.dy};" + "|".join(" ".join(s) for s in win.slices)
                    if is_live and player is not None:
                        # Re-verify focus before dispatching in case user alt-tabbed during GPU tick
                        if not is_target_game_fg(
                            self._fg_window_fn(),
                            target_window,
                            game_name,
                            allow_any_game_window=cfg.allow_any_game_window,
                        ):
                            _release_now()
                        else:
                            player.submit(win)

                if log_fp is not None:
                    log_fp.write(
                        json.dumps(
                            {
                                "tick": tick_idx,
                                "header": header,
                                "parse_mode": parse_mode,
                                "threat": parsed_threat,
                                "raw_text": raw_text,
                                "action": None if win is None else win.format_token(),
                                "ttft_ms": ttft_ms,
                                "decode_ms": decode_ms,
                                "e2e_ms": e2e_ms,
                                "tok_s": tok_s,
                                "prompt_tok": prompt_tok,
                                "draft_acc": draft_acc,
                                "draft_tot": draft_tot,
                                "n_past": last_n_past,
                                "img_tokens": img_tok_target,
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                    log_writes_since_flush += 1
                    if log_writes_since_flush >= _LOG_FLUSH_INTERVAL_TICKS:
                        _flush_log()

                tick_idx += 1
                phase_now = ("RUNNING" if is_live else "DRY_RUN") if armed else "PAUSED"
                self._set_status(
                    armed=armed,
                    phase=phase_now,
                    ticks=tick_idx,
                    strict=stats["strict"],
                    relaxed=stats["relaxed"],
                    miss=stats["miss"],
                    ttft_ms=ttft_ms,
                    e2e_ms=e2e_ms,
                    tok_s=tok_s,
                    n_past=last_n_past,
                    last_header=header,
                    last_action=compact,
                    note="Active" if (armed and is_live) else ("Dry-run" if armed else "Paused — F9 arm"),
                )
                self.telemetry.publish(
                    TelemetrySnapshot(
                        state="AGENT_LIVE",
                        health="WARN" if parse_mode == "miss" else "OK",
                        health_note=(
                            "Paused — F9 arm"
                            if not armed
                            else f"{'LIVE' if is_live else 'DRY'} {e2e_ms:.0f}ms"
                        ),
                        game=game_name,
                        elapsed_s=time.perf_counter() - start_mono,
                        windows=tick_idx,
                        model_latency_ms=e2e_ms,
                        last_action_token=compact[:48],
                        audio_rms_l=meter_l,
                        audio_rms_r=meter_r,
                        audio_active=has_aud,
                    )
                )

            if safety_hit_event.is_set():
                safety_tripped = True
                _release_now()
                with safety_hits_lock:
                    hits_copy = list(safety_hits_box)
                msg = "; ".join(m.detail for m in hits_copy[:3])
                self._on_log(f"[GEMPLAY] Safety Guard emergency stop: {msg}")

            total = sum(stats.values())
            if total > 0:
                self._on_log(
                    f"[GEMPLAY] Stopped — ticks={total} | strict={stats['strict']} "
                    f"relaxed={stats['relaxed']} miss={stats['miss']}."
                )
        except Exception as exc:
            error_note = str(exc)[:64] or "GemPlay failed"
            self._on_log(f"[ERROR] GemPlay failed: {exc}")
        finally:
            if timer_entered:
                try:
                    timer_cm.__exit__(None, None, None)
                except Exception:
                    pass
            safety_stop.set()
            if safety_thread is not None:
                safety_thread.join(timeout=1.5)
            with self._lock:
                self._active_player = None
            if player is not None:
                try:
                    player.stop(timeout=2.0)
                except Exception:
                    pass
            _flush_log()
            if log_fp is not None:
                try:
                    log_fp.close()
                except Exception:
                    pass
            try:
                injector.close()
            finally:
                if is_live:
                    release_all_active_injectors(force_os_poll=True)
            try:
                audio.stop()
            except Exception:
                pass
            try:
                capturer.stop()
            except Exception:
                pass
            if owns_runner and runner is not None:
                try:
                    runner.close()
                except Exception:
                    pass
            with self._lock:
                self._running = False
                self._stop_requested.clear()
                self._status = replace(
                    self._status,
                    running=False,
                    armed=False,
                    phase="ERROR" if error_note else "IDLE",
                    note=error_note or "Idle",
                )
            if not safety_tripped:
                if error_note is not None:
                    self.telemetry.publish(
                        TelemetrySnapshot(state="IDLE", health="ERROR", health_note=error_note[:18])
                    )
                else:
                    self.telemetry.publish(
                        TelemetrySnapshot(state="IDLE", health="OK", health_note="Ready")
                    )
            if on_stopped is not None:
                try:
                    on_stopped()
                except Exception:
                    pass
