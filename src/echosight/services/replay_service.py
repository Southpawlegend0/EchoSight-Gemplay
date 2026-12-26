"""Canonical 1:1 SendInput replay service shared by CLI and EchoSight Control Hub."""

from __future__ import annotations

import json
import logging
import math
import threading
import time
from collections.abc import Callable
from pathlib import Path

from echosight.action_format import SubTick, parse_action_token
from echosight.config import CaptureConfig
from echosight.services.recorder_service import advance_tick_deadline
from echosight.services.telemetry import TelemetryBus, TelemetrySnapshot
from echosight.win32_input import (
    HotkeyWatcher,
    InputInjector,
    get_foreground_hwnd,
    high_res_timer,
    play_chime,
    release_all_active_injectors,
    sleep_until,
)

logger = logging.getLogger(__name__)


def load_replay_subticks(
    session_dir: Path,
    use_window_deltas: bool = False,
) -> list[SubTick]:
    """Load 30 Hz sub-ticks from a recorded session's ticks.jsonl."""
    ticks_path = session_dir / "ticks.jsonl"
    if not ticks_path.exists():
        raise FileNotFoundError(f"Could not find ticks.jsonl in {session_dir}")

    result: list[SubTick] = []
    with ticks_path.open("r", encoding="utf-8") as fp:
        for line_no, line in enumerate(fp, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    continue
            except json.JSONDecodeError as exc:
                logger.warning("Skipping corrupt JSONL line %d in %s: %s", line_no, ticks_path, exc)
                continue
            if not use_window_deltas and "subticks" in row and isinstance(row["subticks"], list):
                for st in row["subticks"]:
                    try:
                        if isinstance(st, dict):
                            result.append(SubTick.from_dict(st))
                    except (KeyError, TypeError, ValueError) as exc:
                        logger.warning("Skipping corrupt subtick on line %d in %s: %s", line_no, ticks_path, exc)
            else:
                raw_token = row.get("action_token")
                if not isinstance(raw_token, str) or not raw_token.strip():
                    logger.warning("Skipping line %d without action_token in %s", line_no, ticks_path)
                    continue
                try:
                    win = parse_action_token(raw_token)
                    t_base = float(row.get("t_start", (line_no - 1) * 0.2))
                except (TypeError, ValueError) as exc:
                    logger.warning("Skipping corrupt action_token on line %d in %s: %s", line_no, ticks_path, exc)
                    continue
                rem_x, rem_y = win.dx, win.dy
                for idx, key_slice in enumerate(win.slices):
                    left = 6 - idx
                    step_x = int(round(rem_x / left))
                    step_y = int(round(rem_y / left))
                    rem_x -= step_x
                    rem_y -= step_y
                    step_z = win.dz if idx == 0 else 0
                    result.append(
                        SubTick(
                            t_monotonic=t_base + (idx + 1) / 30.0,
                            dx=step_x,
                            dy=step_y,
                            dz=step_z,
                            keys=key_slice,
                        )
                    )
    return result


class ReplayService:
    """Thread-safe canonical 1:1 SendInput replay engine with TelemetryBus hooks."""

    def __init__(
        self,
        telemetry: TelemetryBus | None = None,
        on_log: Callable[[str], None] | None = None,
    ) -> None:
        self.telemetry = telemetry or TelemetryBus()
        self._on_log = on_log or (lambda _m: None)
        self._lock = threading.Lock()
        self._running = False
        self._stop_requested = threading.Event()
        self._worker: threading.Thread | None = None

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._running

    def start(
        self,
        session_dir: Path,
        cfg: CaptureConfig,
        countdown_s: float = 5.0,
        mouse_scale: float = 1.0,
        use_window_deltas: bool = False,
        dry_run: bool = False,
        safety_tripped: threading.Event | None = None,
    ) -> bool:
        if not (math.isfinite(countdown_s) and 0.0 <= countdown_s <= 60.0):
            raise ValueError(f"countdown_s must be finite and within [0, 60], got {countdown_s!r}")
        if not (math.isfinite(mouse_scale) and 0.0 < mouse_scale <= 20.0):
            raise ValueError(f"mouse_scale must be finite and within (0, 20], got {mouse_scale!r}")
        if safety_tripped is not None and safety_tripped.is_set():
            return False
        with self._lock:
            if self._running:
                return False
            self._running = True
            self._stop_requested.clear()

        self._worker = threading.Thread(
            target=self._run,
            args=(session_dir, cfg, countdown_s, mouse_scale, use_window_deltas, dry_run, safety_tripped),
            name="EchoSightReplayEngine",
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
        session_dir: Path,
        cfg: CaptureConfig,
        countdown_s: float,
        mouse_scale: float,
        use_window_deltas: bool,
        dry_run: bool,
        safety_tripped: threading.Event | None = None,
    ) -> None:
        if safety_tripped is not None and safety_tripped.is_set():
            with self._lock:
                self._running = False
            return
        injector = InputInjector(dry_run=dry_run)
        hotkeys = HotkeyWatcher(
            toggle_vk=cfg.toggle_hotkey_vk,
            kill_vk=cfg.kill_hotkey_vk,
            debounce_s=0.4,
        )
        hotkeys.reset()
        error_note: str | None = None
        timer_cm = high_res_timer(1)
        timer_entered = False

        try:
            subticks = load_replay_subticks(session_dir, use_window_deltas=use_window_deltas)
            if not subticks:
                self._on_log(f"[REPLAY] No sub-ticks found in {session_dir}")
                return

            self.telemetry.publish(
                TelemetrySnapshot(
                    state="REPLAYING",
                    health="OK",
                    health_note="Countdown..." if countdown_s > 0 else "Replaying",
                    session_dir=session_dir,
                )
            )
            self._on_log(
                f"[REPLAY] Loaded {len(subticks)} ticks ({len(subticks)/cfg.input_hz:.2f}s) | "
                f"scale={mouse_scale:.3f} | dry_run={dry_run}"
            )

            toggle_enabled = bool(getattr(cfg, "toggle_hotkey_enabled", True))
            if countdown_s > 0:
                self._on_log(f"[REPLAY] Focus game window — starting in {countdown_s:.0f}s...")
                end_wait = time.perf_counter() + countdown_s
                while time.perf_counter() < end_wait:
                    if self._stop_requested.is_set() or (safety_tripped is not None and safety_tripped.is_set()):
                        self._on_log("[REPLAY] Cancelled during countdown.")
                        return
                    toggle_edge, kill_down = hotkeys.poll()
                    if kill_down or (toggle_enabled and toggle_edge):
                        self._on_log("[REPLAY] Aborted via hotkey during countdown.")
                        return
                    time.sleep(0.02)

            if cfg.audio_chimes_enabled:
                play_chime("start")
            self._on_log("[REPLAY] Playing...")

            start_mono = time.perf_counter()
            target_hwnd = get_foreground_hwnd() if not dry_run else 0
            next_tick = start_mono
            frac_x = 0.0
            frac_y = 0.0
            executed = 0
            killed_via_f10 = False
            shortfall_events = 0
            last_shortfall_log_t = -10.0
            last_stall_log_t = -10.0

            timer_cm.__enter__()
            timer_entered = True
            for st in subticks:
                now_mono = time.perf_counter()
                next_tick, stalled = advance_tick_deadline(
                    next_tick, now_mono, cfg.input_period_s, cfg.video_period_s
                )
                if stalled and now_mono - last_stall_log_t >= 5.0:
                    last_stall_log_t = now_mono
                    self._on_log("[WARN] Replay scheduler stall detected; resyncing 30 Hz clock.")
                sleep_until(next_tick)

                if self._stop_requested.is_set() or (safety_tripped is not None and safety_tripped.is_set()):
                    self._on_log("[REPLAY] Stopped.")
                    break

                toggle_edge, kill_down = hotkeys.poll()
                if kill_down:
                    killed_via_f10 = True
                    self._on_log("[REPLAY] F10 emergency kill-switch triggered!")
                    if cfg.audio_chimes_enabled:
                        play_chime("kill")
                    injector.release_all()
                    if injector.last_dispatch_shortfall > 0:
                        self._on_log(
                            "[WARN] F10 release_all had SendInput shortfall — escalating to force_os_poll."
                        )
                        release_all_active_injectors(force_os_poll=True)
                    break
                if toggle_enabled and toggle_edge:
                    self._on_log("[REPLAY] F9 pressed — stopping replay.")
                    break

                # H-9: Foreground-window focus guard — never inject SendInput into unintended windows
                if not dry_run and target_hwnd and executed % 3 == 0:
                    cur_hwnd = get_foreground_hwnd()
                    if cur_hwnd and cur_hwnd != target_hwnd:
                        self._on_log("[REPLAY] Target window lost focus — releasing all inputs and aborting replay.")
                        injector.release_all()
                        if cfg.audio_chimes_enabled:
                            play_chime("kill")
                        break

                scaled_x = st.dx * mouse_scale + frac_x
                scaled_y = st.dy * mouse_scale + frac_y
                ix = int(round(scaled_x))
                iy = int(round(scaled_y))
                frac_x = scaled_x - ix
                frac_y = scaled_y - iy

                injector.apply_tick(ix, iy, st.dz, st.keys)
                if injector.last_dispatch_shortfall > 0:
                    shortfall_events += injector.last_dispatch_shortfall
                    now = time.perf_counter()
                    if now - last_shortfall_log_t >= 2.0:
                        last_shortfall_log_t = now
                        self._on_log(
                            "[WARN] SendInput blocked or partial "
                            f"(shortfall={injector.last_dispatch_shortfall}; target window may be elevated / UIPI)."
                        )
                executed += 1

                if executed % 15 == 0:
                    elapsed = time.perf_counter() - start_mono
                    drift_ms = (elapsed - executed * cfg.input_period_s) * 1000.0
                    self.telemetry.publish(
                        TelemetrySnapshot(
                            state="REPLAYING",
                            health="WARN" if shortfall_events > 0 else "OK",
                            health_note=f"Tick {executed}/{len(subticks)}",
                            session_dir=session_dir,
                            elapsed_s=elapsed,
                            windows=executed // cfg.subticks_per_window,
                            clock_drift_ms=round(drift_ms, 2),
                        )
                    )

            elapsed = time.perf_counter() - start_mono
            drift_ms = (elapsed - executed * cfg.input_period_s) * 1000.0
            if cfg.audio_chimes_enabled and not killed_via_f10:
                play_chime("stop")
            extra = f" (SendInput shortfall={shortfall_events})" if shortfall_events else ""
            self._on_log(
                f"[REPLAY] Done: {executed}/{len(subticks)} ticks in {elapsed:.3f}s "
                f"(drift {drift_ms:+.2f} ms){extra}. All keys released."
            )
        except Exception as exc:
            error_note = str(exc)[:48] or "Replay failed"
            self._on_log(f"[ERROR] Replay failed: {exc}")
        finally:
            if timer_entered:
                try:
                    timer_cm.__exit__(None, None, None)
                except Exception:
                    pass
            injector.close()
            with self._lock:
                self._running = False
                self._stop_requested.clear()
            if error_note is not None:
                self.telemetry.publish(
                    TelemetrySnapshot(state="IDLE", health="ERROR", health_note=error_note)
                )
            else:
                self.telemetry.publish(TelemetrySnapshot(state="IDLE", health="OK", health_note="Ready"))
