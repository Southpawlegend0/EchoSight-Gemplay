"""CLI wrapper for the canonical EchoSight passive recorder service.

Usage:
    python -m echosight.recorder --game Palworld
"""

from __future__ import annotations

import argparse
import sys
import threading
import time
from pathlib import Path

from echosight.config import DEFAULT_AUDIO_DEVICE, PROTECTED_TITLES_WARNING, CaptureConfig, ConfigStore
from echosight.safety_guard import check_game_name_safety, scan_for_protected_activity
from echosight.services.recorder_service import RecorderService
from echosight.win32_input import HotkeyWatcher, enable_dpi_awareness, release_all_active_injectors


def run_recorder(
    game: str,
    cfg: CaptureConfig,
    tag: str = "exploration",
    max_seconds: float | None = None,
    auto_start: bool = False,
) -> None:
    enable_dpi_awareness()
    print("=" * 76)
    print(PROTECTED_TITLES_WARNING)
    print("=" * 76)
    print(f"Game / Tag    : {game} / {tag}")
    print(f"Raw data root : {cfg.raw_data_root}")
    print(f"Audio source  : {cfg.audio_device_name} ({cfg.audio_channel_mode})")
    print("Controls      : [F9] Start / Stop session  |  [F10] Emergency Stop & Exit")
    print()

    try:
        hub_settings = ConfigStore().load()
        guard_enabled = bool(hub_settings.online_safety_guard_enabled)
        custom_bl = list(hub_settings.online_safety_custom_blocklist)
        ignored = list(hub_settings.online_safety_ignored_entries)
    except Exception:
        guard_enabled = True
        custom_bl = []
        ignored = []

    if guard_enabled:
        name_hit = check_game_name_safety(game, custom_blocklist=custom_bl, ignored_entries=ignored)
        active_hits = scan_for_protected_activity(custom_blocklist=custom_bl, ignored_entries=ignored)
        if name_hit is not None or active_hits:
            print("[SAFETY GUARD] Protected online game or active anti-cheat detected — refusing to record:")
            if name_hit is not None:
                print(f"  - {name_hit.detail}")
            for hit in active_hits:
                print(f"  - {hit.detail}")
            return

    service = RecorderService(on_log=print)
    hotkeys = HotkeyWatcher(toggle_vk=cfg.toggle_hotkey_vk, kill_vk=cfg.kill_hotkey_vk)
    stop_monitor = threading.Event()
    safety_tripped = threading.Event()

    def _safety_monitor() -> None:
        while not stop_monitor.wait(1.0):
            hits = scan_for_protected_activity(custom_blocklist=custom_bl, ignored_entries=ignored)
            if hits:
                safety_tripped.set()
                print("\n[SAFETY GUARD] Protected online game or anti-cheat activated — emergency stopping!")
                for h in hits:
                    print(f"  - {h.detail}")
                service.stop()
                release_all_active_injectors(force_os_poll=True)
                return

    monitor_thread: threading.Thread | None = None
    if guard_enabled:
        monitor_thread = threading.Thread(target=_safety_monitor, name="EchoSightCLISafetyGuard", daemon=True)
        monitor_thread.start()

    try:
        while True:
            if safety_tripped.is_set():
                return
            if not auto_start:
                hotkeys.reset()
                print("[IDLE] Press F9 to start recording, or F10 to exit...")
                while True:
                    if safety_tripped.is_set():
                        return
                    toggle_edge, kill_edge = hotkeys.poll()
                    if kill_edge:
                        print("[EXIT] F10 pressed. Exiting recorder.")
                        return
                    if toggle_edge:
                        break
                    time.sleep(0.02)

            service.start(
                game=game,
                tag=tag,
                cfg=cfg,
                max_seconds=max_seconds,
                safety_tripped=safety_tripped,
            )
            service.join(timeout=None)

            if safety_tripped.is_set() or service.was_killed or auto_start or max_seconds is not None:
                print("[EXIT] Recorder stopped cleanly.")
                return
    except KeyboardInterrupt:
        print("\n[EXIT] KeyboardInterrupt received. Stopping recorder.")
        service.stop()
        service.join(timeout=5.0)
    finally:
        stop_monitor.set()
        if monitor_thread is not None:
            monitor_thread.join(timeout=2.0)


def build_arg_parser() -> argparse.ArgumentParser:
    defaults = CaptureConfig()
    parser = argparse.ArgumentParser(
        description="EchoSight 5 Hz visual / 200 ms WASAPI audio / 30 Hz input passive recorder."
    )
    parser.add_argument("--game", required=True, help="Single-player offline game tag (e.g. Palworld)")
    parser.add_argument(
        "--tag",
        default="exploration",
        help="Session category tag (e.g. exploration, combat, gathering, recovery)",
    )
    parser.add_argument("--output-dir", type=Path, default=defaults.raw_data_root)
    parser.add_argument("--monitor", type=int, default=defaults.monitor_idx)
    parser.add_argument(
        "--resolution",
        default=defaults.capture_resolution,
        help="Capture resolution: 'native' or 'WxH' (e.g. 2560x1440, 1920x1080, 1280x720)",
    )
    parser.add_argument("--jpeg-quality", type=int, default=defaults.jpeg_quality)
    parser.add_argument("--audio-device", default=DEFAULT_AUDIO_DEVICE, help="WASAPI loopback device name")
    parser.add_argument("--audio-mode", choices=("stereo", "raw"), default="stereo")
    parser.add_argument("--max-seconds", type=float, default=None)
    parser.add_argument("--auto-start", action="store_true")
    parser.add_argument("--no-chimes", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    cfg = CaptureConfig(
        raw_data_root=args.output_dir,
        monitor_idx=args.monitor,
        capture_resolution=args.resolution,
        jpeg_quality=args.jpeg_quality,
        audio_device_name=args.audio_device,
        audio_channel_mode=args.audio_mode,
        audio_chimes_enabled=not args.no_chimes,
    )
    run_recorder(game=args.game, tag=args.tag, cfg=cfg, max_seconds=args.max_seconds, auto_start=args.auto_start)
    return 0


if __name__ == "__main__":
    sys.exit(main())
