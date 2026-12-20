"""CLI wrapper for the canonical 1:1 SendInput replay service.

Usage:
    python -m echosight.replay --session D:\\EchoSightData\\raw\\Palworld\\2026-12-18_palworld_exploration_01 --countdown 5
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
from pathlib import Path

from echosight.config import PROTECTED_TITLES_WARNING, CaptureConfig, ConfigStore
from echosight.safety_guard import check_game_name_safety, scan_for_protected_activity
from echosight.services.replay_service import ReplayService, load_replay_subticks
from echosight.win32_input import enable_dpi_awareness, release_all_active_injectors

__all__ = ["load_replay_subticks", "read_session_game_name", "run_replay", "main"]


def read_session_game_name(session_dir: Path) -> str | None:
    """Read the recorded game name from session_dir/meta.json if available."""
    meta_path = session_dir / "meta.json"
    if not meta_path.exists():
        return None
    try:
        loaded = json.loads(meta_path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            raw = str(loaded.get("game", "")).strip()
            return raw or None
    except Exception:
        return None
    return None


def run_replay(
    session_dir: Path,
    cfg: CaptureConfig,
    countdown_s: float = 5.0,
    mouse_scale: float = 1.0,
    use_window_deltas: bool = False,
    dry_run: bool = False,
) -> None:
    enable_dpi_awareness()
    print("=" * 76)
    print(PROTECTED_TITLES_WARNING)
    print("=" * 76)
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
        session_game = read_session_game_name(session_dir)
        name_hit = (
            check_game_name_safety(session_game, custom_blocklist=custom_bl, ignored_entries=ignored)
            if session_game
            else None
        )
        active_hits = scan_for_protected_activity(custom_blocklist=custom_bl, ignored_entries=ignored)
        if name_hit is not None or active_hits:
            print("[SAFETY GUARD] Protected online game or active anti-cheat detected — refusing to replay:")
            if name_hit is not None:
                print(f"  - {name_hit.detail}")
            for hit in active_hits:
                print(f"  - {hit.detail}")
            return

    service = ReplayService(on_log=print)
    stop_monitor = threading.Event()
    safety_tripped = threading.Event()

    def _safety_monitor() -> None:
        while not stop_monitor.wait(1.0):
            hits = scan_for_protected_activity(custom_blocklist=custom_bl, ignored_entries=ignored)
            if hits:
                safety_tripped.set()
                print("\n[SAFETY GUARD] Protected online game or anti-cheat activated — emergency stopping replay!")
                for h in hits:
                    print(f"  - {h.detail}")
                service.stop()
                release_all_active_injectors(force_os_poll=True)
                return

    monitor_thread: threading.Thread | None = None
    if guard_enabled:
        monitor_thread = threading.Thread(target=_safety_monitor, name="EchoSightReplaySafetyGuard", daemon=True)
        monitor_thread.start()

    if safety_tripped.is_set():
        stop_monitor.set()
        if monitor_thread is not None:
            monitor_thread.join(timeout=2.0)
        return

    service.start(
        session_dir=session_dir,
        cfg=cfg,
        countdown_s=countdown_s,
        mouse_scale=mouse_scale,
        use_window_deltas=use_window_deltas,
        dry_run=dry_run,
        safety_tripped=safety_tripped,
    )
    try:
        service.join(timeout=None)
    except KeyboardInterrupt:
        print("\n[STOP] KeyboardInterrupt received. Releasing all inputs.")
        service.stop()
        service.join(timeout=5.0)
    finally:
        stop_monitor.set()
        if monitor_thread is not None:
            monitor_thread.join(timeout=2.0)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="EchoSight 1:1 SendInput replay harness (hardware scan codes + relative mouse)."
    )
    parser.add_argument("--session", type=Path, required=True)
    parser.add_argument("--countdown", type=float, default=5.0)
    parser.add_argument("--mouse-scale", type=float, default=1.0)
    parser.add_argument("--use-window-deltas", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-chimes", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    run_replay(
        session_dir=args.session,
        cfg=CaptureConfig(audio_chimes_enabled=not args.no_chimes),
        countdown_s=args.countdown,
        mouse_scale=args.mouse_scale,
        use_window_deltas=args.use_window_deltas,
        dry_run=args.dry_run,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
