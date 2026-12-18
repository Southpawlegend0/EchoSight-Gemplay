"""CLI wrapper for the canonical 1:1 SendInput replay service.

Usage:
    python -m echosight.replay --session D:\\EchoSightData\\raw\\Palworld\\2026-12-18_palworld_exploration_01 --countdown 5
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from echosight.config import PROTECTED_TITLES_WARNING, CaptureConfig
from echosight.safety_guard import scan_for_protected_activity
from echosight.services.replay_service import ReplayService, load_replay_subticks
from echosight.win32_input import enable_dpi_awareness

__all__ = ["load_replay_subticks", "run_replay", "main"]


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
    active_hits = scan_for_protected_activity()
    if active_hits:
        print("[SAFETY GUARD] Protected online game or active anti-cheat detected — refusing to replay:")
        for hit in active_hits:
            print(f"  - {hit.detail}")
        return
    service = ReplayService(on_log=print)
    service.start(
        session_dir=session_dir,
        cfg=cfg,
        countdown_s=countdown_s,
        mouse_scale=mouse_scale,
        use_window_deltas=use_window_deltas,
        dry_run=dry_run,
    )
    try:
        service.join(timeout=None)
    except KeyboardInterrupt:
        print("\n[STOP] KeyboardInterrupt received. Releasing all inputs.")
        service.stop()
        service.join(timeout=5.0)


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
