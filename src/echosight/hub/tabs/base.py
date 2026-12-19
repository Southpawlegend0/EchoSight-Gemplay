"""Shared HubContext interface connecting modular tabs to services, config, and telemetry."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from echosight.config import HubSettings
from echosight.hub.theme import ThemePalette
from echosight.services.recorder_service import RecorderService
from echosight.services.replay_service import ReplayService
from echosight.services.telemetry import TelemetryBus


@dataclass
class HubContext:
    settings: HubSettings
    theme: ThemePalette
    telemetry: TelemetryBus
    recorder: RecorderService
    replayer: ReplayService
    log: Callable[[str], None]
    post_ui: Callable[[Callable[[], None]], None]
    save_settings: Callable[[], None]
    open_folder: Callable[[Path], None]
    send_to_replay: Callable[[Path], None]
    send_to_distill: Callable[[Path], None]
    send_to_formatter: Callable[[Path, Path | None], None]
    apply_overlay_settings: Callable[[], None]
    apply_theme: Callable[[], None]
    refresh_disk: Callable[[], None]
    reopen_setup_wizard: Callable[[], None]
    check_online_safety: Callable[[str | None], bool]
