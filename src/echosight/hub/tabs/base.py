"""Shared HubContext interface connecting modular tabs to services, config, and telemetry."""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from echosight.config import HubSettings
from echosight.hub.theme import ThemePalette
from echosight.services.agent_service import AgentService
from echosight.services.recorder_service import RecorderService
from echosight.services.replay_service import ReplayService
from echosight.services.telemetry import TelemetryBus, TelemetrySnapshot


@dataclass
class HubContext:
    settings: HubSettings
    theme: ThemePalette
    telemetry: TelemetryBus
    recorder: RecorderService
    replayer: ReplayService
    log: Callable[[str], None]
    post_ui: Callable[[Callable[[], None]], None]
    save_settings: Callable[[], bool]
    open_folder: Callable[[Path], None]
    send_to_replay: Callable[[Path], None]
    send_to_distill: Callable[[Path], None]
    send_to_formatter: Callable[[Path, Path | None], None]
    apply_overlay_settings: Callable[[], None]
    apply_theme: Callable[[], None]
    refresh_disk: Callable[[], None]
    reopen_setup_wizard: Callable[[], None]
    check_online_safety: Callable[[str | None], bool]
    agent: AgentService | None = None
    sync_tabs: Callable[[], None] = field(default_factory=lambda: (lambda: None))
    _busy_lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _busy_owner: str | None = field(default=None, repr=False)

    @property
    def busy_owner(self) -> str | None:
        with self._busy_lock:
            return self._busy_owner

    def is_any_task_busy(self) -> tuple[bool, str]:
        """Return (busy, owner_label) across Recorder, Replay, Distill, and Formatter (P1-8)."""
        if self.recorder.is_recording:
            return True, "Recorder"
        if self.replayer.is_running:
            return True, "Replay"
        if self.agent is not None and self.agent.is_running:
            return True, "GemPlay"
        with self._busy_lock:
            if self._busy_owner is not None:
                return True, self._busy_owner
        return False, ""

    def try_acquire_busy(self, owner: str) -> tuple[bool, str]:
        """Atomically claim exclusive background-worker ownership if no other service is active."""
        if self.recorder.is_recording:
            return False, "Recorder"
        if self.replayer.is_running:
            return False, "Replay"
        if self.agent is not None and self.agent.is_running:
            return False, "GemPlay"
        with self._busy_lock:
            if self._busy_owner is not None and self._busy_owner != owner:
                return False, self._busy_owner
            self._busy_owner = owner
            return True, ""

    def release_busy(self, owner: str, *, publish_idle: bool = True, health: str = "OK", health_note: str = "Ready") -> None:
        """Release worker ownership and publish IDLE ONLY if no higher-priority state is active (P1-8)."""
        released = False
        with self._busy_lock:
            if self._busy_owner == owner:
                self._busy_owner = None
                released = True
        if publish_idle and released:
            cur = self.telemetry.latest()
            if cur.state not in ("RECORDING", "REPLAYING", "SAFETY GUARD", "AGENT_LIVE"):
                self.telemetry.publish(TelemetrySnapshot(state="IDLE", health=health, health_note=health_note))
