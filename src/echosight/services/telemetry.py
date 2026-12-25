"""Real-time telemetry snapshot and pub/sub bus for the Hub UI, Floating Overlay, and future Agent."""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class TelemetrySnapshot:
    """Immutable real-time health & activity snapshot emitted at ~2-5 Hz."""

    state: str = "IDLE"          # IDLE | RECORDING | STOPPING | REPLAYING | FORMATTING | AGENT_LIVE
    health: str = "OK"           # OK | WARN | ERROR
    health_note: str = "Ready"
    game: str = ""
    tag: str = ""
    session_dir: Path | None = None
    elapsed_s: float = 0.0
    windows: int = 0
    frames_written: int = 0
    frames_dropped: int = 0
    actual_video_hz: float = 0.0
    clock_drift_ms: float = 0.0
    audio_rms_l: float = 0.0
    audio_rms_r: float = 0.0
    audio_active: bool = False
    audio_peak_dbfs: float = -120.0
    audio_device: str = ""
    # Think-Aloud Mic Commentary telemetry (§2.3 — strictly separate from Game Audio VU)
    mic_enabled: bool = False
    mic_ptt_active: bool = False
    mic_rms: float = 0.0
    session_size_mb: float = 0.0
    disk_free_gb: float = 0.0
    # Milestone 5 / Closed-Loop Agent hooks
    model_latency_ms: float = 0.0
    last_action_token: str = ""


class TelemetryBus:
    """Thread-safe real-time telemetry publisher consumed by the Hub, Overlay, and future hooks."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._latest = TelemetrySnapshot()
        self._subscribers: list[Callable[[TelemetrySnapshot], None]] = []

    def latest(self) -> TelemetrySnapshot:
        with self._lock:
            return self._latest

    def subscribe(self, callback: Callable[[TelemetrySnapshot], None]) -> None:
        with self._lock:
            if callback not in self._subscribers:
                self._subscribers.append(callback)

    def unsubscribe(self, callback: Callable[[TelemetrySnapshot], None]) -> None:
        with self._lock:
            if callback in self._subscribers:
                self._subscribers.remove(callback)

    def publish(self, snapshot: TelemetrySnapshot) -> None:
        with self._lock:
            self._latest = snapshot
            subs = list(self._subscribers)
        for cb in subs:
            try:
                cb(snapshot)
            except Exception:
                pass
