"""Central configuration and JSON settings persistence for Lumine 12B Control Hub."""

from __future__ import annotations

import base64
import ctypes
import json
import os
from ctypes import wintypes
from dataclasses import asdict, dataclass, field
from pathlib import Path

DPAPI_PREFIX = "dpapi:"


class _DATA_BLOB(ctypes.Structure):
    _fields_ = [("cbData", wintypes.DWORD), ("pbData", ctypes.POINTER(ctypes.c_char))]


def protect_secret(plaintext: str) -> str:
    """Encrypt a secret string using Windows DPAPI (tied to current Windows user login)."""
    if not plaintext:
        return ""
    if plaintext.startswith(DPAPI_PREFIX):
        return plaintext
    try:
        crypt32 = ctypes.windll.crypt32
        kernel32 = ctypes.windll.kernel32
        raw = plaintext.encode("utf-8")
        buf = ctypes.create_string_buffer(raw, len(raw))
        blob_in = _DATA_BLOB(len(raw), buf)
        blob_out = _DATA_BLOB()
        if crypt32.CryptProtectData(
            ctypes.byref(blob_in), "EchoSightSecret", None, None, None, 0, ctypes.byref(blob_out)
        ):
            try:
                encrypted = ctypes.string_at(blob_out.pbData, blob_out.cbData)
                return DPAPI_PREFIX + base64.b64encode(encrypted).decode("ascii")
            finally:
                kernel32.LocalFree(blob_out.pbData)
    except Exception:
        pass
    return plaintext


def unprotect_secret(stored: str) -> str:
    """Decrypt a Windows DPAPI-protected secret string."""
    if not stored:
        return ""
    if not stored.startswith(DPAPI_PREFIX):
        return stored
    try:
        crypt32 = ctypes.windll.crypt32
        kernel32 = ctypes.windll.kernel32
        raw = base64.b64decode(stored[len(DPAPI_PREFIX) :])
        buf = ctypes.create_string_buffer(raw, len(raw))
        blob_in = _DATA_BLOB(len(raw), buf)
        blob_out = _DATA_BLOB()
        if crypt32.CryptUnprotectData(
            ctypes.byref(blob_in), None, None, None, None, 0, ctypes.byref(blob_out)
        ):
            try:
                return ctypes.string_at(blob_out.pbData, blob_out.cbData).decode("utf-8")
            finally:
                kernel32.LocalFree(blob_out.pbData)
    except Exception:
        return ""
    return ""

DEFAULT_AUDIO_DEVICE = "Windows Default Output"
CAPTURE_RESOLUTION_PRESETS: tuple[str, ...] = (
    "native",
    "2560x1440",
    "1920x1080",
    "1280x720",
    "960x540",
)


def parse_resolution(spec: str | None) -> tuple[int, int] | None:
    """Parse 'WxH' resolution string into (width, height), or None for 'native'."""
    if not spec:
        return None
    cleaned = spec.strip().lower()
    if cleaned in ("native", "auto", ""):
        return None
    parts = cleaned.replace("×", "x").split("x")
    if len(parts) != 2:
        raise ValueError(f"Invalid resolution '{spec}'. Expected 'native' or 'WxH' (e.g. '1920x1080').")
    w, h = int(parts[0]), int(parts[1])
    if w < 160 or h < 90:
        raise ValueError(f"Resolution too small: {w}x{h}")
    return (w, h)


def default_data_root() -> Path:
    """Auto-select D:\\EchoSightData if Drive D: exists, otherwise ~/EchoSightData for OSS portability."""
    drive_d = Path("D:\\")
    if drive_d.exists():
        return drive_d / "EchoSightData"
    return Path.home() / "EchoSightData"


def default_config_path() -> Path:
    """Return user-scoped config path under %APPDATA%\\EchoSight\\echosight_config.json."""
    appdata = os.environ.get("APPDATA")
    if appdata:
        return Path(appdata) / "EchoSight" / "echosight_config.json"
    return Path.home() / ".echosight" / "echosight_config.json"


@dataclass(frozen=True)
class CaptureConfig:
    """Timing, resolution, audio, and storage settings for passive recording & replay."""

    # Visual capture (variable resolution; 'native' preserves full display resolution)
    native_width: int = 2560
    native_height: int = 1440
    capture_resolution: str = "native"
    model_width: int = 1280
    model_height: int = 720
    video_hz: int = 5
    jpeg_quality: int = 90
    monitor_idx: int = 0

    # Input capture (30 Hz = 6 sub-ticks per 200 ms observation window)
    input_hz: int = 30
    subticks_per_window: int = 6

    # Audio capture
    audio_device_name: str = DEFAULT_AUDIO_DEVICE
    audio_channel_mode: str = "stereo"  # "stereo" (2ch fold-down) | "raw" (native channels)
    target_mono_sample_rate: int = 16000
    audio_window_ms: int = 200

    # Global fail-safe hotkeys (Windows Virtual-Key codes)
    toggle_hotkey_vk: int = 0x78  # F9: Start / Stop recording or replay
    kill_hotkey_vk: int = 0x79    # F10: Emergency kill-switch (releases all held inputs)
    audio_chimes_enabled: bool = True

    # Storage roots
    raw_data_root: Path = field(default_factory=lambda: default_data_root() / "raw")
    formatted_data_root: Path = field(default_factory=lambda: default_data_root() / "formatted")

    @property
    def input_period_s(self) -> float:
        return 1.0 / self.input_hz

    @property
    def video_period_s(self) -> float:
        return 1.0 / self.video_hz


@dataclass
class HubSettings:
    """Persistent user preferences for the Lumine Control Hub GUI & Setup Wizard."""

    setup_completed: bool = False

    # Storage & capture
    raw_data_root: str = field(default_factory=lambda: str(default_data_root() / "raw"))
    formatted_data_root: str = field(default_factory=lambda: str(default_data_root() / "formatted" / "control"))
    last_game: str = "schedule_i"
    game_presets: list[str] = field(
        default_factory=lambda: ["schedule_i", "minecraft", "cyberpunk2077", "skyrim", "sandbox_test"]
    )
    last_tag: str = "exploration"
    tag_presets: list[str] = field(
        default_factory=lambda: [
            "exploration",
            "combat",
            "gathering",
            "recovery",
            "farming",
            "menu_ui",
            "boss_fight",
            "freeplay",
        ]
    )
    monitor_idx: int = 0
    capture_resolution: str = "native"
    jpeg_quality: int = 90
    ui_theme: str = "echosight"  # "echosight" (logo sonar cyan) | "dark" (classic neutral dark)

    # Audio source & channel mode
    audio_device_name: str = DEFAULT_AUDIO_DEVICE
    audio_channel_mode: str = "stereo"  # "stereo" | "raw"

    # Hotkeys & feedback
    global_hotkeys_enabled: bool = True
    audio_chimes_enabled: bool = True

    # Floating HUD Overlay
    overlay_enabled: bool = True
    overlay_auto_show_only: bool = False
    overlay_opacity: float = 0.85
    overlay_position: str = "top-right"  # "top-left" | "top-right" | "bottom-left" | "bottom-right" | "custom"
    overlay_custom_x: int | None = None
    overlay_custom_y: int | None = None
    overlay_click_through: bool = True

    # Model / Inference Provider (Local Server OR OpenAI-Compatible API)
    provider_mode: str = "local"  # "local" | "openai_compatible"
    local_endpoint_url: str = "http://127.0.0.1:8080/v1"
    local_model_name: str = "gemma-4-12b-unified"
    local_api_key: str = ""
    api_base_url: str = "https://api.openai.com/v1"
    api_model_name: str = "gpt-4o-mini"
    api_key: str = ""
    api_key_env_var: str = "ECHOSIGHT_API_KEY"
    store_api_key_in_config: bool = False
    enable_thinking: bool = False
    mtp_speculative_enabled: bool = True

    def add_game_preset(self, name: str) -> str:
        """Add a custom game tag to game_presets (case-insensitive dedup) and set as last_game."""
        cleaned = name.strip()
        if not cleaned:
            return self.last_game or "untitled"
        existing_lower = {g.lower(): g for g in self.game_presets}
        if cleaned.lower() in existing_lower:
            canonical = existing_lower[cleaned.lower()]
        else:
            self.game_presets.append(cleaned)
            canonical = cleaned
        self.last_game = canonical
        return canonical

    def add_tag_preset(self, name: str) -> str:
        """Add a custom session tag to tag_presets (case-insensitive dedup) and set as last_tag."""
        cleaned = name.strip().lower().replace(" ", "_")
        if not cleaned:
            return self.last_tag or "freeplay"
        existing_lower = {t.lower(): t for t in self.tag_presets}
        if cleaned in existing_lower:
            canonical = existing_lower[cleaned]
        else:
            self.tag_presets.append(cleaned)
            canonical = cleaned
        self.last_tag = canonical
        return canonical

    def to_capture_config(self) -> CaptureConfig:
        return CaptureConfig(
            raw_data_root=Path(self.raw_data_root),
            formatted_data_root=Path(self.formatted_data_root),
            monitor_idx=int(self.monitor_idx),
            capture_resolution=self.capture_resolution or "native",
            jpeg_quality=int(self.jpeg_quality),
            audio_device_name=self.audio_device_name or DEFAULT_AUDIO_DEVICE,
            audio_channel_mode=self.audio_channel_mode if self.audio_channel_mode in ("stereo", "raw") else "stereo",
            audio_chimes_enabled=bool(self.audio_chimes_enabled),
        )

    def resolve_active_endpoint(self) -> tuple[str, str, str]:
        """Return (base_url, model_name, api_key) for the currently selected provider mode."""
        if self.provider_mode == "openai_compatible":
            key = self.api_key.strip()
            if not key and self.api_key_env_var:
                key = os.environ.get(self.api_key_env_var, "").strip()
            if not key:
                key = os.environ.get("OPENAI_API_KEY", "").strip()
            return self.api_base_url.rstrip("/"), self.api_model_name.strip(), key

        local_key = self.local_api_key.strip()
        if not local_key and self.api_key_env_var:
            local_key = os.environ.get(self.api_key_env_var, "").strip()
        return self.local_endpoint_url.rstrip("/"), self.local_model_name.strip(), local_key


class ConfigStore:
    """Loads and persists HubSettings cleanly to JSON without leaking opted-out API keys."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path or default_config_path()

    def load(self) -> HubSettings:
        if not self.path.exists():
            return HubSettings()
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            valid_fields = {f for f in HubSettings.__dataclass_fields__}
            filtered = {k: v for k, v in raw.items() if k in valid_fields}
            if "api_key" in filtered:
                filtered["api_key"] = unprotect_secret(str(filtered["api_key"]))
            if "local_api_key" in filtered:
                filtered["local_api_key"] = unprotect_secret(str(filtered["local_api_key"]))
            return HubSettings(**filtered)
        except Exception:
            return HubSettings()

    def save(self, settings: HubSettings) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = asdict(settings)
        if not settings.store_api_key_in_config:
            payload["api_key"] = ""
            payload["local_api_key"] = ""
        else:
            payload["api_key"] = protect_secret(settings.api_key)
            payload["local_api_key"] = protect_secret(settings.local_api_key)
        self.path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


# Single-player offline safety reminder list (from GEMINI.md / lumine-guide V2.md)
PROTECTED_TITLES_WARNING = (
    "SAFETY GUARDRAIL: Strictly single-player offline titles only. "
    "Terminate all harness processes before launching any online or anti-cheat-protected "
    "game (e.g., ARC Raiders, Helldivers 2, WARDOGS, EA SPORTS WRC, Bodycam, Rust, "
    "SMITE 2, F1 24, No More Room in Hell 2, The Outlast Trials, GTA V Online)."
)
