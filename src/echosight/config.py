"""Central configuration, DPAPI secret storage, URL/slug validation, and JSON persistence."""

from __future__ import annotations

import base64
import ctypes
import datetime as dt
import json
import logging
import math
import os
import re
import shutil
import tempfile
from ctypes import wintypes
from dataclasses import asdict, dataclass, field
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

logger = logging.getLogger(__name__)

DPAPI_PREFIX = "dpapi:"

_WINDOWS_RESERVED_NAMES = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
)
_SLUG_SAFE_RE = re.compile(r"[^A-Za-z0-9_-]+")
_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})


class _DATA_BLOB(ctypes.Structure):
    _fields_ = [("cbData", wintypes.DWORD), ("pbData", ctypes.POINTER(ctypes.c_char))]


if os.name == "nt":
    _crypt32 = ctypes.WinDLL("crypt32", use_last_error=True)
    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

    _crypt32.CryptProtectData.argtypes = [
        ctypes.POINTER(_DATA_BLOB),
        wintypes.LPCWSTR,
        ctypes.POINTER(_DATA_BLOB),
        wintypes.LPVOID,
        wintypes.LPVOID,
        wintypes.DWORD,
        ctypes.POINTER(_DATA_BLOB),
    ]
    _crypt32.CryptProtectData.restype = wintypes.BOOL

    _crypt32.CryptUnprotectData.argtypes = [
        ctypes.POINTER(_DATA_BLOB),
        ctypes.POINTER(wintypes.LPWSTR),
        ctypes.POINTER(_DATA_BLOB),
        wintypes.LPVOID,
        wintypes.LPVOID,
        wintypes.DWORD,
        ctypes.POINTER(_DATA_BLOB),
    ]
    _crypt32.CryptUnprotectData.restype = wintypes.BOOL

    _kernel32.LocalFree.argtypes = [wintypes.HLOCAL]
    _kernel32.LocalFree.restype = wintypes.HLOCAL
else:  # pragma: no cover
    _crypt32 = None
    _kernel32 = None


def protect_secret(plaintext: str) -> str:
    """Encrypt a secret string using Windows DPAPI (fail-closed; never falls back to plaintext)."""
    if not plaintext:
        return ""
    if plaintext.startswith(DPAPI_PREFIX):
        return plaintext
    if os.name != "nt" or _crypt32 is None or _kernel32 is None:
        raise RuntimeError("DPAPI encryption is only available on Windows; refusing to save API key in plaintext.")

    raw = plaintext.encode("utf-8")
    buf = ctypes.create_string_buffer(raw, len(raw))
    blob_in = _DATA_BLOB(len(raw), buf)
    blob_out = _DATA_BLOB()
    ok = _crypt32.CryptProtectData(
        ctypes.byref(blob_in),
        "EchoSightSecret",
        None,
        None,
        None,
        0,
        ctypes.byref(blob_out),
    )
    if not ok:
        err = ctypes.get_last_error()
        raise RuntimeError(f"DPAPI encryption failed (err={err}); refusing to save API key in plaintext.")
    try:
        encrypted = ctypes.string_at(blob_out.pbData, blob_out.cbData)
        return DPAPI_PREFIX + base64.b64encode(encrypted).decode("ascii")
    finally:
        if blob_out.pbData:
            _kernel32.LocalFree(ctypes.cast(blob_out.pbData, wintypes.HLOCAL))


def unprotect_secret(stored: str | None) -> str:
    """Decrypt a Windows DPAPI-protected secret string; returns '' on empty/invalid input."""
    if not stored:
        return ""
    text = str(stored)
    if not text.startswith(DPAPI_PREFIX):
        logger.warning("Stored secret lacks '%s' prefix (legacy plaintext); will be re-encrypted on next save.", DPAPI_PREFIX)
        return text
    if os.name != "nt" or _crypt32 is None or _kernel32 is None:
        return ""
    try:
        raw = base64.b64decode(text[len(DPAPI_PREFIX) :])
        buf = ctypes.create_string_buffer(raw, len(raw))
        blob_in = _DATA_BLOB(len(raw), buf)
        blob_out = _DATA_BLOB()
        if _crypt32.CryptUnprotectData(
            ctypes.byref(blob_in),
            None,
            None,
            None,
            None,
            0,
            ctypes.byref(blob_out),
        ):
            try:
                return ctypes.string_at(blob_out.pbData, blob_out.cbData).decode("utf-8")
            finally:
                if blob_out.pbData:
                    _kernel32.LocalFree(ctypes.cast(blob_out.pbData, wintypes.HLOCAL))
        err = ctypes.get_last_error()
        logger.warning("DPAPI CryptUnprotectData failed (win32 err=%d).", err)
    except Exception as exc:
        logger.warning("DPAPI decryption failed: %s", exc)
        return ""
    return ""


def sanitize_slug(text: str, fallback: str = "untitled", max_len: int = 40) -> str:
    """Produce a safe, ASCII-only Windows filesystem slug with reserved-name protection."""
    raw = str(text or "").strip()
    ascii_only = raw.encode("ascii", errors="ignore").decode("ascii")
    cleaned = _SLUG_SAFE_RE.sub("_", ascii_only)
    while "__" in cleaned:
        cleaned = cleaned.replace("__", "_")
    cleaned = cleaned.strip(" _.-")
    if max_len > 0 and len(cleaned) > max_len:
        cleaned = cleaned[:max_len].rstrip(" _.-")
    if not cleaned:
        cleaned = fallback
    stem = cleaned.split(".")[0].upper()
    if stem in _WINDOWS_RESERVED_NAMES:
        cleaned = f"game_{cleaned}"
        if max_len > 0 and len(cleaned) > max_len:
            cleaned = cleaned[:max_len].rstrip(" _.-")
    return cleaned or fallback


def validate_endpoint_url(url: str) -> tuple[str, bool]:
    """Validate an inference endpoint URL.

    Returns (normalized_url_without_trailing_slash, is_insecure_remote_http).
    Raises ValueError for non-http(s) schemes or missing hostnames.
    """
    cleaned = str(url or "").strip().rstrip("/")
    parsed = urlsplit(cleaned)
    scheme = parsed.scheme.lower()
    if scheme not in ("http", "https") or not parsed.netloc or not parsed.hostname:
        raise ValueError(f"Invalid endpoint URL {url!r}: must use http:// or https:// with a host.")
    host = parsed.hostname.lower()
    insecure_remote_http = scheme == "http" and host not in _LOOPBACK_HOSTS
    return cleaned, insecure_remote_http


def redact_url(url: str) -> str:
    """Strip userinfo (user:pass@), query parameters, and fragments from a URL before logging."""
    try:
        parsed = urlsplit(str(url or "").strip())
        if not parsed.scheme or not parsed.netloc:
            return str(url or "")
        host = parsed.hostname or ""
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"
        netloc = f"{host}:{parsed.port}" if parsed.port is not None else host
        return urlunsplit((parsed.scheme, netloc, parsed.path, "", ""))
    except Exception:
        return "<invalid-url>"


def safe_disk_usage_gb(path: Path) -> tuple[float, float] | None:
    """Return (free_gb, total_gb) for the drive containing `path`, or None if unavailable/unready."""
    try:
        anchor = Path(path.drive + "\\") if path.drive else path
        if not anchor.exists():
            return None
        usage = shutil.disk_usage(anchor)
        if usage.total <= 0:
            return None
        return (usage.free / (1024**3), usage.total / (1024**3))
    except OSError:
        return None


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
    """Auto-select D:\\EchoSightData if Drive D: is ready with >0 total space, else ~/EchoSightData."""
    drive_d = Path("D:\\")
    usage = safe_disk_usage_gb(drive_d)
    if usage is not None and usage[1] > 0.0:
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
    kill_hotkey_vk: int = 0x79    # F10: Emergency kill-switch (always enabled)
    toggle_hotkey_enabled: bool = True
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
    """Persistent user preferences for the EchoSight Control Hub GUI & Setup Wizard."""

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

    # Hotkeys, safety & feedback
    global_hotkeys_enabled: bool = True
    audio_chimes_enabled: bool = True
    online_safety_guard_enabled: bool = True
    online_safety_auto_exit_on_anticheat: bool = True
    online_safety_custom_blocklist: list[str] = field(default_factory=list)
    online_safety_ignored_entries: list[str] = field(default_factory=list)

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

    # Gemini Distillation Pipeline (Batch API)
    gemini_api_key: str = ""
    distill_model: str = "gemini-3.8-flash"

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
            monitor_idx=max(0, int(self.monitor_idx)),
            capture_resolution=self.capture_resolution or "native",
            jpeg_quality=max(1, min(100, int(self.jpeg_quality))),
            audio_device_name=self.audio_device_name or DEFAULT_AUDIO_DEVICE,
            audio_channel_mode=self.audio_channel_mode if self.audio_channel_mode in ("stereo", "raw") else "stereo",
            toggle_hotkey_enabled=bool(self.global_hotkeys_enabled),
            audio_chimes_enabled=bool(self.audio_chimes_enabled),
        )

    def resolve_active_endpoint(self) -> tuple[str, str, str]:
        """Return (base_url, model_name, api_key) for the currently selected provider mode."""
        if self.provider_mode == "openai_compatible":
            key = self.api_key.strip()
            env_name = self.api_key_env_var.strip()
            if not key and env_name:
                key = os.environ.get(env_name, "").strip()
            if not key and (not env_name or env_name == "OPENAI_API_KEY"):
                key = os.environ.get("OPENAI_API_KEY", "").strip()
            return self.api_base_url.strip().rstrip("/"), self.api_model_name.strip(), key

        # Local mode: NEVER leak cloud ECHOSIGHT_API_KEY into local endpoints
        local_key = self.local_api_key.strip()
        if not local_key:
            local_key = os.environ.get("ECHOSIGHT_LOCAL_API_KEY", "").strip()
        return self.local_endpoint_url.strip().rstrip("/"), self.local_model_name.strip(), local_key


def _coerce_optional_int(val: object) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)  # type: ignore[arg-type]
        if not math.isfinite(f):
            return None
        return int(round(f))
    except (TypeError, ValueError):
        return None


def _clamp_settings(settings: HubSettings) -> HubSettings:
    defaults = HubSettings()
    try:
        settings.jpeg_quality = max(1, min(100, int(settings.jpeg_quality)))
    except (TypeError, ValueError):
        settings.jpeg_quality = defaults.jpeg_quality
    try:
        op = float(settings.overlay_opacity)
        settings.overlay_opacity = round(max(0.20, min(1.0, op)), 2) if math.isfinite(op) else defaults.overlay_opacity
    except (TypeError, ValueError):
        settings.overlay_opacity = defaults.overlay_opacity
    try:
        settings.monitor_idx = max(0, int(settings.monitor_idx))
    except (TypeError, ValueError):
        settings.monitor_idx = 0
    settings.overlay_custom_x = _coerce_optional_int(settings.overlay_custom_x)
    settings.overlay_custom_y = _coerce_optional_int(settings.overlay_custom_y)
    if settings.overlay_position not in ("top-left", "top-right", "bottom-left", "bottom-right", "custom"):
        settings.overlay_position = defaults.overlay_position
    if settings.ui_theme not in ("echosight", "dark"):
        settings.ui_theme = defaults.ui_theme
    raw_res = str(settings.capture_resolution or "").strip()
    if raw_res.lower() == "native":
        settings.capture_resolution = "native"
    elif parse_resolution(raw_res) is None:
        settings.capture_resolution = defaults.capture_resolution
    for bool_attr in (
        "setup_completed",
        "global_hotkeys_enabled",
        "audio_chimes_enabled",
        "online_safety_guard_enabled",
        "online_safety_auto_exit_on_anticheat",
        "overlay_enabled",
        "overlay_auto_show_only",
        "overlay_click_through",
        "store_api_key_in_config",
        "enable_thinking",
        "mtp_speculative_enabled",
    ):
        val = getattr(settings, bool_attr)
        if not isinstance(val, bool):
            setattr(settings, bool_attr, bool(getattr(defaults, bool_attr)))
    if not isinstance(settings.game_presets, list) or not all(isinstance(x, str) for x in settings.game_presets):
        settings.game_presets = list(defaults.game_presets)
    if not isinstance(settings.tag_presets, list) or not all(isinstance(x, str) for x in settings.tag_presets):
        settings.tag_presets = list(defaults.tag_presets)
    if not isinstance(settings.online_safety_custom_blocklist, list) or not all(
        isinstance(x, str) for x in settings.online_safety_custom_blocklist
    ):
        settings.online_safety_custom_blocklist = []
    if not isinstance(settings.online_safety_ignored_entries, list) or not all(
        isinstance(x, str) for x in settings.online_safety_ignored_entries
    ):
        settings.online_safety_ignored_entries = []
    if settings.audio_channel_mode not in ("stereo", "raw"):
        settings.audio_channel_mode = "stereo"
    if settings.provider_mode not in ("local", "openai_compatible"):
        settings.provider_mode = "local"
    return settings


class ConfigStore:
    """Atomically loads and persists HubSettings to JSON without leaking opted-out API keys."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path or default_config_path()
        self.last_load_warning: str | None = None
        self._preserved_encrypted: dict[str, str] = {}

    def _backup_corrupt_file(self) -> None:
        try:
            bak_path = self.path.with_name(f"{self.path.name}.corrupt.bak")
            if bak_path.exists():
                stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
                bak_path = self.path.with_name(f"{self.path.name}.corrupt.{stamp}.bak")
            shutil.copy2(self.path, bak_path)
            self.last_load_warning = f"Corrupt config backed up to {bak_path.name}; defaults restored."
            logger.warning("%s", self.last_load_warning)
        except OSError as exc:
            logger.warning("Could not back up corrupt config %s: %s", self.path, exc)

    def load(self) -> HubSettings:
        self.last_load_warning = None
        self._preserved_encrypted = {}
        if not self.path.exists():
            return HubSettings()
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                self._backup_corrupt_file()
                return HubSettings()

            valid_fields = set(HubSettings.__dataclass_fields__)
            filtered = {k: v for k, v in raw.items() if k in valid_fields}
            warnings: list[str] = []

            for secret_field in ("api_key", "local_api_key", "gemini_api_key"):
                if secret_field in filtered:
                    raw_val = filtered[secret_field]
                    if raw_val is None:
                        filtered[secret_field] = ""
                    else:
                        raw_str = str(raw_val)
                        if raw_str and not raw_str.startswith(DPAPI_PREFIX):
                            msg = f"Stored '{secret_field}' was unencrypted plaintext; re-save to protect with DPAPI."
                            warnings.append(msg)
                        decrypted = unprotect_secret(raw_str)
                        if raw_str.startswith(DPAPI_PREFIX) and not decrypted:
                            self._preserved_encrypted[secret_field] = raw_str
                            msg = (
                                f"Could not decrypt stored '{secret_field}' via DPAPI "
                                "(preserving encrypted blob until replaced)."
                            )
                            warnings.append(msg)
                            logger.warning("%s", msg)
                        filtered[secret_field] = decrypted

            if warnings:
                self.last_load_warning = " ".join(warnings)
            return _clamp_settings(HubSettings(**filtered))
        except Exception as exc:
            logger.warning("Failed loading config %s: %s", self.path, exc)
            self._backup_corrupt_file()
            return HubSettings()

    def save(self, settings: HubSettings) -> None:
        _clamp_settings(settings)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = asdict(settings)
        encrypt_error: RuntimeError | None = None

        if not settings.store_api_key_in_config:
            payload["api_key"] = ""
            payload["local_api_key"] = ""
            payload["gemini_api_key"] = ""
            self._preserved_encrypted.clear()
        else:
            for secret_field, plain_val in (
                ("api_key", settings.api_key),
                ("local_api_key", settings.local_api_key),
                ("gemini_api_key", settings.gemini_api_key),
            ):
                if not plain_val and secret_field in self._preserved_encrypted:
                    payload[secret_field] = self._preserved_encrypted[secret_field]
                    continue
                try:
                    payload[secret_field] = protect_secret(plain_val)
                    self._preserved_encrypted.pop(secret_field, None)
                except RuntimeError as exc:
                    # Never write plaintext on DPAPI failure
                    payload[secret_field] = ""
                    encrypt_error = exc

        serialized = json.dumps(payload, indent=2)
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=str(self.path.parent),
                prefix=f".{self.path.stem}.",
                suffix=".tmp",
                delete=False,
            ) as tmp:
                tmp_path = Path(tmp.name)
                tmp.write(serialized)
                tmp.flush()
                os.fsync(tmp.fileno())
            os.replace(tmp_path, self.path)
            tmp_path = None
        finally:
            if tmp_path is not None and tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass

        if encrypt_error is not None:
            raise encrypt_error


# Single-player offline safety reminder list (from GEMINI.md / lumine-guide V2.md)
PROTECTED_TITLES_WARNING = (
    "SAFETY GUARDRAIL: Strictly single-player offline titles only. "
    "Terminate all harness processes before launching any online or anti-cheat-protected "
    "game (e.g., ARC Raiders, Helldivers 2, WARDOGS, EA SPORTS WRC, Bodycam, Rust, "
    "SMITE 2, F1 24, No More Room in Hell 2, The Outlast Trials, GTA V Online)."
)
