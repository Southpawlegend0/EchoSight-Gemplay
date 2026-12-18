"""Pure Windows user-mode Last-Chance Safety Guard for online & anti-cheat-protected titles.

Uses strictly read-only, standard Windows user-space APIs:
  - `kernel32.CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS)` (process name list only; ZERO `OpenProcess` calls)
  - `user32.EnumWindows` + `user32.GetWindowTextW` (visible window titles only)

Never opens handles to game processes, never inspects memory, and never uses kernel drivers.
Designed to give the user a "last-chance" emergency halt + exit prompt if an online or
anti-cheat-protected title activates while EchoSight is running.
"""

from __future__ import annotations

import ctypes
import os
import re
from collections.abc import Sequence
from ctypes import wintypes
from dataclasses import dataclass

TH32CS_SNAPPROCESS = 0x00000002
INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value
MAX_PATH = 260


class _PROCESSENTRY32W(ctypes.Structure):
    _fields_ = [
        ("dwSize", wintypes.DWORD),
        ("cntUsage", wintypes.DWORD),
        ("th32ProcessID", wintypes.DWORD),
        ("th32DefaultHeapID", ctypes.c_void_p),
        ("th32ModuleID", wintypes.DWORD),
        ("cntThreads", wintypes.DWORD),
        ("th32ParentProcessID", wintypes.DWORD),
        ("pcPriClassBase", wintypes.LONG),
        ("dwFlags", wintypes.DWORD),
        ("szExeFile", wintypes.WCHAR * MAX_PATH),
    ]


_WNDENUMPROC = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

if os.name == "nt":
    _user32 = ctypes.WinDLL("user32", use_last_error=True)
    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

    _kernel32.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
    _kernel32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE

    _kernel32.Process32FirstW.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PROCESSENTRY32W)]
    _kernel32.Process32FirstW.restype = wintypes.BOOL

    _kernel32.Process32NextW.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PROCESSENTRY32W)]
    _kernel32.Process32NextW.restype = wintypes.BOOL

    _kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    _kernel32.CloseHandle.restype = wintypes.BOOL

    _user32.EnumWindows.argtypes = [_WNDENUMPROC, wintypes.LPARAM]
    _user32.EnumWindows.restype = wintypes.BOOL

    _user32.IsWindowVisible.argtypes = [wintypes.HWND]
    _user32.IsWindowVisible.restype = wintypes.BOOL

    _user32.GetWindowTextLengthW.argtypes = [wintypes.HWND]
    _user32.GetWindowTextLengthW.restype = ctypes.c_int

    _user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    _user32.GetWindowTextW.restype = ctypes.c_int
else:  # pragma: no cover
    _user32 = None
    _kernel32 = None


@dataclass(frozen=True)
class SafetyMatch:
    """Represents a detected online/anti-cheat-protected process, window, or game tag."""

    kind: str    # "anti_cheat" | "protected_game" | "custom_blocklist" | "game_name"
    source: str  # "process" | "window" | "input"
    matched: str
    detail: str

    @property
    def signature(self) -> str:
        return f"{self.kind}:{self.source}:{self.matched.lower()}"


@dataclass(frozen=True)
class WatchlistEntry:
    """Single active entry displayed in the Settings safety watchlist dropdown."""

    key: str          # Canonical key stored in custom_blocklist or ignored_entries (e.g. "helldivers2.exe")
    category: str     # "anti_cheat" | "protected_game" | "custom"
    label: str        # Human-readable display label for the dropdown
    builtin: bool


def has_anticheat_match(matches: Sequence[SafetyMatch]) -> bool:
    """Return True if any SafetyMatch represents an active anti-cheat runtime."""
    return any(m.kind == "anti_cheat" for m in matches)


def get_effective_watchlist(
    custom_blocklist: Sequence[str] = (),
    ignored_entries: Sequence[str] = (),
) -> list[WatchlistEntry]:
    """Return all currently active anti-cheat runtimes, protected game .exes, and custom entries."""
    ignored = {str(x).strip().lower() for x in ignored_entries if str(x).strip()}
    entries: list[WatchlistEntry] = []

    for exe, desc in sorted(PROTECTED_ANTICHEAT_PROCESSES.items()):
        if exe.lower() in ignored or desc.lower() in ignored:
            continue
        entries.append(
            WatchlistEntry(
                key=exe,
                category="anti_cheat",
                label=f"[Anti-Cheat] {exe} — {desc}",
                builtin=True,
            )
        )

    for exe, desc in sorted(PROTECTED_GAME_PROCESSES.items()):
        if exe.lower() in ignored or desc.lower() in ignored:
            continue
        entries.append(
            WatchlistEntry(
                key=exe,
                category="protected_game",
                label=f"[Game .exe] {exe} — {desc}",
                builtin=True,
            )
        )

    seen_custom: set[str] = set()
    for raw in custom_blocklist:
        token = str(raw or "").strip()
        if not token or token.lower() in seen_custom:
            continue
        seen_custom.add(token.lower())
        entries.append(
            WatchlistEntry(
                key=token,
                category="custom",
                label=f"[Custom] {token}",
                builtin=False,
            )
        )

    return entries


# Active per-game anti-cheat runtimes (intentionally excludes idle background trays like vgtray/steam)
PROTECTED_ANTICHEAT_PROCESSES: dict[str, str] = {
    "easyanticheat.exe": "Easy Anti-Cheat",
    "easyanticheat_eos.exe": "Easy Anti-Cheat (EOS)",
    "beservice.exe": "BattlEye Service",
    "beclient_x64.exe": "BattlEye Client",
    "eaanticheat.gameservicelauncher.exe": "EA Anti-Cheat",
    "eaanticheat.gameservice.exe": "EA Anti-Cheat",
    "gamemon.des": "nProtect GameGuard",
    "gamemon64.des": "nProtect GameGuard",
    "gameguard.des": "nProtect GameGuard",
    "sguard64.exe": "ACE Anti-Cheat",
    "sguardsvc64.exe": "ACE Anti-Cheat",
    "faceitclient.exe": "FACEIT Anti-Cheat",
    "eseaclient.exe": "ESEA Anti-Cheat",
    "pnkbstra.exe": "PunkBuster",
    "pnkbstrb.exe": "PunkBuster",
}

# Known protected online / multiplayer game executables (lowercased)
PROTECTED_GAME_PROCESSES: dict[str, str] = {
    "helldivers2.exe": "Helldivers 2",
    "pioneergame.exe": "ARC Raiders",
    "arcraiders.exe": "ARC Raiders",
    "arcraiders-win64-shipping.exe": "ARC Raiders",
    "wardogs.exe": "WARDOGS",
    "wardogs-win64-shipping.exe": "WARDOGS",
    "wrc.exe": "EA SPORTS WRC",
    "bodycam.exe": "Bodycam",
    "bodycam-win64-shipping.exe": "Bodycam",
    "rustclient.exe": "Rust",
    "rust.exe": "Rust",
    "smite2.exe": "SMITE 2",
    "hem-win64-shipping.exe": "SMITE 2",
    "f1_24.exe": "F1 24",
    "f1_23.exe": "F1 23",
    "f1_25.exe": "F1 25",
    "nmrih2.exe": "No More Room in Hell 2",
    "nmrih2-win64-shipping.exe": "No More Room in Hell 2",
    "totclient-win64-shipping.exe": "The Outlast Trials",
    "gta5.exe": "GTA V / GTA Online",
    "gta5_enhanced.exe": "GTA V / GTA Online",
    "valorant-win64-shipping.exe": "VALORANT",
    "cs2.exe": "Counter-Strike 2",
    "r5apex.exe": "Apex Legends",
    "fortniteclient-win64-shipping.exe": "Fortnite",
    "cod.exe": "Call of Duty",
    "escapefromtarkov.exe": "Escape from Tarkov",
    "tslgame.exe": "PUBG: BATTLEGROUNDS",
    "destiny2.exe": "Destiny 2",
    "deadbydaylight-win64-shipping.exe": "Dead by Daylight",
    "rainbowsix.exe": "Rainbow Six Siege",
    "rainbowsix_vulkan.exe": "Rainbow Six Siege",
    "rainbowsix_be.exe": "Rainbow Six Siege",
    "overwatch.exe": "Overwatch 2",
    "marvel-win64-shipping.exe": "Marvel Rivals",
    "discovery.exe": "THE FINALS",
    "deltaforceclient-win64-shipping.exe": "Delta Force",
    "league of legends.exe": "League of Legends",
}

# Known protected online / multiplayer game titles (checked against non-browser/editor top-level windows)
PROTECTED_GAME_TITLES: tuple[str, ...] = (
    "ARC Raiders",
    "Helldivers 2",
    "HELLDIVERS™ 2",
    "WARDOGS",
    "EA SPORTS WRC",
    "Bodycam",
    "Rust",
    "SMITE 2",
    "F1 24",
    "F1® 24",
    "No More Room in Hell 2",
    "The Outlast Trials",
    "Grand Theft Auto V",
    "GTA V Online",
    "VALORANT",
    "Counter-Strike 2",
    "Apex Legends",
    "Fortnite",
    "Call of Duty",
    "Escape from Tarkov",
    "PUBG: BATTLEGROUNDS",
    "Destiny 2",
    "Dead by Daylight",
    "Rainbow Six",
    "Overwatch 2",
    "Marvel Rivals",
    "THE FINALS",
    "Delta Force",
    "League of Legends",
)

# Ignore browser, editor, terminal, and EchoSight's own window titles to avoid false positives
_IGNORED_WINDOW_MARKERS: tuple[str, ...] = (
    "echosight",
    "google chrome",
    "microsoft edge",
    "mozilla firefox",
    "brave",
    "opera",
    "visual studio code",
    "notepad",
    "powershell",
    "windows terminal",
    "command prompt",
    "file explorer",
    "discord",
    "steam",
    "antigravity",
)

_TITLE_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (title, re.compile(rf"(?<!\w){re.escape(title)}(?!\w)", re.IGNORECASE))
    for title in PROTECTED_GAME_TITLES
]


def list_running_process_names() -> list[str]:
    """Return running Windows process executable names via CreateToolhelp32Snapshot (no OpenProcess)."""
    if os.name != "nt" or _kernel32 is None:
        return []
    snap = _kernel32.CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0)
    if not snap or snap == INVALID_HANDLE_VALUE:
        return []
    names: list[str] = []
    try:
        entry = _PROCESSENTRY32W()
        entry.dwSize = ctypes.sizeof(_PROCESSENTRY32W)
        if _kernel32.Process32FirstW(snap, ctypes.byref(entry)):
            while True:
                if entry.szExeFile:
                    names.append(str(entry.szExeFile))
                if not _kernel32.Process32NextW(snap, ctypes.byref(entry)):
                    break
    finally:
        _kernel32.CloseHandle(snap)
    return names


def list_visible_window_titles() -> list[str]:
    """Return non-empty titles of visible top-level desktop windows via EnumWindows."""
    if os.name != "nt" or _user32 is None:
        return []
    titles: list[str] = []

    def _cb(hwnd: int, _lparam: int) -> bool:
        try:
            if not _user32.IsWindowVisible(hwnd):
                return True
            length = _user32.GetWindowTextLengthW(hwnd)
            if length > 0:
                buf = ctypes.create_unicode_buffer(length + 1)
                _user32.GetWindowTextW(hwnd, buf, length + 1)
                text = buf.value.strip()
                if text:
                    titles.append(text)
        except Exception:
            pass
        return True

    cb_ref = _WNDENUMPROC(_cb)
    _user32.EnumWindows(cb_ref, 0)
    return titles


def _is_ignored_window_title(title: str) -> bool:
    low = title.lower()
    return any(marker in low for marker in _IGNORED_WINDOW_MARKERS)


def check_game_name_safety(
    game_name: str,
    custom_blocklist: Sequence[str] = (),
    ignored_entries: Sequence[str] = (),
) -> SafetyMatch | None:
    """Check if a user-entered Game name matches a known protected online title."""
    cleaned = str(game_name or "").strip()
    if not cleaned:
        return None
    ignored = {str(x).strip().lower() for x in ignored_entries if str(x).strip()}
    normalized = cleaned.replace("_", " ").replace("-", " ")
    for title, pattern in _TITLE_PATTERNS:
        if title.lower() in ignored:
            continue
        if pattern.search(normalized):
            return SafetyMatch(
                kind="game_name",
                source="input",
                matched=title,
                detail=f"Game name '{cleaned}' matches protected online title '{title}'.",
            )
    low = normalized.lower()
    for custom in custom_blocklist:
        token = str(custom or "").strip()
        if token and token.lower() in low:
            return SafetyMatch(
                kind="custom_blocklist",
                source="input",
                matched=token,
                detail=f"Game name '{cleaned}' matches custom blocklist entry '{token}'.",
            )
    return None


def scan_for_protected_activity(
    *,
    process_names: Sequence[str] | None = None,
    window_titles: Sequence[str] | None = None,
    custom_blocklist: Sequence[str] = (),
    ignored_entries: Sequence[str] = (),
) -> list[SafetyMatch]:
    """Scan active processes and visible windows for online/anti-cheat-protected titles.

    Optional `process_names` and `window_titles` override live OS enumeration for testing.
    """
    procs = list(process_names) if process_names is not None else list_running_process_names()
    titles = list(window_titles) if window_titles is not None else list_visible_window_titles()
    ignored = {str(x).strip().lower() for x in ignored_entries if str(x).strip()}
    # If the user explicitly ignored a game's .exe (e.g. "helldivers2.exe"), also build
    # a set of game labels whose built-in .exe entries are ALL ignored so window checks align.
    ignored_game_labels: set[str] = set()
    by_label: dict[str, list[str]] = {}
    for exe, label in PROTECTED_GAME_PROCESSES.items():
        by_label.setdefault(label.lower(), []).append(exe.lower())
    for label_low, exes in by_label.items():
        if label_low in ignored or all(e in ignored for e in exes):
            ignored_game_labels.add(label_low)

    matches: list[SafetyMatch] = []
    seen_sigs: set[str] = set()

    def _add(m: SafetyMatch) -> None:
        if m.signature not in seen_sigs:
            seen_sigs.add(m.signature)
            matches.append(m)

    custom_exes = {
        str(entry).strip().lower()
        for entry in custom_blocklist
        if str(entry).strip().lower().endswith(".exe")
    }
    custom_titles = [
        str(entry).strip()
        for entry in custom_blocklist
        if str(entry).strip() and not str(entry).strip().lower().endswith(".exe")
    ]

    # 1. Process names (highest precision, zero OpenProcess handles)
    for proc in procs:
        low = str(proc).strip().lower()
        if not low:
            continue
        if low in PROTECTED_ANTICHEAT_PROCESSES:
            label = PROTECTED_ANTICHEAT_PROCESSES[low]
            if low in ignored or label.lower() in ignored:
                continue
            _add(
                SafetyMatch(
                    kind="anti_cheat",
                    source="process",
                    matched=proc,
                    detail=f"Active anti-cheat runtime detected: {label} ({proc})",
                )
            )
        elif low in PROTECTED_GAME_PROCESSES:
            label = PROTECTED_GAME_PROCESSES[low]
            if low in ignored or label.lower() in ignored:
                continue
            _add(
                SafetyMatch(
                    kind="protected_game",
                    source="process",
                    matched=label,
                    detail=f"Protected online game executable detected: {label} ({proc})",
                )
            )
        elif low in custom_exes:
            _add(
                SafetyMatch(
                    kind="custom_blocklist",
                    source="process",
                    matched=proc,
                    detail=f"Custom blocklisted process detected: {proc}",
                )
            )

    # 2. Visible non-browser/editor desktop window titles
    for raw_title in titles:
        text = str(raw_title).strip()
        if not text or _is_ignored_window_title(text):
            continue
        for title_label, pattern in _TITLE_PATTERNS:
            if title_label.lower() in ignored or title_label.lower() in ignored_game_labels:
                continue
            if pattern.search(text):
                _add(
                    SafetyMatch(
                        kind="protected_game",
                        source="window",
                        matched=title_label,
                        detail=f"Protected online game window detected: '{text}'",
                    )
                )
                break
        low_title = text.lower()
        for custom in custom_titles:
            if custom.lower() in low_title:
                _add(
                    SafetyMatch(
                        kind="custom_blocklist",
                        source="window",
                        matched=custom,
                        detail=f"Custom blocklisted window detected: '{text}'",
                    )
                )

    return matches
