"""Pure Windows user-mode Last-Chance Safety Guard for online & anti-cheat-protected titles.

Uses strictly read-only, standard Windows user-space APIs:
  - `kernel32.CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS)` (process name list only; ZERO `OpenProcess` calls)
  - `advapi32.OpenSCManagerW` + `OpenServiceW` + `QueryServiceStatus` (active `SERVICE_RUNNING` state only;
    never blocks on stopped services or idle boot-resident kernel drivers like `vgk.sys`)
  - `user32.EnumWindows` + `user32.GetWindowTextW` (visible window titles only)

Never opens handles to game processes, never inspects memory, and never uses kernel drivers.
Designed to give the user a "last-chance" emergency halt + auto-exit/prompt if an online or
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

SC_MANAGER_CONNECT = 0x0001
SERVICE_QUERY_STATUS = 0x0004
SERVICE_RUNNING = 0x00000004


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


class _SERVICE_STATUS(ctypes.Structure):
    _fields_ = [
        ("dwServiceType", wintypes.DWORD),
        ("dwCurrentState", wintypes.DWORD),
        ("dwControlsAccepted", wintypes.DWORD),
        ("dwWin32ExitCode", wintypes.DWORD),
        ("dwServiceSpecificExitCode", wintypes.DWORD),
        ("dwCheckPoint", wintypes.DWORD),
        ("dwWaitHint", wintypes.DWORD),
    ]


_WNDENUMPROC = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

if os.name == "nt":
    _user32 = ctypes.WinDLL("user32", use_last_error=True)
    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    try:
        _advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)
    except OSError:
        _advapi32 = None  # type: ignore[assignment]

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

    _user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
    _user32.GetWindowThreadProcessId.restype = wintypes.DWORD

    if _advapi32 is not None:
        _advapi32.OpenSCManagerW.argtypes = [wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD]
        _advapi32.OpenSCManagerW.restype = wintypes.HANDLE

        _advapi32.OpenServiceW.argtypes = [wintypes.HANDLE, wintypes.LPCWSTR, wintypes.DWORD]
        _advapi32.OpenServiceW.restype = wintypes.HANDLE

        _advapi32.QueryServiceStatus.argtypes = [wintypes.HANDLE, ctypes.POINTER(_SERVICE_STATUS)]
        _advapi32.QueryServiceStatus.restype = wintypes.BOOL

        _advapi32.CloseServiceHandle.argtypes = [wintypes.HANDLE]
        _advapi32.CloseServiceHandle.restype = wintypes.BOOL
else:  # pragma: no cover
    _user32 = None
    _kernel32 = None
    _advapi32 = None


@dataclass(frozen=True)
class SafetyMatch:
    """Represents a detected online/anti-cheat-protected process, service, window, or game tag."""

    kind: str    # "anti_cheat" | "protected_game" | "custom_blocklist" | "game_name"
    source: str  # "process" | "service" | "window" | "input"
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
    """Return True if any SafetyMatch represents an active anti-cheat runtime or service."""
    return any(m.kind == "anti_cheat" for m in matches)


def get_effective_watchlist(
    custom_blocklist: Sequence[str] = (),
    ignored_entries: Sequence[str] = (),
) -> list[WatchlistEntry]:
    """Return all currently active anti-cheat runtimes, services, protected game .exes, and custom entries."""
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

    for svc_name, desc in sorted(PROTECTED_ANTICHEAT_SERVICES.items(), key=lambda kv: kv[0].lower()):
        svc_key = f"service:{svc_name}"
        if svc_name.lower() in ignored or svc_key.lower() in ignored or desc.lower() in ignored:
            continue
        entries.append(
            WatchlistEntry(
                key=svc_key,
                category="anti_cheat",
                label=f"[AC Service] {svc_name} — {desc}",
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


# Active per-session user-mode anti-cheat binaries.
# Explicitly EXCLUDES idle background trays (`vgtray.exe`, Steam) and boot-resident drivers (`vgk.sys`, etc.)
# so single-player offline titles never false-positive.
PROTECTED_ANTICHEAT_PROCESSES: dict[str, str] = {
    # Easy Anti-Cheat (EAC)
    "easyanticheat.exe": "Easy Anti-Cheat",
    "easyanticheat_eos.exe": "Easy Anti-Cheat (EOS)",
    "start_protected_game.exe": "Easy Anti-Cheat (Steam Bootstrapper)",
    # BattlEye
    "beservice.exe": "BattlEye Service",
    "beservice_x64.exe": "BattlEye Service (x64)",
    "beclient_x64.exe": "BattlEye Client",
    # EA Anti-Cheat (Javelin)
    "eaanticheat.gameservicelauncher.exe": "EA Anti-Cheat (Javelin)",
    "eaanticheat.gameservice.exe": "EA Anti-Cheat (Javelin)",
    # Denuvo Anti-Cheat (ARC Raiders, THE FINALS)
    "denuvo-anti-cheat-update-service.exe": "Denuvo Anti-Cheat",
    "denuvo-anti-cheat-crash-report.exe": "Denuvo Anti-Cheat",
    # Riot Vanguard (Active Session — vgtray.exe intentionally excluded)
    "vgc.exe": "Riot Vanguard (Active Session)",
    "vgm.exe": "Riot Vanguard (Active Session)",
    # NetEase Anti-Cheat (NEAC — Naraka, Marvel Rivals, FragPunk, Once Human)
    "neacclient.exe": "NetEase Anti-Cheat (NEAC)",
    "neacloader.exe": "NetEase Anti-Cheat (NEAC)",
    # Zakynthos (Krafton / PUBG)
    "zksvc.exe": "Zakynthos Anti-Cheat (PUBG)",
    # Wellbia / XIGNCODE3
    "ucldr_battlegrounds_gl.exe": "Wellbia / XIGNCODE3 (PUBG)",
    "xm.exe": "Wellbia / XIGNCODE3",
    "xxd-0.xem": "Wellbia / XIGNCODE3",
    "xcorona.xem": "Wellbia / XIGNCODE3",
    # nProtect GameGuard (Helldivers 2)
    "gamemon.des": "nProtect GameGuard",
    "gamemon64.des": "nProtect GameGuard",
    "gameguard.des": "nProtect GameGuard",
    # Tencent ACE
    "sguard64.exe": "Tencent ACE Anti-Cheat",
    "sguardsvc64.exe": "Tencent ACE Anti-Cheat",
    "sguardupdate64.exe": "Tencent ACE Anti-Cheat",
    "sguard32.exe": "Tencent ACE Anti-Cheat",
    "sguardupdate32.exe": "Tencent ACE Anti-Cheat",
    "sguardsvc32.exe": "Tencent ACE Anti-Cheat",
    "ace-service64.exe": "Tencent ACE Anti-Cheat",
    # FACEIT / ESEA
    "faceitclient.exe": "FACEIT Anti-Cheat",
    "faceitservice.exe": "FACEIT Anti-Cheat Service",
    "eseaclient.exe": "ESEA Anti-Cheat",
    # PunkBuster
    "pnkbstra.exe": "PunkBuster",
    "pnkbstrb.exe": "PunkBuster",
}

# Active Windows SCM services queried ONLY for `SERVICE_RUNNING` state (never blocks on stopped/installed drivers).
# Covers driver-only / service-backed anti-cheats like RICOCHET (`atvi-randgrid_sr`) and NepsKernel.
PROTECTED_ANTICHEAT_SERVICES: dict[str, str] = {
    "atvi-randgrid_sr": "RICOCHET Anti-Cheat (Call of Duty)",
    "vgc": "Riot Vanguard Service",
    "FACEITService": "FACEIT Anti-Cheat Service",
    "denuvo-anti-cheat-update-service": "Denuvo Anti-Cheat Service",
    "Denuvo Anti-Cheat Update Service": "Denuvo Anti-Cheat Service",
    "NEPKernel": "NepsKernel Anti-Cheat (Aniimo)",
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
    # Driver-only anti-cheat titles (HoYoKProtect, NeacSafe64, NepsKernel) covered by game .exe
    "genshinimpact.exe": "Genshin Impact",
    "starrail.exe": "Honkai: Star Rail",
    "zenlesszonezero.exe": "Zenless Zone Zero",
    "narakabladepoint.exe": "NARAKA: BLADEPOINT",
    "fragpunk.exe": "FragPunk",
    "once_human.exe": "Once Human",
    "aniimo.exe": "Aniimo",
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
    "Genshin Impact",
    "Honkai: Star Rail",
    "Zenless Zone Zero",
    "NARAKA: BLADEPOINT",
    "FragPunk",
    "Once Human",
    "Aniimo",
)

# Known browser, editor, terminal, launcher, and EchoSight executables whose window titles are ignored
_IGNORED_WINDOW_EXES: frozenset[str] = frozenset(
    {
        "chrome.exe",
        "msedge.exe",
        "firefox.exe",
        "brave.exe",
        "opera.exe",
        "vivaldi.exe",
        "code.exe",
        "notepad.exe",
        "notepad++.exe",
        "windowsterminal.exe",
        "powershell.exe",
        "pwsh.exe",
        "cmd.exe",
        "explorer.exe",
        "discord.exe",
        "steam.exe",
        "steamwebhelper.exe",
        "echosight.exe",
    }
)

# Anchored fallback regexes when synthetic window titles are inspected without PIDs
_IGNORED_WINDOW_TITLE_RE = re.compile(
    r"(?:^|\s[-—|]\s)("
    r"google chrome|microsoft edge|mozilla firefox|opera|brave|"
    r"visual studio code|notepad(?:\+\+)?|powershell|windows terminal|"
    r"command prompt|file explorer|discord|antigravity"
    r")$",
    re.IGNORECASE,
)
_IGNORED_WINDOW_EXACT_RE = re.compile(r"^(?:steam|echosight\s*//.*)$", re.IGNORECASE)

_TITLE_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (title, re.compile(rf"(?<!\w){re.escape(title)}(?!\w)", re.IGNORECASE))
    for title in PROTECTED_GAME_TITLES
]
# Optional inter-word whitespace for game names/slugs/folder names (e.g., 'helldivers2', 'arcraiders')
_GAME_NAME_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        title,
        re.compile(
            r"(?<!\w)" + r"\s*".join(re.escape(part) for part in title.split()) + r"(?!\w)",
            re.IGNORECASE,
        ),
    )
    for title in PROTECTED_GAME_TITLES
]


def _list_running_process_map() -> dict[int, str]:
    """Return {pid: exe_name} via CreateToolhelp32Snapshot (zero OpenProcess calls)."""
    if os.name != "nt" or _kernel32 is None:
        return {}
    snap = _kernel32.CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0)
    if not snap or snap == INVALID_HANDLE_VALUE:
        return {}
    pid_map: dict[int, str] = {}
    try:
        entry = _PROCESSENTRY32W()
        entry.dwSize = ctypes.sizeof(_PROCESSENTRY32W)
        if _kernel32.Process32FirstW(snap, ctypes.byref(entry)):
            while True:
                if entry.szExeFile:
                    pid_map[int(entry.th32ProcessID)] = str(entry.szExeFile)
                if not _kernel32.Process32NextW(snap, ctypes.byref(entry)):
                    break
    finally:
        _kernel32.CloseHandle(snap)
    return pid_map


def list_running_process_names() -> list[str]:
    """Return running Windows process executable names via CreateToolhelp32Snapshot (no OpenProcess)."""
    return list(_list_running_process_map().values())


def list_running_anticheat_services(service_names: Sequence[str] | None = None) -> list[str]:
    """Return subset of known anti-cheat Windows services currently in `SERVICE_RUNNING` state.

    Read-only SCM status query (`SC_MANAGER_CONNECT` + `SERVICE_QUERY_STATUS`).
    Stopped or uninstalled services are ignored so idle/leftover drivers never false-positive.
    """
    if os.name != "nt" or _advapi32 is None:
        return []
    targets = list(service_names) if service_names is not None else list(PROTECTED_ANTICHEAT_SERVICES.keys())
    if not targets:
        return []

    scm = _advapi32.OpenSCManagerW(None, None, SC_MANAGER_CONNECT)
    if not scm:
        return []

    running: list[str] = []
    try:
        status = _SERVICE_STATUS()
        for name in targets:
            svc = _advapi32.OpenServiceW(scm, name, SERVICE_QUERY_STATUS)
            if not svc:
                continue
            try:
                if _advapi32.QueryServiceStatus(svc, ctypes.byref(status)):
                    if status.dwCurrentState == SERVICE_RUNNING:
                        running.append(name)
            finally:
                _advapi32.CloseServiceHandle(svc)
    finally:
        _advapi32.CloseServiceHandle(scm)
    return running


def list_visible_windows_with_pids() -> list[tuple[int, str]]:
    """Return (pid, title) for visible top-level desktop windows via EnumWindows + GetWindowThreadProcessId."""
    if os.name != "nt" or _user32 is None:
        return []
    windows: list[tuple[int, str]] = []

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
                    pid = wintypes.DWORD(0)
                    _user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
                    windows.append((int(pid.value), text))
        except Exception:
            pass
        return True

    cb_ref = _WNDENUMPROC(_cb)
    _user32.EnumWindows(cb_ref, 0)
    return windows


def list_visible_window_titles() -> list[str]:
    """Return non-empty titles of visible top-level desktop windows via EnumWindows."""
    return [title for _pid, title in list_visible_windows_with_pids()]


def _is_ignored_window_title(title: str) -> bool:
    text = title.strip()
    if not text:
        return True
    if _IGNORED_WINDOW_EXACT_RE.match(text):
        return True
    return bool(_IGNORED_WINDOW_TITLE_RE.search(text))


def _compute_ignored_game_labels(ignored: set[str]) -> set[str]:
    ignored_game_labels: set[str] = set()
    by_label: dict[str, list[str]] = {}
    for exe, label in PROTECTED_GAME_PROCESSES.items():
        by_label.setdefault(label.lower(), []).append(exe.lower())
    for label_low, exes in by_label.items():
        if label_low in ignored or all(e in ignored for e in exes):
            ignored_game_labels.add(label_low)
    return ignored_game_labels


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
    ignored_game_labels = _compute_ignored_game_labels(ignored)
    normalized = cleaned.replace("_", " ").replace("-", " ")
    for title, pattern in _GAME_NAME_PATTERNS:
        if title.lower() in ignored or title.lower() in ignored_game_labels:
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
    running_services: Sequence[str] | None = None,
    custom_blocklist: Sequence[str] = (),
    ignored_entries: Sequence[str] = (),
) -> list[SafetyMatch]:
    """Scan active processes, active anti-cheat SCM services, and visible windows for protected titles.

    Optional `process_names`, `window_titles`, and `running_services` override live OS queries for testing.
    """
    pid_map: dict[int, str] = {}
    if process_names is not None:
        procs = list(process_names)
    else:
        pid_map = _list_running_process_map()
        procs = list(pid_map.values())

    if window_titles is not None:
        window_entries: list[tuple[int | None, str]] = [(None, str(t)) for t in window_titles]
    else:
        if not pid_map:
            pid_map = _list_running_process_map()
        window_entries = [(pid, title) for pid, title in list_visible_windows_with_pids()]

    if running_services is not None:
        services = list(running_services)
    elif process_names is not None or window_titles is not None:
        # When caller passes synthetic process/window lists in unit tests, do not mix live host SCM state
        services = []
    else:
        services = list_running_anticheat_services()

    ignored = {str(x).strip().lower() for x in ignored_entries if str(x).strip()}
    ignored_game_labels = _compute_ignored_game_labels(ignored)

    svc_lookup = {k.lower(): (k, v) for k, v in PROTECTED_ANTICHEAT_SERVICES.items()}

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

    # 2. Active Windows SCM anti-cheat services (`SERVICE_RUNNING` only)
    for raw_svc in services:
        low_svc = str(raw_svc).strip().lower()
        if not low_svc:
            continue
        hit = svc_lookup.get(low_svc)
        if hit is not None:
            canon_name, label = hit
            if (
                low_svc in ignored
                or f"service:{low_svc}" in ignored
                or label.lower() in ignored
            ):
                continue
            _add(
                SafetyMatch(
                    kind="anti_cheat",
                    source="service",
                    matched=canon_name,
                    detail=f"Active anti-cheat Windows service running: {label} ({canon_name})",
                )
            )

    # 3. Visible non-browser/editor desktop window titles
    for win_pid, raw_title in window_entries:
        text = str(raw_title).strip()
        if not text:
            continue
        if win_pid is not None:
            owner_exe = pid_map.get(win_pid, "").strip().lower()
            if owner_exe in _IGNORED_WINDOW_EXES:
                continue
        if _is_ignored_window_title(text):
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
