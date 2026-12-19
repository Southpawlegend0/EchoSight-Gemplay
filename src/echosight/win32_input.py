"""Pure user-mode Windows input capture (WM_INPUT + GetAsyncKeyState), injection (SendInput),
DPI awareness, dark title bar, click-through overlay styling, and audio chimes.

No kernel drivers, no game hooks, strictly standard Win32 user-space APIs.
"""

from __future__ import annotations

import atexit
import ctypes
import itertools
import logging
import signal
import sys
import threading
import time
from collections.abc import Iterable, Sequence
from ctypes import wintypes
from dataclasses import dataclass

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Win32 Constants & Key / Scan-Code Tables
# ---------------------------------------------------------------------------

WHEEL_DELTA = 120

# Raw Input constants
WM_INPUT = 0x00FF
WM_DESTROY = 0x0002
WM_APP = 0x8000
_WM_STOP_LOOP = WM_APP + 1
RID_INPUT = 0x10000003
RIM_TYPEMOUSE = 0
RIDEV_INPUTSINK = 0x00000100
RIDEV_REMOVE = 0x00000001
HID_USAGE_PAGE_GENERIC = 0x01
HID_USAGE_GENERIC_MOUSE = 0x02
MOUSE_MOVE_ABSOLUTE = 0x01
RI_MOUSE_WHEEL = 0x0400

# SendInput constants
INPUT_MOUSE = 0
INPUT_KEYBOARD = 1

KEYEVENTF_EXTENDEDKEY = 0x0001
KEYEVENTF_KEYUP = 0x0002
KEYEVENTF_SCANCODE = 0x0008

MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
MOUSEEVENTF_RIGHTDOWN = 0x0008
MOUSEEVENTF_RIGHTUP = 0x0010
MOUSEEVENTF_MIDDLEDOWN = 0x0020
MOUSEEVENTF_MIDDLEUP = 0x0040
MOUSEEVENTF_XDOWN = 0x0080
MOUSEEVENTF_XUP = 0x0100
MOUSEEVENTF_WHEEL = 0x0800

XBUTTON1 = 0x0001
XBUTTON2 = 0x0002

# System / Window styling constants
SPI_GETMOUSE = 0x0003
GWL_EXSTYLE = -20
WS_EX_TRANSPARENT = 0x00000020
WS_EX_TOOLWINDOW = 0x00000080
WS_EX_LAYERED = 0x00080000
WS_EX_NOACTIVATE = 0x08000000
DWMWA_USE_IMMERSIVE_DARK_MODE = 20
WDA_EXCLUDEFROMCAPTURE = 0x00000011
HWND_TOPMOST = ctypes.c_void_p(-1)
SWP_NOSIZE = 0x0001
SWP_NOMOVE = 0x0002
SWP_NOACTIVATE = 0x0010
SWP_FRAMECHANGED = 0x0020
SWP_SHOWWINDOW = 0x0040

SM_XVIRTUALSCREEN = 76
SM_YVIRTUALSCREEN = 77
SM_CXVIRTUALSCREEN = 78
SM_CYVIRTUALSCREEN = 79

# Process-wide lock serializing live hardware probes (HealthTab) vs RecorderService start
CAPTURE_PROBE_LOCK = threading.Lock()

# Global hotkey virtual-key codes (never recorded as gameplay inputs)
VK_F9 = 0x78
VK_F10 = 0x79


@dataclass(frozen=True)
class KeySpec:
    """Canonical key definition for polling (VK) and scan-code injection."""

    name: str
    vk: int
    scancode: int = 0
    extended: bool = False
    is_mouse: bool = False


# Ordered canonical ANSI key set (keeps token ordering deterministic across ticks; F9/F10 reserved)
TRACKED_KEYS: tuple[KeySpec, ...] = (
    # Mouse buttons
    KeySpec("LMB", 0x01, is_mouse=True),
    KeySpec("RMB", 0x02, is_mouse=True),
    KeySpec("MMB", 0x04, is_mouse=True),
    KeySpec("X1", 0x05, is_mouse=True),
    KeySpec("X2", 0x06, is_mouse=True),
    # Modifiers & control keys
    KeySpec("Shift", 0xA0, scancode=0x2A),       # Left Shift
    KeySpec("RShift", 0xA1, scancode=0x36),
    KeySpec("Ctrl", 0xA2, scancode=0x1D),        # Left Ctrl
    KeySpec("RCtrl", 0xA3, scancode=0x1D, extended=True),
    KeySpec("Alt", 0xA4, scancode=0x38),         # Left Alt
    KeySpec("RAlt", 0xA5, scancode=0x38, extended=True),
    KeySpec("CapsLock", 0x14, scancode=0x3A),
    KeySpec("Space", 0x20, scancode=0x39),
    KeySpec("Tab", 0x09, scancode=0x0F),
    KeySpec("Esc", 0x1B, scancode=0x01),
    KeySpec("Enter", 0x0D, scancode=0x1C),
    KeySpec("Backspace", 0x08, scancode=0x0E),
    # Movement & letters
    KeySpec("W", 0x57, scancode=0x11),
    KeySpec("A", 0x41, scancode=0x1E),
    KeySpec("S", 0x53, scancode=0x1F),
    KeySpec("D", 0x44, scancode=0x20),
    KeySpec("E", 0x45, scancode=0x12),
    KeySpec("F", 0x46, scancode=0x21),
    KeySpec("Q", 0x51, scancode=0x10),
    KeySpec("R", 0x52, scancode=0x13),
    KeySpec("T", 0x54, scancode=0x14),
    KeySpec("G", 0x47, scancode=0x22),
    KeySpec("C", 0x43, scancode=0x2E),
    KeySpec("V", 0x56, scancode=0x2F),
    KeySpec("X", 0x58, scancode=0x2D),
    KeySpec("Z", 0x5A, scancode=0x2C),
    KeySpec("I", 0x49, scancode=0x17),
    KeySpec("M", 0x4D, scancode=0x32),
    KeySpec("B", 0x42, scancode=0x30),
    KeySpec("H", 0x48, scancode=0x23),
    KeySpec("J", 0x4A, scancode=0x24),
    KeySpec("K", 0x4B, scancode=0x25),
    KeySpec("L", 0x4C, scancode=0x26),
    KeySpec("N", 0x4E, scancode=0x31),
    KeySpec("O", 0x4F, scancode=0x18),
    KeySpec("P", 0x50, scancode=0x19),
    KeySpec("U", 0x55, scancode=0x16),
    KeySpec("Y", 0x59, scancode=0x15),
    # Hotbar digits
    KeySpec("1", 0x31, scancode=0x02),
    KeySpec("2", 0x32, scancode=0x03),
    KeySpec("3", 0x33, scancode=0x04),
    KeySpec("4", 0x34, scancode=0x05),
    KeySpec("5", 0x35, scancode=0x06),
    KeySpec("6", 0x36, scancode=0x07),
    KeySpec("7", 0x37, scancode=0x08),
    KeySpec("8", 0x38, scancode=0x09),
    KeySpec("9", 0x39, scancode=0x0A),
    KeySpec("0", 0x30, scancode=0x0B),
    # Function keys (F9/F10 intentionally excluded — reserved for harness)
    KeySpec("F1", 0x70, scancode=0x3B),
    KeySpec("F2", 0x71, scancode=0x3C),
    KeySpec("F3", 0x72, scancode=0x3D),
    KeySpec("F4", 0x73, scancode=0x3E),
    KeySpec("F5", 0x74, scancode=0x3F),
    KeySpec("F6", 0x75, scancode=0x40),
    KeySpec("F7", 0x76, scancode=0x41),
    KeySpec("F8", 0x77, scancode=0x42),
    # Punctuation & symbols
    KeySpec("Grave", 0xC0, scancode=0x29),
    KeySpec("Minus", 0xBD, scancode=0x0C),
    KeySpec("Equal", 0xBB, scancode=0x0D),
    KeySpec("LBracket", 0xDB, scancode=0x1A),
    KeySpec("RBracket", 0xDD, scancode=0x1B),
    KeySpec("Backslash", 0xDC, scancode=0x2B),
    KeySpec("Semicolon", 0xBA, scancode=0x27),
    KeySpec("Apostrophe", 0xDE, scancode=0x28),
    KeySpec("Comma", 0xBC, scancode=0x33),
    KeySpec("Period", 0xBE, scancode=0x34),
    KeySpec("Slash", 0xBF, scancode=0x35),
    # Navigation & arrow keys (extended scan codes)
    KeySpec("Up", 0x26, scancode=0x48, extended=True),
    KeySpec("Down", 0x28, scancode=0x50, extended=True),
    KeySpec("Left", 0x25, scancode=0x4B, extended=True),
    KeySpec("Right", 0x27, scancode=0x4D, extended=True),
    KeySpec("Insert", 0x2D, scancode=0x52, extended=True),
    KeySpec("Delete", 0x2E, scancode=0x53, extended=True),
    KeySpec("Home", 0x24, scancode=0x47, extended=True),
    KeySpec("End", 0x23, scancode=0x4F, extended=True),
    KeySpec("PageUp", 0x21, scancode=0x49, extended=True),
    KeySpec("PageDown", 0x22, scancode=0x51, extended=True),
)

KEY_BY_NAME: dict[str, KeySpec] = {spec.name: spec for spec in TRACKED_KEYS}


# ---------------------------------------------------------------------------
# Win32 Structures (x64-safe)
# ---------------------------------------------------------------------------

ULONG_PTR = ctypes.c_uint64 if ctypes.sizeof(ctypes.c_void_p) == 8 else ctypes.c_uint32
LRESULT = ctypes.c_int64 if ctypes.sizeof(ctypes.c_void_p) == 8 else ctypes.c_int32

WNDPROC = ctypes.WINFUNCTYPE(
    LRESULT, wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM
)


class WNDCLASSEXW(ctypes.Structure):
    _fields_ = [
        ("cbSize", wintypes.UINT),
        ("style", wintypes.UINT),
        ("lpfnWndProc", WNDPROC),
        ("cbClsExtra", ctypes.c_int),
        ("cbWndExtra", ctypes.c_int),
        ("hInstance", wintypes.HINSTANCE),
        ("hIcon", wintypes.HICON),
        ("hCursor", wintypes.HICON),
        ("hbrBackground", wintypes.HBRUSH),
        ("lpszMenuName", wintypes.LPCWSTR),
        ("lpszClassName", wintypes.LPCWSTR),
        ("hIconSm", wintypes.HICON),
    ]


class RAWINPUTDEVICE(ctypes.Structure):
    _fields_ = [
        ("usUsagePage", wintypes.USHORT),
        ("usUsage", wintypes.USHORT),
        ("dwFlags", wintypes.DWORD),
        ("hwndTarget", wintypes.HWND),
    ]


class RAWINPUTHEADER(ctypes.Structure):
    _fields_ = [
        ("dwType", wintypes.DWORD),
        ("dwSize", wintypes.DWORD),
        ("hDevice", wintypes.HANDLE),
        ("wParam", wintypes.WPARAM),
    ]


class _RAWMOUSE_BUTTONS(ctypes.Structure):
    _fields_ = [
        ("usButtonFlags", wintypes.USHORT),
        ("usButtonData", wintypes.USHORT),
    ]


class _RAWMOUSE_UNION(ctypes.Union):
    _fields_ = [
        ("ulButtons", wintypes.ULONG),
        ("buttons", _RAWMOUSE_BUTTONS),
    ]


class RAWMOUSE(ctypes.Structure):
    _fields_ = [
        ("usFlags", wintypes.USHORT),
        ("_u", _RAWMOUSE_UNION),
        ("ulRawButtons", wintypes.ULONG),
        ("lLastX", wintypes.LONG),
        ("lLastY", wintypes.LONG),
        ("ulExtraInformation", wintypes.ULONG),
    ]


class RAWINPUT_MOUSE_PACKET(ctypes.Structure):
    _fields_ = [
        ("header", RAWINPUTHEADER),
        ("mouse", RAWMOUSE),
    ]


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


class KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


class HARDWAREINPUT(ctypes.Structure):
    _fields_ = [
        ("uMsg", wintypes.DWORD),
        ("wParamL", wintypes.WORD),
        ("wParamH", wintypes.WORD),
    ]


class _INPUT_UNION(ctypes.Union):
    _fields_ = [
        ("mi", MOUSEINPUT),
        ("ki", KEYBDINPUT),
        ("hi", HARDWAREINPUT),
    ]


class INPUT(ctypes.Structure):
    _anonymous_ = ("_u",)
    _fields_ = [
        ("type", wintypes.DWORD),
        ("_u", _INPUT_UNION),
    ]


# ---------------------------------------------------------------------------
# Win32 DLL bindings
# ---------------------------------------------------------------------------

user32 = ctypes.WinDLL("user32", use_last_error=True)
kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
try:
    dwmapi = ctypes.WinDLL("dwmapi", use_last_error=True)
except OSError:
    dwmapi = None  # type: ignore[assignment]
try:
    shcore = ctypes.WinDLL("shcore", use_last_error=True)
except OSError:
    shcore = None  # type: ignore[assignment]

HANDLER_ROUTINE = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.DWORD)

user32.GetAsyncKeyState.argtypes = [ctypes.c_int]
user32.GetAsyncKeyState.restype = wintypes.SHORT

user32.SendInput.argtypes = [wintypes.UINT, ctypes.POINTER(INPUT), ctypes.c_int]
user32.SendInput.restype = wintypes.UINT

user32.RegisterRawInputDevices.argtypes = [
    ctypes.POINTER(RAWINPUTDEVICE),
    wintypes.UINT,
    wintypes.UINT,
]
user32.RegisterRawInputDevices.restype = wintypes.BOOL

user32.GetRawInputData.argtypes = [
    ctypes.c_void_p,
    wintypes.UINT,
    ctypes.c_void_p,
    ctypes.POINTER(wintypes.UINT),
    wintypes.UINT,
]
user32.GetRawInputData.restype = wintypes.UINT

user32.DefWindowProcW.argtypes = [
    wintypes.HWND,
    wintypes.UINT,
    wintypes.WPARAM,
    wintypes.LPARAM,
]
user32.DefWindowProcW.restype = LRESULT

user32.CreateWindowExW.argtypes = [
    wintypes.DWORD,
    wintypes.LPCWSTR,
    wintypes.LPCWSTR,
    wintypes.DWORD,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int,
    wintypes.HWND,
    wintypes.HMENU,
    wintypes.HINSTANCE,
    wintypes.LPVOID,
]
user32.CreateWindowExW.restype = wintypes.HWND

user32.RegisterClassExW.argtypes = [ctypes.POINTER(WNDCLASSEXW)]
user32.RegisterClassExW.restype = wintypes.ATOM

user32.UnregisterClassW.argtypes = [wintypes.LPCWSTR, wintypes.HINSTANCE]
user32.UnregisterClassW.restype = wintypes.BOOL

user32.DestroyWindow.argtypes = [wintypes.HWND]
user32.DestroyWindow.restype = wintypes.BOOL

user32.PostMessageW.argtypes = [
    wintypes.HWND,
    wintypes.UINT,
    wintypes.WPARAM,
    wintypes.LPARAM,
]
user32.PostMessageW.restype = wintypes.BOOL

user32.GetMessageW.argtypes = [
    ctypes.POINTER(wintypes.MSG),
    wintypes.HWND,
    wintypes.UINT,
    wintypes.UINT,
]
user32.GetMessageW.restype = wintypes.BOOL

user32.TranslateMessage.argtypes = [ctypes.POINTER(wintypes.MSG)]
user32.TranslateMessage.restype = wintypes.BOOL

user32.DispatchMessageW.argtypes = [ctypes.POINTER(wintypes.MSG)]
user32.DispatchMessageW.restype = LRESULT

user32.PostQuitMessage.argtypes = [ctypes.c_int]
user32.PostQuitMessage.restype = None

if hasattr(user32, "SetProcessDpiAwarenessContext"):
    user32.SetProcessDpiAwarenessContext.argtypes = [ctypes.c_void_p]
    user32.SetProcessDpiAwarenessContext.restype = wintypes.BOOL

if hasattr(user32, "GetDpiForSystem"):
    user32.GetDpiForSystem.argtypes = []
    user32.GetDpiForSystem.restype = wintypes.UINT

user32.SystemParametersInfoW.argtypes = [
    wintypes.UINT,
    wintypes.UINT,
    ctypes.c_void_p,
    wintypes.UINT,
]
user32.SystemParametersInfoW.restype = wintypes.BOOL

user32.GetParent.argtypes = [wintypes.HWND]
user32.GetParent.restype = wintypes.HWND

user32.GetWindowLongW.argtypes = [wintypes.HWND, ctypes.c_int]
user32.GetWindowLongW.restype = wintypes.LONG

user32.SetWindowLongW.argtypes = [wintypes.HWND, ctypes.c_int, wintypes.LONG]
user32.SetWindowLongW.restype = wintypes.LONG

user32.SetWindowPos.argtypes = [
    wintypes.HWND,
    wintypes.HWND,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int,
    wintypes.UINT,
]
user32.SetWindowPos.restype = wintypes.BOOL

user32.SetWindowDisplayAffinity.argtypes = [wintypes.HWND, wintypes.DWORD]
user32.SetWindowDisplayAffinity.restype = wintypes.BOOL

user32.GetSystemMetrics.argtypes = [ctypes.c_int]
user32.GetSystemMetrics.restype = ctypes.c_int

kernel32.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]
kernel32.GetModuleHandleW.restype = wintypes.HMODULE

kernel32.SetConsoleCtrlHandler.argtypes = [HANDLER_ROUTINE, wintypes.BOOL]
kernel32.SetConsoleCtrlHandler.restype = wintypes.BOOL

if dwmapi is not None and hasattr(dwmapi, "DwmSetWindowAttribute"):
    dwmapi.DwmSetWindowAttribute.argtypes = [
        wintypes.HWND,
        wintypes.DWORD,
        ctypes.c_void_p,
        wintypes.DWORD,
    ]
    dwmapi.DwmSetWindowAttribute.restype = ctypes.c_long

if shcore is not None and hasattr(shcore, "SetProcessDpiAwareness"):
    shcore.SetProcessDpiAwareness.argtypes = [ctypes.c_int]
    shcore.SetProcessDpiAwareness.restype = ctypes.c_long


# ---------------------------------------------------------------------------
# OS Environment, Window Chrome & Feedback Utilities
# ---------------------------------------------------------------------------


def enable_dpi_awareness() -> None:
    """Enable Per-Monitor V2 DPI awareness so UI and display metrics are razor-sharp."""
    try:
        # DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = -4
        if user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4)):
            return
    except Exception:
        pass
    try:
        if shcore is not None:
            shcore.SetProcessDpiAwareness(2)
    except Exception:
        pass


def get_virtual_screen_bounds() -> tuple[int, int, int, int]:
    """Return (x, y, width, height) of the full Windows virtual desktop across all monitors."""
    try:
        vx = int(user32.GetSystemMetrics(SM_XVIRTUALSCREEN))
        vy = int(user32.GetSystemMetrics(SM_YVIRTUALSCREEN))
        vw = int(user32.GetSystemMetrics(SM_CXVIRTUALSCREEN))
        vh = int(user32.GetSystemMetrics(SM_CYVIRTUALSCREEN))
        if vw > 0 and vh > 0:
            return vx, vy, vw, vh
    except Exception:
        pass
    return 0, 0, 1920, 1080


def is_capture_exclusion_supported() -> bool:
    """Return True if the host OS supports WDA_EXCLUDEFROMCAPTURE (Windows 10 build 19041+)."""
    if sys.platform != "win32":
        return False
    try:
        return int(sys.getwindowsversion().build) >= 19041
    except Exception:
        return False


def get_display_scaling_percent() -> int:
    """Return primary Windows display scaling percentage (e.g. 100, 125, 150)."""
    try:
        dpi = int(user32.GetDpiForSystem())
        if dpi > 0:
            return int(round((dpi / 96.0) * 100))
    except Exception:
        pass
    return 100


def is_enhance_pointer_precision_enabled() -> bool:
    """Return True if Windows 'Enhance pointer precision' is enabled (should be False)."""
    params = (ctypes.c_int * 3)()
    user32.SystemParametersInfoW(SPI_GETMOUSE, 0, ctypes.byref(params), 0)
    return bool(params[2])


def _resolve_top_hwnd(hwnd: int) -> int:
    """Resolve the real top-level Win32 HWND from a Tkinter widget's client winfo_id()."""
    try:
        parent = user32.GetParent(wintypes.HWND(hwnd))
        if parent:
            return int(parent)
    except Exception:
        pass
    return int(hwnd)


def apply_dark_title_bar(hwnd: int) -> None:
    """Enable Windows 11 / Win10 immersive dark mode title bar on a Tk top-level window."""
    if dwmapi is None:
        return
    try:
        top_hwnd = _resolve_top_hwnd(hwnd)
        value = ctypes.c_int(1)
        dwmapi.DwmSetWindowAttribute(
            wintypes.HWND(top_hwnd),
            wintypes.DWORD(DWMWA_USE_IMMERSIVE_DARK_MODE),
            ctypes.byref(value),
            ctypes.sizeof(value),
        )
    except Exception:
        pass


def keep_window_topmost(hwnd: int) -> None:
    """Re-assert HWND_TOPMOST without stealing focus (keeps HUD above borderless games)."""
    try:
        top_hwnd = _resolve_top_hwnd(hwnd)
        user32.SetWindowPos(
            wintypes.HWND(top_hwnd),
            HWND_TOPMOST,
            0,
            0,
            0,
            0,
            SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE,
        )
    except Exception:
        pass


def set_window_click_through(hwnd: int, click_through: bool, exclude_from_capture: bool = True) -> bool:
    """Configure a borderless Tk Toplevel as a click-through, capture-excluded desktop HUD.

    Returns True when capture exclusion succeeded (or was not requested), False if
    SetWindowDisplayAffinity failed or the OS build does not support WDA_EXCLUDEFROMCAPTURE.
    """
    excluded_ok = not exclude_from_capture
    try:
        top_hwnd = _resolve_top_hwnd(hwnd)
        style = user32.GetWindowLongW(wintypes.HWND(top_hwnd), GWL_EXSTYLE)
        base = style | WS_EX_LAYERED | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE
        if click_through:
            new_style = base | WS_EX_TRANSPARENT
        else:
            new_style = base & ~WS_EX_TRANSPARENT
        user32.SetWindowLongW(wintypes.HWND(top_hwnd), GWL_EXSTYLE, new_style)
        user32.SetWindowPos(
            wintypes.HWND(top_hwnd),
            HWND_TOPMOST,
            0,
            0,
            0,
            0,
            SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE | SWP_FRAMECHANGED | SWP_SHOWWINDOW,
        )
        if exclude_from_capture:
            if not is_capture_exclusion_supported():
                logger.warning(
                    "WDA_EXCLUDEFROMCAPTURE requires Windows 10 2004 (build 19041+); overlay may appear in frames."
                )
                return False
            res = user32.SetWindowDisplayAffinity(
                wintypes.HWND(top_hwnd), wintypes.DWORD(WDA_EXCLUDEFROMCAPTURE)
            )
            excluded_ok = bool(res)
            if not excluded_ok:
                err = ctypes.get_last_error()
                logger.warning(
                    "SetWindowDisplayAffinity(WDA_EXCLUDEFROMCAPTURE) failed (err=%s); overlay may appear in captures.",
                    err,
                )
    except Exception as exc:
        logger.warning("set_window_click_through failed: %s", exc)
        return False
    return excluded_ok


def play_chime(kind: str) -> None:
    """Play a subtle non-blocking audio cue for fullscreen Start/Stop/Kill feedback."""

    def _beep() -> None:
        try:
            import winsound

            if kind == "start":
                winsound.Beep(880, 90)
            elif kind == "stop":
                winsound.Beep(520, 110)
            elif kind == "kill":
                winsound.Beep(360, 90)
                time.sleep(0.05)
                winsound.Beep(300, 120)
            elif kind == "alert":
                winsound.Beep(980, 110)
                time.sleep(0.05)
                winsound.Beep(740, 140)
                time.sleep(0.05)
                winsound.Beep(980, 160)
        except Exception:
            pass

    threading.Thread(target=_beep, name="EchoSightChime", daemon=True).start()


# ---------------------------------------------------------------------------
# Polling & Debounced Hotkey Utilities
# ---------------------------------------------------------------------------


def is_vk_down(vk: int) -> bool:
    """Return True if the virtual key is currently pressed."""
    return bool(user32.GetAsyncKeyState(vk) & 0x8000)


def poll_active_keys(keys: Sequence[KeySpec] = TRACKED_KEYS) -> tuple[str, ...]:
    """Poll all tracked keys and mouse buttons in deterministic canonical order."""
    return tuple(spec.name for spec in keys if is_vk_down(spec.vk))


class HotkeyWatcher:
    """Edge-triggered, debounced watcher for global F9 (toggle) and F10 (emergency kill)."""

    def __init__(
        self,
        toggle_vk: int = VK_F9,
        kill_vk: int = VK_F10,
        debounce_s: float = 0.35,
    ) -> None:
        self.toggle_vk = toggle_vk
        self.kill_vk = kill_vk
        self.debounce_s = debounce_s
        self._prev_toggle = is_vk_down(toggle_vk)
        self._prev_kill = is_vk_down(kill_vk)
        self._last_toggle_t = 0.0
        self._last_kill_t = 0.0

    def reset(self) -> None:
        """Sync current key state and start debounce window after a state transition."""
        now = time.perf_counter()
        self._prev_toggle = is_vk_down(self.toggle_vk)
        self._prev_kill = is_vk_down(self.kill_vk)
        self._last_toggle_t = now
        self._last_kill_t = now

    def poll(self) -> tuple[bool, bool]:
        """Return (toggle_pressed_edge, kill_is_down).

        F9 (toggle) is edge-triggered & debounced to prevent double-triggers.
        F10 (emergency kill-switch) is level-triggered with ZERO debounce so it is never missed.
        """
        now = time.perf_counter()
        cur_toggle = is_vk_down(self.toggle_vk)
        cur_kill = is_vk_down(self.kill_vk)

        toggle_edge = (
            cur_toggle
            and not self._prev_toggle
            and (now - self._last_toggle_t) >= self.debounce_s
        )
        if toggle_edge:
            self._last_toggle_t = now

        self._prev_toggle = cur_toggle
        self._prev_kill = cur_kill
        return toggle_edge, cur_kill

    def poll_idle(self) -> tuple[bool, bool]:
        """Return (toggle_pressed_edge, kill_pressed_edge) for idle polling without log flooding."""
        now = time.perf_counter()
        cur_toggle = is_vk_down(self.toggle_vk)
        cur_kill = is_vk_down(self.kill_vk)

        toggle_edge = (
            cur_toggle
            and not self._prev_toggle
            and (now - self._last_toggle_t) >= self.debounce_s
        )
        if toggle_edge:
            self._last_toggle_t = now

        kill_edge = cur_kill and not self._prev_kill
        if kill_edge:
            self._last_kill_t = now

        self._prev_toggle = cur_toggle
        self._prev_kill = cur_kill
        return toggle_edge, kill_edge


# ---------------------------------------------------------------------------
# Raw Mouse Listener (WM_INPUT on a hidden HWND_MESSAGE window)
# ---------------------------------------------------------------------------


_RAW_MOUSE_LOCK = threading.Lock()
_RAW_MOUSE_ACTIVE_COUNT = 0
_RAW_MOUSE_CLASS_COUNTER = itertools.count(1)


class RawMouseListener:
    """Captures raw relative mouse deltas (dX, dY, dZ) via Windows WM_INPUT.

    Guards against concurrent instances unregistering an active recorder's WM_INPUT sink.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._dx = 0
        self._dy = 0
        self._dz_raw = 0
        self._thread: threading.Thread | None = None
        self._hwnd: int | None = None
        self._ready = threading.Event()
        self._error: Exception | None = None
        self._wndproc_ref: WNDPROC | None = None
        self._registered = False

    @classmethod
    def is_any_active(cls) -> bool:
        with _RAW_MOUSE_LOCK:
            return _RAW_MOUSE_ACTIVE_COUNT > 0

    def start(self) -> None:
        global _RAW_MOUSE_ACTIVE_COUNT
        if self._thread is not None and self._thread.is_alive():
            return
        with _RAW_MOUSE_LOCK:
            if _RAW_MOUSE_ACTIVE_COUNT > 0:
                raise RuntimeError("A RawMouseListener is already active in this process.")
            _RAW_MOUSE_ACTIVE_COUNT += 1
            self._registered = True
        self._ready.clear()
        self._error = None
        self._thread = threading.Thread(
            target=self._run_message_loop, name="EchoSightRawMouse", daemon=True
        )
        self._thread.start()
        if not self._ready.wait(timeout=5.0):
            # Only release slot if thread already exited; otherwise stop() will clean up safely
            if self._thread is None or not self._thread.is_alive():
                self._release_slot()
            raise TimeoutError("Timed out starting Win32 RawMouseListener window.")
        if self._error is not None:
            if self._thread is not None:
                self._thread.join(timeout=2.0)
                if not self._thread.is_alive():
                    self._thread = None
            if self._thread is None:
                self._release_slot()
            raise self._error

    def _release_slot(self) -> None:
        global _RAW_MOUSE_ACTIVE_COUNT
        with _RAW_MOUSE_LOCK:
            if self._registered:
                _RAW_MOUSE_ACTIVE_COUNT = max(0, _RAW_MOUSE_ACTIVE_COUNT - 1)
                self._registered = False

    def stop(self) -> None:
        hwnd = self._hwnd
        if hwnd:
            user32.PostMessageW(hwnd, _WM_STOP_LOOP, 0, 0)
        still_alive = False
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            still_alive = self._thread.is_alive()
            if not still_alive:
                self._thread = None
        if not still_alive:
            self._hwnd = None
            self._release_slot()
        else:
            logger.warning("RawMouseListener thread did not exit within timeout; retaining active slot.")

    def reset_deltas(self) -> None:
        with self._lock:
            self._dx = 0
            self._dy = 0
            self._dz_raw = 0

    def pop_deltas(self) -> tuple[int, int, int]:
        """Atomically drain accumulated (dX, dY, dZ_notches) since last call."""
        with self._lock:
            dx = self._dx
            dy = self._dy
            dz_notches = int(self._dz_raw / WHEEL_DELTA) if self._dz_raw else 0
            self._dx = 0
            self._dy = 0
            self._dz_raw -= dz_notches * WHEEL_DELTA
            return dx, dy, dz_notches

    def _run_message_loop(self) -> None:
        hinstance = kernel32.GetModuleHandleW(None)
        seq = next(_RAW_MOUSE_CLASS_COUNTER)
        class_name = f"EchoSightRawMouseWnd_{id(self)}_{seq}_{time.monotonic_ns()}"
        class_registered = False
        raw_registered = False
        hwnd: int | None = None

        def wndproc(hwnd_arg: int, msg: int, wparam: int, lparam: int) -> int:
            if msg == WM_INPUT:
                self._handle_wm_input(lparam)
                return 0
            if msg == _WM_STOP_LOOP or msg == WM_DESTROY:
                user32.PostQuitMessage(0)
                return 0
            return user32.DefWindowProcW(hwnd_arg, msg, wparam, lparam)

        self._wndproc_ref = WNDPROC(wndproc)

        try:
            wc = WNDCLASSEXW()
            wc.cbSize = ctypes.sizeof(WNDCLASSEXW)
            wc.lpfnWndProc = self._wndproc_ref
            wc.hInstance = hinstance
            wc.lpszClassName = class_name

            if not user32.RegisterClassExW(ctypes.byref(wc)):
                err = ctypes.get_last_error()
                self._error = OSError(f"RegisterClassExW failed with error {err}")
                self._ready.set()
                return
            class_registered = True

            hwnd_message = ctypes.c_void_p(-3)
            hwnd = user32.CreateWindowExW(
                0, class_name, "EchoSightRawMouse", 0, 0, 0, 0, 0, hwnd_message, None, hinstance, None
            )
            if not hwnd:
                err = ctypes.get_last_error()
                self._error = OSError(f"CreateWindowExW failed with error {err}")
                self._ready.set()
                return

            rid = RAWINPUTDEVICE(
                usUsagePage=HID_USAGE_PAGE_GENERIC,
                usUsage=HID_USAGE_GENERIC_MOUSE,
                dwFlags=RIDEV_INPUTSINK,
                hwndTarget=hwnd,
            )
            if not user32.RegisterRawInputDevices(
                ctypes.byref(rid), 1, ctypes.sizeof(RAWINPUTDEVICE)
            ):
                err = ctypes.get_last_error()
                self._error = OSError(f"RegisterRawInputDevices failed with error {err}")
                self._ready.set()
                return
            raw_registered = True

            self._hwnd = hwnd
            self._ready.set()

            msg = wintypes.MSG()
            while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
                user32.TranslateMessage(ctypes.byref(msg))
                user32.DispatchMessageW(ctypes.byref(msg))
        finally:
            if raw_registered:
                rid_remove = RAWINPUTDEVICE(
                    usUsagePage=HID_USAGE_PAGE_GENERIC,
                    usUsage=HID_USAGE_GENERIC_MOUSE,
                    dwFlags=RIDEV_REMOVE,
                    hwndTarget=None,
                )
                user32.RegisterRawInputDevices(
                    ctypes.byref(rid_remove), 1, ctypes.sizeof(RAWINPUTDEVICE)
                )
            if hwnd:
                user32.DestroyWindow(hwnd)
            self._hwnd = None
            if class_registered:
                user32.UnregisterClassW(class_name, hinstance)
            # Only release the WNDPROC trampoline AFTER DestroyWindow + UnregisterClassW complete
            self._wndproc_ref = None

    def _handle_wm_input(self, lparam: int) -> None:
        size = wintypes.UINT(0)
        header_size = ctypes.sizeof(RAWINPUTHEADER)
        if user32.GetRawInputData(
            ctypes.c_void_p(lparam), RID_INPUT, None, ctypes.byref(size), header_size
        ) != 0:
            return
        if size.value < header_size:
            return

        buf = ctypes.create_string_buffer(size.value)
        written = user32.GetRawInputData(
            ctypes.c_void_p(lparam), RID_INPUT, buf, ctypes.byref(size), header_size
        )
        if written == 0xFFFFFFFF or written < header_size:
            return

        header = ctypes.cast(buf, ctypes.POINTER(RAWINPUTHEADER)).contents
        if header.dwType != RIM_TYPEMOUSE:
            return
        if written < ctypes.sizeof(RAWINPUT_MOUSE_PACKET):
            return

        packet = ctypes.cast(buf, ctypes.POINTER(RAWINPUT_MOUSE_PACKET)).contents
        mouse = packet.mouse
        dx = 0
        dy = 0
        dz_raw = 0
        if (mouse.usFlags & MOUSE_MOVE_ABSOLUTE) == 0:
            dx = int(mouse.lLastX)
            dy = int(mouse.lLastY)
        if mouse._u.buttons.usButtonFlags & RI_MOUSE_WHEEL:
            dz_raw = ctypes.c_short(mouse._u.buttons.usButtonData).value

        if dx or dy or dz_raw:
            with self._lock:
                self._dx += dx
                self._dy += dy
                self._dz_raw += dz_raw


# ---------------------------------------------------------------------------
# SendInput Playback Engine (Hardware Scan Codes + Relative Mouse)
# ---------------------------------------------------------------------------


def _build_key_input(spec: KeySpec, key_up: bool) -> INPUT:
    flags = KEYEVENTF_SCANCODE
    if spec.extended:
        flags |= KEYEVENTF_EXTENDEDKEY
    if key_up:
        flags |= KEYEVENTF_KEYUP
    inp = INPUT(type=INPUT_KEYBOARD)
    inp.ki = KEYBDINPUT(wVk=0, wScan=spec.scancode, dwFlags=flags, time=0, dwExtraInfo=0)
    return inp


def _build_mouse_button_input(spec: KeySpec, key_up: bool) -> INPUT:
    mouse_data = 0
    if spec.name == "LMB":
        flags = MOUSEEVENTF_LEFTUP if key_up else MOUSEEVENTF_LEFTDOWN
    elif spec.name == "RMB":
        flags = MOUSEEVENTF_RIGHTUP if key_up else MOUSEEVENTF_RIGHTDOWN
    elif spec.name == "MMB":
        flags = MOUSEEVENTF_MIDDLEUP if key_up else MOUSEEVENTF_MIDDLEDOWN
    elif spec.name == "X1":
        flags = MOUSEEVENTF_XUP if key_up else MOUSEEVENTF_XDOWN
        mouse_data = XBUTTON1
    elif spec.name == "X2":
        flags = MOUSEEVENTF_XUP if key_up else MOUSEEVENTF_XDOWN
        mouse_data = XBUTTON2
    else:
        raise ValueError(f"Unsupported mouse button: {spec.name}")

    inp = INPUT(type=INPUT_MOUSE)
    inp.mi = MOUSEINPUT(dx=0, dy=0, mouseData=mouse_data, dwFlags=flags, time=0, dwExtraInfo=0)
    return inp


def _build_mouse_move_input(dx: int, dy: int, dz_notches: int) -> INPUT:
    flags = 0
    mouse_data = 0
    if dx != 0 or dy != 0:
        flags |= MOUSEEVENTF_MOVE
    if dz_notches != 0:
        flags |= MOUSEEVENTF_WHEEL
        mouse_data = ctypes.c_uint32(int(dz_notches) * WHEEL_DELTA).value

    inp = INPUT(type=INPUT_MOUSE)
    inp.mi = MOUSEINPUT(
        dx=int(dx), dy=int(dy), mouseData=mouse_data, dwFlags=flags, time=0, dwExtraInfo=0
    )
    return inp


_INJECTOR_REGISTRY_LOCK = threading.Lock()
_ACTIVE_INJECTORS: set[InputInjector] = set()


class InputInjector:
    """User-mode SendInput dispatcher with thread-safe state tracking, partial-send recovery, and atexit safety."""

    def __init__(self, dry_run: bool = False) -> None:
        self.dry_run = dry_run
        self._lock = threading.Lock()
        self._held: set[str] = set()
        self._closing: bool = False
        self.last_dispatch_shortfall: int = 0
        with _INJECTOR_REGISTRY_LOCK:
            _ACTIVE_INJECTORS.add(self)

    @property
    def held_keys(self) -> frozenset[str]:
        with self._lock:
            return frozenset(self._held)

    def apply_tick(
        self,
        dx: int,
        dy: int,
        dz_notches: int,
        target_keys: Iterable[str],
    ) -> int:
        with self._lock:
            desired = {k for k in target_keys if k in KEY_BY_NAME}
            to_release = self._held - desired
            to_press = desired - self._held

            # Each entry: (INPUT, key_name_or_None, is_key_up)
            staged: list[tuple[INPUT, str | None, bool]] = []
            if dx != 0 or dy != 0 or dz_notches != 0:
                staged.append((_build_mouse_move_input(dx, dy, dz_notches), None, False))

            for name in sorted(to_release):
                spec = KEY_BY_NAME[name]
                inp = (
                    _build_mouse_button_input(spec, key_up=True)
                    if spec.is_mouse
                    else _build_key_input(spec, key_up=True)
                )
                staged.append((inp, name, True))

            for name in sorted(to_press):
                spec = KEY_BY_NAME[name]
                inp = (
                    _build_mouse_button_input(spec, key_up=False)
                    if spec.is_mouse
                    else _build_key_input(spec, key_up=False)
                )
                staged.append((inp, name, False))

            if not staged:
                self.last_dispatch_shortfall = 0
                return 0

            if self.dry_run:
                self._held = desired
                self.last_dispatch_shortfall = 0
                return len(staged)

            events = [item[0] for item in staged]
            sent = max(0, min(len(events), self._dispatch(events)))
            self.last_dispatch_shortfall = max(0, len(events) - sent)

            # Only commit state transitions for events that SendInput actually accepted.
            # Failed key-downs are NOT added; failed key-ups STAY in _held so they are retried.
            for _inp, key_name, is_key_up in staged[:sent]:
                if key_name is None:
                    continue
                if is_key_up:
                    self._held.discard(key_name)
                else:
                    self._held.add(key_name)
            return sent

    def _try_release_all(
        self,
        *,
        non_blocking: bool = False,
        timeout: float | None = None,
    ) -> tuple[bool, int]:
        if non_blocking:
            acquired = self._lock.acquire(blocking=False)
        elif timeout is not None:
            acquired = self._lock.acquire(timeout=timeout)
        else:
            acquired = self._lock.acquire()
        if not acquired:
            return False, 0
        try:
            if not self._held:
                self.last_dispatch_shortfall = 0
                return True, 0
            staged: list[tuple[INPUT, str]] = []
            for name in sorted(self._held):
                spec = KEY_BY_NAME[name]
                inp = (
                    _build_mouse_button_input(spec, key_up=True)
                    if spec.is_mouse
                    else _build_key_input(spec, key_up=True)
                )
                staged.append((inp, name))

            if self.dry_run:
                self._held.clear()
                self.last_dispatch_shortfall = 0
                return True, len(staged)

            events = [item[0] for item in staged]
            sent = max(0, min(len(events), self._dispatch(events)))
            self.last_dispatch_shortfall = max(0, len(events) - sent)

            for _inp, key_name in staged[:sent]:
                self._held.discard(key_name)
            return True, sent
        finally:
            self._lock.release()

    def release_all(self, non_blocking: bool = False) -> int:
        _acquired, sent = self._try_release_all(non_blocking=non_blocking)
        return sent

    def close(self) -> None:
        self._closing = True
        self.release_all()
        remaining = len(self.held_keys)
        if remaining == 0:
            with _INJECTOR_REGISTRY_LOCK:
                _ACTIVE_INJECTORS.discard(self)
        else:
            logger.warning(
                "InputInjector.close() left %d held key(s); keeping registered for retry.",
                remaining,
            )
            release_all_active_injectors(force_os_poll=True)

    @staticmethod
    def _dispatch(events: Sequence[INPUT]) -> int:
        arr = (INPUT * len(events))(*events)
        return int(user32.SendInput(len(events), arr, ctypes.sizeof(INPUT)))


def release_all_active_injectors(
    force_os_poll: bool = False,
    *,
    non_blocking: bool = False,
    lock_timeout: float | None = None,
) -> int:
    """Release all keys held by any active InputInjector (and optionally any OS-down tracked keys)."""
    total = 0
    contended = False
    if non_blocking:
        reg_acquired = _INJECTOR_REGISTRY_LOCK.acquire(blocking=False)
    elif lock_timeout is not None:
        reg_acquired = _INJECTOR_REGISTRY_LOCK.acquire(timeout=lock_timeout)
    else:
        reg_acquired = _INJECTOR_REGISTRY_LOCK.acquire()

    if reg_acquired:
        try:
            injectors = list(_ACTIVE_INJECTORS)
        finally:
            _INJECTOR_REGISTRY_LOCK.release()
    else:
        injectors = []
        contended = True

    to_discard: list[InputInjector] = []
    for inj in injectors:
        try:
            ok, sent = inj._try_release_all(non_blocking=non_blocking, timeout=lock_timeout)
            if not ok:
                contended = True
            else:
                total += sent
                if inj._closing and not inj.held_keys:
                    to_discard.append(inj)
        except Exception:
            pass

    if to_discard:
        if non_blocking:
            cleanup_ok = _INJECTOR_REGISTRY_LOCK.acquire(blocking=False)
        elif lock_timeout is not None:
            cleanup_ok = _INJECTOR_REGISTRY_LOCK.acquire(timeout=lock_timeout)
        else:
            cleanup_ok = _INJECTOR_REGISTRY_LOCK.acquire()
        if cleanup_ok:
            try:
                for inj in to_discard:
                    _ACTIVE_INJECTORS.discard(inj)
            finally:
                _INJECTOR_REGISTRY_LOCK.release()

    if force_os_poll or contended:
        events: list[INPUT] = []
        for spec in TRACKED_KEYS:
            if is_vk_down(spec.vk):
                events.append(
                    _build_mouse_button_input(spec, key_up=True)
                    if spec.is_mouse
                    else _build_key_input(spec, key_up=True)
                )
        if events:
            total += InputInjector._dispatch(events)
    return total


def _on_console_ctrl(_ctrl_type: int) -> bool:
    try:
        release_all_active_injectors(lock_timeout=1.5)
    except Exception:
        pass
    # Return False so default Windows console/signal termination continues
    return False


# Keep module-level reference alive so ctypes callback is never garbage-collected
_CONSOLE_CTRL_HANDLER_REF = HANDLER_ROUTINE(_on_console_ctrl)


def _install_process_safety_handlers() -> None:
    atexit.register(release_all_active_injectors)
    if sys.platform == "win32":
        try:
            kernel32.SetConsoleCtrlHandler(_CONSOLE_CTRL_HANDLER_REF, True)
        except Exception:
            pass
    if threading.current_thread() is threading.main_thread():
        for sig_name in ("SIGTERM", "SIGINT"):
            sig = getattr(signal, sig_name, None)
            if sig is None:
                continue
            try:
                prev_handler = signal.getsignal(sig)

                def _make_handler(previous: object, sig_num: int):
                    def _handler(signum: int, frame: object) -> None:
                        try:
                            release_all_active_injectors(force_os_poll=False, non_blocking=True)
                        except Exception:
                            pass
                        if callable(previous):
                            previous(signum, frame)
                        elif previous == signal.SIG_DFL:
                            raise SystemExit(128 + sig_num)

                    return _handler

                if prev_handler != signal.SIG_IGN:
                    signal.signal(sig, _make_handler(prev_handler, int(sig)))
            except Exception:
                pass


_install_process_safety_handlers()


def sleep_until(target_monotonic: float) -> None:
    """High-precision sleep + short spin wait for low-drift 30 Hz timing on Windows."""
    remaining = target_monotonic - time.perf_counter()
    if remaining > 0.004:
        time.sleep(remaining - 0.002)
    while time.perf_counter() < target_monotonic:
        pass
