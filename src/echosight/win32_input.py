"""Pure user-mode Windows input capture (WM_INPUT + GetAsyncKeyState), injection (SendInput),
DPI awareness, dark title bar, click-through overlay styling, and audio chimes.

No kernel drivers, no game hooks, strictly standard Win32 user-space APIs.
"""

from __future__ import annotations

import atexit
import contextlib
import ctypes
import itertools
import logging
import signal
import sys
import threading
import time
from collections import deque
from collections.abc import Callable, Iterable, Iterator, Sequence
from ctypes import wintypes

from echosight.keys import KEY_BY_NAME, KEY_BY_VK, TRACKED_KEYS, KeySpec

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
RIM_TYPEKEYBOARD = 1
RIDEV_INPUTSINK = 0x00000100
RIDEV_REMOVE = 0x00000001
HID_USAGE_PAGE_GENERIC = 0x01
HID_USAGE_GENERIC_MOUSE = 0x02
HID_USAGE_GENERIC_KEYBOARD = 0x06
MOUSE_MOVE_ABSOLUTE = 0x01
RI_MOUSE_LEFT_BUTTON_DOWN = 0x0001
RI_MOUSE_LEFT_BUTTON_UP = 0x0002
RI_MOUSE_RIGHT_BUTTON_DOWN = 0x0004
RI_MOUSE_RIGHT_BUTTON_UP = 0x0008
RI_MOUSE_MIDDLE_BUTTON_DOWN = 0x0010
RI_MOUSE_MIDDLE_BUTTON_UP = 0x0020
RI_MOUSE_BUTTON_4_DOWN = 0x0040
RI_MOUSE_BUTTON_4_UP = 0x0080
RI_MOUSE_BUTTON_5_DOWN = 0x0100
RI_MOUSE_BUTTON_5_UP = 0x0200
RI_MOUSE_WHEEL = 0x0400
RI_KEY_BREAK = 0x0001
RI_KEY_E0 = 0x0002
RI_KEY_E1 = 0x0004
CURSOR_SHOWING = 0x00000001
SPI_GETMOUSESPEED = 0x0070
SPI_GETWHEELSCROLLLINES = 0x0068

_RI_MOUSE_BUTTON_MAP: tuple[tuple[int, str, bool], ...] = (
    (RI_MOUSE_LEFT_BUTTON_DOWN, "LMB", True),
    (RI_MOUSE_LEFT_BUTTON_UP, "LMB", False),
    (RI_MOUSE_RIGHT_BUTTON_DOWN, "RMB", True),
    (RI_MOUSE_RIGHT_BUTTON_UP, "RMB", False),
    (RI_MOUSE_MIDDLE_BUTTON_DOWN, "MMB", True),
    (RI_MOUSE_MIDDLE_BUTTON_UP, "MMB", False),
    (RI_MOUSE_BUTTON_4_DOWN, "X1", True),
    (RI_MOUSE_BUTTON_4_UP, "X1", False),
    (RI_MOUSE_BUTTON_5_DOWN, "X2", True),
    (RI_MOUSE_BUTTON_5_UP, "X2", False),
)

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


# KeySpec, TRACKED_KEYS, KEY_BY_NAME, KEY_BY_VK are imported from pure-Python echosight.keys
_SCANCODE_TO_KEY_NAME: dict[tuple[int, bool], str] = {
    (spec.scancode, spec.extended): spec.name
    for spec in TRACKED_KEYS
    if not spec.is_mouse and spec.scancode > 0
}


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


class RAWKEYBOARD(ctypes.Structure):
    _fields_ = [
        ("MakeCode", wintypes.USHORT),
        ("Flags", wintypes.USHORT),
        ("Reserved", wintypes.USHORT),
        ("VKey", wintypes.USHORT),
        ("Message", wintypes.UINT),
        ("ExtraInformation", wintypes.ULONG),
    ]


class RAWINPUT_KEYBOARD_PACKET(ctypes.Structure):
    _fields_ = [
        ("header", RAWINPUTHEADER),
        ("keyboard", RAWKEYBOARD),
    ]


class CURSORINFO(ctypes.Structure):
    _fields_ = [
        ("cbSize", wintypes.DWORD),
        ("flags", wintypes.DWORD),
        ("hCursor", ctypes.c_void_p),
        ("ptScreenPos", wintypes.POINT),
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
try:
    winmm = ctypes.WinDLL("winmm", use_last_error=True)
except OSError:
    winmm = None  # type: ignore[assignment]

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

if winmm is not None and hasattr(winmm, "timeBeginPeriod"):
    winmm.timeBeginPeriod.argtypes = [wintypes.UINT]
    winmm.timeBeginPeriod.restype = wintypes.UINT
    winmm.timeEndPeriod.argtypes = [wintypes.UINT]
    winmm.timeEndPeriod.restype = wintypes.UINT


_HIGH_RES_TIMER_LOCK = threading.Lock()
_HIGH_RES_TIMER_REFS: dict[int, int] = {}


@contextlib.contextmanager
def high_res_timer(period_ms: int = 1) -> Iterator[bool]:
    """Request Windows 1 ms multimedia timer resolution (`timeBeginPeriod`) for low-jitter 30 Hz loops.

    Ref-counted per period so concurrent services share a single `timeBeginPeriod`/`timeEndPeriod` pair.
    """
    period = max(1, int(period_ms))
    if sys.platform != "win32" or winmm is None or not hasattr(winmm, "timeBeginPeriod"):
        yield False
        return
    acquired = False
    with _HIGH_RES_TIMER_LOCK:
        count = _HIGH_RES_TIMER_REFS.get(period, 0)
        if count == 0:
            try:
                if int(winmm.timeBeginPeriod(period)) == 0:
                    _HIGH_RES_TIMER_REFS[period] = 1
                    acquired = True
            except Exception:
                acquired = False
        else:
            _HIGH_RES_TIMER_REFS[period] = count + 1
            acquired = True
    try:
        yield acquired
    finally:
        if acquired:
            with _HIGH_RES_TIMER_LOCK:
                rem = _HIGH_RES_TIMER_REFS.get(period, 0) - 1
                if rem <= 0:
                    _HIGH_RES_TIMER_REFS.pop(period, None)
                    try:
                        winmm.timeEndPeriod(period)
                    except Exception:
                        pass
                else:
                    _HIGH_RES_TIMER_REFS[period] = rem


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

    def __init__(
        self,
        *,
        on_key_edge: Callable[[str, bool, float], None] | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self._dx = 0
        self._dy = 0
        self._dz_raw = 0
        self._input_edges: deque[dict[str, object]] = deque(maxlen=512)
        self._pressed_keys: set[str] = set()
        self._on_key_edge = on_key_edge
        self._raw_buf = ctypes.create_string_buffer(256)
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
            self._input_edges.clear()
            self._pressed_keys.clear()

    def pop_input_edges(self) -> list[dict[str, object]]:
        """Atomically drain edge-timestamped WM_INPUT key/button events since last call."""
        with self._lock:
            if not self._input_edges:
                return []
            out = list(self._input_edges)
            self._input_edges.clear()
            return out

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

            rids = (RAWINPUTDEVICE * 2)(
                RAWINPUTDEVICE(
                    usUsagePage=HID_USAGE_PAGE_GENERIC,
                    usUsage=HID_USAGE_GENERIC_MOUSE,
                    dwFlags=RIDEV_INPUTSINK,
                    hwndTarget=hwnd,
                ),
                RAWINPUTDEVICE(
                    usUsagePage=HID_USAGE_PAGE_GENERIC,
                    usUsage=HID_USAGE_GENERIC_KEYBOARD,
                    dwFlags=RIDEV_INPUTSINK,
                    hwndTarget=hwnd,
                ),
            )
            if not user32.RegisterRawInputDevices(
                rids, 2, ctypes.sizeof(RAWINPUTDEVICE)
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
                rids_remove = (RAWINPUTDEVICE * 2)(
                    RAWINPUTDEVICE(
                        usUsagePage=HID_USAGE_PAGE_GENERIC,
                        usUsage=HID_USAGE_GENERIC_MOUSE,
                        dwFlags=RIDEV_REMOVE,
                        hwndTarget=None,
                    ),
                    RAWINPUTDEVICE(
                        usUsagePage=HID_USAGE_PAGE_GENERIC,
                        usUsage=HID_USAGE_GENERIC_KEYBOARD,
                        dwFlags=RIDEV_REMOVE,
                        hwndTarget=None,
                    ),
                )
                user32.RegisterRawInputDevices(
                    rids_remove, 2, ctypes.sizeof(RAWINPUTDEVICE)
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

        if size.value > len(self._raw_buf):
            self._raw_buf = ctypes.create_string_buffer(size.value)
        buf = self._raw_buf
        written = user32.GetRawInputData(
            ctypes.c_void_p(lparam), RID_INPUT, buf, ctypes.byref(size), header_size
        )
        if written == 0xFFFFFFFF or written < header_size:
            return

        now_mono = time.perf_counter()
        header = ctypes.cast(buf, ctypes.POINTER(RAWINPUTHEADER)).contents
        if header.dwType == RIM_TYPEMOUSE:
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
            bflags = int(mouse._u.buttons.usButtonFlags)
            if bflags & RI_MOUSE_WHEEL:
                dz_raw = ctypes.c_short(mouse._u.buttons.usButtonData).value

            edges: list[tuple[str, bool]] = []
            if bflags:
                for flag_bit, btn_name, is_down in _RI_MOUSE_BUTTON_MAP:
                    if bflags & flag_bit:
                        edges.append((btn_name, is_down))

            if dx or dy or dz_raw or edges:
                with self._lock:
                    self._dx += dx
                    self._dy += dy
                    self._dz_raw += dz_raw
                    for btn_name, is_down in edges:
                        self._input_edges.append(
                            {"t_mono": now_mono, "key": btn_name, "state": "down" if is_down else "up"}
                        )
                if edges and self._on_key_edge is not None:
                    for btn_name, is_down in edges:
                        try:
                            self._on_key_edge(btn_name, is_down, now_mono)
                        except Exception:
                            pass
            return

        if header.dwType == RIM_TYPEKEYBOARD:
            if written < ctypes.sizeof(RAWINPUT_KEYBOARD_PACKET):
                return
            kpacket = ctypes.cast(buf, ctypes.POINTER(RAWINPUT_KEYBOARD_PACKET)).contents
            kb = kpacket.keyboard
            # Filter synthetic/unmapped VKey==0xFF and Pause/Break E1 prefix (L-8)
            if int(kb.VKey) == 0xFF or (kb.Flags & RI_KEY_E1):
                return
            is_down = (kb.Flags & RI_KEY_BREAK) == 0
            is_ext = (kb.Flags & RI_KEY_E0) != 0
            key_name = _SCANCODE_TO_KEY_NAME.get((int(kb.MakeCode), is_ext))
            if key_name is None:
                spec = KEY_BY_VK.get(int(kb.VKey))
                if spec is not None and not spec.is_mouse:
                    key_name = spec.name
            if key_name is not None:
                # Filter OS keyboard auto-repeat so toggle-mode PTT fires only on real transitions (H-4)
                with self._lock:
                    if is_down:
                        if key_name in self._pressed_keys:
                            return
                        self._pressed_keys.add(key_name)
                    else:
                        self._pressed_keys.discard(key_name)
                    self._input_edges.append(
                        {"t_mono": now_mono, "key": key_name, "state": "down" if is_down else "up"}
                    )
                if self._on_key_edge is not None:
                    try:
                        self._on_key_edge(key_name, is_down, now_mono)
                    except Exception:
                        pass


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



# ---------------------------------------------------------------------------
# Raw Capture Fidelity Helpers (Cursor, Foreground Window, OS Calibration)
# Strictly user-mode, read-only Win32 APIs (zero OpenProcess calls).
# ---------------------------------------------------------------------------


# Explicit x64-safe ctypes prototypes for fidelity Win32 calls (H-7)
user32.GetCursorInfo.argtypes = [ctypes.POINTER(CURSORINFO)]
user32.GetCursorInfo.restype = wintypes.BOOL

user32.GetCursorPos.argtypes = [ctypes.POINTER(wintypes.POINT)]
user32.GetCursorPos.restype = wintypes.BOOL

user32.GetForegroundWindow.argtypes = []
user32.GetForegroundWindow.restype = wintypes.HWND

user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
user32.GetWindowTextW.restype = ctypes.c_int

user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
user32.GetWindowThreadProcessId.restype = wintypes.DWORD


def get_foreground_hwnd() -> int:
    """Return the current foreground HWND as an integer (0 if none)."""
    try:
        hwnd = user32.GetForegroundWindow()
        return int(hwnd) if hwnd else 0
    except Exception:
        return 0


def get_cursor_state() -> dict[str, int | bool]:
    """Return absolute desktop cursor position and visibility via GetCursorInfo / GetCursorPos."""
    ci = CURSORINFO()
    ci.cbSize = ctypes.sizeof(CURSORINFO)
    try:
        if user32.GetCursorInfo(ctypes.byref(ci)):
            return {
                "cursor_x": int(ci.ptScreenPos.x),
                "cursor_y": int(ci.ptScreenPos.y),
                "cursor_visible": bool(ci.flags & CURSOR_SHOWING),
            }
    except Exception:
        pass
    pt = wintypes.POINT()
    try:
        if user32.GetCursorPos(ctypes.byref(pt)):
            return {"cursor_x": int(pt.x), "cursor_y": int(pt.y), "cursor_visible": True}
    except Exception:
        pass
    return {"cursor_x": 0, "cursor_y": 0, "cursor_visible": False}


_QDC_ONLY_ACTIVE_PATHS = 0x00000002
_DISPLAYCONFIG_DEVICE_INFO_GET_ADVANCED_COLOR_INFO = 9
_DISPLAYCONFIG_DEVICE_INFO_GET_ADVANCED_COLOR_INFO_2 = 15


class _LUID(ctypes.Structure):
    _fields_ = [("LowPart", wintypes.DWORD), ("HighPart", wintypes.LONG)]


class _DISPLAYCONFIG_RATIONAL(ctypes.Structure):
    _fields_ = [("Numerator", ctypes.c_uint32), ("Denominator", ctypes.c_uint32)]


class _DISPLAYCONFIG_PATH_SOURCE_INFO(ctypes.Structure):
    _fields_ = [
        ("adapterId", _LUID),
        ("id", ctypes.c_uint32),
        ("modeInfoIdx", ctypes.c_uint32),
        ("statusFlags", ctypes.c_uint32),
    ]


class _DISPLAYCONFIG_PATH_TARGET_INFO(ctypes.Structure):
    _fields_ = [
        ("adapterId", _LUID),
        ("id", ctypes.c_uint32),
        ("modeInfoIdx", ctypes.c_uint32),
        ("outputTechnology", ctypes.c_uint32),
        ("rotation", ctypes.c_uint32),
        ("scaling", ctypes.c_uint32),
        ("refreshRate", _DISPLAYCONFIG_RATIONAL),
        ("scanLineOrdering", ctypes.c_uint32),
        ("targetAvailable", wintypes.BOOL),
        ("statusFlags", ctypes.c_uint32),
    ]


class _DISPLAYCONFIG_PATH_INFO(ctypes.Structure):
    _fields_ = [
        ("sourceInfo", _DISPLAYCONFIG_PATH_SOURCE_INFO),
        ("targetInfo", _DISPLAYCONFIG_PATH_TARGET_INFO),
        ("flags", ctypes.c_uint32),
    ]


class _DISPLAYCONFIG_MODE_INFO_RAW(ctypes.Structure):
    _fields_ = [("raw", ctypes.c_byte * 64)]


class _DISPLAYCONFIG_DEVICE_INFO_HEADER(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_uint32),
        ("size", ctypes.c_uint32),
        ("adapterId", _LUID),
        ("id", ctypes.c_uint32),
    ]


class _DISPLAYCONFIG_GET_ADVANCED_COLOR_INFO(ctypes.Structure):
    _fields_ = [
        ("header", _DISPLAYCONFIG_DEVICE_INFO_HEADER),
        ("value", ctypes.c_uint32),
        ("colorEncoding", ctypes.c_uint32),
        ("bitsPerColorChannel", ctypes.c_uint32),
    ]


class _DISPLAYCONFIG_GET_ADVANCED_COLOR_INFO_2(ctypes.Structure):
    _fields_ = [
        ("header", _DISPLAYCONFIG_DEVICE_INFO_HEADER),
        ("value", ctypes.c_uint32),
        ("colorEncoding", ctypes.c_uint32),
        ("bitsPerColorChannel", ctypes.c_uint32),
        ("activeColorMode", ctypes.c_uint32),  # 0=SDR, 1=WCG/ACM, 2=HDR
    ]


if hasattr(user32, "GetDisplayConfigBufferSizes"):
    user32.GetDisplayConfigBufferSizes.argtypes = [
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
    ]
    user32.GetDisplayConfigBufferSizes.restype = wintypes.LONG

if hasattr(user32, "QueryDisplayConfig"):
    user32.QueryDisplayConfig.argtypes = [
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    user32.QueryDisplayConfig.restype = wintypes.LONG

if hasattr(user32, "DisplayConfigGetDeviceInfo"):
    user32.DisplayConfigGetDeviceInfo.argtypes = [ctypes.c_void_p]
    user32.DisplayConfigGetDeviceInfo.restype = wintypes.LONG


def get_display_hdr_state(monitor_idx: int = 0) -> dict[str, object]:
    """Query active Windows display HDR state via read-only DisplayConfig user-mode APIs.

    Returns a JSON-serializable dict with `hdr_enabled`, `any_hdr_enabled`, `hdr_supported`,
    `bits_per_channel`, and per-monitor entries. Returns `hdr_enabled=None` if unavailable.
    """
    unknown: dict[str, object] = {
        "hdr_enabled": None,
        "any_hdr_enabled": None,
        "hdr_supported": None,
        "bits_per_channel": None,
        "monitor_idx": int(monitor_idx),
        "monitors": [],
    }
    if sys.platform != "win32":
        return unknown
    try:
        n_paths = ctypes.c_uint32(0)
        n_modes = ctypes.c_uint32(0)
        rc = user32.GetDisplayConfigBufferSizes(
            _QDC_ONLY_ACTIVE_PATHS, ctypes.byref(n_paths), ctypes.byref(n_modes)
        )
        if rc != 0 or n_paths.value == 0:
            return unknown

        paths = (_DISPLAYCONFIG_PATH_INFO * n_paths.value)()
        modes = (_DISPLAYCONFIG_MODE_INFO_RAW * max(1, n_modes.value))()
        rc = user32.QueryDisplayConfig(
            _QDC_ONLY_ACTIVE_PATHS,
            ctypes.byref(n_paths),
            paths,
            ctypes.byref(n_modes),
            modes,
            None,
        )
        if rc != 0 or n_paths.value == 0:
            return unknown

        monitors: list[dict[str, object]] = []
        for idx in range(int(n_paths.value)):
            target = paths[idx].targetInfo
            # Prefer Win11 24H2+ GET_ADVANCED_COLOR_INFO_2 (distinguishes HDR from WCG/ACM)
            info2 = _DISPLAYCONFIG_GET_ADVANCED_COLOR_INFO_2()
            info2.header.type = _DISPLAYCONFIG_DEVICE_INFO_GET_ADVANCED_COLOR_INFO_2
            info2.header.size = ctypes.sizeof(info2)
            info2.header.adapterId = target.adapterId
            info2.header.id = target.id
            if user32.DisplayConfigGetDeviceInfo(ctypes.byref(info2)) == 0:
                val2 = int(info2.value)
                mode = int(info2.activeColorMode)
                monitors.append(
                    {
                        "index": idx,
                        "hdr_enabled": mode == 2,
                        "hdr_supported": bool(val2 & (1 << 4)) or bool(val2 & 1),
                        "wide_color_active": mode == 1,
                        "bits_per_channel": int(info2.bitsPerColorChannel),
                        "active_color_mode": ("SDR", "WCG", "HDR")[mode] if mode in (0, 1, 2) else str(mode),
                    }
                )
                continue

            # Fallback for Win10 / pre-24H2 Win11
            info1 = _DISPLAYCONFIG_GET_ADVANCED_COLOR_INFO()
            info1.header.type = _DISPLAYCONFIG_DEVICE_INFO_GET_ADVANCED_COLOR_INFO
            info1.header.size = ctypes.sizeof(info1)
            info1.header.adapterId = target.adapterId
            info1.header.id = target.id
            if user32.DisplayConfigGetDeviceInfo(ctypes.byref(info1)) == 0:
                val1 = int(info1.value)
                hdr_en = bool(val1 & 2) and not bool(val1 & 8)
                monitors.append(
                    {
                        "index": idx,
                        "hdr_enabled": hdr_en,
                        "hdr_supported": bool(val1 & 1),
                        "wide_color_active": bool(val1 & 4),
                        "bits_per_channel": int(info1.bitsPerColorChannel),
                        "active_color_mode": "HDR" if hdr_en else "SDR",
                    }
                )

        if not monitors:
            return unknown

        sel_idx = int(monitor_idx) if 0 <= int(monitor_idx) < len(monitors) else 0
        sel = monitors[sel_idx]
        return {
            "hdr_enabled": bool(sel["hdr_enabled"]),
            "any_hdr_enabled": any(bool(m["hdr_enabled"]) for m in monitors),
            "hdr_supported": bool(sel["hdr_supported"]),
            "bits_per_channel": int(sel["bits_per_channel"]),
            "monitor_idx": sel_idx,
            "monitors": monitors,
        }
    except Exception:
        return unknown


class ForegroundWindowCache:
    """Thread-safe HWND/PID cache for `get_foreground_window_info()` avoiding per-tick process snapshots.

    Caches `(hwnd, pid) -> exe` for `refresh_ttl_s` seconds (default 10 s for PID-recycle safety)
    while still reading `GetForegroundWindow`, `GetWindowThreadProcessId`, and `GetWindowTextW`
    directly (~5 us) so alt-tabs and window title changes are detected immediately.
    """

    def __init__(
        self,
        *,
        refresh_ttl_s: float = 10.0,
        process_map_fn: Callable[[], dict[int, str]] | None = None,
    ) -> None:
        self.refresh_ttl_s = max(0.5, float(refresh_ttl_s))
        self._process_map_fn = process_map_fn
        self._lock = threading.Lock()
        self._cached_hwnd: int = 0
        self._cached_pid: int = 0
        self._cached_exe: str = ""
        self._cached_ts: float = 0.0

    def invalidate(self) -> None:
        with self._lock:
            self._cached_hwnd = 0
            self._cached_pid = 0
            self._cached_exe = ""
            self._cached_ts = 0.0

    def _lookup_exe(self, pid_val: int) -> str:
        if self._process_map_fn is not None:
            return self._process_map_fn().get(pid_val, "")
        from echosight.safety_guard import _list_running_process_map

        return _list_running_process_map().get(pid_val, "")

    def get(self, pid_to_exe: dict[int, str] | None = None) -> dict[str, str]:
        title = ""
        exe = ""
        try:
            hwnd = user32.GetForegroundWindow()
            hwnd_int = int(hwnd) if hwnd else 0
            if hwnd_int:
                buf = ctypes.create_unicode_buffer(256)
                length = user32.GetWindowTextW(hwnd, buf, 256)
                if length > 0:
                    title = buf.value.strip()
                pid = wintypes.DWORD(0)
                user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
                pid_val = int(pid.value)
                if pid_val > 0:
                    if pid_to_exe is not None and pid_val in pid_to_exe:
                        exe = pid_to_exe[pid_val]
                    else:
                        now = time.perf_counter()
                        with self._lock:
                            if (
                                hwnd_int == self._cached_hwnd
                                and pid_val == self._cached_pid
                                and (now - self._cached_ts) < self.refresh_ttl_s
                            ):
                                return {"title": title, "exe": self._cached_exe}
                        exe = self._lookup_exe(pid_val)
                        with self._lock:
                            self._cached_hwnd = hwnd_int
                            self._cached_pid = pid_val
                            self._cached_exe = exe
                            self._cached_ts = now
        except Exception:
            pass
        return {"title": title, "exe": exe}


_DEFAULT_FG_WINDOW_CACHE = ForegroundWindowCache()


def get_foreground_window_info(
    pid_to_exe: dict[int, str] | None = None,
    *,
    use_cache: bool = True,
) -> dict[str, str]:
    """Return foreground window title and process exe name using read-only Win32 APIs (zero OpenProcess)."""
    if use_cache and pid_to_exe is None:
        return _DEFAULT_FG_WINDOW_CACHE.get()
    title = ""
    exe = ""
    try:
        hwnd = user32.GetForegroundWindow()
        if hwnd:
            buf = ctypes.create_unicode_buffer(256)
            length = user32.GetWindowTextW(hwnd, buf, 256)
            if length > 0:
                title = buf.value.strip()
            pid = wintypes.DWORD(0)
            user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
            pid_val = int(pid.value)
            if pid_val > 0:
                if pid_to_exe is not None and pid_val in pid_to_exe:
                    exe = pid_to_exe[pid_val]
                else:
                    from echosight.safety_guard import _list_running_process_map

                    exe = _list_running_process_map().get(pid_val, "")
    except Exception:
        pass
    return {"title": title, "exe": exe}


def get_os_calibration_meta(monitor_idx: int = 0) -> dict[str, object]:
    """Capture OS pointer speed, wheel lines, EPP status, system DPI, and HDR state for session meta.json."""
    mouse_speed = 10
    wheel_lines = 3
    try:
        val = ctypes.c_int(0)
        if user32.SystemParametersInfoW(SPI_GETMOUSESPEED, 0, ctypes.byref(val), 0):
            mouse_speed = int(val.value)
    except Exception:
        pass
    try:
        val_w = ctypes.c_uint(0)
        if user32.SystemParametersInfoW(SPI_GETWHEELSCROLLLINES, 0, ctypes.byref(val_w), 0):
            wheel_lines = int(val_w.value)
    except Exception:
        pass
    dpi_pct = 100
    try:
        dpi_pct = int(round((user32.GetDpiForSystem() / 96.0) * 100.0))
    except Exception:
        pass
    epp = False
    try:
        epp = bool(is_enhance_pointer_precision_enabled())
    except Exception:
        pass
    hdr_state = get_display_hdr_state(monitor_idx=monitor_idx)
    return {
        "mouse_speed": mouse_speed,
        "wheel_scroll_lines": wheel_lines,
        "enhance_pointer_precision": epp,
        "dpi_scale_pct": dpi_pct,
        "hdr_enabled": hdr_state.get("hdr_enabled"),
        "display_hdr": hdr_state,
    }
