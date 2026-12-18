"""Quick local environment verification for EchoSight // Control Hub (Windows, user-mode only)."""

from __future__ import annotations

import ctypes
import sys
from pathlib import Path

from echosight.capture_audio import list_wasapi_loopback_devices
from echosight.capture_video import ScreenCapturer
from echosight.config import CaptureConfig, safe_disk_usage_gb
from echosight.win32_input import (
    INPUT,
    RawMouseListener,
    enable_dpi_awareness,
    get_display_scaling_percent,
    is_capture_exclusion_supported,
    is_enhance_pointer_precision_enabled,
)


def main() -> int:
    enable_dpi_awareness()
    cfg = CaptureConfig()
    failed = False
    print("=== EchoSight // Control Hub Environment Check ===")

    # 1. Storage drive check
    anchor = Path(cfg.raw_data_root.drive + "\\") if cfg.raw_data_root.drive else Path.home()
    usage = safe_disk_usage_gb(cfg.raw_data_root)
    if usage is not None:
        free_gb, total_gb = usage
        print(f"[OK]   Drive {anchor} {free_gb:.1f} GB free / {total_gb:.1f} GB total (raw root: {cfg.raw_data_root})")
    else:
        print(f"[WARN] Drive {anchor} unavailable! Configure Raw Storage Folder in EchoSight Hub.")

    # 2. Windows DPI scaling check
    scaling = get_display_scaling_percent()
    status = "OK" if scaling == 100 else "WARN"
    print(f"[{status:4s}] Windows Display Scaling: {scaling}% (target: 100%)")

    # 3. Enhance pointer precision check
    epp = is_enhance_pointer_precision_enabled()
    if epp:
        print("[WARN] Windows 'Enhance pointer precision' is ON — disable it for 1:1 mouse replay!")
    else:
        print("[OK]   Windows 'Enhance pointer precision' is OFF")

    # 4. Overlay capture exclusion support
    if is_capture_exclusion_supported():
        print("[OK]   WDA_EXCLUDEFROMCAPTURE supported (Windows 10 2004+ / Windows 11)")
    else:
        print("[WARN] WDA_EXCLUDEFROMCAPTURE requires Windows 10 build 19041+ (overlay may appear in captures)")

    # 5. Win32 INPUT struct & Raw Input (WM_INPUT) check
    print(f"[OK]   Win32 INPUT struct size: {ctypes.sizeof(INPUT)} bytes")
    try:
        listener = RawMouseListener()
        listener.start()
        listener.stop()
        print("[OK]   Win32 RawMouseListener (WM_INPUT) registered and stopped cleanly")
    except Exception as exc:
        failed = True
        print(f"[FAIL] RawMouseListener failed: {exc}")

    # 6. WASAPI loopback devices check
    try:
        devs = list_wasapi_loopback_devices()
        if devs:
            print(f"[OK]   WASAPI loopback devices found: {len(devs)}")
        else:
            failed = True
            print("[FAIL] No active WASAPI loopback audio devices found")
        for d in devs:
            tag = " [DEFAULT]" if d.is_default else ""
            print(f"       - {d.name} ({d.channels}ch @ {d.sample_rate} Hz){tag}")
    except Exception as exc:
        failed = True
        print(f"[FAIL] WASAPI loopback check failed: {exc}")

    # 7. dxcam DXGI capture check
    try:
        cap = ScreenCapturer(monitor_idx=cfg.monitor_idx, target_fps=cfg.video_hz)
        cap.start()
        frame = cap.get_latest_frame()
        cap.stop()
        if frame is not None:
            h, w = frame.shape[:2]
            status = "OK" if (w == cfg.native_width and h == cfg.native_height) else "WARN"
            print(f"[{status:4s}] dxcam frame captured: {w}x{h} (target native: {cfg.native_width}x{cfg.native_height})")
        else:
            print("[WARN] dxcam started, but get_latest_frame() returned None (desktop static?)")
    except Exception as exc:
        failed = True
        print(f"[FAIL] dxcam capture check failed: {exc}")

    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
