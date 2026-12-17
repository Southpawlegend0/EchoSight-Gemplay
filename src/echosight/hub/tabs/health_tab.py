"""Tab 4: Live Environment Health & Diagnostics Dashboard."""

from __future__ import annotations

import ctypes
import shutil
import threading
from pathlib import Path

import customtkinter as ctk

from echosight.capture_audio import list_wasapi_loopback_devices
from echosight.capture_video import ScreenCapturer
from echosight.hub.tabs.base import HubContext
from echosight.hub.theme import ThemePalette
from echosight.win32_input import (
    INPUT,
    RawMouseListener,
    get_display_scaling_percent,
    is_enhance_pointer_precision_enabled,
)


class HealthTab(ctk.CTkFrame):
    """Displays color-coded PASS/WARN/FAIL system readiness checks for Milestone 2+."""

    def __init__(self, master: ctk.CTkBaseClass, ctx: HubContext) -> None:
        super().__init__(master, fg_color="transparent")
        self.ctx = ctx

        hdr = ctk.CTkFrame(self, fg_color="transparent")
        hdr.pack(fill="x", pady=(0, 10))
        ctk.CTkLabel(
            hdr, text="Environment Health & Calibration Readiness", font=ctk.CTkFont(size=15, weight="bold")
        ).pack(side="left")
        self.btn_run = ctk.CTkButton(hdr, text="Run Health Check", width=150, command=self.run_checks)
        self.btn_run.pack(side="right")

        t = ctx.theme
        self.cards_frame = ctk.CTkFrame(
            self, corner_radius=10, fg_color=t.bg_card, border_width=1, border_color=t.border_card
        )
        self.cards_frame.pack(fill="both", expand=True)

        self._render_placeholder()

    def apply_theme(self, t: ThemePalette) -> None:
        self.cards_frame.configure(fg_color=t.bg_card, border_color=t.border_card)

    def _render_placeholder(self) -> None:
        for c in self.cards_frame.winfo_children():
            c.destroy()
        ctk.CTkLabel(
            self.cards_frame,
            text="Click 'Run Health Check' to verify Windows DPI scaling, Enhance Pointer Precision,\nDXGI 1440p capture, WASAPI loopback devices, WM_INPUT, and Drive free space.",
            text_color="#94a3b8",
        ).pack(expand=True, pady=40)

    def run_checks(self) -> None:
        self.btn_run.configure(state="disabled", text="Checking...")

        def _worker() -> None:
            results: list[tuple[str, str, str, str]] = []  # (status, title, detail, hint)

            # 1. Windows DPI scaling
            scaling = get_display_scaling_percent()
            results.append(
                (
                    "PASS" if scaling == 100 else "WARN",
                    "Windows Display Scaling",
                    f"{scaling}%",
                    "Target: 100% for consistent 1440p capture",
                )
            )

            # 2. Enhance pointer precision
            epp = is_enhance_pointer_precision_enabled()
            results.append(
                (
                    "FAIL" if epp else "PASS",
                    "Enhance Pointer Precision",
                    "ON (disable in Windows Mouse Settings)" if epp else "OFF",
                    "Required OFF for 1:1 mouse replay",
                )
            )

            # 3. Storage Drive
            raw_root = Path(self.ctx.settings.raw_data_root)
            anchor = Path(raw_root.drive + "\\") if raw_root.drive else Path.home()
            if anchor.exists():
                u = shutil.disk_usage(anchor)
                free_gb = u.free / (1024**3)
                total_gb = u.total / (1024**3)
                results.append(
                    (
                        "PASS" if free_gb >= 20 else "WARN",
                        f"Storage Drive ({anchor})",
                        f"{free_gb:.1f} GB free / {total_gb:.1f} GB total",
                        f"Raw root: {raw_root}",
                    )
                )
            else:
                results.append(("FAIL", f"Storage Drive ({anchor})", "Drive not found", "Update Raw Storage Folder in Settings"))

            # 4. Win32 Raw Input & SendInput (guarded against concurrent recorder registration!)
            if self.ctx.recorder.is_recording or RawMouseListener.is_any_active():
                results.append(
                    (
                        "PASS",
                        "Win32 WM_INPUT & SendInput",
                        f"Active (recording in progress; sizeof(INPUT)={ctypes.sizeof(INPUT)}B)",
                        "Skipping live probe to protect active mouse capture",
                    )
                )
            else:
                try:
                    listener = RawMouseListener()
                    listener.start()
                    listener.stop()
                    results.append(
                        (
                            "PASS",
                            "Win32 WM_INPUT & SendInput",
                            f"Registered cleanly (sizeof(INPUT)={ctypes.sizeof(INPUT)}B)",
                            "Pure user-mode — zero kernel drivers",
                        )
                    )
                except Exception as exc:
                    results.append(("FAIL", "Win32 WM_INPUT", str(exc), "Check Windows desktop session"))

            # 5. WASAPI Loopback
            try:
                devs = list_wasapi_loopback_devices()
                selected = self.ctx.settings.audio_device_name
                results.append(
                    (
                        "PASS" if devs else "FAIL",
                        "WASAPI Loopback Audio",
                        f"{len(devs)} device(s) found • Selected: {selected}",
                        f"Channel mode: {self.ctx.settings.audio_channel_mode}",
                    )
                )
            except Exception as exc:
                results.append(("FAIL", "WASAPI Loopback Audio", str(exc), "Ensure an active audio output exists"))

            # 6. DXGI Screen Capture
            if self.ctx.recorder.is_recording:
                results.append(("PASS", "DXGI Screen Capture (dxcam)", "Active (recording in progress)", "Skipping probe"))
            else:
                try:
                    cap = ScreenCapturer(monitor_idx=int(self.ctx.settings.monitor_idx), target_fps=5)
                    cap.start()
                    frame = cap.get_latest_frame()
                    cap.stop()
                    if frame is not None:
                        h, w = frame.shape[:2]
                        status = "PASS" if (w == 2560 and h == 1440) else "WARN"
                        results.append((status, "DXGI Screen Capture (dxcam)", f"Captured {w}×{h}", "Reference spec: 2560×1440"))
                    else:
                        results.append(("WARN", "DXGI Screen Capture (dxcam)", "Started, desktop static", "Move mouse and retry"))
                except Exception as exc:
                    results.append(("FAIL", "DXGI Screen Capture (dxcam)", str(exc), "Run on active desktop session"))

            self.after(0, lambda: self._render_results(results))

        threading.Thread(target=_worker, name="LumineHealthCheck", daemon=True).start()

    def _render_results(self, results: list[tuple[str, str, str, str]]) -> None:
        for c in self.cards_frame.winfo_children():
            c.destroy()

        pad = ctk.CTkFrame(self.cards_frame, fg_color="transparent")
        pad.pack(fill="both", expand=True, padx=14, pady=12)

        colors = {"PASS": "#22c55e", "WARN": "#f59e0b", "FAIL": "#ef4444"}
        for status, title, detail, hint in results:
            row = ctk.CTkFrame(pad, fg_color="#121722", corner_radius=8)
            row.pack(fill="x", pady=4)
            ctk.CTkLabel(
                row,
                text=status,
                width=54,
                fg_color="#1d2638",
                text_color=colors.get(status, "#e2e8f0"),
                corner_radius=6,
                font=ctk.CTkFont(size=11, weight="bold"),
            ).pack(side="left", padx=10, pady=9)

            info = ctk.CTkFrame(row, fg_color="transparent")
            info.pack(side="left", fill="x", expand=True, pady=6)
            ctk.CTkLabel(info, text=f"{title}:  {detail}", font=ctk.CTkFont(weight="bold")).pack(anchor="w")
            ctk.CTkLabel(info, text=hint, text_color="#94a3b8", font=ctk.CTkFont(size=11)).pack(anchor="w")

        self.btn_run.configure(state="normal", text="Run Health Check")
