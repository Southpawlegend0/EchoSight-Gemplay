"""Tab 6: Live Environment Health & Diagnostics Dashboard."""

from __future__ import annotations

import ctypes
import importlib.util
import threading
from pathlib import Path

import customtkinter as ctk

from echosight.capture_audio import list_wasapi_loopback_devices
from echosight.capture_video import ScreenCapturer
from echosight.config import find_ffmpeg, safe_disk_usage_gb
from echosight.hub.tabs.base import HubContext
from echosight.hub.theme import ThemePalette
from echosight.win32_input import (
    CAPTURE_PROBE_LOCK,
    INPUT,
    RawMouseListener,
    get_display_hdr_state,
    get_display_scaling_percent,
    is_capture_exclusion_supported,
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
        t = ctx.theme
        self.btn_run = ctk.CTkButton(
            hdr,
            text="Run Health Check",
            width=150,
            fg_color=t.accent,
            hover_color=t.accent_hover,
            text_color=t.accent_text,
            command=self.run_checks,
        )
        self.btn_run.pack(side="right")

        self.cards_frame = ctk.CTkScrollableFrame(
            self, corner_radius=10, fg_color=t.bg_card, border_width=1, border_color=t.border_card
        )
        self.cards_frame.pack(fill="both", expand=True)
        self._last_results: list[tuple[str, str, str, str]] | None = None

        self._render_placeholder()

    def apply_theme(self, t: ThemePalette) -> None:
        self.cards_frame.configure(fg_color=t.bg_card, border_color=t.border_card)
        self.btn_run.configure(fg_color=t.accent, hover_color=t.accent_hover, text_color=t.accent_text)
        if self._last_results is not None:
            self._render_results(self._last_results)
        else:
            self._render_placeholder()

    def _render_placeholder(self) -> None:
        for c in self.cards_frame.winfo_children():
            c.destroy()
        ctk.CTkLabel(
            self.cards_frame,
            text="Click 'Run Health Check' to verify Windows DPI scaling, Enhance Pointer Precision,\noverlay capture exclusion, DXGI 1440p capture, WASAPI loopback devices, WM_INPUT, and drive space.",
            text_color=self.ctx.theme.text_muted,
        ).pack(expand=True, pady=40)

    def run_checks(self) -> None:
        self.btn_run.configure(state="disabled", text="Checking...")

        def _worker() -> None:
            results: list[tuple[str, str, str, str]] = []  # (status, title, detail, hint)
            try:
                self._collect_health_results(results)
            except Exception as exc:
                results.append(("FAIL", "Health Check Error", str(exc), "Check logs for details"))
            finally:
                self.ctx.post_ui(lambda r=results: self._render_results(r) if self.winfo_exists() else None)

        threading.Thread(target=_worker, name="EchoSightHealthCheck", daemon=True).start()

    def _collect_health_results(self, results: list[tuple[str, str, str, str]]) -> None:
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

            # 1b. Windows Display HDR state
            hdr_info = get_display_hdr_state(monitor_idx=int(self.ctx.settings.monitor_idx))
            hdr_enabled = hdr_info.get("hdr_enabled")
            any_hdr = hdr_info.get("any_hdr_enabled")
            if hdr_enabled is True:
                results.append(
                    (
                        "WARN",
                        "Windows Display HDR",
                        "ON on capture display (disable HDR / run SDR)",
                        "DXGI 8-bit capture washes out HDR frames — run games in SDR during capture & live play",
                    )
                )
            elif hdr_enabled is False:
                detail_hdr = "OFF (SDR)"
                if any_hdr:
                    detail_hdr = "OFF on capture display (HDR active on another monitor)"
                results.append(
                    (
                        "PASS",
                        "Windows Display HDR",
                        detail_hdr,
                        "Continue running games in SDR during capture & live play",
                    )
                )
            else:
                results.append(
                    (
                        "WARN",
                        "Windows Display HDR",
                        "Unavailable (could not query DisplayConfig)",
                        "Ensure Windows HDR is OFF and games run in SDR during capture & live play",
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

            # 3. Overlay capture exclusion support (WDA_EXCLUDEFROMCAPTURE)
            excl_ok = is_capture_exclusion_supported()
            results.append(
                (
                    "PASS" if excl_ok else "WARN",
                    "Overlay Capture Exclusion (WDA_EXCLUDEFROMCAPTURE)",
                    "Supported (Win10 2004+ / Win11)" if excl_ok else "Unsupported OS build (< 19041)",
                    "Hides floating HUD from recorded Borderless Windowed training frames",
                )
            )

            # 4. Storage Drive
            raw_root = Path(self.ctx.settings.raw_data_root)
            anchor = Path(raw_root.drive + "\\") if raw_root.drive else Path.home()
            usage = safe_disk_usage_gb(raw_root)
            if usage is not None:
                free_gb, total_gb = usage
                results.append(
                    (
                        "PASS" if free_gb >= 20 else "WARN",
                        f"Storage Drive ({anchor})",
                        f"{free_gb:.1f} GB free / {total_gb:.1f} GB total",
                        f"Raw root: {raw_root}",
                    )
                )
            else:
                results.append(
                    ("FAIL", f"Storage Drive ({anchor})", "Drive unavailable", "Update Raw Storage Folder in Settings")
                )

            # 5. Live hardware probes serialized with CAPTURE_PROBE_LOCK to avoid racing RecorderService
            acquired = CAPTURE_PROBE_LOCK.acquire(blocking=False)
            try:
                if not acquired or self.ctx.recorder.is_recording or RawMouseListener.is_any_active():
                    results.append(
                        (
                            "SKIP",
                            "Win32 WM_INPUT & SendInput",
                            f"Active (recording/probe in progress; sizeof(INPUT)={ctypes.sizeof(INPUT)}B)",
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

                # 6. WASAPI Loopback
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

                # 7. DXGI Screen Capture
                if not acquired or self.ctx.recorder.is_recording:
                    results.append(("SKIP", "DXGI Screen Capture (dxcam)", "Active (recording in progress)", "Skipping probe"))
                else:
                    try:
                        cap = ScreenCapturer(
                            monitor_idx=int(self.ctx.settings.monitor_idx),
                            target_fps=5,
                            device_idx=int(self.ctx.settings.device_idx),
                        )
                        cap.start()
                        frame = cap.get_latest_frame()
                        cap.stop()
                        if frame is not None:
                            h, w = frame.shape[:2]
                            target_spec = str(self.ctx.settings.capture_resolution or "native")
                            results.append(("PASS", "DXGI Screen Capture (dxcam)", f"Captured {w}×{h}", f"Configured capture_resolution: {target_spec}"))
                        else:
                            results.append(("WARN", "DXGI Screen Capture (dxcam)", "Started, desktop static", "Move mouse and retry"))
                    except Exception as exc:
                        results.append(("FAIL", "DXGI Screen Capture (dxcam)", str(exc), "Run on active desktop session"))
            finally:
                if acquired:
                    CAPTURE_PROBE_LOCK.release()

            # 8. Distillation Toolchain (Optional — Tab 3 / echosight_pipeline.py; zero pydantic import, H-18)
            ffmpeg_path = find_ffmpeg()
            genai_ok = importlib.util.find_spec("google.genai") is not None
            pydantic_ok = importlib.util.find_spec("pydantic") is not None
            missing_tools = [
                name
                for name, ok in (
                    ("ffmpeg", ffmpeg_path is not None),
                    ("google-genai", genai_ok),
                    ("pydantic", pydantic_ok),
                )
                if not ok
            ]
            if not missing_tools:
                results.append(
                    (
                        "PASS",
                        "Distillation Toolchain (ffmpeg, google-genai, pydantic)",
                        f"All installed ({ffmpeg_path})",
                        "Ready for Tab 3 (Distill) & echosight_pipeline.py",
                    )
                )
            else:
                results.append(
                    (
                        "WARN",
                        "Distillation Toolchain (Optional)",
                        f"Missing: {', '.join(missing_tools)}",
                        "Only required for Gemini Batch distillation; Control Formatter works without them",
                    )
                )

    def _render_results(self, results: list[tuple[str, str, str, str]]) -> None:
        self._last_results = results
        t = self.ctx.theme
        for c in self.cards_frame.winfo_children():
            c.destroy()

        pad = ctk.CTkFrame(self.cards_frame, fg_color="transparent")
        pad.pack(fill="both", expand=True, padx=8, pady=6)

        colors = {"PASS": t.success, "WARN": t.warn, "FAIL": t.danger, "SKIP": t.accent}
        for status, title, detail, hint in results:
            row = ctk.CTkFrame(pad, fg_color=t.bg_well, corner_radius=8)
            row.pack(fill="x", pady=3)
            ctk.CTkLabel(
                row,
                text=status,
                width=54,
                fg_color=t.bg_btn_secondary,
                text_color=colors.get(status, t.text_primary),
                corner_radius=6,
                font=ctk.CTkFont(size=11, weight="bold"),
            ).pack(side="left", padx=10, pady=6)

            info = ctk.CTkFrame(row, fg_color="transparent")
            info.pack(side="left", fill="x", expand=True, pady=4)
            ctk.CTkLabel(info, text=f"{title}:  {detail}", font=ctk.CTkFont(weight="bold")).pack(anchor="w")
            ctk.CTkLabel(info, text=hint, text_color=t.text_muted, font=ctk.CTkFont(size=11)).pack(anchor="w")

        self.btn_run.configure(state="normal", text="Run Health Check")
