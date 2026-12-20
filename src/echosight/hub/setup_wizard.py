"""Semi-Guided First-Run Setup Wizard for EchoSight // Control Hub.

Runs automatically on a fresh build (when setup_completed is False) and can be
re-launched anytime from Settings. Covers:
  1. Safety Guardrails & Environment Check (requires explicit offline-only acknowledgment)
  2. Storage Root & Selectable WASAPI Audio Source
  3. Floating HUD Overlay & Hotkeys
  4. Inference Provider (Local Server vs OpenAI-Compatible API Key)
"""

from __future__ import annotations

import threading
import tkinter as tk
from collections.abc import Callable
from pathlib import Path
from tkinter import filedialog

import customtkinter as ctk

from echosight.capture_audio import list_wasapi_loopback_devices
from echosight.config import (
    CAPTURE_RESOLUTION_PRESETS,
    DEFAULT_AUDIO_DEVICE,
    HubSettings,
    redact_url,
    safe_disk_usage_gb,
    validate_endpoint_url,
)
from echosight.hub.theme import get_theme
from echosight.win32_input import (
    apply_dark_title_bar,
    get_display_scaling_percent,
    is_enhance_pointer_precision_enabled,
)


class SetupWizard(ctk.CTkToplevel):
    """4-step semi-guided setup dialog."""

    def __init__(
        self,
        parent: ctk.CTk,
        settings: HubSettings,
        on_complete: Callable[[HubSettings], None],
        post_ui: Callable[[Callable[[], None]], None] | None = None,
        on_close: Callable[[], None] | None = None,
    ) -> None:
        super().__init__(parent)
        self.title("EchoSight // Control Hub — Guided Setup")
        self.geometry("680x590")
        self.resizable(False, False)
        self.transient(parent)
        self.grab_set()

        self._theme = get_theme(settings.ui_theme)
        self.configure(fg_color=self._theme.bg_root)

        self.update_idletasks()
        apply_dark_title_bar(self.winfo_id())

        self._settings = settings
        self._on_complete = on_complete
        self._post_ui = post_ui
        self._on_close_cb = on_close
        self._step = 0

        # Working state variables (F-25: safety checkbox starts unchecked and gates Next/Skip)
        self.safety_ack_var = tk.BooleanVar(value=False)
        self.safety_guard_var = tk.BooleanVar(value=settings.online_safety_guard_enabled)
        self.auto_exit_ac_var = tk.BooleanVar(value=settings.online_safety_auto_exit_on_anticheat)
        self.raw_dir_var = tk.StringVar(value=settings.raw_data_root)
        self.fmt_dir_var = tk.StringVar(value=settings.formatted_data_root)
        self.res_var = tk.StringVar(value=settings.capture_resolution)
        self.theme_var = tk.StringVar(value=settings.ui_theme)
        self.audio_dev_var = tk.StringVar(value=settings.audio_device_name)
        self.audio_mode_var = tk.StringVar(value=settings.audio_channel_mode)

        self.overlay_on_var = tk.BooleanVar(value=settings.overlay_enabled)
        self.overlay_auto_var = tk.BooleanVar(value=settings.overlay_auto_show_only)
        self.overlay_opacity_var = tk.DoubleVar(value=settings.overlay_opacity)
        self.overlay_pos_var = tk.StringVar(value=settings.overlay_position)
        self.chimes_var = tk.BooleanVar(value=settings.audio_chimes_enabled)

        self.provider_mode_var = tk.StringVar(value=settings.provider_mode)
        self.local_url_var = tk.StringVar(value=settings.local_endpoint_url)
        self.local_model_var = tk.StringVar(value=settings.local_model_name)
        self.local_key_var = tk.StringVar(value=settings.local_api_key)
        self.api_url_var = tk.StringVar(value=settings.api_base_url)
        self.api_model_var = tk.StringVar(value=settings.api_model_name)
        self.api_key_var = tk.StringVar(value=settings.api_key)
        self.store_key_var = tk.BooleanVar(value=settings.store_api_key_in_config)

        t = self._theme
        # Header
        hdr = ctk.CTkFrame(self, fg_color="transparent")
        hdr.pack(fill="x", padx=24, pady=(18, 8))
        ctk.CTkLabel(
            hdr,
            text="Welcome to EchoSight // Control Hub",
            font=ctk.CTkFont(size=20, weight="bold"),
            text_color=t.text_primary,
        ).pack(anchor="w")
        self.step_subtitle = ctk.CTkLabel(
            hdr, text="Step 1 of 4 — Safety & Environment Check", text_color=t.text_muted
        )
        self.step_subtitle.pack(anchor="w", pady=(2, 0))

        self.progress = ctk.CTkProgressBar(self, height=6, progress_color=t.accent)
        self.progress.pack(fill="x", padx=24, pady=(4, 14))

        # Body container
        self.body = ctk.CTkFrame(
            self, corner_radius=12, fg_color=t.bg_card, border_width=1, border_color=t.border_card
        )
        self.body.pack(fill="both", expand=True, padx=24, pady=(0, 14))

        # Footer buttons
        footer = ctk.CTkFrame(self, fg_color="transparent")
        footer.pack(fill="x", padx=24, pady=(0, 18))

        self.btn_skip = ctk.CTkButton(
            footer,
            text="Skip (Use Defaults)",
            fg_color=t.bg_btn_secondary,
            hover_color=t.bg_btn_secondary_hover,
            command=self._finish,
        )
        self.btn_skip.pack(side="left")

        self.btn_next = ctk.CTkButton(
            footer,
            text="Next →",
            width=110,
            fg_color=t.accent,
            hover_color=t.accent_hover,
            text_color=t.accent_text,
            command=self._next_step,
        )
        self.btn_next.pack(side="right")

        self.btn_back = ctk.CTkButton(
            footer,
            text="← Back",
            width=95,
            fg_color=t.bg_btn_secondary,
            hover_color=t.bg_btn_secondary_hover,
            command=self._prev_step,
        )
        self.btn_back.pack(side="right", padx=(0, 8))

        self.protocol("WM_DELETE_WINDOW", self._cancel_close)
        self._render_step()

    def _notify_closed(self) -> None:
        if self._on_close_cb is not None:
            cb = self._on_close_cb
            self._on_close_cb = None
            cb()

    def _cancel_close(self) -> None:
        self._notify_closed()
        self.destroy()

    def _clear_body(self) -> None:
        for child in self.body.winfo_children():
            child.destroy()

    def _sync_nav_buttons(self) -> None:
        t = self._theme
        if self._step == 0:
            acked = bool(self.safety_ack_var.get())
            state = "normal" if acked else "disabled"
            self.btn_next.configure(
                state=state,
                fg_color=t.accent if acked else t.bg_btn_secondary,
                text_color=t.accent_text if acked else t.text_muted,
            )
            self.btn_skip.configure(state=state)
        else:
            self.btn_next.configure(state="normal", fg_color=t.accent, text_color=t.accent_text)
            self.btn_skip.configure(state="normal")

    def _render_step(self) -> None:
        self._clear_body()
        self.progress.set((self._step + 1) / 4.0)
        self.btn_back.configure(state="normal" if self._step > 0 else "disabled")
        self.btn_next.configure(text="Finish & Save" if self._step == 3 else "Next →")

        if self._step == 0:
            self.step_subtitle.configure(text="Step 1 of 4 — Safety & Environment Check")
            self._build_step_safety()
        elif self._step == 1:
            self.step_subtitle.configure(text="Step 2 of 4 — Storage & Selectable Audio Source")
            self._build_step_storage_audio()
        elif self._step == 2:
            self.step_subtitle.configure(text="Step 3 of 4 — Floating HUD Overlay & Hotkeys")
            self._build_step_overlay()
        else:
            self.step_subtitle.configure(text="Step 4 of 4 — Model / API Provider (Local or OpenAI-Compatible)")
            self._build_step_provider()

        self._sync_nav_buttons()

    def _build_step_safety(self) -> None:
        t = self._theme
        pad = ctk.CTkFrame(self.body, fg_color="transparent")
        pad.pack(fill="both", expand=True, padx=18, pady=16)

        ctk.CTkLabel(
            pad,
            text="Strictly Single-Player Offline Titles & Windows User-Mode Only",
            font=ctk.CTkFont(size=14, weight="bold"),
            text_color=t.danger,
        ).pack(anchor="w", pady=(0, 6))
        ctk.CTkLabel(
            pad,
            text=(
                "EchoSight uses standard Windows user-space APIs (DXGI, WASAPI loopback, WM_INPUT, SendInput) "
                "with zero kernel drivers and zero game memory/overlay hooks. Always close EchoSight.exe before "
                "launching any online or anti-cheat-protected title."
            ),
            wraplength=580,
            justify="left",
            text_color=t.text_primary,
        ).pack(anchor="w", pady=(0, 14))

        # Quick live OS checks
        scaling = get_display_scaling_percent()
        epp = is_enhance_pointer_precision_enabled()
        raw_path = Path(self.raw_dir_var.get())
        anchor = Path(raw_path.drive + "\\") if raw_path.drive else Path.home()
        usage = safe_disk_usage_gb(raw_path)
        if usage is not None:
            free_gb = usage[0]
            disk_title = f"Target Drive ({anchor}): {free_gb:.1f} GB free"
            disk_ok = free_gb >= 20.0
        else:
            disk_title = f"Target Drive ({anchor}): unavailable"
            disk_ok = False

        checks = [
            (f"Windows Display Scaling: {scaling}%", scaling == 100, "Recommended: 100%"),
            (f"Enhance Pointer Precision: {'ON' if epp else 'OFF'}", not epp, "Must be OFF for 1:1 mouse replay"),
            (disk_title, disk_ok, "1440p 5 Hz uses ~10–14 GB/hr"),
        ]
        card = ctk.CTkFrame(pad, fg_color=t.bg_well, corner_radius=8)
        card.pack(fill="x", pady=(0, 14))
        for title, ok, hint in checks:
            row = ctk.CTkFrame(card, fg_color="transparent")
            row.pack(fill="x", padx=12, pady=6)
            badge = "PASS" if ok else "WARN"
            clr = t.success if ok else t.warn
            ctk.CTkLabel(
                row,
                text=badge,
                width=48,
                fg_color=t.bg_btn_secondary,
                text_color=clr,
                corner_radius=5,
                font=ctk.CTkFont(size=11, weight="bold"),
            ).pack(side="left", padx=(0, 10))
            ctk.CTkLabel(row, text=title, font=ctk.CTkFont(weight="bold")).pack(side="left")
            ctk.CTkLabel(row, text=hint, text_color=t.text_muted, font=ctk.CTkFont(size=11)).pack(side="right")

        # Built-in Last-Chance Online / Anti-Cheat Safety Guard options
        guard_card = ctk.CTkFrame(pad, fg_color=t.bg_well, corner_radius=8)
        guard_card.pack(fill="x", pady=(0, 12))
        gpad = ctk.CTkFrame(guard_card, fg_color="transparent")
        gpad.pack(fill="x", padx=12, pady=8)
        ctk.CTkSwitch(
            gpad,
            text="Enable Last-Chance Online / Anti-Cheat Safety Guard (recommended)",
            variable=self.safety_guard_var,
            command=self._sync_safety_switches,
        ).pack(anchor="w", pady=(0, 6))
        self.auto_exit_ac_switch = ctk.CTkSwitch(
            gpad,
            text="Auto-Exit EchoSight immediately if an anti-cheat runtime launches (recommended)",
            variable=self.auto_exit_ac_var,
        )
        self.auto_exit_ac_switch.pack(anchor="w")
        self._sync_safety_switches()

        ctk.CTkCheckBox(
            pad,
            text="I understand EchoSight is for single-player offline titles only (required to continue).",
            variable=self.safety_ack_var,
            command=self._sync_nav_buttons,
        ).pack(anchor="w", pady=(2, 0))

    def _sync_safety_switches(self) -> None:
        if hasattr(self, "auto_exit_ac_switch") and self.auto_exit_ac_switch.winfo_exists():
            self.auto_exit_ac_switch.configure(
                state="normal" if self.safety_guard_var.get() else "disabled"
            )

    def _build_step_storage_audio(self) -> None:
        t = self._theme
        pad = ctk.CTkFrame(self.body, fg_color="transparent")
        pad.pack(fill="both", expand=True, padx=18, pady=16)

        ctk.CTkLabel(pad, text="Raw Capture Storage Folder", font=ctk.CTkFont(weight="bold")).pack(anchor="w")
        r1 = ctk.CTkFrame(pad, fg_color="transparent")
        r1.pack(fill="x", pady=(4, 10))
        ctk.CTkEntry(r1, textvariable=self.raw_dir_var).pack(side="left", fill="x", expand=True, padx=(0, 8))
        ctk.CTkButton(r1, text="Browse", width=80, command=lambda: self._pick_dir(self.raw_dir_var)).pack(side="right")

        ctk.CTkLabel(pad, text="Capture Resolution & Formatted Dataset Folder", font=ctk.CTkFont(weight="bold")).pack(anchor="w")
        r2 = ctk.CTkFrame(pad, fg_color="transparent")
        r2.pack(fill="x", pady=(4, 12))
        ctk.CTkOptionMenu(r2, variable=self.res_var, values=list(CAPTURE_RESOLUTION_PRESETS), width=120).pack(
            side="left", padx=(0, 8)
        )
        ctk.CTkEntry(r2, textvariable=self.fmt_dir_var).pack(side="left", fill="x", expand=True, padx=(0, 8))
        ctk.CTkButton(r2, text="Browse", width=80, command=lambda: self._pick_dir(self.fmt_dir_var)).pack(side="right")

        ctk.CTkLabel(pad, text="WASAPI Loopback Audio Source", font=ctk.CTkFont(weight="bold")).pack(anchor="w")
        ctk.CTkLabel(
            pad,
            text="Select your game audio output (e.g., SteelSeries Sonar - Gaming) or Windows Default Output.",
            text_color=t.text_muted,
            font=ctk.CTkFont(size=11),
        ).pack(anchor="w", pady=(0, 4))

        devices = [DEFAULT_AUDIO_DEVICE]
        try:
            devices.extend(d.name for d in list_wasapi_loopback_devices())
        except Exception:
            pass
        if self.audio_dev_var.get() not in devices:
            devices.append(self.audio_dev_var.get())

        ctk.CTkOptionMenu(pad, variable=self.audio_dev_var, values=devices, dynamic_resizing=False).pack(fill="x", pady=(0, 12))

        ctk.CTkLabel(pad, text="Audio Channel Mode", font=ctk.CTkFont(weight="bold")).pack(anchor="w")
        r3 = ctk.CTkFrame(pad, fg_color="transparent")
        r3.pack(fill="x", pady=(4, 0))
        ctk.CTkRadioButton(
            r3, text="Stereo 2ch Fold-Down (Recommended — 4x smaller for 7.1/Sonar)", variable=self.audio_mode_var, value="stereo"
        ).pack(anchor="w", pady=2)
        ctk.CTkRadioButton(
            r3, text="Raw Native Channels (keep all hardware channels unmodified)", variable=self.audio_mode_var, value="raw"
        ).pack(anchor="w", pady=2)

    def _build_step_overlay(self) -> None:
        t = self._theme
        pad = ctk.CTkFrame(self.body, fg_color="transparent")
        pad.pack(fill="both", expand=True, padx=18, pady=16)

        ctk.CTkLabel(
            pad,
            text="User-Mode Floating Desktop HUD (Zero Game Hooking)",
            font=ctk.CTkFont(size=14, weight="bold"),
        ).pack(anchor="w", pady=(0, 4))
        ctk.CTkLabel(
            pad,
            text="Displays recording status, frame/audio health, and disk space over Borderless Windowed games using a click-through desktop window (no DirectX/Vulkan hooking).",
            wraplength=580,
            justify="left",
            text_color=t.text_muted,
        ).pack(anchor="w", pady=(0, 12))

        ctk.CTkSwitch(pad, text="Enable Floating Status Overlay", variable=self.overlay_on_var).pack(anchor="w", pady=4)
        ctk.CTkSwitch(
            pad, text="Auto-show only while Recording or Replaying (hide when Idle)", variable=self.overlay_auto_var
        ).pack(anchor="w", pady=4)
        ctk.CTkSwitch(
            pad, text="Play subtle audio chimes on F9 Start/Stop & F10 Kill (helpful in fullscreen)", variable=self.chimes_var
        ).pack(anchor="w", pady=(4, 12))

        row_op = ctk.CTkFrame(pad, fg_color="transparent")
        row_op.pack(fill="x", pady=(0, 10))
        self.op_lbl = ctk.CTkLabel(row_op, text=f"Overlay Opacity: {int(self.overlay_opacity_var.get()*100)}%")
        self.op_lbl.pack(side="left", padx=(0, 12))
        ctk.CTkSlider(
            row_op,
            from_=0.20,
            to=1.00,
            variable=self.overlay_opacity_var,
            command=lambda v: self.op_lbl.configure(text=f"Overlay Opacity: {int(float(v)*100)}%"),
        ).pack(side="left", fill="x", expand=True)

        row_pos = ctk.CTkFrame(pad, fg_color="transparent")
        row_pos.pack(fill="x")
        ctk.CTkLabel(row_pos, text="Screen Corner:").pack(side="left", padx=(0, 10))
        ctk.CTkOptionMenu(
            row_pos,
            variable=self.overlay_pos_var,
            values=["top-right", "top-left", "bottom-right", "bottom-left"],
            width=150,
        ).pack(side="left", padx=(0, 18))
        ctk.CTkLabel(row_pos, text="UI Theme:").pack(side="left", padx=(0, 8))
        ctk.CTkSegmentedButton(
            row_pos, values=["echosight", "dark"], variable=self.theme_var
        ).pack(side="left")

    def _build_step_provider(self) -> None:
        t = self._theme
        pad = ctk.CTkFrame(self.body, fg_color="transparent")
        pad.pack(fill="both", expand=True, padx=18, pady=14)

        ctk.CTkLabel(
            pad,
            text="Choose Inference Backend (Optional for Data Collection)",
            font=ctk.CTkFont(size=14, weight="bold"),
        ).pack(anchor="w", pady=(0, 6))

        mode_row = ctk.CTkFrame(pad, fg_color="transparent")
        mode_row.pack(fill="x", pady=(0, 10))
        ctk.CTkRadioButton(
            mode_row,
            text="Local Server (Unsloth Studio / llama-server)",
            variable=self.provider_mode_var,
            value="local",
            command=self._render_provider_fields,
        ).pack(side="left", padx=(0, 18))
        ctk.CTkRadioButton(
            mode_row,
            text="OpenAI-Compatible API Key (Cloud / Remote)",
            variable=self.provider_mode_var,
            value="openai_compatible",
            command=self._render_provider_fields,
        ).pack(side="left")

        self.provider_box = ctk.CTkFrame(pad, fg_color=t.bg_well, corner_radius=8)
        self.provider_box.pack(fill="x", pady=(0, 10))

        test_row = ctk.CTkFrame(pad, fg_color="transparent")
        test_row.pack(fill="x")
        ctk.CTkButton(test_row, text="Test Connection", width=140, command=self._test_endpoint).pack(side="left")
        self.ping_status = ctk.CTkLabel(
            test_row, text="You can finish setup now and configure a model later.", text_color=t.text_muted
        )
        self.ping_status.pack(side="left", padx=(12, 0))

        self._render_provider_fields()

    def _render_provider_fields(self) -> None:
        for child in self.provider_box.winfo_children():
            child.destroy()

        inner = ctk.CTkFrame(self.provider_box, fg_color="transparent")
        inner.pack(fill="x", padx=12, pady=12)

        if self.provider_mode_var.get() == "local":
            ctk.CTkLabel(inner, text="Local Endpoint URL:").grid(row=0, column=0, sticky="w", pady=4, padx=(0, 8))
            ctk.CTkEntry(inner, textvariable=self.local_url_var, width=360).grid(row=0, column=1, sticky="ew", pady=4)
            ctk.CTkLabel(inner, text="Model / LoRA Name:").grid(row=1, column=0, sticky="w", pady=4, padx=(0, 8))
            ctk.CTkEntry(inner, textvariable=self.local_model_var, width=360).grid(row=1, column=1, sticky="ew", pady=4)
            ctk.CTkLabel(inner, text="Token / Key (optional):").grid(row=2, column=0, sticky="w", pady=4, padx=(0, 8))
            ctk.CTkEntry(
                inner, textvariable=self.local_key_var, show="*", placeholder_text="Optional Bearer token", width=360
            ).grid(row=2, column=1, sticky="ew", pady=4)
            ctk.CTkCheckBox(
                inner,
                text="Save token/key in local user config (%APPDATA%\\EchoSight\\echosight_config.json)",
                variable=self.store_key_var,
            ).grid(row=3, column=0, columnspan=2, sticky="w", pady=(6, 0))
        else:
            ctk.CTkLabel(inner, text="API Base URL:").grid(row=0, column=0, sticky="w", pady=4, padx=(0, 8))
            ctk.CTkEntry(inner, textvariable=self.api_url_var, width=360).grid(row=0, column=1, sticky="ew", pady=4)
            ctk.CTkLabel(inner, text="Model Name:").grid(row=1, column=0, sticky="w", pady=4, padx=(0, 8))
            ctk.CTkEntry(inner, textvariable=self.api_model_var, width=360).grid(row=1, column=1, sticky="ew", pady=4)
            ctk.CTkLabel(inner, text="API Key (or set ECHOSIGHT_API_KEY):").grid(row=2, column=0, sticky="w", pady=4, padx=(0, 8))
            ctk.CTkEntry(inner, textvariable=self.api_key_var, show="*", width=360).grid(row=2, column=1, sticky="ew", pady=4)
            ctk.CTkCheckBox(
                inner,
                text="Save API key in local user config (%APPDATA%\\EchoSight\\echosight_config.json)",
                variable=self.store_key_var,
            ).grid(row=3, column=0, columnspan=2, sticky="w", pady=(6, 0))
        inner.columnconfigure(1, weight=1)

    def _schedule_ui(self, fn: Callable[[], None]) -> None:
        def _safe() -> None:
            if self.winfo_exists():
                fn()

        if self._post_ui is not None:
            self._post_ui(_safe)
        elif threading.current_thread() is threading.main_thread():
            _safe()

    def _test_endpoint(self) -> None:
        t = self._theme
        is_local = self.provider_mode_var.get() == "local"
        raw_url = self.local_url_var.get() if is_local else self.api_url_var.get()
        api_key = (self.local_key_var.get() if is_local else self.api_key_var.get()).strip()
        if not api_key:
            import os

            if is_local:
                api_key = os.environ.get("ECHOSIGHT_LOCAL_API_KEY", "").strip()
            else:
                env_name = (self._settings.api_key_env_var or "").strip()
                if env_name.upper() == "ECHOSIGHT_LOCAL_API_KEY":
                    env_name = ""
                if env_name:
                    api_key = os.environ.get(env_name, "").strip()
                if not api_key and (not env_name or env_name == "OPENAI_API_KEY"):
                    api_key = os.environ.get("OPENAI_API_KEY", "").strip()

        try:
            base_url, insecure_remote_http = validate_endpoint_url(raw_url)
        except ValueError as exc:
            self.ping_status.configure(text=str(exc)[:70], text_color=t.danger)
            return

        if insecure_remote_http and api_key:
            self.ping_status.configure(
                text="Refusing to send API key over non-local http:// (use https://)",
                text_color=t.danger,
            )
            return

        self.ping_status.configure(text="Testing connection...", text_color=t.warn)

        def _worker() -> None:
            try:
                import httpx

                headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
                resp = httpx.get(f"{base_url}/models", headers=headers, timeout=4.0)
                if resp.status_code < 300:
                    msg, clr = f"Connected (HTTP {resp.status_code})", t.success
                else:
                    msg, clr = f"HTTP {resp.status_code} (check URL/key)", t.warn
            except Exception as exc:
                msg, clr = f"Not reachable ({type(exc).__name__})", t.text_muted

            self._schedule_ui(
                lambda m=msg, c=clr: (
                    self.ping_status.configure(text=m, text_color=c)
                    if hasattr(self, "ping_status") and self.ping_status.winfo_exists()
                    else None
                )
            )

        threading.Thread(target=_worker, name="EchoSightWizardPing", daemon=True).start()

    def _pick_dir(self, target_var: tk.StringVar) -> None:
        chosen = filedialog.askdirectory(initialdir=target_var.get())
        if chosen:
            target_var.set(chosen)

    def _prev_step(self) -> None:
        if self._step > 0:
            self._step -= 1
            self._render_step()

    def _next_step(self) -> None:
        if self._step == 0 and not self.safety_ack_var.get():
            return
        if self._step < 3:
            self._step += 1
            self._render_step()
        else:
            self._finish()

    def _finish(self) -> None:
        if self._step == 0 and not self.safety_ack_var.get():
            return
        s = self._settings
        s.setup_completed = True
        s.online_safety_guard_enabled = bool(self.safety_guard_var.get())
        s.online_safety_auto_exit_on_anticheat = bool(self.auto_exit_ac_var.get())
        s.raw_data_root = self.raw_dir_var.get().strip() or s.raw_data_root
        s.formatted_data_root = self.fmt_dir_var.get().strip() or s.formatted_data_root
        s.capture_resolution = self.res_var.get()
        s.ui_theme = self.theme_var.get()
        s.audio_device_name = self.audio_dev_var.get()
        s.audio_channel_mode = self.audio_mode_var.get()
        s.overlay_enabled = bool(self.overlay_on_var.get())
        s.overlay_auto_show_only = bool(self.overlay_auto_var.get())
        s.overlay_opacity = round(float(self.overlay_opacity_var.get()), 2)
        s.overlay_position = self.overlay_pos_var.get()
        s.audio_chimes_enabled = bool(self.chimes_var.get())
        s.provider_mode = self.provider_mode_var.get()
        local_url = self.local_url_var.get().strip() or s.local_endpoint_url
        api_url = self.api_url_var.get().strip() or s.api_base_url
        try:
            local_norm, _ = validate_endpoint_url(local_url)
            api_norm, _ = validate_endpoint_url(api_url)
        except ValueError as exc:
            if hasattr(self, "ping_status") and self.ping_status.winfo_exists():
                self.ping_status.configure(text=str(exc)[:70], text_color=self._theme.danger)
            else:
                from tkinter import messagebox

                messagebox.showerror("Invalid Endpoint URL", str(exc))
            return
        s.local_endpoint_url = redact_url(local_norm).rstrip("/")
        s.local_model_name = self.local_model_var.get().strip() or s.local_model_name
        s.local_api_key = self.local_key_var.get().strip()
        s.api_base_url = redact_url(api_norm).rstrip("/")
        s.api_model_name = self.api_model_var.get().strip() or s.api_model_name
        s.api_key = self.api_key_var.get().strip()
        s.store_api_key_in_config = bool(self.store_key_var.get())

        self._notify_closed()
        self._on_complete(s)
        self.destroy()
