"""Tab 6: Hub Settings, Floating HUD Overlay Controls, Storage Roots, and Setup Wizard."""

from __future__ import annotations

import tkinter as tk
from tkinter import filedialog

import customtkinter as ctk

from echosight.config import CAPTURE_RESOLUTION_PRESETS
from echosight.hub.tabs.base import HubContext
from echosight.hub.theme import ThemePalette


class SettingsTab(ctk.CTkFrame):
    """Persistent Hub preferences including real-time floating overlay controls."""

    def __init__(self, master: ctk.CTkBaseClass, ctx: HubContext) -> None:
        super().__init__(master, fg_color="transparent")
        self.ctx = ctx

        s = ctx.settings
        self.raw_dir_var = tk.StringVar(value=s.raw_data_root)
        self.fmt_dir_var = tk.StringVar(value=s.formatted_data_root)
        self.res_var = tk.StringVar(value=s.capture_resolution)
        self.theme_var = tk.StringVar(value=s.ui_theme)
        self.jpeg_q_var = tk.IntVar(value=s.jpeg_quality)
        self.hotkeys_var = tk.BooleanVar(value=s.global_hotkeys_enabled)
        self.chimes_var = tk.BooleanVar(value=s.audio_chimes_enabled)

        self.overlay_on_var = tk.BooleanVar(value=s.overlay_enabled)
        self.overlay_auto_var = tk.BooleanVar(value=s.overlay_auto_show_only)
        self.overlay_lock_var = tk.BooleanVar(value=s.overlay_click_through)
        self.overlay_opacity_var = tk.DoubleVar(value=s.overlay_opacity)
        self.overlay_pos_var = tk.StringVar(value=s.overlay_position)

        self._build_ui()

    def _build_ui(self) -> None:
        t = self.ctx.theme
        # Card 1: Floating HUD Overlay & Appearance Theme
        self.ov_card = ctk.CTkFrame(
            self, corner_radius=10, fg_color=t.bg_card, border_width=1, border_color=t.border_card
        )
        self.ov_card.pack(fill="x", pady=(0, 10))
        opad = ctk.CTkFrame(self.ov_card, fg_color="transparent")
        opad.pack(fill="x", padx=16, pady=12)

        hdr_row = ctk.CTkFrame(opad, fg_color="transparent")
        hdr_row.pack(fill="x", pady=(0, 8))
        ctk.CTkLabel(
            hdr_row, text="Appearance Theme & Floating HUD Overlay", font=ctk.CTkFont(size=14, weight="bold")
        ).pack(side="left")

        theme_box = ctk.CTkFrame(hdr_row, fg_color="transparent")
        theme_box.pack(side="right")
        ctk.CTkLabel(theme_box, text="Theme:", text_color=t.text_muted).pack(side="left", padx=(0, 8))
        self.theme_seg = ctk.CTkSegmentedButton(
            theme_box,
            values=["echosight", "dark"],
            variable=self.theme_var,
            selected_color=t.accent,
            selected_hover_color=t.accent_hover,
            command=self._on_theme_changed,
        )
        self.theme_seg.pack(side="left")

        sw_row = ctk.CTkFrame(opad, fg_color="transparent")
        sw_row.pack(fill="x", pady=(0, 8))
        ctk.CTkSwitch(sw_row, text="Show Overlay", variable=self.overlay_on_var, command=self._apply_overlay).pack(
            side="left", padx=(0, 18)
        )
        ctk.CTkSwitch(
            sw_row, text="Auto-show only when Recording/Replaying", variable=self.overlay_auto_var, command=self._apply_overlay
        ).pack(side="left", padx=(0, 18))
        ctk.CTkSwitch(
            sw_row, text="Click-through Lock (uncheck to drag)", variable=self.overlay_lock_var, command=self._apply_overlay
        ).pack(side="left")

        sl_row = ctk.CTkFrame(opad, fg_color="transparent")
        sl_row.pack(fill="x", pady=(4, 6))
        self.op_lbl = ctk.CTkLabel(sl_row, text=f"Transparency / Opacity: {int(self.overlay_opacity_var.get()*100)}%", width=190, anchor="w")
        self.op_lbl.pack(side="left")
        ctk.CTkSlider(
            sl_row,
            from_=0.20,
            to=1.00,
            variable=self.overlay_opacity_var,
            command=self._on_opacity_slide,
        ).pack(side="left", fill="x", expand=True, padx=(0, 18))

        ctk.CTkLabel(sl_row, text="Position:").pack(side="left", padx=(0, 8))
        ctk.CTkOptionMenu(
            sl_row,
            variable=self.overlay_pos_var,
            values=["top-right", "top-left", "bottom-right", "bottom-left", "custom"],
            width=130,
            command=lambda _v: self._apply_overlay(),
        ).pack(side="left")

        # Card 2: Storage, Capture Resolution & Hotkeys
        self.st_card = ctk.CTkFrame(
            self, corner_radius=10, fg_color=t.bg_card, border_width=1, border_color=t.border_card
        )
        self.st_card.pack(fill="x", pady=(0, 10))
        spad = ctk.CTkFrame(self.st_card, fg_color="transparent")
        spad.pack(fill="x", padx=16, pady=12)

        ctk.CTkLabel(spad, text="Storage, Capture Resolution & Hotkeys", font=ctk.CTkFont(size=14, weight="bold")).pack(
            anchor="w", pady=(0, 8)
        )

        r0 = ctk.CTkFrame(spad, fg_color="transparent")
        r0.pack(fill="x", pady=(0, 8))
        ctk.CTkLabel(r0, text="Capture Resolution:", width=140, anchor="w").pack(side="left")
        ctk.CTkOptionMenu(
            r0,
            variable=self.res_var,
            values=list(CAPTURE_RESOLUTION_PRESETS),
            width=160,
            command=lambda _v: self._save_all(),
        ).pack(side="left", padx=(0, 14))
        ctk.CTkLabel(
            r0,
            text="('native' saves full display resolution; choose 1080p/720p to reduce disk usage)",
            text_color=t.text_muted,
            font=ctk.CTkFont(size=11),
        ).pack(side="left")

        r1 = ctk.CTkFrame(spad, fg_color="transparent")
        r1.pack(fill="x", pady=(0, 6))
        ctk.CTkLabel(r1, text="Raw Storage Root:", width=140, anchor="w").pack(side="left")
        ctk.CTkEntry(r1, textvariable=self.raw_dir_var).pack(side="left", fill="x", expand=True, padx=(0, 8))
        ctk.CTkButton(r1, text="Browse", width=85, command=lambda: self._pick(self.raw_dir_var)).pack(side="right")

        r2 = ctk.CTkFrame(spad, fg_color="transparent")
        r2.pack(fill="x", pady=(0, 10))
        ctk.CTkLabel(r2, text="Formatted Root:", width=140, anchor="w").pack(side="left")
        ctk.CTkEntry(r2, textvariable=self.fmt_dir_var).pack(side="left", fill="x", expand=True, padx=(0, 8))
        ctk.CTkButton(r2, text="Browse", width=85, command=lambda: self._pick(self.fmt_dir_var)).pack(side="right")

        r3 = ctk.CTkFrame(spad, fg_color="transparent")
        r3.pack(fill="x", pady=(0, 10))
        ctk.CTkSwitch(
            r3, text="Global F9 (Start/Stop) & F10 (Kill) hotkeys", variable=self.hotkeys_var, command=self._save_all
        ).pack(side="left", padx=(0, 20))
        ctk.CTkSwitch(
            r3, text="Audio chimes on Start/Stop/Kill", variable=self.chimes_var, command=self._save_all
        ).pack(side="left", padx=(0, 20))

        self.q_lbl = ctk.CTkLabel(r3, text=f"JPEG Quality: {self.jpeg_q_var.get()}")
        self.q_lbl.pack(side="left", padx=(0, 8))
        ctk.CTkSlider(
            r3,
            from_=65,
            to=100,
            number_of_steps=35,
            variable=self.jpeg_q_var,
            width=120,
            command=lambda v: self.q_lbl.configure(text=f"JPEG Quality: {int(float(v))}"),
        ).pack(side="left")

        bar = ctk.CTkFrame(spad, fg_color="transparent")
        bar.pack(fill="x")
        ctk.CTkButton(bar, text="Save All Settings", width=150, command=self._save_all).pack(side="left", padx=(0, 10))
        ctk.CTkButton(
            bar,
            text="Re-run Guided Setup Wizard",
            fg_color="#263044",
            hover_color="#33405a",
            command=self.ctx.reopen_setup_wizard,
        ).pack(side="right")

    def sync_from_settings(self) -> None:
        s = self.ctx.settings
        self.raw_dir_var.set(s.raw_data_root)
        self.fmt_dir_var.set(s.formatted_data_root)
        self.res_var.set(s.capture_resolution)
        self.theme_var.set(s.ui_theme)
        self.jpeg_q_var.set(s.jpeg_quality)
        self.hotkeys_var.set(s.global_hotkeys_enabled)
        self.chimes_var.set(s.audio_chimes_enabled)
        self.overlay_on_var.set(s.overlay_enabled)
        self.overlay_auto_var.set(s.overlay_auto_show_only)
        self.overlay_lock_var.set(s.overlay_click_through)
        self.overlay_opacity_var.set(s.overlay_opacity)
        self.overlay_pos_var.set(s.overlay_position)
        self.op_lbl.configure(text=f"Transparency / Opacity: {int(s.overlay_opacity * 100)}%")

    def _pick(self, var: tk.StringVar) -> None:
        chosen = filedialog.askdirectory(initialdir=var.get())
        if chosen:
            var.set(chosen)
            self._save_all()

    def _on_opacity_slide(self, value: float) -> None:
        self.op_lbl.configure(text=f"Transparency / Opacity: {int(float(value) * 100)}%")
        self._apply_overlay()

    def _apply_overlay(self) -> None:
        s = self.ctx.settings
        s.overlay_enabled = bool(self.overlay_on_var.get())
        s.overlay_auto_show_only = bool(self.overlay_auto_var.get())
        s.overlay_click_through = bool(self.overlay_lock_var.get())
        s.overlay_opacity = round(float(self.overlay_opacity_var.get()), 2)
        s.overlay_position = self.overlay_pos_var.get()
        self.ctx.save_settings()
        self.ctx.apply_overlay_settings()

    def apply_theme(self, t: ThemePalette) -> None:
        self.ov_card.configure(fg_color=t.bg_card, border_color=t.border_card)
        self.st_card.configure(fg_color=t.bg_card, border_color=t.border_card)
        self.theme_seg.configure(selected_color=t.accent, selected_hover_color=t.accent_hover)

    def _on_theme_changed(self, value: str) -> None:
        self.ctx.settings.ui_theme = value
        self.ctx.save_settings()
        self.ctx.apply_theme()
        self.ctx.log(f"[THEME] Switched theme to '{value}'.")

    def _save_all(self) -> None:
        s = self.ctx.settings
        s.raw_data_root = self.raw_dir_var.get().strip() or s.raw_data_root
        s.formatted_data_root = self.fmt_dir_var.get().strip() or s.formatted_data_root
        s.capture_resolution = self.res_var.get()
        s.ui_theme = self.theme_var.get()
        s.jpeg_quality = int(self.jpeg_q_var.get())
        s.global_hotkeys_enabled = bool(self.hotkeys_var.get())
        s.audio_chimes_enabled = bool(self.chimes_var.get())
        self._apply_overlay()
        self.ctx.refresh_disk()
        self.ctx.log("[SETTINGS] Preferences saved.")
