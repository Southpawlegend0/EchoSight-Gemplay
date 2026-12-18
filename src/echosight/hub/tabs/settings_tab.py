"""Tab 6: Hub Settings, Floating HUD Overlay Controls, Online/Anti-Cheat Safety Guard & Watchlist."""

from __future__ import annotations

import tkinter as tk
from tkinter import filedialog, messagebox

import customtkinter as ctk

from echosight.config import CAPTURE_RESOLUTION_PRESETS
from echosight.hub.tabs.base import HubContext
from echosight.hub.theme import ThemePalette
from echosight.safety_guard import WatchlistEntry, get_effective_watchlist


class SettingsTab(ctk.CTkFrame):
    """Persistent Hub preferences including overlay, hotkeys, and editable anti-cheat watchlist."""

    def __init__(self, master: ctk.CTkBaseClass, ctx: HubContext) -> None:
        super().__init__(master, fg_color="transparent")
        self.ctx = ctx
        self._opacity_save_after_id: str | None = None
        self._watchlist_entries: list[WatchlistEntry] = []
        self._watchlist_by_label: dict[str, WatchlistEntry] = {}

        s = ctx.settings
        self.raw_dir_var = tk.StringVar(value=s.raw_data_root)
        self.fmt_dir_var = tk.StringVar(value=s.formatted_data_root)
        self.res_var = tk.StringVar(value=s.capture_resolution)
        self.theme_var = tk.StringVar(value=s.ui_theme)
        self.jpeg_q_var = tk.IntVar(value=s.jpeg_quality)
        self.hotkeys_var = tk.BooleanVar(value=s.global_hotkeys_enabled)
        self.chimes_var = tk.BooleanVar(value=s.audio_chimes_enabled)
        self.safety_guard_var = tk.BooleanVar(value=s.online_safety_guard_enabled)
        self.auto_exit_ac_var = tk.BooleanVar(value=s.online_safety_auto_exit_on_anticheat)
        self.watchlist_sel_var = tk.StringVar(value="")
        self.custom_watch_var = tk.StringVar(value="")

        self.overlay_on_var = tk.BooleanVar(value=s.overlay_enabled)
        self.overlay_auto_var = tk.BooleanVar(value=s.overlay_auto_show_only)
        self.overlay_lock_var = tk.BooleanVar(value=s.overlay_click_through)
        self.overlay_opacity_var = tk.DoubleVar(value=s.overlay_opacity)
        self.overlay_pos_var = tk.StringVar(value=s.overlay_position)

        self._build_ui()
        self._refresh_watchlist_dropdown()

    def _build_ui(self) -> None:
        t = self.ctx.theme
        self.scroll = ctk.CTkScrollableFrame(self, fg_color="transparent", corner_radius=0)
        self.scroll.pack(fill="both", expand=True)

        # Card 1: Floating HUD Overlay & Appearance Theme
        self.ov_card = ctk.CTkFrame(
            self.scroll, corner_radius=10, fg_color=t.bg_card, border_width=1, border_color=t.border_card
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
            selected_color="#0e7490" if t.key == "echosight" else t.accent,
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
        self.op_lbl = ctk.CTkLabel(
            sl_row, text=f"Transparency / Opacity: {int(self.overlay_opacity_var.get()*100)}%", width=190, anchor="w"
        )
        self.op_lbl.pack(side="left")
        self.opacity_slider = ctk.CTkSlider(
            sl_row,
            from_=0.20,
            to=1.00,
            variable=self.overlay_opacity_var,
            command=self._on_opacity_slide,
        )
        self.opacity_slider.pack(side="left", fill="x", expand=True, padx=(0, 18))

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
            self.scroll, corner_radius=10, fg_color=t.bg_card, border_width=1, border_color=t.border_card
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
        self.res_hint_lbl = ctk.CTkLabel(
            r0,
            text="('native' saves full display resolution; choose 1080p/720p to reduce disk usage)",
            text_color=t.text_muted,
            font=ctk.CTkFont(size=11),
        )
        self.res_hint_lbl.pack(side="left")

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
            r3,
            text="Global F9 Start/Stop hotkey (F10 kill-switch always active)",
            variable=self.hotkeys_var,
            command=self._save_all,
        ).pack(side="left", padx=(0, 18))
        ctk.CTkSwitch(
            r3, text="Audio chimes", variable=self.chimes_var, command=self._save_all
        ).pack(side="left", padx=(0, 18))

        self.q_lbl = ctk.CTkLabel(r3, text=f"JPEG Quality: {self.jpeg_q_var.get()}")
        self.q_lbl.pack(side="left", padx=(0, 8))
        ctk.CTkSlider(
            r3,
            from_=65,
            to=100,
            number_of_steps=35,
            variable=self.jpeg_q_var,
            width=110,
            command=lambda v: self.q_lbl.configure(text=f"JPEG Quality: {int(float(v))}"),
        ).pack(side="left")

        bar = ctk.CTkFrame(spad, fg_color="transparent")
        bar.pack(fill="x")
        self.btn_save = ctk.CTkButton(
            bar,
            text="Save All Settings",
            width=150,
            fg_color=t.accent,
            hover_color=t.accent_hover,
            text_color=t.accent_text,
            command=self._save_all,
        )
        self.btn_save.pack(side="left", padx=(0, 10))
        self.btn_wizard = ctk.CTkButton(
            bar,
            text="Re-run Guided Setup Wizard",
            fg_color=t.bg_btn_secondary,
            hover_color=t.bg_btn_secondary_hover,
            command=self.ctx.reopen_setup_wizard,
        )
        self.btn_wizard.pack(side="right")

        # Card 3: Online / Anti-Cheat Safety Guard & Configurable Watchlist
        self.safety_card = ctk.CTkFrame(
            self.scroll, corner_radius=10, fg_color=t.bg_card, border_width=1, border_color=t.border_card
        )
        self.safety_card.pack(fill="x", pady=(0, 6))
        safepad = ctk.CTkFrame(self.safety_card, fg_color="transparent")
        safepad.pack(fill="x", padx=16, pady=12)

        ctk.CTkLabel(
            safepad,
            text="Online / Anti-Cheat Last-Chance Safety Guard",
            font=ctk.CTkFont(size=14, weight="bold"),
        ).pack(anchor="w", pady=(0, 4))
        self.safety_desc_lbl = ctk.CTkLabel(
            safepad,
            text="Read-only 1s process/window monitor (zero OpenProcess calls). Auto-halts capture/replay if a protected title opens.",
            text_color=t.text_muted,
            font=ctk.CTkFont(size=11),
        )
        self.safety_desc_lbl.pack(anchor="w", pady=(0, 8))

        sw1 = ctk.CTkFrame(safepad, fg_color="transparent")
        sw1.pack(fill="x", pady=(0, 6))
        ctk.CTkSwitch(
            sw1,
            text="Enable Last-Chance Online / Anti-Cheat Safety Guard",
            variable=self.safety_guard_var,
            command=self._on_safety_toggle,
        ).pack(side="left", padx=(0, 22))
        self.auto_exit_switch = ctk.CTkSwitch(
            sw1,
            text="Auto-Exit EchoSight immediately if an anti-cheat runtime launches",
            variable=self.auto_exit_ac_var,
            command=self._save_all,
        )
        self.auto_exit_switch.pack(side="left")

        # Watchlist Dropdown + Remove (Not Recommended)
        self.watch_count_lbl = ctk.CTkLabel(
            safepad,
            text="Monitored Anti-Cheat Runtimes & Protected Game .exes:",
            font=ctk.CTkFont(size=12, weight="bold"),
        )
        self.watch_count_lbl.pack(anchor="w", pady=(6, 4))

        wrow = ctk.CTkFrame(safepad, fg_color="transparent")
        wrow.pack(fill="x", pady=(0, 8))
        self.watchlist_menu = ctk.CTkOptionMenu(
            wrow,
            variable=self.watchlist_sel_var,
            values=["(none)"],
            fg_color=t.bg_btn_secondary,
            button_color=t.accent,
            button_hover_color=t.accent_hover,
            width=460,
        )
        self.watchlist_menu.pack(side="left", fill="x", expand=True, padx=(0, 8))

        self.btn_remove_watch = ctk.CTkButton(
            wrow,
            text="Remove Selected (Not Recommended)",
            width=235,
            fg_color=t.danger_bg,
            hover_color="#7f1d1d",
            text_color=t.danger,
            command=self._remove_selected_watchlist,
        )
        self.btn_remove_watch.pack(side="right")

        # Add Custom Entry + Restore Defaults
        arow = ctk.CTkFrame(safepad, fg_color="transparent")
        arow.pack(fill="x")
        self.custom_watch_entry = ctk.CTkEntry(
            arow,
            textvariable=self.custom_watch_var,
            placeholder_text="Add custom .exe (e.g. mygame.exe) or window title to block...",
        )
        self.custom_watch_entry.pack(side="left", fill="x", expand=True, padx=(0, 8))
        self.custom_watch_entry.bind("<Return>", lambda _e: self._add_custom_watchlist())

        self.btn_add_watch = ctk.CTkButton(
            arow,
            text="+ Add Entry",
            width=105,
            fg_color=t.accent,
            hover_color=t.accent_hover,
            text_color=t.accent_text,
            command=self._add_custom_watchlist,
        )
        self.btn_add_watch.pack(side="left", padx=(0, 8))

        self.btn_restore_watch = ctk.CTkButton(
            arow,
            text="Restore Built-in Defaults",
            width=165,
            fg_color=t.bg_btn_secondary,
            hover_color=t.bg_btn_secondary_hover,
            command=self._restore_default_watchlist,
        )
        self.btn_restore_watch.pack(side="right")

        self._sync_safety_switch_state()

    def _sync_safety_switch_state(self) -> None:
        self.auto_exit_switch.configure(
            state="normal" if self.safety_guard_var.get() else "disabled"
        )

    def _on_safety_toggle(self) -> None:
        self._sync_safety_switch_state()
        self._save_all()

    def _refresh_watchlist_dropdown(self) -> None:
        s = self.ctx.settings
        entries = get_effective_watchlist(
            custom_blocklist=s.online_safety_custom_blocklist,
            ignored_entries=s.online_safety_ignored_entries,
        )
        self._watchlist_entries = entries
        self._watchlist_by_label = {e.label: e for e in entries}
        labels = [e.label for e in entries] if entries else ["(Watchlist empty — not recommended)"]

        ac_count = sum(1 for e in entries if e.category == "anti_cheat")
        game_count = sum(1 for e in entries if e.category == "protected_game")
        custom_count = sum(1 for e in entries if e.category == "custom")
        ignored_count = len(s.online_safety_ignored_entries)
        ignored_suffix = f"  •  {ignored_count} built-in removed" if ignored_count else ""
        self.watch_count_lbl.configure(
            text=(
                f"Monitored Watchlist ({len(entries)} active: {ac_count} Anti-Cheat, "
                f"{game_count} Game .exe, {custom_count} Custom{ignored_suffix}):"
            )
        )
        self.watchlist_menu.configure(values=labels)
        if self.watchlist_sel_var.get() not in labels:
            self.watchlist_sel_var.set(labels[0])
        self.btn_remove_watch.configure(state="normal" if entries else "disabled")
        self.btn_restore_watch.configure(state="normal" if ignored_count > 0 else "disabled")

    def _add_custom_watchlist(self) -> None:
        entry = self.custom_watch_var.get().strip()
        if not entry:
            return
        s = self.ctx.settings
        low = entry.lower()
        # If the user re-adds a previously ignored built-in entry, restore it cleanly
        prev_ignored = [x for x in s.online_safety_ignored_entries if x.lower() != low]
        if len(prev_ignored) != len(s.online_safety_ignored_entries):
            s.online_safety_ignored_entries = prev_ignored
            self.ctx.log(f"[SAFETY GUARD] Restored built-in watchlist entry: {entry}")
        else:
            existing = {x.lower() for x in s.online_safety_custom_blocklist}
            if low not in existing:
                s.online_safety_custom_blocklist.append(entry)
                self.ctx.log(f"[SAFETY GUARD] Added custom watchlist entry: {entry}")
        self.custom_watch_var.set("")
        self.ctx.save_settings()
        self._refresh_watchlist_dropdown()

    def _remove_selected_watchlist(self) -> None:
        label = self.watchlist_sel_var.get()
        entry = self._watchlist_by_label.get(label)
        if entry is None:
            return
        s = self.ctx.settings
        if entry.builtin:
            confirmed = messagebox.askyesno(
                "Remove Built-in Protection? (Not Recommended)",
                f"Removing '{entry.key}' disables automatic safety detection for this "
                f"{'anti-cheat runtime' if entry.category == 'anti_cheat' else 'protected online game'}.\n\n"
                "This is NOT recommended — running input capture/injection alongside anti-cheat "
                "software can risk account bans.\n\nRemove anyway?",
            )
            if not confirmed:
                return
            if entry.key.lower() not in {x.lower() for x in s.online_safety_ignored_entries}:
                s.online_safety_ignored_entries.append(entry.key)
            self.ctx.log(f"[SAFETY GUARD] Removed built-in entry (user override): {entry.key}")
        else:
            s.online_safety_custom_blocklist = [
                x for x in s.online_safety_custom_blocklist if x.lower() != entry.key.lower()
            ]
            self.ctx.log(f"[SAFETY GUARD] Removed custom watchlist entry: {entry.key}")

        self.ctx.save_settings()
        self._refresh_watchlist_dropdown()

    def _restore_default_watchlist(self) -> None:
        self.ctx.settings.online_safety_ignored_entries = []
        self.ctx.save_settings()
        self._refresh_watchlist_dropdown()
        self.ctx.log("[SAFETY GUARD] Restored all built-in anti-cheat and protected game entries.")

    def sync_from_settings(self) -> None:
        s = self.ctx.settings
        self.raw_dir_var.set(s.raw_data_root)
        self.fmt_dir_var.set(s.formatted_data_root)
        self.res_var.set(s.capture_resolution)
        self.theme_var.set(s.ui_theme)
        self.jpeg_q_var.set(s.jpeg_quality)
        self.q_lbl.configure(text=f"JPEG Quality: {s.jpeg_quality}")
        self.hotkeys_var.set(s.global_hotkeys_enabled)
        self.chimes_var.set(s.audio_chimes_enabled)
        self.safety_guard_var.set(s.online_safety_guard_enabled)
        self.auto_exit_ac_var.set(s.online_safety_auto_exit_on_anticheat)
        self._sync_safety_switch_state()
        self._refresh_watchlist_dropdown()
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
        val = round(float(value), 2)
        self.op_lbl.configure(text=f"Transparency / Opacity: {int(val * 100)}%")
        self.ctx.settings.overlay_opacity = val
        # Apply live visually without hitting disk on every drag pixel
        self.ctx.apply_overlay_settings()
        if self._opacity_save_after_id is not None:
            try:
                self.after_cancel(self._opacity_save_after_id)
            except Exception:
                pass
        self._opacity_save_after_id = self.after(250, self._commit_debounced_opacity)

    def _commit_debounced_opacity(self) -> None:
        self._opacity_save_after_id = None
        self.ctx.save_settings()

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
        self.safety_card.configure(fg_color=t.bg_card, border_color=t.border_card)
        self.res_hint_lbl.configure(text_color=t.text_muted)
        self.safety_desc_lbl.configure(text_color=t.text_muted)
        self.btn_save.configure(fg_color=t.accent, hover_color=t.accent_hover, text_color=t.accent_text)
        self.btn_wizard.configure(fg_color=t.bg_btn_secondary, hover_color=t.bg_btn_secondary_hover)
        self.watchlist_menu.configure(
            fg_color=t.bg_btn_secondary, button_color=t.accent, button_hover_color=t.accent_hover
        )
        self.btn_remove_watch.configure(fg_color=t.danger_bg, text_color=t.danger)
        self.btn_add_watch.configure(fg_color=t.accent, hover_color=t.accent_hover, text_color=t.accent_text)
        self.btn_restore_watch.configure(fg_color=t.bg_btn_secondary, hover_color=t.bg_btn_secondary_hover)
        self.theme_seg.configure(
            selected_color="#0e7490" if t.key == "echosight" else t.accent,
            selected_hover_color=t.accent_hover,
        )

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
        s.online_safety_guard_enabled = bool(self.safety_guard_var.get())
        s.online_safety_auto_exit_on_anticheat = bool(self.auto_exit_ac_var.get())
        self._apply_overlay()
        self.ctx.refresh_disk()
        self.ctx.log("[SETTINGS] Preferences saved.")
