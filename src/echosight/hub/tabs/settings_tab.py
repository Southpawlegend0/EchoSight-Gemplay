"""Tab 7: Hub Settings, Floating HUD Overlay Controls, Online/Anti-Cheat Safety Guard & Watchlist."""

from __future__ import annotations

import threading
import tkinter as tk
from tkinter import filedialog, messagebox

import customtkinter as ctk

from echosight.capture_audio import list_input_mic_devices
from echosight.config import CAPTURE_RESOLUTION_PRESETS
from echosight.hub.tabs.base import HubContext
from echosight.hub.theme import ThemePalette
from echosight.safety_guard import WatchlistEntry, get_effective_watchlist

_PTT_KEY_CHOICES: tuple[str, ...] = ("X2", "X1", "CapsLock", "Grave", "RAlt", "RCtrl", "F8", "V", "T")
_THEME_KEY_TO_LABEL = {
    "echosight": "EchoSight Sonar",
    "dark": "Classic Dark",
}
_THEME_LABEL_TO_KEY = {v: k for k, v in _THEME_KEY_TO_LABEL.items()}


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
        self.device_idx_var = tk.StringVar(value=str(s.device_idx))
        self.monitor_idx_var = tk.StringVar(value=str(s.monitor_idx))
        self.theme_var = tk.StringVar(value=_THEME_KEY_TO_LABEL.get(s.ui_theme, "EchoSight Sonar"))
        self.jpeg_q_var = tk.IntVar(value=s.jpeg_quality)
        self.hotkeys_var = tk.BooleanVar(value=s.global_hotkeys_enabled)
        self.chimes_var = tk.BooleanVar(value=s.audio_chimes_enabled)
        self.store_api_key_var = tk.BooleanVar(value=s.store_api_key_in_config)
        self.safety_guard_var = tk.BooleanVar(value=s.online_safety_guard_enabled)
        self.auto_exit_ac_var = tk.BooleanVar(value=s.online_safety_auto_exit_on_anticheat)
        self.watchlist_sel_var = tk.StringVar(value="")
        self.custom_watch_var = tk.StringVar(value="")

        # Think-Aloud Mic Commentary (§2.3)
        self.mic_enabled_var = tk.BooleanVar(value=s.mic_thinkaloud_enabled)
        self.mic_device_var = tk.StringVar(value=s.mic_device or "(System Default Mic)")
        self.mic_mode_var = tk.StringVar(value="Mute Toggle" if s.mic_mode == "toggle" else "Push-to-Talk")
        self.mic_ptt_key_var = tk.StringVar(value=s.mic_ptt_key or "X2")
        self.mic_preroll_var = tk.StringVar(value=str(s.mic_preroll_ms))
        self.mic_postroll_var = tk.StringVar(value=str(s.mic_postroll_ms))

        self.overlay_on_var = tk.BooleanVar(value=s.overlay_enabled)
        self.overlay_auto_var = tk.BooleanVar(value=s.overlay_auto_show_only)
        self.overlay_lock_var = tk.BooleanVar(value=s.overlay_click_through)
        self.overlay_opacity_var = tk.DoubleVar(value=s.overlay_opacity)
        self.overlay_pos_var = tk.StringVar(value=s.overlay_position)

        self._build_ui()
        self._refresh_watchlist_dropdown()
        self._refresh_mic_devices_async()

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
            values=["EchoSight Sonar", "Classic Dark"],
            variable=self.theme_var,
            selected_color=t.tab_selected,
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
        self.overlay_pos_menu = ctk.CTkOptionMenu(
            sl_row,
            variable=self.overlay_pos_var,
            values=["top-right", "top-left", "bottom-right", "bottom-left", "custom"],
            fg_color=t.bg_btn_secondary,
            button_color=t.accent,
            button_hover_color=t.accent_hover,
            width=130,
            dynamic_resizing=False,
            command=lambda _v: self._apply_overlay(),
        )
        self.overlay_pos_menu.pack(side="left")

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
        self.res_menu = ctk.CTkOptionMenu(
            r0,
            variable=self.res_var,
            values=list(CAPTURE_RESOLUTION_PRESETS),
            fg_color=t.bg_btn_secondary,
            button_color=t.accent,
            button_hover_color=t.accent_hover,
            width=140,
            dynamic_resizing=False,
            command=lambda _v: self._save_all(),
        )
        self.res_menu.pack(side="left", padx=(0, 12))
        ctk.CTkLabel(r0, text="GPU Device:").pack(side="left", padx=(0, 4))
        ctk.CTkEntry(r0, textvariable=self.device_idx_var, width=42).pack(side="left", padx=(0, 10))
        ctk.CTkLabel(r0, text="Monitor:").pack(side="left", padx=(0, 4))
        ctk.CTkEntry(r0, textvariable=self.monitor_idx_var, width=42).pack(side="left", padx=(0, 12))
        self.res_hint_lbl = ctk.CTkLabel(
            r0,
            text="('native' = full display; GPU 0 = primary display adapter)",
            text_color=t.text_muted,
            font=ctk.CTkFont(size=11),
        )
        self.res_hint_lbl.pack(side="left")

        r1 = ctk.CTkFrame(spad, fg_color="transparent")
        r1.pack(fill="x", pady=(0, 6))
        ctk.CTkLabel(r1, text="Raw Storage Root:", width=140, anchor="w").pack(side="left")
        ctk.CTkEntry(r1, textvariable=self.raw_dir_var).pack(side="left", fill="x", expand=True, padx=(0, 8))
        self.btn_browse_raw = ctk.CTkButton(
            r1,
            text="Browse",
            width=85,
            fg_color=t.bg_btn_secondary,
            hover_color=t.bg_btn_secondary_hover,
            command=lambda: self._pick(self.raw_dir_var),
        )
        self.btn_browse_raw.pack(side="right")

        r2 = ctk.CTkFrame(spad, fg_color="transparent")
        r2.pack(fill="x", pady=(0, 10))
        ctk.CTkLabel(r2, text="Formatted Root:", width=140, anchor="w").pack(side="left")
        ctk.CTkEntry(r2, textvariable=self.fmt_dir_var).pack(side="left", fill="x", expand=True, padx=(0, 8))
        self.btn_browse_fmt = ctk.CTkButton(
            r2,
            text="Browse",
            width=85,
            fg_color=t.bg_btn_secondary,
            hover_color=t.bg_btn_secondary_hover,
            command=lambda: self._pick(self.fmt_dir_var),
        )
        self.btn_browse_fmt.pack(side="right")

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

        r3b = ctk.CTkFrame(spad, fg_color="transparent")
        r3b.pack(fill="x")
        ctk.CTkSwitch(
            r3b,
            text="Persist API keys in local config (Windows DPAPI encrypted — unchecked = session / env var only)",
            variable=self.store_api_key_var,
            command=self._save_all,
        ).pack(side="left")

        # Card 2.5: Think-Aloud Microphone Commentary (§2.3)
        self.mic_card = ctk.CTkFrame(
            self.scroll, corner_radius=10, fg_color=t.bg_card, border_width=1, border_color=t.border_card
        )
        self.mic_card.pack(fill="x", pady=(0, 10))
        mpad = ctk.CTkFrame(self.mic_card, fg_color="transparent")
        mpad.pack(fill="x", padx=16, pady=12)

        m_hdr = ctk.CTkFrame(mpad, fg_color="transparent")
        m_hdr.pack(fill="x", pady=(0, 6))
        ctk.CTkLabel(
            m_hdr,
            text="Think-Aloud Mic Commentary (Optional Human Reasoning Track)",
            font=ctk.CTkFont(size=14, weight="bold"),
        ).pack(side="left")
        ctk.CTkSwitch(
            m_hdr,
            text="Enable Think-Aloud Mic",
            variable=self.mic_enabled_var,
            command=self._save_all,
        ).pack(side="right")

        m_r1 = ctk.CTkFrame(mpad, fg_color="transparent")
        m_r1.pack(fill="x", pady=(0, 6))
        ctk.CTkLabel(m_r1, text="Microphone Input:", width=140, anchor="w").pack(side="left")
        self.mic_device_menu = ctk.CTkOptionMenu(
            m_r1,
            variable=self.mic_device_var,
            values=[self.mic_device_var.get()],
            fg_color=t.bg_btn_secondary,
            button_color=t.accent,
            button_hover_color=t.accent_hover,
            width=300,
            dynamic_resizing=False,
            command=lambda _v: self._save_all(),
        )
        self.mic_device_menu.pack(side="left", fill="x", expand=True, padx=(0, 8))
        self.btn_refresh_mic = ctk.CTkButton(
            m_r1,
            text="Refresh Mics",
            width=105,
            fg_color=t.bg_btn_secondary,
            hover_color=t.bg_btn_secondary_hover,
            command=self._refresh_mic_devices_async,
        )
        self.btn_refresh_mic.pack(side="right")

        m_r2 = ctk.CTkFrame(mpad, fg_color="transparent")
        m_r2.pack(fill="x", pady=(0, 6))
        ctk.CTkLabel(m_r2, text="Mode:", width=52, anchor="w").pack(side="left")
        self.mic_mode_menu = ctk.CTkOptionMenu(
            m_r2,
            variable=self.mic_mode_var,
            values=["Push-to-Talk", "Mute Toggle"],
            fg_color=t.bg_btn_secondary,
            button_color=t.accent,
            button_hover_color=t.accent_hover,
            width=130,
            dynamic_resizing=False,
            command=lambda _v: self._save_all(),
        )
        self.mic_mode_menu.pack(side="left", padx=(0, 12))
        ctk.CTkLabel(m_r2, text="PTT Key (Mouse5=X2):").pack(side="left", padx=(0, 4))
        self.mic_ptt_menu = ctk.CTkOptionMenu(
            m_r2,
            variable=self.mic_ptt_key_var,
            values=list(_PTT_KEY_CHOICES),
            fg_color=t.bg_btn_secondary,
            button_color=t.accent,
            button_hover_color=t.accent_hover,
            width=100,
            dynamic_resizing=False,
            command=lambda _v: self._save_all(),
        )
        self.mic_ptt_menu.pack(side="left", padx=(0, 12))
        ctk.CTkLabel(m_r2, text="Pre-roll ms:").pack(side="left", padx=(0, 4))
        ctk.CTkEntry(m_r2, textvariable=self.mic_preroll_var, width=54).pack(side="left", padx=(0, 10))
        ctk.CTkLabel(m_r2, text="Post-roll ms:").pack(side="left", padx=(0, 4))
        ctk.CTkEntry(m_r2, textvariable=self.mic_postroll_var, width=54).pack(side="left")

        self.mic_note_lbl = ctk.CTkLabel(
            mpad,
            text=(
                "Saves silence-padded 16 kHz mono mic_thinkaloud.wav locally (strictly separate from game audio, "
                "never uploaded to Gemini unless explicitly enabled). Chosen PTT key is masked out of action_token — "
                "leave it unbound in target games. Taskbar mic icon lights while recording even during muted silence."
            ),
            text_color=t.text_muted,
            font=ctk.CTkFont(size=11),
            wraplength=920,
            justify="left",
        )
        self.mic_note_lbl.pack(anchor="w")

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
            dynamic_resizing=False,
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

        # Sticky bottom action bar so "Save All Settings" clearly applies to every card
        self.footer_bar = ctk.CTkFrame(
            self, corner_radius=10, fg_color=t.bg_card, border_width=1, border_color=t.border_card
        )
        self.footer_bar.pack(fill="x", pady=(6, 0))
        fpad = ctk.CTkFrame(self.footer_bar, fg_color="transparent")
        fpad.pack(fill="x", padx=14, pady=8)
        self.btn_save = ctk.CTkButton(
            fpad,
            text="Save All Settings",
            width=155,
            height=32,
            fg_color=t.accent,
            hover_color=t.accent_hover,
            text_color=t.accent_text,
            font=ctk.CTkFont(size=12, weight="bold"),
            command=self._save_all,
        )
        self.btn_save.pack(side="left", padx=(0, 10))
        self.btn_wizard = ctk.CTkButton(
            fpad,
            text="Re-run Guided Setup Wizard",
            height=32,
            fg_color=t.bg_btn_secondary,
            hover_color=t.bg_btn_secondary_hover,
            command=self.ctx.reopen_setup_wizard,
        )
        self.btn_wizard.pack(side="right")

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

    def _refresh_mic_devices_async(self) -> None:
        """Enumerate WASAPI/PortAudio microphone input devices off the UI thread (§2.3)."""
        def _worker() -> None:
            try:
                devs = [d.name for d in list_input_mic_devices()]
            except Exception:
                devs = []
            values = ["(System Default Mic)", *devs]
            self.ctx.post_ui(lambda v=values: self._apply_mic_device_list(v) if self.winfo_exists() else None)

        threading.Thread(target=_worker, name="EchoSightMicScan", daemon=True).start()

    def _apply_mic_device_list(self, values: list[str]) -> None:
        cur = self.mic_device_var.get()
        if cur and cur not in values:
            values = [cur, *values]
        self.mic_device_menu.configure(values=values)

    def sync_from_settings(self) -> None:
        s = self.ctx.settings
        self.raw_dir_var.set(s.raw_data_root)
        self.fmt_dir_var.set(s.formatted_data_root)
        self.res_var.set(s.capture_resolution)
        self.device_idx_var.set(str(s.device_idx))
        self.monitor_idx_var.set(str(s.monitor_idx))
        self.theme_var.set(_THEME_KEY_TO_LABEL.get(s.ui_theme, "EchoSight Sonar"))
        self.jpeg_q_var.set(s.jpeg_quality)
        self.q_lbl.configure(text=f"JPEG Quality: {s.jpeg_quality}")
        self.hotkeys_var.set(s.global_hotkeys_enabled)
        self.chimes_var.set(s.audio_chimes_enabled)
        self.store_api_key_var.set(s.store_api_key_in_config)
        self.mic_enabled_var.set(s.mic_thinkaloud_enabled)
        self.mic_device_var.set(s.mic_device or "(System Default Mic)")
        self.mic_mode_var.set("Mute Toggle" if s.mic_mode == "toggle" else "Push-to-Talk")
        self.mic_ptt_key_var.set(s.mic_ptt_key or "X2")
        self.mic_preroll_var.set(str(s.mic_preroll_ms))
        self.mic_postroll_var.set(str(s.mic_postroll_ms))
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
        self.mic_card.configure(fg_color=t.bg_card, border_color=t.border_card)
        self.safety_card.configure(fg_color=t.bg_card, border_color=t.border_card)
        self.footer_bar.configure(fg_color=t.bg_card, border_color=t.border_card)
        self.res_hint_lbl.configure(text_color=t.text_muted)
        self.mic_note_lbl.configure(text_color=t.text_muted)
        self.safety_desc_lbl.configure(text_color=t.text_muted)
        self.btn_save.configure(fg_color=t.accent, hover_color=t.accent_hover, text_color=t.accent_text)
        for btn in (
            self.btn_wizard,
            self.btn_browse_raw,
            self.btn_browse_fmt,
            self.btn_refresh_mic,
            self.btn_restore_watch,
        ):
            btn.configure(fg_color=t.bg_btn_secondary, hover_color=t.bg_btn_secondary_hover)
        for menu in (
            self.overlay_pos_menu,
            self.res_menu,
            self.mic_device_menu,
            self.mic_mode_menu,
            self.mic_ptt_menu,
            self.watchlist_menu,
        ):
            menu.configure(fg_color=t.bg_btn_secondary, button_color=t.accent, button_hover_color=t.accent_hover)
        self.btn_remove_watch.configure(fg_color=t.danger_bg, text_color=t.danger)
        self.btn_add_watch.configure(fg_color=t.accent, hover_color=t.accent_hover, text_color=t.accent_text)
        self.theme_seg.configure(
            selected_color=t.tab_selected,
            selected_hover_color=t.accent_hover,
        )

    def _theme_key(self) -> str:
        raw = self.theme_var.get()
        return _THEME_LABEL_TO_KEY.get(raw, raw if raw in _THEME_KEY_TO_LABEL else "echosight")

    def _on_theme_changed(self, value: str) -> None:
        key = _THEME_LABEL_TO_KEY.get(value, value if value in _THEME_KEY_TO_LABEL else "echosight")
        self.ctx.settings.ui_theme = key
        self.ctx.save_settings()
        self.ctx.apply_theme()
        self.ctx.log(f"[THEME] Switched theme to '{key}'.")

    def _save_all(self) -> None:
        s = self.ctx.settings
        s.raw_data_root = self.raw_dir_var.get().strip() or s.raw_data_root
        s.formatted_data_root = self.fmt_dir_var.get().strip() or s.formatted_data_root
        s.capture_resolution = self.res_var.get()
        try:
            s.device_idx = max(0, int(self.device_idx_var.get().strip()))
        except ValueError:
            s.device_idx = 0
        try:
            s.monitor_idx = max(0, int(self.monitor_idx_var.get().strip()))
        except ValueError:
            s.monitor_idx = 0
        s.ui_theme = self._theme_key()
        s.jpeg_quality = int(self.jpeg_q_var.get())
        s.global_hotkeys_enabled = bool(self.hotkeys_var.get())
        s.audio_chimes_enabled = bool(self.chimes_var.get())
        s.store_api_key_in_config = bool(self.store_api_key_var.get())
        s.mic_thinkaloud_enabled = bool(self.mic_enabled_var.get())
        mic_dev = self.mic_device_var.get().strip()
        s.mic_device = "" if mic_dev == "(System Default Mic)" else mic_dev
        s.mic_mode = "toggle" if self.mic_mode_var.get() == "Mute Toggle" else "ptt"
        ptt = self.mic_ptt_key_var.get().strip() or "X2"
        if ptt.upper() in ("F9", "F10"):
            ptt = "X2"
            self.mic_ptt_key_var.set("X2")
        s.mic_ptt_key = ptt
        try:
            s.mic_preroll_ms = max(0, min(2000, int(self.mic_preroll_var.get().strip())))
        except ValueError:
            s.mic_preroll_ms = 300
        try:
            s.mic_postroll_ms = max(0, min(2000, int(self.mic_postroll_var.get().strip())))
        except ValueError:
            s.mic_postroll_ms = 250
        s.online_safety_guard_enabled = bool(self.safety_guard_var.get())
        s.online_safety_auto_exit_on_anticheat = bool(self.auto_exit_ac_var.get())
        self._apply_overlay()
        self.ctx.sync_tabs()
        self.ctx.refresh_disk()
        self.ctx.log("[SETTINGS] Preferences saved.")
