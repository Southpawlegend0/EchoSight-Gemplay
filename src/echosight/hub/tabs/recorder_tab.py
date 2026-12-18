"""Tab 1: Passive Recorder with selectable WASAPI audio, live VU meter, and session preview card."""

from __future__ import annotations

import json
import shutil
import threading
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

import customtkinter as ctk
from PIL import Image

from echosight.capture_audio import AudioLevelMonitor, list_wasapi_loopback_devices
from echosight.config import CAPTURE_RESOLUTION_PRESETS, DEFAULT_AUDIO_DEVICE
from echosight.hub.tabs.base import HubContext
from echosight.hub.theme import ThemePalette
from echosight.services.recorder_service import SessionSummary, list_recent_sessions
from echosight.services.telemetry import TelemetrySnapshot


class RecorderTab(ctk.CTkFrame):
    """Modular Recorder tab with live audio source selector, VU meter, and session preview."""

    def __init__(self, master: ctk.CTkBaseClass, ctx: HubContext) -> None:
        super().__init__(master, fg_color="transparent")
        self.ctx = ctx
        self._sessions: list[SessionSummary] = []
        self._preview_img_ref: ctk.CTkImage | None = None
        self._current_preview_pil: Image.Image | None = None
        self._current_frames: list[Path] = []
        self._current_tokens_by_idx: dict[int, str] = {}
        self._selection_seq: int = 0
        self._resize_after_id: str | None = None
        self._wide_preview = False
        self._audio_monitor: AudioLevelMonitor | None = None
        self._monitoring_audio = False

        self.game_var = tk.StringVar(value=ctx.settings.last_game)
        self.tag_var = tk.StringVar(value=ctx.settings.last_tag)
        self.res_var = tk.StringVar(value=ctx.settings.capture_resolution)
        self.audio_dev_var = tk.StringVar(value=ctx.settings.audio_device_name)
        self.audio_mode_var = tk.StringVar(value=ctx.settings.audio_channel_mode)

        self._build_ui()
        self.refresh_audio_devices()
        self.refresh_sessions()
        self.after(80, self._poll_idle_vu)

    def _build_ui(self) -> None:
        t = self.ctx.theme
        # Top Configuration Card (layered dark surface with crisp 1px border)
        self.top_card = ctk.CTkFrame(
            self, corner_radius=10, fg_color=t.bg_card, border_width=1, border_color=t.border_card
        )
        self.top_card.pack(fill="x", pady=(0, 10))

        r1 = ctk.CTkFrame(self.top_card, fg_color="transparent")
        r1.pack(fill="x", padx=14, pady=(12, 6))

        ctk.CTkLabel(r1, text="Game:", font=ctk.CTkFont(weight="bold")).pack(side="left", padx=(0, 4))
        self.game_combo = ctk.CTkComboBox(
            r1,
            variable=self.game_var,
            values=self._collect_game_values(),
            width=125,
            command=self._on_game_selected,
        )
        self.game_combo.pack(side="left", padx=(0, 3))
        self.game_combo._entry.bind("<Return>", lambda _e: self._remember_current_game())
        self.game_combo._entry.bind("<FocusOut>", lambda _e: self._remember_current_game())

        self.btn_add_game = ctk.CTkButton(
            r1,
            text="+",
            width=26,
            fg_color=t.bg_btn_secondary,
            hover_color=t.bg_btn_secondary_hover,
            command=self._remember_current_game,
        )
        self.btn_add_game.pack(side="left", padx=(0, 8))

        ctk.CTkLabel(r1, text="Tag:", font=ctk.CTkFont(weight="bold")).pack(side="left", padx=(0, 4))
        self.tag_combo = ctk.CTkComboBox(
            r1,
            variable=self.tag_var,
            values=list(self.ctx.settings.tag_presets),
            width=118,
            command=self._on_tag_selected,
        )
        self.tag_combo.pack(side="left", padx=(0, 3))
        self.tag_combo._entry.bind("<Return>", lambda _e: self._remember_current_tag())
        self.tag_combo._entry.bind("<FocusOut>", lambda _e: self._remember_current_tag())

        self.btn_add_tag = ctk.CTkButton(
            r1,
            text="+",
            width=26,
            fg_color=t.bg_btn_secondary,
            hover_color=t.bg_btn_secondary_hover,
            command=self._remember_current_tag,
        )
        self.btn_add_tag.pack(side="left", padx=(0, 8))

        ctk.CTkLabel(r1, text="Res:", font=ctk.CTkFont(weight="bold")).pack(side="left", padx=(0, 4))
        self.res_menu = ctk.CTkOptionMenu(
            r1,
            variable=self.res_var,
            values=list(CAPTURE_RESOLUTION_PRESETS),
            width=102,
            fg_color=t.bg_btn_secondary,
            button_color=t.accent,
            button_hover_color=t.accent_hover,
            command=self._on_config_changed,
        )
        self.res_menu.pack(side="left", padx=(0, 8))

        ctk.CTkLabel(r1, text="Audio:", font=ctk.CTkFont(weight="bold")).pack(side="left", padx=(0, 4))
        self.audio_menu = ctk.CTkOptionMenu(
            r1,
            variable=self.audio_dev_var,
            values=[DEFAULT_AUDIO_DEVICE],
            width=185,
            fg_color=t.bg_btn_secondary,
            button_color=t.accent,
            button_hover_color=t.accent_hover,
            command=self._on_audio_device_changed,
        )
        self.audio_menu.pack(side="left", padx=(0, 4))

        ctk.CTkButton(
            r1, text="↻", width=28, fg_color=t.bg_btn_secondary, hover_color=t.bg_btn_secondary_hover, command=self.refresh_audio_devices
        ).pack(side="left", padx=(0, 6))

        self.mode_seg = ctk.CTkSegmentedButton(
            r1,
            values=["stereo", "raw"],
            variable=self.audio_mode_var,
            selected_color="#0e7490" if t.key == "echosight" else t.accent,
            selected_hover_color=t.accent_hover,
            text_color=t.text_primary,
            command=self._on_config_changed,
            width=98,
        )
        self.mode_seg.pack(side="right")

        # Row 2: Live Action Controls + Stereo VU Meter
        r2 = ctk.CTkFrame(self.top_card, fg_color="transparent")
        r2.pack(fill="x", padx=14, pady=(4, 12))

        self.btn_start = ctk.CTkButton(
            r2,
            text="●  Start Recording  (F9)",
            fg_color=t.accent,
            hover_color=t.accent_hover,
            text_color=t.accent_text,
            font=ctk.CTkFont(size=13, weight="bold"),
            height=38,
            width=195,
            command=self.start_recording,
        )
        self.btn_start.pack(side="left", padx=(0, 8))

        self.btn_stop = ctk.CTkButton(
            r2,
            text="■  Stop  (F9)",
            fg_color="#1a1218",
            hover_color="#dc2626",
            text_color="#ffffff",
            text_color_disabled="#6e4b54",
            border_width=1,
            border_color="#381d25",
            font=ctk.CTkFont(size=13, weight="bold"),
            height=38,
            width=125,
            state="disabled",
            command=self.stop_recording,
        )
        self.btn_stop.pack(side="left", padx=(0, 14))

        # Live stats & VU
        self.stats_box = ctk.CTkFrame(
            r2, fg_color=t.bg_well, corner_radius=8, border_width=1, border_color=t.border_subtle
        )
        self.stats_box.pack(side="left", fill="x", expand=True)

        self.stats_label = ctk.CTkLabel(
            self.stats_box,
            text="Elapsed: 0.0s  •  Windows: 0  •  Frames: 0 (0 drop)",
            font=ctk.CTkFont(family="Consolas", size=11),
            text_color=t.text_muted,
        )
        self.stats_label.pack(side="left", padx=10, pady=8)

        vu_wrap = ctk.CTkFrame(self.stats_box, fg_color="transparent")
        vu_wrap.pack(side="right", padx=10)

        self.btn_vu = ctk.CTkButton(
            vu_wrap,
            text="Test Audio",
            width=82,
            height=24,
            font=ctk.CTkFont(size=11),
            fg_color=t.bg_btn_secondary,
            hover_color=t.bg_btn_secondary_hover,
            command=self._toggle_audio_monitor,
        )
        self.btn_vu.pack(side="left", padx=(0, 8))

        self.vu_canvas = tk.Canvas(vu_wrap, width=90, height=14, bg=t.bg_btn_secondary, highlightthickness=0)
        self.vu_canvas.pack(side="left")
        self._bar_l = self.vu_canvas.create_rectangle(0, 2, 0, 6, fill=t.success, width=0)
        self._bar_r = self.vu_canvas.create_rectangle(0, 8, 0, 12, fill=t.accent, width=0)

        # Bottom Draggable Split Pane: Sessions Table (Left) <-> Resizable Session Preview (Right)
        self.paned = tk.PanedWindow(
            self,
            orient=tk.HORIZONTAL,
            bg=t.border_card,
            bd=0,
            sashwidth=7,
            sashpad=2,
            sashrelief=tk.FLAT,
            opaqueresize=True,
        )
        self.paned.pack(fill="both", expand=True)

        self.left_card = ctk.CTkFrame(
            self.paned, corner_radius=10, fg_color=t.bg_card, border_width=1, border_color=t.border_card
        )
        self.paned.add(self.left_card, minsize=420, stretch="always")

        lhdr = ctk.CTkFrame(self.left_card, fg_color="transparent")
        lhdr.pack(fill="x", padx=12, pady=(10, 6))
        ctk.CTkLabel(lhdr, text="Recorded Sessions", font=ctk.CTkFont(size=13, weight="bold")).pack(side="left")
        ctk.CTkButton(
            lhdr, text="Refresh", width=72, height=26, fg_color=t.bg_btn_secondary, hover_color=t.bg_btn_secondary_hover, command=self.refresh_sessions
        ).pack(side="right")

        style = ttk.Style()
        try:
            style.theme_use("clam")
        except Exception:
            pass
        style.configure(
            "EchoSight.Treeview",
            background=t.bg_well,
            foreground=t.text_primary,
            fieldbackground=t.bg_well,
            bordercolor=t.border_subtle,
            lightcolor=t.bg_well,
            darkcolor=t.bg_well,
            rowheight=26,
            borderwidth=0,
            relief="flat",
        )
        style.layout("EchoSight.Treeview", [("EchoSight.Treeview.treearea", {"sticky": "nswe"})])
        style.configure(
            "EchoSight.Treeview.Heading",
            background=t.bg_btn_secondary,
            foreground=t.text_muted,
            bordercolor=t.border_subtle,
            lightcolor=t.bg_btn_secondary,
            darkcolor=t.bg_btn_secondary,
            relief="flat",
            padding=(6, 6),
            font=("Segoe UI", 9, "bold"),
        )
        style.map(
            "EchoSight.Treeview.Heading",
            background=[("active", t.bg_btn_secondary_hover)],
            foreground=[("active", t.text_primary)],
        )
        style.map(
            "EchoSight.Treeview",
            background=[("selected", "#0e7490" if t.key == "echosight" else t.accent_hover)],
            foreground=[("selected", "#ffffff")],
        )

        cols = ("game", "tag", "stamp", "dur", "win", "size")
        self.tree = ttk.Treeview(self.left_card, columns=cols, show="headings", style="EchoSight.Treeview")
        self.tree.heading("game", text="Game")
        self.tree.heading("tag", text="Tag")
        self.tree.heading("stamp", text="Session Folder")
        self.tree.heading("dur", text="Duration")
        self.tree.heading("win", text="5 Hz Win")
        self.tree.heading("size", text="Size")
        self.tree.column("game", width=90)
        self.tree.column("tag", width=85)
        self.tree.column("stamp", width=185)
        self.tree.column("dur", width=62, anchor="e")
        self.tree.column("win", width=68, anchor="e")
        self.tree.column("size", width=68, anchor="e")
        self.tree.pack(fill="both", expand=True, padx=10, pady=(0, 10))
        self.tree.bind("<<TreeviewSelect>>", self._on_session_selected)
        self.tree.bind("<Double-1>", lambda _e: self._open_selected())

        # Right Resizable Session Preview Card
        self.right_card = ctk.CTkFrame(
            self.paned, corner_radius=10, fg_color=t.bg_card, border_width=1, border_color=t.border_card
        )
        self.paned.add(self.right_card, minsize=300, width=380, stretch="always")

        rhdr = ctk.CTkFrame(self.right_card, fg_color="transparent")
        rhdr.pack(fill="x", padx=12, pady=(10, 6))
        ctk.CTkLabel(rhdr, text="Session Preview", font=ctk.CTkFont(size=13, weight="bold")).pack(side="left")
        self.btn_wide_preview = ctk.CTkButton(
            rhdr,
            text="⇄ Wide",
            width=66,
            height=24,
            font=ctk.CTkFont(size=11),
            fg_color=t.bg_btn_secondary,
            hover_color=t.bg_btn_secondary_hover,
            command=self._toggle_wide_preview,
        )
        self.btn_wide_preview.pack(side="right")

        self.preview_container = ctk.CTkFrame(self.right_card, fg_color=t.bg_well, corner_radius=8)
        self.preview_container.pack(fill="both", expand=True, padx=12, pady=(0, 6))
        self.preview_container.bind("<Configure>", self._on_preview_resize)

        self.preview_img_lbl = ctk.CTkLabel(
            self.preview_container,
            text="Select a session to inspect\n(drag divider left to enlarge)",
            fg_color="transparent",
            text_color=t.text_muted,
        )
        self.preview_img_lbl.pack(fill="both", expand=True, padx=6, pady=6)

        # Frame Scrubber Row
        scrub_row = ctk.CTkFrame(self.right_card, fg_color="transparent")
        scrub_row.pack(fill="x", padx=12, pady=(0, 4))
        self.scrub_lbl = ctk.CTkLabel(
            scrub_row,
            text="Frame: —",
            font=ctk.CTkFont(family="Consolas", size=10),
            text_color=t.text_muted,
            width=105,
            anchor="w",
        )
        self.scrub_lbl.pack(side="left")
        self.scrub_slider = ctk.CTkSlider(
            scrub_row,
            from_=0,
            to=1,
            number_of_steps=1,
            progress_color=t.accent,
            command=self._on_scrub_frame,
        )
        self.scrub_slider.set(0)
        self.scrub_slider.configure(state="disabled")
        self.scrub_slider.pack(side="left", fill="x", expand=True, padx=(6, 0))

        self.token_preview_lbl = ctk.CTkLabel(
            self.right_card,
            text="",
            font=ctk.CTkFont(family="Consolas", size=10),
            text_color=t.accent,
            anchor="w",
            justify="left",
        )
        self.token_preview_lbl.pack(fill="x", padx=12, pady=(0, 4))

        self.preview_meta_lbl = ctk.CTkLabel(
            self.right_card,
            text="No session selected",
            justify="left",
            anchor="w",
            font=ctk.CTkFont(size=11),
            text_color=t.text_muted,
        )
        self.preview_meta_lbl.pack(fill="x", padx=12, pady=(0, 8))

        btn_row = ctk.CTkFrame(self.right_card, fg_color="transparent")
        btn_row.pack(fill="x", padx=12, pady=(0, 10))

        self.btn_open_sess = ctk.CTkButton(
            btn_row,
            text="Open Folder",
            fg_color=t.bg_btn_secondary,
            hover_color=t.bg_btn_secondary_hover,
            command=self._open_selected,
        )
        self.btn_open_sess.pack(side="left", fill="x", expand=True, padx=(0, 6))
        self.btn_replay_sess = ctk.CTkButton(
            btn_row,
            text="Send to Replay",
            fg_color=t.accent,
            hover_color=t.accent_hover,
            text_color=t.accent_text,
            font=ctk.CTkFont(weight="bold"),
            command=self._send_to_replay,
        )
        self.btn_replay_sess.pack(side="left", fill="x", expand=True, padx=(0, 6))
        ctk.CTkButton(
            btn_row,
            text="Delete",
            width=68,
            fg_color=t.danger_bg,
            hover_color="#7f1d1d",
            text_color="#fca5a5",
            command=self._delete_selected,
        ).pack(side="right")

    def apply_theme(self, t: ThemePalette) -> None:
        self.paned.configure(bg=t.border_card)
        self.top_card.configure(fg_color=t.bg_card, border_color=t.border_card)
        self.left_card.configure(fg_color=t.bg_card, border_color=t.border_card)
        self.right_card.configure(fg_color=t.bg_card, border_color=t.border_card)
        self.preview_container.configure(fg_color=t.bg_well)
        self.scrub_slider.configure(progress_color=t.accent)
        self.token_preview_lbl.configure(text_color=t.accent)
        self.btn_wide_preview.configure(fg_color=t.bg_btn_secondary, hover_color=t.bg_btn_secondary_hover)
        self.stats_box.configure(fg_color=t.bg_well, border_color=t.border_subtle)
        self.stats_label.configure(text_color=t.text_muted)
        self.btn_start.configure(fg_color=t.accent, hover_color=t.accent_hover, text_color=t.accent_text)
        self.btn_replay_sess.configure(fg_color=t.accent, hover_color=t.accent_hover, text_color=t.accent_text)
        self.btn_open_sess.configure(fg_color=t.bg_btn_secondary, hover_color=t.bg_btn_secondary_hover)
        self.res_menu.configure(fg_color=t.bg_btn_secondary, button_color=t.accent, button_hover_color=t.accent_hover)
        self.audio_menu.configure(fg_color=t.bg_btn_secondary, button_color=t.accent, button_hover_color=t.accent_hover)
        self.mode_seg.configure(
            selected_color="#0e7490" if t.key == "echosight" else t.accent,
            selected_hover_color=t.accent_hover,
        )
        self.vu_canvas.configure(bg=t.bg_btn_secondary)
        self.vu_canvas.itemconfig(self._bar_l, fill=t.success)
        self.vu_canvas.itemconfig(self._bar_r, fill=t.accent)
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except Exception:
            pass
        style.configure(
            "EchoSight.Treeview",
            background=t.bg_well,
            foreground=t.text_primary,
            fieldbackground=t.bg_well,
            bordercolor=t.border_subtle,
            lightcolor=t.bg_well,
            darkcolor=t.bg_well,
        )
        style.configure(
            "EchoSight.Treeview.Heading",
            background=t.bg_btn_secondary,
            foreground=t.text_muted,
            bordercolor=t.border_subtle,
            lightcolor=t.bg_btn_secondary,
            darkcolor=t.bg_btn_secondary,
        )
        style.map(
            "EchoSight.Treeview",
            background=[("selected", "#0e7490" if t.key == "echosight" else t.accent_hover)],
            foreground=[("selected", "#ffffff")],
        )

    # ------------------------------------------------------------------
    # Actions & Telemetry
    # ------------------------------------------------------------------

    def _collect_game_values(self) -> list[str]:
        """Combine saved game_presets with any game folders already recorded on disk."""
        values = list(self.ctx.settings.game_presets)
        seen = {v.lower() for v in values}
        raw_root = Path(self.ctx.settings.raw_data_root)
        if raw_root.exists():
            try:
                for child in sorted(raw_root.iterdir()):
                    if child.is_dir() and not child.name.startswith("_") and child.name.lower() not in seen:
                        values.append(child.name)
                        seen.add(child.name.lower())
            except OSError:
                pass
        if self.ctx.settings.last_game and self.ctx.settings.last_game.lower() not in seen:
            values.append(self.ctx.settings.last_game)
        return values

    def _remember_current_game(self) -> str:
        """Persist any newly typed game name into the dropdown list and config store."""
        typed = self.game_var.get().strip()
        if not typed:
            return self.ctx.settings.last_game
        was_new = typed.lower() not in {g.lower() for g in self.ctx.settings.game_presets}
        canonical = self.ctx.settings.add_game_preset(typed)
        self.game_var.set(canonical)
        self.game_combo.configure(values=self._collect_game_values())
        self.ctx.save_settings()
        if was_new:
            self.ctx.log(f"[HUB] Added '{canonical}' to Game dropdown.")
        return canonical

    def _on_game_selected(self, value: str) -> None:
        self.game_var.set(value)
        self._remember_current_game()

    def _remember_current_tag(self) -> str:
        """Persist any newly typed session tag into the dropdown list and config store."""
        typed = self.tag_var.get().strip()
        if not typed:
            return self.ctx.settings.last_tag
        was_new = typed.lower().replace(" ", "_") not in {t.lower() for t in self.ctx.settings.tag_presets}
        canonical = self.ctx.settings.add_tag_preset(typed)
        self.tag_var.set(canonical)
        self.tag_combo.configure(values=list(self.ctx.settings.tag_presets))
        self.ctx.save_settings()
        if was_new:
            self.ctx.log(f"[HUB] Added '{canonical}' to Tag dropdown.")
        return canonical

    def _on_tag_selected(self, value: str) -> None:
        self.tag_var.set(value)
        self._remember_current_tag()

    def sync_from_settings(self) -> None:
        self.game_var.set(self.ctx.settings.last_game)
        self.game_combo.configure(values=self._collect_game_values())
        self.tag_var.set(self.ctx.settings.last_tag)
        self.tag_combo.configure(values=list(self.ctx.settings.tag_presets))
        self.res_var.set(self.ctx.settings.capture_resolution)
        self.audio_dev_var.set(self.ctx.settings.audio_device_name)
        self.audio_mode_var.set(self.ctx.settings.audio_channel_mode)
        self.refresh_sessions()

    def refresh_audio_devices(self) -> None:
        values = [DEFAULT_AUDIO_DEVICE]
        try:
            values.extend(d.name for d in list_wasapi_loopback_devices())
        except Exception as exc:
            self.ctx.log(f"[AUDIO] Could not enumerate WASAPI devices: {exc}")
        if self.audio_dev_var.get() not in values:
            values.append(self.audio_dev_var.get())
        self.audio_menu.configure(values=values)

    def _on_config_changed(self, *_args) -> None:
        self._remember_current_game()
        self._remember_current_tag()
        self.ctx.settings.capture_resolution = self.res_var.get()
        self.ctx.settings.audio_device_name = self.audio_dev_var.get()
        self.ctx.settings.audio_channel_mode = self.audio_mode_var.get()
        self.ctx.save_settings()

    def _on_audio_device_changed(self, *_args) -> None:
        self._on_config_changed()
        if self._monitoring_audio:
            self._stop_audio_monitor()
            self._start_audio_monitor()

    def start_recording(self) -> None:
        if self.ctx.replayer.is_running:
            messagebox.showwarning("Busy", "Stop replay before starting a recording.")
            return
        self._on_config_changed()
        if not self.ctx.check_online_safety(self.ctx.settings.last_game):
            return
        self._stop_audio_monitor()
        cfg = self.ctx.settings.to_capture_config()
        if self.ctx.recorder.start(
            game=self.ctx.settings.last_game,
            tag=self.ctx.settings.last_tag,
            cfg=cfg,
        ):
            self.btn_start.configure(state="disabled")
            self.btn_stop.configure(state="normal", fg_color=self.ctx.theme.danger, border_color=self.ctx.theme.danger)

    def stop_recording(self) -> None:
        if self.ctx.recorder.is_recording:
            self.ctx.recorder.stop()

    def update_telemetry(self, snap: TelemetrySnapshot) -> None:
        if snap.state == "RECORDING":
            self.btn_start.configure(state="disabled")
            self.btn_stop.configure(state="normal", fg_color=self.ctx.theme.danger, border_color=self.ctx.theme.danger)
            self.stats_label.configure(
                text=(
                    f"Elapsed: {snap.elapsed_s:5.1f}s  •  {snap.actual_video_hz:.1f} Hz  •  "
                    f"Frames: {snap.frames_written} ({snap.frames_dropped} drop)  •  {snap.session_size_mb:.1f} MB"
                )
            )
            self._draw_vu(snap.audio_rms_l, snap.audio_rms_r)
        elif snap.state == "IDLE":
            self.btn_start.configure(state="normal")
            self.btn_stop.configure(state="disabled", fg_color="#1a1218", border_color="#381d25")
            if not self._monitoring_audio:
                self._draw_vu(0.0, 0.0)

    def _draw_vu(self, level_l: float, level_r: float) -> None:
        wl = int(max(0.0, min(1.0, level_l)) * 90)
        wr = int(max(0.0, min(1.0, level_r)) * 90)
        self.vu_canvas.coords(self._bar_l, 0, 2, wl, 6)
        self.vu_canvas.coords(self._bar_r, 0, 8, wr, 12)

    def _toggle_audio_monitor(self) -> None:
        if self._monitoring_audio:
            self._stop_audio_monitor()
        else:
            self._start_audio_monitor()

    def _start_audio_monitor(self) -> None:
        if self.ctx.recorder.is_recording:
            return
        try:
            self._audio_monitor = AudioLevelMonitor(device_name=self.audio_dev_var.get())
            info = self._audio_monitor.start()
            self._monitoring_audio = True
            self.btn_vu.configure(text="Stop Test", fg_color=self.ctx.theme.accent, text_color=self.ctx.theme.accent_text)
            self.ctx.log(f"[AUDIO] Monitoring live levels on: {info.name}")
        except Exception as exc:
            self.ctx.log(f"[AUDIO] Monitor failed: {exc}")
            self._stop_audio_monitor()

    def _stop_audio_monitor(self) -> None:
        if self._audio_monitor is not None:
            try:
                self._audio_monitor.stop()
            except Exception:
                pass
            self._audio_monitor = None
        self._monitoring_audio = False
        self.btn_vu.configure(
            text="Test Audio",
            fg_color=self.ctx.theme.bg_btn_secondary,
            text_color=self.ctx.theme.text_primary,
        )
        self._draw_vu(0.0, 0.0)

    def _poll_idle_vu(self) -> None:
        if self._monitoring_audio and self._audio_monitor is not None:
            rl, rr = self._audio_monitor.get_levels()
            self._draw_vu(rl, rr)
        self.after(80, self._poll_idle_vu)

    def shutdown(self) -> None:
        self._stop_audio_monitor()

    # ------------------------------------------------------------------
    # Sessions & Preview Card
    # ------------------------------------------------------------------

    def refresh_sessions(self) -> None:
        self._sessions = list_recent_sessions(Path(self.ctx.settings.raw_data_root))
        for item in self.tree.get_children():
            self.tree.delete(item)
        for idx, s in enumerate(self._sessions):
            self.tree.insert(
                "",
                tk.END,
                iid=str(idx),
                values=(s.game, s.tag or "—", s.stamp, f"{s.duration_s:.1f}s", s.windows, f"{s.size_mb:.1f} MB"),
            )

    def _selected_session(self) -> SessionSummary | None:
        sel = self.tree.selection()
        if not sel:
            return None
        idx = int(sel[0])
        return self._sessions[idx] if 0 <= idx < len(self._sessions) else None

    def _toggle_wide_preview(self) -> None:
        total_w = self.paned.winfo_width()
        if total_w < 600:
            return
        self._wide_preview = not self._wide_preview
        if self._wide_preview:
            sash_x = max(420, int(total_w * 0.42))
            self.btn_wide_preview.configure(text="⇄ Compact")
        else:
            sash_x = max(420, total_w - 380)
            self.btn_wide_preview.configure(text="⇄ Wide")
        try:
            self.paned.sash_place(0, sash_x, 0)
        except Exception:
            pass

    def _on_preview_resize(self, _event=None) -> None:
        if self._current_preview_pil is None:
            return
        if self._resize_after_id is not None:
            try:
                self.after_cancel(self._resize_after_id)
            except Exception:
                pass
        self._resize_after_id = self.after(60, self._render_current_preview)

    def _render_current_preview(self) -> None:
        self._resize_after_id = None
        if self._current_preview_pil is None:
            return
        avail_w = max(220, self.preview_container.winfo_width() - 16)
        avail_h = max(124, self.preview_container.winfo_height() - 16)
        src_w, src_h = self._current_preview_pil.size
        scale = min(avail_w / max(1, src_w), avail_h / max(1, src_h))
        disp_w = max(160, int(src_w * scale))
        disp_h = max(90, int(src_h * scale))
        self._preview_img_ref = ctk.CTkImage(
            light_image=self._current_preview_pil,
            dark_image=self._current_preview_pil,
            size=(disp_w, disp_h),
        )
        self.preview_img_lbl.configure(image=self._preview_img_ref, text="")

    def _load_preview_frame_index(self, idx: int) -> None:
        if not self._current_frames:
            return
        clamped = max(0, min(idx, len(self._current_frames) - 1))
        fpath = self._current_frames[clamped]
        try:
            with Image.open(fpath) as im:
                self._current_preview_pil = im.copy()
            self._render_current_preview()
        except Exception:
            pass
        self.scrub_lbl.configure(text=f"Frame {clamped + 1}/{len(self._current_frames)}")
        raw_tok = ""
        try:
            win_idx = int(fpath.stem)
            raw_tok = self._current_tokens_by_idx.get(win_idx, "")
        except ValueError:
            raw_tok = ""
        if raw_tok:
            tok = raw_tok.replace("<|action_start|>", "").replace("<|action_end|>", "").strip()
            self.token_preview_lbl.configure(text=f"Action: {tok[:72]}")
        else:
            self.token_preview_lbl.configure(text="")

    def _on_scrub_frame(self, value: float) -> None:
        self._load_preview_frame_index(int(round(float(value))))

    def _clear_preview_state(self, message: str = "Select a session\nto inspect") -> None:
        self._selection_seq += 1
        self._current_frames = []
        self._current_tokens_by_idx = {}
        self._current_preview_pil = None
        self._preview_img_ref = None
        self.scrub_slider.configure(state="disabled")
        self.scrub_slider.set(0)
        self.scrub_lbl.configure(text="Frame: —")
        self.token_preview_lbl.configure(text="")
        self.preview_img_lbl.configure(image=None, text=message)

    def _on_session_selected(self, _event=None) -> None:
        sess = self._selected_session()
        if sess is None:
            return
        self._selection_seq += 1
        seq = self._selection_seq
        self.preview_meta_lbl.configure(
            text=(
                f"Game: {sess.game}  •  Tag: {sess.tag or '—'}  •  {sess.resolution}  •  "
                f"{sess.duration_s:.1f}s ({sess.windows}w)  •  {sess.size_mb:.1f} MB"
            )
        )
        frames_dir = sess.session_dir / "frames"
        self._current_frames = sorted(frames_dir.glob("*.jpg")) if frames_dir.exists() else []
        self._current_tokens_by_idx = {}

        if self._current_frames:
            max_idx = max(1, len(self._current_frames) - 1)
            self.scrub_slider.configure(
                from_=0,
                to=max_idx,
                number_of_steps=min(max_idx, 500),
                state="normal" if len(self._current_frames) > 1 else "disabled",
            )
            self.scrub_slider.set(0)
            self._load_preview_frame_index(0)
        else:
            self._current_preview_pil = None
            self.scrub_slider.configure(state="disabled")
            self.scrub_lbl.configure(text="Frame: —")
            self.token_preview_lbl.configure(text="")
            self.preview_img_lbl.configure(image=None, text="No preview frame")

        ticks_path = sess.session_dir / "ticks.jsonl"
        if ticks_path.exists():

            def _load_tokens_worker() -> None:
                tokens_by_idx: dict[int, str] = {}
                try:
                    with ticks_path.open("r", encoding="utf-8") as fp:
                        for line in fp:
                            line = line.strip()
                            if not line:
                                continue
                            try:
                                row = json.loads(line)
                            except json.JSONDecodeError:
                                continue
                            if isinstance(row, dict) and "window_idx" in row:
                                tokens_by_idx[int(row["window_idx"])] = str(row.get("action_token", ""))
                except OSError:
                    pass

                def _apply_tokens() -> None:
                    if not self.winfo_exists() or seq != self._selection_seq:
                        return
                    self._current_tokens_by_idx = tokens_by_idx
                    if self._current_frames:
                        cur_idx = int(round(float(self.scrub_slider.get())))
                        self._load_preview_frame_index(cur_idx)

                self.ctx.post_ui(_apply_tokens)

            threading.Thread(target=_load_tokens_worker, name="EchoSightTokenPreview", daemon=True).start()

    def _open_selected(self) -> None:
        sess = self._selected_session()
        if sess is not None:
            self.ctx.open_folder(sess.session_dir)

    def _send_to_replay(self) -> None:
        sess = self._selected_session()
        if sess is None:
            messagebox.showinfo("Select Session", "Select a recorded session first.")
            return
        self.ctx.send_to_replay(sess.session_dir)

    def _delete_selected(self) -> None:
        sess = self._selected_session()
        if sess is None:
            return
        active_dir = self.ctx.recorder.last_session_dir
        if (
            self.ctx.recorder.is_recording
            and active_dir is not None
            and sess.session_dir.resolve() == active_dir.resolve()
        ):
            messagebox.showwarning(
                "Active Session",
                "Cannot delete a session while it is actively being recorded. Stop recording first.",
            )
            return
        if messagebox.askyesno(
            "Delete Session",
            f"Permanently delete recorded session?\n\n{sess.session_dir}\n({sess.size_mb:.1f} MB)",
        ):
            try:
                shutil.rmtree(sess.session_dir)
                self.ctx.log(f"[HUB] Deleted session: {sess.session_dir}")
                self._clear_preview_state()
                self.preview_meta_lbl.configure(text="No session selected")
                self.refresh_sessions()
                self.ctx.refresh_disk()
            except Exception as exc:
                messagebox.showerror("Delete Failed", str(exc))
