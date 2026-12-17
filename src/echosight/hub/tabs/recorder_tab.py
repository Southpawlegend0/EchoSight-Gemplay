"""Tab 1: Passive Recorder with selectable WASAPI audio, live VU meter, and session preview card."""

from __future__ import annotations

import shutil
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

        # Bottom Split: Sessions Table (Left) + Preview Card (Right)
        split = ctk.CTkFrame(self, fg_color="transparent")
        split.pack(fill="both", expand=True)

        self.left_card = ctk.CTkFrame(
            split, corner_radius=10, fg_color=t.bg_card, border_width=1, border_color=t.border_card
        )
        self.left_card.pack(side="left", fill="both", expand=True, padx=(0, 10))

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

        # Right Preview Card
        self.right_card = ctk.CTkFrame(
            split, width=270, corner_radius=10, fg_color=t.bg_card, border_width=1, border_color=t.border_card
        )
        self.right_card.pack(side="right", fill="y")
        self.right_card.pack_propagate(False)

        ctk.CTkLabel(self.right_card, text="Session Preview", font=ctk.CTkFont(size=13, weight="bold")).pack(
            anchor="w", padx=12, pady=(10, 6)
        )
        self.preview_img_lbl = ctk.CTkLabel(
            self.right_card,
            text="Select a session\nto inspect",
            width=244,
            height=137,
            fg_color=t.bg_well,
            corner_radius=8,
            text_color=t.text_muted,
        )
        self.preview_img_lbl.pack(padx=12, pady=(0, 8))

        self.preview_meta_lbl = ctk.CTkLabel(
            self.right_card,
            text="No session selected",
            justify="left",
            anchor="w",
            font=ctk.CTkFont(size=11),
            text_color=t.text_muted,
        )
        self.preview_meta_lbl.pack(fill="x", padx=12, pady=(0, 10))

        self.btn_open_sess = ctk.CTkButton(
            self.right_card, text="Open Folder in Explorer", fg_color=t.bg_btn_secondary, hover_color=t.bg_btn_secondary_hover, command=self._open_selected
        )
        self.btn_open_sess.pack(fill="x", padx=12, pady=(0, 6))
        self.btn_replay_sess = ctk.CTkButton(
            self.right_card, text="Send to 1:1 Replay", fg_color=t.accent, hover_color=t.accent_hover, text_color=t.accent_text, font=ctk.CTkFont(weight="bold"), command=self._send_to_replay
        )
        self.btn_replay_sess.pack(fill="x", padx=12, pady=(0, 6))
        ctk.CTkButton(
            self.right_card,
            text="Delete Session",
            fg_color=t.danger_bg,
            hover_color="#7f1d1d",
            text_color="#fca5a5",
            command=self._delete_selected,
        ).pack(fill="x", padx=12, pady=(0, 10))

    def apply_theme(self, t: ThemePalette) -> None:
        self.top_card.configure(fg_color=t.bg_card, border_color=t.border_card)
        self.left_card.configure(fg_color=t.bg_card, border_color=t.border_card)
        self.right_card.configure(fg_color=t.bg_card, border_color=t.border_card)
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
        self._stop_audio_monitor()
        self._on_config_changed()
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
            self.btn_vu.configure(text="Stop Test", fg_color="#1d4ed8")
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
        self.btn_vu.configure(text="Test Audio", fg_color="#263044")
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

    def _on_session_selected(self, _event=None) -> None:
        sess = self._selected_session()
        if sess is None:
            return
        self.preview_meta_lbl.configure(
            text=(
                f"Game: {sess.game}  •  Tag: {sess.tag or '—'}\n"
                f"Session: {sess.stamp}\n"
                f"Resolution: {sess.resolution}\n"
                f"Duration: {sess.duration_s:.1f}s ({sess.windows} windows)\n"
                f"Disk Size: {sess.size_mb:.1f} MB"
            )
        )
        thumb_path = sess.session_dir / "frames" / "000000.jpg"
        if thumb_path.exists():
            try:
                pil_img = Image.open(thumb_path)
                pil_img.thumbnail((244, 137))
                self._preview_img_ref = ctk.CTkImage(light_image=pil_img, dark_image=pil_img, size=(244, 137))
                self.preview_img_lbl.configure(image=self._preview_img_ref, text="")
                return
            except Exception:
                pass
        self.preview_img_lbl.configure(image=None, text="No preview frame")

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
        if messagebox.askyesno(
            "Delete Session",
            f"Permanently delete recorded session?\n\n{sess.session_dir}\n({sess.size_mb:.1f} MB)",
        ):
            try:
                shutil.rmtree(sess.session_dir)
                self.ctx.log(f"[HUB] Deleted session: {sess.session_dir}")
                self.refresh_sessions()
                self.ctx.refresh_disk()
                self.preview_img_lbl.configure(image=None, text="Select a session\nto inspect")
                self.preview_meta_lbl.configure(text="No session selected")
            except Exception as exc:
                messagebox.showerror("Delete Failed", str(exc))
