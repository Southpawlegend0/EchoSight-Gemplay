"""Tab 1: Passive Recorder with selectable WASAPI audio, live VU meter, and session preview card."""

from __future__ import annotations

import json
import shutil
import threading
import tkinter as tk
from collections import defaultdict
from pathlib import Path
from tkinter import messagebox, ttk

import customtkinter as ctk
from PIL import Image

from echosight.capture_audio import AudioLevelMonitor, list_wasapi_loopback_devices
from echosight.config import CAPTURE_RESOLUTION_PRESETS, DEFAULT_AUDIO_DEVICE
from echosight.hub.tabs.base import HubContext
from echosight.hub.theme import ThemePalette
from echosight.services.recorder_service import (
    DatasetStats,
    SessionSummary,
    format_duration,
    list_recent_sessions,
    summarize_sessions,
)
from echosight.services.telemetry import TelemetrySnapshot


class RecorderTab(ctk.CTkFrame):
    """Modular Recorder tab with live audio source selector, VU meter, and session preview."""

    def __init__(self, master: ctk.CTkBaseClass, ctx: HubContext) -> None:
        super().__init__(master, fg_color="transparent")
        self.ctx = ctx
        self._sessions: list[SessionSummary] = []
        self._dataset_stats: DatasetStats = summarize_sessions([])
        self._iid_to_session: dict[str, SessionSummary] = {}
        self._sort_col: str = "stamp"
        self._sort_desc: bool = True
        self._refresh_seq: int = 0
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
        self.mic_enabled_var = tk.BooleanVar(value=ctx.settings.mic_thinkaloud_enabled)
        self.view_mode_var = tk.StringVar(value="Flat")
        self.filter_game_var = tk.StringVar(value="All Games")
        self.filter_task_var = tk.StringVar(value="All Tasks")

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
            dynamic_resizing=False,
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
            dynamic_resizing=False,
            command=self._on_audio_device_changed,
        )
        self.audio_menu.pack(side="left", padx=(0, 4))

        self.btn_refresh_audio = ctk.CTkButton(
            r1, text="↻", width=28, fg_color=t.bg_btn_secondary, hover_color=t.bg_btn_secondary_hover, command=self.refresh_audio_devices
        )
        self.btn_refresh_audio.pack(side="left", padx=(0, 6))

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
            fg_color=t.danger_idle_bg,
            hover_color="#dc2626",
            text_color="#ffffff",
            text_color_disabled=t.danger_idle_text,
            border_width=1,
            border_color=t.danger_idle_border,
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

        self.vu_db_lbl = ctk.CTkLabel(
            vu_wrap,
            text="— dB",
            width=58,
            font=ctk.CTkFont(family="Consolas", size=10, weight="bold"),
            text_color=t.text_muted,
            anchor="e",
        )
        self.vu_db_lbl.pack(side="left", padx=(6, 0))

        # Row 2.5: Compact Think-Aloud Mic Commentary Toggle & Separate Mic VU / PTT Indicator (§2.3)
        r2_mic = ctk.CTkFrame(self.top_card, fg_color="transparent")
        r2_mic.pack(fill="x", padx=14, pady=(0, 8))
        self.mic_switch = ctk.CTkSwitch(
            r2_mic,
            text=self._mic_switch_label(),
            variable=self.mic_enabled_var,
            font=ctk.CTkFont(size=11),
            command=self._on_mic_toggle,
        )
        self.mic_switch.pack(side="left", padx=(0, 12))
        mic_armed_init = bool(self.ctx.settings.mic_thinkaloud_enabled)
        self.mic_ptt_badge = ctk.CTkLabel(
            r2_mic,
            text="MIC ARMED" if mic_armed_init else "MIC OFF",
            width=76,
            fg_color=t.accent_soft_bg if mic_armed_init else t.bg_btn_secondary,
            text_color=t.accent if mic_armed_init else t.text_muted,
            corner_radius=6,
            font=ctk.CTkFont(family="Consolas", size=10, weight="bold"),
        )
        self.mic_ptt_badge.pack(side="left", padx=(0, 8))
        self.mic_vu_canvas = tk.Canvas(r2_mic, width=80, height=10, bg=t.bg_btn_secondary, highlightthickness=0)
        self.mic_vu_canvas.pack(side="left", padx=(0, 10))
        self._bar_mic = self.mic_vu_canvas.create_rectangle(0, 2, 0, 8, fill=t.warn, width=0)
        self.mic_hint_lbl = ctk.CTkLabel(
            r2_mic,
            text="Local mic_thinkaloud.wav (separate from game audio; configure mic/key in Settings)",
            font=ctk.CTkFont(size=10),
            text_color=t.text_muted,
        )
        self.mic_hint_lbl.pack(side="left")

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
        lhdr.pack(fill="x", padx=12, pady=(10, 4))
        ctk.CTkLabel(lhdr, text="Recorded Sessions", font=ctk.CTkFont(size=13, weight="bold")).pack(side="left")
        self.total_time_lbl = ctk.CTkLabel(
            lhdr,
            text="Total: 0.0s  •  0 sessions",
            font=ctk.CTkFont(family="Segoe UI", size=12, weight="bold"),
            text_color=t.accent,
        )
        self.total_time_lbl.pack(side="left", padx=(10, 6))
        self.btn_refresh_sessions = ctk.CTkButton(
            lhdr, text="Refresh", width=72, height=26, fg_color=t.bg_btn_secondary, hover_color=t.bg_btn_secondary_hover, command=self.refresh_sessions
        )
        self.btn_refresh_sessions.pack(side="right")

        # Per-Game & Per-Task Totals + % Dataset Breakdown Strip
        self.totals_frame = ctk.CTkFrame(
            self.left_card, fg_color=t.bg_well, corner_radius=8, border_width=1, border_color=t.border_subtle
        )
        self.totals_frame.pack(fill="x", padx=10, pady=(0, 6))

        self.games_summary_lbl = ctk.CTkLabel(
            self.totals_frame,
            text="By Game: —",
            font=ctk.CTkFont(family="Segoe UI", size=12, weight="bold"),
            text_color=t.text_primary,
            anchor="w",
            justify="left",
        )
        self.games_summary_lbl.pack(fill="x", padx=10, pady=(6, 2))

        self.tasks_summary_lbl = ctk.CTkLabel(
            self.totals_frame,
            text="By Task: —",
            font=ctk.CTkFont(family="Segoe UI", size=12, weight="bold"),
            text_color=t.text_primary,
            anchor="w",
            justify="left",
        )
        self.tasks_summary_lbl.pack(fill="x", padx=10, pady=(2, 6))
        self.totals_frame.bind("<Configure>", self._on_totals_resize)

        # View Mode & Game/Task Filters Row
        frow = ctk.CTkFrame(self.left_card, fg_color="transparent")
        frow.pack(fill="x", padx=12, pady=(0, 6))

        ctk.CTkLabel(frow, text="View:", font=ctk.CTkFont(size=11, weight="bold"), text_color=t.text_muted).pack(
            side="left", padx=(0, 4)
        )
        self.view_mode_menu = ctk.CTkOptionMenu(
            frow,
            variable=self.view_mode_var,
            values=["Flat", "By Game / Task / Date", "By Task", "By Date"],
            width=155,
            height=24,
            font=ctk.CTkFont(size=11),
            fg_color=t.bg_btn_secondary,
            button_color=t.accent,
            button_hover_color=t.accent_hover,
            command=self._on_view_or_filter_changed,
        )
        self.view_mode_menu.pack(side="left", padx=(0, 8))

        ctk.CTkLabel(frow, text="Game:", font=ctk.CTkFont(size=11, weight="bold"), text_color=t.text_muted).pack(
            side="left", padx=(0, 4)
        )
        self.filter_game_menu = ctk.CTkOptionMenu(
            frow,
            variable=self.filter_game_var,
            values=["All Games"],
            width=115,
            height=24,
            font=ctk.CTkFont(size=11),
            fg_color=t.bg_btn_secondary,
            button_color=t.accent,
            button_hover_color=t.accent_hover,
            command=self._on_game_filter_changed,
        )
        self.filter_game_menu.pack(side="left", padx=(0, 8))

        ctk.CTkLabel(frow, text="Task:", font=ctk.CTkFont(size=11, weight="bold"), text_color=t.text_muted).pack(
            side="left", padx=(0, 4)
        )
        self.filter_task_menu = ctk.CTkOptionMenu(
            frow,
            variable=self.filter_task_var,
            values=["All Tasks"],
            width=110,
            height=24,
            font=ctk.CTkFont(size=11),
            fg_color=t.bg_btn_secondary,
            button_color=t.accent,
            button_hover_color=t.accent_hover,
            command=self._on_view_or_filter_changed,
        )
        self.filter_task_menu.pack(side="left", padx=(0, 6))

        self.filtered_summary_lbl = ctk.CTkLabel(
            frow,
            text="",
            font=ctk.CTkFont(family="Consolas", size=10),
            text_color=t.accent,
        )
        self.filtered_summary_lbl.pack(side="right")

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

        cols = ("game", "tag", "date", "stamp", "dur", "pct", "win", "size")
        tree_wrap = ctk.CTkFrame(self.left_card, fg_color="transparent")
        tree_wrap.pack(fill="both", expand=True, padx=10, pady=(0, 10))
        self.tree = ttk.Treeview(tree_wrap, columns=cols, show="headings", style="EchoSight.Treeview")
        tree_yscroll = ttk.Scrollbar(tree_wrap, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=tree_yscroll.set)
        self.tree.heading("#0", text="Group")
        self.tree.column("#0", width=160, stretch=False)
        self.tree.heading("game", text="Game", command=lambda: self._sort_flat_by("game"))
        self.tree.heading("tag", text="Task", command=lambda: self._sort_flat_by("tag"))
        self.tree.heading("date", text="Date", command=lambda: self._sort_flat_by("date"))
        self.tree.heading("stamp", text="Session Folder", command=lambda: self._sort_flat_by("stamp"))
        self.tree.heading("dur", text="Duration", command=lambda: self._sort_flat_by("dur"))
        self.tree.heading("pct", text="% Data", command=lambda: self._sort_flat_by("pct"))
        self.tree.heading("win", text="5 Hz Win", command=lambda: self._sort_flat_by("win"))
        self.tree.heading("size", text="Size", command=lambda: self._sort_flat_by("size"))
        self.tree.column("game", width=76)
        self.tree.column("tag", width=72)
        self.tree.column("date", width=74)
        self.tree.column("stamp", width=148)
        self.tree.column("dur", width=62, anchor="e")
        self.tree.column("pct", width=52, anchor="e")
        self.tree.column("win", width=70, anchor="e")
        self.tree.column("size", width=62, anchor="e")
        self._configure_tree_tags(t)
        self.tree.pack(side="left", fill="both", expand=True)
        tree_yscroll.pack(side="right", fill="y")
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

        # H-22: 2x2 action grid + bottom Delete row so 'Send to Formatter' never clips even at 1100x760
        btn_row_top = ctk.CTkFrame(self.right_card, fg_color="transparent")
        btn_row_top.pack(fill="x", padx=12, pady=(0, 6))
        self.btn_replay_sess = ctk.CTkButton(
            btn_row_top,
            text="Send to Replay",
            fg_color=t.accent,
            hover_color=t.accent_hover,
            text_color=t.accent_text,
            font=ctk.CTkFont(weight="bold"),
            command=self._send_to_replay,
        )
        self.btn_replay_sess.pack(side="left", fill="x", expand=True, padx=(0, 6))
        self.btn_distill_sess = ctk.CTkButton(
            btn_row_top,
            text="Send to Distill",
            fg_color=t.bg_btn_secondary,
            hover_color=t.bg_btn_secondary_hover,
            font=ctk.CTkFont(weight="bold"),
            command=self._send_to_distill,
        )
        self.btn_distill_sess.pack(side="left", fill="x", expand=True)

        btn_row_mid = ctk.CTkFrame(self.right_card, fg_color="transparent")
        btn_row_mid.pack(fill="x", padx=12, pady=(0, 6))
        self.btn_format_sess = ctk.CTkButton(
            btn_row_mid,
            text="Send to Formatter",
            fg_color=t.bg_btn_secondary,
            hover_color=t.bg_btn_secondary_hover,
            font=ctk.CTkFont(weight="bold"),
            command=self._send_to_formatter,
        )
        self.btn_format_sess.pack(side="left", fill="x", expand=True, padx=(0, 6))
        self.btn_open_sess = ctk.CTkButton(
            btn_row_mid,
            text="Open Folder",
            fg_color=t.bg_btn_secondary,
            hover_color=t.bg_btn_secondary_hover,
            command=self._open_selected,
        )
        self.btn_open_sess.pack(side="left", fill="x", expand=True)

        btn_row_bot = ctk.CTkFrame(self.right_card, fg_color="transparent")
        btn_row_bot.pack(fill="x", padx=12, pady=(0, 10))
        self.btn_delete_sess = ctk.CTkButton(
            btn_row_bot,
            text="Delete Session",
            fg_color=t.danger_bg,
            hover_color="#7f1d1d",
            text_color=t.danger_soft_text,
            command=self._delete_selected,
        )
        self.btn_delete_sess.pack(fill="x", expand=True)

    def _configure_tree_tags(self, t: ThemePalette) -> None:
        self.tree.tag_configure(
            "group_l1", background=t.bg_btn_secondary, foreground=t.text_primary, font=("Segoe UI", 9, "bold")
        )
        self.tree.tag_configure(
            "group_l2", background=t.bg_card, foreground=t.accent, font=("Segoe UI", 9, "bold")
        )
        self.tree.tag_configure(
            "group_l3", background=t.bg_well, foreground=t.text_muted, font=("Segoe UI", 9, "bold")
        )

    def apply_theme(self, t: ThemePalette) -> None:
        self.paned.configure(bg=t.border_card)
        self.top_card.configure(fg_color=t.bg_card, border_color=t.border_card)
        self.left_card.configure(fg_color=t.bg_card, border_color=t.border_card)
        self.right_card.configure(fg_color=t.bg_card, border_color=t.border_card)
        self.total_time_lbl.configure(text_color=t.accent)
        self.btn_refresh_sessions.configure(fg_color=t.bg_btn_secondary, hover_color=t.bg_btn_secondary_hover)
        self.totals_frame.configure(fg_color=t.bg_well, border_color=t.border_subtle)
        self.games_summary_lbl.configure(text_color=t.text_primary)
        self.tasks_summary_lbl.configure(text_color=t.text_primary)
        self.filtered_summary_lbl.configure(text_color=t.accent)
        self.view_mode_menu.configure(fg_color=t.bg_btn_secondary, button_color=t.accent, button_hover_color=t.accent_hover)
        self.filter_game_menu.configure(fg_color=t.bg_btn_secondary, button_color=t.accent, button_hover_color=t.accent_hover)
        self.filter_task_menu.configure(fg_color=t.bg_btn_secondary, button_color=t.accent, button_hover_color=t.accent_hover)
        self.preview_container.configure(fg_color=t.bg_well)
        self.scrub_slider.configure(progress_color=t.accent)
        self.token_preview_lbl.configure(text_color=t.accent)
        self.btn_wide_preview.configure(fg_color=t.bg_btn_secondary, hover_color=t.bg_btn_secondary_hover)
        self.stats_box.configure(fg_color=t.bg_well, border_color=t.border_subtle)
        self.stats_label.configure(text_color=t.text_muted)
        self.btn_start.configure(fg_color=t.accent, hover_color=t.accent_hover, text_color=t.accent_text)
        if self.ctx.recorder.is_recording:
            self.btn_stop.configure(fg_color=t.danger, border_color=t.danger, text_color_disabled=t.danger_idle_text)
        else:
            self.btn_stop.configure(
                fg_color=t.danger_idle_bg, border_color=t.danger_idle_border, text_color_disabled=t.danger_idle_text
            )
        self.btn_replay_sess.configure(fg_color=t.accent, hover_color=t.accent_hover, text_color=t.accent_text)
        self.btn_distill_sess.configure(fg_color=t.bg_btn_secondary, hover_color=t.bg_btn_secondary_hover)
        self.btn_format_sess.configure(fg_color=t.bg_btn_secondary, hover_color=t.bg_btn_secondary_hover)
        self.btn_open_sess.configure(fg_color=t.bg_btn_secondary, hover_color=t.bg_btn_secondary_hover)
        self.btn_delete_sess.configure(fg_color=t.danger_bg, text_color=t.danger_soft_text)
        self.btn_add_game.configure(fg_color=t.bg_btn_secondary, hover_color=t.bg_btn_secondary_hover)
        self.btn_add_tag.configure(fg_color=t.bg_btn_secondary, hover_color=t.bg_btn_secondary_hover)
        self.btn_refresh_audio.configure(fg_color=t.bg_btn_secondary, hover_color=t.bg_btn_secondary_hover)
        self.game_combo.configure(button_color=t.accent, button_hover_color=t.accent_hover)
        self.tag_combo.configure(button_color=t.accent, button_hover_color=t.accent_hover)
        self.res_menu.configure(fg_color=t.bg_btn_secondary, button_color=t.accent, button_hover_color=t.accent_hover)
        self.audio_menu.configure(fg_color=t.bg_btn_secondary, button_color=t.accent, button_hover_color=t.accent_hover)
        self.mode_seg.configure(
            selected_color=t.tab_selected,
            selected_hover_color=t.accent_hover,
        )
        if self._monitoring_audio:
            self.btn_vu.configure(fg_color=t.accent, hover_color=t.accent_hover, text_color=t.accent_text)
        else:
            self.btn_vu.configure(fg_color=t.bg_btn_secondary, hover_color=t.bg_btn_secondary_hover, text_color=t.text_primary)
        self.vu_canvas.configure(bg=t.bg_btn_secondary)
        self.vu_canvas.itemconfig(self._bar_l, fill=t.success)
        self.vu_canvas.itemconfig(self._bar_r, fill=t.accent)
        if hasattr(self, "vu_db_lbl"):
            self.vu_db_lbl.configure(text_color=t.text_muted)
        self.mic_vu_canvas.configure(bg=t.bg_btn_secondary)
        self.mic_vu_canvas.itemconfig(self._bar_mic, fill=t.warn)
        self.mic_hint_lbl.configure(text_color=t.text_muted)
        if not self.ctx.recorder.is_recording:
            self._sync_mic_badge_idle()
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
        self._configure_tree_tags(t)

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

    def _mic_switch_label(self) -> str:
        s = self.ctx.settings
        mode_lbl = "Toggle" if s.mic_mode == "toggle" else "PTT"
        return f"Think-Aloud Mic ({mode_lbl}: {s.mic_ptt_key or 'X2'})"

    def _on_mic_toggle(self) -> None:
        self.ctx.settings.mic_thinkaloud_enabled = bool(self.mic_enabled_var.get())
        self.ctx.save_settings()
        self._sync_mic_badge_idle()
        self.ctx.sync_tabs()

    def _sync_mic_badge_idle(self) -> None:
        t = self.ctx.theme
        self.mic_switch.configure(text=self._mic_switch_label())
        if self.ctx.settings.mic_thinkaloud_enabled:
            self.mic_ptt_badge.configure(text="MIC ARMED", fg_color=t.accent_soft_bg, text_color=t.accent)
        else:
            self.mic_ptt_badge.configure(text="MIC OFF", fg_color=t.bg_btn_secondary, text_color=t.text_muted)

    def sync_from_settings(self) -> None:
        self.game_var.set(self.ctx.settings.last_game)
        self.game_combo.configure(values=self._collect_game_values())
        self.tag_var.set(self.ctx.settings.last_tag)
        self.tag_combo.configure(values=list(self.ctx.settings.tag_presets))
        self.res_var.set(self.ctx.settings.capture_resolution)
        self.audio_dev_var.set(self.ctx.settings.audio_device_name)
        self.audio_mode_var.set(self.ctx.settings.audio_channel_mode)
        self.mic_enabled_var.set(self.ctx.settings.mic_thinkaloud_enabled)
        if not self.ctx.recorder.is_recording:
            self._sync_mic_badge_idle()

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
        busy, owner = self.ctx.is_any_task_busy()
        if busy:
            messagebox.showwarning("Busy", f"Stop active {owner} before starting a recording.")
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
        t = self.ctx.theme
        if snap.state == "RECORDING":
            self.btn_start.configure(state="disabled")
            self.btn_stop.configure(state="normal", fg_color=t.danger, border_color=t.danger)
            self.mic_switch.configure(state="disabled")
            base_stats = (
                f"Elapsed: {snap.elapsed_s:5.1f}s  •  {snap.actual_video_hz:.1f} Hz  •  "
                f"Frames: {snap.frames_written} ({snap.frames_dropped} drop)  •  {snap.session_size_mb:.1f} MB"
            )
            if snap.health != "OK" and snap.health_note:
                self.stats_label.configure(
                    text=f"{base_stats}  •  ⚠ {snap.health_note}",
                    text_color=t.danger if snap.health == "ERROR" else t.warn,
                )
            else:
                self.stats_label.configure(text=base_stats, text_color=t.text_muted)
            self._draw_vu(snap.audio_rms_l, snap.audio_rms_r, snap.audio_peak_dbfs)
            if snap.mic_enabled:
                wm = int(max(0.0, min(1.0, snap.mic_rms)) * 80)
                self.mic_vu_canvas.coords(self._bar_mic, 0, 2, wm, 8)
                if snap.mic_ptt_active:
                    self.mic_ptt_badge.configure(text="MIC LIVE", fg_color=t.danger_bg, text_color=t.danger)
                else:
                    self.mic_ptt_badge.configure(text="MIC MUTED", fg_color=t.accent_soft_bg, text_color=t.accent)
        elif snap.state == "STOPPING":
            self.btn_start.configure(state="disabled")
            self.btn_stop.configure(state="disabled")
        elif snap.state == "IDLE":
            self.btn_start.configure(state="normal")
            self.btn_stop.configure(state="disabled", fg_color=t.danger_idle_bg, border_color=t.danger_idle_border)
            self.mic_switch.configure(state="normal")
            if not self._monitoring_audio:
                self._draw_vu(0.0, 0.0, None)
            self.stats_label.configure(text_color=t.text_muted)
            self.mic_vu_canvas.coords(self._bar_mic, 0, 2, 0, 8)
            if self.ctx.settings.mic_thinkaloud_enabled:
                self.mic_ptt_badge.configure(text="MIC ARMED", fg_color=t.accent_soft_bg, text_color=t.accent)
            else:
                self.mic_ptt_badge.configure(text="MIC OFF", fg_color=t.bg_btn_secondary, text_color=t.text_muted)

    def _draw_vu(self, level_l: float, level_r: float, peak_dbfs: float | None = None) -> None:
        wl = int(max(0.0, min(1.0, level_l)) * 90)
        wr = int(max(0.0, min(1.0, level_r)) * 90)
        self.vu_canvas.coords(self._bar_l, 0, 2, wl, 6)
        self.vu_canvas.coords(self._bar_r, 0, 8, wr, 12)
        if not (hasattr(self, "vu_db_lbl") and self.vu_db_lbl.winfo_exists()):
            return
        t = self.ctx.theme
        if peak_dbfs is None:
            self.vu_db_lbl.configure(text="— dB", text_color=t.text_muted)
        elif peak_dbfs <= -55.0:
            self.vu_db_lbl.configure(text="SILENT", text_color=t.danger)
        elif peak_dbfs < -20.0:
            self.vu_db_lbl.configure(text=f"{peak_dbfs:.0f} dB", text_color=t.warn)
        else:
            self.vu_db_lbl.configure(text=f"{peak_dbfs:.0f} dB", text_color=t.success)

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
        self._draw_vu(0.0, 0.0, None)

    def _poll_idle_vu(self) -> None:
        if self._monitoring_audio and self._audio_monitor is not None:
            rl, rr, peak_db = self._audio_monitor.get_levels_and_dbfs()
            self._draw_vu(rl, rr, peak_db)
        self.after(80, self._poll_idle_vu)

    def shutdown(self) -> None:
        self._stop_audio_monitor()

    # ------------------------------------------------------------------
    # Sessions & Preview Card
    # ------------------------------------------------------------------

    def refresh_sessions(self) -> None:
        self._refresh_seq += 1
        seq = self._refresh_seq
        raw_root = Path(self.ctx.settings.raw_data_root)
        try:
            self.btn_refresh_sessions.configure(state="disabled", text="Scanning...")
        except Exception:
            pass

        def _scan_worker() -> None:
            sessions = list_recent_sessions(raw_root, limit=None)
            stats = summarize_sessions(sessions)

            def _apply() -> None:
                if not self.winfo_exists() or seq != self._refresh_seq:
                    return
                self._sessions = sessions
                self._dataset_stats = stats
                self._update_filter_options()
                self._render_sessions_view()
                try:
                    self.btn_refresh_sessions.configure(state="normal", text="Refresh")
                except Exception:
                    pass

            self.ctx.post_ui(_apply)

        threading.Thread(target=_scan_worker, name="EchoSightSessionScan", daemon=True).start()

    def _update_filter_options(self) -> None:
        games = ["All Games"] + [b.name for b in self._dataset_stats.by_game]
        if self.filter_game_var.get() not in games:
            self.filter_game_var.set("All Games")
        self.filter_game_menu.configure(values=games)
        self._refresh_task_filter_options()

    def _refresh_task_filter_options(self) -> None:
        sel_game = self.filter_game_var.get()
        if sel_game != "All Games" and sel_game in self._dataset_stats.by_game_task:
            tasks = ["All Tasks"] + [b.name for b in self._dataset_stats.by_game_task[sel_game]]
        else:
            tasks = ["All Tasks"] + [b.name for b in self._dataset_stats.by_task]
        if self.filter_task_var.get() not in tasks:
            self.filter_task_var.set("All Tasks")
        self.filter_task_menu.configure(values=tasks)

    def _on_game_filter_changed(self, _value: str) -> None:
        self._refresh_task_filter_options()
        self._render_sessions_view()

    def _on_view_or_filter_changed(self, _value: str) -> None:
        self._render_sessions_view()

    def _sort_flat_by(self, col: str) -> None:
        if self._sort_col == col:
            self._sort_desc = not self._sort_desc
        else:
            self._sort_col = col
            self._sort_desc = col in ("stamp", "date", "dur", "pct", "win", "size")
        if self.view_mode_var.get() == "Flat":
            self._render_sessions_view()

    def _filtered_sessions(self) -> list[SessionSummary]:
        sel_game = self.filter_game_var.get()
        sel_task = self.filter_task_var.get()
        out = self._sessions
        if sel_game != "All Games":
            out = [s for s in out if (s.game or "untitled") == sel_game]
        if sel_task != "All Tasks":
            out = [s for s in out if (s.tag or "session") == sel_task]
        return out

    def _pct_str(self, duration_s: float, total_s: float) -> str:
        if total_s <= 0:
            return "0.0%"
        return f"{(duration_s / total_s) * 100.0:.1f}%"

    def _on_totals_resize(self, event=None) -> None:
        width = max(240, (event.width if event is not None else self.totals_frame.winfo_width()) - 20)
        self.games_summary_lbl.configure(wraplength=width)
        self.tasks_summary_lbl.configure(wraplength=width)

    def _update_totals_header(self, filtered: list[SessionSummary]) -> None:
        stats = self._dataset_stats
        total_dur_str = format_duration(stats.total_duration_s)
        size_str = f"{stats.total_size_mb / 1024:.2f} GB" if stats.total_size_mb >= 1024 else f"{stats.total_size_mb:.1f} MB"
        self.total_time_lbl.configure(
            text=f"Total: {total_dur_str}  •  {stats.total_sessions} sessions  •  {size_str}"
        )

        # Per-Game summary line
        if stats.by_game:
            game_parts = [
                f"{b.name} {format_duration(b.duration_s)} ({b.pct_of_total:.1f}%)"
                for b in stats.by_game
            ]
            self.games_summary_lbl.configure(text="By Game: " + "  •  ".join(game_parts))
        else:
            self.games_summary_lbl.configure(text="By Game: —")

        # Per-Task summary line (scoped to selected game if one is filtered)
        sel_game = self.filter_game_var.get()
        if sel_game != "All Games" and sel_game in stats.by_game_task:
            game_buckets = stats.by_game_task[sel_game]
            game_total = sum(b.duration_s for b in game_buckets)
            task_parts = []
            for b in game_buckets:
                g_pct = (b.duration_s / game_total * 100.0) if game_total > 0 else 0.0
                task_parts.append(
                    f"{b.name} {format_duration(b.duration_s)} ({g_pct:.1f}% game / {b.pct_of_total:.1f}% total)"
                )
            self.tasks_summary_lbl.configure(text=f"By Task ({sel_game}): " + "  •  ".join(task_parts))
        elif stats.by_task:
            task_parts = [
                f"{b.name} {format_duration(b.duration_s)} ({b.pct_of_total:.1f}%)"
                for b in stats.by_task
            ]
            self.tasks_summary_lbl.configure(text="By Task: " + "  •  ".join(task_parts))
        else:
            self.tasks_summary_lbl.configure(text="By Task: —")

        # Filtered subset indicator
        if sel_game != "All Games" or self.filter_task_var.get() != "All Tasks":
            f_dur = sum(s.duration_s for s in filtered)
            self.filtered_summary_lbl.configure(
                text=f"Showing: {format_duration(f_dur)} ({self._pct_str(f_dur, stats.total_duration_s)}) • {len(filtered)}"
            )
        else:
            self.filtered_summary_lbl.configure(text="")

    def _insert_session_row(self, parent_iid: str, idx: int, s: SessionSummary, total_dur: float) -> None:
        iid = f"sess_{idx}"
        self._iid_to_session[iid] = s
        self.tree.insert(
            parent_iid,
            tk.END,
            iid=iid,
            text="",
            values=(
                s.game,
                s.tag or "—",
                s.date or "—",
                s.stamp,
                format_duration(s.duration_s, compact=True),
                self._pct_str(s.duration_s, total_dur),
                s.windows,
                f"{s.size_mb:.1f} MB",
            ),
        )

    def _render_sessions_view(self) -> None:
        filtered = self._filtered_sessions()
        self._update_totals_header(filtered)

        for item in self.tree.get_children():
            self.tree.delete(item)
        self._iid_to_session.clear()

        total_dur = self._dataset_stats.total_duration_s
        mode = self.view_mode_var.get()

        if mode == "Flat":
            self.tree.configure(show="headings")
            rows = list(filtered)
            if self._sort_col == "game":
                rows.sort(key=lambda s: s.game.lower(), reverse=self._sort_desc)
            elif self._sort_col == "tag":
                rows.sort(key=lambda s: (s.tag or "").lower(), reverse=self._sort_desc)
            elif self._sort_col == "date":
                rows.sort(key=lambda s: (s.date or "", s.stamp), reverse=self._sort_desc)
            elif self._sort_col in ("dur", "pct"):
                rows.sort(key=lambda s: s.duration_s, reverse=self._sort_desc)
            elif self._sort_col == "win":
                rows.sort(key=lambda s: s.windows, reverse=self._sort_desc)
            elif self._sort_col == "size":
                rows.sort(key=lambda s: s.size_mb, reverse=self._sort_desc)
            elif not self._sort_desc:
                rows.reverse()
            for idx, s in enumerate(rows):
                self._insert_session_row("", idx, s, total_dur)
            return

        self.tree.configure(show="tree headings")
        sess_counter = 0
        grp_counter = 0

        if mode == "By Game / Task / Date":
            by_game: dict[str, list[SessionSummary]] = defaultdict(list)
            for s in filtered:
                by_game[s.game or "untitled"].append(s)
            for g_name, g_items in sorted(by_game.items(), key=lambda kv: -sum(x.duration_s for x in kv[1])):
                g_dur = sum(x.duration_s for x in g_items)
                grp_counter += 1
                g_iid = f"grp_{grp_counter}"
                self.tree.insert(
                    "",
                    tk.END,
                    iid=g_iid,
                    text=f"{g_name} ({len(g_items)})",
                    open=True,
                    tags=("group_l1",),
                    values=(
                        g_name,
                        "—",
                        "—",
                        f"{len(g_items)} sessions",
                        format_duration(g_dur),
                        self._pct_str(g_dur, total_dur),
                        sum(x.windows for x in g_items),
                        f"{sum(x.size_mb for x in g_items):.1f} MB",
                    ),
                )
                by_task: dict[str, list[SessionSummary]] = defaultdict(list)
                for s in g_items:
                    by_task[s.tag or "session"].append(s)
                for t_name, t_items in sorted(by_task.items(), key=lambda kv: -sum(x.duration_s for x in kv[1])):
                    t_dur = sum(x.duration_s for x in t_items)
                    grp_counter += 1
                    t_iid = f"grp_{grp_counter}"
                    self.tree.insert(
                        g_iid,
                        tk.END,
                        iid=t_iid,
                        text=f"{t_name} ({len(t_items)})",
                        open=True,
                        tags=("group_l2",),
                        values=(
                            g_name,
                            t_name,
                            "—",
                            f"{len(t_items)} sessions",
                            format_duration(t_dur),
                            self._pct_str(t_dur, total_dur),
                            sum(x.windows for x in t_items),
                            f"{sum(x.size_mb for x in t_items):.1f} MB",
                        ),
                    )
                    by_date: dict[str, list[SessionSummary]] = defaultdict(list)
                    for s in t_items:
                        by_date[s.date or "unknown"].append(s)
                    for d_name, d_items in sorted(by_date.items(), key=lambda kv: kv[0], reverse=True):
                        d_dur = sum(x.duration_s for x in d_items)
                        grp_counter += 1
                        d_iid = f"grp_{grp_counter}"
                        self.tree.insert(
                            t_iid,
                            tk.END,
                            iid=d_iid,
                            text=f"{d_name} ({len(d_items)})",
                            open=True,
                            tags=("group_l3",),
                            values=(
                                g_name,
                                t_name,
                                d_name,
                                f"{len(d_items)} sessions",
                                format_duration(d_dur),
                                self._pct_str(d_dur, total_dur),
                                sum(x.windows for x in d_items),
                                f"{sum(x.size_mb for x in d_items):.1f} MB",
                            ),
                        )
                        for s in d_items:
                            self._insert_session_row(d_iid, sess_counter, s, total_dur)
                            sess_counter += 1

        elif mode == "By Task":
            by_task: dict[str, list[SessionSummary]] = defaultdict(list)
            for s in filtered:
                by_task[s.tag or "session"].append(s)
            for t_name, t_items in sorted(by_task.items(), key=lambda kv: -sum(x.duration_s for x in kv[1])):
                t_dur = sum(x.duration_s for x in t_items)
                grp_counter += 1
                t_iid = f"grp_{grp_counter}"
                self.tree.insert(
                    "",
                    tk.END,
                    iid=t_iid,
                    text=f"{t_name} ({len(t_items)})",
                    open=True,
                    tags=("group_l1",),
                    values=(
                        "—",
                        t_name,
                        "—",
                        f"{len(t_items)} sessions",
                        format_duration(t_dur),
                        self._pct_str(t_dur, total_dur),
                        sum(x.windows for x in t_items),
                        f"{sum(x.size_mb for x in t_items):.1f} MB",
                    ),
                )
                for s in t_items:
                    self._insert_session_row(t_iid, sess_counter, s, total_dur)
                    sess_counter += 1

        elif mode == "By Date":
            by_date: dict[str, list[SessionSummary]] = defaultdict(list)
            for s in filtered:
                by_date[s.date or "unknown"].append(s)
            for d_name, d_items in sorted(by_date.items(), key=lambda kv: kv[0], reverse=True):
                d_dur = sum(x.duration_s for x in d_items)
                grp_counter += 1
                d_iid = f"grp_{grp_counter}"
                self.tree.insert(
                    "",
                    tk.END,
                    iid=d_iid,
                    text=f"{d_name} ({len(d_items)})",
                    open=True,
                    tags=("group_l1",),
                    values=(
                        "—",
                        "—",
                        d_name,
                        f"{len(d_items)} sessions",
                        format_duration(d_dur),
                        self._pct_str(d_dur, total_dur),
                        sum(x.windows for x in d_items),
                        f"{sum(x.size_mb for x in d_items):.1f} MB",
                    ),
                )
                for s in d_items:
                    self._insert_session_row(d_iid, sess_counter, s, total_dur)
                    sess_counter += 1

    def _selected_session(self) -> SessionSummary | None:
        sel = self.tree.selection()
        if not sel:
            return None
        return self._iid_to_session.get(sel[0])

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
        self._current_frames = []
        self._current_tokens_by_idx = {}
        self.scrub_slider.configure(state="disabled")
        self.scrub_lbl.configure(text="Loading...")
        self.token_preview_lbl.configure(text="")

        frames_dir = sess.session_dir / "frames"
        ticks_path = sess.session_dir / "ticks.jsonl"

        def _load_session_preview_worker() -> None:
            frames = sorted(frames_dir.glob("*.jpg")) if frames_dir.exists() else []
            tokens_by_idx: dict[int, str] = {}
            if ticks_path.exists():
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
                                try:
                                    tokens_by_idx[int(row["window_idx"])] = str(row.get("action_token", ""))
                                except (TypeError, ValueError):
                                    continue
                except OSError:
                    pass

            def _apply_preview() -> None:
                if not self.winfo_exists() or seq != self._selection_seq:
                    return
                self._current_frames = frames
                self._current_tokens_by_idx = tokens_by_idx
                if self._current_frames:
                    max_idx = max(1, len(self._current_frames) - 1)
                    self.scrub_slider.configure(
                        from_=0,
                        to=max_idx,
                        number_of_steps=max_idx,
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

            self.ctx.post_ui(_apply_preview)

        threading.Thread(target=_load_session_preview_worker, name="EchoSightPreviewLoader", daemon=True).start()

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

    def _send_to_distill(self) -> None:
        sess = self._selected_session()
        if sess is None:
            messagebox.showinfo("Select Session", "Select a recorded session first.")
            return
        self.ctx.send_to_distill(sess.session_dir)

    def _send_to_formatter(self) -> None:
        sess = self._selected_session()
        if sess is None:
            messagebox.showinfo("Select Session", "Select a recorded session first.")
            return
        self.ctx.send_to_formatter(sess.session_dir, None)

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
            target_dir = sess.session_dir
            self._clear_preview_state()
            self.preview_meta_lbl.configure(text="Deleting session...")

            # H-24: Run multi-GB shutil.rmtree off the Tkinter UI thread so Hub/Safety Guard stay responsive
            def _delete_worker() -> None:
                err: str | None = None
                try:
                    shutil.rmtree(target_dir)
                except Exception as exc:
                    err = str(exc)

                def _after() -> None:
                    if not self.winfo_exists():
                        return
                    if err is not None:
                        messagebox.showerror("Delete Failed", err)
                    else:
                        self.ctx.log(f"[HUB] Deleted session: {target_dir}")
                    self.preview_meta_lbl.configure(text="No session selected")
                    self.refresh_sessions()
                    self.ctx.refresh_disk()

                self.ctx.post_ui(_after)

            threading.Thread(target=_delete_worker, name="EchoSightDeleteSession", daemon=True).start()
