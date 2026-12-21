"""Tab 2: 1:1 SendInput Replay & Mouse Calibration."""

from __future__ import annotations

import math
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox

import customtkinter as ctk

from echosight.hub.tabs.base import HubContext
from echosight.hub.theme import ThemePalette
from echosight.replay import read_session_game_name
from echosight.services.telemetry import TelemetrySnapshot


class ReplayTab(ctk.CTkFrame):
    """Controls for 1:1 hardware scan-code replay calibration."""

    def __init__(self, master: ctk.CTkBaseClass, ctx: HubContext) -> None:
        super().__init__(master, fg_color="transparent")
        self.ctx = ctx

        self.session_var = tk.StringVar(value="")
        self.countdown_var = tk.StringVar(value="5")
        self.scale_var = tk.StringVar(value="1.00")
        self.window_mode_var = tk.BooleanVar(value=False)
        self.dry_run_var = tk.BooleanVar(value=False)

        self._build_ui()

    def _build_ui(self) -> None:
        t = self.ctx.theme
        self.card = ctk.CTkFrame(
            self, corner_radius=10, fg_color=t.bg_card, border_width=1, border_color=t.border_card
        )
        self.card.pack(fill="x", pady=(0, 12))

        pad = ctk.CTkFrame(self.card, fg_color="transparent")
        pad.pack(fill="x", padx=16, pady=16)

        ctk.CTkLabel(
            pad, text="1:1 SendInput Replay & Sensitivity Calibration", font=ctk.CTkFont(size=15, weight="bold")
        ).pack(anchor="w", pady=(0, 4))
        ctk.CTkLabel(
            pad,
            text="Respawn at your exact starting position in-game, start replay, and focus the game window during countdown. Press F9 to stop or F10 to emergency-release all keys.",
            text_color=t.text_muted,
            wraplength=820,
            justify="left",
        ).pack(anchor="w", pady=(0, 14))

        r1 = ctk.CTkFrame(pad, fg_color="transparent")
        r1.pack(fill="x", pady=(0, 12))
        ctk.CTkLabel(r1, text="Session Folder:", font=ctk.CTkFont(weight="bold")).pack(side="left", padx=(0, 8))
        ctk.CTkEntry(r1, textvariable=self.session_var).pack(side="left", fill="x", expand=True, padx=(0, 8))
        self.btn_browse = ctk.CTkButton(
            r1,
            text="Browse",
            width=90,
            fg_color=t.bg_btn_secondary,
            hover_color=t.bg_btn_secondary_hover,
            command=self._browse_session,
        )
        self.btn_browse.pack(side="right")

        r2 = ctk.CTkFrame(pad, fg_color="transparent")
        r2.pack(fill="x", pady=(0, 14))

        ctk.CTkLabel(r2, text="Countdown (s):").pack(side="left", padx=(0, 6))
        ctk.CTkEntry(r2, textvariable=self.countdown_var, width=64).pack(side="left", padx=(0, 18))

        ctk.CTkLabel(r2, text="Mouse Scale:").pack(side="left", padx=(0, 6))
        ctk.CTkEntry(r2, textvariable=self.scale_var, width=72).pack(side="left", padx=(0, 22))

        ctk.CTkSwitch(r2, text="5 Hz Window-Token Mode", variable=self.window_mode_var).pack(side="left", padx=(0, 18))
        ctk.CTkSwitch(r2, text="Dry Run (no SendInput)", variable=self.dry_run_var).pack(side="left")

        self.bar = ctk.CTkFrame(
            pad, fg_color=t.bg_well, corner_radius=8, border_width=1, border_color=t.border_subtle
        )
        self.bar.pack(fill="x")
        self.btn_start = ctk.CTkButton(
            self.bar,
            text="▶  Start 1:1 Replay",
            fg_color=t.accent,
            hover_color=t.accent_hover,
            text_color=t.accent_text,
            height=38,
            width=180,
            font=ctk.CTkFont(size=13, weight="bold"),
            command=self._start_replay,
        )
        self.btn_start.pack(side="left", padx=12, pady=10)

        self.btn_stop = ctk.CTkButton(
            self.bar,
            text="■  Stop / Release Keys (F10)",
            fg_color=t.danger_idle_bg,
            hover_color="#dc2626",
            text_color="#ffffff",
            text_color_disabled=t.danger_idle_text,
            border_width=1,
            border_color=t.danger_idle_border,
            height=38,
            state="disabled",
            command=self._stop_replay,
        )
        self.btn_stop.pack(side="left", padx=(0, 14), pady=10)

        self.status_lbl = ctk.CTkLabel(
            self.bar, text="Idle", font=ctk.CTkFont(family="Consolas", size=11), text_color=t.text_muted
        )
        self.status_lbl.pack(side="left", padx=8)

    def apply_theme(self, t: ThemePalette) -> None:
        self.card.configure(fg_color=t.bg_card, border_color=t.border_card)
        self.bar.configure(fg_color=t.bg_well, border_color=t.border_subtle)
        self.btn_browse.configure(fg_color=t.bg_btn_secondary, hover_color=t.bg_btn_secondary_hover)
        self.btn_start.configure(fg_color=t.accent, hover_color=t.accent_hover, text_color=t.accent_text)
        if self.ctx.replayer.is_running:
            self.btn_stop.configure(fg_color=t.danger, border_color=t.danger, text_color_disabled=t.danger_idle_text)
        else:
            self.btn_stop.configure(
                fg_color=t.danger_idle_bg, border_color=t.danger_idle_border, text_color_disabled=t.danger_idle_text
            )
        self.status_lbl.configure(text_color=t.text_muted)

    def set_session(self, session_dir: Path) -> None:
        self.session_var.set(str(session_dir))

    def _browse_session(self) -> None:
        chosen = filedialog.askdirectory(initialdir=self.ctx.settings.raw_data_root)
        if chosen:
            self.session_var.set(chosen)

    def _start_replay(self) -> None:
        busy, owner = self.ctx.is_any_task_busy()
        if busy:
            messagebox.showwarning("Busy", f"Stop active {owner} before starting replay.")
            return
        sess_path = Path(self.session_var.get().strip())
        if not sess_path.exists():
            messagebox.showwarning("Missing Session", "Select a valid recorded session folder first.")
            return
        session_game = read_session_game_name(sess_path)
        if not self.ctx.check_online_safety(session_game):
            return
        try:
            countdown = float(self.countdown_var.get())
            scale = float(self.scale_var.get())
        except ValueError:
            messagebox.showerror("Invalid Input", "Countdown and Mouse Scale must be numbers.")
            return

        if not (math.isfinite(countdown) and 0.0 <= countdown <= 60.0):
            messagebox.showerror("Invalid Countdown", "Countdown must be a finite number between 0 and 60 seconds.")
            return
        if not (math.isfinite(scale) and 0.0 < scale <= 20.0):
            messagebox.showerror("Invalid Mouse Scale", "Mouse Scale must be a finite number in (0, 20].")
            return

        ok = self.ctx.replayer.start(
            session_dir=sess_path,
            cfg=self.ctx.settings.to_capture_config(),
            countdown_s=countdown,
            mouse_scale=scale,
            use_window_deltas=bool(self.window_mode_var.get()),
            dry_run=bool(self.dry_run_var.get()),
        )
        if ok:
            t = self.ctx.theme
            self.btn_start.configure(state="disabled")
            self.btn_stop.configure(state="normal", fg_color=t.danger, border_color=t.danger)

    def _stop_replay(self) -> None:
        self.ctx.replayer.stop()

    def update_telemetry(self, snap: TelemetrySnapshot) -> None:
        t = self.ctx.theme
        if snap.state == "REPLAYING":
            self.btn_start.configure(state="disabled")
            self.btn_stop.configure(state="normal", fg_color=t.danger, border_color=t.danger)
            self.status_lbl.configure(
                text=f"{snap.health_note}  •  elapsed {snap.elapsed_s:.1f}s  •  drift {snap.clock_drift_ms:+.2f}ms"
            )
        elif snap.state == "IDLE":
            self.btn_start.configure(state="normal")
            self.btn_stop.configure(state="disabled", fg_color=t.danger_idle_bg, border_color=t.danger_idle_border)
            self.status_lbl.configure(text="Idle")
