"""User-mode non-hooking floating Windows desktop HUD overlay with variable transparency.

Uses a standard user-mode borderless Tk Toplevel with Win32 WS_EX_LAYERED | WS_EX_TRANSPARENT |
WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE. Zero DirectX/Vulkan hooking, zero focus stealing.
"""

from __future__ import annotations

import tkinter as tk
from typing import Callable

from echosight.config import HubSettings
from echosight.hub.theme import get_theme
from echosight.services.telemetry import TelemetrySnapshot
from echosight.win32_input import keep_window_topmost, set_window_click_through

BG_HUD = "#0f141e"
BORDER_HUD = "#2b3850"
FG_MAIN = "#eef2f8"
FG_DIM = "#8e9bb5"
CLR_OK = "#22c55e"
CLR_REC = "#ef4444"
CLR_BLUE = "#3b82f6"
CLR_WARN = "#f59e0b"


class StatusOverlay:
    """Compact always-on-top HUD showing real-time recording state, health, Hz, and L/R audio."""

    WIDTH = 276
    HEIGHT = 86

    def __init__(
        self,
        parent: tk.Misc,
        settings: HubSettings,
        on_position_dragged: Callable[[int, int], None] | None = None,
    ) -> None:
        self._parent = parent
        self._settings = settings
        self._on_position_dragged = on_position_dragged
        self._drag_x = 0
        self._drag_y = 0

        self.win = tk.Toplevel(parent)
        self.win.overrideredirect(True)
        self.win.attributes("-topmost", True)
        self.win.configure(bg=BORDER_HUD)
        self.win.withdraw()

        self._inner = tk.Frame(self.win, bg=BG_HUD, padx=10, pady=7)
        self._inner.pack(fill=tk.BOTH, expand=True, padx=1, pady=1)

        # Row 1: State dot + Title + State pill + Health pill
        self._r1 = tk.Frame(self._inner, bg=BG_HUD)
        self._r1.pack(fill=tk.X)

        self.dot_label = tk.Label(self._r1, text="●", bg=BG_HUD, fg=CLR_OK, font=("Segoe UI", 11, "bold"))
        self.dot_label.pack(side=tk.LEFT, padx=(0, 5))

        self.state_label = tk.Label(
            self._r1, text="ECHOSIGHT  IDLE", bg=BG_HUD, fg=FG_MAIN, font=("Segoe UI", 9, "bold")
        )
        self.state_label.pack(side=tk.LEFT)

        self.health_label = tk.Label(
            self._r1, text="OK", bg="#143322", fg=CLR_OK, font=("Consolas", 8, "bold"), padx=6, pady=1
        )
        self.health_label.pack(side=tk.RIGHT)

        # Row 2: Live metrics (elapsed, Hz, frames, disk)
        self.metrics_label = tk.Label(
            self._inner,
            text="0.0s  •  0.0 Hz  •  0f (0 drop)",
            bg=BG_HUD,
            fg=FG_DIM,
            font=("Consolas", 8),
            anchor=tk.W,
        )
        self.metrics_label.pack(fill=tk.X, pady=(3, 4))

        # Row 3: Stereo L/R mini VU meter + Note
        self._r3 = tk.Frame(self._inner, bg=BG_HUD)
        self._r3.pack(fill=tk.X)

        self._aud_lbl = tk.Label(self._r3, text="AUD", bg=BG_HUD, fg=FG_DIM, font=("Consolas", 7, "bold"))
        self._aud_lbl.pack(side=tk.LEFT, padx=(0, 5))
        self.vu_canvas = tk.Canvas(self._r3, width=96, height=10, bg="#192131", highlightthickness=0)
        self.vu_canvas.pack(side=tk.LEFT, pady=1)
        self._bar_l = self.vu_canvas.create_rectangle(0, 1, 0, 4, fill=CLR_OK, width=0)
        self._bar_r = self.vu_canvas.create_rectangle(0, 6, 0, 9, fill=CLR_BLUE, width=0)

        self.note_label = tk.Label(
            self._r3, text="Ready", bg=BG_HUD, fg=FG_DIM, font=("Segoe UI", 8), anchor=tk.E
        )
        self.note_label.pack(side=tk.RIGHT, fill=tk.X, expand=True)

        # Bind drag handlers (active only when click-through is unlocked)
        for widget in (self.win, self._inner, self._r1, self._r3, self.state_label, self.metrics_label, self.note_label):
            widget.bind("<ButtonPress-1>", self._start_drag)
            widget.bind("<B1-Motion>", self._do_drag)

        self.apply_settings(settings)
        self._alive = True
        self.win.after(1000, self._periodic_topmost)

    def _periodic_topmost(self) -> None:
        if not self._alive:
            return
        try:
            if self.win.winfo_exists() and self.win.state() != "withdrawn":
                keep_window_topmost(self.win.winfo_id())
            self.win.after(1000, self._periodic_topmost)
        except Exception:
            pass

    def apply_settings(self, settings: HubSettings, current_state: str = "IDLE") -> None:
        self._settings = settings
        t = get_theme(settings.ui_theme)
        self.win.configure(bg=t.hud_border)
        for w in (self._inner, self._r1, self._r3, self.dot_label, self.state_label, self.metrics_label, self._aud_lbl, self.note_label):
            w.configure(bg=t.hud_bg)
        self.state_label.configure(fg=t.text_primary)
        self.metrics_label.configure(fg=t.text_muted)
        self._aud_lbl.configure(fg=t.text_muted)
        self.note_label.configure(fg=t.text_muted)
        self.vu_canvas.configure(bg=t.bg_btn_secondary)
        self.vu_canvas.itemconfig(self._bar_l, fill=t.success)
        self.vu_canvas.itemconfig(self._bar_r, fill=t.accent)

        alpha = max(0.20, min(1.0, float(settings.overlay_opacity)))
        self.win.attributes("-alpha", alpha)
        self._position_window()

        should_show = bool(settings.overlay_enabled)
        if should_show and settings.overlay_auto_show_only and current_state == "IDLE":
            should_show = False

        if should_show:
            self.win.deiconify()
            self.win.update_idletasks()
            set_window_click_through(self.win.winfo_id(), bool(settings.overlay_click_through))
        else:
            self.win.withdraw()

    def update_telemetry(self, snap: TelemetrySnapshot) -> None:
        # Auto-show / auto-hide visibility
        if self._settings.overlay_enabled:
            if self._settings.overlay_auto_show_only and snap.state == "IDLE":
                self.win.withdraw()
            else:
                if self.win.state() == "withdrawn":
                    self.win.deiconify()
                    self.win.update_idletasks()
                    set_window_click_through(
                        self.win.winfo_id(), bool(self._settings.overlay_click_through)
                    )
        else:
            self.win.withdraw()
            return

        state_colors = {
            "IDLE": CLR_OK,
            "RECORDING": CLR_REC,
            "STOPPING": CLR_WARN,
            "REPLAYING": CLR_BLUE,
            "FORMATTING": CLR_WARN,
            "AGENT_LIVE": CLR_BLUE,
        }
        dot_clr = state_colors.get(snap.state, FG_DIM)
        self.dot_label.configure(fg=dot_clr)
        tag = f"ECHOSIGHT  {snap.state}"
        if snap.state == "AGENT_LIVE":
            tag = "GEMPLAY  ACTIVE"
        elif snap.game and snap.state == "RECORDING":
            suffix = f" • {snap.tag}" if snap.tag else ""
            tag = f"REC  {snap.game[:10]}{suffix[:12]}"
        self.state_label.configure(text=tag)

        if snap.health == "OK":
            self.health_label.configure(text="OK", bg="#143322", fg=CLR_OK)
        elif snap.health == "WARN":
            self.health_label.configure(text="WARN", bg="#3b2b12", fg=CLR_WARN)
        else:
            self.health_label.configure(text="ERR", bg="#3b1616", fg=CLR_REC)

        if snap.state == "RECORDING":
            metrics = (
                f"{snap.elapsed_s:5.1f}s  •  {snap.actual_video_hz:.1f}Hz  •  "
                f"{snap.frames_written}f ({snap.frames_dropped}d)  •  {snap.disk_free_gb:.0f}GB"
            )
        elif snap.state == "REPLAYING":
            metrics = f"{snap.elapsed_s:5.1f}s  •  drift {snap.clock_drift_ms:+.1f}ms  •  30Hz"
        else:
            disk_txt = f"{snap.disk_free_gb:.0f} GB free" if snap.disk_free_gb > 0 else "Standby"
            metrics = f"F9 Record  •  F10 Kill  •  {disk_txt}"
        self.metrics_label.configure(text=metrics)

        # Update mini stereo VU bars (already perceptually mapped to dBFS [0..1])
        w_l = int(max(0.0, min(1.0, snap.audio_rms_l)) * 96)
        w_r = int(max(0.0, min(1.0, snap.audio_rms_r)) * 96)
        self.vu_canvas.coords(self._bar_l, 0, 1, w_l, 4)
        self.vu_canvas.coords(self._bar_r, 0, 6, w_r, 9)

        note = snap.health_note or "Ready"
        if snap.state == "RECORDING" and not snap.audio_active:
            note = "Audio silent"
        self.note_label.configure(text=note[:18])

    def _position_window(self) -> None:
        sw = self.win.winfo_screenwidth()
        sh = self.win.winfo_screenheight()
        margin = 18
        pos = self._settings.overlay_position
        if pos == "custom" and self._settings.overlay_custom_x is not None and self._settings.overlay_custom_y is not None:
            x, y = int(self._settings.overlay_custom_x), int(self._settings.overlay_custom_y)
        elif pos == "top-left":
            x, y = margin, margin
        elif pos == "bottom-left":
            x, y = margin, max(margin, sh - self.HEIGHT - 60)
        elif pos == "bottom-right":
            x, y = max(margin, sw - self.WIDTH - margin), max(margin, sh - self.HEIGHT - 60)
        else:  # top-right default
            x, y = max(margin, sw - self.WIDTH - margin), margin
        self.win.geometry(f"{self.WIDTH}x{self.HEIGHT}+{x}+{y}")

    def _start_drag(self, event: tk.Event) -> None:
        if self._settings.overlay_click_through:
            return
        self._drag_x = event.x
        self._drag_y = event.y

    def _do_drag(self, event: tk.Event) -> None:
        if self._settings.overlay_click_through:
            return
        x = self.win.winfo_x() + (event.x - self._drag_x)
        y = self.win.winfo_y() + (event.y - self._drag_y)
        self.win.geometry(f"+{x}+{y}")
        if self._on_position_dragged is not None:
            self._on_position_dragged(x, y)

    def destroy(self) -> None:
        self._alive = False
        try:
            self.win.destroy()
        except Exception:
            pass
