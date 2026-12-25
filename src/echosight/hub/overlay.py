"""User-mode non-hooking floating Windows desktop HUD overlay with variable transparency.

Uses a standard user-mode borderless Tk Toplevel with Win32 WS_EX_LAYERED | WS_EX_TRANSPARENT |
WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE. Zero DirectX/Vulkan hooking, zero focus stealing.
"""

from __future__ import annotations

import tkinter as tk
from collections.abc import Callable

from echosight.config import HubSettings
from echosight.hub.theme import ThemePalette, get_theme
from echosight.services.telemetry import TelemetrySnapshot
from echosight.win32_input import (
    get_virtual_screen_bounds,
    keep_window_topmost,
    set_window_click_through,
)


class StatusOverlay:
    """Compact always-on-top HUD showing real-time recording state, health, Hz, and L/R audio."""

    WIDTH = 276
    HEIGHT = 86

    def __init__(
        self,
        parent: tk.Misc,
        settings: HubSettings,
        on_position_dragged: Callable[[int, int], None] | None = None,
        on_capture_exclusion_failed: Callable[[], None] | None = None,
    ) -> None:
        self._parent = parent
        self._settings = settings
        self._theme: ThemePalette = get_theme(settings.ui_theme)
        self._on_position_dragged = on_position_dragged
        self._on_capture_exclusion_failed = on_capture_exclusion_failed
        self._drag_x = 0
        self._drag_y = 0
        self._dragging = False
        self._drag_save_after_id: str | None = None
        self._exclusion_warned = False
        self.capture_exclusion_ok: bool = True

        t = self._theme
        self.win = tk.Toplevel(parent)
        self.win.overrideredirect(True)
        self.win.attributes("-topmost", True)
        self.win.configure(bg=t.hud_border)
        self.win.withdraw()

        self._inner = tk.Frame(self.win, bg=t.hud_bg, padx=10, pady=7)
        self._inner.pack(fill=tk.BOTH, expand=True, padx=1, pady=1)

        # Row 1: State dot + Title + State pill + Health pill
        self._r1 = tk.Frame(self._inner, bg=t.hud_bg)
        self._r1.pack(fill=tk.X)

        self.dot_label = tk.Label(self._r1, text="●", bg=t.hud_bg, fg=t.success, font=("Segoe UI", 11, "bold"))
        self.dot_label.pack(side=tk.LEFT, padx=(0, 5))

        self.state_label = tk.Label(
            self._r1, text="ECHOSIGHT  IDLE", bg=t.hud_bg, fg=t.text_primary, font=("Segoe UI", 9, "bold")
        )
        self.state_label.pack(side=tk.LEFT)

        self.health_label = tk.Label(
            self._r1, text="OK", bg=t.success_bg, fg=t.success, font=("Consolas", 8, "bold"), padx=6, pady=1
        )
        self.health_label.pack(side=tk.RIGHT)

        # Row 2: Live metrics (elapsed, Hz, frames, disk)
        self.metrics_label = tk.Label(
            self._inner,
            text="0.0s  •  0.0 Hz  •  0f (0 drop)",
            bg=t.hud_bg,
            fg=t.text_muted,
            font=("Consolas", 8),
            anchor=tk.W,
        )
        self.metrics_label.pack(fill=tk.X, pady=(3, 4))

        # Row 3: Stereo L/R mini VU meter + Note
        self._r3 = tk.Frame(self._inner, bg=t.hud_bg)
        self._r3.pack(fill=tk.X)

        self._aud_lbl = tk.Label(self._r3, text="AUD", bg=t.hud_bg, fg=t.text_muted, font=("Consolas", 7, "bold"))
        self._aud_lbl.pack(side=tk.LEFT, padx=(0, 5))
        self.vu_canvas = tk.Canvas(self._r3, width=96, height=10, bg=t.bg_btn_secondary, highlightthickness=0)
        self.vu_canvas.pack(side=tk.LEFT, pady=1)
        self._bar_l = self.vu_canvas.create_rectangle(0, 1, 0, 4, fill=t.success, width=0)
        self._bar_r = self.vu_canvas.create_rectangle(0, 6, 0, 9, fill=t.accent, width=0)

        self.note_label = tk.Label(
            self._r3, text="Ready", bg=t.hud_bg, fg=t.text_muted, font=("Segoe UI", 8), anchor=tk.E
        )
        self.note_label.pack(side=tk.RIGHT, fill=tk.X, expand=True)

        # Bind drag handlers (active only when click-through is unlocked)
        for widget in (self.win, self._inner, self._r1, self._r3, self.state_label, self.metrics_label, self.note_label):
            widget.bind("<ButtonPress-1>", self._start_drag)
            widget.bind("<B1-Motion>", self._do_drag)
            widget.bind("<ButtonRelease-1>", self._end_drag)

        self.apply_settings(settings)
        self._alive = True
        self._topmost_after_id: str | None = self.win.after(1000, self._periodic_topmost)

    def _periodic_topmost(self) -> None:
        self._topmost_after_id = None
        if not self._alive:
            return
        try:
            if self.win.winfo_exists() and self.win.state() != "withdrawn":
                keep_window_topmost(self.win.winfo_id())
            self._topmost_after_id = self.win.after(1000, self._periodic_topmost)
        except Exception:
            pass

    def _apply_click_through(self) -> None:
        ok = set_window_click_through(
            self.win.winfo_id(),
            bool(self._settings.overlay_click_through),
            exclude_from_capture=True,
        )
        self.capture_exclusion_ok = ok
        if not ok and not self._exclusion_warned:
            self._exclusion_warned = True
            if self._on_capture_exclusion_failed is not None:
                self._on_capture_exclusion_failed()

    def set_opacity_live(self, opacity: float) -> None:
        """Apply overlay alpha immediately without triggering disk I/O."""
        alpha = max(0.20, min(1.0, float(opacity)))
        try:
            self.win.attributes("-alpha", alpha)
        except Exception:
            pass

    def apply_settings(self, settings: HubSettings, current_state: str = "IDLE") -> None:
        self._settings = settings
        t = get_theme(settings.ui_theme)
        self._theme = t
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

        self.set_opacity_live(settings.overlay_opacity)
        self._position_window()

        should_show = bool(settings.overlay_enabled)
        if should_show and settings.overlay_auto_show_only and current_state == "IDLE":
            should_show = False

        if should_show:
            self.win.deiconify()
            self.win.update_idletasks()
            self._apply_click_through()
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
                    self._apply_click_through()
        else:
            self.win.withdraw()
            return

        t = self._theme
        state_colors = {
            "IDLE": t.success,
            "RECORDING": t.danger,
            "STOPPING": t.warn,
            "REPLAYING": t.accent,
            "FORMATTING": t.warn,
            "DISTILLING": t.accent,
            "AGENT_LIVE": t.accent,
        }
        dot_clr = state_colors.get(snap.state, t.text_muted)
        self.dot_label.configure(fg=dot_clr)
        tag = f"ECHOSIGHT  {snap.state}"
        if snap.state == "AGENT_LIVE":
            tag = "GEMPLAY  ACTIVE"
        elif snap.game and snap.state == "RECORDING":
            suffix = f" • {snap.tag}" if snap.tag else ""
            tag = f"REC  {snap.game[:10]}{suffix[:12]}"
        self.state_label.configure(text=tag[:22])

        if snap.health == "OK":
            self.health_label.configure(text="OK", bg=t.success_bg, fg=t.success)
        elif snap.health == "WARN":
            self.health_label.configure(text="WARN", bg=t.warn_bg, fg=t.warn)
        else:
            self.health_label.configure(text="ERR", bg=t.danger_bg, fg=t.danger)

        if snap.state == "RECORDING":
            metrics = (
                f"{snap.elapsed_s:5.1f}s  •  {snap.actual_video_hz:.1f}Hz  •  "
                f"{snap.frames_written}f ({snap.frames_dropped}d)  •  {snap.disk_free_gb:.0f}GB"
            )
        elif snap.state == "REPLAYING":
            metrics = f"{snap.elapsed_s:5.1f}s  •  drift {snap.clock_drift_ms:+.1f}ms  •  30Hz"
        elif snap.state == "AGENT_LIVE":
            lat_txt = f"{snap.model_latency_ms:.0f}ms" if snap.model_latency_ms > 0 else "—"
            metrics = f"T{snap.windows}  •  {lat_txt}  •  F9 Arm/Pause  •  F10 Kill"
        elif snap.state in ("DISTILLING", "FORMATTING"):
            metrics = snap.health_note or snap.state.title()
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
        # Do not let "Audio silent" hide active WARN / ERROR health diagnostics
        if snap.state == "RECORDING" and snap.health == "OK" and not snap.audio_active:
            note = "Audio silent"
        self.note_label.configure(text=note[:18])

    def _clamp_to_virtual_screen(self, x: int, y: int) -> tuple[int, int]:
        vx, vy, vw, vh = get_virtual_screen_bounds()
        max_x = vx + max(0, vw - self.WIDTH)
        max_y = vy + max(0, vh - self.HEIGHT)
        clamped_x = max(vx, min(int(x), max_x))
        clamped_y = max(vy, min(int(y), max_y))
        return clamped_x, clamped_y

    def _position_window(self) -> None:
        sw = self.win.winfo_screenwidth()
        sh = self.win.winfo_screenheight()
        margin = 18
        pos = self._settings.overlay_position
        if pos == "custom" and self._settings.overlay_custom_x is not None and self._settings.overlay_custom_y is not None:
            x, y = self._clamp_to_virtual_screen(
                int(self._settings.overlay_custom_x),
                int(self._settings.overlay_custom_y),
            )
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
        self._dragging = True
        self._drag_x = event.x
        self._drag_y = event.y

    def _do_drag(self, event: tk.Event) -> None:
        if self._settings.overlay_click_through or not self._dragging:
            return
        raw_x = self.win.winfo_x() + (event.x - self._drag_x)
        raw_y = self.win.winfo_y() + (event.y - self._drag_y)
        x, y = self._clamp_to_virtual_screen(raw_x, raw_y)
        self.win.geometry(f"+{x}+{y}")

    def _end_drag(self, _event: tk.Event) -> None:
        if not self._dragging:
            return
        self._dragging = False
        if self._settings.overlay_click_through or self._on_position_dragged is None:
            return
        x, y = self._clamp_to_virtual_screen(self.win.winfo_x(), self.win.winfo_y())
        if self._drag_save_after_id is not None:
            try:
                self.win.after_cancel(self._drag_save_after_id)
            except Exception:
                pass
        self._drag_save_after_id = self.win.after(
            120, lambda cx=x, cy=y: self._commit_drag_position(cx, cy)
        )

    def _commit_drag_position(self, x: int, y: int) -> None:
        self._drag_save_after_id = None
        if self._on_position_dragged is not None:
            self._on_position_dragged(x, y)

    def destroy(self) -> None:
        self._alive = False
        if self._topmost_after_id is not None:
            try:
                self.win.after_cancel(self._topmost_after_id)
            except Exception:
                pass
            self._topmost_after_id = None
        if self._drag_save_after_id is not None:
            try:
                self.win.after_cancel(self._drag_save_after_id)
            except Exception:
                pass
            self._drag_save_after_id = None
        try:
            self.win.destroy()
        except Exception:
            pass
