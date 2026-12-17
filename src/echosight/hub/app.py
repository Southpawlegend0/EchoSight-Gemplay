"""EchoSight // GemPlay Control Hub — Layered Obsidian/Slate CustomTkinter Desktop App.

Features:
  - Native Windows 11 dark title bar + Per-Monitor V2 DPI awareness + custom EchoSight.ico
  - User-mode non-hooking floating HUD overlay with variable transparency & real-time TelemetryBus hooks
  - 4-step Semi-Guided First-Run Setup Wizard (Local Server OR OpenAI-Compatible API Key)
  - 6 modular tabs: Recorder, Replay, Dataset Formatter, GemPlay (Live Agent), Health, Settings & Overlay
"""

from __future__ import annotations

import datetime as dt
import os
import queue
import shutil
import subprocess
import sys
from pathlib import Path

import customtkinter as ctk
from PIL import Image

from echosight.config import ConfigStore, HubSettings
from echosight.hub.overlay import StatusOverlay
from echosight.hub.setup_wizard import SetupWizard
from echosight.hub.tabs.agent_tab import AgentTab
from echosight.hub.tabs.base import HubContext
from echosight.hub.tabs.formatter_tab import FormatterTab
from echosight.hub.tabs.health_tab import HealthTab
from echosight.hub.tabs.recorder_tab import RecorderTab
from echosight.hub.tabs.replay_tab import ReplayTab
from echosight.hub.tabs.settings_tab import SettingsTab
from echosight.hub.theme import get_theme
from echosight.services.recorder_service import RecorderService
from echosight.services.replay_service import ReplayService
from echosight.services.telemetry import TelemetryBus, TelemetrySnapshot
from echosight.win32_input import (
    HotkeyWatcher,
    apply_dark_title_bar,
    enable_dpi_awareness,
    release_all_active_injectors,
)

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")


def open_in_explorer(path: Path) -> None:
    """Open a directory in Windows File Explorer, creating it first if needed."""
    path.mkdir(parents=True, exist_ok=True)
    if sys.platform == "win32":
        os.startfile(str(path))  # type: ignore[attr-defined]
    else:
        subprocess.Popen(["xdg-open", str(path)])


def _find_asset(filename: str) -> Path | None:
    candidates = [
        Path(getattr(sys, "_MEIPASS", "")) / "assets" / filename,
        Path(__file__).resolve().parents[3] / "assets" / filename,
        Path.cwd() / "assets" / filename,
    ]
    for p in candidates:
        if p.exists():
            return p
    return None


class EchoSightHubApp:
    """Main modular EchoSight // GemPlay Control Hub application."""

    def __init__(self, root: ctk.CTk, config_store: ConfigStore | None = None, launch_wizard: bool = True) -> None:
        self.root = root
        self.config_store = config_store or ConfigStore()
        self.settings: HubSettings = self.config_store.load()
        self.theme = get_theme(self.settings.ui_theme)
        self._logo_img_ref: ctk.CTkImage | None = None

        self.root.title("EchoSight // Control Hub")
        self.root.geometry("1120x780")
        self.root.minsize(980, 680)
        self.root.configure(fg_color=self.theme.bg_root)

        self.root.update_idletasks()
        apply_dark_title_bar(self.root.winfo_id())
        ico = _find_asset("EchoSight.ico")
        if ico is not None:
            try:
                self.root.iconbitmap(str(ico))
            except Exception:
                pass

        self._ui_queue: queue.Queue[tuple[str, object]] = queue.Queue()
        self.telemetry = TelemetryBus()
        self.telemetry.subscribe(lambda snap: self._ui_queue.put(("telemetry", snap)))

        self.recorder = RecorderService(
            telemetry=self.telemetry,
            on_log=self._post_log,
            on_session_saved=lambda sdir: self._ui_queue.put(("session_saved", sdir)),
        )
        self.replayer = ReplayService(
            telemetry=self.telemetry,
            on_log=self._post_log,
        )
        self._idle_hotkeys = HotkeyWatcher(debounce_s=0.45)

        self.ctx = HubContext(
            settings=self.settings,
            theme=self.theme,
            telemetry=self.telemetry,
            recorder=self.recorder,
            replayer=self.replayer,
            log=self._post_log,
            save_settings=self._save_settings,
            open_folder=open_in_explorer,
            send_to_replay=self._send_to_replay,
            apply_overlay_settings=self._apply_overlay_settings,
            apply_theme=self._apply_theme,
            refresh_disk=self._refresh_disk_info,
            reopen_setup_wizard=self._open_setup_wizard,
        )

        self._build_layout()
        self.overlay = StatusOverlay(
            self.root,
            self.settings,
            on_position_dragged=self._on_overlay_dragged,
        )
        self._refresh_disk_info()

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.after(50, self._poll_ui_queue)
        self.root.after(60, self._poll_idle_hotkeys)
        self.root.after(10000, self._periodic_disk_refresh)

        self._append_log(f"EchoSight // Control Hub ready. Storage root: {self.settings.raw_data_root}")
        if launch_wizard and not self.settings.setup_completed:
            self.root.after(250, self._open_setup_wizard)

    def _build_layout(self) -> None:
        t = self.theme
        # Top Header Bar
        self.hdr_frame = ctk.CTkFrame(self.root, fg_color=t.bg_root, corner_radius=0)
        self.hdr_frame.pack(fill="x", padx=18, pady=(12, 8))

        # Brand mark from uploaded EchoSight logo
        logo_path = _find_asset("EchoSight_mark.png")
        if logo_path is not None:
            try:
                pil_logo = Image.open(logo_path)
                self._logo_img_ref = ctk.CTkImage(light_image=pil_logo, dark_image=pil_logo, size=(46, 46))
                ctk.CTkLabel(self.hdr_frame, image=self._logo_img_ref, text="").pack(side="left", padx=(0, 12))
            except Exception:
                pass

        left = ctk.CTkFrame(self.hdr_frame, fg_color="transparent")
        left.pack(side="left", fill="x", expand=True)

        title_row = ctk.CTkFrame(left, fg_color="transparent")
        title_row.pack(anchor="w")
        ctk.CTkLabel(
            title_row, text="EchoSight", font=ctk.CTkFont(size=22, weight="bold"), text_color=t.text_primary
        ).pack(side="left")
        self.gemplay_badge = ctk.CTkLabel(
            title_row,
            text="// GemPlay",
            font=ctk.CTkFont(family="Consolas", size=12, weight="bold"),
            fg_color=t.accent_soft_bg,
            text_color=t.accent,
            corner_radius=6,
            padx=8,
            pady=2,
        )
        self.gemplay_badge.pack(side="left", padx=(10, 0), pady=(3, 0))

        self.disk_label = ctk.CTkLabel(
            left, text="Checking storage...", text_color=t.text_muted, font=ctk.CTkFont(family="Consolas", size=11)
        )
        self.disk_label.pack(anchor="w", pady=(2, 0))

        right = ctk.CTkFrame(self.hdr_frame, fg_color="transparent")
        right.pack(side="right")

        self.status_pill = ctk.CTkLabel(
            right,
            text="  ● IDLE  ",
            fg_color=t.success_bg,
            text_color=t.success,
            corner_radius=8,
            font=ctk.CTkFont(size=12, weight="bold"),
            padx=10,
            pady=5,
        )
        self.status_pill.pack(side="left", padx=(0, 10))

        self.btn_open_raw = ctk.CTkButton(
            right,
            text="📁  Open Raw Folder",
            width=155,
            fg_color=t.bg_btn_secondary,
            hover_color=t.bg_btn_secondary_hover,
            border_width=1,
            border_color=t.border_card,
            command=lambda: open_in_explorer(Path(self.settings.raw_data_root)),
        )
        self.btn_open_raw.pack(side="left", padx=(0, 6))
        self.btn_open_fmt = ctk.CTkButton(
            right,
            text="📁  Open Formatted",
            width=145,
            fg_color=t.bg_btn_secondary,
            hover_color=t.bg_btn_secondary_hover,
            border_width=1,
            border_color=t.border_card,
            command=lambda: open_in_explorer(Path(self.settings.formatted_data_root)),
        )
        self.btn_open_fmt.pack(side="left")

        # Safety Banner
        safety = ctk.CTkFrame(
            self.root, fg_color=t.danger_bg, corner_radius=8, border_width=1, border_color="#4c1d24"
        )
        safety.pack(fill="x", padx=18, pady=(0, 8))
        ctk.CTkLabel(
            safety,
            text="⚠  SINGLE-PLAYER OFFLINE TITLES ONLY — Close EchoSight.exe before launching any online or anti-cheat game.",
            text_color="#fca5a5",
            font=ctk.CTkFont(size=11, weight="bold"),
        ).pack(pady=5)

        tab_sel = "#0e7490" if t.key == "echosight" else t.accent
        # Modular TabView
        self.tabview = ctk.CTkTabview(
            self.root,
            fg_color=t.bg_tabview,
            segmented_button_fg_color=t.bg_card,
            segmented_button_selected_color=tab_sel,
            segmented_button_selected_hover_color=t.accent_hover,
            segmented_button_unselected_color=t.bg_card,
            segmented_button_unselected_hover_color=t.bg_btn_secondary,
            text_color=t.text_primary,
            corner_radius=12,
            border_width=1,
            border_color=t.border_card,
        )
        self.tabview.pack(fill="both", expand=True, padx=18, pady=(0, 8))

        t_rec = self.tabview.add("1. Recorder")
        t_rep = self.tabview.add("2. Replay")
        t_fmt = self.tabview.add("3. Dataset Formatter")
        t_agt = self.tabview.add("4. GemPlay (Live Agent)")
        t_hlt = self.tabview.add("5. Health")
        t_set = self.tabview.add("6. Settings & Overlay")

        self.recorder_tab = RecorderTab(t_rec, self.ctx)
        self.recorder_tab.pack(fill="both", expand=True, padx=6, pady=6)

        self.replay_tab = ReplayTab(t_rep, self.ctx)
        self.replay_tab.pack(fill="both", expand=True, padx=6, pady=6)

        self.formatter_tab = FormatterTab(t_fmt, self.ctx)
        self.formatter_tab.pack(fill="both", expand=True, padx=6, pady=6)

        self.agent_tab = AgentTab(t_agt, self.ctx)
        self.agent_tab.pack(fill="both", expand=True, padx=6, pady=6)

        self.health_tab = HealthTab(t_hlt, self.ctx)
        self.health_tab.pack(fill="both", expand=True, padx=6, pady=6)

        self.settings_tab = SettingsTab(t_set, self.ctx)
        self.settings_tab.pack(fill="both", expand=True, padx=6, pady=6)

        # Bottom Activity Log
        self.log_card = ctk.CTkFrame(
            self.root, fg_color=t.bg_tabview, corner_radius=10, border_width=1, border_color=t.border_card
        )
        self.log_card.pack(fill="x", padx=18, pady=(0, 14))

        lhdr = ctk.CTkFrame(self.log_card, fg_color="transparent")
        lhdr.pack(fill="x", padx=12, pady=(6, 2))
        ctk.CTkLabel(lhdr, text="Activity Log", text_color=t.text_muted, font=ctk.CTkFont(size=11, weight="bold")).pack(
            side="left"
        )
        ctk.CTkButton(
            lhdr, text="Clear", width=55, height=22, font=ctk.CTkFont(size=11), fg_color=t.bg_btn_secondary, command=self._clear_log
        ).pack(side="right")

        self.log_box = ctk.CTkTextbox(
            self.log_card, height=92, fg_color=t.bg_well, font=ctk.CTkFont(family="Consolas", size=11)
        )
        self.log_box.pack(fill="x", padx=10, pady=(0, 8))
        self.log_box.configure(state="disabled")

    # ------------------------------------------------------------------
    # Hub Context Callbacks
    # ------------------------------------------------------------------

    def _save_settings(self) -> None:
        self.config_store.save(self.settings)

    def _send_to_replay(self, session_dir: Path) -> None:
        self.replay_tab.set_session(session_dir)
        self.tabview.set("2. Replay")
        self._append_log(f"[HUB] Sent session to Replay tab: {session_dir}")

    def _apply_overlay_settings(self) -> None:
        self.overlay.apply_settings(self.settings, current_state=self.telemetry.latest().state)

    def _apply_theme(self) -> None:
        t = get_theme(self.settings.ui_theme)
        self.theme = t
        self.ctx.theme = t
        self.root.configure(fg_color=t.bg_root)
        self.hdr_frame.configure(fg_color=t.bg_root)
        self.disk_label.configure(text_color=t.text_muted)
        self.gemplay_badge.configure(fg_color=t.accent_soft_bg, text_color=t.accent)
        self.btn_open_raw.configure(fg_color=t.bg_btn_secondary, hover_color=t.bg_btn_secondary_hover, border_color=t.border_card)
        self.btn_open_fmt.configure(fg_color=t.bg_btn_secondary, hover_color=t.bg_btn_secondary_hover, border_color=t.border_card)
        tab_sel = "#0e7490" if t.key == "echosight" else t.accent
        self.tabview.configure(
            fg_color=t.bg_tabview,
            border_color=t.border_card,
            segmented_button_fg_color=t.bg_card,
            segmented_button_selected_color=tab_sel,
            segmented_button_selected_hover_color=t.accent_hover,
            segmented_button_unselected_color=t.bg_card,
            segmented_button_unselected_hover_color=t.bg_btn_secondary,
        )
        self.log_card.configure(fg_color=t.bg_tabview, border_color=t.border_card)
        self.log_box.configure(fg_color=t.bg_well)
        self.recorder_tab.apply_theme(t)
        self.replay_tab.apply_theme(t)
        self.formatter_tab.apply_theme(t)
        self.agent_tab.apply_theme(t)
        self.health_tab.apply_theme(t)
        self.settings_tab.apply_theme(t)
        self._apply_overlay_settings()

    def _on_overlay_dragged(self, x: int, y: int) -> None:
        self.settings.overlay_position = "custom"
        self.settings.overlay_custom_x = x
        self.settings.overlay_custom_y = y
        self._save_settings()
        self.settings_tab.sync_from_settings()

    def _open_setup_wizard(self) -> None:
        SetupWizard(self.root, self.settings, on_complete=self._on_wizard_complete)

    def _on_wizard_complete(self, updated: HubSettings) -> None:
        self.settings = updated
        self.ctx.settings = updated
        self._save_settings()
        self.recorder_tab.sync_from_settings()
        self.formatter_tab.sync_from_settings()
        self.agent_tab.sync_from_settings()
        self.settings_tab.sync_from_settings()
        self._apply_theme()
        self._refresh_disk_info()
        self._append_log("[SETUP] Guided setup completed and saved.")

    # ------------------------------------------------------------------
    # Polling, Telemetry, Hotkeys & Shutdown
    # ------------------------------------------------------------------

    def _poll_idle_hotkeys(self) -> None:
        if (
            self.settings.global_hotkeys_enabled
            and not self.recorder.is_recording
            and not self.replayer.is_running
        ):
            toggle_edge, kill_edge = self._idle_hotkeys.poll()
            if toggle_edge:
                self._append_log("[HOTKEY] F9 detected — starting recording.")
                self.recorder_tab.start_recording()
                self._idle_hotkeys.reset()
            elif kill_edge:
                self._append_log("[HOTKEY] F10 detected (already idle).")
        self.root.after(60, self._poll_idle_hotkeys)

    def _poll_ui_queue(self) -> None:
        while True:
            try:
                kind, payload = self._ui_queue.get_nowait()
            except queue.Empty:
                break

            if kind == "log":
                self._append_log(str(payload))
            elif kind == "telemetry":
                snap: TelemetrySnapshot = payload  # type: ignore[assignment]
                self._apply_telemetry(snap)
            elif kind == "session_saved":
                self.recorder_tab.refresh_sessions()
                self._refresh_disk_info()
                self._idle_hotkeys.reset()

        self.root.after(50, self._poll_ui_queue)

    def _apply_telemetry(self, snap: TelemetrySnapshot) -> None:
        styles = {
            "IDLE": ("  ● IDLE  ", "#143322", "#22c55e"),
            "RECORDING": ("  ● RECORDING  ", "#451419", "#ef4444"),
            "STOPPING": ("  ● STOPPING  ", "#3b2b12", "#f59e0b"),
            "REPLAYING": ("  ● REPLAYING  ", "#172b4d", "#60a5fa"),
            "FORMATTING": ("  ● FORMATTING  ", "#3b2b12", "#f59e0b"),
            "AGENT_LIVE": ("  ● GEMPLAY ACTIVE  ", "#12343b", "#38bdf8"),
        }
        text, bg, fg = styles.get(snap.state, (f"  ● {snap.state}  ", "#1e293b", "#e2e8f0"))
        self.status_pill.configure(text=text, fg_color=bg, text_color=fg)

        if snap.state == "AGENT_LIVE":
            self.gemplay_badge.configure(fg_color="#12343b", text_color="#38bdf8")
        else:
            self.gemplay_badge.configure(fg_color="#141b29", text_color="#64748b")

        self.recorder_tab.update_telemetry(snap)
        self.replay_tab.update_telemetry(snap)
        self.overlay.update_telemetry(snap)
        if snap.state == "IDLE":
            # Prevent F9 that just stopped replay or recording from re-triggering a new recording
            self._idle_hotkeys.reset()

    def _refresh_disk_info(self) -> None:
        raw_path = Path(self.settings.raw_data_root)
        anchor = Path(raw_path.drive + "\\") if raw_path.drive else Path.home()
        if anchor.exists():
            u = shutil.disk_usage(anchor)
            free_gb = u.free / (1024**3)
            total_gb = u.total / (1024**3)
            self.disk_label.configure(
                text=f"Storage ({anchor}): {free_gb:.1f} GB free / {total_gb:.1f} GB total  •  Audio: {self.settings.audio_device_name}"
            )
            if self.telemetry.latest().state == "IDLE":
                self.overlay.update_telemetry(
                    TelemetrySnapshot(state="IDLE", health="OK", health_note="Ready", disk_free_gb=free_gb)
                )
        else:
            self.disk_label.configure(text=f"Storage root: {raw_path} (drive unavailable)")

    def _periodic_disk_refresh(self) -> None:
        self._refresh_disk_info()
        self.root.after(10000, self._periodic_disk_refresh)

    def _post_log(self, msg: str) -> None:
        self._ui_queue.put(("log", msg))

    def _append_log(self, msg: str) -> None:
        ts = dt.datetime.now().strftime("%H:%M:%S")
        self.log_box.configure(state="normal")
        self.log_box.insert("end", f"[{ts}] {msg}\n")
        self.log_box.see("end")
        self.log_box.configure(state="disabled")

    def _clear_log(self) -> None:
        self.log_box.configure(state="normal")
        self.log_box.delete("1.0", "end")
        self.log_box.configure(state="disabled")

    def _on_close(self) -> None:
        self.recorder_tab.shutdown()
        if self.recorder.is_recording:
            self.recorder.stop()
            self.recorder.join(timeout=4.0)
        if self.replayer.is_running:
            self.replayer.stop()
            self.replayer.join(timeout=4.0)
        release_all_active_injectors()
        self.overlay.destroy()
        self.root.destroy()


def main() -> int:
    enable_dpi_awareness()
    root = ctk.CTk()
    EchoSightHubApp(root)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
