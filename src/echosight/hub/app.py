"""EchoSight // GemPlay Control Hub — Layered Obsidian/Slate CustomTkinter Desktop App.

Features:
  - Native Windows 11 dark title bar + Per-Monitor V2 DPI awareness + custom EchoSight.ico
  - User-mode non-hooking floating HUD overlay with variable transparency & real-time TelemetryBus hooks
  - Last-Chance Online/Anti-Cheat Safety Guard (auto-halts hooks and prompts immediate exit)
  - 4-step Semi-Guided First-Run Setup Wizard (Local Server OR OpenAI-Compatible API Key)
  - 7 modular tabs: Recorder, Replay, Distill, Dataset Formatter, GemPlay, Health, Settings
"""

from __future__ import annotations

import datetime as dt
import logging
import os
import queue
import subprocess
import sys
import threading
import tkinter as tk
from collections.abc import Callable
from logging.handlers import RotatingFileHandler
from pathlib import Path
from tkinter import messagebox

import customtkinter as ctk
from PIL import Image

from echosight.config import ConfigStore, HubSettings, default_config_path, safe_disk_usage_gb
from echosight.hub.overlay import StatusOverlay
from echosight.hub.setup_wizard import SetupWizard
from echosight.hub.tabs.agent_tab import AgentTab
from echosight.hub.tabs.base import HubContext
from echosight.hub.tabs.distill_tab import DistillTab
from echosight.hub.tabs.formatter_tab import FormatterTab
from echosight.hub.tabs.health_tab import HealthTab
from echosight.hub.tabs.recorder_tab import RecorderTab
from echosight.hub.tabs.replay_tab import ReplayTab
from echosight.hub.tabs.settings_tab import SettingsTab
from echosight.hub.theme import get_theme
from echosight.safety_guard import (
    SafetyMatch,
    check_game_name_safety,
    has_anticheat_match,
    scan_for_protected_activity,
)
from echosight.services.agent_service import AgentService
from echosight.services.recorder_service import RecorderService
from echosight.services.replay_service import ReplayService
from echosight.services.telemetry import TelemetryBus, TelemetrySnapshot
from echosight.win32_input import (
    HotkeyWatcher,
    apply_dark_title_bar,
    enable_dpi_awareness,
    play_chime,
    release_all_active_injectors,
)

logger = logging.getLogger(__name__)

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

_MAX_LOG_LINES = 1000
_LOGGING_CONFIGURED = False


def get_log_file_path() -> Path:
    """Return user-scoped rotating log file path under %APPDATA%\\EchoSight\\logs\\echosight.log."""
    return default_config_path().parent / "logs" / "echosight.log"


def configure_file_logging() -> Path | None:
    """Configure rotating file logging + crash excepthooks (essential for console=False .exe)."""
    global _LOGGING_CONFIGURED
    log_path = get_log_file_path()
    if _LOGGING_CONFIGURED:
        return log_path
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        handler = RotatingFileHandler(
            log_path,
            maxBytes=2 * 1024 * 1024,
            backupCount=3,
            encoding="utf-8",
        )
        handler.setFormatter(
            logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
        )
        root_logger = logging.getLogger()
        root_logger.setLevel(logging.INFO)
        root_logger.addHandler(handler)
        logging.getLogger("httpx").setLevel(logging.WARNING)
        logging.getLogger("httpcore").setLevel(logging.WARNING)
        logging.getLogger("google_genai").setLevel(logging.WARNING)
        logging.getLogger("urllib3").setLevel(logging.WARNING)

        orig_excepthook = sys.excepthook

        def _sys_excepthook(exc_type, exc_value, exc_tb) -> None:
            try:
                release_all_active_injectors()
            except Exception:
                pass
            root_logger.critical("Unhandled exception", exc_info=(exc_type, exc_value, exc_tb))
            orig_excepthook(exc_type, exc_value, exc_tb)

        sys.excepthook = _sys_excepthook

        if hasattr(threading, "excepthook"):
            orig_thread_hook = threading.excepthook

            def _thread_excepthook(args) -> None:
                try:
                    release_all_active_injectors()
                except Exception:
                    pass
                root_logger.critical(
                    "Unhandled thread exception in %s",
                    getattr(args.thread, "name", "unknown"),
                    exc_info=(args.exc_type, args.exc_value, args.exc_traceback),
                )
                orig_thread_hook(args)

            threading.excepthook = _thread_excepthook

        _LOGGING_CONFIGURED = True
        return log_path
    except Exception:
        return None


def open_in_explorer(path: Path) -> None:
    """Open a directory in Windows File Explorer, creating it first if needed."""
    path.mkdir(parents=True, exist_ok=True)
    if sys.platform == "win32":
        os.startfile(str(path))  # type: ignore[attr-defined]  # noqa: S606
    else:
        import shutil

        opener = shutil.which("xdg-open")
        if opener:
            subprocess.Popen([opener, str(path)])  # noqa: S603


def _find_asset(filename: str) -> Path | None:
    candidates: list[Path] = []
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidates.append(Path(meipass) / "assets" / filename)
    candidates.extend(
        [
            Path(__file__).resolve().parents[3] / "assets" / filename,
            Path.cwd() / "assets" / filename,
        ]
    )
    for p in candidates:
        if p.exists():
            return p
    return None


class EchoSightHubApp:
    """Main modular EchoSight // GemPlay Control Hub application."""

    def __init__(
        self,
        root: ctk.CTk,
        config_store: ConfigStore | None = None,
        launch_wizard: bool = True,
        enable_safety_monitor: bool = True,
    ) -> None:
        self.root = root
        self.config_store = config_store or ConfigStore()
        self.settings: HubSettings = self.config_store.load()
        self.theme = get_theme(self.settings.ui_theme)
        self._logo_img_ref: ctk.CTkImage | None = None
        self._wizard_open = False
        self._closing = False
        self._safety_monitor_enabled = enable_safety_monitor
        self._safety_scan_in_flight = False
        self._safety_alert_dialog: ctk.CTkToplevel | None = None
        self._acknowledged_safety_sigs: set[str] = set()

        self.root.title("EchoSight // Control Hub")
        self.root.geometry("1160x800")
        self.root.minsize(1100, 760)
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
        self.agent = AgentService(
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
            agent=self.agent,
            log=self._post_log,
            post_ui=self.post_ui,
            save_settings=self._save_settings,
            open_folder=open_in_explorer,
            send_to_replay=self._send_to_replay,
            send_to_distill=self._send_to_distill,
            send_to_formatter=self._send_to_formatter,
            apply_overlay_settings=self._apply_overlay_settings,
            apply_theme=self._apply_theme,
            refresh_disk=self._refresh_disk_info,
            reopen_setup_wizard=self._open_setup_wizard,
            check_online_safety=self._check_online_safety,
            sync_tabs=self._sync_all_tabs,
        )

        self._build_layout()
        self.overlay = StatusOverlay(
            self.root,
            self.settings,
            on_position_dragged=self._on_overlay_dragged,
            on_capture_exclusion_failed=lambda: self._post_log(
                "[WARN] Overlay WDA_EXCLUDEFROMCAPTURE failed (requires Windows 10 2004+); HUD may appear in recordings."
            ),
        )
        self._refresh_disk_info()

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.after(50, self._poll_ui_queue)
        self.root.after(60, self._poll_idle_hotkeys)
        self.root.after(10000, self._periodic_disk_refresh)
        if self._safety_monitor_enabled:
            self.root.after(1000, self._periodic_safety_check)

        self._append_log(f"EchoSight // Control Hub ready. Storage root: {self.settings.raw_data_root}")
        if self.config_store.last_load_warning:
            self._append_log(f"[WARN] {self.config_store.last_load_warning}")
        if launch_wizard and not self.settings.setup_completed:
            self.root.after(250, self._open_setup_wizard)

    def post_ui(self, fn: Callable[[], None]) -> None:
        """Thread-safe dispatch to execute `fn` on the Tkinter main thread via `_ui_queue`."""
        self._ui_queue.put(("call", fn))

    def _build_layout(self) -> None:
        t = self.theme
        # Top Header Bar
        self.hdr_frame = ctk.CTkFrame(self.root, fg_color=t.bg_root, corner_radius=0)
        self.hdr_frame.pack(fill="x", padx=18, pady=(12, 8))

        # Brand mark from EchoSight logo
        logo_path = _find_asset("EchoSight_mark.png")
        if logo_path is not None:
            try:
                pil_logo = Image.open(logo_path)
                self._logo_img_ref = ctk.CTkImage(light_image=pil_logo, dark_image=pil_logo, size=(46, 46))
                ctk.CTkLabel(self.hdr_frame, image=self._logo_img_ref, text="").pack(side="left", padx=(0, 12))
            except Exception:
                pass

        # Pack right-side controls FIRST so long audio device names in disk_label can never push buttons off-screen
        right = ctk.CTkFrame(self.hdr_frame, fg_color="transparent")
        right.pack(side="right", padx=(12, 0))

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
            left,
            text="Checking storage...",
            text_color=t.text_muted,
            font=ctk.CTkFont(family="Consolas", size=11),
            anchor="w",
        )
        self.disk_label.pack(fill="x", anchor="w", pady=(2, 0))

        # Safety Banner
        self.safety_banner = ctk.CTkFrame(
            self.root, fg_color=t.danger_bg, corner_radius=8, border_width=1, border_color=t.danger
        )
        self.safety_banner.pack(fill="x", padx=18, pady=(0, 8))
        self.safety_banner_lbl = ctk.CTkLabel(
            self.safety_banner,
            text="⚠  SINGLE-PLAYER OFFLINE TITLES ONLY — Close EchoSight.exe before launching any online or anti-cheat game.",
            text_color=t.text_primary,
            font=ctk.CTkFont(size=11, weight="bold"),
        )
        self.safety_banner_lbl.pack(pady=5)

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
        t_dst = self.tabview.add("3. Distill")
        t_fmt = self.tabview.add("4. Dataset Formatter")
        t_agt = self.tabview.add("5. GemPlay")
        t_hlt = self.tabview.add("6. Health")
        t_set = self.tabview.add("7. Settings")

        self.recorder_tab = RecorderTab(t_rec, self.ctx)
        self.recorder_tab.pack(fill="both", expand=True, padx=6, pady=6)

        self.replay_tab = ReplayTab(t_rep, self.ctx)
        self.replay_tab.pack(fill="both", expand=True, padx=6, pady=6)

        self.distill_tab = DistillTab(t_dst, self.ctx)
        self.distill_tab.pack(fill="both", expand=True, padx=6, pady=6)

        self.formatter_tab = FormatterTab(t_fmt, self.ctx)
        self.formatter_tab.pack(fill="both", expand=True, padx=6, pady=6)

        self.agent_tab = AgentTab(t_agt, self.ctx)
        self.agent_tab.pack(fill="both", expand=True, padx=6, pady=6)

        self.health_tab = HealthTab(t_hlt, self.ctx)
        self.health_tab.pack(fill="both", expand=True, padx=6, pady=6)

        self.settings_tab = SettingsTab(t_set, self.ctx)
        self.settings_tab.pack(fill="both", expand=True, padx=6, pady=6)

        # Bottom Activity Log (compact default + collapsible to maximize tab viewport)
        self._log_collapsed = False
        self.log_card = ctk.CTkFrame(
            self.root, fg_color=t.bg_tabview, corner_radius=10, border_width=1, border_color=t.border_card
        )
        self.log_card.pack(fill="x", padx=18, pady=(0, 12))

        lhdr = ctk.CTkFrame(self.log_card, fg_color="transparent")
        lhdr.pack(fill="x", padx=12, pady=(5, 2))
        self.btn_toggle_log = ctk.CTkButton(
            lhdr,
            text="▾ Activity Log",
            width=105,
            height=22,
            anchor="w",
            font=ctk.CTkFont(size=11, weight="bold"),
            fg_color="transparent",
            hover_color=t.bg_btn_secondary,
            text_color=t.text_muted,
            command=self._toggle_log_panel,
        )
        self.btn_toggle_log.pack(side="left")
        self.btn_clear_log = ctk.CTkButton(
            lhdr,
            text="Clear",
            width=55,
            height=22,
            font=ctk.CTkFont(size=11),
            fg_color=t.bg_btn_secondary,
            hover_color=t.bg_btn_secondary_hover,
            command=self._clear_log,
        )
        self.btn_clear_log.pack(side="right")

        self.log_box = ctk.CTkTextbox(
            self.log_card, height=64, fg_color=t.bg_well, font=ctk.CTkFont(family="Consolas", size=11)
        )
        self.log_box.pack(fill="x", padx=10, pady=(0, 6))
        self.log_box.configure(state="disabled")

    # ------------------------------------------------------------------
    # Hub Context Callbacks
    # ------------------------------------------------------------------

    def _save_settings(self) -> bool:
        try:
            self.config_store.save(self.settings)
            return True
        except RuntimeError as exc:
            self._append_log(f"[ERROR] {exc}")
            messagebox.showerror("Secure Key Storage Error", str(exc))
            return False

    def _send_to_replay(self, session_dir: Path) -> None:
        self.replay_tab.set_session(session_dir)
        self.tabview.set("2. Replay")
        self._append_log(f"[HUB] Sent session to Replay tab: {session_dir}")

    def _send_to_distill(self, session_dir: Path) -> None:
        self.distill_tab.set_session(session_dir)
        self.tabview.set("3. Distill")
        self._append_log(f"[HUB] Sent session to Distill tab: {session_dir}")

    def _send_to_formatter(self, raw_dir: Path, distill_dir: Path | None = None) -> None:
        self.formatter_tab.set_sources(raw_dir, distill_dir)
        self.tabview.set("4. Dataset Formatter")
        self._append_log(f"[HUB] Sent session to Dataset Formatter: {raw_dir}")

    def _apply_overlay_settings(self) -> None:
        self.overlay.apply_settings(self.settings, current_state=self.telemetry.latest().state)

    def _apply_theme(self) -> None:
        t = get_theme(self.settings.ui_theme)
        self.theme = t
        self.ctx.theme = t
        self.root.configure(fg_color=t.bg_root)
        self.hdr_frame.configure(fg_color=t.bg_root)
        self.disk_label.configure(text_color=t.text_muted)
        self.safety_banner.configure(fg_color=t.danger_bg, border_color=t.danger)
        self.safety_banner_lbl.configure(text_color=t.text_primary)
        self.gemplay_badge.configure(fg_color=t.accent_soft_bg, text_color=t.accent)
        self.btn_open_raw.configure(fg_color=t.bg_btn_secondary, hover_color=t.bg_btn_secondary_hover, border_color=t.border_card)
        self.btn_open_fmt.configure(fg_color=t.bg_btn_secondary, hover_color=t.bg_btn_secondary_hover, border_color=t.border_card)
        if hasattr(self, "btn_clear_log"):
            self.btn_clear_log.configure(fg_color=t.bg_btn_secondary, hover_color=t.bg_btn_secondary_hover)
        if hasattr(self, "btn_toggle_log"):
            self.btn_toggle_log.configure(hover_color=t.bg_btn_secondary, text_color=t.text_muted)
        if hasattr(self, "status_pill"):
            cur_state = self.telemetry.latest().state
            if cur_state == "RECORDING":
                self.status_pill.configure(fg_color=t.danger_bg, text_color=t.danger)
            elif cur_state in ("REPLAYING", "AGENT_LIVE"):
                self.status_pill.configure(fg_color=t.accent_soft_bg, text_color=t.accent)
            else:
                self.status_pill.configure(fg_color=t.success_bg, text_color=t.success)
        self.tabview.configure(
            fg_color=t.bg_tabview,
            border_color=t.border_card,
            segmented_button_fg_color=t.bg_card,
            segmented_button_selected_color=t.tab_selected,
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
        self.distill_tab.apply_theme(t)
        self._apply_overlay_settings()

    def _toggle_log_panel(self) -> None:
        self._log_collapsed = not self._log_collapsed
        if self._log_collapsed:
            self.log_box.pack_forget()
            self.btn_toggle_log.configure(text="▸ Activity Log")
        else:
            self.log_box.pack(fill="x", padx=10, pady=(0, 6))
            self.btn_toggle_log.configure(text="▾ Activity Log")

    def _on_overlay_dragged(self, x: int, y: int) -> None:
        self.settings.overlay_position = "custom"
        self.settings.overlay_custom_x = x
        self.settings.overlay_custom_y = y
        self._save_settings()
        self.settings_tab.sync_from_settings()

    def _open_setup_wizard(self) -> None:
        if self._wizard_open:
            return
        self._wizard_open = True

        def _on_wizard_closed() -> None:
            self._wizard_open = False
            self._idle_hotkeys.reset()

        SetupWizard(
            self.root,
            self.settings,
            on_complete=self._on_wizard_complete,
            post_ui=self.post_ui,
            on_close=_on_wizard_closed,
        )

    def _on_wizard_complete(self, updated: HubSettings) -> None:
        self.settings = updated
        self.ctx.settings = updated
        self._save_settings()
        self.recorder_tab.sync_from_settings()
        self.formatter_tab.sync_from_settings()
        self.agent_tab.sync_from_settings()
        self.settings_tab.sync_from_settings()
        self.distill_tab.sync_from_settings()
        self._apply_theme()
        self._refresh_disk_info()
        self._append_log("[SETUP] Guided setup completed and saved.")

    # ------------------------------------------------------------------
    # Last-Chance Online / Anti-Cheat Safety Guard
    # ------------------------------------------------------------------

    def _check_online_safety(self, game_name: str | None = None) -> bool:
        """Pre-flight check before starting recording/replay. Returns True if safe to proceed."""
        if not self.settings.online_safety_guard_enabled:
            return True

        matches: list[SafetyMatch] = []
        if game_name:
            name_hit = check_game_name_safety(
                game_name,
                custom_blocklist=self.settings.online_safety_custom_blocklist,
                ignored_entries=self.settings.online_safety_ignored_entries,
            )
            if name_hit is not None:
                matches.append(name_hit)

        matches.extend(
            scan_for_protected_activity(
                custom_blocklist=self.settings.online_safety_custom_blocklist,
                ignored_entries=self.settings.online_safety_ignored_entries,
            )
        )
        if not matches:
            return True

        self._handle_safety_matches(matches, triggered_by_start=True)
        return False

    def _periodic_safety_check(self) -> None:
        if self._closing or not self._safety_monitor_enabled:
            return
        # AgentService runs its own EchoSightAgentSafetyGuard daemon thread; avoid duplicate 1 Hz OS scans
        if (
            self.settings.online_safety_guard_enabled
            and not self._safety_scan_in_flight
            and not self.agent.is_running
        ):
            self._safety_scan_in_flight = True
            blocklist = list(self.settings.online_safety_custom_blocklist)
            ignored = list(self.settings.online_safety_ignored_entries)

            def _scan_worker() -> None:
                try:
                    matches = scan_for_protected_activity(
                        custom_blocklist=blocklist,
                        ignored_entries=ignored,
                    )
                except Exception:
                    matches = []
                self.post_ui(lambda m=matches: self._on_safety_scan_complete(m))

            threading.Thread(target=_scan_worker, name="EchoSightSafetyScan", daemon=True).start()

        self.root.after(1000, self._periodic_safety_check)

    def _on_safety_scan_complete(self, matches: list[SafetyMatch]) -> None:
        self._safety_scan_in_flight = False
        if self._closing:
            return

        active_sigs = {m.signature for m in matches}
        # Clear acknowledgments for processes/windows that are no longer active
        self._acknowledged_safety_sigs.intersection_update(active_sigs)

        new_matches = [m for m in matches if m.signature not in self._acknowledged_safety_sigs]
        if new_matches:
            self._handle_safety_matches(new_matches, triggered_by_start=False)

    def _handle_safety_matches(self, matches: list[SafetyMatch], triggered_by_start: bool) -> None:
        was_active = self.recorder.is_recording or self.replayer.is_running or self.agent.is_running
        if self.recorder.is_recording:
            self.recorder.stop()
        if self.replayer.is_running:
            self.replayer.stop()
        if self.agent.is_running:
            self.agent.stop()
        # H-23: Also cancel Distill/Formatter workers on Safety Guard trip
        if hasattr(self, "distill_tab") and getattr(self.distill_tab, "_running", False):
            self.distill_tab.cancel()
        if hasattr(self, "formatter_tab") and getattr(self.formatter_tab, "_running", False):
            self.formatter_tab._cancel()
        if was_active:
            release_all_active_injectors(force_os_poll=True)

        details = "; ".join(m.detail for m in matches[:4])

        # Hands-off safety net: immediately auto-close EchoSight if an anti-cheat runtime launches
        if self.settings.online_safety_auto_exit_on_anticheat and has_anticheat_match(matches):
            if self.settings.audio_chimes_enabled:
                play_chime("kill")
            msg = f"[SAFETY GUARD] Active anti-cheat detected — auto-exiting EchoSight immediately: {details}"
            logger.warning("%s", msg)
            self._append_log(msg)
            self._on_close()
            return

        if self.settings.audio_chimes_enabled:
            play_chime("alert")

        action_note = (
            "Blocked session start"
            if triggered_by_start
            else ("Emergency-stopped active session" if was_active else "Detected while Hub open")
        )
        self._append_log(f"[SAFETY GUARD] {action_note}: {details}")
        self.telemetry.publish(
            TelemetrySnapshot(
                state="SAFETY GUARD",
                health="WARN",
                health_note="Online game guard",
            )
        )
        self._show_last_chance_dialog(matches, was_active=was_active)

    def _show_last_chance_dialog(self, matches: list[SafetyMatch], was_active: bool) -> None:
        if self._safety_alert_dialog is not None:
            try:
                if self._safety_alert_dialog.winfo_exists():
                    self._safety_alert_dialog.lift()
                    self._safety_alert_dialog.attributes("-topmost", True)
                    return
            except tk.TclError:
                pass

        t = self.theme
        dlg = ctk.CTkToplevel(self.root)
        self._safety_alert_dialog = dlg
        dlg.title("EchoSight — Last-Chance Anti-Cheat Safety Alert")
        dlg.geometry("560x340")
        dlg.resizable(False, False)
        dlg.configure(fg_color=t.bg_root)
        dlg.attributes("-topmost", True)
        dlg.transient(self.root)
        dlg.update_idletasks()
        apply_dark_title_bar(dlg.winfo_id())

        card = ctk.CTkFrame(
            dlg, fg_color=t.bg_card, corner_radius=12, border_width=2, border_color=t.danger
        )
        card.pack(fill="both", expand=True, padx=16, pady=16)

        ctk.CTkLabel(
            card,
            text="⚠  LAST-CHANCE ANTI-CHEAT SAFETY WARNING",
            font=ctk.CTkFont(size=15, weight="bold"),
            text_color=t.danger,
        ).pack(anchor="w", padx=16, pady=(14, 6))

        status_line = (
            "Active recording/replay was IMMEDIATELY HALTED and all held keys were released."
            if was_active
            else "All capture and input hooks are halted. Close EchoSight before entering an online game."
        )
        ctk.CTkLabel(
            card,
            text=status_line,
            wraplength=500,
            justify="left",
            text_color=t.text_primary,
            font=ctk.CTkFont(size=12, weight="bold"),
        ).pack(anchor="w", padx=16, pady=(0, 8))

        box = ctk.CTkFrame(card, fg_color=t.bg_well, corner_radius=8)
        box.pack(fill="both", expand=True, padx=16, pady=(0, 12))
        bullet_text = "\n".join(f"• {m.detail}" for m in matches[:6])
        ctk.CTkLabel(
            box,
            text=bullet_text,
            wraplength=480,
            justify="left",
            anchor="nw",
            font=ctk.CTkFont(family="Consolas", size=11),
            text_color=t.warn,
        ).pack(fill="both", expand=True, padx=12, pady=10)

        btn_row = ctk.CTkFrame(card, fg_color="transparent")
        btn_row.pack(fill="x", padx=16, pady=(0, 14))

        def _dismiss() -> None:
            for m in matches:
                self._acknowledged_safety_sigs.add(m.signature)
            self._safety_alert_dialog = None
            try:
                dlg.destroy()
            except tk.TclError:
                pass

        def _exit_now() -> None:
            self._safety_alert_dialog = None
            try:
                dlg.destroy()
            except tk.TclError:
                pass
            self._on_close()

        ctk.CTkButton(
            btn_row,
            text="Close EchoSight Now (Recommended)",
            fg_color=t.danger,
            hover_color="#dc2626",
            text_color="#ffffff",
            font=ctk.CTkFont(size=12, weight="bold"),
            height=38,
            command=_exit_now,
        ).pack(side="left", fill="x", expand=True, padx=(0, 8))

        ctk.CTkButton(
            btn_row,
            text="Stay Idle (Dismiss)",
            fg_color=t.bg_btn_secondary,
            hover_color=t.bg_btn_secondary_hover,
            height=38,
            width=155,
            command=_dismiss,
        ).pack(side="right")

        dlg.protocol("WM_DELETE_WINDOW", _dismiss)

    # ------------------------------------------------------------------
    # Polling, Telemetry, Hotkeys & Shutdown
    # ------------------------------------------------------------------

    def _poll_idle_hotkeys(self) -> None:
        if self._closing:
            return
        if not self.recorder.is_recording and not self.replayer.is_running and not self.agent.is_running:
            toggle_edge, kill_edge = self._idle_hotkeys.poll_idle()
            if (
                toggle_edge
                and self.settings.global_hotkeys_enabled
                and not self._wizard_open
                and not self.ctx.is_any_task_busy()[0]
                and self._safety_alert_dialog is None
            ):
                self._append_log("[HOTKEY] F9 detected — starting recording.")
                self.recorder_tab.start_recording()
                self._idle_hotkeys.reset()
            elif kill_edge:
                released = release_all_active_injectors(force_os_poll=False)
                if released:
                    self._append_log(f"[HOTKEY] F10 detected (idle) — released {released} active key(s).")
                else:
                    self._append_log("[HOTKEY] F10 detected (already idle).")
        self.root.after(60, self._poll_idle_hotkeys)

    def _poll_ui_queue(self) -> None:
        if self._closing:
            return
        log_batch: list[str] = []
        latest_snap: TelemetrySnapshot | None = None
        while True:
            try:
                kind, payload = self._ui_queue.get_nowait()
            except queue.Empty:
                break

            try:
                if kind == "log":
                    log_batch.append(str(payload))
                elif kind == "telemetry":
                    latest_snap = payload  # type: ignore[assignment]
                elif kind == "session_saved":
                    self.recorder_tab.refresh_sessions()
                    self._refresh_disk_info()
                    self._idle_hotkeys.reset()
                elif kind == "call" and callable(payload):
                    if log_batch:
                        self._append_logs(log_batch)
                        log_batch.clear()
                    payload()
            except tk.TclError:
                pass
            except Exception as exc:
                logger.exception("UI queue callback error: %s", exc)

        if log_batch:
            try:
                self._append_logs(log_batch)
            except tk.TclError:
                pass
        if latest_snap is not None:
            try:
                self._apply_telemetry(latest_snap)
            except tk.TclError:
                pass

        if not self._closing:
            self.root.after(50, self._poll_ui_queue)

    def _apply_telemetry(self, snap: TelemetrySnapshot) -> None:
        t = self.theme
        styles = {
            "IDLE": ("  ● IDLE  ", t.success_bg, t.success),
            "RECORDING": ("  ● RECORDING  ", t.danger_bg, t.danger),
            "STOPPING": ("  ● STOPPING  ", t.warn_bg, t.warn),
            "REPLAYING": ("  ● REPLAYING  ", t.accent_soft_bg, t.accent),
            "FORMATTING": ("  ● FORMATTING  ", t.warn_bg, t.warn),
            "DISTILLING": ("  ● DISTILLING  ", t.accent_soft_bg, t.accent),
            "AGENT_LIVE": ("  ● GEMPLAY ACTIVE  ", t.accent_soft_bg, t.accent),
        }
        text, bg, fg = styles.get(snap.state, (f"  ● {snap.state}  ", t.bg_btn_secondary, t.text_primary))
        self.status_pill.configure(text=text, fg_color=bg, text_color=fg)

        if snap.state == "AGENT_LIVE":
            self.gemplay_badge.configure(fg_color=t.accent_soft_bg, text_color=t.accent)
            self.agent_tab.update_telemetry(snap)
        else:
            self.gemplay_badge.configure(fg_color=t.bg_card, text_color=t.text_muted)
            self.recorder_tab.update_telemetry(snap)
            self.replay_tab.update_telemetry(snap)
            self.agent_tab.update_telemetry(snap)
        self.overlay.update_telemetry(snap)
        if snap.state == "IDLE":
            # Prevent F9 that just stopped replay or recording from re-triggering a new recording
            self._idle_hotkeys.reset()

    def _sync_all_tabs(self) -> None:
        """Propagate Settings changes to Recorder, Distill, Formatter, Agent, and Settings tabs (H-20/H-21)."""
        for tab in (
            getattr(self, "recorder_tab", None),
            getattr(self, "distill_tab", None),
            getattr(self, "formatter_tab", None),
            getattr(self, "agent_tab", None),
            getattr(self, "settings_tab", None),
        ):
            if tab is not None and hasattr(tab, "sync_from_settings"):
                try:
                    tab.sync_from_settings()
                except Exception:
                    pass

    def _refresh_disk_info(self) -> None:
        raw_path = Path(self.settings.raw_data_root)
        anchor = Path(raw_path.drive + "\\") if raw_path.drive else Path.home()
        usage = safe_disk_usage_gb(raw_path)
        if usage is not None:
            free_gb, total_gb = usage
            audio_name = str(self.settings.audio_device_name or "").strip()
            if len(audio_name) > 36:
                audio_name = audio_name[:35].rstrip() + "…"
            self.disk_label.configure(
                text=f"Storage ({anchor}): {free_gb:.1f} GB free / {total_gb:.1f} GB total  •  Audio: {audio_name}"
            )
            latest = self.telemetry.latest()
            if latest.state == "IDLE" and latest.health == "OK":
                self.overlay.update_telemetry(
                    TelemetrySnapshot(state="IDLE", health="OK", health_note="Ready", disk_free_gb=free_gb)
                )
        else:
            self.disk_label.configure(text=f"Storage root: {raw_path} (drive unavailable)")

    def _periodic_disk_refresh(self) -> None:
        if self._closing:
            return
        self._refresh_disk_info()
        self.root.after(10000, self._periodic_disk_refresh)

    def _post_log(self, msg: str) -> None:
        self._ui_queue.put(("log", msg))

    def _append_log(self, msg: str) -> None:
        self._append_logs([msg])

    def _append_logs(self, msgs: list[str]) -> None:
        if not msgs:
            return
        ts = dt.datetime.now().strftime("%H:%M:%S")
        block = "".join(f"[{ts}] {m}\n" for m in msgs)
        self.log_box.configure(state="normal")
        self.log_box.insert("end", block)
        try:
            line_count = int(self.log_box.index("end-1c").split(".")[0])
            if line_count > _MAX_LOG_LINES:
                excess = line_count - _MAX_LOG_LINES
                self.log_box.delete("1.0", f"{excess + 1}.0")
        except Exception:
            pass
        if not self._log_collapsed:
            self.log_box.see("end")
        self.log_box.configure(state="disabled")

    def _clear_log(self) -> None:
        self.log_box.configure(state="normal")
        self.log_box.delete("1.0", "end")
        self.log_box.configure(state="disabled")

    def _on_close(self) -> None:
        if self._closing:
            return
        self._closing = True
        self.formatter_tab.cancel()
        self.distill_tab.cancel()
        self.recorder_tab.shutdown()
        if self.recorder.is_recording:
            self.recorder.stop()
            self.recorder.join(timeout=4.0)
        if self.replayer.is_running:
            self.replayer.stop()
            self.replayer.join(timeout=4.0)
        if self.agent.is_running:
            self.agent.stop()
            self.agent.join(timeout=4.0)
        release_all_active_injectors()
        if self._safety_alert_dialog is not None:
            try:
                self._safety_alert_dialog.destroy()
            except Exception:
                pass
            self._safety_alert_dialog = None
        self.overlay.destroy()
        self.root.destroy()


def main() -> int:
    configure_file_logging()
    enable_dpi_awareness()
    root = ctk.CTk()
    EchoSightHubApp(root)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
