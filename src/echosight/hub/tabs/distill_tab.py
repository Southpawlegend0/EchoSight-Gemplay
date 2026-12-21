"""Tab 3: EchoSight -> Gemini Distillation Pipeline (Prepare / Submit / Collect)."""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox
from typing import Any

import customtkinter as ctk

from echosight.config import redact_url, validate_endpoint_url
from echosight.format_dataset import discover_sessions
from echosight.hub.tabs.base import HubContext
from echosight.hub.theme import ThemePalette
from echosight.services.telemetry import TelemetrySnapshot

_SUCCESS_JOB_STATES = frozenset({"JOB_STATE_SUCCEEDED", "JOB_STATE_PARTIALLY_SUCCEEDED"})
_FAILED_JOB_STATES = frozenset({"JOB_STATE_FAILED", "JOB_STATE_CANCELLED", "JOB_STATE_EXPIRED"})


def compute_batch_badge_state(
    state: dict[str, Any] | None,
    *,
    exported_rows: int = 0,
    retry_count: int = 0,
) -> tuple[str, str | None, str | None]:
    """Compute (label, fg_hex_or_None, text_hex_or_None) for the Distill batch status badge (F-04).

    Returning ``None`` for colors signals the caller to use default muted theme colors.
    """
    if not state:
        return ("Batch: Idle", None, None)

    jobs = state.get("jobs", []) if isinstance(state.get("jobs"), list) else []
    uncollected_local_ok = [
        j
        for j in jobs
        if j.get("backend") == "local"
        and not j.get("collected")
        and str(j.get("state") or "") in _SUCCESS_JOB_STATES
    ]
    uncollected_cloud = [j for j in jobs if j.get("backend") != "local" and not j.get("collected")]
    last_state = str(state.get("last_state") or "")
    latest_job = jobs[-1] if jobs and isinstance(jobs[-1], dict) else None
    latest_job_state = str(latest_job.get("state") or "") if latest_job else ""

    if uncollected_local_ok:
        return ("LOCAL DONE — READY TO COLLECT", "#0f3d2e", "#34d399")
    if uncollected_cloud:
        if last_state in _SUCCESS_JOB_STATES:
            return ("CLOUD BATCH READY TO COLLECT", "#0f3d2e", "#34d399")
        if last_state in _FAILED_JOB_STATES:
            return (f"CLOUD {last_state}", "#4c1515", "#f87171")
        return ("CLOUD PENDING (CLICK COLLECT / POLL)", "#4a280a", "#fbbf24")
    if latest_job is not None and latest_job_state in _FAILED_JOB_STATES:
        if latest_job.get("backend") == "local":
            return ("LOCAL BATCH FAILED — CHECK LOG / RETRY", "#4c1515", "#f87171")
        return (f"CLOUD {latest_job_state}", "#4c1515", "#f87171")
    if exported_rows > 0 and retry_count > 0:
        return (f"PARTIAL — {exported_rows} ROWS ({retry_count} RETRY)", "#4a280a", "#fbbf24")
    if exported_rows > 0:
        return (f"BATCH DONE — {exported_rows} ROWS COLLECTED", "#0f3d2e", "#34d399")
    if last_state in _FAILED_JOB_STATES:
        return (f"BATCH {last_state}", "#4c1515", "#f87171")
    return ("Batch: Idle", None, None)


class DistillTab(ctk.CTkFrame):
    """GUI frontend for the EchoSight distillation pipeline (Prepare / Local / Cloud Batch / Collect)."""

    def __init__(self, master: ctk.CTkBaseClass, ctx: HubContext) -> None:
        super().__init__(master, fg_color="transparent")
        self.ctx = ctx
        self._running = False
        self._cancel_event = threading.Event()
        self._discovered_sessions: dict[str, Path] = {}

        s = ctx.settings
        self.session_pick_var = tk.StringVar(value="")
        self.session_dir_var = tk.StringVar(value="")
        self.work_dir_var = tk.StringVar(value=str(Path(s.formatted_data_root) / "distill"))
        self.model_var = tk.StringVar(value=s.distill_model or "gemini-3.8-flash")
        _mode_map = {"local": "Local", "cloud": "Cloud", "both": "Both"}
        self.backend_var = tk.StringVar(value=_mode_map.get(s.distill_backend_mode, "Local"))
        self.local_url_var = tk.StringVar(value=s.local_endpoint_url or "http://127.0.0.1:8080/v1")
        self.local_model_var = tk.StringVar(value=s.local_model_name or "gemma-4-12b-unified")
        self.local_batch_size_var = tk.StringVar(value="2")
        self.video_fps_var = tk.StringVar(value="5.0")
        self.max_targets_var = tk.StringVar(value="36")
        self.idle_skip_var = tk.StringVar(value="0.95")
        self.max_chunks_var = tk.StringVar(value="2")  # Pilot default
        self.max_idle_ratio_var = tk.StringVar(value="0.08")
        self.api_key_var = tk.StringVar(value=s.gemini_api_key)
        self._show_key_var = tk.BooleanVar(value=False)
        self.local_api_key_var = tk.StringVar(value=s.distill_local_api_key)
        self._show_local_key_var = tk.BooleanVar(value=False)

        self.poll_var = tk.BooleanVar(value=False)  # Safer default: submit, close Hub, collect later
        self.auto_collect_local_var = tk.BooleanVar(value=bool(s.distill_local_auto_collect))
        self.downscale_var = tk.BooleanVar(value=True)
        self.cleanup_var = tk.BooleanVar(value=False)
        self.retry_only_var = tk.BooleanVar(value=False)
        self.hopper_root_var = tk.StringVar(value=s.local_hopper_root or "")
        self.hopper_batch_size_var = tk.StringVar(
            value=str(max(0, int(getattr(s, "local_hopper_batch_size", 10) if getattr(s, "local_hopper_batch_size", 10) is not None else 10)))
        )
        self.hopper_stop_at_var = tk.StringVar(value=str(getattr(s, "local_hopper_stop_at", "") or ""))

        self._build_ui()
        self._apply_backend_mode_ui()
        self._refresh_env_pills()
        self._scan_sessions()
        self._refresh_work_status()
        self._refresh_hopper_status()

    def _build_ui(self) -> None:
        t = self.ctx.theme

        # Pinned Workflow Action Bar (always visible without scrolling — G1)
        self.act_card = ctk.CTkFrame(
            self, corner_radius=10, fg_color=t.bg_card, border_width=1, border_color=t.border_card
        )
        self.act_card.pack(fill="x", pady=(0, 8))
        apad = ctk.CTkFrame(self.act_card, fg_color="transparent")
        apad.pack(fill="x", padx=14, pady=10)

        self.btn_bar = ctk.CTkFrame(
            apad, fg_color=t.bg_well, corner_radius=8, border_width=1, border_color=t.border_subtle
        )
        self.btn_bar.pack(fill="x", pady=(0, 8))

        self.btn_prepare = ctk.CTkButton(
            self.btn_bar,
            text="1. Prepare Chunks",
            fg_color=t.accent,
            hover_color=t.accent_hover,
            text_color=t.accent_text,
            height=34,
            width=136,
            font=ctk.CTkFont(size=12, weight="bold"),
            command=self._start_prepare,
        )
        self.btn_prepare.pack(side="left", padx=(8, 6), pady=8)

        # Large prominent mode indicator right beside the Submit buttons
        self.mode_indicator_lbl = ctk.CTkLabel(
            self.btn_bar,
            text="  LOCAL ONLY  ",
            fg_color="#0f3d2e",
            text_color="#34d399",
            corner_radius=8,
            height=34,
            font=ctk.CTkFont(family="Consolas", size=12, weight="bold"),
            padx=10,
        )
        self.mode_indicator_lbl.pack(side="left", padx=(0, 6), pady=8)

        self.btn_run_local = ctk.CTkButton(
            self.btn_bar,
            text="2. Run Local",
            fg_color=t.bg_btn_secondary,
            hover_color=t.bg_btn_secondary_hover,
            border_width=1,
            border_color=t.border_card,
            height=34,
            width=108,
            font=ctk.CTkFont(size=12, weight="bold"),
            command=self._start_run_local,
        )
        self.btn_run_local.pack(side="left", padx=(0, 6), pady=8)

        self.btn_submit = ctk.CTkButton(
            self.btn_bar,
            text="2. Submit API Batch",
            fg_color=t.bg_btn_secondary,
            hover_color=t.bg_btn_secondary_hover,
            border_width=1,
            border_color=t.border_card,
            height=34,
            width=142,
            font=ctk.CTkFont(size=12, weight="bold"),
            command=self._start_submit,
        )
        self.btn_submit.pack(side="left", padx=(0, 6), pady=8)

        self.btn_collect = ctk.CTkButton(
            self.btn_bar,
            text="3. Collect",
            fg_color=t.bg_btn_secondary,
            hover_color=t.bg_btn_secondary_hover,
            border_width=1,
            border_color=t.border_card,
            height=34,
            width=96,
            font=ctk.CTkFont(size=12, weight="bold"),
            command=self._start_collect,
        )
        self.btn_collect.pack(side="left", padx=(0, 6), pady=8)

        self.btn_cancel = ctk.CTkButton(
            self.btn_bar,
            text="Cancel",
            width=66,
            height=34,
            fg_color=t.danger_bg,
            state="disabled",
            command=self.cancel,
        )
        self.btn_cancel.pack(side="left", padx=(0, 6), pady=8)

        self.btn_open_work = ctk.CTkButton(
            self.btn_bar,
            text="Work Folder",
            width=96,
            height=34,
            fg_color=t.bg_btn_secondary,
            hover_color=t.bg_btn_secondary_hover,
            command=self._open_work_dir,
        )
        self.btn_open_work.pack(side="right", padx=(0, 8), pady=8)

        self.btn_send_hopper = ctk.CTkButton(
            self.btn_bar,
            text="Send to Local Hopper",
            width=144,
            height=34,
            fg_color="#0f3d2e",
            hover_color="#14533e",
            text_color="#34d399",
            border_width=1,
            border_color="#1f6f54",
            font=ctk.CTkFont(size=12, weight="bold"),
            command=self._start_send_to_hopper,
        )
        self.btn_send_hopper.pack(side="right", padx=(0, 6), pady=8)

        self.btn_send_fmt = ctk.CTkButton(
            self.btn_bar,
            text="Formatter →",
            width=102,
            height=34,
            fg_color=t.bg_btn_secondary,
            hover_color=t.bg_btn_secondary_hover,
            font=ctk.CTkFont(size=12, weight="bold"),
            command=self._send_to_formatter,
        )
        self.btn_send_fmt.pack(side="right", padx=(0, 6), pady=8)

        self.progress_bar = ctk.CTkProgressBar(apad, height=7, progress_color=t.accent)
        self.progress_bar.pack(fill="x", pady=(0, 4))
        self.progress_bar.set(0.0)

        status_row = ctk.CTkFrame(apad, fg_color="transparent")
        status_row.pack(fill="x")
        self.status_lbl = ctk.CTkLabel(status_row, text="Ready", text_color=t.text_muted, font=ctk.CTkFont(size=11))
        self.status_lbl.pack(side="left")
        self.batch_status_badge = ctk.CTkLabel(
            status_row,
            text=" Batch: Idle ",
            fg_color=t.bg_well,
            text_color=t.text_muted,
            corner_radius=6,
            font=ctk.CTkFont(family="Consolas", size=11, weight="bold"),
            padx=8,
            pady=2,
        )
        self.batch_status_badge.pack(side="right")

        self.scroll = ctk.CTkScrollableFrame(self, fg_color="transparent", corner_radius=0)
        self.scroll.pack(fill="both", expand=True)

        # Card 1: Environment Readiness & Paths
        self.src_card = ctk.CTkFrame(
            self.scroll, corner_radius=10, fg_color=t.bg_card, border_width=1, border_color=t.border_card
        )
        self.src_card.pack(fill="x", pady=(0, 8))
        spad = ctk.CTkFrame(self.src_card, fg_color="transparent")
        spad.pack(fill="x", padx=14, pady=8)

        hdr = ctk.CTkFrame(spad, fg_color="transparent")
        hdr.pack(fill="x", pady=(0, 2))
        ctk.CTkLabel(
            hdr,
            text="Teacher Distillation (Gemini Batch / Local OpenAI → Gemma 4 12B SFT)",
            font=ctk.CTkFont(size=15, weight="bold"),
        ).pack(side="left")
        self.btn_refresh_env = ctk.CTkButton(
            hdr,
            text="↻ Refresh",
            width=86,
            height=26,
            fg_color=t.bg_btn_secondary,
            hover_color=t.bg_btn_secondary_hover,
            command=self._refresh_all,
        )
        self.btn_refresh_env.pack(side="right")

        self.subtitle_lbl = ctk.CTkLabel(
            spad,
            text="Optional teacher annotation: mux 60s 1080p chunks, run Gemini Batch API or Local OpenAI-compatible teacher (27-tag taxonomy), then hand off to Tab 4.",
            text_color=t.text_muted,
            font=ctk.CTkFont(size=11),
        )
        self.subtitle_lbl.pack(anchor="w", pady=(0, 6))

        # Status pills + Teacher Backend selector row
        pill_row = ctk.CTkFrame(spad, fg_color="transparent")
        pill_row.pack(fill="x", pady=(0, 6))
        self.pill_ffmpeg = self._make_pill(pill_row, "ffmpeg")
        self.pill_genai = self._make_pill(pill_row, "google-genai")
        self.pill_pydantic = self._make_pill(pill_row, "pydantic")
        self.pill_key = self._make_pill(pill_row, "API Key")

        self.backend_seg = ctk.CTkSegmentedButton(
            pill_row,
            values=["Local", "Cloud", "Both"],
            variable=self.backend_var,
            command=self._on_backend_changed,
            selected_color=t.tab_selected,
            selected_hover_color=t.accent_hover,
            text_color=t.text_primary,
        )
        self.backend_seg.pack(side="right")
        ctk.CTkLabel(pill_row, text="Teacher Mode:", text_color=t.text_muted, font=ctk.CTkFont(size=11)).pack(
            side="right", padx=(0, 6)
        )

        # Quick session dropdown from Raw Root
        r0 = ctk.CTkFrame(spad, fg_color="transparent")
        r0.pack(fill="x", pady=(0, 6))
        ctk.CTkLabel(r0, text="Recorded Session:", width=130, anchor="w").pack(side="left")
        self.session_menu = ctk.CTkOptionMenu(
            r0,
            variable=self.session_pick_var,
            values=["(click Scan Raw)"],
            command=self._on_session_picked,
            dynamic_resizing=False,
        )
        self.session_menu.pack(side="left", fill="x", expand=True, padx=(0, 8))
        self.btn_scan = ctk.CTkButton(
            r0,
            text="Scan Raw",
            width=88,
            fg_color=t.bg_btn_secondary,
            hover_color=t.bg_btn_secondary_hover,
            command=self._scan_sessions,
        )
        self.btn_scan.pack(side="right")

        r1 = ctk.CTkFrame(spad, fg_color="transparent")
        r1.pack(fill="x", pady=(0, 6))
        ctk.CTkLabel(r1, text="Session Folder:", width=130, anchor="w").pack(side="left")
        ctk.CTkEntry(r1, textvariable=self.session_dir_var).pack(side="left", fill="x", expand=True, padx=(0, 8))
        self.btn_browse_session = ctk.CTkButton(
            r1,
            text="Browse",
            width=88,
            fg_color=t.bg_btn_secondary,
            hover_color=t.bg_btn_secondary_hover,
            command=self._browse_session,
        )
        self.btn_browse_session.pack(side="right")

        r2 = ctk.CTkFrame(spad, fg_color="transparent")
        r2.pack(fill="x")
        ctk.CTkLabel(r2, text="Work Directory:", width=130, anchor="w").pack(side="left")
        ctk.CTkEntry(r2, textvariable=self.work_dir_var).pack(side="left", fill="x", expand=True, padx=(0, 8))
        self.btn_browse_work = ctk.CTkButton(
            r2,
            text="Browse",
            width=88,
            fg_color=t.bg_btn_secondary,
            hover_color=t.bg_btn_secondary_hover,
            command=self._browse_work,
        )
        self.btn_browse_work.pack(side="right")

        # Card 2: Settings & Options
        self.cfg_card = ctk.CTkFrame(
            self.scroll, corner_radius=10, fg_color=t.bg_card, border_width=1, border_color=t.border_card
        )
        self.cfg_card.pack(fill="x", pady=(0, 8))
        cpad = ctk.CTkFrame(self.cfg_card, fg_color="transparent")
        cpad.pack(fill="x", padx=14, pady=8)

        ctk.CTkLabel(cpad, text="Pipeline Settings", font=ctk.CTkFont(size=14, weight="bold")).pack(
            anchor="w", pady=(0, 5)
        )

        g_loc = ctk.CTkFrame(cpad, fg_color="transparent")
        g_loc.pack(fill="x", pady=(0, 5))
        ctk.CTkLabel(g_loc, text="Local URL:", width=82, anchor="w").pack(side="left")
        self.local_url_entry = ctk.CTkEntry(
            g_loc,
            textvariable=self.local_url_var,
            placeholder_text="http://127.0.0.1:8080/v1",
        )
        self.local_url_entry.pack(side="left", fill="x", expand=True, padx=(0, 8))
        ctk.CTkLabel(g_loc, text="Local Model:").pack(side="left", padx=(0, 4))
        self.local_model_entry = ctk.CTkEntry(
            g_loc,
            textvariable=self.local_model_var,
            width=170,
            placeholder_text="gemma-4-12b-unified",
        )
        self.local_model_entry.pack(side="left", padx=(0, 8))
        ctk.CTkLabel(g_loc, text="Batch:").pack(side="left", padx=(0, 4))
        self.local_batch_entry = ctk.CTkEntry(g_loc, textvariable=self.local_batch_size_var, width=40)
        self.local_batch_entry.pack(side="left")

        g3 = ctk.CTkFrame(cpad, fg_color="transparent")
        g3.pack(fill="x", pady=(0, 5))
        ctk.CTkLabel(g3, text="Local Token:", width=82, anchor="w").pack(side="left")
        self.local_key_entry = ctk.CTkEntry(
            g3,
            textvariable=self.local_api_key_var,
            show="•",
            placeholder_text="Optional — blank uses Setup/GemPlay Local Key or ECHOSIGHT_LOCAL_API_KEY (DPAPI if saved)",
        )
        self.local_key_entry.pack(side="left", fill="x", expand=True, padx=(0, 6))
        self.chk_show_local_key = ctk.CTkCheckBox(
            g3,
            text="Show",
            variable=self._show_local_key_var,
            width=56,
            command=self._toggle_local_key_visibility,
        )
        self.chk_show_local_key.pack(side="left", padx=(0, 6))
        self.btn_save_local_key = ctk.CTkButton(
            g3,
            text="Save Local Key",
            width=112,
            fg_color=t.bg_btn_secondary,
            hover_color=t.bg_btn_secondary_hover,
            command=self._save_local_api_key,
        )
        self.btn_save_local_key.pack(side="right")

        g1 = ctk.CTkFrame(cpad, fg_color="transparent")
        g1.pack(fill="x", pady=(0, 5))
        ctk.CTkLabel(g1, text="Cloud Model:", width=82, anchor="w").pack(side="left")
        self.model_entry = ctk.CTkEntry(g1, textvariable=self.model_var, width=136)
        self.model_entry.pack(side="left", padx=(0, 8))
        ctk.CTkLabel(g1, text="Video FPS:").pack(side="left", padx=(0, 4))
        self.fps_seg = ctk.CTkSegmentedButton(
            g1,
            values=["1.0", "5.0"],
            variable=self.video_fps_var,
            width=80,
            selected_color=t.tab_selected,
            selected_hover_color=t.accent_hover,
            text_color=t.text_primary,
        )
        self.fps_seg.pack(side="left", padx=(0, 8))
        ctk.CTkLabel(g1, text="Targets:").pack(side="left", padx=(0, 4))
        ctk.CTkEntry(g1, textvariable=self.max_targets_var, width=44).pack(side="left", padx=(0, 8))
        ctk.CTkLabel(g1, text="Idle Skip >:").pack(side="left", padx=(0, 4))
        ctk.CTkEntry(g1, textvariable=self.idle_skip_var, width=44).pack(side="left", padx=(0, 8))
        ctk.CTkLabel(g1, text="Max Chunks:").pack(side="left", padx=(0, 4))
        ctk.CTkEntry(g1, textvariable=self.max_chunks_var, width=44, placeholder_text="all").pack(
            side="left", padx=(0, 8)
        )
        ctk.CTkLabel(g1, text="Idle Mix:").pack(side="left", padx=(0, 4))
        ctk.CTkEntry(g1, textvariable=self.max_idle_ratio_var, width=44).pack(side="left")

        g2 = ctk.CTkFrame(cpad, fg_color="transparent")
        g2.pack(fill="x", pady=(0, 6))
        ctk.CTkLabel(g2, text="Gemini Key:", width=82, anchor="w").pack(side="left")
        self.api_key_entry = ctk.CTkEntry(
            g2,
            textvariable=self.api_key_var,
            show="•",
            placeholder_text="Cloud only — blank uses GEMINI_API_KEY env var (DPAPI-encrypted if saved)",
        )
        self.api_key_entry.pack(side="left", fill="x", expand=True, padx=(0, 6))
        self.chk_show_key = ctk.CTkCheckBox(
            g2,
            text="Show",
            variable=self._show_key_var,
            width=56,
            command=self._toggle_key_visibility,
        )
        self.chk_show_key.pack(side="left", padx=(0, 6))
        self.btn_save_key = ctk.CTkButton(
            g2,
            text="Save Cloud Key",
            width=112,
            fg_color=t.bg_btn_secondary,
            hover_color=t.bg_btn_secondary_hover,
            command=self._save_api_key,
        )
        self.btn_save_key.pack(side="right")

        sw = ctk.CTkFrame(cpad, fg_color="transparent")
        sw.pack(fill="x")
        self.sw_auto_collect = ctk.CTkSwitch(
            sw,
            text="Auto-collect local",
            variable=self.auto_collect_local_var,
            command=self._on_auto_collect_toggled,
        )
        self.sw_auto_collect.pack(side="left", padx=(0, 14))
        self.sw_poll = ctk.CTkSwitch(sw, text="Poll cloud until done", variable=self.poll_var)
        self.sw_poll.pack(side="left", padx=(0, 14))
        self.sw_downscale = ctk.CTkSwitch(sw, text="Downscale 720p", variable=self.downscale_var)
        self.sw_downscale.pack(side="left", padx=(0, 14))
        self.sw_cleanup = ctk.CTkSwitch(sw, text="Cleanup cloud files", variable=self.cleanup_var)
        self.sw_cleanup.pack(side="left", padx=(0, 14))
        self.sw_retry = ctk.CTkSwitch(sw, text="Retry failed only", variable=self.retry_only_var)
        self.sw_retry.pack(side="left")

        # Card 3: Chunk & Output Inspector
        self.info_card = ctk.CTkFrame(
            self.scroll, corner_radius=10, fg_color=t.bg_card, border_width=1, border_color=t.border_card
        )
        self.info_card.pack(fill="both", expand=True)
        ipad = ctk.CTkFrame(self.info_card, fg_color="transparent")
        ipad.pack(fill="both", expand=True, padx=16, pady=12)

        ihdr = ctk.CTkFrame(ipad, fg_color="transparent")
        ihdr.pack(fill="x", pady=(0, 6))
        ctk.CTkLabel(ihdr, text="Work Directory Inspector", font=ctk.CTkFont(size=13, weight="bold")).pack(side="left")
        self.btn_open_frames = ctk.CTkButton(
            ihdr,
            text="Open frames_720p",
            width=128,
            height=24,
            font=ctk.CTkFont(size=11),
            fg_color=t.bg_btn_secondary,
            hover_color=t.bg_btn_secondary_hover,
            command=lambda: self._open_subdir("frames_720p"),
        )
        self.btn_open_frames.pack(side="right", padx=(6, 0))
        self.summary_badge = ctk.CTkLabel(
            ihdr,
            text="No manifest yet",
            text_color=t.text_muted,
            font=ctk.CTkFont(family="Consolas", size=11),
        )
        self.summary_badge.pack(side="right", padx=(0, 8))

        self.inspector_box = ctk.CTkTextbox(
            ipad,
            height=155,
            fg_color=t.bg_well,
            font=ctk.CTkFont(family="Consolas", size=11),
        )
        self.inspector_box.pack(fill="both", expand=True)
        self.inspector_box.configure(state="disabled")

        # Card 4: Optional Local Teacher Hopper & Batch Manager (general-purpose, user-configurable)
        self.hopper_card = ctk.CTkFrame(
            self.scroll, corner_radius=10, fg_color=t.bg_card, border_width=1, border_color=t.border_card
        )
        self.hopper_card.pack(fill="x", pady=(10, 0))
        hpad = ctk.CTkFrame(self.hopper_card, fg_color="transparent")
        hpad.pack(fill="x", padx=14, pady=10)

        h_top = ctk.CTkFrame(hpad, fg_color="transparent")
        h_top.pack(fill="x", pady=(0, 6))
        ctk.CTkLabel(
            h_top,
            text="Local Teacher Hopper & Batch Manager (Optional)",
            font=ctk.CTkFont(size=13, weight="bold"),
        ).pack(side="left")
        self.hopper_status_lbl = ctk.CTkLabel(
            h_top,
            text="Not configured (set Hopper Folder to enable)",
            text_color=t.text_muted,
            font=ctk.CTkFont(family="Consolas", size=11),
        )
        self.hopper_status_lbl.pack(side="right")

        h_row1 = ctk.CTkFrame(hpad, fg_color="transparent")
        h_row1.pack(fill="x", pady=(0, 6))
        ctk.CTkLabel(h_row1, text="Hopper Root:", width=88, anchor="w", font=ctk.CTkFont(size=12)).pack(side="left")
        self.hopper_root_entry = ctk.CTkEntry(
            h_row1, textvariable=self.hopper_root_var, placeholder_text="e.g. C:\\EchoSight (any local teacher folder)"
        )
        self.hopper_root_entry.pack(side="left", fill="x", expand=True, padx=(0, 6))
        self.btn_browse_hopper = ctk.CTkButton(
            h_row1,
            text="Browse",
            width=72,
            height=28,
            fg_color=t.bg_btn_secondary,
            hover_color=t.bg_btn_secondary_hover,
            command=self._browse_hopper_root,
        )
        self.btn_browse_hopper.pack(side="left")

        h_row2 = ctk.CTkFrame(hpad, fg_color="transparent")
        h_row2.pack(fill="x")
        ctk.CTkLabel(h_row2, text="Batch Size:", width=76, anchor="w", font=ctk.CTkFont(size=12)).pack(side="left")
        self.hopper_batch_entry = ctk.CTkEntry(h_row2, textvariable=self.hopper_batch_size_var, width=56)
        self.hopper_batch_entry.pack(side="left", padx=(0, 12))
        ctk.CTkLabel(h_row2, text="Stop Window (HH:MM):", anchor="w", font=ctk.CTkFont(size=12)).pack(
            side="left", padx=(0, 6)
        )
        self.hopper_stop_entry = ctk.CTkEntry(
            h_row2, textvariable=self.hopper_stop_at_var, width=68, placeholder_text="06:30"
        )
        self.hopper_stop_entry.pack(side="left", padx=(0, 12))

        self.btn_save_hopper = ctk.CTkButton(
            h_row2,
            text="Save Prefs",
            width=84,
            height=28,
            fg_color=t.bg_btn_secondary,
            hover_color=t.bg_btn_secondary_hover,
            command=self._save_hopper_prefs,
        )
        self.btn_save_hopper.pack(side="left", padx=(0, 6))
        self.btn_refresh_hopper = ctk.CTkButton(
            h_row2,
            text="Refresh",
            width=72,
            height=28,
            fg_color=t.bg_btn_secondary,
            hover_color=t.bg_btn_secondary_hover,
            command=self._refresh_hopper_status,
        )
        self.btn_refresh_hopper.pack(side="left", padx=(0, 6))
        self.btn_open_grad = ctk.CTkButton(
            h_row2,
            text="Graduated Clips",
            width=114,
            height=28,
            fg_color=t.bg_btn_secondary,
            hover_color=t.bg_btn_secondary_hover,
            command=self._open_graduated_file,
        )
        self.btn_open_grad.pack(side="left", padx=(0, 6))
        self.btn_reset_batch = ctk.CTkButton(
            h_row2,
            text="Unlock Batch",
            width=98,
            height=28,
            fg_color=t.bg_btn_secondary,
            hover_color=t.bg_btn_secondary_hover,
            command=self._reset_hopper_batch,
        )
        self.btn_reset_batch.pack(side="left")

    def _make_pill(self, parent: ctk.CTkBaseClass, label: str) -> ctk.CTkLabel:
        t = self.ctx.theme
        lbl = ctk.CTkLabel(
            parent,
            text=f" {label}: ? ",
            fg_color=t.bg_well,
            text_color=t.text_muted,
            corner_radius=6,
            font=ctk.CTkFont(family="Consolas", size=11, weight="bold"),
            padx=8,
            pady=3,
        )
        lbl.pack(side="left", padx=(0, 8))
        return lbl

    # ------------------------------------------------------------------
    # Theme & Settings Sync
    # ------------------------------------------------------------------

    def apply_theme(self, t: ThemePalette) -> None:
        self.src_card.configure(fg_color=t.bg_card, border_color=t.border_card)
        self.cfg_card.configure(fg_color=t.bg_card, border_color=t.border_card)
        self.act_card.configure(fg_color=t.bg_card, border_color=t.border_card)
        self.info_card.configure(fg_color=t.bg_card, border_color=t.border_card)
        self.hopper_card.configure(fg_color=t.bg_card, border_color=t.border_card)
        self.hopper_status_lbl.configure(text_color=t.text_muted)
        self.btn_bar.configure(fg_color=t.bg_well, border_color=t.border_subtle)
        self.subtitle_lbl.configure(text_color=t.text_muted)
        self.status_lbl.configure(text_color=t.text_muted)
        self.summary_badge.configure(text_color=t.text_muted)
        self.progress_bar.configure(progress_color=t.accent)
        self.inspector_box.configure(fg_color=t.bg_well)
        self.btn_prepare.configure(fg_color=t.accent, hover_color=t.accent_hover, text_color=t.accent_text)
        self.btn_submit.configure(
            fg_color=t.bg_btn_secondary, hover_color=t.bg_btn_secondary_hover, border_color=t.border_card
        )
        self.btn_run_local.configure(
            fg_color=t.bg_btn_secondary, hover_color=t.bg_btn_secondary_hover, border_color=t.border_card
        )
        self.btn_collect.configure(
            fg_color=t.bg_btn_secondary, hover_color=t.bg_btn_secondary_hover, border_color=t.border_card
        )
        self.btn_cancel.configure(fg_color=t.danger_bg)
        self.fps_seg.configure(selected_color=t.accent, selected_hover_color=t.accent_hover, text_color=t.text_primary)
        self.backend_seg.configure(selected_color=t.tab_selected, selected_hover_color=t.accent_hover, text_color=t.text_primary)
        for btn in (
            self.btn_refresh_env,
            self.btn_scan,
            self.btn_browse_session,
            self.btn_browse_work,
            self.btn_save_key,
            self.btn_save_local_key,
            self.btn_open_work,
            self.btn_send_fmt,
            self.btn_open_frames,
            self.btn_browse_hopper,
            self.btn_save_hopper,
            self.btn_refresh_hopper,
            self.btn_open_grad,
            self.btn_reset_batch,
        ):
            btn.configure(fg_color=t.bg_btn_secondary, hover_color=t.bg_btn_secondary_hover)
        self._apply_backend_mode_ui()
        self._refresh_env_pills()

    def sync_from_settings(self) -> None:
        _mode_map = {"local": "Local", "cloud": "Cloud", "both": "Both"}
        self.backend_var.set(_mode_map.get(self.ctx.settings.distill_backend_mode, "Local"))
        self.model_var.set(self.ctx.settings.distill_model or "gemini-3.8-flash")
        if self.ctx.settings.local_endpoint_url:
            self.local_url_var.set(self.ctx.settings.local_endpoint_url)
        if self.ctx.settings.local_model_name:
            self.local_model_var.set(self.ctx.settings.local_model_name)
        if self.ctx.settings.gemini_api_key and not self.api_key_var.get():
            self.api_key_var.set(self.ctx.settings.gemini_api_key)
        if self.ctx.settings.distill_local_api_key and not self.local_api_key_var.get():
            self.local_api_key_var.set(self.ctx.settings.distill_local_api_key)
        self.auto_collect_local_var.set(bool(self.ctx.settings.distill_local_auto_collect))
        self.hopper_root_var.set(self.ctx.settings.local_hopper_root or "")
        self.hopper_batch_size_var.set(str(self.ctx.settings.local_hopper_batch_size))
        self.hopper_stop_at_var.set(self.ctx.settings.local_hopper_stop_at or "")
        self._apply_backend_mode_ui()
        self._refresh_env_pills()
        self._refresh_hopper_status()

    def _current_mode(self) -> str:
        val = self.backend_var.get().strip().lower()
        return val if val in ("local", "cloud", "both") else "local"

    def _on_backend_changed(self, value: str) -> None:
        mode = value.strip().lower()
        if mode not in ("local", "cloud", "both"):
            mode = "local"
        self.ctx.settings.distill_backend_mode = mode
        self.ctx.save_settings()
        self._apply_backend_mode_ui()
        self._refresh_env_pills()

    def _on_auto_collect_toggled(self) -> None:
        self.ctx.settings.distill_local_auto_collect = bool(self.auto_collect_local_var.get())
        self.ctx.save_settings()

    def _apply_backend_mode_ui(self) -> None:
        """Strictly enable/disable Local vs Cloud controls and update the large mode indicator."""
        mode = self._current_mode()
        allow_local = mode in ("local", "both")
        allow_cloud = mode in ("cloud", "both")

        if mode == "local":
            self.mode_indicator_lbl.configure(
                text="  LOCAL ONLY  ",
                fg_color="#0f3d2e",
                text_color="#34d399",
            )
        elif mode == "cloud":
            self.mode_indicator_lbl.configure(
                text="  CLOUD API  ",
                fg_color="#4a280a",
                text_color="#fbbf24",
            )
        else:
            self.mode_indicator_lbl.configure(
                text=" LOCAL + CLOUD ",
                fg_color="#103652",
                text_color="#38bdf8",
            )

        cloud_state = "normal" if (allow_cloud and not self._running) else "disabled"
        local_state = "normal" if (allow_local and not self._running) else "disabled"
        ctrl_state = "normal" if not self._running else "disabled"

        self.btn_submit.configure(state=cloud_state)
        self.btn_run_local.configure(state=local_state)
        self.backend_seg.configure(state=ctrl_state)

        for w in (self.model_entry, self.fps_seg, self.api_key_entry, self.chk_show_key, self.btn_save_key, self.sw_poll, self.sw_cleanup):
            w.configure(state=cloud_state)
        for w in (self.local_url_entry, self.local_model_entry, self.local_batch_entry, self.local_key_entry, self.chk_show_local_key, self.btn_save_local_key, self.sw_auto_collect):
            w.configure(state=local_state)
        for w in (self.sw_downscale, self.sw_retry):
            w.configure(state=ctrl_state)

    # ------------------------------------------------------------------
    # Discovery & Status Refresh
    # ------------------------------------------------------------------

    def _refresh_all(self) -> None:
        self._refresh_env_pills()
        self._scan_sessions()
        self._refresh_work_status()
        self._refresh_hopper_status()

    def _browse_hopper_root(self) -> None:
        picked = filedialog.askdirectory(title="Select Local Teacher Hopper Root Folder")
        if not picked:
            return
        self.hopper_root_var.set(picked)
        self.ctx.settings.local_hopper_root = picked
        self.ctx.save_settings()
        self._refresh_hopper_status()

    def _save_hopper_prefs(self) -> None:
        root_str = self.hopper_root_var.get().strip()
        raw_bs = self.hopper_batch_size_var.get().strip()
        try:
            batch_sz = int(raw_bs) if raw_bs else 10
            if not (0 <= batch_sz <= 500):
                raise ValueError("Batch Size must be between 0 (all) and 500.")
        except ValueError as exc:
            messagebox.showerror("Invalid Batch Size", str(exc))
            return
        stop_at = self.hopper_stop_at_var.get().strip()
        if stop_at:
            parts = stop_at.split(":")
            if (
                len(parts) != 2
                or not all(p.isdigit() for p in parts)
                or not (0 <= int(parts[0]) <= 23 and 0 <= int(parts[1]) <= 59)
            ):
                messagebox.showerror("Invalid Stop Window", "Use 24-hour HH:MM format (00:00–23:59) or leave blank.")
                return
        self.ctx.settings.local_hopper_root = root_str
        self.ctx.settings.local_hopper_batch_size = batch_sz
        self.ctx.settings.local_hopper_stop_at = stop_at
        self.ctx.save_settings()
        if root_str:
            from echosight.local_ingest import save_hopper_batch_prefs

            try:
                save_hopper_batch_prefs(Path(root_str), batch_size=batch_sz, stop_at=stop_at)
            except (OSError, ValueError, json.JSONDecodeError) as exc:
                messagebox.showerror("Save Failed", f"Could not write stations_manifest.json:\n{exc}")
                return
        self.ctx.log(f"[HOPPER] Saved prefs: root='{root_str or '(unset)'}', batch_size={batch_sz}, stop_at='{stop_at}'")
        self._refresh_hopper_status()

    def _refresh_hopper_status(self) -> None:
        root_str = self.hopper_root_var.get().strip()
        if not root_str:
            self.hopper_status_lbl.configure(text="Not configured (set Hopper Root to enable)")
            return
        from echosight.local_ingest import read_hopper_status

        st = read_hopper_status(Path(root_str))
        if not st["exists"]:
            self.hopper_status_lbl.configure(text=f"Folder not created yet: {root_str}")
            return
        active = st["active_batch"]
        active_txt = (
            f"{len(active.get('clip_ids', []))} clips ({active.get('state', '?')})"
            if isinstance(active, dict)
            else "Idle"
        )
        self.hopper_status_lbl.configure(
            text=(
                f"Pending: {st['pending_clips']} | Active: {active_txt} | "
                f"Done: {st['completed_clips']} | Gemini Grad: {st['gemini_graduated_clips']}"
            )
        )

    def _reset_hopper_batch(self) -> None:
        root_str = self.hopper_root_var.get().strip()
        if not root_str or not Path(root_str).exists():
            messagebox.showwarning("No Hopper Root", "Configure an existing Hopper Root folder first.")
            return
        from echosight.local_ingest import is_worker_heartbeat_fresh, reset_active_batch

        fresh, hb = is_worker_heartbeat_fresh(Path(root_str))
        if fresh:
            stage = (hb or {}).get("stage", "worker")
            if not messagebox.askyesno(
                "Worker Appears Active!",
                f"A live Docker worker heartbeat was detected (stage={stage}).\n\n"
                "Force-unlocking mid-run may interrupt the active batch. Force unlock anyway?",
            ):
                return
            reset_active_batch(Path(root_str), force=True)
        else:
            if not messagebox.askyesno(
                "Unlock Active Batch",
                "Unlock receipts/active_batch.json and pass1_done.json?\n\n"
                "Your raw clips and completed clips are untouched.",
            ):
                return
            reset_active_batch(Path(root_str), force=False)
        self.ctx.log(f"[HOPPER] Unlocked active batch in {root_str}")
        self._refresh_hopper_status()

    def _open_graduated_file(self) -> None:
        root_str = self.hopper_root_var.get().strip()
        if not root_str:
            messagebox.showwarning("No Hopper Root", "Configure a Hopper Root folder first.")
            return
        grad_path = Path(root_str) / "queue" / "pass2_final" / "gemini_graduation.jsonl"
        target = grad_path if grad_path.exists() else (Path(root_str) / "queue" / "pass2_final")
        if not target.exists():
            messagebox.showinfo("No Graduated Clips Yet", f"Not found yet:\n{grad_path}")
            return
        if os.name == "nt":
            os.startfile(str(target))  # noqa: S606

    def _set_pill(self, pill: ctk.CTkLabel, text: str, ok: bool, *, warn: bool = False) -> None:
        t = self.ctx.theme
        if ok:
            pill.configure(text=f" {text} ", fg_color=t.success_bg, text_color=t.success)
        elif warn:
            pill.configure(text=f" {text} ", fg_color=t.warn_bg, text_color=t.warn)
        else:
            pill.configure(text=f" {text} ", fg_color=t.danger_bg, text_color=t.danger)

    def _refresh_env_pills(self) -> None:
        ffmpeg_ok = shutil.which("ffmpeg") is not None
        if not ffmpeg_ok:
            local_app = os.environ.get("LOCALAPPDATA", "").strip()
            if local_app:
                pkg_root = Path(local_app) / "Microsoft" / "WinGet" / "Packages"
                ffmpeg_ok = (Path(local_app) / "Microsoft" / "WinGet" / "Links" / "ffmpeg.exe").exists() or any(
                    pkg_root.glob("Gyan.FFmpeg*/*/bin/ffmpeg.exe")
                )
        genai_ok = importlib.util.find_spec("google.genai") is not None
        pydantic_ok = importlib.util.find_spec("pydantic") is not None
        env_key = os.environ.get("GEMINI_API_KEY", "").strip()
        ui_key = self.api_key_var.get().strip()

        self._set_pill(self.pill_ffmpeg, "ffmpeg: OK" if ffmpeg_ok else "ffmpeg: MISSING", ffmpeg_ok, warn=not ffmpeg_ok)
        self._set_pill(self.pill_genai, "google-genai: OK" if genai_ok else "google-genai: MISSING", genai_ok)
        self._set_pill(self.pill_pydantic, "pydantic: OK" if pydantic_ok else "pydantic: MISSING", pydantic_ok)
        if self._current_mode() == "local":
            self.pill_key.configure(
                text=" Cloud Key: LOCAL ONLY ",
                fg_color=self.ctx.theme.bg_well,
                text_color=self.ctx.theme.text_muted,
            )
        elif env_key:
            self._set_pill(self.pill_key, "API Key: ENV", True)
        elif ui_key:
            self._set_pill(self.pill_key, "API Key: SET", True)
        else:
            self._set_pill(self.pill_key, "API Key: MISSING", False, warn=True)

    def _scan_sessions(self) -> None:
        raw_root = Path(self.ctx.settings.raw_data_root)
        self._discovered_sessions.clear()
        if raw_root.exists():
            sessions = discover_sessions(raw_root)
            for sdir in sessions:
                try:
                    label = str(sdir.relative_to(raw_root)).replace("\\", "/")
                except ValueError:
                    label = sdir.name
                self._discovered_sessions[label] = sdir

        if self._discovered_sessions:
            labels = list(self._discovered_sessions.keys())
            self.session_menu.configure(values=labels)
            if not self.session_dir_var.get().strip():
                self.session_pick_var.set(labels[0])
                self._on_session_picked(labels[0])
        else:
            self.session_menu.configure(values=["(no sessions found)"])
            self.session_pick_var.set("(no sessions found)")

    def _on_session_picked(self, label: str) -> None:
        chosen = self._discovered_sessions.get(label)
        if chosen is None:
            return
        self.session_dir_var.set(str(chosen))
        suggested_work = Path(self.ctx.settings.formatted_data_root) / "distill" / chosen.name
        self.work_dir_var.set(str(suggested_work))
        self._refresh_work_status()

    def set_session(self, session_dir: Path) -> None:
        """Select a raw session directory handed off from RecorderTab."""
        sdir = Path(session_dir)
        self.session_dir_var.set(str(sdir))
        suggested_work = Path(self.ctx.settings.formatted_data_root) / "distill" / sdir.name
        self.work_dir_var.set(str(suggested_work))
        self._scan_sessions()
        for label, path in self._discovered_sessions.items():
            if path.resolve() == sdir.resolve():
                self.session_pick_var.set(label)
                break
        self._refresh_work_status()

    def _send_to_formatter(self) -> None:
        sdir_str = self.session_dir_var.get().strip()
        wdir_str = self.work_dir_var.get().strip()
        if not sdir_str:
            messagebox.showinfo("Select Session", "Select a raw session folder first.")
            return
        self.ctx.send_to_formatter(Path(sdir_str), Path(wdir_str) if wdir_str else None)

    def _browse_session(self) -> None:
        init_dir = self.session_dir_var.get().strip() or self.ctx.settings.raw_data_root
        chosen = filedialog.askdirectory(initialdir=init_dir)
        if not chosen:
            return
        sdir = Path(chosen)
        self.session_dir_var.set(str(sdir))
        suggested_work = Path(self.ctx.settings.formatted_data_root) / "distill" / sdir.name
        self.work_dir_var.set(str(suggested_work))
        self._refresh_work_status()

    def _browse_work(self) -> None:
        init_dir = self.work_dir_var.get().strip() or self.ctx.settings.formatted_data_root
        chosen = filedialog.askdirectory(initialdir=init_dir)
        if chosen:
            self.work_dir_var.set(chosen)
            self._refresh_work_status()

    def _toggle_key_visibility(self) -> None:
        self.api_key_entry.configure(show="" if self._show_key_var.get() else "•")

    def _toggle_local_key_visibility(self) -> None:
        self.local_key_entry.configure(show="" if self._show_local_key_var.get() else "•")

    def _save_api_key(self) -> None:
        key = self.api_key_var.get().strip()
        self.ctx.settings.gemini_api_key = key
        self.ctx.settings.distill_model = self.model_var.get().strip() or "gemini-3.8-flash"
        # Always persist non-secret distill_model; gate DPAPI success log on save_settings() == True (P1-9 / H-25)
        saved_ok = self.ctx.save_settings()
        if not saved_ok:
            self.ctx.log("[DISTILL] Failed persisting settings to disk (see error dialog); key kept in memory only.")
        elif self.ctx.settings.store_api_key_in_config:
            self.ctx.log("[DISTILL] Saved Cloud Gemini API key (DPAPI-encrypted) and model preference.")
        else:
            self.ctx.log(
                "[DISTILL] Saved model preference; Gemini API key is session-only (enable DPAPI key storage in Settings to persist)."
            )
        self._refresh_env_pills()

    def _save_local_api_key(self) -> None:
        raw_url = self.local_url_var.get().strip() or "http://127.0.0.1:8080/v1"
        try:
            norm_url, _insecure = validate_endpoint_url(raw_url)
        except ValueError as exc:
            messagebox.showerror("Invalid Local URL", str(exc))
            self.ctx.log(f"[DISTILL] Rejected invalid local endpoint URL: {exc}")
            return
        safe_url = redact_url(norm_url).rstrip("/")
        key = self.local_api_key_var.get().strip()
        self.local_url_var.set(safe_url)
        self.ctx.settings.distill_local_api_key = key
        self.ctx.settings.local_endpoint_url = safe_url
        self.ctx.settings.local_model_name = self.local_model_var.get().strip() or "gemma-4-12b-unified"
        saved_ok = self.ctx.save_settings()
        self.ctx.sync_tabs()
        if not saved_ok:
            self.ctx.log("[DISTILL] Failed persisting settings to disk (see error dialog); local token kept in memory only.")
        elif self.ctx.settings.store_api_key_in_config:
            self.ctx.log("[DISTILL] Saved Local Distill API token (DPAPI-encrypted) and local endpoint settings.")
        else:
            self.ctx.log(
                "[DISTILL] Saved local endpoint settings; Local API token is session-only (enable DPAPI key storage in Settings to persist)."
            )

    def _open_work_dir(self) -> None:
        wd = self.work_dir_var.get().strip()
        if not wd:
            return
        try:
            self.ctx.open_folder(Path(wd))
        except OSError as exc:
            self.ctx.log(f"[DISTILL] Could not open work dir: {exc}")

    def _open_subdir(self, name: str) -> None:
        wd = self.work_dir_var.get().strip()
        if not wd:
            return
        try:
            self.ctx.open_folder(Path(wd) / name)
        except OSError as exc:
            self.ctx.log(f"[DISTILL] Could not open {name}: {exc}")

    def _refresh_work_status(self) -> None:
        wd_str = self.work_dir_var.get().strip()
        if not wd_str:
            self._set_inspector("Select a session folder and work directory to begin.")
            self.summary_badge.configure(text="No work dir")
            return

        work_dir = Path(wd_str)
        manifest_path = work_dir / "chunks_manifest.json"
        state_path = work_dir / "batch_state.json"
        retry_path = work_dir / "retry_chunks.txt"
        train_path = work_dir / "train_gemma4.jsonl"

        lines: list[str] = []
        manifest: dict[str, Any] | None = None
        if manifest_path.exists():
            try:
                raw = json.loads(manifest_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    manifest = raw
            except Exception as exc:
                lines.append(f"Error reading chunks_manifest.json: {exc}")

        state: dict[str, Any] | None = None
        if state_path.exists():
            try:
                raw = json.loads(state_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    state = raw
            except Exception as exc:
                lines.append(f"Error reading batch_state.json: {exc}")

        retry_chunks: list[str] = []
        if retry_path.exists():
            retry_chunks = [ln.strip() for ln in retry_path.read_text(encoding="utf-8").splitlines() if ln.strip()]

        exported_rows = 0
        if train_path.exists():
            with train_path.open("r", encoding="utf-8") as fh:
                exported_rows = sum(1 for ln in fh if ln.strip())

        f720_dir = work_dir / "frames_720p"
        f720_count = sum(1 for _ in f720_dir.glob("*.jpg")) if f720_dir.exists() else 0

        if manifest is None:
            self.summary_badge.configure(text="Not prepared")
            lines.append(f"Work directory: {work_dir}")
            lines.append("Run '1. Prepare Chunks' to slice this session into 60-second 1080p MP4 chunks.")
        else:
            chunks = manifest.get("chunks", [])
            skipped = manifest.get("skipped_chunks", [])
            uploaded = (state or {}).get("uploaded_files", {})
            job_name = (state or {}).get("job_name", "none")
            last_state = (state or {}).get("last_state", "none")

            self.summary_badge.configure(
                text=f"Chunks: {len(chunks)} active / {len(skipped)} skip | Rows: {exported_rows} | 720p: {f720_count}"
            )
            lines.append(
                f"Game: {manifest.get('game')} | Tag: {manifest.get('tag')} | "
                f"Windows: {manifest.get('total_windows')} | Stale DXGI: {manifest.get('total_stale_dxgi')}"
            )
            lines.append(f"Job: {job_name} | Last State: {last_state} | Uploaded MP4s: {len(uploaded)}")
            lines.append(f"Exported train_gemma4.jsonl: {exported_rows} row(s) | frames_720p: {f720_count}")
            if retry_chunks:
                lines.append(f"Retry queue ({len(retry_chunks)}): {', '.join(retry_chunks)}")
            lines.append("")
            lines.append("CHUNK       WINDOWS   IDLE%   STALE  TARGETS  RES                   MP4")
            lines.append("-" * 78)
            for c in chunks:
                mp4_ok = "OK" if (work_dir / c["mp4_rel"]).exists() else "MISSING"
                up_mark = "*" if c["chunk_id"] in uploaded else " "
                lines.append(
                    f"{c['chunk_id']:<10}{up_mark} {c['num_windows']:>7}   "
                    f"{c['idle_ratio'] * 100:>5.1f}%  {c['stale_count']:>5}  "
                    f"{len(c.get('targets', [])):>7}  {c['media_resolution']:<21} {mp4_ok}"
                )
            for sk in skipped:
                lines.append(
                    f"{sk['chunk_id']:<11} {sk['num_windows']:>7}   "
                    f"{sk['idle_ratio'] * 100:>5.1f}%  {sk['stale_count']:>5}        -  SKIPPED ({sk['reason']})"
                )

        self._set_inspector("\n".join(lines))
        self._update_batch_status_badge(state, exported_rows=exported_rows, retry_count=len(retry_chunks))

    def _set_batch_badge(self, text: str, *, fg: str, text_color: str) -> None:
        if self.winfo_exists():
            self.batch_status_badge.configure(text=f" {text} ", fg_color=fg, text_color=text_color)

    def _update_batch_status_badge(
        self,
        state: dict[str, Any] | None,
        *,
        exported_rows: int = 0,
        retry_count: int = 0,
    ) -> None:
        t = self.ctx.theme
        label, fg, text_color = compute_batch_badge_state(
            state,
            exported_rows=exported_rows,
            retry_count=retry_count,
        )
        self._set_batch_badge(
            label,
            fg=fg if fg is not None else t.bg_well,
            text_color=text_color if text_color is not None else t.text_muted,
        )

    def _set_inspector(self, text: str) -> None:
        self.inspector_box.configure(state="normal")
        self.inspector_box.delete("1.0", "end")
        self.inspector_box.insert("1.0", text)
        self.inspector_box.configure(state="disabled")

    # ------------------------------------------------------------------
    # Background Workers (Prepare / Submit / Collect)
    # ------------------------------------------------------------------

    def cancel(self) -> None:
        self._cancel_event.set()
        if self._running and self.winfo_exists():
            self.status_lbl.configure(text="Cancelling...")

    def _set_busy(self, busy: bool) -> None:
        self._running = busy
        state = "disabled" if busy else "normal"
        self.btn_prepare.configure(state=state)
        self.btn_collect.configure(state=state)
        self.btn_send_hopper.configure(state=state)
        self.btn_cancel.configure(state="normal" if busy else "disabled")
        self._apply_backend_mode_ui()
        if busy:
            self.progress_bar.configure(mode="indeterminate")
            self.progress_bar.start()
        else:
            self.progress_bar.stop()
            self.progress_bar.configure(mode="determinate")

    def _run_stage(
        self,
        label: str,
        fn: Any,
        *,
        running_badge: tuple[str, str, str] | None = None,
    ) -> None:
        if self._running:
            return
        ok_lock, owner = self.ctx.try_acquire_busy("Distill")
        if not ok_lock:
            messagebox.showwarning(
                "Another Task Active",
                f"Stop active {owner} before running distillation.",
            )
            return
        self._cancel_event.clear()
        self._set_busy(True)
        if running_badge is not None:
            b_text, b_fg, b_clr = running_badge
            self._set_batch_badge(b_text, fg=b_fg, text_color=b_clr)
        self.status_lbl.configure(text=f"{label}...")
        self.ctx.telemetry.publish(TelemetrySnapshot(state="DISTILLING", health="OK", health_note=f"{label}..."))

        def _on_prog(msg: str) -> None:
            self.ctx.log(f"[DISTILL] {msg}")
            self.ctx.post_ui(lambda m=msg: self.status_lbl.configure(text=m) if self.winfo_exists() else None)

        def _worker() -> None:
            ok = False
            override_badge: tuple[str, str, str] | None = None
            try:
                res = fn(_on_prog)
                if isinstance(res, dict):
                    st = str(res.get("status") or "")
                    rows = int(res.get("rows_exported") or 0)
                    retry_len = len(res.get("retry_chunks") or [])
                    if st == "failed":
                        ok = False
                        override_badge = ("LOCAL BATCH FAILED — CHECK LOG / RETRY", "#4c1515", "#f87171")
                    elif st == "pending":
                        ok = True
                        override_badge = ("CLOUD STILL RUNNING — CHECK LATER", "#4a280a", "#fbbf24")
                    elif st == "partial":
                        ok = True
                        override_badge = (f"PARTIAL — {rows} ROWS ({retry_len} RETRY)", "#4a280a", "#fbbf24")
                    elif st == "ready_to_collect":
                        ok = True
                        override_badge = ("LOCAL DONE — READY TO COLLECT", "#0f3d2e", "#34d399")
                    else:
                        ok = True
                else:
                    ok = True
            except InterruptedError:
                override_badge = (f"{label.upper()} CANCELLED", "#4a280a", "#fbbf24")
                self.ctx.log(f"[DISTILL] {label} cancelled.")
                self.ctx.post_ui(
                    lambda: self.status_lbl.configure(text=f"{label} cancelled.") if self.winfo_exists() else None
                )
            except Exception as exc:
                from echosight.distillation import _sanitize_error_text

                safe_exc = _sanitize_error_text(exc)
                err_txt = f"Error: {safe_exc}"
                self.ctx.log(f"[ERROR] Distill {label} failed: {safe_exc}")
                self.ctx.post_ui(lambda m=err_txt: self.status_lbl.configure(text=m) if self.winfo_exists() else None)
            finally:
                self.ctx.release_busy("Distill")
                self.ctx.post_ui(
                    lambda done=ok, ov=override_badge: self._on_stage_done(done, ov) if self.winfo_exists() else None
                )

        threading.Thread(target=_worker, name=f"EchoSightDistill-{label}", daemon=True).start()

    def _on_stage_done(self, ok: bool, override_badge: tuple[str, str, str] | None = None) -> None:
        self._set_busy(False)
        self.progress_bar.set(1.0 if ok else 0.0)
        self._refresh_env_pills()
        self._refresh_work_status()
        if override_badge is not None:
            b_text, b_fg, b_clr = override_badge
            self._set_batch_badge(b_text, fg=b_fg, text_color=b_clr)
        self.ctx.refresh_disk()

    def _parse_int_field(self, var: tk.StringVar, name: str, *, allow_blank: bool = False) -> int | None:
        raw = var.get().strip()
        if not raw and allow_blank:
            return None
        try:
            val = int(raw)
        except ValueError as exc:
            raise ValueError(f"{name} must be an integer.") from exc
        if val <= 0:
            raise ValueError(f"{name} must be > 0.")
        return val

    def _parse_float_field(self, var: tk.StringVar, name: str, lo: float = 0.0, hi: float = 1.0) -> float:
        try:
            val = float(var.get().strip())
        except ValueError as exc:
            raise ValueError(f"{name} must be a number between {lo} and {hi}.") from exc
        if not (lo <= val <= hi):
            raise ValueError(f"{name} must be between {lo} and {hi}.")
        return val

    def _start_prepare(self) -> None:
        sdir_str = self.session_dir_var.get().strip()
        wdir_str = self.work_dir_var.get().strip()
        if not sdir_str or not Path(sdir_str).exists():
            messagebox.showwarning("Missing Session", "Select a valid recorded EchoSight session directory.")
            return
        if not wdir_str:
            messagebox.showwarning("Missing Work Dir", "Select a working directory for output chunks.")
            return
        try:
            max_targets = self._parse_int_field(self.max_targets_var, "Targets/Chunk") or 36
            idle_skip = self._parse_float_field(self.idle_skip_var, "Idle Skip >", 0.0, 1.0)
        except ValueError as exc:
            messagebox.showerror("Invalid Setting", str(exc))
            return

        def _do(on_prog: Any) -> None:
            from echosight.distillation import prepare_session

            prepare_session(
                Path(sdir_str),
                Path(wdir_str),
                max_targets=max_targets,
                idle_skip_threshold=idle_skip,
                on_progress=on_prog,
                cancel_event=self._cancel_event,
            )

        self._run_stage("Prepare", _do)

    def _start_send_to_hopper(self) -> None:
        hopper_str = self.hopper_root_var.get().strip()
        if not hopper_str:
            picked_hopper = filedialog.askdirectory(title="Select Local Teacher Hopper Root Folder (e.g. C:\\EchoSight)")
            if not picked_hopper:
                return
            hopper_str = picked_hopper
            self.hopper_root_var.set(hopper_str)
            self.ctx.settings.local_hopper_root = hopper_str
            self.ctx.save_settings()

        sdir_str = self.session_dir_var.get().strip()
        if not sdir_str or not Path(sdir_str).exists():
            picked = filedialog.askdirectory(
                title="Select Session or Night's Game Log Folder to Send to Local Hopper"
            )
            if not picked:
                return
            sdir_str = picked
            self.session_dir_var.set(sdir_str)
        try:
            idle_skip = self._parse_float_field(self.idle_skip_var, "Idle Skip >", 0.0, 1.0)
        except ValueError as exc:
            messagebox.showerror("Invalid Setting", str(exc))
            return

        hopper_path = Path(hopper_str)

        def _do(on_prog: Any) -> dict[str, Any]:
            from echosight.local_ingest import ingest_path_to_hopper

            on_prog(f"Ingesting {Path(sdir_str).name} -> {hopper_path}\\queue\\raw ...")
            summary = ingest_path_to_hopper(
                Path(sdir_str),
                local_teacher_root=hopper_path,
                idle_skip_ratio=idle_skip,
                log_cb=on_prog,
                cancel_event=self._cancel_event,
            )
            on_prog(
                f"Hopper queued {summary.clips_written} new clip(s) "
                f"(skipped {summary.clips_skipped_existing} existing, {summary.clips_skipped_idle} idle, "
                f"{summary.sessions_skipped_unsafe} safety-blocked)."
            )
            self.ctx.post_ui(lambda: self._refresh_hopper_status() if self.winfo_exists() else None)
            return {"status": "ok", "rows_exported": summary.clips_written}

        self._run_stage(
            "Send to Local Hopper",
            _do,
            running_badge=("SENDING TO LOCAL HOPPER...", "#0f3d2e", "#34d399"),
        )

    def _start_run_local(self) -> None:
        if self._current_mode() not in ("local", "both"):
            messagebox.showwarning("Local Disabled", "Switch Teacher Mode to 'Local' or 'Both' to run local distillation.")
            return
        wdir_str = self.work_dir_var.get().strip()
        if not wdir_str or not (Path(wdir_str) / "chunks_manifest.json").exists():
            messagebox.showwarning("Not Prepared", "Run '1. Prepare Chunks' first.")
            return
        try:
            max_chunks = self._parse_int_field(self.max_chunks_var, "Max Chunks", allow_blank=True)
            batch_size = self._parse_int_field(self.local_batch_size_var, "Local Batch") or 2
            max_idle_ratio = self._parse_float_field(self.max_idle_ratio_var, "Max Idle Mix", 0.0, 1.0)
        except ValueError as exc:
            messagebox.showerror("Invalid Setting", str(exc))
            return

        base_url = self.local_url_var.get().strip() or "http://127.0.0.1:8080/v1"
        local_model = self.local_model_var.get().strip() or "gemma-4-12b-unified"
        only_retry = bool(self.retry_only_var.get())
        downscale = bool(self.downscale_var.get())
        auto_collect = bool(self.auto_collect_local_var.get())
        # Separate local distill token first, falling back to Setup/GemPlay local_api_key (never uses gemini_api_key)
        local_api_key = (
            self.local_api_key_var.get().strip()
            or (self.ctx.settings.local_api_key or "").strip()
            or None
        )

        def _do_local(on_prog: Any) -> dict[str, Any]:
            from echosight.distillation import distill_local

            return distill_local(
                Path(wdir_str),
                base_url=base_url,
                model=local_model,
                api_key=local_api_key,
                batch_size=batch_size,
                max_chunks=max_chunks,
                only_retry=only_retry,
                max_idle_ratio=max_idle_ratio,
                downscale_720p=downscale,
                auto_collect=auto_collect,
                on_progress=on_prog,
                cancel_event=self._cancel_event,
            )

        self._run_stage(
            "Local Distill",
            _do_local,
            running_badge=("RUNNING LOCAL DISTILL...", "#103652", "#38bdf8"),
        )

    def _start_submit(self) -> None:
        if self._current_mode() not in ("cloud", "both"):
            messagebox.showwarning(
                "Cloud API Disabled",
                "Teacher Mode is set to 'Local' — Cloud API uploads are blocked.\n"
                "Switch Teacher Mode to 'Cloud' or 'Both' to submit to Gemini Cloud.",
            )
            return
        wdir_str = self.work_dir_var.get().strip()
        if not wdir_str or not (Path(wdir_str) / "chunks_manifest.json").exists():
            messagebox.showwarning("Not Prepared", "Run '1. Prepare Chunks' first.")
            return
        try:
            max_chunks = self._parse_int_field(self.max_chunks_var, "Max Chunks", allow_blank=True)
        except ValueError as exc:
            messagebox.showerror("Invalid Setting", str(exc))
            return

        model = self.model_var.get().strip() or "gemini-3.8-flash"
        try:
            video_fps = float(self.video_fps_var.get().strip())
        except ValueError:
            video_fps = 5.0
        only_retry = bool(self.retry_only_var.get())
        if only_retry:
            retry_path = Path(wdir_str) / "retry_chunks.txt"
            if not retry_path.exists() or not retry_path.read_text(encoding="utf-8").strip():
                messagebox.showwarning("No Retry Queue", "retry_chunks.txt is missing or empty; nothing to retry.")
                return
        chunks_desc = "retry_chunks.txt only" if only_retry else (f"up to {max_chunks} chunk(s)" if max_chunks else "all prepared chunks")

        confirmed = messagebox.askyesno(
            "Confirm Cloud API Upload",
            f"You are about to upload gameplay video/audio chunks to Google's Gemini Cloud Batch API.\n\n"
            f"  • Model: {model} ({video_fps:.1f} FPS)\n"
            f"  • Scope: {chunks_desc}\n"
            f"  • Work Dir: {wdir_str}\n\n"
            "Ensure these recordings are strictly offline single-player gameplay.\n"
            "Are you sure you want to send this batch to the Cloud API?",
        )
        if not confirmed:
            self.ctx.log("[DISTILL] Cloud Batch submission cancelled by user confirmation.")
            return

        api_key = self.api_key_var.get().strip() or None
        if self.ctx.settings.distill_model != model:
            self.ctx.settings.distill_model = model
            self.ctx.save_settings()

        allow_cloud = self._current_mode() in ("cloud", "both")

        def _do(on_prog: Any) -> None:
            from echosight.distillation import submit_batch

            submit_batch(
                Path(wdir_str),
                max_chunks=max_chunks,
                model=model,
                video_fps=video_fps,
                only_retry=only_retry,
                allow_cloud=allow_cloud,
                api_key=api_key,
                on_progress=on_prog,
                cancel_event=self._cancel_event,
            )

        self._run_stage(
            "Submit Cloud",
            _do,
            running_badge=("UPLOADING TO CLOUD API...", "#4a280a", "#fbbf24"),
        )

    def _start_collect(self) -> None:
        wdir_str = self.work_dir_var.get().strip()
        if not wdir_str or not (Path(wdir_str) / "batch_state.json").exists():
            messagebox.showwarning("No Batch Job", "Run '2. Run Local' or '2. Cloud Batch' first.")
            return
        try:
            max_idle_ratio = self._parse_float_field(self.max_idle_ratio_var, "Max Idle Mix", 0.0, 1.0)
        except ValueError as exc:
            messagebox.showerror("Invalid Setting", str(exc))
            return

        mode = self._current_mode()
        allow_cloud = mode in ("cloud", "both")
        poll = bool(self.poll_var.get()) if allow_cloud else False
        downscale = bool(self.downscale_var.get())
        cleanup = bool(self.cleanup_var.get()) if allow_cloud else False
        api_key = (self.api_key_var.get().strip() or None) if allow_cloud else None

        run_badge = (
            ("POLLING CLOUD BATCH...", "#4a280a", "#fbbf24")
            if poll
            else ("COLLECTING RESULTS...", "#103652", "#38bdf8")
        )

        def _do(on_prog: Any) -> dict[str, Any]:
            from echosight.distillation import collect_batch

            return collect_batch(
                Path(wdir_str),
                poll=poll,
                cleanup=cleanup,
                downscale_720p=downscale,
                max_idle_ratio=max_idle_ratio,
                allow_cloud=allow_cloud,
                api_key=api_key,
                on_progress=on_prog,
                cancel_event=self._cancel_event,
            )

        self._run_stage("Collect", _do, running_badge=run_badge)
