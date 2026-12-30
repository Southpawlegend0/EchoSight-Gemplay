"""Tab 5: GemPlay (Live Agent) — Gemma 4 12B Unified / OpenAI-Compatible Runner & Controls."""

from __future__ import annotations

import atexit
import os
import threading
import time
import tkinter as tk
import weakref
from tkinter import filedialog

import customtkinter as ctk

from echosight.config import redact_url, validate_endpoint_url
from echosight.game_profiles import build_stateful_zone_a_prompt, list_game_profiles, load_game_profile
from echosight.hub.tabs.base import HubContext
from echosight.hub.theme import ThemePalette
from echosight.services.agent_service import (
    AgentRunConfig,
    default_agent_log_path,
)
from echosight.services.telemetry import TelemetrySnapshot
from echosight.swa_runner import (
    DEFAULT_SWA_RUNNER_EXE,
    SWA_IMAGE_TOKEN_PRESETS,
    EchoSightSWARunner,
    SWARunnerConfig,
    run_swa_smoke_check,
)
from echosight.win32_input import release_all_active_injectors

_MODE_KEY_TO_LABEL = {
    "local": "Local Server",
    "echosight_runner": "EchoSight C++ SWA",
    "openai_compatible": "OpenAI-Compatible API",
}
_MODE_LABEL_TO_KEY = {v: k for k, v in _MODE_KEY_TO_LABEL.items()}


class AgentTab(ctk.CTkFrame):
    """GemPlay live agent runner controls with Local R9700 & OpenAI-Compatible API support."""

    def __init__(self, master: ctk.CTkBaseClass, ctx: HubContext) -> None:
        super().__init__(master, fg_color="transparent")
        self.ctx = ctx

        s = ctx.settings
        self.mode_var = tk.StringVar(value=_MODE_KEY_TO_LABEL.get(s.provider_mode, "Local Server"))
        self.local_url_var = tk.StringVar(value=s.local_endpoint_url)
        self.local_model_var = tk.StringVar(value=s.local_model_name)
        self.local_key_var = tk.StringVar(value=s.local_api_key)
        self.swa_exe_var = tk.StringVar(value=s.swa_runner_exe or DEFAULT_SWA_RUNNER_EXE)
        self.swa_model_var = tk.StringVar(value=s.swa_runner_model_path)
        self.swa_device_var = tk.StringVar(value=s.swa_runner_device or "ROCm1")
        self.swa_img_tok_var = tk.StringVar(value=str(s.swa_runner_image_max_tokens))
        self.swa_async_mtp_var = tk.BooleanVar(value=s.swa_runner_async_mtp)
        self.swa_full_var = tk.BooleanVar(value=s.swa_runner_swa_full)
        self.swa_temp_var = tk.StringVar(value=f"{s.swa_runner_sample_temp:g}")
        self.swa_top_p_var = tk.StringVar(value=f"{s.swa_runner_sample_top_p:g}")
        self.swa_top_k_var = tk.StringVar(value=str(s.swa_runner_sample_top_k))
        self.swa_topk1_var = tk.BooleanVar(value=s.swa_runner_logits_topk1)
        self.swa_enable_thoughts_var = tk.BooleanVar(value=s.swa_runner_enable_thoughts)
        self._swa_runner: EchoSightSWARunner | None = None
        self._swa_lock = threading.Lock()
        self._swa_generation = 0
        self._swa_busy = False
        self_ref = weakref.ref(self)

        def _atexit_stop() -> None:
            tab = self_ref()
            if tab is not None:
                tab._stop_swa_runner_sync()

        self._atexit_cb = _atexit_stop
        atexit.register(self._atexit_cb)
        self.api_url_var = tk.StringVar(value=s.api_base_url)
        self.api_model_var = tk.StringVar(value=s.api_model_name)
        self.api_key_var = tk.StringVar(value=s.api_key)
        self.show_key_var = tk.BooleanVar(value=False)
        self.api_env_var = tk.StringVar(value=s.api_key_env_var)
        self.store_key_var = tk.BooleanVar(value=s.store_api_key_in_config)
        self.thinking_var = tk.BooleanVar(value=s.enable_thinking)
        self.mtp_var = tk.BooleanVar(value=s.mtp_speculative_enabled)
        self.gemplay_active_var = tk.BooleanVar(value=False)

        profiles = list_game_profiles()
        self._profile_label_to_slug: dict[str, str] = {p.game_name: p.slug for p in profiles}
        if not self._profile_label_to_slug:
            fallback_name = s.last_game or "palworld"
            self._profile_label_to_slug[fallback_name] = fallback_name
        default_profile_label = next(iter(self._profile_label_to_slug))
        last_norm = "".join(ch for ch in (s.last_game or "").lower() if ch.isalnum())
        for label, slug in self._profile_label_to_slug.items():
            if last_norm and last_norm in (
                "".join(ch for ch in slug.lower() if ch.isalnum()),
                "".join(ch for ch in label.lower() if ch.isalnum()),
            ):
                default_profile_label = label
                break
        self.agent_game_var = tk.StringVar(value=default_profile_label)
        self.agent_dry_run_var = tk.BooleanVar(value=True)
        self.agent_max_delta_var = tk.StringVar(value="120")
        self.agent_allow_esc_var = tk.BooleanVar(value=False)
        self.agent_log_jsonl_var = tk.BooleanVar(value=False)

        self._build_ui()

    def _build_ui(self) -> None:
        t = self.ctx.theme
        # Card 1: GemPlay Live Control Strip
        self.live_card = ctk.CTkFrame(
            self, corner_radius=10, fg_color=t.bg_card, border_width=1, border_color=t.border_card
        )
        self.live_card.pack(fill="x", pady=(0, 10))

        lpad = ctk.CTkFrame(self.live_card, fg_color="transparent")
        lpad.pack(fill="x", padx=16, pady=12)

        top_row = ctk.CTkFrame(lpad, fg_color="transparent")
        top_row.pack(fill="x", pady=(0, 8))

        ctk.CTkLabel(
            top_row, text="GemPlay // Live Agent Runner", font=ctk.CTkFont(size=15, weight="bold")
        ).pack(side="left")

        self.reflex_badge = ctk.CTkLabel(
            top_row,
            text="Reflex Mode: enable_thinking=false • MTP ON",
            fg_color=t.accent_soft_bg,
            text_color=t.accent,
            corner_radius=6,
            font=ctk.CTkFont(family="Consolas", size=11, weight="bold"),
            padx=10,
            pady=4,
        )
        self.reflex_badge.pack(side="right")

        self.ctrl_row = ctk.CTkFrame(
            lpad, fg_color=t.bg_well, corner_radius=8, border_width=1, border_color=t.border_subtle
        )
        self.ctrl_row.pack(fill="x")

        self.gemplay_switch = ctk.CTkSwitch(
            self.ctrl_row,
            text="GemPlay Mode",
            variable=self.gemplay_active_var,
            font=ctk.CTkFont(size=12, weight="bold"),
            progress_color=t.success,
            command=self._toggle_gemplay_mode,
        )
        self.gemplay_switch.pack(side="left", padx=14, pady=10)

        self.btn_takeover = ctk.CTkButton(
            self.ctrl_row,
            text="■  Stop / Release (F10)",
            fg_color=t.danger_bg,
            hover_color="#7f1d1d",
            text_color=t.danger_soft_text,
            border_width=1,
            border_color=t.danger,
            height=32,
            command=self._pause_takeover,
        )
        self.btn_takeover.pack(side="left", padx=(4, 16), pady=10)

        self.latency_lbl = ctk.CTkLabel(
            self.ctrl_row,
            text="Endpoint Ping: — ms",
            font=ctk.CTkFont(family="Consolas", size=11),
            text_color=t.text_muted,
        )
        self.latency_lbl.pack(side="right", padx=14)

        self.session_row = ctk.CTkFrame(
            lpad, fg_color=t.bg_well, corner_radius=8, border_width=1, border_color=t.border_subtle
        )
        self.session_row.pack(fill="x", pady=(8, 0))

        ctk.CTkLabel(self.session_row, text="Game Profile:", font=ctk.CTkFont(size=12)).pack(
            side="left", padx=(14, 6), pady=9
        )
        self.agent_game_menu = ctk.CTkOptionMenu(
            self.session_row,
            variable=self.agent_game_var,
            values=list(self._profile_label_to_slug.keys()),
            width=165,
        )
        self.agent_game_menu.pack(side="left", padx=(0, 14), pady=9)

        ctk.CTkSwitch(
            self.session_row,
            text="Dry-Run (no SendInput)",
            variable=self.agent_dry_run_var,
            progress_color=t.warn,
        ).pack(side="left", padx=(0, 14), pady=9)

        ctk.CTkLabel(self.session_row, text="Max ±dX/dY:", font=ctk.CTkFont(size=12)).pack(
            side="left", padx=(0, 6), pady=9
        )
        self.agent_delta_menu = ctk.CTkOptionMenu(
            self.session_row,
            variable=self.agent_max_delta_var,
            values=["60", "90", "120", "180", "240", "360", "480", "600"],
            width=72,
        )
        self.agent_delta_menu.pack(side="left", padx=(0, 14), pady=9)

        ctk.CTkCheckBox(
            self.session_row, text="Allow Esc", variable=self.agent_allow_esc_var, width=82
        ).pack(side="left", padx=(0, 10), pady=9)

        ctk.CTkCheckBox(
            self.session_row, text="Log JSONL", variable=self.agent_log_jsonl_var, width=88
        ).pack(side="left", padx=(0, 12), pady=9)

        self.agent_status_lbl = ctk.CTkLabel(
            lpad,
            text="Idle — select 'EchoSight C++ SWA' below. Live mode starts PAUSED (press F9 in-game to arm, F10 to kill).",
            font=ctk.CTkFont(family="Consolas", size=11),
            text_color=t.text_muted,
            anchor="w",
        )
        self.agent_status_lbl.pack(fill="x", padx=4, pady=(6, 0))

        # Card 2: Inference Endpoint Configuration (Local R9700 OR OpenAI-Compatible API)
        self.provider_card = ctk.CTkFrame(
            self, corner_radius=10, fg_color=t.bg_card, border_width=1, border_color=t.border_card
        )
        self.provider_card.pack(fill="x", pady=(0, 10))

        pad = ctk.CTkFrame(self.provider_card, fg_color="transparent")
        pad.pack(fill="x", padx=16, pady=14)

        hdr = ctk.CTkFrame(pad, fg_color="transparent")
        hdr.pack(fill="x", pady=(0, 10))
        ctk.CTkLabel(
            hdr, text="Inference Provider", font=ctk.CTkFont(size=13, weight="bold")
        ).pack(side="left")

        self.mode_seg = ctk.CTkSegmentedButton(
            hdr,
            values=["Local Server", "EchoSight C++ SWA", "OpenAI-Compatible API"],
            variable=self.mode_var,
            selected_color=t.tab_selected,
            selected_hover_color=t.accent_hover,
            command=lambda _v: self._render_fields(),
        )
        self.mode_seg.pack(side="right")

        self.fields_box = ctk.CTkFrame(
            pad, fg_color=t.bg_well, corner_radius=8, border_width=1, border_color=t.border_subtle
        )
        self.fields_box.pack(fill="x", pady=(0, 10))

        flags = ctk.CTkFrame(pad, fg_color="transparent")
        flags.pack(fill="x", pady=(0, 10))
        ctk.CTkSwitch(
            flags,
            text="enable_thinking (keep OFF for low-latency reflex)",
            variable=self.thinking_var,
            command=self._save,
        ).pack(side="left", padx=(0, 20))
        ctk.CTkSwitch(
            flags,
            text="MTP Speculative Drafter",
            variable=self.mtp_var,
            command=self._save,
        ).pack(side="left")

        bar = ctk.CTkFrame(pad, fg_color="transparent")
        bar.pack(fill="x")
        self.btn_save = ctk.CTkButton(
            bar,
            text="Save Provider Settings",
            width=175,
            fg_color=t.accent,
            hover_color=t.accent_hover,
            text_color=t.accent_text,
            command=self._save,
        )
        self.btn_save.pack(side="left", padx=(0, 10))
        self.btn_swa_toggle = ctk.CTkButton(
            bar,
            text="▶ Launch SWA Server",
            width=165,
            fg_color=t.success,
            hover_color="#059669",
            text_color="#06131f",
            command=self._toggle_swa_server,
        )
        self.btn_ping = ctk.CTkButton(
            bar,
            text="Health Check (/v1/models)",
            width=195,
            fg_color=t.bg_btn_secondary,
            hover_color=t.bg_btn_secondary_hover,
            command=self._ping,
        )
        self.btn_ping.pack(side="left", padx=(0, 12))
        self.ping_lbl = ctk.CTkLabel(bar, text="Not checked yet", text_color=t.text_muted)
        self.ping_lbl.pack(side="left")

        self._render_fields()
        self._update_reflex_badge()

    def _mode_key(self) -> str:
        raw = self.mode_var.get()
        return _MODE_LABEL_TO_KEY.get(raw, raw if raw in _MODE_KEY_TO_LABEL else "local")

    def _render_fields(self) -> None:
        for c in self.fields_box.winfo_children():
            c.destroy()
        inner = ctk.CTkFrame(self.fields_box, fg_color="transparent")
        inner.pack(fill="x", padx=14, pady=12)

        mode = self._mode_key()
        if hasattr(self, "btn_swa_toggle") and self.btn_swa_toggle.winfo_exists():
            if mode == "echosight_runner":
                if not self.btn_swa_toggle.winfo_ismapped():
                    self.btn_swa_toggle.pack(side="left", before=self.btn_ping, padx=(0, 10))
                self._refresh_swa_launch_btn()
            else:
                if self.btn_swa_toggle.winfo_ismapped():
                    self.btn_swa_toggle.pack_forget()
        if hasattr(self, "btn_ping") and self.btn_ping.winfo_exists():
            self.btn_ping.configure(
                text="Health Check (SWA)" if mode == "echosight_runner" else "Health Check (/v1/models)"
            )

        if mode == "local":
            ctk.CTkLabel(inner, text="Local Server URL (R9700):", width=195, anchor="w").grid(
                row=0, column=0, pady=4, sticky="w"
            )
            ctk.CTkEntry(inner, textvariable=self.local_url_var, width=420).grid(
                row=0, column=1, columnspan=2, pady=4, sticky="ew"
            )
            ctk.CTkLabel(inner, text="Model / LoRA Checkpoint:", width=195, anchor="w").grid(
                row=1, column=0, pady=4, sticky="w"
            )
            ctk.CTkEntry(inner, textvariable=self.local_model_var, width=420).grid(
                row=1, column=1, columnspan=2, pady=4, sticky="ew"
            )
            ctk.CTkLabel(inner, text="Token / API Key (optional):", width=195, anchor="w").grid(
                row=2, column=0, pady=4, sticky="w"
            )
            self._key_entry = ctk.CTkEntry(
                inner,
                textvariable=self.local_key_var,
                show="" if self.show_key_var.get() else "•",
                placeholder_text="Optional Bearer token (or leave blank)",
                width=360,
            )
            self._key_entry.grid(row=2, column=1, pady=4, sticky="ew", padx=(0, 6))
            ctk.CTkCheckBox(
                inner, text="Show", variable=self.show_key_var, width=60, command=self._toggle_key_mask
            ).grid(row=2, column=2, pady=4, sticky="w")
            ctk.CTkCheckBox(
                inner,
                text="Persist token/key in local user config (unchecked = session / ECHOSIGHT_LOCAL_API_KEY env var only)",
                variable=self.store_key_var,
            ).grid(row=3, column=0, columnspan=3, pady=(6, 0), sticky="w")
        elif mode == "echosight_runner":
            ctk.CTkLabel(inner, text="SWA Runner Binary:", width=195, anchor="w").grid(
                row=0, column=0, pady=4, sticky="w"
            )
            ctk.CTkEntry(inner, textvariable=self.swa_exe_var, width=420).grid(
                row=0, column=1, columnspan=2, pady=4, sticky="ew"
            )
            ctk.CTkLabel(inner, text="Model GGUF (blank=auto):", width=195, anchor="w").grid(
                row=1, column=0, pady=4, sticky="w"
            )
            ctk.CTkEntry(
                inner,
                textvariable=self.swa_model_var,
                placeholder_text="Auto-detects cached Gemma 4 12B QAT + mmproj + MTP",
                width=360,
            ).grid(row=1, column=1, pady=4, sticky="ew", padx=(0, 6))
            ctk.CTkButton(
                inner,
                text="Browse…",
                width=78,
                fg_color=self.ctx.theme.bg_btn_secondary,
                hover_color=self.ctx.theme.bg_btn_secondary_hover,
                command=self._browse_swa_model,
            ).grid(row=1, column=2, pady=4, sticky="w")
            ctk.CTkLabel(inner, text="ROCm Device & Vision Budget:", width=195, anchor="w").grid(
                row=2, column=0, pady=4, sticky="w"
            )
            opts_row = ctk.CTkFrame(inner, fg_color="transparent")
            opts_row.grid(row=2, column=1, columnspan=2, pady=4, sticky="ew")
            ctk.CTkEntry(opts_row, textvariable=self.swa_device_var, width=85).pack(side="left", padx=(0, 10))
            ctk.CTkLabel(opts_row, text="Vision Tokens:").pack(side="left", padx=(0, 6))
            ctk.CTkOptionMenu(
                opts_row,
                variable=self.swa_img_tok_var,
                values=[str(v) for v in SWA_IMAGE_TOKEN_PRESETS],
                width=85,
            ).pack(side="left", padx=(0, 14))
            ctk.CTkSwitch(
                opts_row,
                text="Async MTP Overlap",
                variable=self.swa_async_mtp_var,
                command=self._save,
            ).pack(side="left", padx=(0, 14))
            ctk.CTkSwitch(
                opts_row,
                text="--swa-full (OFF = 1024-tok ring)",
                variable=self.swa_full_var,
                command=self._save,
            ).pack(side="left")
            ctk.CTkLabel(inner, text="Sampling & Argmax:", width=195, anchor="w").grid(
                row=3, column=0, pady=4, sticky="w"
            )
            samp_row = ctk.CTkFrame(inner, fg_color="transparent")
            samp_row.grid(row=3, column=1, columnspan=2, pady=4, sticky="ew")
            ctk.CTkLabel(samp_row, text="Temp (0=greedy):").pack(side="left", padx=(0, 4))
            ctk.CTkEntry(samp_row, textvariable=self.swa_temp_var, width=58).pack(side="left", padx=(0, 10))
            ctk.CTkLabel(samp_row, text="Top-P:").pack(side="left", padx=(0, 4))
            ctk.CTkEntry(samp_row, textvariable=self.swa_top_p_var, width=58).pack(side="left", padx=(0, 10))
            ctk.CTkLabel(samp_row, text="Top-K:").pack(side="left", padx=(0, 4))
            ctk.CTkEntry(samp_row, textvariable=self.swa_top_k_var, width=52).pack(side="left", padx=(0, 14))
            ctk.CTkSwitch(
                samp_row,
                text="Logits Top-1 (greedy speedup)",
                variable=self.swa_topk1_var,
                command=self._save,
            ).pack(side="left", padx=(0, 14))
            ctk.CTkSwitch(
                samp_row,
                text="L1/L2 Thought (menus/recovery)",
                variable=self.swa_enable_thoughts_var,
                command=self._save,
            ).pack(side="left")
        else:
            ctk.CTkLabel(inner, text="API Base URL:", width=195, anchor="w").grid(
                row=0, column=0, pady=4, sticky="w"
            )
            ctk.CTkEntry(inner, textvariable=self.api_url_var, width=420).grid(
                row=0, column=1, columnspan=2, pady=4, sticky="ew"
            )
            ctk.CTkLabel(inner, text="Model Name:", width=195, anchor="w").grid(
                row=1, column=0, pady=4, sticky="w"
            )
            ctk.CTkEntry(inner, textvariable=self.api_model_var, width=420).grid(
                row=1, column=1, columnspan=2, pady=4, sticky="ew"
            )
            ctk.CTkLabel(inner, text="Token / API Key:", width=195, anchor="w").grid(
                row=2, column=0, pady=4, sticky="w"
            )
            self._key_entry = ctk.CTkEntry(
                inner,
                textvariable=self.api_key_var,
                show="" if self.show_key_var.get() else "•",
                placeholder_text="Bearer token / API key",
                width=360,
            )
            self._key_entry.grid(row=2, column=1, pady=4, sticky="ew", padx=(0, 6))
            ctk.CTkCheckBox(
                inner, text="Show", variable=self.show_key_var, width=60, command=self._toggle_key_mask
            ).grid(row=2, column=2, pady=4, sticky="w")
            ctk.CTkLabel(inner, text="Env Var Fallback:", width=195, anchor="w").grid(
                row=3, column=0, pady=4, sticky="w"
            )
            ctk.CTkEntry(inner, textvariable=self.api_env_var, width=220).grid(
                row=3, column=1, pady=4, sticky="w"
            )
            ctk.CTkCheckBox(
                inner,
                text="Persist token/key in local user config (unchecked = environment variable only)",
                variable=self.store_key_var,
            ).grid(row=4, column=0, columnspan=3, pady=(6, 0), sticky="w")
        inner.columnconfigure(1, weight=1)

    def _toggle_key_mask(self) -> None:
        if hasattr(self, "_key_entry") and self._key_entry.winfo_exists():
            self._key_entry.configure(show="" if self.show_key_var.get() else "•")

    def _update_reflex_badge(self) -> None:
        t = self.ctx.theme
        think = "true" if self.thinking_var.get() else "false"
        if not self.mtp_var.get():
            mtp = "OFF"
        elif self._mode_key() == "echosight_runner":
            mtp = "Async" if self.swa_async_mtp_var.get() else "Sync"
        else:
            mtp = "ON"
        clr = t.accent if not self.thinking_var.get() else t.warn
        self.reflex_badge.configure(text=f"Reflex: enable_thinking={think} • MTP {mtp}", text_color=clr)

    def _selected_game_slug(self) -> str:
        label = self.agent_game_var.get().strip()
        return self._profile_label_to_slug.get(label, label or "palworld")

    def _refresh_agent_status_lbl(self) -> None:
        if not (hasattr(self, "agent_status_lbl") and self.agent_status_lbl.winfo_exists()):
            return
        t = self.ctx.theme
        agent = self.ctx.agent
        if agent is None:
            return
        st = agent.status()
        if st.running:
            total = st.strict + st.relaxed + st.miss
            pct = f"{(100.0 * (st.strict + st.relaxed) / total):.0f}%" if total > 0 else "—"
            act = f" • {st.last_action[:48]}" if st.last_action else ""
            lat = f"{st.ttft_ms:.0f}/{st.e2e_ms:.0f}ms" if st.e2e_ms > 0 else "—"
            txt = (
                f"{st.phase} • T{st.ticks} • ok={pct} ({st.strict}s/{st.relaxed}r/{st.miss}m) • "
                f"{lat} • ctx={st.n_past}{act}"
            )
            clr = t.warn if st.phase in ("PAUSED", "AUTO_PAUSED", "STARTING") else t.success
            self.agent_status_lbl.configure(text=txt, text_color=clr)
        elif st.phase == "ERROR" and st.note:
            self.agent_status_lbl.configure(text=f"ERROR: {st.note}", text_color=t.danger)
        else:
            self.agent_status_lbl.configure(
                text="Idle — select 'EchoSight C++ SWA' below. Live mode starts PAUSED (press F9 in-game to arm, F10 to kill).",
                text_color=t.text_muted,
            )

    def update_telemetry(self, snap: TelemetrySnapshot) -> None:
        """Keep GemPlay switch and status readout aligned with AgentService & Safety Guard."""
        agent_running = bool(self.ctx.agent is not None and self.ctx.agent.is_running)
        if snap.state == "SAFETY GUARD":
            self._stop_swa_runner_async()
            self._refresh_swa_launch_btn()
        if self.gemplay_active_var.get() and not agent_running and snap.state not in ("AGENT_LIVE",):
            self.gemplay_active_var.set(False)
            self.gemplay_switch.configure(text="GemPlay Mode")
            self.ctx.release_busy("GemPlay", publish_idle=False)
        elif agent_running and snap.model_latency_ms > 0 and hasattr(self, "latency_lbl"):
            self.latency_lbl.configure(
                text=f"Agent E2E: {snap.model_latency_ms:5.1f} ms",
                text_color=self.ctx.theme.success if snap.health == "OK" else self.ctx.theme.warn,
            )
        self._refresh_agent_status_lbl()

    def _toggle_gemplay_mode(self) -> None:
        if self.gemplay_active_var.get():
            agent = self.ctx.agent
            if agent is None:
                self.gemplay_active_var.set(False)
                self.ctx.log("[GEMPLAY] AgentService is not attached to this Hub instance.")
                return
            if self._mode_key() != "echosight_runner":
                self.gemplay_active_var.set(False)
                msg = "Switch provider below to 'EchoSight C++ SWA' to run live GemPlay."
                self.agent_status_lbl.configure(text=msg, text_color=self.ctx.theme.warn)
                self.ctx.log(f"[GEMPLAY] {msg}")
                return
            if self._swa_busy:
                self.gemplay_active_var.set(False)
                self.ctx.log("[GEMPLAY] Wait for the SWA server transition to finish before starting.")
                return

            ok_lock, owner = self.ctx.try_acquire_busy("GemPlay")
            if not ok_lock:
                self.gemplay_active_var.set(False)
                self.ctx.log(f"[GEMPLAY] Cannot start while {owner} is active.")
                return

            slug = self._selected_game_slug()
            profile = load_game_profile(slug)
            game_name = profile.game_name if profile is not None else slug
            if not self.ctx.check_online_safety(game_name):
                self.ctx.release_busy("GemPlay", publish_idle=False)
                self.gemplay_active_var.set(False)
                return

            s = self.ctx.settings
            dry_run = bool(self.agent_dry_run_var.get())
            try:
                max_delta = max(1, min(1000, int(self.agent_max_delta_var.get().strip())))
            except ValueError:
                max_delta = 120
            swa_cfg = self._build_swa_config()
            gameplay_tok = min(int(swa_cfg.image_max_tokens), 192)
            hires_tok = max(int(swa_cfg.image_max_tokens), 266)
            log_path = (
                default_agent_log_path(s.raw_data_root, slug)
                if self.agent_log_jsonl_var.get()
                else None
            )
            run_cfg = AgentRunConfig(
                game=slug,
                dry_run=dry_run,
                allow_esc=bool(self.agent_allow_esc_var.get()),
                max_delta=max_delta,
                gameplay_img_tokens=gameplay_tok,
                hires_menu_tokens=hires_tok,
                enable_thought_tiers=bool(self.swa_enable_thoughts_var.get()),
                jsonl_log_path=log_path,
                monitor_idx=s.monitor_idx,
                device_idx=s.device_idx,
                audio_device_name=s.audio_device_name,
                audio_chimes_enabled=bool(s.audio_chimes_enabled),
                online_safety_guard_enabled=bool(s.online_safety_guard_enabled),
                online_safety_custom_blocklist=tuple(s.online_safety_custom_blocklist),
                online_safety_ignored_entries=tuple(s.online_safety_ignored_entries),
                swa_config=swa_cfg,
            )

            with self._swa_lock:
                live_runner = (
                    self._swa_runner if (self._swa_runner and self._swa_runner.is_running) else None
                )

            def _on_stopped() -> None:
                self.ctx.release_busy("GemPlay", publish_idle=False)
                self.ctx.post_ui(
                    lambda: (
                        self.gemplay_active_var.set(False),
                        self.gemplay_switch.configure(text="GemPlay Mode"),
                        self._refresh_agent_status_lbl(),
                    )
                    if self.winfo_exists()
                    else None
                )

            started = agent.start(run_cfg, existing_runner=live_runner, on_stopped=_on_stopped)
            if not started:
                self.ctx.release_busy("GemPlay", publish_idle=False)
                self.gemplay_active_var.set(False)
                self.ctx.log("[GEMPLAY] AgentService is already running.")
                return

            mode_lbl = "Dry-Run Active" if dry_run else "LIVE — F9 Arm / Pause"
            self.gemplay_switch.configure(text=f"GemPlay Mode ({mode_lbl})")
            self._refresh_agent_status_lbl()
        else:
            self._pause_takeover()

    def apply_theme(self, t: ThemePalette) -> None:
        self.live_card.configure(fg_color=t.bg_card, border_color=t.border_card)
        self.ctrl_row.configure(fg_color=t.bg_well, border_color=t.border_subtle)
        self.session_row.configure(fg_color=t.bg_well, border_color=t.border_subtle)
        self.provider_card.configure(fg_color=t.bg_card, border_color=t.border_card)
        self.fields_box.configure(fg_color=t.bg_well, border_color=t.border_subtle)
        self.reflex_badge.configure(fg_color=t.accent_soft_bg)
        self._update_reflex_badge()
        self._refresh_agent_status_lbl()
        self.btn_takeover.configure(fg_color=t.danger_bg, text_color=t.danger_soft_text, border_color=t.danger)
        self.btn_save.configure(fg_color=t.accent, hover_color=t.accent_hover, text_color=t.accent_text)
        self.btn_ping.configure(fg_color=t.bg_btn_secondary, hover_color=t.bg_btn_secondary_hover)
        self.latency_lbl.configure(text_color=t.text_muted)
        self.ping_lbl.configure(text_color=t.text_muted)
        self.mode_seg.configure(
            selected_color=t.tab_selected,
            selected_hover_color=t.accent_hover,
        )

    def _pause_takeover(self) -> None:
        agent_running = bool(self.ctx.agent is not None and self.ctx.agent.is_running)
        was_active = bool(self.gemplay_active_var.get()) or self.ctx.replayer.is_running or agent_running
        self.gemplay_active_var.set(False)
        self.gemplay_switch.configure(text="GemPlay Mode")
        if self.ctx.agent is not None and self.ctx.agent.is_running:
            self.ctx.agent.stop()
        if self.ctx.replayer.is_running:
            self.ctx.replayer.stop()
        # Avoid injecting global OS-poll keyups when completely idle
        released = release_all_active_injectors(force_os_poll=was_active)
        if not agent_running:
            self.ctx.release_busy("GemPlay", publish_idle=True)
        self._refresh_agent_status_lbl()
        self.ctx.log(f"[GEMPLAY] Stop / Human Takeover — released {released} active key/button event(s).")

    def sync_from_settings(self) -> None:
        s = self.ctx.settings
        self.mode_var.set(_MODE_KEY_TO_LABEL.get(s.provider_mode, "Local Server"))
        self.local_url_var.set(s.local_endpoint_url)
        self.local_model_var.set(s.local_model_name)
        self.local_key_var.set(s.local_api_key)
        self.swa_exe_var.set(s.swa_runner_exe or DEFAULT_SWA_RUNNER_EXE)
        self.swa_model_var.set(s.swa_runner_model_path)
        self.swa_device_var.set(s.swa_runner_device or "ROCm1")
        self.swa_img_tok_var.set(str(s.swa_runner_image_max_tokens))
        self.swa_async_mtp_var.set(s.swa_runner_async_mtp)
        self.swa_full_var.set(s.swa_runner_swa_full)
        self.swa_temp_var.set(f"{s.swa_runner_sample_temp:g}")
        self.swa_top_p_var.set(f"{s.swa_runner_sample_top_p:g}")
        self.swa_top_k_var.set(str(s.swa_runner_sample_top_k))
        self.swa_topk1_var.set(s.swa_runner_logits_topk1)
        self.swa_enable_thoughts_var.set(s.swa_runner_enable_thoughts)
        self.api_url_var.set(s.api_base_url)
        self.api_model_var.set(s.api_model_name)
        self.api_key_var.set(s.api_key)
        self.api_env_var.set(s.api_key_env_var)
        self.store_key_var.set(s.store_api_key_in_config)
        self.thinking_var.set(s.enable_thinking)
        self.mtp_var.set(s.mtp_speculative_enabled)
        self._render_fields()
        self._update_reflex_badge()

    def _save(self) -> None:
        s = self.ctx.settings
        mode = self._mode_key()
        local_url = self.local_url_var.get().strip() or s.local_endpoint_url
        api_url = self.api_url_var.get().strip() or s.api_base_url
        try:
            local_norm, _ = validate_endpoint_url(local_url)
            api_norm, _ = validate_endpoint_url(api_url)
        except ValueError as exc:
            self.ping_lbl.configure(text=str(exc)[:80], text_color=self.ctx.theme.danger)
            self.ctx.log(f"[GEMPLAY] Invalid endpoint URL: {exc}")
            return
        safe_local_url = redact_url(local_norm).rstrip("/")
        safe_api_url = redact_url(api_norm).rstrip("/")
        self.local_url_var.set(safe_local_url)
        self.api_url_var.set(safe_api_url)
        s.provider_mode = mode
        s.local_endpoint_url = safe_local_url
        s.local_model_name = self.local_model_var.get().strip() or s.local_model_name
        s.local_api_key = self.local_key_var.get().strip()
        s.swa_runner_exe = self.swa_exe_var.get().strip() or DEFAULT_SWA_RUNNER_EXE
        s.swa_runner_model_path = self.swa_model_var.get().strip()
        s.swa_runner_device = self.swa_device_var.get().strip() or "ROCm1"
        try:
            s.swa_runner_image_max_tokens = int(self.swa_img_tok_var.get().strip())
        except ValueError:
            s.swa_runner_image_max_tokens = 192
        s.swa_runner_async_mtp = bool(self.swa_async_mtp_var.get())
        s.swa_runner_swa_full = bool(self.swa_full_var.get())
        try:
            s.swa_runner_sample_temp = max(0.0, min(2.0, float(self.swa_temp_var.get().strip() or "0")))
        except ValueError:
            s.swa_runner_sample_temp = 0.0
        try:
            s.swa_runner_sample_top_p = max(0.01, min(1.0, float(self.swa_top_p_var.get().strip() or "0.95")))
        except ValueError:
            s.swa_runner_sample_top_p = 0.95
        try:
            s.swa_runner_sample_top_k = max(0, min(256, int(self.swa_top_k_var.get().strip() or "40")))
        except ValueError:
            s.swa_runner_sample_top_k = 40
        s.swa_runner_logits_topk1 = bool(self.swa_topk1_var.get())
        s.swa_runner_enable_thoughts = bool(self.swa_enable_thoughts_var.get())
        self.swa_temp_var.set(f"{s.swa_runner_sample_temp:g}")
        self.swa_top_p_var.set(f"{s.swa_runner_sample_top_p:g}")
        self.swa_top_k_var.set(str(s.swa_runner_sample_top_k))
        s.api_base_url = safe_api_url
        s.api_model_name = self.api_model_var.get().strip() or s.api_model_name
        s.api_key = self.api_key_var.get().strip()
        s.api_key_env_var = self.api_env_var.get().strip() or "ECHOSIGHT_API_KEY"
        s.store_api_key_in_config = bool(self.store_key_var.get())
        s.enable_thinking = bool(self.thinking_var.get())
        s.mtp_speculative_enabled = bool(self.mtp_var.get())
        self.ctx.save_settings()
        self.ctx.sync_tabs()
        self._update_reflex_badge()
        self.ctx.log(f"[GEMPLAY] Saved provider config ({s.provider_mode}).")

    def _resolve_draft_endpoint(self) -> tuple[str, str]:
        """Read current draft widget values without implicitly saving to disk."""
        mode = self._mode_key()
        if mode == "openai_compatible":
            raw_url = self.api_url_var.get().strip()
            key = self.api_key_var.get().strip()
            env_name = self.api_env_var.get().strip()
            if env_name.upper() == "ECHOSIGHT_LOCAL_API_KEY":
                self.ctx.log("[GEMPLAY] Ignoring ECHOSIGHT_LOCAL_API_KEY for cloud endpoint.")
                env_name = ""
            if not key and env_name:
                key = os.environ.get(env_name, "").strip()
            if not key and (not env_name or env_name == "OPENAI_API_KEY"):
                key = os.environ.get("OPENAI_API_KEY", "").strip()
            return raw_url, key

        raw_url = self.local_url_var.get().strip()
        key = self.local_key_var.get().strip()
        if not key:
            key = os.environ.get("ECHOSIGHT_LOCAL_API_KEY", "").strip()
        return raw_url, key

    def _ping(self) -> None:
        t = self.ctx.theme
        if self._mode_key() == "echosight_runner":
            self._ping_swa_runner()
            return
        raw_url, api_key = self._resolve_draft_endpoint()
        try:
            base_url, insecure_remote_http = validate_endpoint_url(raw_url)
        except ValueError as exc:
            self.ping_lbl.configure(text=str(exc)[:68], text_color=t.danger)
            self.ctx.log(f"[GEMPLAY] Rejected invalid endpoint URL: {exc}")
            return

        if insecure_remote_http and api_key:
            self.ping_lbl.configure(
                text="Blocked: refusing to send API key over non-local http://",
                text_color=t.danger,
            )
            self.ctx.log(
                f"[GEMPLAY] Blocked insecure remote http:// request with API key to {redact_url(base_url)}"
            )
            return

        url = f"{base_url}/models"
        safe_url = redact_url(url)
        self.btn_ping.configure(state="disabled")
        self.ping_lbl.configure(text=f"Checking {safe_url}...", text_color=t.warn)

        def _worker() -> None:
            t0 = time.perf_counter()
            try:
                import httpx

                headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
                resp = httpx.get(url, headers=headers, timeout=4.0)
                rtt_ms = (time.perf_counter() - t0) * 1000.0
                if resp.status_code < 300:
                    txt, status_key = f"Healthy (HTTP {resp.status_code})", "ok"
                else:
                    txt, status_key = f"HTTP {resp.status_code} — verify URL / API key", "warn"
                lat_txt = f"Endpoint Ping: {rtt_ms:5.1f} ms"
            except Exception as exc:
                txt, status_key = f"Unreachable ({type(exc).__name__})", "muted"
                lat_txt = "Endpoint Ping: — ms (offline)"

            self.ctx.log(f"[GEMPLAY] Health check {safe_url} -> {txt}")
            self.ctx.post_ui(
                lambda a=txt, b=status_key, c=lat_txt: (
                    self._set_ping_ui(a, b, c) if self.winfo_exists() else None
                )
            )

        threading.Thread(target=_worker, name="EchoSightAgentPing", daemon=True).start()

    def _browse_swa_model(self) -> None:
        chosen = filedialog.askopenfilename(
            title="Select Gemma 4 12B GGUF Model",
            filetypes=[("GGUF models", "*.gguf"), ("All files", "*.*")],
        )
        if chosen:
            self.swa_model_var.set(chosen)
            self._save()

    def _build_swa_config(self) -> SWARunnerConfig:
        s = self.ctx.settings
        try:
            img_tok = int(self.swa_img_tok_var.get().strip())
        except ValueError:
            img_tok = 192
        try:
            sample_temp = max(0.0, min(2.0, float(self.swa_temp_var.get().strip() or "0")))
        except ValueError:
            sample_temp = 0.0
        try:
            sample_top_p = max(0.01, min(1.0, float(self.swa_top_p_var.get().strip() or "0.95")))
        except ValueError:
            sample_top_p = 0.95
        try:
            sample_top_k = max(0, min(256, int(self.swa_top_k_var.get().strip() or "40")))
        except ValueError:
            sample_top_k = 40
        return SWARunnerConfig(
            runner_exe=self.swa_exe_var.get().strip() or DEFAULT_SWA_RUNNER_EXE,
            model_path=self.swa_model_var.get().strip(),
            mmproj_path=s.swa_runner_mmproj_path,
            mtp_path=s.swa_runner_mtp_path,
            device=self.swa_device_var.get().strip() or "ROCm1",
            image_max_tokens=img_tok,
            mtp_enabled=bool(self.mtp_var.get()),
            mtp_n_max=s.swa_runner_mtp_n_max,
            async_mtp=bool(self.swa_async_mtp_var.get()),
            swa_full=bool(self.swa_full_var.get()),
            sample_temp=sample_temp,
            sample_top_p=sample_top_p,
            sample_top_k=sample_top_k,
            logits_topk1=bool(self.swa_topk1_var.get()),
        )

    def _is_swa_running(self) -> bool:
        with self._swa_lock:
            return self._swa_runner is not None and self._swa_runner.is_running

    def _stop_swa_runner_sync(self) -> bool:
        if self.ctx.agent is not None and self.ctx.agent.is_running:
            self.ctx.agent.stop()
            self.ctx.agent.join(timeout=4.0)
        with self._swa_lock:
            self._swa_generation += 1
            runner = self._swa_runner
            self._swa_runner = None
        if runner is not None:
            runner.close()
            return True
        return False

    def _stop_swa_runner_async(self) -> bool:
        """Cancel any pending SWA launch, stop AgentService, and close runner off the Tk thread."""
        agent = self.ctx.agent
        if agent is not None and agent.is_running:
            agent.stop()
        with self._swa_lock:
            self._swa_generation += 1
            runner = self._swa_runner
            self._swa_runner = None
        if runner is not None or (agent is not None and agent.is_running):
            def _bg_close() -> None:
                if agent is not None and agent.is_running:
                    agent.join(timeout=4.0)
                if runner is not None:
                    runner.close()

            threading.Thread(target=_bg_close, name="EchoSightSWASafetyStop", daemon=True).start()
            return True
        return False

    def destroy(self) -> None:
        try:
            atexit.unregister(self._atexit_cb)
        except Exception:
            pass
        self._stop_swa_runner_sync()
        super().destroy()

    def _refresh_swa_launch_btn(self) -> None:
        if not (hasattr(self, "btn_swa_toggle") and self.btn_swa_toggle.winfo_exists()):
            return
        t = self.ctx.theme
        if self._swa_busy:
            self.btn_swa_toggle.configure(state="disabled")
            return
        self.btn_swa_toggle.configure(state="normal")
        if self._is_swa_running():
            self.btn_swa_toggle.configure(
                text="■ Stop SWA Server",
                fg_color=t.danger_bg,
                hover_color="#7f1d1d",
                text_color=t.danger_soft_text,
            )
        else:
            self.btn_swa_toggle.configure(
                text="▶ Launch SWA Server",
                fg_color=t.success,
                hover_color="#059669",
                text_color="#06131f",
            )

    def _toggle_swa_server(self) -> None:
        if self._swa_busy:
            return
        t = self.ctx.theme
        if self._is_swa_running():
            self._swa_busy = True
            self._refresh_swa_launch_btn()
            self.ping_lbl.configure(text="Stopping SWA server...", text_color=t.warn)

            def _stop_worker() -> None:
                self._stop_swa_runner_sync()
                self._swa_busy = False
                self.ctx.log("[GEMPLAY] Stopped EchoSight C++ SWA Runner.")
                self.ctx.post_ui(
                    lambda: (
                        self._refresh_swa_launch_btn(),
                        self._set_ping_ui("SWA Server Stopped", "muted", "SWA Tick: — ms (stopped)"),
                    )
                    if self.winfo_exists()
                    else None
                )

            threading.Thread(target=_stop_worker, name="EchoSightSWAStop", daemon=True).start()
            return

        if not self.ctx.check_online_safety(None):
            return

        cfg = self._build_swa_config()
        with self._swa_lock:
            launch_gen = self._swa_generation
        self._swa_busy = True
        self._refresh_swa_launch_btn()
        self.btn_ping.configure(state="disabled")
        mtp_mode = "Async MTP" if (cfg.mtp_enabled and cfg.async_mtp) else ("Sync MTP" if cfg.mtp_enabled else "No MTP")
        self.ping_lbl.configure(
            text=f"Launching SWA server ({cfg.device} • img={cfg.image_max_tokens} • {mtp_mode})...",
            text_color=t.warn,
        )

        def _start_worker() -> None:
            runner: EchoSightSWARunner | None = None
            try:
                runner = EchoSightSWARunner(cfg)
                slug = self._selected_game_slug()
                profile = load_game_profile(slug)
                sys_prompt = build_stateful_zone_a_prompt(
                    profile,
                    fallback_game=profile.game_name if profile is not None else slug,
                    include_zeroshot_examples=False,
                )
                init_res = runner.init_zone_a(sys_prompt)
                if not init_res.get("ok"):
                    raise RuntimeError(f"INIT failed: {init_res.get('error', 'unknown')}")
                cancelled = False
                with self._swa_lock:
                    if self._swa_generation != launch_gen:
                        cancelled = True
                    else:
                        self._swa_runner = runner
                        runner = None  # ownership transferred
                if cancelled:
                    txt = "SWA Launch Cancelled (Safety Guard / Shutdown)"
                    lat_txt = "SWA Tick: — ms (stopped)"
                    status_key = "muted"
                else:
                    with self._swa_lock:
                        info = self._swa_runner.ready_info if self._swa_runner is not None else {}
                    load_s = float(info.get("load_ms", 0.0)) / 1000.0
                    txt = f"SWA Running ({cfg.device} • {mtp_mode} • loaded {load_s:.1f}s)"
                    lat_txt = f"SWA Ready ({cfg.device})"
                    status_key = "ok"
            except Exception as exc:
                txt = f"Launch Error: {str(exc)[:68]}"
                lat_txt = "SWA Tick: — ms (error)"
                status_key = "muted"
            finally:
                if runner is not None:
                    runner.close()

            self._swa_busy = False
            self.ctx.log(f"[GEMPLAY] {txt}")
            self.ctx.post_ui(
                lambda a=txt, b=status_key, c=lat_txt: (
                    self._refresh_swa_launch_btn(),
                    self._set_ping_ui(a, b, c),
                )
                if self.winfo_exists()
                else None
            )

        threading.Thread(target=_start_worker, name="EchoSightSWAStart", daemon=True).start()

    def _ping_swa_runner(self) -> None:
        t = self.ctx.theme
        self.btn_ping.configure(state="disabled")

        if self.ctx.agent is not None and self.ctx.agent.is_running:
            self.ping_lbl.configure(text="Ping paused while GemPlay is running", text_color=t.warn)
            self.btn_ping.configure(state="normal")
            return

        with self._swa_lock:
            live_runner = self._swa_runner if (self._swa_runner and self._swa_runner.is_running) else None

        if live_runner is not None:
            self.ping_lbl.configure(text="Pinging running SWA server...", text_color=t.warn)

            def _ping_live() -> None:
                t0 = time.perf_counter()
                try:
                    pg = live_runner.ping()
                    rtt = (time.perf_counter() - t0) * 1000.0
                    mtp_tag = "Async MTP" if pg.get("async_mtp") else f"Sync MTP({pg.get('mtp_n_max', 0)})"
                    txt = (
                        f"Healthy • {mtp_tag} • img={pg.get('img_max_tok')} • "
                        f"n_past={pg.get('n_past')}/{pg.get('n_ctx')}"
                    )
                    lat_txt = f"SWA Ping: {rtt:4.1f} ms"
                    status_key = "ok"
                except Exception as exc:
                    txt = f"SWA Ping Error: {str(exc)[:68]}"
                    lat_txt = "SWA Ping: — ms (error)"
                    status_key = "muted"

                self.ctx.log(f"[GEMPLAY] SWA health check -> {txt}")
                self.ctx.post_ui(
                    lambda a=txt, b=status_key, c=lat_txt: (
                        self._refresh_swa_launch_btn(),
                        self._set_ping_ui(a, b, c),
                    )
                    if self.winfo_exists()
                    else None
                )

            threading.Thread(target=_ping_live, name="EchoSightSWAPing", daemon=True).start()
            return

        if self._swa_busy or not self.ctx.check_online_safety(None):
            self.btn_ping.configure(state="normal")
            return

        cfg = self._build_swa_config()
        self._swa_busy = True
        self._refresh_swa_launch_btn()
        self.ping_lbl.configure(text=f"Running one-shot SWA check on {cfg.device}...", text_color=t.warn)

        def _worker() -> None:
            try:
                res = run_swa_smoke_check(cfg)
                tk_res = res["tick"]
                ttft = float(tk_res.get("ttft_ms", 0.0))
                e2e = float(tk_res.get("e2e_ms", 0.0))
                tps = float(tk_res.get("tok_s", 0.0))
                txt = f"SWA OK • TTFT {ttft:.0f} ms • E2E {e2e:.0f} ms ({tps:.0f} t/s)"
                lat_txt = f"SWA Tick: {e2e:5.1f} ms"
                status_key = "ok"
            except Exception as exc:
                txt = f"SWA Error: {str(exc)[:68]}"
                lat_txt = "SWA Tick: — ms (error)"
                status_key = "muted"
            finally:
                self._swa_busy = False

            self.ctx.log(f"[GEMPLAY] SWA smoke check -> {txt}")
            self.ctx.post_ui(
                lambda a=txt, b=status_key, c=lat_txt: (
                    self._refresh_swa_launch_btn(),
                    self._set_ping_ui(a, b, c),
                )
                if self.winfo_exists()
                else None
            )

        threading.Thread(target=_worker, name="EchoSightSWAPing", daemon=True).start()

    def _set_ping_ui(self, txt: str, status_key: str, lat_txt: str) -> None:
        t = self.ctx.theme
        clr_map = {"ok": t.success, "warn": t.warn, "muted": t.text_muted}
        clr = clr_map.get(status_key, t.text_muted)
        self.btn_ping.configure(state="normal")
        self.ping_lbl.configure(text=txt, text_color=clr)
        self.latency_lbl.configure(text=lat_txt, text_color=clr)
