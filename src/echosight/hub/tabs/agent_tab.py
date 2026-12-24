"""Tab 5: GemPlay (Live Agent) — Gemma 4 12B Unified / OpenAI-Compatible Runner & Controls."""

from __future__ import annotations

import os
import threading
import time
import tkinter as tk

import customtkinter as ctk

from echosight.config import redact_url, validate_endpoint_url
from echosight.hub.tabs.base import HubContext
from echosight.hub.theme import ThemePalette
from echosight.services.telemetry import TelemetrySnapshot
from echosight.swa_runner import (
    DEFAULT_SWA_RUNNER_EXE,
    SWA_IMAGE_TOKEN_PRESETS,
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
        self.swa_full_var = tk.BooleanVar(value=s.swa_runner_swa_full)
        self.api_url_var = tk.StringVar(value=s.api_base_url)
        self.api_model_var = tk.StringVar(value=s.api_model_name)
        self.api_key_var = tk.StringVar(value=s.api_key)
        self.show_key_var = tk.BooleanVar(value=False)
        self.api_env_var = tk.StringVar(value=s.api_key_env_var)
        self.store_key_var = tk.BooleanVar(value=s.store_api_key_in_config)
        self.thinking_var = tk.BooleanVar(value=s.enable_thinking)
        self.mtp_var = tk.BooleanVar(value=s.mtp_speculative_enabled)
        self.gemplay_active_var = tk.BooleanVar(value=False)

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
            top_row, text="GemPlay // Live Agent Runner (Milestone 5 Stub)", font=ctk.CTkFont(size=15, weight="bold")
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
            text="GemPlay Mode (Stub — M5 not active yet)",
            variable=self.gemplay_active_var,
            font=ctk.CTkFont(size=12, weight="bold"),
            progress_color=t.success,
            command=self._toggle_gemplay_mode,
        )
        self.gemplay_switch.pack(side="left", padx=14, pady=10)

        self.btn_takeover = ctk.CTkButton(
            self.ctrl_row,
            text="⏸  Pause / Take Over (F10)",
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
        if hasattr(self, "btn_ping") and self.btn_ping.winfo_exists():
            self.btn_ping.configure(
                text="Test SWA Runner (ROCm)" if mode == "echosight_runner" else "Health Check (/v1/models)"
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
                width=420,
            ).grid(row=1, column=1, columnspan=2, pady=4, sticky="ew")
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
                text="--swa-full (OFF = 1024-tok ring buffer)",
                variable=self.swa_full_var,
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
        mtp = "ON" if self.mtp_var.get() else "OFF"
        clr = t.accent if not self.thinking_var.get() else t.warn
        self.reflex_badge.configure(text=f"Reflex: enable_thinking={think} • MTP {mtp}", text_color=clr)

    def update_telemetry(self, snap: TelemetrySnapshot) -> None:
        """Reset GemPlay stub switch if F10 or Safety Guard returned state to IDLE/SAFETY GUARD (P1-8)."""
        if self.gemplay_active_var.get() and snap.state not in ("AGENT_LIVE",):
            self.gemplay_active_var.set(False)
            self.gemplay_switch.configure(text="GemPlay Mode (Stub — M5 not active yet)")
            self.ctx.release_busy("GemPlay", publish_idle=False)

    def _toggle_gemplay_mode(self) -> None:
        if self.gemplay_active_var.get():
            ok_lock, owner = self.ctx.try_acquire_busy("GemPlay")
            if not ok_lock:
                self.gemplay_active_var.set(False)
                self.ctx.log(f"[GEMPLAY] Cannot arm while {owner} is active.")
                return
            if not self.ctx.check_online_safety(None):
                self.ctx.release_busy("GemPlay", publish_idle=False)
                self.gemplay_active_var.set(False)
                return
            self.gemplay_switch.configure(text="GemPlay Mode (Stub Armed — M5 preview)")
            self.ctx.telemetry.publish(
                TelemetrySnapshot(
                    state="AGENT_LIVE",
                    health="OK",
                    health_note="GemPlay stub armed",
                )
            )
            self.ctx.log("[GEMPLAY] GemPlay Mode stub armed (Milestone 5 closed-loop runner not active yet).")
        else:
            self._pause_takeover()

    def apply_theme(self, t: ThemePalette) -> None:
        self.live_card.configure(fg_color=t.bg_card, border_color=t.border_card)
        self.ctrl_row.configure(fg_color=t.bg_well, border_color=t.border_subtle)
        self.provider_card.configure(fg_color=t.bg_card, border_color=t.border_card)
        self.fields_box.configure(fg_color=t.bg_well, border_color=t.border_subtle)
        self.reflex_badge.configure(fg_color=t.accent_soft_bg)
        self._update_reflex_badge()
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
        was_active = bool(self.gemplay_active_var.get()) or self.ctx.replayer.is_running
        self.gemplay_active_var.set(False)
        self.gemplay_switch.configure(text="GemPlay Mode (Stub — M5 not active yet)")
        if self.ctx.replayer.is_running:
            self.ctx.replayer.stop()
        # Avoid injecting global OS-poll keyups when completely idle
        released = release_all_active_injectors(force_os_poll=was_active)
        self.ctx.release_busy("GemPlay", publish_idle=True)
        self.ctx.log(f"[GEMPLAY] Paused / Human Takeover — released {released} active key/button event(s).")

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
        self.swa_full_var.set(s.swa_runner_swa_full)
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
        s.swa_runner_swa_full = bool(self.swa_full_var.get())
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

    def _ping_swa_runner(self) -> None:
        t = self.ctx.theme
        s = self.ctx.settings
        try:
            img_tok = int(self.swa_img_tok_var.get().strip())
        except ValueError:
            img_tok = 192
        cfg = SWARunnerConfig(
            runner_exe=self.swa_exe_var.get().strip() or DEFAULT_SWA_RUNNER_EXE,
            model_path=self.swa_model_var.get().strip(),
            mmproj_path=s.swa_runner_mmproj_path,
            mtp_path=s.swa_runner_mtp_path,
            device=self.swa_device_var.get().strip() or "ROCm1",
            image_max_tokens=img_tok,
            mtp_enabled=bool(self.mtp_var.get()),
            mtp_n_max=s.swa_runner_mtp_n_max,
            swa_full=bool(self.swa_full_var.get()),
        )
        self.btn_ping.configure(state="disabled")
        self.ping_lbl.configure(text=f"Running SWA smoke check on {cfg.device}...", text_color=t.warn)

        def _worker() -> None:
            try:
                res = run_swa_smoke_check(cfg)
                tk_res = res["tick"]
                ttft = float(tk_res.get("ttft_ms", 0.0))
                e2e = float(tk_res.get("e2e_ms", 0.0))
                tps = float(tk_res.get("tok_s", 0.0))
                txt = f"SWA Ready • TTFT {ttft:.0f} ms • E2E {e2e:.0f} ms ({tps:.0f} t/s)"
                lat_txt = f"SWA Tick: {e2e:5.1f} ms"
                status_key = "ok"
            except Exception as exc:
                txt = f"SWA Error: {str(exc)[:68]}"
                lat_txt = "SWA Tick: — ms (error)"
                status_key = "muted"

            self.ctx.log(f"[GEMPLAY] SWA runner check -> {txt}")
            self.ctx.post_ui(
                lambda a=txt, b=status_key, c=lat_txt: (
                    self._set_ping_ui(a, b, c) if self.winfo_exists() else None
                )
            )

        threading.Thread(target=_worker, name="EchoSightSWAPing", daemon=True).start()

    def _set_ping_ui(self, txt: str, status_key: str, lat_txt: str) -> None:
        t = self.ctx.theme
        clr_map = {"ok": t.success, "warn": t.warn, "muted": t.text_muted}
        clr = clr_map.get(status_key, t.text_muted)
        self.btn_ping.configure(state="normal")
        self.ping_lbl.configure(text=txt, text_color=clr)
        self.latency_lbl.configure(text=lat_txt, text_color=clr)
