"""Tab 4: Streaming Dataset Formatter (Control Baseline + Optional Distill Merge)."""

from __future__ import annotations

import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox

import customtkinter as ctk

from echosight.format_dataset import format_dataset
from echosight.hub.tabs.base import HubContext
from echosight.hub.theme import ThemePalette
from echosight.services.telemetry import TelemetrySnapshot


class FormatterTab(ctk.CTkFrame):
    """Converts raw 1440p/WASAPI captures into clean Control-baseline datasets."""

    def __init__(self, master: ctk.CTkBaseClass, ctx: HubContext) -> None:
        super().__init__(master, fg_color="transparent")
        self.ctx = ctx
        self._running = False
        self._cancel_event = threading.Event()

        self.src_var = tk.StringVar(value=ctx.settings.raw_data_root)
        self.distill_var = tk.StringVar(value="")
        self.out_var = tk.StringVar(value=ctx.settings.formatted_data_root)
        self.width_var = tk.StringVar(value="1280")
        self.height_var = tk.StringVar(value="720")
        self.skip_stale_var = tk.BooleanVar(value=True)
        self.distill_only_var = tk.BooleanVar(value=False)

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
            pad,
            text="Dataset Formatter — Final Training Package (Raw → 720p + 16 kHz Mono)",
            font=ctk.CTkFont(size=15, weight="bold"),
        ).pack(anchor="w", pady=(0, 4))
        ctk.CTkLabel(
            pad,
            text="Run standalone on raw captures for Control-baseline training, or attach a Distill folder to merge <thought> annotations before training.",
            text_color=t.text_muted,
        ).pack(anchor="w", pady=(0, 14))

        r1 = ctk.CTkFrame(pad, fg_color="transparent")
        r1.pack(fill="x", pady=(0, 8))
        ctk.CTkLabel(r1, text="Raw Source Folder:", width=155, anchor="w").pack(side="left")
        ctk.CTkEntry(r1, textvariable=self.src_var).pack(side="left", fill="x", expand=True, padx=(0, 8))
        self.btn_browse_src = ctk.CTkButton(
            r1,
            text="Browse",
            width=85,
            fg_color=t.bg_btn_secondary,
            hover_color=t.bg_btn_secondary_hover,
            command=lambda: self._pick(self.src_var),
        )
        self.btn_browse_src.pack(side="right")

        r_dst = ctk.CTkFrame(pad, fg_color="transparent")
        r_dst.pack(fill="x", pady=(0, 8))
        ctk.CTkLabel(r_dst, text="Distill Folder (Optional):", width=155, anchor="w").pack(side="left")
        ctk.CTkEntry(
            r_dst,
            textvariable=self.distill_var,
            placeholder_text="Single-session distill/ or Hopper pass2_final/ (blank = Control-baseline only)",
        ).pack(side="left", fill="x", expand=True, padx=(0, 8))
        self.btn_clear_distill = ctk.CTkButton(
            r_dst,
            text="Clear",
            width=60,
            fg_color=t.bg_btn_secondary,
            hover_color=t.bg_btn_secondary_hover,
            command=lambda: self.distill_var.set(""),
        )
        self.btn_clear_distill.pack(side="right")
        self.btn_browse_distill = ctk.CTkButton(
            r_dst,
            text="Browse",
            width=85,
            fg_color=t.bg_btn_secondary,
            hover_color=t.bg_btn_secondary_hover,
            command=lambda: self._pick(self.distill_var),
        )
        self.btn_browse_distill.pack(side="right", padx=(0, 6))

        r2 = ctk.CTkFrame(pad, fg_color="transparent")
        r2.pack(fill="x", pady=(0, 12))
        ctk.CTkLabel(r2, text="Output Folder:", width=155, anchor="w").pack(side="left")
        ctk.CTkEntry(r2, textvariable=self.out_var).pack(side="left", fill="x", expand=True, padx=(0, 8))
        self.btn_browse_out = ctk.CTkButton(
            r2,
            text="Browse",
            width=85,
            fg_color=t.bg_btn_secondary,
            hover_color=t.bg_btn_secondary_hover,
            command=lambda: self._pick(self.out_var),
        )
        self.btn_browse_out.pack(side="right")

        r3 = ctk.CTkFrame(pad, fg_color="transparent")
        r3.pack(fill="x", pady=(0, 10))
        ctk.CTkLabel(r3, text="Model Resolution:").pack(side="left", padx=(0, 8))
        ctk.CTkEntry(r3, textvariable=self.width_var, width=68).pack(side="left")
        ctk.CTkLabel(r3, text="×").pack(side="left", padx=6)
        ctk.CTkEntry(r3, textvariable=self.height_var, width=68).pack(side="left", padx=(0, 18))
        self.audio_target_lbl = ctk.CTkLabel(
            r3, text="Audio Target: 200 ms • 16 kHz Mono PCM WAV", text_color=t.text_muted
        )
        self.audio_target_lbl.pack(side="left")

        r4 = ctk.CTkFrame(pad, fg_color="transparent")
        r4.pack(fill="x", pady=(0, 14))
        ctk.CTkSwitch(
            r4, text="Skip stale DXGI frames (recommended)", variable=self.skip_stale_var
        ).pack(side="left", padx=(0, 20))
        ctk.CTkSwitch(
            r4, text="Distilled rows only (skip unannotated windows)", variable=self.distill_only_var
        ).pack(side="left")

        self.bar = ctk.CTkFrame(
            pad, fg_color=t.bg_well, corner_radius=8, border_width=1, border_color=t.border_subtle
        )
        self.bar.pack(fill="x", pady=(0, 10))
        self.btn_run = ctk.CTkButton(
            self.bar,
            text="⚙  Build Training Dataset",
            fg_color=t.accent,
            hover_color=t.accent_hover,
            text_color=t.accent_text,
            height=38,
            width=210,
            font=ctk.CTkFont(size=13, weight="bold"),
            command=self._start_format,
        )
        self.btn_run.pack(side="left", padx=12, pady=10)

        self.btn_cancel = ctk.CTkButton(
            self.bar, text="Cancel", width=90, height=38, fg_color=t.danger_bg, state="disabled", command=self._cancel
        )
        self.btn_cancel.pack(side="left", padx=(0, 10), pady=10)

        self.btn_open_out = ctk.CTkButton(
            self.bar,
            text="Open Output Folder",
            height=38,
            fg_color=t.bg_btn_secondary,
            hover_color=t.bg_btn_secondary_hover,
            command=self._open_output_folder,
        )
        self.btn_open_out.pack(side="right", padx=12, pady=10)

        self.progress_bar = ctk.CTkProgressBar(pad, height=8, progress_color=t.accent)
        self.progress_bar.pack(fill="x", pady=(0, 4))
        self.progress_bar.set(0.0)
        self.progress_lbl = ctk.CTkLabel(pad, text="Ready", text_color=t.text_muted, font=ctk.CTkFont(size=11))
        self.progress_lbl.pack(anchor="w")

    def apply_theme(self, t: ThemePalette) -> None:
        self.card.configure(fg_color=t.bg_card, border_color=t.border_card)
        self.bar.configure(fg_color=t.bg_well, border_color=t.border_subtle)
        self.btn_run.configure(fg_color=t.accent, hover_color=t.accent_hover, text_color=t.accent_text)
        self.btn_cancel.configure(fg_color=t.danger_bg)
        self.btn_open_out.configure(fg_color=t.bg_btn_secondary, hover_color=t.bg_btn_secondary_hover)
        self.btn_clear_distill.configure(fg_color=t.bg_btn_secondary, hover_color=t.bg_btn_secondary_hover)
        for btn in (self.btn_browse_src, self.btn_browse_distill, self.btn_browse_out):
            btn.configure(fg_color=t.bg_btn_secondary, hover_color=t.bg_btn_secondary_hover)
        self.progress_bar.configure(progress_color=t.accent)
        self.progress_lbl.configure(text_color=t.text_muted)
        self.audio_target_lbl.configure(text_color=t.text_muted)

    def sync_from_settings(self) -> None:
        """Preserve custom Send-to-Formatter handoff paths unless user is still on previous root defaults (H-20)."""
        cur_src = self.src_var.get().strip()
        cur_out = self.out_var.get().strip()
        prev_raw = getattr(self, "_last_synced_raw_root", None)
        prev_fmt = getattr(self, "_last_synced_fmt_root", None)
        if not cur_src or (prev_raw is not None and cur_src == prev_raw):
            self.src_var.set(self.ctx.settings.raw_data_root)
        if not cur_out or (prev_fmt is not None and cur_out == prev_fmt):
            self.out_var.set(self.ctx.settings.formatted_data_root)
        self._last_synced_raw_root = self.ctx.settings.raw_data_root
        self._last_synced_fmt_root = self.ctx.settings.formatted_data_root

    def set_sources(self, raw_dir: Path, distill_dir: Path | None = None) -> None:
        """Populate raw source and optional distill directory handed off from DistillTab."""
        self.src_var.set(str(raw_dir))
        self.distill_var.set(str(distill_dir) if distill_dir is not None else "")
        if distill_dir is not None:
            suggested_out = Path(self.ctx.settings.formatted_data_root) / "packaged" / raw_dir.name
            self.out_var.set(str(suggested_out))

    def _open_output_folder(self) -> None:
        try:
            self.ctx.open_folder(Path(self.out_var.get()))
        except OSError as exc:
            self.ctx.log(f"[FMT] Could not open output folder: {exc}")

    def _pick(self, var: tk.StringVar) -> None:
        chosen = filedialog.askdirectory(initialdir=var.get())
        if chosen:
            var.set(chosen)

    def cancel(self) -> None:
        self._cancel_event.set()

    def _cancel(self) -> None:
        self._cancel_event.set()
        self.progress_lbl.configure(text="Cancelling...")

    def _start_format(self) -> None:
        if self._running:
            return
        ok_lock, owner = self.ctx.try_acquire_busy("Formatter")
        if not ok_lock:
            messagebox.showwarning(
                "Another Task Active",
                f"Stop active {owner} before formatting datasets.",
            )
            return
        raw_dir = Path(self.src_var.get().strip())
        out_dir = Path(self.out_var.get().strip())
        distill_str = self.distill_var.get().strip()
        distill_dir = Path(distill_str) if distill_str else None
        skip_stale = bool(self.skip_stale_var.get())
        distill_only = bool(self.distill_only_var.get())
        if not raw_dir.exists():
            self.ctx.release_busy("Formatter", publish_idle=False)
            messagebox.showwarning("Missing Source", f"Raw folder does not exist:\n{raw_dir}")
            return
        if distill_dir is not None and not distill_dir.exists():
            self.ctx.release_busy("Formatter", publish_idle=False)
            messagebox.showwarning("Missing Distill Folder", f"Distill folder does not exist:\n{distill_dir}")
            return
        if distill_only and distill_dir is None:
            self.ctx.release_busy("Formatter", publish_idle=False)
            messagebox.showwarning(
                "Missing Distill Folder",
                "Select a Distill Folder or turn off 'Distilled rows only'.",
            )
            return
        try:
            w, h = int(self.width_var.get()), int(self.height_var.get())
        except ValueError:
            self.ctx.release_busy("Formatter", publish_idle=False)
            messagebox.showerror("Invalid Resolution", "Width and height must be integers.")
            return
        if w < 160 or h < 90:
            self.ctx.release_busy("Formatter", publish_idle=False)
            messagebox.showerror("Invalid Resolution", "Target width must be >= 160 and height >= 90.")
            return

        self._running = True
        self._cancel_event.clear()
        self.btn_run.configure(state="disabled")
        self.btn_cancel.configure(state="normal")
        self.progress_bar.set(0.0)
        self.ctx.telemetry.publish(TelemetrySnapshot(state="FORMATTING", health="OK", health_note="Formatting..."))
        self.ctx.log(f"[FMT] Formatting {raw_dir} -> {out_dir}")

        def _on_prog(idx: int, total: int, label: str) -> None:
            frac = idx / max(1, total)
            self.ctx.post_ui(
                lambda f=frac, txt=f"[{idx}/{total}] {label}": (
                    self._set_progress(f, txt) if self.winfo_exists() else None
                )
            )

        def _worker() -> None:
            try:
                manifest = format_dataset(
                    raw_dir=raw_dir,
                    out_dir=out_dir,
                    width=w,
                    height=h,
                    jpeg_quality=int(self.ctx.settings.jpeg_quality),
                    on_progress=_on_prog,
                    cancel_event=self._cancel_event,
                    skip_stale_dxgi=skip_stale,
                    distill_dir=distill_dir,
                    distill_only=distill_only,
                )
                msg = "Cancelled (previous manifest preserved)" if self._cancel_event.is_set() else f"Completed: {manifest}"
                final_frac = 1.0 if not self._cancel_event.is_set() else 0.0
                self.ctx.log(f"[FMT] {msg}")
                self.ctx.post_ui(
                    lambda m=msg, f=final_frac: self._set_progress(f, m) if self.winfo_exists() else None
                )
            except Exception as exc:
                err_msg = f"Error: {exc}"
                self.ctx.log(f"[ERROR] Formatter failed: {exc}")
                self.ctx.post_ui(
                    lambda m=err_msg: self._set_progress(0.0, m) if self.winfo_exists() else None
                )
            finally:
                self.ctx.release_busy("Formatter")
                self.ctx.post_ui(lambda: self._on_finished() if self.winfo_exists() else None)

        threading.Thread(target=_worker, name="EchoSightFormatter", daemon=True).start()

    def _set_progress(self, frac: float, text: str) -> None:
        self.progress_bar.set(frac)
        self.progress_lbl.configure(text=text)

    def _on_finished(self) -> None:
        self._running = False
        self.btn_run.configure(state="normal")
        self.btn_cancel.configure(state="disabled")
        self.ctx.refresh_disk()
