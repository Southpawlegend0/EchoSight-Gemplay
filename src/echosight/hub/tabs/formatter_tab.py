"""Tab 3: Streaming Raw-to-Control Dataset Formatter with live progress bar."""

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
        self.out_var = tk.StringVar(value=ctx.settings.formatted_data_root)
        self.width_var = tk.StringVar(value="1280")
        self.height_var = tk.StringVar(value="720")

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
            text="Streaming Control Dataset Formatter (Raw → 720p + 16 kHz Mono)",
            font=ctk.CTkFont(size=15, weight="bold"),
        ).pack(anchor="w", pady=(0, 4))
        ctk.CTkLabel(
            pad,
            text="Streams audio directly from disk (<1 MB RAM even for multi-hour captures) with anti-alias FIR filtering, never modifying your raw recordings.",
            text_color=t.text_muted,
        ).pack(anchor="w", pady=(0, 14))

        r1 = ctk.CTkFrame(pad, fg_color="transparent")
        r1.pack(fill="x", pady=(0, 8))
        ctk.CTkLabel(r1, text="Raw Source Folder:", width=135, anchor="w").pack(side="left")
        ctk.CTkEntry(r1, textvariable=self.src_var).pack(side="left", fill="x", expand=True, padx=(0, 8))
        ctk.CTkButton(r1, text="Browse", width=85, command=lambda: self._pick(self.src_var)).pack(side="right")

        r2 = ctk.CTkFrame(pad, fg_color="transparent")
        r2.pack(fill="x", pady=(0, 12))
        ctk.CTkLabel(r2, text="Output Folder:", width=135, anchor="w").pack(side="left")
        ctk.CTkEntry(r2, textvariable=self.out_var).pack(side="left", fill="x", expand=True, padx=(0, 8))
        ctk.CTkButton(r2, text="Browse", width=85, command=lambda: self._pick(self.out_var)).pack(side="right")

        r3 = ctk.CTkFrame(pad, fg_color="transparent")
        r3.pack(fill="x", pady=(0, 14))
        ctk.CTkLabel(r3, text="Model Resolution:").pack(side="left", padx=(0, 8))
        ctk.CTkEntry(r3, textvariable=self.width_var, width=68).pack(side="left")
        ctk.CTkLabel(r3, text="×").pack(side="left", padx=6)
        ctk.CTkEntry(r3, textvariable=self.height_var, width=68).pack(side="left", padx=(0, 18))
        ctk.CTkLabel(r3, text="Audio Target: 200 ms • 16 kHz Mono PCM WAV", text_color="#94a3b8").pack(side="left")

        self.bar = ctk.CTkFrame(
            pad, fg_color=t.bg_well, corner_radius=8, border_width=1, border_color=t.border_subtle
        )
        self.bar.pack(fill="x", pady=(0, 10))
        self.btn_run = ctk.CTkButton(
            self.bar,
            text="⚙  Build Control Dataset",
            fg_color=t.accent,
            hover_color=t.accent_hover,
            text_color=t.accent_text,
            height=38,
            width=200,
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
            command=lambda: self.ctx.open_folder(Path(self.out_var.get())),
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
        self.btn_open_out.configure(fg_color=t.bg_btn_secondary, hover_color=t.bg_btn_secondary_hover)
        self.progress_bar.configure(progress_color=t.accent)
        self.progress_lbl.configure(text_color=t.text_muted)

    def sync_from_settings(self) -> None:
        self.src_var.set(self.ctx.settings.raw_data_root)
        self.out_var.set(self.ctx.settings.formatted_data_root)

    def _pick(self, var: tk.StringVar) -> None:
        chosen = filedialog.askdirectory(initialdir=var.get())
        if chosen:
            var.set(chosen)

    def _cancel(self) -> None:
        self._cancel_event.set()
        self.progress_lbl.configure(text="Cancelling...")

    def _start_format(self) -> None:
        if self._running:
            return
        raw_dir = Path(self.src_var.get().strip())
        out_dir = Path(self.out_var.get().strip())
        if not raw_dir.exists():
            messagebox.showwarning("Missing Source", f"Raw folder does not exist:\n{raw_dir}")
            return
        try:
            w, h = int(self.width_var.get()), int(self.height_var.get())
        except ValueError:
            messagebox.showerror("Invalid Resolution", "Width and height must be integers.")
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
            self.after(0, lambda: self._set_progress(frac, f"[{idx}/{total}] {label}"))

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
                )
                msg = "Cancelled" if self._cancel_event.is_set() else f"Completed: {manifest}"
                final_frac = 1.0 if not self._cancel_event.is_set() else 0.0
                self.ctx.log(f"[FMT] {msg}")
                self.after(0, lambda m=msg, f=final_frac: self._set_progress(f, m))
            except Exception as exc:
                err_msg = f"Error: {exc}"
                self.ctx.log(f"[ERROR] Formatter failed: {exc}")
                self.after(0, lambda m=err_msg: self._set_progress(0.0, m))
            finally:
                self._running = False
                self.ctx.telemetry.publish(TelemetrySnapshot(state="IDLE", health="OK", health_note="Ready"))
                self.after(0, self._on_finished)

        threading.Thread(target=_worker, name="LumineFormatter", daemon=True).start()

    def _set_progress(self, frac: float, text: str) -> None:
        self.progress_bar.set(frac)
        self.progress_lbl.configure(text=text)

    def _on_finished(self) -> None:
        self.btn_run.configure(state="normal")
        self.btn_cancel.configure(state="disabled")
        self.ctx.refresh_disk()
