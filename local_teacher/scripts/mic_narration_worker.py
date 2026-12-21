"""Isolated Pass 1 Think-Aloud Mic Narration Worker for EchoSight Local Teacher.

Strictly separate from `audio_worker.py` (in-game audio):
  - Reads ONLY optional `<clip_id>.mic.wav` + `<clip_id>.mic_ptt.jsonl` from `queue/raw/`.
  - NEVER opens `<clip_id>.wav` (game audio) and NEVER writes to `queue/pass1_audio/`.
  - Transcribes active PTT spans locally on CPU via `Qwen3-ASR 1.7B` (`qwen-asr`).
  - Writes ONLY to `queue/pass1_narration/<clip_id>.narration.jsonl` for Pass 2 Fusion.
"""

from __future__ import annotations

import argparse
import json
import sys
import wave
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from _common import (  # noqa: E402
    ClipItem,
    atomic_write_jsonl,
    clear_worker_heartbeat,
    default_workspace_root,
    discover_clips,
    ensure_workspace_dirs,
    load_active_batch,
    read_jsonl,
    run_with_single_retry,
    touch_worker_heartbeat,
)

QWEN_ASR_MODEL_ID = "Qwen/Qwen3-ASR-1.7B"


class Qwen3MicASRBackend:
    """CPU Qwen3-ASR 1.7B backend dedicated to human think-aloud mic spans."""

    def __init__(self, model_id: str = QWEN_ASR_MODEL_ID) -> None:
        self.model_id = model_id
        self._model: Any = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        import torch  # type: ignore[import-not-found]
        from qwen_asr import Qwen3ASRModel  # type: ignore[import-not-found]

        self._model = Qwen3ASRModel.from_pretrained(
            self.model_id,
            dtype=torch.float32,
            device_map="cpu",
        )

    def transcribe(self, audio_16k_f32: np.ndarray, sample_rate: int = 16000) -> str:
        self._ensure_loaded()
        if sample_rate != 16000 and audio_16k_f32.size > 1:
            out_len = max(1, int(round(audio_16k_f32.size * (16000.0 / float(sample_rate)))))
            x_old = np.linspace(0.0, 1.0, num=audio_16k_f32.size, endpoint=False)
            x_new = np.linspace(0.0, 1.0, num=out_len, endpoint=False)
            audio_16k_f32 = np.interp(x_new, x_old, audio_16k_f32).astype(np.float32)
        results = self._model.transcribe(audio=(audio_16k_f32.astype(np.float32, copy=False), 16000), return_time_stamps=False)
        if not isinstance(results, list):
            results = [results]
        return " ".join(str(getattr(item, "text", "") or "").strip() for item in results).strip()


def process_mic_clip(
    clip: ClipItem,
    workspace: Path,
    *,
    transcribe_fn: Callable[[np.ndarray, int], str],
) -> Path | None:
    """Transcribe one clip's `<clip_id>.mic.wav` + `<clip_id>.mic_ptt.jsonl` into `queue/pass1_narration/`."""
    if clip.mic_wav_path is None or not clip.mic_wav_path.exists():
        return None
    if clip.mic_ptt_path is None or not clip.mic_ptt_path.exists():
        return None

    dirs = ensure_workspace_dirs(workspace)
    ptt_events, _bad = read_jsonl(clip.mic_ptt_path)
    out_path = dirs["pass1_narration"] / f"{clip.clip_id}.narration.jsonl"
    if not ptt_events:
        atomic_write_jsonl(out_path, [])
        return out_path

    records: list[dict[str, Any]] = []
    with wave.open(str(clip.mic_wav_path), "rb") as wf:
        sr = int(wf.getframerate() or 16000)
        ch = int(wf.getnchannels() or 1)
        sw = int(wf.getsampwidth() or 2)
        total_frames = int(wf.getnframes() or 0)
        if sw != 2:
            raise ValueError(f"Expected 16-bit PCM in {clip.mic_wav_path.name}, got {sw * 8}-bit")

        for idx, ev in enumerate(ptt_events, start=1):
            try:
                s0 = max(0, min(total_frames, int(ev.get("clip_start_sample", ev.get("audio_start_sample", 0)))))
                s1 = max(s0, min(total_frames, int(ev.get("clip_end_sample", ev.get("audio_end_sample", s0)))))
            except (TypeError, ValueError):
                continue
            if s1 <= s0:
                continue

            wf.setpos(s0)
            raw_bytes = wf.readframes(s1 - s0)
            if not raw_bytes:
                continue
            frame_bytes = 2 * ch
            usable = len(raw_bytes) - (len(raw_bytes) % frame_bytes)
            if usable <= 0:
                continue
            pcm = np.frombuffer(raw_bytes[:usable], dtype=np.int16)
            if ch > 1:
                pcm = pcm.reshape(-1, ch).mean(axis=1).astype(np.int16)
            if not np.any(pcm):
                continue

            audio_f32 = pcm.astype(np.float32) / 32768.0
            text = str(transcribe_fn(audio_f32, sr) or "").strip()
            if not text:
                continue

            t_start = round(float(ev.get("t_start", s0 / float(max(1, sr)))), 2)
            t_end = round(max(t_start, float(ev.get("t_end", s1 / float(max(1, sr))))), 2)
            records.append(
                {
                    "utterance_id": int(ev.get("utterance_id", idx) or idx),
                    "t_start": t_start,
                    "t_end": t_end,
                    "anchor_window_idx": int(ev.get("anchor_window_idx", 0) or 0),
                    "text": text,
                }
            )

    atomic_write_jsonl(out_path, records)
    return out_path


def run_mic_narration_batch(
    workspace: Path,
    *,
    station_filter: str | None = None,
    model_id: str = QWEN_ASR_MODEL_ID,
    force: bool = False,
    dry_run: bool = False,
    transcribe_fn: Callable[[np.ndarray, int], str] | None = None,
) -> dict[str, Any]:
    """Transcribe all clips with `.mic.wav` + `.mic_ptt.jsonl` into `queue/pass1_narration/`."""
    dirs = ensure_workspace_dirs(workspace)
    all_clips = discover_clips(workspace, station_filter=station_filter, require_ext=None)

    active_batch = load_active_batch(workspace)
    batch_id = active_batch.get("batch_id") if active_batch else None
    if active_batch and isinstance(active_batch.get("clip_ids"), list) and active_batch["clip_ids"]:
        batch_set = {str(c) for c in active_batch["clip_ids"]}
        all_clips = [c for c in all_clips if c.clip_id in batch_set]

    mic_clips = [c for c in all_clips if c.mic_wav_path is not None and c.mic_ptt_path is not None]
    pending: list[ClipItem] = []
    skipped_existing = 0
    for c in mic_clips:
        out_path = dirs["pass1_narration"] / f"{c.clip_id}.narration.jsonl"
        if out_path.exists() and not force:
            skipped_existing += 1
        else:
            pending.append(c)

    if dry_run:
        return {
            "stage": "pass1_narration",
            "dry_run": True,
            "batch_id": batch_id,
            "mic_clips_found": len(mic_clips),
            "pending": len(pending),
            "skipped_existing": skipped_existing,
            "pending_clip_ids": [c.clip_id for c in pending],
        }

    if not pending:
        return {
            "stage": "pass1_narration",
            "batch_id": batch_id,
            "mic_clips_found": len(mic_clips),
            "processed": 0,
            "skipped_existing": skipped_existing,
            "failed_clip_ids": [],
            "clean": True,
        }

    asr_fn = transcribe_fn or Qwen3MicASRBackend(model_id=model_id).transcribe
    processed = 0
    failed: list[str] = []
    try:
        for clip in pending:
            touch_worker_heartbeat(workspace, "pass1_narration", batch_id=str(batch_id or ""))
            res = run_with_single_retry(
                lambda c=clip: process_mic_clip(c, workspace, transcribe_fn=asr_fn),
                workspace=workspace,
                clip_id=clip.clip_id,
                stage="pass1_narration",
            )
            if res is not None:
                processed += 1
            else:
                failed.append(clip.clip_id)
    finally:
        clear_worker_heartbeat(workspace, "pass1_narration")

    return {
        "stage": "pass1_narration",
        "batch_id": batch_id,
        "mic_clips_found": len(mic_clips),
        "processed": processed,
        "skipped_existing": skipped_existing,
        "failed_clip_ids": failed,
        "clean": len(failed) == 0,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="EchoSight Isolated Pass 1 Think-Aloud Mic Narration Worker (Qwen3-ASR 1.7B, CPU only)"
    )
    parser.add_argument("--workspace", type=Path, default=None, help="Workspace root (default: auto-detect)")
    parser.add_argument("--station", default="all", help="Station ID from stations_manifest.json, or 'all'")
    parser.add_argument("--device", default="cpu", choices=("cpu",), help="Execution device (strictly cpu)")
    parser.add_argument("--model", default=QWEN_ASR_MODEL_ID, help=f"Qwen3-ASR model ID (default: {QWEN_ASR_MODEL_ID})")
    parser.add_argument("--force", action="store_true", help="Re-transcribe existing pass1_narration/*.narration.jsonl")
    parser.add_argument("--dry-run", action="store_true", help="List pending mic narration clips without running ASR")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    workspace = (args.workspace or default_workspace_root()).resolve()
    summary = run_mic_narration_batch(
        workspace,
        station_filter=args.station,
        model_id=args.model,
        force=args.force,
        dry_run=args.dry_run,
    )
    print(json.dumps(summary, separators=(",", ":")))
    return 0 if summary.get("clean", True) else 1


if __name__ == "__main__":
    raise SystemExit(main())
