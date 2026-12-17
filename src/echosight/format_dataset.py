"""Decoupled, Streaming Raw-to-Control Dataset Formatter (Milestone 2 / Control Baseline).

Streams audio slices directly via wave.Wave_read.setpos() + readframes() so even multi-hour
raw captures use <1 MB of RAM while producing:
  - 1280x720 downscaled JPEG frames (cv2.INTER_AREA)
  - 200 ms 16 kHz mono PCM WAV slices (3,200 samples each)
  - Lumine <|action_start|> dX dY dZ ; k1 ; k2 ; k3 ; k4 ; k5 ; k6 <|action_end|> targets
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import wave
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from echosight.config import CaptureConfig


def read_wav_int16(wav_path: Path) -> tuple[np.ndarray, int]:
    """Read a small PCM16 WAV file into shape (num_frames, num_channels) int16 array."""
    with wave.open(str(wav_path), "rb") as wf:
        channels = wf.getnchannels()
        sample_rate = wf.getframerate()
        sampwidth = wf.getsampwidth()
        if sampwidth != 2:
            raise ValueError(f"Expected 16-bit PCM WAV, got {sampwidth * 8}-bit: {wav_path}")
        raw_bytes = wf.readframes(wf.getnframes())

    if not raw_bytes:
        return np.zeros((0, channels), dtype=np.int16), sample_rate

    samples = np.frombuffer(raw_bytes, dtype=np.int16).reshape(-1, channels)
    return samples, sample_rate


def read_wav_slice_int16(
    wf: wave.Wave_read,
    start_frame: int,
    end_frame: int,
) -> np.ndarray:
    """Seek and read only [start_frame, end_frame) from an open PCM16 Wave_read handle."""
    total_frames = wf.getnframes()
    channels = wf.getnchannels()
    s = max(0, min(start_frame, total_frames))
    e = max(s, min(end_frame, total_frames))
    count = e - s
    if count <= 0:
        return np.zeros((0, channels), dtype=np.int16)
    wf.setpos(s)
    raw_bytes = wf.readframes(count)
    if not raw_bytes:
        return np.zeros((0, channels), dtype=np.int16)
    return np.frombuffer(raw_bytes, dtype=np.int16).reshape(-1, channels)


def _lowpass_fir_antialias(
    signal: np.ndarray,
    src_sample_rate: int,
    target_sample_rate: int,
    num_taps: int = 63,
) -> np.ndarray:
    """Apply a windowed-sinc low-pass FIR filter before downsampling to prevent aliasing."""
    if src_sample_rate <= target_sample_rate or len(signal) < 4:
        return signal
    # Cutoff at 0.42 * Nyquist_target (6.72 kHz for 16 kHz output) with Blackman window
    fc = 0.42 * (target_sample_rate / float(src_sample_rate))
    n = np.arange(num_taps, dtype=np.float32) - (num_taps - 1) / 2.0
    kernel = np.sinc(2.0 * fc * n) * np.blackman(num_taps).astype(np.float32)
    kernel /= float(np.sum(kernel))
    pad = num_taps // 2
    padded = np.pad(signal, (pad, pad), mode="edge")
    return np.convolve(padded, kernel, mode="valid").astype(np.float32)


def stereo_to_mono_16khz(
    pcm_slice: np.ndarray,
    src_sample_rate: int,
    target_sample_rate: int = 16000,
    target_duration_ms: int = 200,
) -> np.ndarray:
    """Downmix multi-channel int16 PCM to mono, anti-alias filter, and resample to 200 ms @ 16 kHz."""
    target_samples = int(round(target_sample_rate * (target_duration_ms / 1000.0)))
    if pcm_slice.size == 0 or src_sample_rate <= 0:
        return np.zeros(target_samples, dtype=np.int16)

    mono = pcm_slice.astype(np.float32).mean(axis=1)
    if src_sample_rate > target_sample_rate:
        mono = _lowpass_fir_antialias(mono, src_sample_rate, target_sample_rate)

    if src_sample_rate != target_sample_rate and len(mono) > 1:
        duration_s = len(mono) / float(src_sample_rate)
        out_len = max(1, int(round(duration_s * target_sample_rate)))
        x_old = np.linspace(0.0, 1.0, num=len(mono), endpoint=False)
        x_new = np.linspace(0.0, 1.0, num=out_len, endpoint=False)
        mono = np.interp(x_new, x_old, mono)

    if len(mono) < target_samples:
        mono = np.pad(mono, (0, target_samples - len(mono)), mode="constant")
    elif len(mono) > target_samples:
        mono = mono[:target_samples]

    return np.clip(np.round(mono), -32768, 32767).astype(np.int16)


def write_mono_wav_int16(wav_path: Path, mono_samples: np.ndarray, sample_rate: int = 16000) -> None:
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(mono_samples.tobytes())


def discover_sessions(raw_dir: Path) -> list[Path]:
    """Find all raw session directories under raw_dir containing ticks.jsonl."""
    if (raw_dir / "ticks.jsonl").exists():
        return [raw_dir]
    return sorted(p.parent for p in raw_dir.rglob("ticks.jsonl"))


def format_session(
    session_dir: Path,
    out_root: Path,
    target_width: int = 1280,
    target_height: int = 720,
    jpeg_quality: int = 90,
    target_audio_sr: int = 16000,
    audio_window_ms: int = 200,
    cancel_event: threading.Event | None = None,
) -> list[dict]:
    """Stream-format one raw session into Control-baseline 720p JPEGs + 16 kHz mono WAVs."""
    meta_path = session_dir / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    game = str(meta.get("game", session_dir.parent.name))
    tag = str(meta.get("tag", ""))
    session_id = session_dir.name if game.lower() in session_dir.name.lower() else f"{game}_{session_dir.name}"

    out_session_dir = out_root / session_id
    out_frames_dir = out_session_dir / "frames"
    out_audio_dir = out_session_dir / "audio"
    out_frames_dir.mkdir(parents=True, exist_ok=True)
    out_audio_dir.mkdir(parents=True, exist_ok=True)

    encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)]
    records: list[dict] = []

    audio_wav = session_dir / "audio_stereo.wav"
    wf: wave.Wave_read | None = None
    src_sr = 48000
    if audio_wav.exists():
        wf = wave.open(str(audio_wav), "rb")
        src_sr = wf.getframerate()

    try:
        with (session_dir / "ticks.jsonl").open("r", encoding="utf-8") as fp:
            for line in fp:
                if cancel_event is not None and cancel_event.is_set():
                    break
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                win_idx = int(row["window_idx"])
                frame_rel = row.get("frame_rel")
                if not frame_rel:
                    continue

                src_frame_path = session_dir / frame_rel
                if not src_frame_path.exists():
                    continue

                img = cv2.imread(str(src_frame_path), cv2.IMREAD_COLOR)
                if img is None:
                    continue

                if img.shape[1] != target_width or img.shape[0] != target_height:
                    img = cv2.resize(img, (target_width, target_height), interpolation=cv2.INTER_AREA)

                dst_frame_path = out_frames_dir / f"{win_idx:06d}.jpg"
                cv2.imwrite(str(dst_frame_path), img, encode_params)

                a_start = max(0, int(row.get("audio_sample_start", 0)))
                a_end = max(a_start, int(row.get("audio_sample_end", a_start)))
                if wf is not None:
                    audio_slice = read_wav_slice_int16(wf, a_start, a_end)
                else:
                    audio_slice = np.zeros((0, 2), dtype=np.int16)

                mono_16k = stereo_to_mono_16khz(
                    audio_slice,
                    src_sample_rate=src_sr,
                    target_sample_rate=target_audio_sr,
                    target_duration_ms=audio_window_ms,
                )
                dst_audio_path = out_audio_dir / f"{win_idx:06d}.wav"
                write_mono_wav_int16(dst_audio_path, mono_16k, sample_rate=target_audio_sr)

                records.append(
                    {
                        "session_id": session_id,
                        "game": game,
                        "tag": tag,
                        "window_idx": win_idx,
                        "image": str(dst_frame_path.relative_to(out_root).as_posix()),
                        "audio": str(dst_audio_path.relative_to(out_root).as_posix()),
                        "action_token": str(row["action_token"]),
                    }
                )
    finally:
        if wf is not None:
            wf.close()

    return records


def format_dataset(
    raw_dir: Path,
    out_dir: Path,
    width: int = 1280,
    height: int = 720,
    jpeg_quality: int = 90,
    on_progress: Callable[[int, int, str], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> Path:
    sessions = discover_sessions(raw_dir)
    if not sessions:
        raise FileNotFoundError(f"No raw sessions (ticks.jsonl) found under {raw_dir}")

    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "dataset.jsonl"
    total_windows = 0
    total_sessions = len(sessions)

    with manifest_path.open("w", encoding="utf-8") as mf:
        for idx, sdir in enumerate(sessions, start=1):
            if cancel_event is not None and cancel_event.is_set():
                break
            records = format_session(
                session_dir=sdir,
                out_root=out_dir,
                target_width=width,
                target_height=height,
                jpeg_quality=jpeg_quality,
                cancel_event=cancel_event,
            )
            for rec in records:
                mf.write(json.dumps(rec) + "\n")
            total_windows += len(records)
            if on_progress is not None:
                on_progress(idx, total_sessions, f"{sdir.parent.name}/{sdir.name} ({len(records)} windows)")
            else:
                print(f"[FMT] {sdir.name}: {len(records)} windows formatted")

    if on_progress is None:
        print(f"[DONE] Wrote {total_windows} Control-baseline windows to {manifest_path}")
    return manifest_path


def build_arg_parser() -> argparse.ArgumentParser:
    defaults = CaptureConfig()
    parser = argparse.ArgumentParser(
        description="Stream-format raw 1440p/WASAPI Lumine recordings into 720p/16kHz-mono Control datasets."
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=defaults.raw_data_root,
        help=f"Raw session directory or parent folder (default: {defaults.raw_data_root})",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=defaults.formatted_data_root / "control",
        help=f"Output formatted dataset directory (default: {defaults.formatted_data_root / 'control'})",
    )
    parser.add_argument("--width", type=int, default=defaults.model_width)
    parser.add_argument("--height", type=int, default=defaults.model_height)
    parser.add_argument("--jpeg-quality", type=int, default=defaults.jpeg_quality)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    format_dataset(
        raw_dir=args.raw_dir,
        out_dir=args.out_dir,
        width=args.width,
        height=args.height,
        jpeg_quality=args.jpeg_quality,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
