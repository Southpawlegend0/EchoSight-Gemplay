"""Decoupled, Streaming Raw-to-Control Dataset Formatter (Milestone 2 / Control Baseline).

Streams audio slices directly via wave.Wave_read.setpos() + readframes() so audio slicing
uses minimal RAM even for multi-hour captures while producing:
  - 1280x720 downscaled JPEG frames (cv2.INTER_AREA)
  - 200 ms 16 kHz mono PCM WAV slices (3,200 samples each)
  - Lumine <|action_start|> dX dY dZ ; k1 ; k2 ; k3 ; k4 ; k5 ; k6 <|action_end|> targets
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import sys
import threading
import wave
from collections.abc import Callable
from pathlib import Path
from typing import TextIO

import cv2
import numpy as np

from echosight.capture_audio import fold_to_stereo_int16
from echosight.config import CaptureConfig, sanitize_slug

logger = logging.getLogger(__name__)

_TRAILING_NUM_RE = re.compile(r"^(.*?)_(\d+)$")
_DATE_EXACT_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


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

    frame_bytes = 2 * channels
    if len(raw_bytes) % frame_bytes != 0:
        raw_bytes = raw_bytes[: len(raw_bytes) - (len(raw_bytes) % frame_bytes)]
    samples = np.frombuffer(raw_bytes, dtype=np.int16).reshape(-1, channels)
    return samples, sample_rate


def read_wav_slice_int16(
    wf: wave.Wave_read,
    start_frame: int,
    end_frame: int,
) -> np.ndarray:
    """Seek and read only [start_frame, end_frame) from an open PCM16 Wave_read handle."""
    sampwidth = wf.getsampwidth()
    if sampwidth != 2:
        raise ValueError(f"Expected 16-bit PCM WAV, got {sampwidth * 8}-bit audio.")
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
    frame_bytes = 2 * channels
    if len(raw_bytes) % frame_bytes != 0:
        raw_bytes = raw_bytes[: len(raw_bytes) - (len(raw_bytes) % frame_bytes)]
        if not raw_bytes:
            return np.zeros((0, channels), dtype=np.int16)
    return np.frombuffer(raw_bytes, dtype=np.int16).reshape(-1, channels)


class _SegmentedWavReader:
    """Streams PCM16 slices seamlessly across one or more rolled-over WAV segments."""

    def __init__(self, session_dir: Path, meta: dict) -> None:
        self._handles: list[tuple[int, int, wave.Wave_read]] = []  # (start_frame, end_frame, wf)
        self.sample_rate: int = 48000
        self.channels: int = 2

        segment_entries = meta.get("audio_segments")
        paths_with_starts: list[tuple[int, Path]] = []
        if isinstance(segment_entries, list) and segment_entries:
            for entry in segment_entries:
                if isinstance(entry, dict) and entry.get("file"):
                    p = (session_dir / Path(str(entry["file"])).name)
                    if p.exists():
                        paths_with_starts.append((int(entry.get("start_frame", 0)), p))
        if not paths_with_starts:
            preferred = meta.get("audio_filename")
            candidates = []
            if isinstance(preferred, str) and preferred:
                candidates.append(session_dir / Path(preferred).name)
            candidates.extend([session_dir / "audio_stereo.wav", session_dir / "audio_raw.wav"])
            for cand in candidates:
                if cand.exists():
                    paths_with_starts.append((0, cand))
                    break

        running_start = 0
        try:
            for declared_start, wav_path in paths_with_starts:
                wf = wave.open(str(wav_path), "rb")
                try:
                    if wf.getsampwidth() != 2:
                        sw = wf.getsampwidth()
                        raise ValueError(f"Expected 16-bit PCM WAV, got {sw * 8}-bit: {wav_path}")
                    sr = wf.getframerate()
                    ch = wf.getnchannels()
                    if not self._handles:
                        self.sample_rate = sr
                        self.channels = ch
                    elif sr != self.sample_rate or ch != self.channels:
                        raise ValueError(
                            f"WAV segment {wav_path.name} format mismatch: "
                            f"expected {self.sample_rate}Hz/{self.channels}ch, got {sr}Hz/{ch}ch"
                        )
                    nframes = wf.getnframes()
                    seg_start = declared_start if declared_start >= running_start else running_start
                    seg_end = seg_start + nframes
                    self._handles.append((seg_start, seg_end, wf))
                    running_start = seg_end
                except Exception:
                    wf.close()
                    raise
        except Exception:
            self.close()
            raise

    def read_slice(self, start_frame: int, end_frame: int) -> np.ndarray:
        if not self._handles or end_frame <= start_frame:
            return np.zeros((0, self.channels), dtype=np.int16)
        chunks: list[np.ndarray] = []
        for seg_start, seg_end, wf in self._handles:
            lo = max(start_frame, seg_start)
            hi = min(end_frame, seg_end)
            if hi > lo:
                chunks.append(read_wav_slice_int16(wf, lo - seg_start, hi - seg_start))
        if not chunks:
            return np.zeros((0, self.channels), dtype=np.int16)
        if len(chunks) == 1:
            return chunks[0]
        return np.concatenate(chunks, axis=0)

    def close(self) -> None:
        for _s, _e, wf in self._handles:
            try:
                wf.close()
            except Exception:
                pass
        self._handles.clear()


def _fir_tap_count(
    src_sample_rate: int,
    target_sample_rate: int,
    num_taps: int | None = None,
) -> int:
    """Return odd FIR tap count scaled with source sample rate."""
    if num_taps is not None:
        return max(3, int(num_taps) | 1)
    if src_sample_rate <= target_sample_rate:
        return 1
    return max(63, int(round(63.0 * (src_sample_rate / 48000.0))) | 1)


def _lowpass_fir_antialias(
    signal: np.ndarray,
    src_sample_rate: int,
    target_sample_rate: int,
    num_taps: int | None = None,
    left_context: int = 0,
    right_context: int = 0,
) -> np.ndarray:
    """Apply a sample-rate-adaptive windowed-sinc low-pass FIR filter before downsampling.

    When `left_context` / `right_context` real neighboring samples are prepended/appended to
    `signal`, only the missing portion of `pad = taps // 2` is edge-padded, eliminating
    boundary discontinuities between consecutive 200 ms windows.
    """
    lc = max(0, int(left_context))
    rc = max(0, int(right_context))
    core_len = len(signal) - lc - rc
    if core_len <= 0:
        return np.zeros(0, dtype=np.float32)
    if src_sample_rate <= target_sample_rate or len(signal) < 4:
        return signal[lc : len(signal) - rc if rc > 0 else len(signal)].astype(np.float32, copy=False)

    taps = _fir_tap_count(src_sample_rate, target_sample_rate, num_taps=num_taps)
    # Cutoff at 0.84 * Nyquist_target (0.42 * target_sample_rate = 6.72 kHz for 16 kHz output)
    # using a Blackman window in float64 for clean >55 dB stopband attenuation.
    fc = 0.42 * (target_sample_rate / float(src_sample_rate))
    n = np.arange(taps, dtype=np.float64) - (taps - 1) / 2.0
    kernel = np.sinc(2.0 * fc * n) * np.blackman(taps)
    kernel /= float(np.sum(kernel))
    pad = taps // 2

    sig64 = signal.astype(np.float64, copy=False)
    if lc > pad:
        sig64 = sig64[lc - pad :]
        lc = pad
    if rc > pad:
        sig64 = sig64[: len(sig64) - (rc - pad)]
        rc = pad

    pad_l = pad - lc
    pad_r = pad - rc
    if pad_l > 0 or pad_r > 0:
        sig64 = np.pad(sig64, (pad_l, pad_r), mode="edge")
    return np.convolve(sig64, kernel, mode="valid").astype(np.float32)


def stereo_to_mono_16khz(
    pcm_slice: np.ndarray,
    src_sample_rate: int,
    target_sample_rate: int = 16000,
    target_duration_ms: int = 200,
    left_context: int = 0,
    right_context: int = 0,
) -> np.ndarray:
    """Downmix multi-channel int16 PCM to mono, anti-alias filter, and resample to 200 ms @ 16 kHz.

    Multi-channel (>2ch) raw audio is folded down to stereo via `fold_to_stereo_int16` before
    L/R mono averaging so FL/FR are not diluted by LFE/surround channels. Note: standard mono
    averaging (L+R)/2 will cancel purely phase-inverted stereo signals; keep raw stereo WAVs
    for Phase 2 stereo experiments.
    """
    target_samples = int(round(target_sample_rate * (target_duration_ms / 1000.0)))
    if pcm_slice.size == 0 or src_sample_rate <= 0:
        return np.zeros(target_samples, dtype=np.int16)

    if pcm_slice.ndim == 2 and pcm_slice.shape[1] > 2:
        pcm_slice = fold_to_stereo_int16(pcm_slice, pcm_slice.shape[1])

    mono = pcm_slice.astype(np.float32).mean(axis=1) if pcm_slice.ndim == 2 else pcm_slice.astype(np.float32)
    if src_sample_rate > target_sample_rate:
        mono = _lowpass_fir_antialias(
            mono,
            src_sample_rate,
            target_sample_rate,
            left_context=left_context,
            right_context=right_context,
        )
    elif left_context > 0 or right_context > 0:
        lc = max(0, int(left_context))
        rc = max(0, int(right_context))
        mono = mono[lc : len(mono) - rc if rc > 0 else len(mono)]

    if src_sample_rate != target_sample_rate and len(mono) > 1:
        if src_sample_rate > target_sample_rate and src_sample_rate % target_sample_rate == 0:
            step = src_sample_rate // target_sample_rate
            mono = mono[::step]
        else:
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


def _imread_unicode(path: Path) -> np.ndarray | None:
    try:
        raw = np.fromfile(str(path), dtype=np.uint8)
        if raw.size == 0:
            return None
        return cv2.imdecode(raw, cv2.IMREAD_COLOR)
    except OSError:
        return None


def _imwrite_unicode(path: Path, img: np.ndarray, encode_params: list[int]) -> bool:
    ok, encoded = cv2.imencode(".jpg", img, encode_params)
    if not ok:
        return False
    try:
        path.write_bytes(encoded.tobytes())
        return True
    except OSError:
        return False


def _session_path_sort_key(path: Path) -> tuple[str, str, int]:
    name = path.name
    m = _TRAILING_NUM_RE.match(name)
    if m:
        return (str(path.parent).lower(), m.group(1).lower(), int(m.group(2)))
    return (str(path.parent).lower(), name.lower(), 0)


def discover_sessions(raw_dir: Path) -> list[Path]:
    """Find all raw session directories under raw_dir containing ticks.jsonl (natural sort)."""
    if (raw_dir / "ticks.jsonl").exists():
        return [raw_dir]
    return sorted((p.parent for p in raw_dir.rglob("ticks.jsonl")), key=_session_path_sort_key)


def _infer_session_game_and_tag(session_dir: Path, meta: dict) -> tuple[str, str]:
    """Infer (game, tag) from meta.json, falling back to nested <Game>/<task>/<YYYY-MM-DD>/<stamp>."""
    game = str(meta.get("game", "")).strip()
    tag = str(meta.get("tag", "")).strip()
    parent = session_dir.parent
    if _DATE_EXACT_RE.match(parent.name):
        task_dir = parent.parent
        game_dir = task_dir.parent
        if not tag and task_dir.name:
            tag = task_dir.name
        if not game and game_dir.name:
            game = game_dir.name
    if not game:
        game = parent.name or "untitled"
    return game, tag


def _build_safe_session_id(
    session_dir: Path,
    meta: dict,
    used_session_ids: set[str] | None = None,
) -> tuple[str, str]:
    inferred_game, _inferred_tag = _infer_session_game_and_tag(session_dir, meta)
    raw_game = str(meta.get("game_slug") or meta.get("game") or inferred_game)
    game_slug = sanitize_slug(raw_game, "untitled").lower()
    folder_slug = sanitize_slug(session_dir.name, "session")

    if game_slug in folder_slug.lower():
        base_id = folder_slug
    else:
        base_id = f"{game_slug}_{folder_slug}"

    session_id = base_id
    if used_session_ids is not None:
        if session_id.lower() in used_session_ids:
            digest = hashlib.sha256(str(session_dir.resolve()).encode("utf-8")).hexdigest()[:8]
            session_id = f"{base_id}_{digest}"
        used_session_ids.add(session_id.lower())
    return session_id, game_slug


def format_session(
    session_dir: Path,
    out_root: Path,
    target_width: int = 1280,
    target_height: int = 720,
    jpeg_quality: int = 90,
    target_audio_sr: int = 16000,
    audio_window_ms: int = 200,
    cancel_event: threading.Event | None = None,
    manifest_fp: TextIO | None = None,
    used_session_ids: set[str] | None = None,
) -> list[dict]:
    """Stream-format one raw session into Control-baseline 720p JPEGs + 16 kHz mono WAVs.

    When `manifest_fp` is provided, rows are streamed straight to disk without holding the
    full dataset manifest in memory, and the returned list is empty (check return count via
    manifest or pass `manifest_fp=None` for the in-memory list API).
    """
    if target_width < 160 or target_height < 90:
        raise ValueError(f"Invalid target dimensions {target_width}x{target_height}; minimum is 160x90.")

    meta_path = session_dir / "meta.json"
    meta: dict = {}
    if meta_path.exists():
        try:
            loaded = json.loads(meta_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                meta = loaded
        except Exception as exc:
            logger.warning("Failed reading meta.json in %s: %s", session_dir, exc)

    display_game, tag = _infer_session_game_and_tag(session_dir, meta)
    session_id, _game_slug = _build_safe_session_id(session_dir, meta, used_session_ids=used_session_ids)

    resolved_out_root = out_root.resolve()
    out_session_dir = (resolved_out_root / session_id).resolve()
    if not out_session_dir.is_relative_to(resolved_out_root) or out_session_dir == resolved_out_root:
        raise ValueError(f"Refusing to write formatted output outside out_root: {out_session_dir}")

    out_frames_dir = out_session_dir / "frames"
    out_audio_dir = out_session_dir / "audio"
    out_frames_dir.mkdir(parents=True, exist_ok=True)
    out_audio_dir.mkdir(parents=True, exist_ok=True)
    for stale in out_frames_dir.glob("*.jpg"):
        try:
            stale.unlink()
        except OSError:
            pass
    for stale in out_audio_dir.glob("*.wav"):
        try:
            stale.unlink()
        except OSError:
            pass

    encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), max(1, min(100, int(jpeg_quality)))]
    records: list[dict] = []
    skipped_rows = 0
    written_rows = 0

    audio_reader = _SegmentedWavReader(session_dir, meta)
    resolved_session_dir = session_dir.resolve()

    try:
        with (session_dir / "ticks.jsonl").open("r", encoding="utf-8") as fp:
            for line_no, line in enumerate(fp, start=1):
                if cancel_event is not None and cancel_event.is_set():
                    break
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                    if not isinstance(row, dict):
                        skipped_rows += 1
                        continue
                except json.JSONDecodeError as exc:
                    skipped_rows += 1
                    logger.warning("Skipping corrupt JSONL line %d in %s: %s", line_no, session_dir, exc)
                    continue

                if "window_idx" not in row or "action_token" not in row:
                    skipped_rows += 1
                    continue

                try:
                    win_idx = int(row["window_idx"])
                except (TypeError, ValueError):
                    skipped_rows += 1
                    continue
                if win_idx < 0:
                    skipped_rows += 1
                    continue
                frame_rel = row.get("frame_rel")
                if not frame_rel:
                    skipped_rows += 1
                    continue

                src_frame_path = (resolved_session_dir / str(frame_rel)).resolve()
                if not src_frame_path.is_relative_to(resolved_session_dir) or not src_frame_path.exists():
                    skipped_rows += 1
                    continue

                img = _imread_unicode(src_frame_path)
                if img is None:
                    skipped_rows += 1
                    continue

                if img.shape[1] != target_width or img.shape[0] != target_height:
                    img = cv2.resize(img, (target_width, target_height), interpolation=cv2.INTER_AREA)

                dst_frame_path = out_frames_dir / f"{win_idx:06d}.jpg"
                if not _imwrite_unicode(dst_frame_path, img, encode_params):
                    skipped_rows += 1
                    logger.warning("Failed writing resized frame %s", dst_frame_path)
                    continue

                try:
                    a_start = max(0, int(row.get("audio_sample_start", 0)))
                    a_end = max(a_start, int(row.get("audio_sample_end", a_start)))
                except (TypeError, ValueError):
                    skipped_rows += 1
                    continue

                fir_pad = (
                    _fir_tap_count(audio_reader.sample_rate, target_audio_sr) // 2
                    if audio_reader.sample_rate > target_audio_sr
                    else 0
                )
                read_start = max(0, a_start - fir_pad)
                read_end = a_end + fir_pad
                audio_slice = audio_reader.read_slice(read_start, read_end)
                left_avail = min(len(audio_slice), a_start - read_start)
                core_expected = a_end - a_start
                right_avail = max(0, len(audio_slice) - left_avail - core_expected)

                mono_16k = stereo_to_mono_16khz(
                    audio_slice,
                    src_sample_rate=audio_reader.sample_rate,
                    target_sample_rate=target_audio_sr,
                    target_duration_ms=audio_window_ms,
                    left_context=left_avail,
                    right_context=right_avail,
                )
                dst_audio_path = out_audio_dir / f"{win_idx:06d}.wav"
                write_mono_wav_int16(dst_audio_path, mono_16k, sample_rate=target_audio_sr)

                rec = {
                    "session_id": session_id,
                    "game": display_game,
                    "tag": tag,
                    "window_idx": win_idx,
                    "image": str(dst_frame_path.relative_to(resolved_out_root).as_posix()),
                    "audio": str(dst_audio_path.relative_to(resolved_out_root).as_posix()),
                    "action_token": str(row["action_token"]),
                }
                written_rows += 1
                if manifest_fp is not None:
                    manifest_fp.write(json.dumps(rec) + "\n")
                else:
                    records.append(rec)
    finally:
        audio_reader.close()

    if skipped_rows > 0:
        logger.warning(
            "Session %s: formatted %d windows, skipped %d corrupt/missing rows.",
            session_dir.name,
            written_rows,
            skipped_rows,
        )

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
    if width < 160 or height < 90:
        raise ValueError(f"Invalid target dimensions {width}x{height}; minimum is 160x90.")

    sessions = discover_sessions(raw_dir)
    if not sessions:
        raise FileNotFoundError(f"No raw sessions (ticks.jsonl) found under {raw_dir}")

    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "dataset.jsonl"
    manifest_tmp = out_dir / "dataset.jsonl.tmp"
    total_windows = 0
    total_sessions = len(sessions)
    used_session_ids: set[str] = set()
    completed = False

    try:
        with manifest_tmp.open("w", encoding="utf-8") as mf:
            for idx, sdir in enumerate(sessions, start=1):
                if cancel_event is not None and cancel_event.is_set():
                    break
                before_pos = mf.tell()
                format_session(
                    session_dir=sdir,
                    out_root=out_dir,
                    target_width=width,
                    target_height=height,
                    jpeg_quality=jpeg_quality,
                    cancel_event=cancel_event,
                    manifest_fp=mf,
                    used_session_ids=used_session_ids,
                )
                mf.flush()
                # Count lines written for this session without buffering the whole dataset in RAM
                after_pos = mf.tell()
                sess_windows = 0
                if after_pos > before_pos:
                    with manifest_tmp.open("r", encoding="utf-8") as counter_fp:
                        counter_fp.seek(before_pos)
                        sess_windows = sum(1 for _ in counter_fp)
                total_windows += sess_windows
                if on_progress is not None:
                    try:
                        rel_label = sdir.relative_to(raw_dir).as_posix()
                    except ValueError:
                        rel_label = sdir.name
                    on_progress(idx, total_sessions, f"{rel_label} ({sess_windows} windows)")
                else:
                    print(f"[FMT] {sdir.name}: {sess_windows} windows formatted")

            if cancel_event is None or not cancel_event.is_set():
                mf.flush()
                os.fsync(mf.fileno())
                completed = True

        if completed:
            os.replace(manifest_tmp, manifest_path)
    finally:
        if not completed and manifest_tmp.exists():
            try:
                manifest_tmp.unlink()
            except OSError:
                pass

    if on_progress is None and completed:
        print(f"[DONE] Wrote {total_windows} total training windows to {manifest_path}")
    return manifest_path


def main(argv: list[str] | None = None) -> int:
    cfg = CaptureConfig()
    parser = argparse.ArgumentParser(
        description="Format raw EchoSight captures into Control-baseline 720p + 16 kHz mono WAV datasets."
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=cfg.raw_data_root,
        help=f"Raw session folder or parent directory (default: {cfg.raw_data_root})",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=cfg.formatted_data_root / "control",
        help=f"Formatted dataset output directory (default: {cfg.formatted_data_root / 'control'})",
    )
    parser.add_argument("--width", type=int, default=cfg.model_width, help="Target image width (default: 1280)")
    parser.add_argument("--height", type=int, default=cfg.model_height, help="Target image height (default: 720)")
    parser.add_argument("--jpeg-quality", type=int, default=cfg.jpeg_quality, help="Output JPEG quality")
    args = parser.parse_args(argv)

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
