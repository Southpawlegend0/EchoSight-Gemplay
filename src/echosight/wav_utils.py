"""Lightweight PCM16 WAV reading and multi-segment streaming utilities.

Kept free of OpenCV (`cv2`) dependencies so lightweight pipelines such as
`distillation.py` can read WAV headers and stream multi-segment audio slices
without pulling in vision libraries.
"""

from __future__ import annotations

import re
import wave
from pathlib import Path
from typing import Any

import numpy as np

_PART_SUFFIX_RE = re.compile(r"^(?P<stem>.+)_part(?P<num>\d+)\.wav$", re.IGNORECASE)


def read_wav_header_info(wav_path: Path) -> tuple[int, int, int, int]:
    """Return (sample_rate, channels, sampwidth, nframes) directly from a WAV header."""
    with wave.open(str(wav_path), "rb") as wf:
        return wf.getframerate(), wf.getnchannels(), wf.getsampwidth(), wf.getnframes()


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


_FORBIDDEN_GAME_AUDIO_NAMES = frozenset({"mic_thinkaloud.wav"})


def _is_safe_audio_file(cand: Path, session_root: Path) -> bool:
    """Verify audio candidate is a regular file strictly inside session_dir and not mic_thinkaloud.wav (M-3)."""
    if cand.name.lower() in _FORBIDDEN_GAME_AUDIO_NAMES:
        return False
    try:
        resolved = cand.resolve()
        return resolved.is_file() and resolved != session_root and resolved.is_relative_to(session_root)
    except OSError:
        return False


def discover_wav_segments(session_dir: Path, meta: dict[str, Any]) -> list[tuple[int, Path]]:
    """Resolve ordered (declared_start_frame, wav_path) entries, with *_part*.wav crash recovery."""
    session_root = session_dir.resolve()
    paths_with_starts: list[tuple[int, Path]] = []
    seen_names: set[str] = set()

    segment_entries = meta.get("audio_segments")
    if isinstance(segment_entries, list) and segment_entries:
        for entry in segment_entries:
            if isinstance(entry, dict) and entry.get("file"):
                p = session_dir / Path(str(entry["file"])).name
                if _is_safe_audio_file(p, session_root) and p.name.lower() not in seen_names:
                    paths_with_starts.append((int(entry.get("start_frame", 0)), p))
                    seen_names.add(p.name.lower())

    if not paths_with_starts:
        preferred = meta.get("audio_filename")
        candidates: list[Path] = []
        if isinstance(preferred, str) and preferred:
            candidates.append(session_dir / Path(preferred).name)
        candidates.extend([session_dir / "audio_stereo.wav", session_dir / "audio_raw.wav"])
        for cand in candidates:
            if _is_safe_audio_file(cand, session_root) and cand.name.lower() not in seen_names:
                paths_with_starts.append((0, cand))
                seen_names.add(cand.name.lower())
                break

    # Recovery fallback (P1-5): if the recorder crashed after WAV rollover before updating
    # meta.json, discover any sibling <stem>_partNN.wav files in numeric order.
    if paths_with_starts:
        first_path = paths_with_starts[0][1]
        base_stem = first_path.stem
        m_first = _PART_SUFFIX_RE.match(first_path.name)
        if m_first:
            base_stem = m_first.group("stem")
        discovered_parts: list[tuple[int, Path]] = []
        for cand in session_dir.glob(f"{base_stem}_part*.wav"):
            if cand.name.lower() in seen_names or not _is_safe_audio_file(cand, session_root):
                continue
            m = _PART_SUFFIX_RE.match(cand.name)
            if m and m.group("stem").lower() == base_stem.lower():
                discovered_parts.append((int(m.group("num")), cand))
        discovered_parts.sort(key=lambda item: item[0])
        for _part_num, part_path in discovered_parts:
            paths_with_starts.append((-1, part_path))
            seen_names.add(part_path.name.lower())

    return paths_with_starts


class _SegmentedWavReader:
    """Streams PCM16 slices seamlessly across one or more rolled-over WAV segments."""

    def __init__(self, session_dir: Path, meta: dict[str, Any]) -> None:
        # (start_frame, end_frame, filename, wf)
        self._handles: list[tuple[int, int, str, wave.Wave_read]] = []
        self.sample_rate: int = 48000
        self.channels: int = 2

        paths_with_starts = discover_wav_segments(session_dir, meta)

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
                    self._handles.append((seg_start, seg_end, wav_path.name, wf))
                    running_start = seg_end
                except Exception:
                    wf.close()
                    raise
        except Exception:
            self.close()
            raise

    @property
    def segment_count(self) -> int:
        return len(self._handles)

    @property
    def segment_descriptors(self) -> list[dict[str, Any]]:
        return [
            {"file": name, "start_frame": s, "end_frame": e, "num_frames": e - s}
            for s, e, name, _wf in self._handles
        ]

    def resolve_slice_ref(self, start_frame: int, end_frame: int, fallback_filename: str = "audio_stereo.wav") -> dict[str, Any]:
        """Return segment-aware audio_slice metadata for [start_frame, end_frame) (M4)."""
        matching: list[dict[str, Any]] = []
        for seg_start, seg_end, name, _wf in self._handles:
            lo = max(start_frame, seg_start)
            hi = min(end_frame, seg_end)
            if hi > lo:
                matching.append(
                    {
                        "path": name,
                        "sample_start": lo - seg_start,
                        "sample_end": hi - seg_start,
                        "global_sample_start": lo,
                        "global_sample_end": hi,
                    }
                )
        if not matching:
            return {
                "type": "audio_slice",
                "path": self._handles[0][2] if self._handles else fallback_filename,
                "sample_start": start_frame,
                "sample_end": end_frame,
                "sample_rate": self.sample_rate,
            }
        primary = matching[0]
        ref: dict[str, Any] = {
            "type": "audio_slice",
            "path": primary["path"],
            "sample_start": start_frame,
            "sample_end": end_frame,
            "segment_sample_start": primary["sample_start"],
            "segment_sample_end": primary["sample_end"],
            "sample_rate": self.sample_rate,
        }
        if len(matching) > 1:
            ref["segments"] = matching
        return ref

    def read_slice(self, start_frame: int, end_frame: int) -> np.ndarray:
        if not self._handles or end_frame <= start_frame:
            return np.zeros((0, self.channels), dtype=np.int16)
        chunks: list[np.ndarray] = []
        for seg_start, seg_end, _name, wf in self._handles:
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
        for _s, _e, _name, wf in self._handles:
            try:
                wf.close()
            except Exception:
                pass
        self._handles.clear()
