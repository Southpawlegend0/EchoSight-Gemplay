"""Local ASR transcription and chunk-alignment helpers for Think-Aloud Mic Commentary.

Strictly teacher-only:
  - Reads `mic_thinkaloud.wav` + `mic_ptt_events.jsonl` from a recorded session.
  - Transcribes ONLY the active PTT/toggle spans locally into `mic_transcript.jsonl`.
  - Never touches `audio_stereo.wav`, never muxes mic audio into MP4/WAV game tracks,
    and is NEVER imported or read by `format_dataset.py` (student training data).
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
import wave
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

MIC_WAV_FILENAME = "mic_thinkaloud.wav"
MIC_PTT_EVENTS_FILENAME = "mic_ptt_events.jsonl"
MIC_TRANSCRIPT_FILENAME = "mic_transcript.jsonl"

_CACHED_ASR_FN: Callable[[np.ndarray, int], str] | None = None
_CACHED_ASR_BACKEND: str | None = None


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def load_mic_ptt_events(session_dir: Path) -> list[dict[str, Any]]:
    """Read valid utterance records from `mic_ptt_events.jsonl` inside `session_dir`."""
    events_path = session_dir / MIC_PTT_EVENTS_FILENAME
    if not events_path.is_file():
        return []
    out: list[dict[str, Any]] = []
    try:
        for raw in events_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = raw.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                out.append(obj)
    except OSError as exc:
        logger.warning("Failed reading %s: %s", events_path, exc)
    return out


def load_mic_transcripts(session_dir: Path) -> list[dict[str, Any]]:
    """Read normalized teacher-only transcript records from `mic_transcript.jsonl`."""
    tx_path = session_dir / MIC_TRANSCRIPT_FILENAME
    if not tx_path.is_file():
        return []
    out: list[dict[str, Any]] = []
    try:
        for raw in tx_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = raw.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(obj, dict):
                continue
            text = str(obj.get("text") or "").strip()
            if not text:
                continue
            t_start = float(obj.get("t_start", obj.get("ptt_down_t", 0.0)) or 0.0)
            t_end = float(obj.get("t_end", obj.get("ptt_up_t", t_start)) or t_start)
            if t_end < t_start:
                t_end = t_start
            out.append(
                {
                    "utterance_id": int(obj.get("utterance_id", len(out) + 1) or (len(out) + 1)),
                    "t_start": round(t_start, 3),
                    "t_end": round(t_end, 3),
                    "ptt_down_t": round(float(obj.get("ptt_down_t", t_start) or t_start), 3),
                    "ptt_up_t": round(float(obj.get("ptt_up_t", t_end) or t_end), 3),
                    "anchor_window_idx": int(obj.get("anchor_window_idx", 0) or 0),
                    "text": text,
                }
            )
    except OSError as exc:
        logger.warning("Failed reading %s: %s", tx_path, exc)
    out.sort(key=lambda r: (r["t_start"], r["utterance_id"]))
    return out


def has_mic_narration_source(session_dir: Path) -> bool:
    """Return True if session has a non-empty transcript or recorded mic WAV + PTT events."""
    if load_mic_transcripts(session_dir):
        return True
    wav_path = session_dir / MIC_WAV_FILENAME
    if not wav_path.is_file():
        return False
    return bool(load_mic_ptt_events(session_dir))


def _resample_linear_16k(audio_f32: np.ndarray, src_sr: int) -> np.ndarray:
    if src_sr == 16000 or audio_f32.size <= 1:
        return audio_f32.astype(np.float32, copy=False)
    out_len = max(1, int(round(audio_f32.size * (16000.0 / float(src_sr)))))
    x_old = np.linspace(0.0, 1.0, num=audio_f32.size, endpoint=False)
    x_new = np.linspace(0.0, 1.0, num=out_len, endpoint=False)
    return np.interp(x_new, x_old, audio_f32).astype(np.float32)


def _get_default_local_asr() -> tuple[Callable[[np.ndarray, int], str], str]:
    """Lazily initialize an installed local ASR backend (faster-whisper, qwen_asr, or whisper)."""
    global _CACHED_ASR_FN, _CACHED_ASR_BACKEND
    if _CACHED_ASR_FN is not None and _CACHED_ASR_BACKEND is not None:
        return _CACHED_ASR_FN, _CACHED_ASR_BACKEND

    model_override = os.environ.get("ECHOSIGHT_ASR_MODEL", "").strip()

    # 1. faster-whisper (lightweight CPU/CUDA CTranslate2 backend)
    try:
        from faster_whisper import WhisperModel  # type: ignore[import-not-found]

        model_name = model_override or "base.en"
        fw_model = WhisperModel(model_name, device="cpu", compute_type="int8")

        def _transcribe_fw(audio_f32: np.ndarray, sr: int) -> str:
            a16 = _resample_linear_16k(audio_f32, sr)
            segments, _info = fw_model.transcribe(a16, language="en", vad_filter=False)
            return " ".join(str(seg.text or "").strip() for seg in segments if str(seg.text or "").strip()).strip()

        _CACHED_ASR_FN = _transcribe_fw
        _CACHED_ASR_BACKEND = f"faster-whisper:{model_name}"
        return _CACHED_ASR_FN, _CACHED_ASR_BACKEND
    except ImportError:
        pass

    # 2. qwen_asr (matches local_teacher/scripts/audio_worker.py)
    try:
        from qwen_asr import Qwen3ASRModel  # type: ignore[import-not-found]

        model_name = model_override or "Qwen/Qwen3-ASR-0.6B"
        q_model = Qwen3ASRModel.from_pretrained(model_name)

        def _transcribe_qwen(audio_f32: np.ndarray, sr: int) -> str:
            a16 = _resample_linear_16k(audio_f32, sr)
            results = q_model.transcribe(audio=(a16, 16000), return_time_stamps=False)
            if not isinstance(results, list):
                results = [results]
            return " ".join(str(getattr(item, "text", "") or "").strip() for item in results).strip()

        _CACHED_ASR_FN = _transcribe_qwen
        _CACHED_ASR_BACKEND = f"qwen3-asr:{model_name}"
        return _CACHED_ASR_FN, _CACHED_ASR_BACKEND
    except ImportError:
        pass

    # 3. openai-whisper
    try:
        import whisper  # type: ignore[import-not-found]

        model_name = model_override or "base.en"
        w_model = whisper.load_model(model_name)

        def _transcribe_whisper(audio_f32: np.ndarray, sr: int) -> str:
            a16 = _resample_linear_16k(audio_f32, sr)
            res = w_model.transcribe(a16, language="en", fp16=False)
            return str(res.get("text") or "").strip()

        _CACHED_ASR_FN = _transcribe_whisper
        _CACHED_ASR_BACKEND = f"whisper:{model_name}"
        return _CACHED_ASR_FN, _CACHED_ASR_BACKEND
    except ImportError:
        pass

    raise RuntimeError(
        "No local ASR backend is installed to transcribe mic_thinkaloud.wav. "
        "Install faster-whisper (recommended: `pip install faster-whisper`), `qwen-asr`, or `openai-whisper`, "
        "or place a pre-generated `mic_transcript.jsonl` in the session folder."
    )


def transcribe_session_mic(
    session_dir: Path,
    *,
    force: bool = False,
    transcribe_fn: Callable[[np.ndarray, int], str] | None = None,
    on_progress: Callable[[str], None] | None = None,
) -> list[dict[str, Any]]:
    """Transcribe active PTT spans in `mic_thinkaloud.wav` into `mic_transcript.jsonl`.

    Uses cached `mic_transcript.jsonl` when up-to-date and `force=False`.
    Returns normalized utterance dicts (empty list when no mic track or zero utterances).
    """
    session_dir = session_dir.resolve()
    wav_path = session_dir / MIC_WAV_FILENAME
    tx_path = session_dir / MIC_TRANSCRIPT_FILENAME

    if not force and tx_path.is_file():
        wav_newer = False
        if wav_path.is_file():
            try:
                wav_newer = wav_path.stat().st_mtime > tx_path.stat().st_mtime
            except OSError:
                wav_newer = False
        if not wav_newer:
            cached = load_mic_transcripts(session_dir)
            if on_progress and cached:
                on_progress(f"Using cached {MIC_TRANSCRIPT_FILENAME} ({len(cached)} utterance(s)).")
            return cached

    if not wav_path.is_file():
        return []

    ptt_events = load_mic_ptt_events(session_dir)
    if not ptt_events:
        _atomic_write_text(tx_path, "")
        return []

    backend_name = "custom"
    asr_fn = transcribe_fn
    if asr_fn is None:
        asr_fn, backend_name = _get_default_local_asr()
        if on_progress:
            on_progress(f"Transcribing {len(ptt_events)} think-aloud utterance(s) locally via {backend_name}...")

    records: list[dict[str, Any]] = []
    with wave.open(str(wav_path), "rb") as wf:
        sr = int(wf.getframerate() or 16000)
        ch = int(wf.getnchannels() or 1)
        sw = int(wf.getsampwidth() or 2)
        total_frames = int(wf.getnframes() or 0)
        if sw != 2:
            raise ValueError(f"Expected 16-bit PCM in {wav_path.name}, got {sw * 8}-bit")

        for idx, ev in enumerate(ptt_events, start=1):
            try:
                s0 = max(0, min(total_frames, int(ev.get("audio_start_sample", 0))))
                s1 = max(s0, min(total_frames, int(ev.get("audio_end_sample", s0))))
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
            text = str(asr_fn(audio_f32, sr) or "").strip()
            if not text:
                continue

            t_start = round(s0 / float(max(1, sr)), 3)
            t_end = round(s1 / float(max(1, sr)), 3)
            ptt_down = float(ev.get("ptt_down_t", t_start) if ev.get("ptt_down_t") is not None else t_start)
            ptt_up = float(ev.get("ptt_up_t", t_end) if ev.get("ptt_up_t") is not None else t_end)
            records.append(
                {
                    "utterance_id": int(ev.get("utterance_id", idx) or idx),
                    "t_start": t_start,
                    "t_end": max(t_start, t_end),
                    "ptt_down_t": round(ptt_down, 3),
                    "ptt_up_t": round(max(ptt_down, ptt_up), 3),
                    "anchor_window_idx": int(ev.get("anchor_window_idx", 0) or 0),
                    "text": text,
                    "asr_backend": backend_name,
                }
            )

    content = "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + ("\n" if records else "")
    _atomic_write_text(tx_path, content)
    if on_progress:
        on_progress(f"Saved {len(records)} think-aloud transcript(s) -> {tx_path.name} (teacher-only).")
    return records


def select_narration_for_span(
    transcripts: Sequence[dict[str, Any]],
    *,
    span_t_start: float,
    span_t_end: float,
    pad_before_s: float = 0.0,
    pad_after_s: float = 0.0,
) -> list[dict[str, Any]]:
    """Return utterances overlapping `[span_t_start - pad_before_s, span_t_end + pad_after_s]` with clip-relative times."""
    if not transcripts or span_t_end < span_t_start:
        return []
    lo = float(span_t_start) - max(0.0, float(pad_before_s))
    hi = float(span_t_end) + max(0.0, float(pad_after_s))
    span_dur = max(0.0, float(span_t_end) - float(span_t_start))

    matched: list[dict[str, Any]] = []
    for rec in transcripts:
        text = str(rec.get("text") or "").strip()
        if not text:
            continue
        u_start = float(rec.get("t_start", rec.get("ptt_down_t", 0.0)) or 0.0)
        u_end = float(rec.get("t_end", rec.get("ptt_up_t", u_start)) or u_start)
        if u_end < u_start:
            u_end = u_start
        if u_end < lo or u_start > hi:
            continue
        rel_start = round(max(0.0, u_start - float(span_t_start)), 2)
        rel_end = round(max(rel_start, min(span_dur, u_end - float(span_t_start))), 2)
        matched.append(
            {
                "utterance_id": int(rec.get("utterance_id", len(matched) + 1) or (len(matched) + 1)),
                "t_start": rel_start,
                "t_end": rel_end,
                "session_t_start": round(u_start, 3),
                "session_t_end": round(u_end, 3),
                "anchor_window_idx": int(rec.get("anchor_window_idx", 0) or 0),
                "text": text,
            }
        )
    matched.sort(key=lambda r: (r["t_start"], r["utterance_id"]))
    return matched


def format_narration_prompt_block(entries: Sequence[dict[str, Any]]) -> str:
    """Format teacher-only think-aloud transcript lines for prompt injection."""
    if not entries:
        return ""
    lines = [
        "Optional human think-aloud narration (TEACHER INTENT HINT ONLY — NOT in-game audio; "
        "never set audio_cue=true from this, never leak future info, never copy conversational filler):"
    ]
    for item in entries:
        t0 = float(item.get("t_start", 0.0) or 0.0)
        t1 = float(item.get("t_end", t0) or t0)
        text = str(item.get("text") or "").strip()
        if not text:
            continue
        lines.append(f'- [{t0:.1f}s-{t1:.1f}s] "{text}"')
    return "\n".join(lines) if len(lines) > 1 else ""
