"""Pass 1 CPU Audio Team worker for EchoSight Local Distillation Pipeline.

Runs strictly on CPU (`--device cpu`) inside Docker / `.venv_audio` to preserve 100% of
R9700 VRAM for Muse Glimmer 1.5 and RX 9070 VRAM for Gemma 4 12B.

Models (from EchoSight Audio Team — Setup & Runtime Spec.md):
  1. CED (`mispeech/ced-base` ONNX)            -> 16 kHz mono AudioSet SFX + Speech gate
  2. CLAP2 (`laion/clap2-medium-audioxl-s1B`)  -> native-rate zero-shot custom game cues
  3. Qwen3-ASR 1.7B + Qwen3-ForcedAligner-0.6B -> conditional per-window NPC dialogue timestamps

Output schema (.audio.jsonl):
  {"clip_id":"palworld_001","t_start":3.20,"t_end":3.50,"src":["ced","clap2"],"sfx":"gunshot","p":0.91,"dialogue":null}
  {"clip_id":"cp2077_014","t_start":6.10,"t_end":7.85,"src":["qwen3-asr"],"sfx":null,"p":null,"dialogue":"Behind cover, reloading!"}
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from _common import (  # noqa: E402
    ClipItem,
    StopClock,
    atomic_write_jsonl,
    claim_or_resume_active_batch,
    clear_worker_heartbeat,
    default_workspace_root,
    ensure_workspace_dirs,
    get_manifest_batch_defaults,
    run_with_single_retry,
    slugify_label,
    touch_worker_heartbeat,
)

CED_MODEL_ID = "mispeech/ced-base"
CLAP2_MODEL_ID = "laion/clap2-medium-audioxl-s1B"
QWEN_ASR_MODEL_ID = "Qwen/Qwen3-ASR-1.7B"
QWEN_ALIGNER_MODEL_ID = "Qwen/Qwen3-ForcedAligner-0.6B"

# Actual slugified AudioSet speech classes (P1-2)
SPEECH_LABELS = frozenset(
    {
        "speech",
        "male_speech_man_speaking",
        "female_speech_woman_speaking",
        "child_speech_kid_speaking",
        "conversation",
        "narration_monologue",
        "shout",
        "yell",
        "whispering",
        # Legacy short aliases for unit-test compatibility
        "male_speech",
        "female_speech",
        "narration",
        "shouting",
    }
)
SPEECH_TOKENS = ("speech", "narration", "monologue", "conversation", "whispering")

# Canonical SFX alias map so AudioSet (CED) & CLAP2 cue names merge cleanly (P1-2)
SFX_CANONICAL_ALIASES: dict[str, str] = {
    "gunshot_gunfire": "gunshot",
    "machine_gun": "gunshot",
    "fusillade": "gunshot",
    "walk_footsteps": "footsteps_running",
    "footsteps": "footsteps_running",
    "explosion": "explosion",
    "boom": "explosion",
}


@dataclass(frozen=True)
class AudioDetection:
    t_start: float
    t_end: float
    src: str
    sfx: str | None
    p: float | None
    dialogue: str | None = None


class CEDBackend(Protocol):
    def detect(self, audio_16k_mono: np.ndarray, sample_rate: int = 16000) -> list[AudioDetection]: ...


class CLAP2Backend(Protocol):
    def detect(
        self,
        audio: np.ndarray,
        sample_rate: int,
        cues: list[str],
    ) -> list[AudioDetection]: ...


class QwenASRBackend(Protocol):
    def transcribe_segments(
        self,
        wav_path: Path,
        speech_windows: list[tuple[float, float]],
    ) -> list[AudioDetection]: ...


def _canonical_sfx(label: str) -> str:
    slug = slugify_label(label)
    return SFX_CANONICAL_ALIASES.get(slug, slug)


def _is_speech_label(label: str | None) -> bool:
    if not label:
        return False
    slug = slugify_label(label)
    if slug in SPEECH_LABELS:
        return True
    return any(tok in slug for tok in SPEECH_TOKENS)


def load_wav_float32(wav_path: Path) -> tuple[np.ndarray, int]:
    """Load a WAV file as float32 in [-1, 1], returning (samples, sample_rate)."""
    try:
        import soundfile as sf  # type: ignore[import-not-found]

        data, sr = sf.read(str(wav_path), dtype="float32", always_2d=False)
        return np.asarray(data, dtype=np.float32), int(sr)
    except ImportError:
        pass

    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)

    if sampwidth == 2:
        arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 4:
        arr = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    elif sampwidth == 1:
        arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth} bytes (install soundfile)")

    if n_channels > 1:
        arr = arr.reshape(-1, n_channels)
    return arr, sr


def to_mono_16k(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    """Downmix to mono and anti-alias resample to 16 kHz for CED (P2-1)."""
    mono = audio.mean(axis=1) if audio.ndim > 1 else audio
    mono = np.asarray(mono, dtype=np.float32)
    if sample_rate == 16000 or len(mono) == 0:
        return mono

    # Prefer torchaudio anti-aliased sinc resampler
    try:
        import torch  # type: ignore[import-not-found]
        import torchaudio.functional as TAF  # type: ignore[import-not-found]

        t = torch.from_numpy(mono).unsqueeze(0)
        resampled = TAF.resample(t, orig_freq=sample_rate, new_freq=16000)
        return resampled.squeeze(0).cpu().numpy().astype(np.float32)
    except Exception:
        pass

    # Secondary anti-aliased polyphase resampler via scipy
    try:
        from math import gcd

        from scipy.signal import resample_poly  # type: ignore[import-not-found]

        g = gcd(sample_rate, 16000)
        return resample_poly(mono, 16000 // g, sample_rate // g).astype(np.float32)
    except Exception:
        pass

    # Last-resort linear fallback (unit-test environments without torch/scipy)
    duration_s = len(mono) / float(sample_rate)
    target_len = max(1, int(round(duration_s * 16000)))
    x_old = np.linspace(0.0, 1.0, num=len(mono), endpoint=False)
    x_new = np.linspace(0.0, 1.0, num=target_len, endpoint=False)
    return np.interp(x_new, x_old, mono).astype(np.float32)


def load_clap2_cues(workspace: Path, game: str) -> list[str]:
    cues_path = workspace / "config" / "clap2_cues.json"
    if not cues_path.exists():
        return []
    data = json.loads(cues_path.read_text(encoding="utf-8"))
    cues: list[str] = list(data.get("global", []))
    game_key = game.strip().lower()
    if game_key in data and isinstance(data[game_key], list):
        cues.extend(data[game_key])
    seen: set[str] = set()
    unique: list[str] = []
    for cue in cues:
        if cue not in seen:
            seen.add(cue)
            unique.append(cue)
    return unique


def load_clap2_threshold_for_game(workspace: Path, game: str, default: float) -> float:
    """Read optional per-game threshold override from config/clap2_cues.json (`thresholds`)."""
    cues_path = workspace / "config" / "clap2_cues.json"
    if not cues_path.exists():
        return default
    try:
        data = json.loads(cues_path.read_text(encoding="utf-8"))
        thresholds = data.get("thresholds")
        if isinstance(thresholds, dict):
            game_key = game.strip().lower()
            if game_key in thresholds:
                return float(thresholds[game_key])
            if "default" in thresholds:
                return float(thresholds["default"])
    except Exception:
        pass
    return default


class ONNXCEDBackend:
    """CPU CED tagger using Optimum ONNXRuntime (with logged PyTorch fallback — P1-3, P1-8)."""

    def __init__(
        self,
        model_id: str = CED_MODEL_ID,
        revision: str | None = None,
        threshold: float = 0.35,
        window_s: float = 1.0,
        hop_s: float = 0.25,
    ) -> None:
        self.model_id = model_id
        self.revision = revision or os.environ.get("CED_MODEL_REVISION", "").strip() or None
        self.threshold = threshold
        self.window_s = window_s
        self.hop_s = hop_s
        self.active_backend: str = "unloaded"
        self._onnx_outputs_probabilities: bool = False
        self._extractor: Any = None
        self._model: Any = None

    @staticmethod
    def _inspect_onnx_emits_probabilities(ort_model: Any) -> bool:
        """Deterministically detect at load time whether the ONNX output is post-sigmoid probabilities."""
        session = getattr(ort_model, "model", None)
        if session is not None and hasattr(session, "get_outputs"):
            try:
                outputs = session.get_outputs()
                if outputs:
                    out_name = str(getattr(outputs[0], "name", "") or "").lower()
                    if any(tok in out_name for tok in ("prob", "sigmoid", "score")):
                        return True
                    if "logit" in out_name:
                        return False
            except Exception:
                pass
        # Check model config hint if available
        cfg = getattr(ort_model, "config", None)
        if cfg is not None and bool(getattr(cfg, "apply_sigmoid", False)):
            return True
        return False

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        from transformers import AutoFeatureExtractor  # type: ignore[import-not-found]

        kw: dict[str, Any] = {"trust_remote_code": True}
        if self.revision:
            kw["revision"] = self.revision
        self._extractor = AutoFeatureExtractor.from_pretrained(self.model_id, **kw)
        try:
            from optimum.onnxruntime import ORTModelForAudioClassification  # type: ignore[import-not-found]

            self._model = ORTModelForAudioClassification.from_pretrained(
                self.model_id,
                export=False,
                provider="CPUExecutionProvider",
                **kw,
            )
            self._onnx_outputs_probabilities = self._inspect_onnx_emits_probabilities(self._model)
            self.active_backend = "onnx"
        except Exception as exc:
            print(
                f"[WARN] ONNXCEDBackend: ONNX load/export failed ({type(exc).__name__}: {exc}); "
                "falling back to PyTorch CPU.",
                file=sys.stderr,
            )
            from transformers import AutoModelForAudioClassification  # type: ignore[import-not-found]

            self._model = AutoModelForAudioClassification.from_pretrained(self.model_id, **kw)
            self._model.eval()
            self.active_backend = "pytorch"

    def detect(self, audio_16k_mono: np.ndarray, sample_rate: int = 16000) -> list[AudioDetection]:
        self._ensure_loaded()
        import torch  # type: ignore[import-not-found]

        win = max(1, int(self.window_s * sample_rate))
        hop = max(1, int(self.hop_s * sample_rate))
        total = len(audio_16k_mono)
        if total == 0:
            return []

        id2label = getattr(self._model.config, "id2label", {})
        use_direct_ort_waveform = (
            self.active_backend == "onnx"
            and hasattr(self._model, "model")
            and "waveform" in getattr(self._model, "input_names", {})
        )
        detections: list[AudioDetection] = []
        pos = 0
        while pos < total:
            chunk = audio_16k_mono[pos : pos + win]
            if len(chunk) < int(0.25 * sample_rate):
                break
            t_start = round(pos / sample_rate, 2)
            t_end = round(min(total, pos + len(chunk)) / sample_rate, 2)

            if use_direct_ort_waveform:
                raw_out = self._model.model.run(
                    None,
                    {"waveform": np.asarray(chunk, dtype=np.float32)[None, :]},
                )[0][0]
                raw_arr = np.asarray(raw_out, dtype=np.float32)
                if self._onnx_outputs_probabilities:
                    probs = np.clip(raw_arr, 0.0, 1.0)
                else:
                    probs = 1.0 / (1.0 + np.exp(-np.clip(raw_arr, -50.0, 50.0)))
            else:
                inputs = self._extractor(chunk, sampling_rate=sample_rate, return_tensors="pt")
                with torch.no_grad():
                    outputs = self._model(**inputs)
                logits = outputs.logits[0]
                probs = torch.sigmoid(logits).cpu().numpy()
            top_indices = np.where(probs >= self.threshold)[0]
            for idx in top_indices:
                idx_int = int(idx)
                raw_label = id2label.get(idx_int, id2label.get(str(idx_int), f"class_{idx_int}"))
                label = _canonical_sfx(str(raw_label))
                detections.append(
                    AudioDetection(
                        t_start=t_start,
                        t_end=t_end,
                        src="ced",
                        sfx=label,
                        p=round(float(probs[idx_int]), 2),
                    )
                )
            if pos + win >= total:
                break
            pos += hop
        return detections


class OpenClipCLAP2Backend:
    """CPU CLAP2 zero-shot game-cue matcher (open_clip_torch>=4.2.1 factory API — P0-1)."""

    def __init__(
        self,
        model_id: str = CLAP2_MODEL_ID,
        threshold: float = 0.28,
        window_s: float = 1.5,
        hop_s: float = 0.5,
    ) -> None:
        self.model_id = model_id
        self.threshold = threshold
        self.window_s = window_s
        self.hop_s = hop_s
        self._model: Any = None
        self._audio_prep: Any = None
        self._tokenizer: Any = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        import open_clip  # type: ignore[import-not-found]

        hf_ref = f"hf-hub:{self.model_id}" if not self.model_id.startswith("hf-hub:") else self.model_id
        self._model, preprocess_factory = open_clip.create_model_from_pretrained(hf_ref, device="cpu")
        self._tokenizer = open_clip.get_tokenizer(hf_ref)
        self._model.eval()

        # open_clip_torch>=4.2.1 returns a preprocess factory for CLAP2 (P0-1)
        seq_len = getattr(getattr(getattr(self._model, "audio", None), "cfg", None), "audio_seq_len", None)
        try:
            self._audio_prep = preprocess_factory(seq_len) if seq_len is not None else preprocess_factory()
        except TypeError:
            self._audio_prep = preprocess_factory

    def detect(
        self,
        audio: np.ndarray,
        sample_rate: int,
        cues: list[str],
    ) -> list[AudioDetection]:
        if not cues or len(audio) == 0:
            return []
        self._ensure_loaded()
        import torch  # type: ignore[import-not-found]

        mono = audio.mean(axis=1) if audio.ndim > 1 else audio
        win = max(1, int(self.window_s * sample_rate))
        hop = max(1, int(self.hop_s * sample_rate))
        total = len(mono)

        text_tokens = self._tokenizer(cues)
        with torch.no_grad():
            try:
                text_feats = self._model.encode_text(text_tokens, normalize=True)
            except TypeError as exc:
                print(f"[WARN] CLAP2 encode_text(normalize=True) unsupported ({exc}); using manual L2 norm.", file=sys.stderr)
                text_feats = self._model.encode_text(text_tokens)
                text_feats = text_feats / text_feats.norm(dim=-1, keepdim=True)

        detections: list[AudioDetection] = []
        pos = 0
        while pos < total:
            chunk = mono[pos : pos + win]
            if len(chunk) < int(0.25 * sample_rate):
                break
            t_start = round(pos / sample_rate, 2)
            t_end = round(min(total, pos + len(chunk)) / sample_rate, 2)

            # CLAP2 preprocess expects (waveform_CN, sample_rate) -> dict of tensors; add batch dim (P0-1)
            audio_tensor = torch.from_numpy(np.asarray(chunk, dtype=np.float32)).unsqueeze(0)
            processed = self._audio_prep((audio_tensor, sample_rate))
            if isinstance(processed, dict):
                audio_inputs: Any = {k: (v[None] if hasattr(v, "ndim") else v) for k, v in processed.items()}
            else:
                audio_inputs = processed

            with torch.no_grad():
                try:
                    audio_feats = self._model.encode_audio(audio_inputs, normalize=True)
                except TypeError as exc:
                    print(f"[WARN] CLAP2 encode_audio(normalize=True) unsupported ({exc}); using manual L2 norm.", file=sys.stderr)
                    audio_feats = self._model.encode_audio(audio_inputs)
                    audio_feats = audio_feats / audio_feats.norm(dim=-1, keepdim=True)
                sims = (audio_feats @ text_feats.T).squeeze(0).cpu().numpy()

            for cue, score in zip(cues, sims, strict=True):
                prob = float(max(0.0, min(1.0, score)))
                if prob >= self.threshold:
                    detections.append(
                        AudioDetection(
                            t_start=t_start,
                            t_end=t_end,
                            src="clap2",
                            sfx=_canonical_sfx(cue),
                            p=round(prob, 2),
                        )
                    )
            if pos + win >= total:
                break
            pos += hop
        return detections


class Qwen3ASRAlignerBackend:
    """Conditional CPU Qwen3-ASR 1.7B + Qwen3-ForcedAligner-0.6B backend (P1-1)."""

    def __init__(
        self,
        asr_model_id: str = QWEN_ASR_MODEL_ID,
        aligner_model_id: str = QWEN_ALIGNER_MODEL_ID,
        window_pad_s: float = 0.25,
        max_window_s: float = 15.0,
    ) -> None:
        self.asr_model_id = asr_model_id
        self.aligner_model_id = aligner_model_id
        self.window_pad_s = window_pad_s
        self.max_window_s = max(2.0, float(max_window_s))
        self._model: Any = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        import torch  # type: ignore[import-not-found]
        from qwen_asr import Qwen3ASRModel  # type: ignore[import-not-found]

        self._model = Qwen3ASRModel.from_pretrained(
            self.asr_model_id,
            dtype=torch.float32,
            device_map="cpu",
            forced_aligner=self.aligner_model_id,
            forced_aligner_kwargs={"dtype": torch.float32, "device_map": "cpu"},
        )

    @staticmethod
    def _flatten_timestamps(raw_ts: Any) -> list[Any]:
        if not raw_ts:
            return []
        if isinstance(raw_ts, list) and raw_ts and isinstance(raw_ts[0], list):
            return [x for sub in raw_ts for x in sub]
        return list(raw_ts)

    def transcribe_segments(
        self,
        wav_path: Path,
        speech_windows: list[tuple[float, float]],
    ) -> list[AudioDetection]:
        if not speech_windows:
            return []
        self._ensure_loaded()
        audio, sr = load_wav_float32(wav_path)
        mono = audio.mean(axis=1) if audio.ndim > 1 else audio
        total_s = len(mono) / float(sr) if sr > 0 else 0.0

        detections: list[AudioDetection] = []
        # Split long continuous speech windows into bounded sub-windows (P2-5)
        bounded_windows: list[tuple[float, float]] = []
        for w_start, w_end in speech_windows:
            cur = float(w_start)
            end = float(w_end)
            while cur < end:
                sub_end = min(end, cur + self.max_window_s)
                bounded_windows.append((cur, sub_end))
                cur = sub_end

        for w_start, w_end in bounded_windows:
            pad_start = max(0.0, w_start - self.window_pad_s)
            pad_end = min(total_s, w_end + self.window_pad_s)
            i0 = int(round(pad_start * sr))
            i1 = int(round(pad_end * sr))
            if i1 <= i0:
                continue
            slice_arr = np.asarray(mono[i0:i1], dtype=np.float32)
            # Resample explicitly to 16 kHz mono so non-16kHz captures don't depend on internal resampler (P2-5)
            slice_16k = to_mono_16k(slice_arr, sr)
            results = self._model.transcribe(audio=(slice_16k, 16000), return_time_stamps=True)
            if not isinstance(results, list):
                results = [results]
            for item in results:
                text = str(getattr(item, "text", "") or "").strip()
                if not text:
                    continue
                ts_items = self._flatten_timestamps(getattr(item, "time_stamps", None))
                if ts_items:
                    rel_s = float(getattr(ts_items[0], "start_time", getattr(ts_items[0], "start", 0.0)))
                    rel_e = float(getattr(ts_items[-1], "end_time", getattr(ts_items[-1], "end", pad_end - pad_start)))
                    t_start = round(max(pad_start, min(pad_end, pad_start + rel_s)), 2)
                    t_end = round(max(t_start, min(pad_end, pad_start + rel_e)), 2)
                else:
                    t_start = round(max(pad_start, min(pad_end, w_start)), 2)
                    t_end = round(max(t_start, min(pad_end, w_end)), 2)
                raw_conf = getattr(item, "confidence", None)
                conf = round(float(raw_conf), 2) if raw_conf is not None else None
                detections.append(
                    AudioDetection(
                        t_start=t_start,
                        t_end=t_end,
                        src="qwen3-asr",
                        sfx=None,
                        p=conf,
                        dialogue=text,
                    )
                )
        return detections


def extract_speech_windows(
    ced_detections: list[AudioDetection],
    speech_threshold: float = 0.40,
    merge_gap_s: float = 0.75,
) -> list[tuple[float, float]]:
    """Merge CED speech-like detections into contiguous windows for conditional ASR."""
    raw_windows = sorted(
        (d.t_start, d.t_end)
        for d in ced_detections
        if _is_speech_label(d.sfx) and (d.p is not None and d.p >= speech_threshold)
    )
    if not raw_windows:
        return []
    merged: list[list[float]] = [[raw_windows[0][0], raw_windows[0][1]]]
    for start, end in raw_windows[1:]:
        if start <= merged[-1][1] + merge_gap_s:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [(round(w[0], 2), round(w[1], 2)) for w in merged]


def merge_audio_detections(
    clip_id: str,
    detections: list[AudioDetection],
    overlap_tolerance_s: float = 0.25,
) -> list[dict[str, Any]]:
    """Merge overlapping CED + CLAP2 detections of the same canonical SFX and emit .audio.jsonl schema."""
    sfx_items = [d for d in detections if d.sfx is not None]
    dialogue_items = [d for d in detections if d.dialogue is not None]

    sfx_items.sort(key=lambda d: (_canonical_sfx(d.sfx or ""), d.t_start, d.t_end))
    merged_sfx: list[dict[str, Any]] = []

    for det in sfx_items:
        canon = _canonical_sfx(det.sfx or "")
        if (
            merged_sfx
            and merged_sfx[-1]["sfx"] == canon
            and det.t_start <= merged_sfx[-1]["t_end"] + overlap_tolerance_s
        ):
            cur = merged_sfx[-1]
            cur["t_start"] = round(min(cur["t_start"], det.t_start), 2)
            cur["t_end"] = round(max(cur["t_end"], det.t_end), 2)
            if det.src not in cur["src"]:
                cur["src"].append(det.src)
                cur["src"].sort()
            if det.p is not None:
                cur["p"] = round(max(cur["p"] or 0.0, det.p), 2)
        else:
            merged_sfx.append(
                {
                    "clip_id": clip_id,
                    "t_start": round(det.t_start, 2),
                    "t_end": round(det.t_end, 2),
                    "src": [det.src],
                    "sfx": canon,
                    "p": round(det.p, 2) if det.p is not None else None,
                    "dialogue": None,
                }
            )

    merged_dialogue = [
        {
            "clip_id": clip_id,
            "t_start": round(det.t_start, 2),
            "t_end": round(det.t_end, 2),
            "src": [det.src],
            "sfx": None,
            "p": round(det.p, 2) if det.p is not None else None,
            "dialogue": det.dialogue,
        }
        for det in dialogue_items
    ]

    all_records = merged_sfx + merged_dialogue
    all_records.sort(key=lambda r: (r["t_start"], r["t_end"], r["sfx"] or "", r["dialogue"] or ""))
    return all_records


def process_audio_clip(
    clip: ClipItem,
    workspace: Path,
    *,
    ced_backend: CEDBackend,
    clap2_backend: CLAP2Backend,
    asr_backend: QwenASRBackend | None = None,
    speech_threshold: float = 0.40,
    skip_existing: bool = True,
) -> Path:
    """Process one clip's .wav into queue/pass1_audio/<clip_id>.audio.jsonl."""
    if clip.wav_path is None or not clip.wav_path.exists():
        raise FileNotFoundError(f"Missing .wav for clip '{clip.clip_id}'")

    dirs = ensure_workspace_dirs(workspace)
    out_path = dirs["pass1_audio"] / f"{clip.clip_id}.audio.jsonl"
    if skip_existing and out_path.exists():
        return out_path

    audio, sr = load_wav_float32(clip.wav_path)
    audio_16k = to_mono_16k(audio, sr)

    ced_dets = ced_backend.detect(audio_16k, sample_rate=16000)
    cues = load_clap2_cues(workspace, clip.game)
    orig_thresh = getattr(clap2_backend, "threshold", None)
    if orig_thresh is not None:
        game_thresh = load_clap2_threshold_for_game(workspace, clip.game, float(orig_thresh))
        clap2_backend.threshold = game_thresh  # type: ignore[attr-defined]
    try:
        clap2_dets = clap2_backend.detect(audio, sr, cues)
    finally:
        if orig_thresh is not None:
            clap2_backend.threshold = orig_thresh  # type: ignore[attr-defined]

    asr_dets: list[AudioDetection] = []
    if asr_backend is not None:
        speech_windows = extract_speech_windows(ced_dets, speech_threshold=speech_threshold)
        if speech_windows:
            asr_dets = asr_backend.transcribe_segments(clip.wav_path, speech_windows)

    records = merge_audio_detections(clip.clip_id, ced_dets + clap2_dets + asr_dets)
    atomic_write_jsonl(out_path, records)
    return out_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="EchoSight Pass 1 CPU Audio Team worker")
    parser.add_argument(
        "--device",
        default="cpu",
        choices=["cpu"],
        help="Execution device (strictly 'cpu' to avoid GPU VRAM contention).",
    )
    parser.add_argument("--workspace", type=Path, default=None, help="Workspace root (default: auto-detect)")
    parser.add_argument("--station", default="all", help="Station ID from stations_manifest.json, or 'all'")
    parser.add_argument("--batch-size", type=int, default=None, help="Locked hopper batch size (default: manifest or 10; 0=all)")
    parser.add_argument("--stop-at", default=None, help="Clean Cron stop time in 24h HH:MM (e.g. 06:30)")
    parser.add_argument("--max-minutes", type=float, default=None, help="Max runtime minutes before clean pause")
    parser.add_argument("--ced-threshold", type=float, default=0.35, help="CED AudioSet probability threshold")
    parser.add_argument("--ced-revision", default=None, help="Optional pinned Hugging Face revision/SHA for CED")
    parser.add_argument("--clap2-threshold", type=float, default=0.28, help="CLAP2 cosine cue threshold")
    parser.add_argument("--speech-threshold", type=float, default=0.40, help="CED speech threshold to trigger ASR")
    parser.add_argument("--disable-asr", action="store_true", help="Skip conditional Qwen3-ASR + ForcedAligner")
    parser.add_argument("--force", action="store_true", help="Re-process clips even if .audio.jsonl already exists")
    parser.add_argument("--dry-run", action="store_true", help="List discovered complete clip pairs without running models")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    workspace = (args.workspace or default_workspace_root()).resolve()
    ensure_workspace_dirs(workspace)
    default_bs, default_stop = get_manifest_batch_defaults(workspace)
    batch_size = args.batch_size if args.batch_size is not None else default_bs
    stop_at = args.stop_at if args.stop_at is not None else default_stop
    clock = StopClock(stop_at=stop_at, max_minutes=args.max_minutes)

    batch_info, clips = claim_or_resume_active_batch(
        workspace,
        batch_size=batch_size,
        station_filter=args.station,
        require_ext="pair",
        dry_run=args.dry_run,
    )
    if args.dry_run:
        summary = {
            "stage": "pass1_audio",
            "dry_run": True,
            "workspace": str(workspace),
            "station": args.station,
            "batch_id": batch_info.get("batch_id") if batch_info else None,
            "clips_found": len(clips),
            "clip_ids": [c.clip_id for c in clips],
        }
        print(json.dumps(summary, separators=(",", ":")))
        return 0

    ced = ONNXCEDBackend(threshold=args.ced_threshold, revision=args.ced_revision)
    clap2 = OpenClipCLAP2Backend(threshold=args.clap2_threshold)
    asr: QwenASRBackend | None = None if args.disable_asr else Qwen3ASRAlignerBackend()

    processed = 0
    failed = 0
    stopped_early = False
    stop_reason: str | None = None
    batch_id = batch_info.get("batch_id") if batch_info else None
    try:
        for clip in clips:
            should_stop, reason = clock.check()
            if should_stop:
                stopped_early = True
                stop_reason = reason
                break
            touch_worker_heartbeat(workspace, "pass1_audio", batch_id=batch_id)
            result = run_with_single_retry(
                lambda c=clip: process_audio_clip(
                    c,
                    workspace,
                    ced_backend=ced,
                    clap2_backend=clap2,
                    asr_backend=asr,
                    speech_threshold=args.speech_threshold,
                    skip_existing=not args.force,
                ),
                workspace=workspace,
                clip_id=clip.clip_id,
                stage="pass1_audio",
            )
            if result is not None:
                processed += 1
            else:
                failed += 1
    finally:
        clear_worker_heartbeat(workspace, "pass1_audio")

    print(
        json.dumps(
            {
                "stage": "pass1_audio",
                "device": args.device,
                "station": args.station,
                "batch_id": batch_id,
                "total": len(clips),
                "processed": processed,
                "failed": failed,
                "stopped_early": stopped_early,
                "stop_reason": stop_reason,
            },
            separators=(",", ":"),
        )
    )
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
