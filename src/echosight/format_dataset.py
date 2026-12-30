"""Decoupled, Streaming Raw-to-Control Dataset Formatter (Milestone 2 / Control Baseline).

Streams audio slices directly via wave.Wave_read.setpos() + readframes() so audio slicing
uses minimal RAM even for multi-hour captures while producing:
  - 1280x720 downscaled JPEG frames (cv2.INTER_AREA)
  - 200 ms 16 kHz mono PCM WAV slices (3,200 samples each)
  - Lumine <|action_start|> dX dY dZ ; k1 ; k2 ; k3 ; k4 ; k5 ; k6 <|action_end|> targets
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import json
import logging
import os
import random
import re
import shutil
import sys
import tempfile
import threading
import time
import wave
from collections.abc import Callable
from pathlib import Path
from typing import Any, TextIO

import cv2
import numpy as np

from echosight.action_format import format_action_token_v2, parse_action_token, parse_threat_and_action_token
from echosight.arbiter import (
    EMPTY_THOUGHT_PREFILL,
    ArbiterConfig,
    DeterministicArbiter,
    TickObservation,
    downsample_gray,
    map_teacher_to_threat,
    paint_high_contrast_cursor,
)
from echosight.capture_audio import fold_to_stereo_int16
from echosight.config import (
    CaptureConfig,
    detect_jpeg_chroma,
    is_non_game_fg_window,
    jpeg_encode_params,
    normalize_jpeg_chroma,
    sanitize_slug,
)
from echosight.game_profiles import build_stateful_zone_a_prompt, load_game_profile
from echosight.wav_utils import _SegmentedWavReader, read_wav_int16, read_wav_slice_int16  # noqa: F401

logger = logging.getLogger(__name__)

_TRAILING_NUM_RE = re.compile(r"^(.*?)_(\d+)$")
_DATE_EXACT_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_GEMMA4_THOUGHT_RE = re.compile(r"<\|channel>thought\n(?:(.*?)\n)?<channel\|>", re.DOTALL)
_LEGACY_THOUGHT_RE = re.compile(r"<thought>(.*?)</thought>", re.DOTALL)


_LEFT_WORDS_RE = re.compile(r"\b(?:turn|turning|look|looking|pan|panning)\s+left\b", re.IGNORECASE)
_RIGHT_WORDS_RE = re.compile(r"\b(?:turn|turning|look|looking|pan|panning)\s+right\b", re.IGNORECASE)
_RECOVERY_CTRLS: frozenset[str] = frozenset({"STALL", "LOOP_WARN", "RECOVERY_1", "MENU_STUCK"})
_COMBAT_INTERACT_KEYS: frozenset[str] = frozenset({"LMB", "RMB", "F", "E", "Q", "R", "G", "X"})
_WASD_KEYS: frozenset[str] = frozenset({"W", "A", "S", "D"})


def has_thought_lr_sign_mismatch(thought: str, dx: int, *, min_abs_dx: int = 15) -> bool:
    """Return True if a thought explicitly says turn/look/pan left/right contradicting `dx` sign."""
    if abs(int(dx)) < min_abs_dx or not thought:
        return False
    said_left = bool(_LEFT_WORDS_RE.search(thought))
    said_right = bool(_RIGHT_WORDS_RE.search(thought))
    if said_left == said_right:
        return False
    return (said_left and dx > 0) or (said_right and dx < 0)


def _trajectory_rebalance_copies(rec: dict[str, Any], rng: random.Random) -> int:
    """Compute trajectory-level repeat/drop factor (0, 1, 2, or 4) for `stateful_v2` rebalancing."""
    turns = rec.get("turns") or []
    n = len(turns)
    if n == 0:
        return 0
    game_low = str(rec.get("game") or "").lower()
    has_recovery = False
    has_thought = False
    has_high_threat = False
    has_combat_or_interact = False
    has_portal_shot = False
    has_menu_click = False
    pure_none_turns = 0
    pure_w_turns = 0
    wasd_only_turns = 0
    dx_zero_turns = 0

    for t in turns:
        if t.get("ctrl") in _RECOVERY_CTRLS:
            has_recovery = True
        if t.get("has_thought"):
            has_thought = True
        if t.get("threat") in ("T3", "T4"):
            has_high_threat = True
        try:
            _th, aw = parse_threat_and_action_token(t["assistant"], strict=False)
        except Exception:
            continue
        if aw.dx == 0:
            dx_zero_turns += 1
        all_keys = {k for sl in aw.slices for k in sl}
        if all_keys & _COMBAT_INTERACT_KEYS:
            has_combat_or_interact = True
        if "portal" in game_low and (all_keys & {"LMB", "RMB"}):
            has_portal_shot = True
        if t.get("cur") == "FREE" and "LMB" in all_keys:
            has_menu_click = True
        if all(len(sl) == 0 for sl in aw.slices):
            pure_none_turns += 1
        elif all(sl == ("W",) for sl in aw.slices):
            pure_w_turns += 1
        if all_keys and all_keys.issubset(_WASD_KEYS):
            wasd_only_turns += 1

    # Priority oversampling (never drop)
    if has_recovery:
        return 4
    if has_portal_shot or has_menu_click:
        return 2
    if has_thought or has_high_threat or has_combat_or_interact:
        return 1

    # Derank redundant idle / straight-W / flat-WASD stretches
    if pure_none_turns / n >= 0.85:
        return 1 if rng.random() < 0.35 else 0
    if pure_w_turns / n >= 0.70:
        return 1 if rng.random() < 0.40 else 0
    if wasd_only_turns / n >= 0.85 and dx_zero_turns / n >= 0.75:
        return 1 if rng.random() < 0.70 else 0
    return 1


def _rebalance_train_manifest(manifest_path: Path, *, seed: int = 1337) -> dict[str, int]:
    """Rewrite a train trajectory manifest in-place with deterministic `stateful_v2` rebalancing."""
    rng = random.Random(f"rebalance_v2:{seed}")  # noqa: S311
    kept_lines: list[str] = []
    counts = {"input_trajs": 0, "output_trajs": 0, "dropped": 0, "oversampled_added": 0}
    with manifest_path.open("r", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line:
                continue
            counts["input_trajs"] += 1
            rec = json.loads(line)
            copies = _trajectory_rebalance_copies(rec, rng)
            if copies == 0:
                counts["dropped"] += 1
            else:
                if copies > 1:
                    counts["oversampled_added"] += copies - 1
                for _ in range(copies):
                    kept_lines.append(line + "\n")
                counts["output_trajs"] += copies
    tmp = manifest_path.with_name(f".{manifest_path.name}.{os.getpid()}.reb.tmp")
    with tmp.open("w", encoding="utf-8") as out_fh:
        out_fh.writelines(kept_lines)
        out_fh.flush()
        os.fsync(out_fh.fileno())
    _replace_with_retry(tmp, manifest_path)
    return counts


def _replace_with_retry(src: Path, dst: Path, *, retries: int = 5, delay_s: float = 0.05) -> None:
    """Atomically replace dst with src, retrying transient Windows PermissionError locks (L3/P1-10)."""
    for attempt in range(retries):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt + 1 >= retries:
                raise
            time.sleep(delay_s * (attempt + 1))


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


@functools.lru_cache(maxsize=32)
def _build_lowpass_fir_kernel(src_sample_rate: int, target_sample_rate: int, taps: int) -> np.ndarray:
    """Cached windowed-sinc Blackman low-pass FIR kernel (0.84 * Nyquist_target)."""
    fc = 0.42 * (target_sample_rate / float(src_sample_rate))
    n = np.arange(taps, dtype=np.float64) - (taps - 1) / 2.0
    kernel = np.sinc(2.0 * fc * n) * np.blackman(taps)
    kernel /= float(np.sum(kernel))
    kernel.setflags(write=False)
    return kernel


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
    kernel = _build_lowpass_fir_kernel(int(src_sample_rate), int(target_sample_rate), int(taps))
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
        # Keep the trailing causal window immediately preceding the action tick (P1-2)
        mono = mono[-target_samples:]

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


_SKIP_SCAN_DIRS = frozenset({"frames", "audio", "frames_720p", "chunks", "__pycache__", ".git"})


def discover_sessions(raw_dir: Path) -> list[Path]:
    """Find all raw session directories under raw_dir containing ticks.jsonl via fast os.scandir."""
    if not raw_dir.exists():
        return []
    if (raw_dir / "ticks.jsonl").exists():
        return [raw_dir]

    found: list[Path] = []
    stack: list[Path] = [raw_dir]
    while stack:
        current = stack.pop()
        try:
            with os.scandir(current) as it:
                subdirs: list[Path] = []
                has_ticks = False
                for entry in it:
                    if entry.name == "ticks.jsonl" and entry.is_file(follow_symlinks=False):
                        has_ticks = True
                    elif entry.is_dir(follow_symlinks=False):
                        if entry.name.lower() not in _SKIP_SCAN_DIRS and not entry.name.startswith(".staging_"):
                            subdirs.append(Path(entry.path))
                if has_ticks:
                    found.append(current)
                else:
                    stack.extend(subdirs)
        except OSError:
            continue
    return sorted(found, key=_session_path_sort_key)


def _extract_thought_text(assistant_text: str) -> str:
    """Extract inner text from native Gemma 4 (<|channel>thought...<channel|>) or legacy <thought> blocks."""
    match = _GEMMA4_THOUGHT_RE.search(assistant_text)
    if match:
        return (match.group(1) or "").strip()
    match = _LEGACY_THOUGHT_RE.search(assistant_text)
    return match.group(1).strip() if match else ""


def load_distill_annotations(
    train_jsonl: Path,
    *,
    session_dir: Path | None = None,
    include_empty_thought: bool = False,
) -> dict[int, dict[str, Any]]:
    """Load Gemini teacher annotations keyed by window_idx from train_gemma4.jsonl.

    When *session_dir* is given and a row carries ``meta.session_dir`` (multi-session batches),
    only rows belonging to that session are loaded so overlapping window indices never collide (C-3).
    When *include_empty_thought* is True (stateful SFT), L0 annotations carrying an empty thought
    channel (including all ``T4`` reflex-lockout rows) are retained as long as ``threat_level`` or
    ``event_type`` metadata is present.
    """
    annotations: dict[int, dict[str, Any]] = {}
    if not train_jsonl.exists():
        return annotations
    target_resolved = session_dir.resolve() if session_dir is not None else None
    with train_jsonl.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                logger.warning("Skipping corrupt distill JSONL line %d in %s: %s", line_no, train_jsonl, exc)
                continue
            if not isinstance(row, dict):
                continue
            meta = row.get("meta")
            if not isinstance(meta, dict) or "window_idx" not in meta:
                continue
            row_sdir = meta.get("session_dir")
            if target_resolved is not None and isinstance(row_sdir, str) and row_sdir.strip():
                try:
                    if Path(row_sdir).resolve() != target_resolved:
                        continue
                except OSError:
                    continue
            try:
                win_idx = int(meta["window_idx"])
            except (TypeError, ValueError):
                continue
            assistant_text = str(row.get("assistant", ""))
            thought = _extract_thought_text(assistant_text)
            event_type = str(meta.get("event_type", "")).strip()
            threat_level = str(meta.get("threat_level") or "").strip().upper()
            if not thought and not (include_empty_thought and (threat_level or event_type)):
                continue
            if win_idx in annotations:
                logger.warning("Duplicate window_idx %d in %s; keeping latest row.", win_idx, train_jsonl)
            after_thought = ""
            if "\n<channel|>" in assistant_text:
                after_thought = assistant_text.split("\n<channel|>", 1)[1].strip()
            elif "<channel|>" in assistant_text:
                after_thought = assistant_text.split("<channel|>", 1)[1].strip()
            elif "</thought>" in assistant_text:
                after_thought = assistant_text.split("</thought>", 1)[1].strip()
            event_category = str(meta.get("event_category", "")).strip()
            if not event_category and event_type:
                try:
                    from echosight.distillation import EVENT_TYPE_TO_CATEGORY

                    event_category = EVENT_TYPE_TO_CATEGORY.get(event_type, "")
                except ImportError:
                    event_category = ""
            annotations[win_idx] = {
                "thought": thought,
                "ui_mode": str(meta.get("ui_mode", "")).strip(),
                "event_type": event_type,
                "event_category": event_category,
                "threat_level": threat_level,
                "audio_cue": meta.get("audio_cue") if isinstance(meta.get("audio_cue"), bool) else None,
                "needs_thought": meta.get("needs_thought") if isinstance(meta.get("needs_thought"), bool) else None,
                "teacher_model": str(meta.get("teacher_model", "")).strip(),
                "chunk_id": str(meta.get("chunk_id", "")).strip(),
                "expected_action_token": after_thought,
            }
    return annotations


_DISTILL_TRAIN_FILENAMES: tuple[str, ...] = ("train_gemma4.jsonl", "train_gemma4_local.jsonl")


def _discover_distill_train_files(distill_dir: Path) -> list[Path]:
    """Find train_gemma4.jsonl and/or Hopper train_gemma4_local.jsonl under distill_dir."""
    direct = [distill_dir / name for name in _DISTILL_TRAIN_FILENAMES if (distill_dir / name).exists()]
    if direct:
        return direct
    found: list[Path] = []
    for name in _DISTILL_TRAIN_FILENAMES:
        found.extend(sorted(distill_dir.rglob(name)))
    return found


def index_distill_outputs(distill_dir: Path) -> tuple[dict[Path, Path], dict[str, list[Path]]]:
    """Index train_gemma4.jsonl & Hopper train_gemma4_local.jsonl under distill_dir by exact session_dir(s) (C-3)."""
    by_exact: dict[Path, Path] = {}
    by_name: dict[str, list[Path]] = {}
    if not distill_dir.exists():
        return by_exact, by_name

    candidates = _discover_distill_train_files(distill_dir)

    for train_path in candidates:
        manifest_path = train_path.parent / "chunks_manifest.json"
        indexed_any = False
        if manifest_path.exists():
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                if isinstance(manifest, dict):
                    # Multi-session manifest: index EVERY source session (C-3)
                    sessions_list = manifest.get("sessions")
                    if isinstance(sessions_list, list) and sessions_list:
                        for s_entry in sessions_list:
                            if isinstance(s_entry, dict) and isinstance(s_entry.get("session_dir"), str):
                                s_str = s_entry["session_dir"].strip()
                                if s_str:
                                    sp = Path(s_str)
                                    by_exact[sp.resolve()] = train_path
                                    if train_path not in by_name.setdefault(sp.name.lower(), []):
                                        by_name[sp.name.lower()].append(train_path)
                                    indexed_any = True
                    sess_str = manifest.get("session_dir")
                    if isinstance(sess_str, str) and sess_str.strip():
                        sess_path = Path(sess_str)
                        by_exact[sess_path.resolve()] = train_path
                        if train_path not in by_name.setdefault(sess_path.name.lower(), []):
                            by_name[sess_path.name.lower()].append(train_path)
                        indexed_any = True
            except Exception as exc:
                logger.warning("Failed reading %s: %s", manifest_path, exc)

        # Hopper pass2_final/train_gemma4_local.jsonl has no chunks_manifest.json:
        # index every distinct meta.session_dir directly from its rows so multi-session
        # Hopper batches stay strictly isolated per session_dir.
        if not indexed_any:
            try:
                with train_path.open("r", encoding="utf-8") as fh:
                    for raw_line in fh:
                        line = raw_line.strip()
                        if not line:
                            continue
                        try:
                            row = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        meta = row.get("meta") if isinstance(row, dict) else None
                        s_str = meta.get("session_dir") if isinstance(meta, dict) else None
                        if isinstance(s_str, str) and s_str.strip():
                            sp = Path(s_str.strip())
                            try:
                                by_exact[sp.resolve()] = train_path
                            except OSError:
                                pass
                            if train_path not in by_name.setdefault(sp.name.lower(), []):
                                by_name[sp.name.lower()].append(train_path)
                            indexed_any = True
            except OSError as exc:
                logger.warning("Failed scanning %s: %s", train_path, exc)

        if not indexed_any:
            # Fallback: match by work directory folder name
            if train_path not in by_name.setdefault(train_path.parent.name.lower(), []):
                by_name[train_path.parent.name.lower()].append(train_path)

    return by_exact, by_name


def _resolve_distill_train_path(
    session_dir: Path,
    by_exact: dict[Path, Path],
    by_name: dict[str, list[Path]],
    *,
    single_work_dir: Path | None = None,
) -> Path | None:
    """Resolve the matching train_gemma4.jsonl or train_gemma4_local.jsonl for a raw session_dir."""
    resolved = session_dir.resolve()
    if resolved in by_exact:
        return by_exact[resolved]
    matches = by_name.get(session_dir.name.lower(), [])
    if len(matches) == 1:
        logger.info("Matched distill output for %s by folder name: %s", session_dir.name, matches[0])
        return matches[0]
    if len(matches) > 1:
        logger.warning(
            "Ambiguous distill outputs for session %s (%d candidates); skipping distill merge for this session.",
            session_dir.name,
            len(matches),
        )
        return None
    if single_work_dir is not None:
        manifest_path = single_work_dir / "chunks_manifest.json"
        if not manifest_path.exists():
            for name in _DISTILL_TRAIN_FILENAMES:
                cand = single_work_dir / name
                if cand.exists():
                    return cand
    logger.warning("No matching train_gemma4.jsonl / train_gemma4_local.jsonl found for session %s.", session_dir.name)
    return None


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


def _build_fixed_history_images(
    out_frames_dir: Path,
    manifest_root: Path,
    win_idx: int,
    fallback_frame: Path,
) -> list[str]:
    """Return a fixed-length 4-image history list [w-3, w-2, w-1, w], padding missing frames safely (M7)."""
    resolved: list[Path] = []
    last_good = fallback_frame
    candidates = [out_frames_dir / f"{max(0, win_idx - offset):06d}.jpg" for offset in (3, 2, 1, 0)]
    first_existing = next((p for p in candidates if p.exists()), fallback_frame)
    last_good = first_existing
    for cand in candidates:
        if cand.exists():
            last_good = cand
        resolved.append(last_good)
    return [str(p.relative_to(manifest_root).as_posix()) for p in resolved]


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
    skip_stale_dxgi: bool = True,
    annotations_by_window: dict[int, dict[str, Any]] | None = None,
    distill_only: bool = False,
    staging_root: Path | None = None,
) -> list[dict]:
    """Stream-format one raw session into 720p JPEGs + 16 kHz mono WAVs (+ optional distilled thoughts).

    When `staging_root` is provided (used by `format_dataset` for H4 atomic swap), session files
    are written into `staging_root / session_id` while manifest paths remain relative to `out_root`.
    When `manifest_fp` is provided, rows are streamed straight to disk without holding the
    full dataset manifest in memory, and the returned list is empty.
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

    if distill_only and not annotations_by_window:
        return []

    resolved_out_root = out_root.resolve()
    write_root = staging_root.resolve() if staging_root is not None else resolved_out_root
    out_session_dir = (write_root / session_id).resolve()
    if not out_session_dir.is_relative_to(write_root) or out_session_dir == write_root:
        raise ValueError(f"Refusing to write formatted output outside out_root: {out_session_dir}")

    out_frames_dir = out_session_dir / "frames"
    out_audio_dir = out_session_dir / "audio"
    out_frames_dir.mkdir(parents=True, exist_ok=True)
    out_audio_dir.mkdir(parents=True, exist_ok=True)
    if staging_root is None:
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

    encode_params = jpeg_encode_params(cv2, jpeg_quality)
    records: list[dict] = []
    skipped_rows = 0
    skipped_stale = 0
    written_rows = 0
    annotated_rows = 0
    prev_dxgi_ts: float | None = None

    # C-4: Populate needed_history_frames whenever annotations exist (both distill_only and hybrid mode!)
    needed_history_frames: set[int] = set()
    history_only_written: set[int] = set()
    referenced_history_frames: set[int] = set()
    if annotations_by_window:
        for w_idx in annotations_by_window:
            for offset in (3, 2, 1, 0):
                needed_history_frames.add(max(0, w_idx - offset))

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

                raw_dxgi = row.get("dxgi_frame_ts")
                dxgi_ts: float | None = None
                if raw_dxgi is not None:
                    try:
                        dxgi_ts = float(raw_dxgi)
                    except (TypeError, ValueError):
                        dxgi_ts = None
                is_stale_dxgi = dxgi_ts is not None and prev_dxgi_ts is not None and dxgi_ts == prev_dxgi_ts
                if dxgi_ts is not None:
                    prev_dxgi_ts = dxgi_ts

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

                # C-2: Skip alt-tabbed non-game desktop/browser/password-manager windows
                if is_non_game_fg_window(row.get("fg_window"), display_game):
                    skipped_rows += 1
                    continue

                ann = annotations_by_window.get(win_idx) if annotations_by_window is not None else None
                is_history_only = bool(
                    ann is None
                    and win_idx in needed_history_frames
                    and (distill_only or (skip_stale_dxgi and is_stale_dxgi))
                )

                if distill_only and ann is None and not is_history_only:
                    continue

                if skip_stale_dxgi and is_stale_dxgi and not is_history_only:
                    skipped_stale += 1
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

                if is_history_only:
                    history_only_written.add(win_idx)
                    continue
                history_only_written.discard(win_idx)

                try:
                    a_start = max(0, int(row.get("audio_sample_start", 0)))
                    a_end = max(a_start, int(row.get("audio_sample_end", a_start)))
                except (TypeError, ValueError):
                    skipped_rows += 1
                    continue

                # If an OS stall made the recorded span longer than audio_window_ms, keep the
                # trailing causal 200 ms immediately preceding the action window (P1-2).
                window_frames = int(round(audio_reader.sample_rate * (audio_window_ms / 1000.0)))
                if window_frames > 0 and (a_end - a_start) > window_frames:
                    a_start = a_end - window_frames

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

                action_token = str(row["action_token"])
                rec: dict = {
                    "session_id": session_id,
                    "game": display_game,
                    "tag": tag,
                    "window_idx": win_idx,
                    "image": str(dst_frame_path.relative_to(write_root).as_posix()),
                    "audio": str(dst_audio_path.relative_to(write_root).as_posix()),
                    "action_token": action_token,
                }
                if annotations_by_window is not None:
                    if ann is not None:
                        exp_tok = ann.get("expected_action_token", "")
                        if exp_tok and exp_tok != action_token:
                            logger.warning(
                                "Session %s window %d: distill action_token mismatch (%r != %r); rejecting annotation (C-3).",
                                session_dir.name,
                                win_idx,
                                exp_tok[:40],
                                action_token[:40],
                            )
                            ann = None
                    if ann is not None:
                        for offset in (3, 2, 1, 0):
                            referenced_history_frames.add(max(0, win_idx - offset))
                        hist_imgs = _build_fixed_history_images(
                            out_frames_dir=out_frames_dir,
                            manifest_root=write_root,
                            win_idx=win_idx,
                            fallback_frame=dst_frame_path,
                        )
                        rec["has_thought"] = True
                        rec["thought"] = ann["thought"]
                        rec["ui_mode"] = ann["ui_mode"]
                        rec["event_type"] = ann["event_type"]
                        if ann.get("event_category"):
                            rec["event_category"] = ann["event_category"]
                        if ann.get("audio_cue") is not None:
                            rec["audio_cue"] = ann["audio_cue"]
                        if ann.get("needs_thought") is not None:
                            rec["needs_thought"] = ann["needs_thought"]
                        if ann.get("teacher_model"):
                            rec["teacher_model"] = ann["teacher_model"]
                        rec["chunk_id"] = ann["chunk_id"]
                        rec["history_images"] = hist_imgs
                        rec["target"] = f"<|channel>thought\n{ann['thought']}\n<channel|>{action_token}"
                        annotated_rows += 1
                    else:
                        if distill_only:
                            continue
                        rec["has_thought"] = False
                        rec["target"] = action_token

                written_rows += 1
                if manifest_fp is not None:
                    manifest_fp.write(json.dumps(rec, ensure_ascii=False) + "\n")
                else:
                    records.append(rec)

        # F-13: Remove any history-only JPEGs not referenced by surviving annotated rows
        for orphan_idx in history_only_written - referenced_history_frames:
            try:
                (out_frames_dir / f"{orphan_idx:06d}.jpg").unlink(missing_ok=True)
            except OSError:
                pass
    finally:
        audio_reader.close()

    if skipped_rows > 0 or skipped_stale > 0:
        logger.warning(
            "Session %s: formatted %d windows (annotated=%d), skipped %d stale DXGI and %d corrupt/missing rows.",
            session_dir.name,
            written_rows,
            annotated_rows,
            skipped_stale,
            skipped_rows,
        )

    return records


def _commit_staged_sessions(staging_root: Path, out_dir: Path) -> None:
    """Move all staged session directories into out_dir cleanly on completed run (H4)."""
    for staged_dir in staging_root.iterdir():
        if not staged_dir.is_dir():
            continue
        target_dir = out_dir / staged_dir.name
        if target_dir.exists():
            shutil.rmtree(target_dir)
        shutil.move(str(staged_dir), str(target_dir))


def _detect_session_jpeg_chroma(session_dir: Path) -> str | None:
    """Return normalized session raw JPEG chroma ('444' or '420'), using meta.json then SOF fallback."""
    meta_path = session_dir / "meta.json"
    if meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if isinstance(meta, dict):
                norm = normalize_jpeg_chroma(meta.get("jpeg_chroma"))
                if norm is not None:
                    return norm
        except (OSError, json.JSONDecodeError):
            pass

    frames_dir = session_dir / "frames"
    if frames_dir.is_dir():
        try:
            with os.scandir(frames_dir) as it:
                jpgs = sorted(
                    (Path(e.path) for e in it if e.is_file(follow_symlinks=False) and e.name.lower().endswith(".jpg")),
                    key=lambda p: p.name,
                )
            if jpgs:
                return normalize_jpeg_chroma(detect_jpeg_chroma(jpgs[0]))
        except OSError:
            pass
    return None


def _filter_sessions_by_chroma(sessions: list[Path], jpeg_chroma: str) -> list[Path]:
    """Filter discovered raw sessions by chroma mode ('any', '444', or '420')."""
    mode = str(jpeg_chroma or "any").strip().lower()
    if mode == "any":
        return sessions
    target = normalize_jpeg_chroma(mode)
    if target is None:
        raise ValueError(f"Invalid jpeg_chroma filter {jpeg_chroma!r}; expected 'any', '444', or '420'.")
    kept: list[Path] = []
    skipped = 0
    for sdir in sessions:
        detected = _detect_session_jpeg_chroma(sdir)
        if detected == target:
            kept.append(sdir)
        else:
            skipped += 1
    if skipped > 0:
        logger.info("Filtered out %d session(s) not matching jpeg_chroma=%s (%d kept).", skipped, target, len(kept))
    if not kept:
        raise FileNotFoundError(f"No raw sessions matched jpeg_chroma={target!r}.")
    return kept


def format_dataset(
    raw_dir: Path,
    out_dir: Path,
    width: int = 1280,
    height: int = 720,
    jpeg_quality: int = 90,
    on_progress: Callable[[int, int, str], None] | None = None,
    cancel_event: threading.Event | None = None,
    skip_stale_dxgi: bool = True,
    distill_dir: Path | None = None,
    distill_only: bool = False,
    jpeg_chroma: str = "any",
) -> Path:
    if width < 160 or height < 90:
        raise ValueError(f"Invalid target dimensions {width}x{height}; minimum is 160x90.")
    if distill_only and distill_dir is None:
        raise ValueError("distill_only=True requires distill_dir to be provided.")

    sessions = discover_sessions(raw_dir)
    if not sessions:
        raise FileNotFoundError(f"No raw sessions (ticks.jsonl) found under {raw_dir}")
    sessions = _filter_sessions_by_chroma(sessions, jpeg_chroma)

    distill_exact: dict[Path, Path] = {}
    distill_by_name: dict[str, list[Path]] = {}
    single_distill_dir: Path | None = None
    if distill_dir is not None:
        if not distill_dir.exists():
            raise FileNotFoundError(f"Distill directory does not exist: {distill_dir}")
        distill_exact, distill_by_name = index_distill_outputs(distill_dir)
        if len(sessions) == 1:
            single_distill_dir = distill_dir

    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "dataset.jsonl"
    manifest_tmp = out_dir / "dataset.jsonl.tmp"
    staging_root = Path(tempfile.mkdtemp(prefix=".staging_", dir=str(out_dir)))
    total_windows = 0
    total_sessions = len(sessions)
    used_session_ids: set[str] = set()
    completed = False

    try:
        with manifest_tmp.open("w", encoding="utf-8") as mf:
            for idx, sdir in enumerate(sessions, start=1):
                if cancel_event is not None and cancel_event.is_set():
                    break
                annotations: dict[int, dict[str, Any]] | None = None
                if distill_dir is not None:
                    train_path = _resolve_distill_train_path(
                        sdir,
                        distill_exact,
                        distill_by_name,
                        single_work_dir=single_distill_dir,
                    )
                    annotations = (
                        load_distill_annotations(train_path, session_dir=sdir)
                        if train_path is not None
                        else {}
                    )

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
                    skip_stale_dxgi=skip_stale_dxgi,
                    annotations_by_window=annotations,
                    distill_only=distill_only,
                    staging_root=staging_root,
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
                    ann_suffix = f", {len(annotations)} distilled" if annotations else ""
                    on_progress(idx, total_sessions, f"{rel_label} ({sess_windows} windows{ann_suffix})")
                else:
                    print(f"[FMT] {sdir.name}: {sess_windows} windows formatted")

            if cancel_event is None or not cancel_event.is_set():
                if distill_only and total_windows == 0:
                    raise ValueError(
                        f"distill_only=True matched 0 annotated windows under {distill_dir}; "
                        "preserving any existing dataset.jsonl."
                    )
                mf.flush()
                os.fsync(mf.fileno())
                completed = True

        if completed:
            _commit_staged_sessions(staging_root, out_dir)
            _replace_with_retry(manifest_tmp, manifest_path)
    finally:
        if staging_root.exists():
            shutil.rmtree(staging_root, ignore_errors=True)
        if not completed and manifest_tmp.exists():
            try:
                manifest_tmp.unlink()
            except OSError:
                pass

    if on_progress is None and completed:
        print(f"[DONE] Wrote {total_windows} total training windows to {manifest_path}")
    return manifest_path


def _build_stateful_zone_a_prompt(game: str, *, include_goal: bool = True) -> str:
    """Build the canonical Zone A prompt matching live `agent_service.py` byte-for-byte."""
    profile = load_game_profile(game)
    return build_stateful_zone_a_prompt(
        profile,
        fallback_game=game,
        include_zeroshot_examples=False,
        include_goal=include_goal,
    )


def _split_sessions_by_game(
    sessions: list[Path],
    *,
    val_ratio: float = 0.0,
    seed: int = 1337,
) -> tuple[list[Path], list[Path]]:
    """Deterministically split whole sessions into (train_sessions, val_sessions) stratified by game.

    Never splits ticks within a session across train/val (prevents 5 Hz temporal leakage),
    and always keeps at least 1 session in train for every game.
    """
    if val_ratio <= 0.0 or len(sessions) < 2:
        return list(sessions), []

    by_game: dict[str, list[Path]] = {}
    for sdir in sessions:
        meta: dict = {}
        meta_path = sdir / "meta.json"
        if meta_path.is_file():
            try:
                loaded = json.loads(meta_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    meta = loaded
            except Exception:
                pass
        game_name, _ = _infer_session_game_and_tag(sdir, meta)
        key = sanitize_slug(game_name, "untitled").lower()
        by_game.setdefault(key, []).append(sdir)

    rng = random.Random(f"split:{seed}")  # noqa: S311
    train_sessions: list[Path] = []
    val_sessions: list[Path] = []
    for game_key in sorted(by_game):
        group = list(by_game[game_key])
        if len(group) < 2:
            logger.warning(
                "Game %r has only 1 session (%s); keeping in train split (no val holdout for this game).",
                game_key,
                group[0].name,
            )
            train_sessions.extend(group)
            continue
        shuffled = list(group)
        rng.shuffle(shuffled)
        n_val = max(1, min(len(group) - 1, int(round(len(group) * val_ratio))))
        val_set = set(shuffled[:n_val])
        for sdir in group:
            if sdir in val_set:
                val_sessions.append(sdir)
            else:
                train_sessions.append(sdir)

    return train_sessions, val_sessions


def format_stateful_session(
    session_dir: Path,
    out_root: Path,
    *,
    gameplay_width: int = 864,
    gameplay_height: int = 480,
    hires_width: int = 1056,
    hires_height: int = 576,
    jpeg_quality: int = 90,
    target_audio_sr: int = 16000,
    audio_window_ms: int = 200,
    pack_ticks: int = 20,
    min_pack_ticks: int = 8,
    telemetry_dropout: float = 0.25,
    action_dropout: float = 0.35,
    stride_jitter: float = 0.0,
    hi_res_menus: bool = True,
    skip_stale_dxgi: bool = True,
    mouse_buckets: bool = False,
    rle_keys: bool = False,
    sanitize_lr_mismatch: bool = False,
    annotations_by_window: dict[int, dict[str, Any]] | None = None,
    manifest_fp: TextIO | None = None,
    used_session_ids: set[str] | None = None,
    staging_root: Path | None = None,
    seed: int = 1337,
) -> list[dict]:
    """Format one raw session into packed 16-24 tick multi-turn SWA trajectories.

    Uses `DeterministicArbiter` for 5-slot plain-text headers, single-pass `864x480`
    (`img=192`) gameplay frames + `1056x576` (`img=266`) safe-menu frames, high-contrast
    cursor painting when `CUR:FREE`, empty `<|channel>thought\\n<channel|>` L0 parity,
    20-30% random telemetry dropout, and 30-50% action-history dropout flags.
    """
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
    write_root = staging_root.resolve() if staging_root is not None else resolved_out_root
    out_session_dir = (write_root / session_id).resolve()
    if not out_session_dir.is_relative_to(write_root) or out_session_dir == write_root:
        raise ValueError(f"Refusing to write formatted output outside out_root: {out_session_dir}")

    out_frames_dir = out_session_dir / "frames"
    out_audio_dir = out_session_dir / "audio"
    out_frames_dir.mkdir(parents=True, exist_ok=True)
    out_audio_dir.mkdir(parents=True, exist_ok=True)

    encode_params = jpeg_encode_params(cv2, jpeg_quality)
    arb = DeterministicArbiter(ArbiterConfig())
    rng = random.Random(f"{seed}:{session_id}")  # noqa: S311
    audio_reader = _SegmentedWavReader(session_dir, meta)
    resolved_session_dir = session_dir.resolve()
    zone_a = _build_stateful_zone_a_prompt(display_game)

    native_shape = meta.get("native_frame_shape")
    native_cursor_w: int | None = None
    native_cursor_h: int | None = None
    if isinstance(native_shape, (list, tuple)) and len(native_shape) == 2:
        try:
            nw, nh = int(native_shape[0]), int(native_shape[1])
            if nw > 0 and nh > 0:
                native_cursor_w, native_cursor_h = nw, nh
        except (TypeError, ValueError):
            pass

    trajectories: list[dict] = []
    cur_turns: list[dict] = []
    prev_dxgi_ts: float | None = None
    prev_target_threat: str | None = None
    prev_dx: int = 0
    prev_dy: int = 0
    prev_keys: tuple[str, ...] = ()
    prev_action_sig: str = ""
    prev_cursor_visible: bool | None = None
    skipped_prev: bool = False
    ticks_since_teacher_threat: int = 0
    traj_idx = 0

    def _reset_causal_prev() -> None:
        nonlocal prev_target_threat, prev_dx, prev_dy, prev_keys, prev_action_sig, prev_cursor_visible, skipped_prev, ticks_since_teacher_threat
        prev_target_threat = None
        prev_dx = 0
        prev_dy = 0
        prev_keys = ()
        prev_action_sig = ""
        prev_cursor_visible = None
        skipped_prev = False
        ticks_since_teacher_threat = 0

    def _flush_trajectory() -> None:
        nonlocal traj_idx, cur_turns
        if len(cur_turns) < max(1, min_pack_ticks):
            for dropped in cur_turns:
                for key in ("image", "audio"):
                    rel = dropped.get(key)
                    if rel:
                        try:
                            (write_root / rel).unlink(missing_ok=True)
                        except OSError:
                            pass
            cur_turns = []
            return
        # Mark 30-50% of non-final L0 turns with action_history_masked=True for BC inertia dropout.
        # Never mask turns carrying distilled L1/L2 thoughts so scarce reasoning labels are preserved.
        n_turns = len(cur_turns)
        for i in range(n_turns - 1):
            if cur_turns[i].get("has_thought"):
                cur_turns[i]["action_history_masked"] = False
            else:
                cur_turns[i]["action_history_masked"] = bool(
                    action_dropout > 0.0 and rng.random() < action_dropout
                )
        cur_turns[-1]["action_history_masked"] = False

        traj_rec = {
            "session_id": session_id,
            "trajectory_idx": traj_idx,
            "game": display_game,
            "tag": tag,
            "system": zone_a,
            "num_ticks": n_turns,
            "turns": cur_turns,
        }
        traj_idx += 1
        if manifest_fp is not None:
            manifest_fp.write(json.dumps(traj_rec, ensure_ascii=False) + "\n")
        else:
            trajectories.append(traj_rec)
        cur_turns = []

    try:
        with (session_dir / "ticks.jsonl").open("r", encoding="utf-8") as fp:
            for line in fp:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                    if not isinstance(row, dict):
                        continue
                except json.JSONDecodeError:
                    continue

                if "window_idx" not in row or "action_token" not in row:
                    continue
                try:
                    win_idx = int(row["window_idx"])
                except (TypeError, ValueError):
                    continue
                if win_idx < 0:
                    continue

                raw_dxgi = row.get("dxgi_frame_ts")
                dxgi_ts: float | None = None
                if raw_dxgi is not None:
                    try:
                        dxgi_ts = float(raw_dxgi)
                    except (TypeError, ValueError):
                        dxgi_ts = None
                is_stale = dxgi_ts is not None and prev_dxgi_ts is not None and dxgi_ts == prev_dxgi_ts
                if dxgi_ts is not None:
                    prev_dxgi_ts = dxgi_ts

                if is_non_game_fg_window(row.get("fg_window"), display_game):
                    _flush_trajectory()
                    arb.reset()
                    _reset_causal_prev()
                    continue
                if skip_stale_dxgi and is_stale:
                    continue

                frame_rel = row.get("frame_rel")
                if not frame_rel:
                    continue
                src_frame_path = (resolved_session_dir / str(frame_rel)).resolve()
                if not src_frame_path.is_relative_to(resolved_session_dir) or not src_frame_path.exists():
                    continue
                img_bgr = _imread_unicode(src_frame_path)
                if img_bgr is None:
                    continue
                src_h, src_w = img_bgr.shape[:2]

                a_start = max(0, int(row.get("audio_sample_start", 0) or 0))
                a_end = max(a_start, int(row.get("audio_sample_end", a_start) or a_start))
                window_frames = int(round(audio_reader.sample_rate * (audio_window_ms / 1000.0)))
                if window_frames > 0 and (a_end - a_start) > window_frames:
                    a_start = a_end - window_frames

                raw_stereo = audio_reader.read_slice(a_start, a_end) if a_end > a_start else None

                action_token = str(row["action_token"])
                dx = dy = 0
                keys: tuple[str, ...] = ()
                parsed = None
                try:
                    parsed = parse_action_token(action_token)
                    dx, dy = parsed.dx, parsed.dy
                    seen_k: list[str] = []
                    for sl in parsed.slices:
                        for k in sl:
                            if k not in seen_k:
                                seen_k.append(k)
                    keys = tuple(seen_k)
                except ValueError:
                    pass

                ann = annotations_by_window.get(win_idx) if annotations_by_window is not None else None
                if ann is not None:
                    exp_tok = ann.get("expected_action_token", "")
                    if exp_tok and exp_tok != action_token:
                        ann = None
                teacher_threat = (
                    map_teacher_to_threat(
                        event_type=ann.get("event_type"),
                        threat_level=ann.get("threat_level"),
                    )
                    if ann is not None
                    else None
                )

                # Optional variable-stride latency hardening (mixes 200 ms and 400 ms steps inside
                # trajectories so SWA motion matches ~3.0-3.5 Hz live 12B inference). Never skips two
                # ticks in a row (max gap = 400 ms), trajectory starts, distilled thoughts, threat
                # transitions, or cursor/menu transitions.
                cur_vis_raw = row.get("cursor_visible")
                has_distill_thought = bool(
                    ann is not None and ann.get("thought") and ann.get("needs_thought") is not False
                )
                is_threat_transition = (
                    teacher_threat is not None and teacher_threat != prev_target_threat
                )
                is_cursor_transition = (
                    prev_cursor_visible is not None and cur_vis_raw != prev_cursor_visible
                )
                if (
                    stride_jitter > 0.0
                    and not skipped_prev
                    and len(cur_turns) > 0
                    and not has_distill_thought
                    and not is_threat_transition
                    and not is_cursor_transition
                    and rng.random() < stride_jitter
                ):
                    skipped_prev = True
                    continue
                skipped_prev = False
                prev_cursor_visible = cur_vis_raw if isinstance(cur_vis_raw, bool) else prev_cursor_visible

                try:
                    t_start_val = float(row.get("t_start")) if row.get("t_start") is not None else win_idx * 0.2
                except (TypeError, ValueError):
                    t_start_val = win_idx * 0.2

                # Feed previous tick's action & target threat (t-1) into Arbiter for exact live inference parity (no causal leakage).
                obs = TickObservation(
                    t_s=t_start_val,
                    frame_gray_small=downsample_gray(img_bgr),
                    audio_stereo=raw_stereo,
                    cursor_visible=row.get("cursor_visible"),
                    cursor_x=row.get("cursor_x"),
                    cursor_y=row.get("cursor_y"),
                    fg_window=row.get("fg_window"),
                    target_game=display_game,
                    stale_dxgi=is_stale,
                    last_dx=prev_dx,
                    last_dy=prev_dy,
                    last_keys=prev_keys,
                    last_action_sig=prev_action_sig,
                    model_threat=prev_target_threat,
                )
                dec = arb.step(obs)

                if dec.ctrl == "LOADING":
                    _flush_trajectory()
                    arb.reset()
                    _reset_causal_prev()
                    continue

                prev_dx, prev_dy, prev_keys, prev_action_sig = dx, dy, keys, action_token

                # Compute current tick's target threat without freezing T4/T3 across unannotated gaps.
                if teacher_threat is not None:
                    current_target_threat = teacher_threat
                    ticks_since_teacher_threat = 0
                else:
                    ticks_since_teacher_threat += 1
                    if prev_target_threat == "T4" and ticks_since_teacher_threat >= arb.cfg.threat_step_down_ticks:
                        current_target_threat = "T3"
                    elif prev_target_threat == "T3" and ticks_since_teacher_threat >= arb.cfg.threat_step_down_ticks * 2:
                        current_target_threat = "T2"
                    elif prev_target_threat == "T2" and ticks_since_teacher_threat >= int(round(arb.cfg.t2_hold_s / arb.cfg.tick_period_s)):
                        current_target_threat = "T1"
                    elif prev_target_threat in ("T0", "T1", "T2", "T3", "T4"):
                        current_target_threat = prev_target_threat
                    elif dec.threat_base in ("T0", "T1", "T2", "T3", "T4"):
                        current_target_threat = dec.threat_base
                    else:
                        current_target_threat = "T?"
                prev_target_threat = current_target_threat

                # Single-pass INTER_AREA downscale (864x480 gameplay or 1056x576 safe menu)
                use_hires = bool(hi_res_menus and dec.allow_inspect_hi_res)
                tw, th = (hires_width, hires_height) if use_hires else (gameplay_width, gameplay_height)
                img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
                if src_w != tw or src_h != th:
                    img_rgb = cv2.resize(img_rgb, (tw, th), interpolation=cv2.INTER_AREA)
                if dec.paint_cursor:
                    img_rgb = paint_high_contrast_cursor(
                        img_rgb,
                        row.get("cursor_x"),
                        row.get("cursor_y"),
                        src_width=native_cursor_w or src_w,
                        src_height=native_cursor_h or src_h,
                    )

                dst_frame_path = out_frames_dir / f"{win_idx:06d}.jpg"
                if not _imwrite_unicode(dst_frame_path, cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR), encode_params):
                    continue

                # Write 200 ms 16 kHz mono WAV slice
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

                threat_out = current_target_threat if current_target_threat in ("T0", "T1", "T2", "T3", "T4") else "T?"
                if (mouse_buckets or rle_keys) and parsed is not None:
                    action_out = format_action_token_v2(
                        parsed.dx,
                        parsed.dy,
                        parsed.dz,
                        parsed.slices,
                        mouse_buckets=mouse_buckets,
                        rle_keys=rle_keys,
                    )
                else:
                    action_out = action_token
                action_with_threat = f"{threat_out} {action_out}"

                thought_txt = str(ann["thought"]) if (ann is not None and ann.get("thought")) else ""
                lr_bad = bool(
                    sanitize_lr_mismatch
                    and thought_txt
                    and has_thought_lr_sign_mismatch(thought_txt, parsed.dx if parsed is not None else 0)
                )
                emit_thought = bool(
                    ann is not None
                    and thought_txt
                    and not lr_bad
                    and ann.get("needs_thought") is not False
                    and threat_out != "T4"
                    and dec.threat_base != "T4"
                )
                if emit_thought:
                    header_think = (
                        dec.think
                        if dec.think in ("L1", "L2")
                        else ("L2" if len(thought_txt.split()) > 16 else "L1")
                    )
                    assistant_target = f"<|channel>thought\n{thought_txt}\n<channel|>{action_with_threat}"
                    has_thought = True
                else:
                    header_think = "L0"
                    assistant_target = f"{EMPTY_THOUGHT_PREFILL}{action_with_threat}"
                    has_thought = False

                header = dec.format_header_with_dropout(
                    rng, dropout_prob=telemetry_dropout, think_override=header_think
                )

                cur_turns.append(
                    {
                        "window_idx": win_idx,
                        "image": str(dst_frame_path.relative_to(write_root).as_posix()),
                        "audio": str(dst_audio_path.relative_to(write_root).as_posix()),
                        "header": header,
                        "assistant": assistant_target,
                        "has_thought": has_thought,
                        "threat": threat_out,
                        "ctrl": dec.ctrl,
                        "cur": dec.cur,
                        "aud": dec.aud,
                        "think": header_think,
                        "hi_res": use_hires,
                    }
                )
                if len(cur_turns) >= max(1, pack_ticks):
                    _flush_trajectory()

        _flush_trajectory()
    finally:
        audio_reader.close()

    return trajectories


def format_stateful_dataset(
    raw_dir: Path,
    out_dir: Path,
    *,
    gameplay_width: int = 864,
    gameplay_height: int = 480,
    hires_width: int = 1056,
    hires_height: int = 576,
    jpeg_quality: int = 90,
    pack_ticks: int = 20,
    min_pack_ticks: int = 8,
    telemetry_dropout: float = 0.25,
    action_dropout: float = 0.35,
    stride_jitter: float = 0.0,
    hi_res_menus: bool = True,
    skip_stale_dxgi: bool = True,
    mouse_buckets: bool = False,
    rle_keys: bool = False,
    sanitize_lr_mismatch: bool = False,
    rebalance_v2: bool = False,
    distill_dir: Path | None = None,
    jpeg_chroma: str = "any",
    val_ratio: float = 0.0,
    seed: int = 1337,
) -> Path:
    """Format all raw sessions under `raw_dir` into packed stateful SWA trajectories.

    When `val_ratio > 0.0`, performs a deterministic per-game whole-session holdout split and writes:
      - `train_trajectories.jsonl`
      - `val_trajectories.jsonl`
      - `split_manifest.json`
    Otherwise writes `stateful_trajectories.jsonl` containing all sessions (backwards-compatible default).
    """
    if not (0.0 <= val_ratio < 0.5):
        raise ValueError(f"val_ratio must be in [0.0, 0.5), got {val_ratio!r}.")
    if not (0.0 <= stride_jitter <= 1.0):
        raise ValueError(f"stride_jitter must be in [0.0, 1.0], got {stride_jitter!r}.")

    sessions = discover_sessions(raw_dir)
    if not sessions:
        raise FileNotFoundError(f"No raw sessions containing ticks.jsonl found under {raw_dir}")
    sessions = _filter_sessions_by_chroma(sessions, jpeg_chroma)

    use_split = val_ratio > 0.0
    if use_split:
        train_sessions, val_sessions = _split_sessions_by_game(sessions, val_ratio=val_ratio, seed=seed)
    else:
        train_sessions, val_sessions = sessions, []

    out_dir.mkdir(parents=True, exist_ok=True)
    train_manifest_path = out_dir / ("train_trajectories.jsonl" if use_split else "stateful_trajectories.jsonl")
    train_manifest_tmp = out_dir / f".{train_manifest_path.name}.{os.getpid()}.tmp"
    val_manifest_path = out_dir / "val_trajectories.jsonl"
    val_manifest_tmp = out_dir / f".val_trajectories.{os.getpid()}.tmp"
    split_meta_path = out_dir / "split_manifest.json"
    staging_root = Path(tempfile.mkdtemp(prefix=".staging_", dir=str(out_dir)))

    by_exact: dict[Path, Path] = {}
    by_name: dict[str, list[Path]] = {}
    if distill_dir is not None:
        if not distill_dir.exists():
            raise FileNotFoundError(f"Distill directory does not exist: {distill_dir}")
        by_exact, by_name = index_distill_outputs(distill_dir)

    used_session_ids: set[str] = set()
    completed = False

    def _run_split(split_sessions: list[Path], fp: TextIO, *, is_val: bool) -> dict[str, Any]:
        stats = {
            "sessions": [],
            "trajectories": 0,
            "turns": 0,
            "has_thought_turns": 0,
            "unknown_threat_turns": 0,
            "action_masked_turns": 0,
        }
        start_pos = fp.tell()
        for sdir in split_sessions:
            annotations: dict[int, dict[str, Any]] | None = None
            if distill_dir is not None:
                train_path = _resolve_distill_train_path(
                    sdir,
                    by_exact,
                    by_name,
                    single_work_dir=distill_dir if len(sessions) == 1 else None,
                )
                annotations = (
                    load_distill_annotations(train_path, session_dir=sdir, include_empty_thought=True)
                    if train_path
                    else {}
                )
            format_stateful_session(
                session_dir=sdir,
                out_root=out_dir,
                gameplay_width=gameplay_width,
                gameplay_height=gameplay_height,
                hires_width=hires_width,
                hires_height=hires_height,
                jpeg_quality=jpeg_quality,
                pack_ticks=pack_ticks,
                min_pack_ticks=min_pack_ticks,
                # Keep held-out validation clean (zero random dropout/jitter) for deterministic eval
                telemetry_dropout=0.0 if is_val else telemetry_dropout,
                action_dropout=0.0 if is_val else action_dropout,
                stride_jitter=0.0 if is_val else stride_jitter,
                hi_res_menus=hi_res_menus,
                skip_stale_dxgi=skip_stale_dxgi,
                mouse_buckets=mouse_buckets,
                rle_keys=rle_keys,
                sanitize_lr_mismatch=False if is_val else sanitize_lr_mismatch,
                annotations_by_window=annotations,
                manifest_fp=fp,
                used_session_ids=used_session_ids,
                staging_root=staging_root,
                seed=seed,
            )
            stats["sessions"].append(sdir.name)
        fp.flush()
        os.fsync(fp.fileno())
        end_pos = fp.tell()
        if end_pos > start_pos:
            fp.seek(start_pos)
            for line in fp:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                turns = rec.get("turns") or []
                stats["trajectories"] += 1
                stats["turns"] += len(turns)
                stats["has_thought_turns"] += sum(1 for t in turns if t.get("has_thought"))
                stats["unknown_threat_turns"] += sum(1 for t in turns if t.get("threat") == "T?")
                stats["action_masked_turns"] += sum(1 for t in turns if t.get("action_history_masked"))
        return stats

    train_stats: dict[str, Any] = {}
    val_stats: dict[str, Any] = {}
    try:
        with train_manifest_tmp.open("w+", encoding="utf-8") as mf:
            train_stats = _run_split(train_sessions, mf, is_val=False)
        if rebalance_v2:
            reb_stats = _rebalance_train_manifest(train_manifest_tmp, seed=seed)
            train_stats["rebalance_v2"] = reb_stats
        if use_split:
            with val_manifest_tmp.open("w+", encoding="utf-8") as vf:
                val_stats = _run_split(val_sessions, vf, is_val=True)
        completed = True
        if completed:
            _commit_staged_sessions(staging_root, out_dir)
            _replace_with_retry(train_manifest_tmp, train_manifest_path)
            if use_split:
                _replace_with_retry(val_manifest_tmp, val_manifest_path)
                split_meta_path.write_text(
                    json.dumps(
                        {
                            "val_ratio": val_ratio,
                            "seed": seed,
                            "train": train_stats,
                            "val": val_stats,
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )
    finally:
        if staging_root.exists():
            shutil.rmtree(staging_root, ignore_errors=True)
        if not completed:
            for tmp_p in (train_manifest_tmp, val_manifest_tmp):
                if tmp_p.exists():
                    try:
                        tmp_p.unlink()
                    except OSError:
                        pass

    def _fmt_pct(num: int, den: int) -> str:
        return f"{(100.0 * num / den):.1f}%" if den > 0 else "0.0%"

    tr_turns = int(train_stats.get("turns", 0))
    logger.info(
        "[STATEFUL] Train: %d sessions, %d trajs, %d turns | thought=%s | T?=%s | masked=%s -> %s",
        len(train_stats.get("sessions", [])),
        train_stats.get("trajectories", 0),
        tr_turns,
        _fmt_pct(int(train_stats.get("has_thought_turns", 0)), tr_turns),
        _fmt_pct(int(train_stats.get("unknown_threat_turns", 0)), tr_turns),
        _fmt_pct(int(train_stats.get("action_masked_turns", 0)), tr_turns),
        train_manifest_path,
    )
    if use_split:
        va_turns = int(val_stats.get("turns", 0))
        logger.info(
            "[STATEFUL] Val:   %d sessions, %d trajs, %d turns | thought=%s | T?=%s -> %s",
            len(val_stats.get("sessions", [])),
            val_stats.get("trajectories", 0),
            va_turns,
            _fmt_pct(int(val_stats.get("has_thought_turns", 0)), va_turns),
            _fmt_pct(int(val_stats.get("unknown_threat_turns", 0)), va_turns),
            val_manifest_path,
        )
    return train_manifest_path


def main(argv: list[str] | None = None) -> int:
    cfg = CaptureConfig()
    parser = argparse.ArgumentParser(
        description="Format raw EchoSight captures into 720p + 16 kHz mono WAV datasets (+ optional Distill merge)."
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
    parser.add_argument(
        "--jpeg-chroma",
        choices=("any", "444", "420"),
        default="any",
        help="Optional raw-capture JPEG chroma filter ('any', '444', or '420'; checks meta.json then SOF header).",
    )
    parser.add_argument(
        "--include-stale-dxgi",
        action="store_true",
        help="Include duplicate stale_dxgi frames instead of skipping them (default: skip stale frames).",
    )
    parser.add_argument(
        "--distill-dir",
        type=Path,
        default=None,
        help="Optional Distill work folder (or parent folder) to merge <thought> annotations into dataset.jsonl.",
    )
    parser.add_argument(
        "--distill-only",
        action="store_true",
        help="When --distill-dir is provided, export only annotated windows (plus their 4-frame 720p history).",
    )
    parser.add_argument(
        "--stateful",
        action="store_true",
        help="Export packed 16-24 tick multi-turn SWA trajectories (864x480 img=192 + Arbiter headers + L0 parity).",
    )
    parser.add_argument("--pack-ticks", type=int, default=20, help="Ticks per stateful trajectory (default: 20).")
    parser.add_argument(
        "--telemetry-dropout",
        type=float,
        default=0.25,
        help="Random dropout probability for THREAT/CUR/AUD sentinels in --stateful mode (default: 0.25).",
    )
    parser.add_argument(
        "--action-dropout",
        type=float,
        default=0.35,
        help="Action-history dropout probability on non-final turns in --stateful mode (default: 0.35).",
    )
    parser.add_argument(
        "--stride-jitter",
        type=float,
        default=0.0,
        help=(
            "Optional latency-hardening single-tick skip probability in --stateful mode "
            "(e.g. 0.45 mixes 200 ms & 400 ms steps -> ~290-300 ms avg matching 3.2 Hz 12B; "
            "never skips consecutive ticks, thoughts, threat escalations, or menu transitions)."
        ),
    )
    parser.add_argument(
        "--mouse-buckets",
        action="store_true",
        help="Encode dX/dY as atomic log-scaled buckets (0, P1..P8, N1..N8) to kill Benford digit pooling.",
    )
    parser.add_argument(
        "--rle-keys",
        action="store_true",
        help="Run-length encode consecutive identical key slices (e.g. `6xW`) to cut decode tokens ~3x.",
    )
    parser.add_argument(
        "--drop-lr-mismatch-thoughts",
        action="store_true",
        help="Demote thoughts whose explicit left/right wording contradicts dX sign back to L0 empty-thought.",
    )
    parser.add_argument(
        "--rebalance-v2",
        action="store_true",
        help="Train-only trajectory rebalancing: 4x recovery, 2x Portal shots/menu clicks, derank pure-W/None/WASD.",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.0,
        help="Optional per-game whole-session holdout fraction in --stateful mode (e.g. 0.1 -> train/val_trajectories.jsonl).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=1337,
        help="Deterministic seed for --stateful dropout and --val-ratio session splitting (default: 1337).",
    )
    args = parser.parse_args(argv)

    if args.stateful:
        gw = 864 if args.width == cfg.model_width else args.width
        gh = 480 if args.height == cfg.model_height else args.height
        format_stateful_dataset(
            raw_dir=args.raw_dir,
            out_dir=args.out_dir,
            gameplay_width=gw,
            gameplay_height=gh,
            jpeg_quality=args.jpeg_quality,
            pack_ticks=args.pack_ticks,
            telemetry_dropout=args.telemetry_dropout,
            action_dropout=args.action_dropout,
            stride_jitter=args.stride_jitter,
            skip_stale_dxgi=not args.include_stale_dxgi,
            mouse_buckets=args.mouse_buckets,
            rle_keys=args.rle_keys,
            sanitize_lr_mismatch=args.drop_lr_mismatch_thoughts,
            rebalance_v2=args.rebalance_v2,
            distill_dir=args.distill_dir,
            jpeg_chroma=args.jpeg_chroma,
            val_ratio=args.val_ratio,
            seed=args.seed,
        )
        return 0

    format_dataset(
        raw_dir=args.raw_dir,
        out_dir=args.out_dir,
        width=args.width,
        height=args.height,
        jpeg_quality=args.jpeg_quality,
        skip_stale_dxgi=not args.include_stale_dxgi,
        distill_dir=args.distill_dir,
        distill_only=args.distill_only,
        jpeg_chroma=args.jpeg_chroma,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
