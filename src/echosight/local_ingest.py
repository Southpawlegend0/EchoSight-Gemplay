"""EchoSight Session -> Local Teacher Hopper Ingest Bridge.

Converts recorded EchoSight sessions (`meta.json`, `frames/*.jpg`, `audio_stereo.wav`,
`ticks.jsonl`) into chunked clip triplets (`<clip_id>.mp4`, `<clip_id>.wav`,
`<clip_id>.input.jsonl`) plus provenance sidecar (`<clip_id>.meta.json`) inside the
user-configured Local Teacher Hopper (`<Hopper Root>/queue/raw/<station>/`).

Safety & Privacy Guarantees:
  - Enforces `check_game_name_safety` against game name, game slug, and session folder
    name using `ConfigStore` custom blocklists & ignored entries.
  - Redacts alt-tabbed non-game windows via `is_non_game_fg_window(fg_window)`.
  - Enforces strict path containment (`_ensure_contained`) on `frame_rel` & `audio_filename`.
  - Uses `.mp4.tmp` temp suffixes and writes `.mp4` last so scanners never see partial clips.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import tempfile
import threading
import time
import uuid
import wave
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from echosight.config import ConfigStore, find_ffmpeg, is_non_game_fg_window
from echosight.format_dataset import discover_sessions
from echosight.safety_guard import check_game_name_safety
from echosight.wav_utils import _SegmentedWavReader

DEFAULT_LOCAL_TEACHER_ROOT = Path("C:/EchoSight")
DEFAULT_CHUNK_SECONDS = 30.0  # 30s chunks capture full combat/UI arcs; Vision uses 10-frame sliding windows
DEFAULT_IDLE_SKIP_RATIO = 0.95
HEARTBEAT_FRESH_SECONDS = 120.0

GAME_SLUG_ALIASES: dict[str, str] = {
    "cyberpunk2077": "cyberpunk",
    "cyberpunk_2077": "cyberpunk",
    "cp2077": "cyberpunk",
    "palworld": "palworld",
}


@dataclass
class IngestSummary:
    sessions_scanned: int = 0
    sessions_skipped_unsafe: int = 0
    clips_written: int = 0
    clips_skipped_existing: int = 0
    clips_skipped_idle: int = 0
    clips_skipped_no_audio: int = 0
    clips_skipped_redacted: int = 0
    target_dirs: list[str] = field(default_factory=list)
    clip_ids: list[str] = field(default_factory=list)


def _slugify(value: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", value.strip().lower()).strip("_")
    return cleaned or "unknown"


def normalize_game_slug(raw_slug: str) -> str:
    slug = _slugify(raw_slug)
    return GAME_SLUG_ALIASES.get(slug, slug)


def _ensure_contained(path: Path, base_dir: Path, *, label: str = "path") -> Path:
    base_resolved = base_dir.resolve()
    target_resolved = path.resolve()
    if not target_resolved.is_relative_to(base_resolved) or target_resolved == base_resolved:
        raise ValueError(f"Refusing {label} outside {base_resolved}: {path}")
    return target_resolved


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content)
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _resolve_station_subdir(
    workspace: Path,
    game_slug: str,
    *,
    log_cb: Callable[[str], None] | None = None,
) -> str:
    """Match normalized game_slug against enabled stations in stations_manifest.json."""
    norm = normalize_game_slug(game_slug)
    manifest_path = workspace / "config" / "stations_manifest.json"
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            stations = manifest.get("stations", [])
            for st in stations:
                if st.get("enabled", True) and normalize_game_slug(str(st.get("game", ""))) == norm:
                    return str(st.get("raw_subdir") or st["station_id"])
            for st in stations:
                if normalize_game_slug(str(st.get("game", ""))) == norm:
                    sub = str(st.get("raw_subdir") or st["station_id"])
                    if log_cb:
                        log_cb(
                            f"[WARN] Station '{sub}' for game '{norm}' is disabled in stations_manifest.json; "
                            "enable it for Pass 1/2 workers to pick up these clips."
                        )
                    return sub
        except Exception:
            pass
    if norm == "palworld":
        return "station_01"
    if norm == "cyberpunk":
        return "station_02"
    if log_cb:
        log_cb(
            f"[WARN] Game '{norm}' has no matching station in stations_manifest.json; "
            f"writing to queue/raw/{norm}/ (add a station entry to enable worker pickup)."
        )
    return norm


def _is_tick_idle(tick: dict[str, Any]) -> bool:
    subticks = tick.get("subticks")
    if isinstance(subticks, list):
        for st in subticks:
            if int(st.get("dx", 0) or 0) != 0 or int(st.get("dy", 0) or 0) != 0 or int(st.get("dz", 0) or 0) != 0:
                return False
            if st.get("keys") or st.get("buttons"):
                return False
        return True
    tok = str(tick.get("action_token") or "")
    if tok and "0 0 0 ; None ; None ; None ; None ; None ; None" in tok:
        return True
    return False


def _write_pcm16_wav(samples: np.ndarray, sample_rate: int, channels: int, dst_wav: Path) -> None:
    dst_wav.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=dst_wav.name + ".", suffix=".tmp", dir=str(dst_wav.parent))
    os.close(fd)
    try:
        with wave.open(tmp_name, "wb") as writer:
            writer.setnchannels(channels)
            writer.setsampwidth(2)
            writer.setframerate(sample_rate)
            writer.writeframes(np.asarray(samples, dtype=np.int16).tobytes())
        os.replace(tmp_name, dst_wav)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _mux_frames_ffmpeg(
    frame_paths: list[Path],
    dst_mp4: Path,
    *,
    wav_path: Path | None,
    fps: float,
    max_width: int,
    ffmpeg_bin: str,
    cancel_event: threading.Event | None = None,
) -> None:
    """Mux CFR H.264 (yuv420p, +faststart) + AAC audio MP4 via ffmpeg."""
    dst_mp4.parent.mkdir(parents=True, exist_ok=True)
    fd_list, list_path = tempfile.mkstemp(prefix="ffconcat_", suffix=".txt", dir=str(dst_mp4.parent))
    fd_tmp, tmp_mp4 = tempfile.mkstemp(prefix=dst_mp4.stem + "_", suffix=".mp4.tmp", dir=str(dst_mp4.parent))
    os.close(fd_tmp)
    frame_dur = 1.0 / max(1.0, float(fps))
    try:
        with os.fdopen(fd_list, "w", encoding="utf-8") as fh:
            for fp in frame_paths:
                escaped = str(fp.resolve()).replace("\\", "/").replace("'", "'\\''")
                fh.write(f"file '{escaped}'\n")
                fh.write(f"duration {frame_dur:.6f}\n")
            last_escaped = str(frame_paths[-1].resolve()).replace("\\", "/").replace("'", "'\\''")
            fh.write(f"file '{last_escaped}'\n")

        vf = f"scale='min({max_width},iw)':-2:flags=lanczos"
        cmd = [
            ffmpeg_bin,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            list_path,
        ]
        if wav_path is not None and wav_path.exists():
            cmd.extend(["-i", str(wav_path)])
        cmd.extend(
            [
                "-vf",
                vf,
                "-r",
                f"{fps:.3f}",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "24",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
            ]
        )
        if wav_path is not None and wav_path.exists():
            cmd.extend(["-c:a", "aac", "-ac", "1", "-b:a", "64k"])
        else:
            cmd.append("-an")
        cmd.extend(["-f", "mp4", tmp_mp4])

        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)  # noqa: S603
        deadline = time.monotonic() + 180.0
        while proc.poll() is None:
            if cancel_event is not None and cancel_event.is_set():
                proc.terminate()
                try:
                    proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                raise InterruptedError("ffmpeg mux cancelled")
            if time.monotonic() >= deadline:
                proc.kill()
                raise TimeoutError("ffmpeg timed out after 180s")
            time.sleep(0.1)
        _, stderr_text = proc.communicate()
        if proc.returncode != 0:
            raise RuntimeError(f"ffmpeg failed ({proc.returncode}): {(stderr_text or '').strip()[:300]}")
        os.replace(tmp_mp4, dst_mp4)
    except Exception:
        try:
            os.unlink(tmp_mp4)
        except OSError:
            pass
        raise
    finally:
        try:
            os.unlink(list_path)
        except OSError:
            pass


def _mux_frames_opencv(
    frame_paths: list[Path],
    dst_mp4: Path,
    *,
    fps: float = 5.0,
    max_width: int = 1280,
) -> None:
    """Fallback OpenCV MP4 muxer when ffmpeg is unavailable."""
    if not frame_paths:
        raise ValueError("Cannot mux MP4 with zero frames")

    first = cv2.imread(str(frame_paths[0]))
    if first is None:
        raise RuntimeError(f"Failed to read frame: {frame_paths[0]}")
    h, w = first.shape[:2]
    if w > max_width:
        scale = max_width / float(w)
        out_w, out_h = max_width, max(2, int(round(h * scale)) // 2 * 2)
    else:
        out_w, out_h = w, h

    dst_mp4.parent.mkdir(parents=True, exist_ok=True)
    fd_tmp, tmp_mp4 = tempfile.mkstemp(prefix=dst_mp4.stem + "_", suffix=".mp4.tmp", dir=str(dst_mp4.parent))
    os.close(fd_tmp)
    # OpenCV VideoWriter inspects the extension on Windows, so use a hidden staging path
    stage_mp4 = dst_mp4.parent / f".stage_{Path(tmp_mp4).stem}.mp4"
    os.unlink(tmp_mp4)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")  # type: ignore[attr-defined]
    writer: cv2.VideoWriter | None = None
    try:
        writer = cv2.VideoWriter(str(stage_mp4), fourcc, max(1.0, float(fps)), (out_w, out_h))
        if not writer.isOpened():
            raise RuntimeError(f"OpenCV VideoWriter failed to open: {stage_mp4}")
        last_frame = first
        for fpath in frame_paths:
            img = cv2.imread(str(fpath))
            if img is None:
                img = last_frame
            else:
                last_frame = img
            if img.shape[1] != out_w or img.shape[0] != out_h:
                img = cv2.resize(img, (out_w, out_h), interpolation=cv2.INTER_AREA)
            writer.write(img)
        writer.release()
        writer = None
        os.replace(stage_mp4, dst_mp4)
    except Exception:
        if writer is not None:
            writer.release()
        try:
            stage_mp4.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _mux_frames_to_mp4(
    frame_paths: list[Path],
    dst_mp4: Path,
    *,
    wav_path: Path | None = None,
    fps: float = 5.0,
    max_width: int = 1280,
    log_cb: Callable[[str], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> str:
    """Prefer ffmpeg H.264+AAC (+faststart) muxing; fall back to OpenCV mp4v if ffmpeg unavailable."""
    ffmpeg_bin = find_ffmpeg()
    if ffmpeg_bin:
        try:
            _mux_frames_ffmpeg(
                frame_paths,
                dst_mp4,
                wav_path=wav_path,
                fps=fps,
                max_width=max_width,
                ffmpeg_bin=ffmpeg_bin,
                cancel_event=cancel_event,
            )
            return "ffmpeg_h264_aac"
        except InterruptedError:
            raise
        except Exception as exc:
            if log_cb:
                log_cb(f"[WARN] ffmpeg mux failed ({exc}); falling back to video-only OpenCV mp4v.")
    _mux_frames_opencv(frame_paths, dst_mp4, fps=fps, max_width=max_width)
    return "opencv_mp4v"


def _write_chunk_input_jsonl(
    ticks: list[dict[str, Any]],
    redacted_flags: list[bool],
    dst_jsonl: Path,
    *,
    t_origin: float,
    prev_dxgi: Any,
) -> Any:
    """Write chunk-anchored 30 Hz input JSONL preserving provenance and returning final dxgi_ts."""
    lines: list[str] = []
    for tick, is_redacted in zip(ticks, redacted_flags, strict=True):
        t_start = float(tick.get("t_start", tick.get("t", t_origin)))
        t_end = float(tick.get("t_end", t_start + 0.2))
        frame_t = tick.get("frame_t")
        dxgi_ts = tick.get("dxgi_frame_ts")
        stale = bool(is_redacted) or (dxgi_ts is not None and dxgi_ts == prev_dxgi)
        prev_dxgi = dxgi_ts

        subticks_out: list[dict[str, Any]] = []
        if not is_redacted:
            for st in tick.get("subticks", []) or []:
                st_t = float(st.get("t", t_start))
                subticks_out.append(
                    {
                        "t": round(max(0.0, st_t - t_origin), 3),
                        "dx": int(st.get("dx", 0) or 0),
                        "dy": int(st.get("dy", 0) or 0),
                        "dz": int(st.get("dz", 0) or 0),
                        "keys": list(st.get("keys", []) or []),
                    }
                )

        row = {
            "window_idx": tick.get("window_idx"),
            "t": round(max(0.0, t_start - t_origin), 3),
            "t_start": round(max(0.0, t_start - t_origin), 3),
            "t_end": round(max(0.0, t_end - t_origin), 3),
            "abs_t_start": t_start,
            "abs_t_end": t_end,
            "frame_t": frame_t,
            "frame_rel": "" if is_redacted else str(tick.get("frame_rel") or ""),
            "audio_sample_start": tick.get("audio_sample_start"),
            "audio_sample_end": tick.get("audio_sample_end"),
            "stale_dxgi": stale,
            "redacted": bool(is_redacted),
            "is_idle": _is_tick_idle(tick),
            "action_token": None if is_redacted else tick.get("action_token"),
            "subticks": subticks_out,
        }
        lines.append(json.dumps(row, ensure_ascii=False, separators=(",", ":")))

    _atomic_write_text(dst_jsonl, ("\n".join(lines) + "\n") if lines else "")
    return prev_dxgi


def _check_session_safety(
    session_dir: Path,
    game_name: str,
    game_slug: str,
    *,
    config_store: ConfigStore | None = None,
) -> tuple[bool, str | None]:
    """Check game_name, game_slug, and session_dir.name against ConfigStore safety rules.

    Note: Offline copy ingestion intentionally checks metadata/folder names rather than
    live running processes (`scan_for_protected_activity()`).
    """
    custom_blocklist: tuple[str, ...] = ()
    ignored_entries: tuple[str, ...] = ()
    try:
        settings = (config_store or ConfigStore()).load()
        custom_blocklist = tuple(getattr(settings, "online_safety_custom_blocklist", ()) or ())
        ignored_entries = tuple(getattr(settings, "online_safety_ignored_entries", ()) or ())
    except Exception:
        pass

    for candidate in (game_name, game_slug, session_dir.name):
        match = check_game_name_safety(
            candidate,
            custom_blocklist=custom_blocklist,
            ignored_entries=ignored_entries,
        )
        if match is not None:
            return False, f"{match.matched} ({match.detail})"
    return True, None


def _write_chunk_mic_sidecar(
    session_dir: Path,
    ptt_events: list[dict[str, Any]],
    *,
    span_t_start: float,
    span_t_end: float,
    dst_mic_wav: Path,
    dst_mic_ptt: Path,
    pad_before_s: float = 1.5,
    pad_after_s: float = 3.0,
) -> bool:
    """Slice overlapping Think-Aloud mic PTT spans into isolated `<clip_id>.mic.wav` + `.mic_ptt.jsonl`.

    Strictly separate from game-audio `<clip_id>.wav`; consumed only by `mic_narration_worker.py`.
    """
    mic_wav_path = session_dir / "mic_thinkaloud.wav"
    if not mic_wav_path.is_file() or not ptt_events:
        return False

    lo = float(span_t_start) - max(0.0, float(pad_before_s))
    hi = float(span_t_end) + max(0.0, float(pad_after_s))
    span_dur = max(0.0, float(span_t_end) - float(span_t_start))

    with wave.open(str(mic_wav_path), "rb") as wf:
        sr = int(wf.getframerate() or 16000)
        ch = int(wf.getnchannels() or 1)
        sw = int(wf.getsampwidth() or 2)
        total_frames = int(wf.getnframes() or 0)
        if sw != 2 or total_frames <= 0:
            return False

        matched: list[tuple[int, int, dict[str, Any]]] = []
        for idx, ev in enumerate(ptt_events, start=1):
            try:
                s0 = max(0, min(total_frames, int(ev.get("audio_start_sample", 0))))
                s1 = max(s0, min(total_frames, int(ev.get("audio_end_sample", s0))))
            except (TypeError, ValueError):
                continue
            if s1 <= s0:
                continue
            u_start = float(ev.get("ptt_down_t", s0 / float(sr)) if ev.get("ptt_down_t") is not None else s0 / float(sr))
            u_end = float(ev.get("ptt_up_t", s1 / float(sr)) if ev.get("ptt_up_t") is not None else s1 / float(sr))
            if u_end < u_start:
                u_end = u_start
            if u_end < lo or u_start > hi:
                continue
            rel_start = round(max(0.0, u_start - float(span_t_start)), 2)
            rel_end = round(max(rel_start, min(span_dur, u_end - float(span_t_start))), 2)
            matched.append(
                (
                    s0,
                    s1,
                    {
                        "utterance_id": int(ev.get("utterance_id", idx) or idx),
                        "t_start": rel_start,
                        "t_end": rel_end,
                        "anchor_window_idx": int(ev.get("anchor_window_idx", 0) or 0),
                    },
                )
            )

        if not matched:
            return False

        # Pack only the active PTT audio slices contiguously into <clip_id>.mic.wav
        packed_chunks: list[bytes] = []
        out_events: list[dict[str, Any]] = []
        cursor = 0
        frame_bytes = 2 * ch
        for s0, s1, meta_ev in matched:
            wf.setpos(s0)
            raw = wf.readframes(s1 - s0)
            usable = len(raw) - (len(raw) % frame_bytes)
            if usable <= 0:
                continue
            n_frames = usable // frame_bytes
            packed_chunks.append(raw[:usable])
            out_events.append(
                {
                    **meta_ev,
                    "clip_start_sample": cursor,
                    "clip_end_sample": cursor + n_frames,
                }
            )
            cursor += n_frames

        if not out_events:
            return False

        dst_mic_wav.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=dst_mic_wav.name + ".", suffix=".tmp", dir=str(dst_mic_wav.parent))
        os.close(fd)
        tmp_wav = Path(tmp_name)
        try:
            with wave.open(str(tmp_wav), "wb") as out_wf:
                out_wf.setnchannels(ch)
                out_wf.setsampwidth(2)
                out_wf.setframerate(sr)
                for chunk_bytes in packed_chunks:
                    out_wf.writeframes(chunk_bytes)
            os.replace(tmp_wav, dst_mic_wav)
        finally:
            if tmp_wav.exists():
                tmp_wav.unlink(missing_ok=True)

        ptt_lines = "\n".join(json.dumps(r, ensure_ascii=False) for r in out_events) + "\n"
        _atomic_write_text(dst_mic_ptt, ptt_lines)
        return True


def ingest_session_to_hopper(
    session_dir: Path,
    *,
    local_teacher_root: Path = DEFAULT_LOCAL_TEACHER_ROOT,
    chunk_seconds: float = DEFAULT_CHUNK_SECONDS,
    idle_skip_ratio: float = DEFAULT_IDLE_SKIP_RATIO,
    station_override: str | None = None,
    include_mic_narration: bool = False,
    log_cb: Callable[[str], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> IngestSummary:
    """Ingest one EchoSight session folder into `local_teacher_root/queue/raw/<station>/`."""
    summary = IngestSummary(sessions_scanned=1)
    meta_path = session_dir / "meta.json"
    ticks_path = session_dir / "ticks.jsonl"
    if not meta_path.exists() or not ticks_path.exists():
        raise FileNotFoundError(f"Not a valid EchoSight session folder: {session_dir}")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    game_name = str(meta.get("game") or meta.get("game_slug") or "unknown")
    game_slug = normalize_game_slug(str(meta.get("game_slug") or game_name))
    tag = str(meta.get("tag") or "gameplay")

    # Non-negotiable single-player offline safety guardrail (P0-2 + P1-8)
    safe_ok, unsafe_reason = _check_session_safety(session_dir, game_name, game_slug)
    if not safe_ok:
        summary.sessions_skipped_unsafe = 1
        if log_cb:
            log_cb(f"[SAFETY BLOCK] Skipping '{session_dir.name}': matched protected title {unsafe_reason}")
        return summary

    video_hz = float(meta.get("video_hz") or 5.0)
    audio_filename = str(meta.get("audio_filename") or "audio_stereo.wav")
    # Path-containment check on audio_segments (if declared) or audio_filename (P2-6 / P2-10)
    audio_segments = meta.get("audio_segments")
    if isinstance(audio_segments, list) and audio_segments:
        for seg in audio_segments:
            if isinstance(seg, dict) and seg.get("file"):
                _ensure_contained(session_dir / str(seg["file"]), session_dir, label="audio_segments")
    else:
        _ensure_contained(session_dir / audio_filename, session_dir, label="audio_filename")

    wav_reader: _SegmentedWavReader | None = None
    try:
        wav_reader = _SegmentedWavReader(session_dir, meta)
    except Exception:
        wav_reader = None

    if wav_reader is None or wav_reader.segment_count == 0:
        summary.clips_skipped_no_audio += 1
        if log_cb:
            log_cb(f"[SKIP] '{session_dir.name}': missing audio WAV (required for complete Pass 1 pair).")
        return summary

    try:
        ticks: list[dict[str, Any]] = []
        with ticks_path.open("r", encoding="utf-8") as tfh:
            for raw_line in tfh:
                line = raw_line.strip()
                if line:
                    ticks.append(json.loads(line))
        if not ticks:
            return summary

        station_subdir = station_override or _resolve_station_subdir(local_teacher_root, game_slug, log_cb=log_cb)
        target_dir = local_teacher_root / "queue" / "raw" / station_subdir
        target_dir.mkdir(parents=True, exist_ok=True)
        summary.target_dirs.append(str(target_dir))

        ticks_per_chunk = max(1, int(round(chunk_seconds * video_hz)))
        session_tag = _slugify(session_dir.name)
        prev_dxgi: Any = None

        mic_transcripts: list[dict[str, Any]] = []
        mic_ptt_events: list[dict[str, Any]] = []
        if include_mic_narration:
            from echosight.mic_transcribe import load_mic_ptt_events, load_mic_transcripts

            mic_transcripts = load_mic_transcripts(session_dir)
            if not mic_transcripts:
                mic_ptt_events = load_mic_ptt_events(session_dir)

        for chunk_idx, start_i in enumerate(range(0, len(ticks), ticks_per_chunk)):
            if cancel_event is not None and cancel_event.is_set():
                break
            chunk_ticks = ticks[start_i : start_i + ticks_per_chunk]
            if not chunk_ticks:
                continue

            idle_count = sum(1 for tk in chunk_ticks if _is_tick_idle(tk))
            if (idle_count / float(len(chunk_ticks))) > idle_skip_ratio:
                summary.clips_skipped_idle += 1
                prev_dxgi = chunk_ticks[-1].get("dxgi_frame_ts")
                continue

            # Resolve clean frames with P0-3 privacy redaction + P2-6 path containment + 5 Hz CFR hold
            redacted_flags: list[bool] = []
            resolved_frames: list[Path | None] = []
            for tk in chunk_ticks:
                if is_non_game_fg_window(tk.get("fg_window")):
                    redacted_flags.append(True)
                    resolved_frames.append(None)
                    continue
                rel = str(tk.get("frame_rel") or "").strip()
                if not rel:
                    redacted_flags.append(False)
                    resolved_frames.append(None)
                    continue
                candidate = _ensure_contained(session_dir / rel, session_dir, label="frame_rel")
                redacted_flags.append(False)
                resolved_frames.append(candidate if candidate.exists() else None)

            first_clean = next((fp for fp in resolved_frames if fp is not None), None)
            if first_clean is None:
                summary.clips_skipped_redacted += 1
                prev_dxgi = chunk_ticks[-1].get("dxgi_frame_ts")
                continue

            # Hold last clean frame across dropped or redacted ticks to preserve exact 5 Hz CFR
            cfr_frames: list[Path] = []
            last_clean = first_clean
            for fp in resolved_frames:
                if fp is not None:
                    last_clean = fp
                cfr_frames.append(last_clean)

            sample_starts = [int(tk["audio_sample_start"]) for tk in chunk_ticks if tk.get("audio_sample_start") is not None]
            sample_ends = [int(tk["audio_sample_end"]) for tk in chunk_ticks if tk.get("audio_sample_end") is not None]
            if not sample_starts or not sample_ends:
                summary.clips_skipped_no_audio += 1
                prev_dxgi = chunk_ticks[-1].get("dxgi_frame_ts")
                continue

            clip_id = f"{game_slug}_{session_tag}_c{chunk_idx:03d}"
            dst_mp4 = target_dir / f"{clip_id}.mp4"
            dst_wav = target_dir / f"{clip_id}.wav"
            dst_inp = target_dir / f"{clip_id}.input.jsonl"
            dst_meta = target_dir / f"{clip_id}.meta.json"
            dst_narr = target_dir / f"{clip_id}.narration.jsonl"
            dst_mic_wav = target_dir / f"{clip_id}.mic.wav"
            dst_mic_ptt = target_dir / f"{clip_id}.mic_ptt.jsonl"

            if dst_mp4.exists() and dst_wav.exists() and dst_inp.exists():
                summary.clips_skipped_existing += 1
                prev_dxgi = chunk_ticks[-1].get("dxgi_frame_ts")
                continue

            s_lo, s_hi = min(sample_starts), max(sample_ends)
            wav_slice = wav_reader.read_slice(s_lo, s_hi)
            if len(wav_slice) == 0:
                summary.clips_skipped_no_audio += 1
                prev_dxgi = chunk_ticks[-1].get("dxgi_frame_ts")
                continue

            # Write WAV, input JSONL, and provenance sidecar BEFORE writing .mp4 last (P2-3)
            # Clean up partial orphan files if MP4 muxing or sidecar write fails (P1-9)
            try:
                _write_pcm16_wav(wav_slice, wav_reader.sample_rate, wav_reader.channels, dst_wav)

                t_origin = float(chunk_ticks[0].get("t_start", chunk_ticks[0].get("t", 0.0)))
                t_chunk_end = float(chunk_ticks[-1].get("t_end", chunk_ticks[-1].get("t", t_origin)))
                next_dxgi = _write_chunk_input_jsonl(
                    chunk_ticks,
                    redacted_flags,
                    dst_inp,
                    t_origin=t_origin,
                    prev_dxgi=prev_dxgi,
                )

                has_chunk_narration = False
                if mic_transcripts:
                    from echosight.mic_transcribe import select_narration_for_span

                    chunk_narr = select_narration_for_span(
                        mic_transcripts,
                        span_t_start=t_origin,
                        span_t_end=t_chunk_end,
                        pad_before_s=1.5,
                        pad_after_s=3.0,
                    )
                    if chunk_narr:
                        narr_lines = "\n".join(json.dumps(r, ensure_ascii=False) for r in chunk_narr) + "\n"
                        _atomic_write_text(dst_narr, narr_lines)
                        has_chunk_narration = True
                elif mic_ptt_events:
                    has_chunk_narration = _write_chunk_mic_sidecar(
                        session_dir,
                        mic_ptt_events,
                        span_t_start=t_origin,
                        span_t_end=t_chunk_end,
                        dst_mic_wav=dst_mic_wav,
                        dst_mic_ptt=dst_mic_ptt,
                    )

                muxer_used = _mux_frames_to_mp4(
                    cfr_frames,
                    dst_mp4,
                    wav_path=dst_wav,
                    fps=video_hz,
                    log_cb=log_cb,
                    cancel_event=cancel_event,
                )

                win_indices = [int(tk["window_idx"]) for tk in chunk_ticks if tk.get("window_idx") is not None]
                sidecar = {
                    "clip_id": clip_id,
                    "session_dir": str(session_dir.resolve()),
                    "game": game_name,
                    "game_slug": game_slug,
                    "tag": tag,
                    "video_hz": video_hz,
                    "audio_filename": audio_filename,
                    "audio_segments": wav_reader.segment_descriptors,
                    "audio_sample_rate": wav_reader.sample_rate,
                    "audio_sample_start": s_lo,
                    "audio_sample_end": s_hi,
                    "window_idx_start": min(win_indices) if win_indices else None,
                    "window_idx_end": max(win_indices) if win_indices else None,
                    "redacted_ticks": sum(1 for r in redacted_flags if r),
                    "has_mic_narration": has_chunk_narration,
                    "muxer": muxer_used,
                }
                _atomic_write_text(dst_meta, json.dumps(sidecar, ensure_ascii=False, indent=2) + "\n")
                prev_dxgi = next_dxgi
            except InterruptedError:
                for p in (dst_mp4, dst_wav, dst_inp, dst_meta, dst_narr, dst_mic_wav, dst_mic_ptt):
                    p.unlink(missing_ok=True)
                break
            except Exception:
                for p in (dst_mp4, dst_wav, dst_inp, dst_meta, dst_narr, dst_mic_wav, dst_mic_ptt):
                    p.unlink(missing_ok=True)
                raise

            summary.clips_written += 1
            summary.clip_ids.append(clip_id)
            if log_cb:
                log_cb(f"[HOPPER] Queued {clip_id} ({muxer_used}) -> {target_dir}")
    finally:
        wav_reader.close()

    return summary


def ingest_path_to_hopper(
    path: Path,
    *,
    local_teacher_root: Path = DEFAULT_LOCAL_TEACHER_ROOT,
    chunk_seconds: float = DEFAULT_CHUNK_SECONDS,
    idle_skip_ratio: float = DEFAULT_IDLE_SKIP_RATIO,
    station_override: str | None = None,
    include_mic_narration: bool = False,
    log_cb: Callable[[str], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> IngestSummary:
    """Ingest either a single session directory or a parent folder of multiple sessions."""
    resolved = path.resolve()
    if (resolved / "meta.json").exists() and (resolved / "ticks.jsonl").exists():
        sessions = [resolved]
    else:
        sessions = discover_sessions(resolved)

    total = IngestSummary()
    for sess in sessions:
        if cancel_event is not None and cancel_event.is_set():
            break
        part = ingest_session_to_hopper(
            sess,
            local_teacher_root=local_teacher_root,
            chunk_seconds=chunk_seconds,
            idle_skip_ratio=idle_skip_ratio,
            station_override=station_override,
            include_mic_narration=include_mic_narration,
            log_cb=log_cb,
            cancel_event=cancel_event,
        )
        total.sessions_scanned += part.sessions_scanned
        total.sessions_skipped_unsafe += part.sessions_skipped_unsafe
        total.clips_written += part.clips_written
        total.clips_skipped_existing += part.clips_skipped_existing
        total.clips_skipped_idle += part.clips_skipped_idle
        total.clips_skipped_no_audio += part.clips_skipped_no_audio
        total.clips_skipped_redacted += part.clips_skipped_redacted
        for d in part.target_dirs:
            if d not in total.target_dirs:
                total.target_dirs.append(d)
        total.clip_ids.extend(part.clip_ids)
    return total


@contextmanager
def _hopper_batch_lock(local_teacher_root: Path, *, timeout_s: float = 15.0, stale_s: float = 60.0) -> Iterator[None]:
    """Token-verified O_CREAT | O_EXCL lock matching local_teacher/_common.py."""
    receipts_dir = local_teacher_root / "receipts"
    receipts_dir.mkdir(parents=True, exist_ok=True)
    lock_path = receipts_dir / ".batch.lock"
    token = f"{os.getpid()}:{uuid.uuid4().hex}\n"
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            try:
                os.write(fd, token.encode("ascii"))
            finally:
                os.close(fd)
            break
        except FileExistsError:
            try:
                if (time.time() - lock_path.stat().st_mtime) > stale_s:
                    lock_path.unlink(missing_ok=True)
                    continue
            except OSError:
                pass
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Timed out waiting for batch lock: {lock_path}") from None
            time.sleep(0.05)
    try:
        yield
    finally:
        try:
            if lock_path.exists() and lock_path.read_text(encoding="ascii", errors="ignore") == token:
                lock_path.unlink(missing_ok=True)
        except OSError:
            pass


def is_worker_heartbeat_fresh(
    local_teacher_root: Path,
    max_age_s: float = HEARTBEAT_FRESH_SECONDS,
) -> tuple[bool, dict[str, Any] | None]:
    """Return (is_fresh, heartbeat_dict) scanning stage-scoped worker.*.heartbeat + legacy worker.heartbeat."""
    receipts_dir = local_teacher_root / "receipts"
    if not receipts_dir.exists():
        return False, None

    candidates: list[Path] = sorted(receipts_dir.glob("worker.*.heartbeat"))
    legacy = receipts_dir / "worker.heartbeat"
    if legacy.exists():
        candidates.append(legacy)

    now = time.time()
    best_data: dict[str, Any] | None = None
    best_ts = -1.0
    for hb_path in candidates:
        try:
            data = json.loads(hb_path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                continue
            ts = float(data.get("epoch", 0.0))
            if ts > best_ts:
                best_ts = ts
                best_data = data
        except Exception:
            continue

    if best_data is None:
        return False, None
    return (now - best_ts) <= max_age_s, best_data


def read_hopper_status(local_teacher_root: Path) -> dict[str, Any]:
    """Read-only snapshot of a Local Teacher Hopper's enabled complete-pair queue & active batch (P2-4)."""
    root = local_teacher_root.resolve()
    raw_root = root / "queue" / "raw"

    # Match discover_clips() rules: enabled stations from stations_manifest.json + flat queue/raw/
    search_dirs: list[Path] = []
    manifest_path = root / "config" / "stations_manifest.json"
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            for st in manifest.get("stations", []):
                if st.get("enabled", True):
                    sub = raw_root / str(st.get("raw_subdir") or st["station_id"])
                    if sub.exists() and sub.is_dir():
                        search_dirs.append(sub)
        except Exception:
            pass
    if raw_root.exists():
        search_dirs.append(raw_root)

    complete_ids: set[str] = set()
    for folder in search_dirs:
        mp4s = {
            p.stem
            for p in folder.iterdir()
            if p.is_file() and p.suffix.lower() == ".mp4" and not p.name.startswith(".") and ".tmp" not in p.name
        }
        wavs = {
            p.stem
            for p in folder.iterdir()
            if p.is_file() and p.suffix.lower() == ".wav" and not p.name.startswith(".") and ".tmp" not in p.name
        }
        complete_ids.update(mp4s & wavs)

    completed_ids: set[str] = set()
    comp_path = root / "receipts" / "completed_clips.jsonl"
    if comp_path.exists():
        for raw_line in comp_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if obj.get("clip_id"):
                    completed_ids.add(str(obj["clip_id"]))
            except json.JSONDecodeError:
                pass

    active_batch: dict[str, Any] | None = None
    active_path = root / "receipts" / "active_batch.json"
    try:
        data = json.loads(active_path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and data.get("state") != "completed":
            active_batch = data
    except (OSError, json.JSONDecodeError):
        pass

    grad_count = 0
    grad_path = root / "queue" / "pass2_final" / "gemini_graduation.jsonl"
    if grad_path.exists():
        grad_count = sum(1 for ln in grad_path.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip())

    hb_fresh, hb_data = is_worker_heartbeat_fresh(root)
    pending_ids = sorted(complete_ids - completed_ids)
    return {
        "exists": root.exists(),
        "hopper_total_clips": len(complete_ids),
        "pending_clips": len(pending_ids),
        "completed_clips": len(completed_ids),
        "active_batch": active_batch,
        "worker_active": hb_fresh,
        "worker_heartbeat": hb_data,
        "gemini_graduated_clips": grad_count,
        "graduation_file": str(grad_path),
    }


def reset_active_batch(local_teacher_root: Path, *, force: bool = False) -> bool:
    """Unlock/clear receipts/active_batch.json and pass1_done.json under .batch.lock."""
    with _hopper_batch_lock(local_teacher_root):
        if not force:
            fresh, hb = is_worker_heartbeat_fresh(local_teacher_root)
            if fresh:
                stage = (hb or {}).get("stage", "worker")
                raise RuntimeError(
                    f"Active worker heartbeat detected (stage={stage}). "
                    "Wait for the worker to finish or pass force=True to unlock."
                )
        removed = False
        receipts_dir = local_teacher_root / "receipts"
        for name in ("active_batch.json", "pass1_done.json"):
            p = receipts_dir / name
            try:
                p.unlink()
                removed = True
            except FileNotFoundError:
                pass
        if force and receipts_dir.exists():
            for hb_file in list(receipts_dir.glob("worker.*.heartbeat")) + [receipts_dir / "worker.heartbeat"]:
                try:
                    hb_file.unlink()
                    removed = True
                except FileNotFoundError:
                    pass
        return removed


def save_hopper_batch_prefs(
    local_teacher_root: Path,
    *,
    batch_size: int = 10,
    stop_at: str = "",
) -> Path:
    """Persist default batch_size and stop_at into <hopper_root>/config/stations_manifest.json."""
    manifest_path = local_teacher_root / "config" / "stations_manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    default_manifest: dict[str, Any] = {
        "version": 1,
        "workspace_root": "/workspace",
        "pass1_model": "unsloth/Muse-Glimmer-1.5-30B-GGUF",
        "pass2_model": "unsloth/Qwen4-35B-A3B-GGUF",
        "stations": [],
    }
    if manifest_path.exists():
        try:
            loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                default_manifest.update(loaded)
        except (OSError, json.JSONDecodeError):
            pass
    default_manifest["batch_size"] = max(0, int(batch_size))
    default_manifest["stop_at"] = stop_at.strip()
    _atomic_write_text(manifest_path, json.dumps(default_manifest, ensure_ascii=False, indent=2) + "\n")
    return manifest_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ingest EchoSight session(s) into Local Teacher hopper")
    parser.add_argument("source", type=Path, help="Session folder or parent folder of sessions")
    parser.add_argument(
        "--target",
        type=Path,
        default=DEFAULT_LOCAL_TEACHER_ROOT,
        help="Local Teacher root (default: C:/EchoSight)",
    )
    parser.add_argument("--chunk-seconds", type=float, default=DEFAULT_CHUNK_SECONDS)
    parser.add_argument("--idle-skip-ratio", type=float, default=DEFAULT_IDLE_SKIP_RATIO)
    parser.add_argument("--station", default=None, help="Optional station_XX subdir override")
    parser.add_argument(
        "--include-mic-narration",
        action="store_true",
        help="Transcribe local mic_thinkaloud.wav spans into optional <clip_id>.narration.jsonl Pass 2 hints.",
    )
    args = parser.parse_args(argv)

    summary = ingest_path_to_hopper(
        args.source,
        local_teacher_root=args.target,
        chunk_seconds=args.chunk_seconds,
        idle_skip_ratio=args.idle_skip_ratio,
        station_override=args.station,
        include_mic_narration=args.include_mic_narration,
        log_cb=print,
    )
    print(json.dumps(summary.__dict__, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
