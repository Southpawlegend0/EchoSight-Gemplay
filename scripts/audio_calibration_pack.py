#!/usr/bin/env python3
"""EchoSight Audio Calibration & Horizon Benchmark Test Pack.

Generates deterministic, offline test assets and local benchmark tools to replace
guessed audio constants (CLAP2 thresholds, stereo panning preservation, and Gemma 4
audio horizon token/latency budgets) with measured numbers.

Subcommands:
  1. build        Generate `data/calibration_pack/` (blind stereo pan MP4 + mono control,
                  720p test frame, 200/800/1600 ms WAV slices, L0..L9/R0..R9 preview,
                  CLAP2 label template, and instructions README).
  2. bench-gemma4 Benchmark 0 / 200 / 800 / 1600 ms audio slices against a local
                  OpenAI-compatible Gemma 4 12B Unified endpoint (Unsloth / llama-server).
  3. check-levels Print perceptual L0..L9 / R0..R9 levels, ILD (dB), and onset spikes
                  for any WAV file (e.g., an existing `audio_stereo.wav` capture).
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import os
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import wave
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _REPO_ROOT / "src"
if _SRC_DIR.exists() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from echosight.capture_audio import compute_stereo_rms, rms_to_meter_level  # noqa: E402
from echosight.config import find_ffmpeg, is_non_game_fg_window, redact_url, validate_endpoint_url  # noqa: E402
from echosight.wav_utils import _SegmentedWavReader, read_wav_header_info  # noqa: E402

DEFAULT_PACK_DIR = _REPO_ROOT / "data" / "calibration_pack"
DEFAULT_BASE_URL = "http://127.0.0.1:8080/v1"
DEFAULT_MODEL = "gemma-4-12b-unified"


def _write_wav_int16(path: Path, samples: np.ndarray, sample_rate: int, channels: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.clip(np.round(samples), -32768, 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(arr.tobytes())


def _level_digit(rms: float, min_db: float = -55.0, max_db: float = -3.0) -> int:
    """Map linear RMS [0..1] to perceptual integer 0..9 matching capture_audio.rms_to_meter_level."""
    lvl = rms_to_meter_level(rms, min_db=min_db, max_db=max_db)
    return int(max(0, min(9, round(lvl * 9.0))))


def _make_pulse_train(sample_rate: int, duration_s: float, *, peak_dbfs: float = -12.0) -> np.ndarray:
    """Synthesize 3 crisp, AAC-friendly percussive chime/knock bursts inside duration_s."""
    n = int(round(sample_rate * duration_s))
    sig = np.zeros(n, dtype=np.float32)
    peak_amp = 10.0 ** (peak_dbfs / 20.0)
    # 3 short pulses spaced 0.45 s apart (mix of crisp transient + harmonic ring)
    for offset_s in (0.05, 0.50, 0.95):
        i0 = int(round(offset_s * sample_rate))
        pulse_len = min(int(round(0.28 * sample_rate)), max(0, n - i0))
        if pulse_len <= 0:
            continue
        t = np.arange(pulse_len, dtype=np.float32) / float(sample_rate)
        env = np.minimum(1.0, t / 0.004) * np.exp(-t / 0.065)
        tone = (
            0.55 * np.sin(2.0 * math.pi * 660.0 * t)
            + 0.30 * np.sin(2.0 * math.pi * 1320.0 * t)
            + 0.15 * np.sin(2.0 * math.pi * 1980.0 * t)
        )
        burst = env * tone
        max_abs = float(np.max(np.abs(burst))) or 1.0
        sig[i0 : i0 + pulse_len] += (burst / max_abs) * peak_amp
    return np.clip(sig, -1.0, 1.0)


def _generate_stereo_pan_wav(out_wav: Path, sample_rate: int = 48000) -> dict[str, Any]:
    """Create a 10.0 s deterministic stereo test WAV: LEFT (2.0-3.5s), CENTER (5.0-6.5s), RIGHT (8.0-9.5s)."""
    total_s = 10.0
    n_total = int(round(sample_rate * total_s))
    buf = np.zeros((n_total, 2), dtype=np.float32)
    burst = _make_pulse_train(sample_rate, 1.5, peak_dbfs=-12.0)

    def _place(start_s: float, g_left: float, g_right: float) -> None:
        i0 = int(round(start_s * sample_rate))
        i1 = min(n_total, i0 + len(burst))
        seg = burst[: i1 - i0]
        buf[i0:i1, 0] += seg * g_left
        buf[i0:i1, 1] += seg * g_right

    # Hard Left -> Equal-power Center (-3 dB each channel) -> Hard Right
    _place(2.0, 1.0, 0.0)
    _place(5.0, 0.7071, 0.7071)
    _place(8.0, 0.0, 1.0)

    pcm16 = buf * 32767.0
    _write_wav_int16(out_wav, pcm16, sample_rate=sample_rate, channels=2)
    return {
        "file": out_wav.name,
        "sample_rate": sample_rate,
        "channels": 2,
        "duration_s": total_s,
        "answer_key": [
            {"t_start": 0.0, "t_end": 2.0, "expected": "silence"},
            {"t_start": 2.0, "t_end": 3.5, "expected": "LEFT only (3 pulses)"},
            {"t_start": 3.5, "t_end": 5.0, "expected": "silence"},
            {"t_start": 5.0, "t_end": 6.5, "expected": "CENTER (equal L/R, 3 pulses)"},
            {"t_start": 6.5, "t_end": 8.0, "expected": "silence"},
            {"t_start": 8.0, "t_end": 9.5, "expected": "RIGHT only (3 pulses)"},
            {"t_start": 9.5, "t_end": 10.0, "expected": "silence"},
        ],
    }


def _generate_blind_frame_image(width: int = 1280, height: int = 720, *, label: str = "") -> Image.Image:
    """Create a neutral 720p gameplay-like test frame with zero L/R directional visual hints."""
    img = Image.new("RGB", (width, height), (20, 24, 30))
    draw = ImageDraw.Draw(img)

    # Subtle perspective-style grid so JPEG compression resembles structured game imagery
    for x in range(0, width, 64):
        draw.line([(x, 0), (x, height)], fill=(30, 36, 44), width=1)
    for y in range(0, height, 64):
        draw.line([(0, y), (width, y)], fill=(30, 36, 44), width=1)

    # Neutral corner HUD boxes + center crosshair (no directional text!)
    draw.rectangle([(24, 24), (240, 72)], outline=(72, 86, 104), fill=(26, 31, 39), width=2)
    draw.rectangle([(width - 240, 24), (width - 24, 72)], outline=(72, 86, 104), fill=(26, 31, 39), width=2)
    draw.rectangle([(24, height - 76), (320, height - 24)], outline=(72, 86, 104), fill=(26, 31, 39), width=2)

    cx, cy = width // 2, height // 2
    draw.ellipse([(cx - 18, cy - 18), (cx + 18, cy + 18)], outline=(180, 198, 214), width=2)
    draw.line([(cx - 34, cy), (cx - 10, cy)], fill=(180, 198, 214), width=2)
    draw.line([(cx + 10, cy), (cx + 34, cy)], fill=(180, 198, 214), width=2)
    draw.line([(cx, cy - 34), (cx, cy - 10)], fill=(180, 198, 214), width=2)
    draw.line([(cx, cy + 10), (cx, cy + 34)], fill=(180, 198, 214), width=2)

    if label:
        draw.text((40, 42), label, fill=(196, 208, 222))
    return img


def _mux_blind_pan_mp4s(pack_dir: Path, wav_path: Path, ffmpeg_bin: str) -> tuple[Path, Path]:
    """Mux blind 720p 5 FPS H.264 MP4s: stereo (-ac 2 -b:a 96k) and mono control (-ac 1 -b:a 64k)."""
    frames_dir = pack_dir / "_tmp_pan_frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    stereo_mp4 = pack_dir / "stereo_pan_test_blind.mp4"
    mono_mp4 = pack_dir / "stereo_pan_test_mono_ctrl.mp4"
    popen_kwargs: dict[str, Any] = {"stdout": subprocess.PIPE, "stderr": subprocess.PIPE, "text": True}
    if sys.platform == "win32":
        popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)

    try:
        # 50 frames = 10.0 s at 5 Hz, timestamp only (strictly zero L/R hint)
        for idx in range(50):
            sec = idx * 0.2
            frame = _generate_blind_frame_image(1280, 720, label=f"t={sec:04.1f}s")
            frame.save(frames_dir / f"{idx:06d}.jpg", quality=88)

        for dst, channels, bitrate in ((stereo_mp4, "2", "96k"), (mono_mp4, "1", "64k")):
            cmd = [
                ffmpeg_bin,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-framerate",
                "5",
                "-i",
                str(frames_dir / "%06d.jpg"),
                "-i",
                str(wav_path),
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "24",
                "-pix_fmt",
                "yuv420p",
                "-r",
                "5",
                "-c:a",
                "aac",
                "-ac",
                channels,
                "-b:a",
                bitrate,
                "-shortest",
                "-movflags",
                "+faststart",
                str(dst),
            ]
            proc = subprocess.Popen(cmd, **popen_kwargs)
            _, stderr = proc.communicate(timeout=60.0)
            if proc.returncode != 0:
                raise RuntimeError(f"ffmpeg failed for {dst.name}: {(stderr or '').strip()}")
    finally:
        for f in frames_dir.glob("*.jpg"):
            f.unlink(missing_ok=True)
        try:
            frames_dir.rmdir()
        except OSError:
            pass
    return stereo_mp4, mono_mp4


def _generate_horizon_wavs(pack_dir: Path, sample_rate: int = 16000) -> list[str]:
    """Generate 200 / 800 / 1600 ms 16 kHz mono WAV slices with subtle ambient noise + a cue pulse."""
    created: list[str] = []
    rng = np.random.default_rng(42)
    for dur_ms in (200, 800, 1600):
        n = int(round(sample_rate * (dur_ms / 1000.0)))
        t = np.arange(n, dtype=np.float32) / float(sample_rate)
        ambient = rng.normal(0.0, 0.008, size=n).astype(np.float32)
        # Place a crisp multi-harmonic cue near the causal trailing edge
        cue_start = max(0.0, (dur_ms / 1000.0) - 0.18)
        cue_env = np.where(t >= cue_start, np.exp(-(t - cue_start) / 0.055), 0.0)
        cue = 0.22 * cue_env * (
            0.6 * np.sin(2.0 * math.pi * 520.0 * t) + 0.4 * np.sin(2.0 * math.pi * 1040.0 * t)
        )
        out_path = pack_dir / f"audio_{dur_ms}ms.wav"
        _write_wav_int16(out_path, (ambient + cue) * 32767.0, sample_rate=sample_rate, channels=1)
        created.append(out_path.name)
    return created


def compute_lr_levels_report(wav_path: Path, window_ms: int = 200) -> list[dict[str, Any]]:
    """Compute perceptual L0..L9 / R0..R9 tags, ILD (dB), and onset delta per window."""
    sr, ch, sw, n_frames = read_wav_header_info(wav_path)
    if sw != 2:
        raise ValueError(f"Expected 16-bit PCM WAV, got {sw * 8}-bit: {wav_path}")
    win_frames = max(1, int(round(sr * (window_ms / 1000.0))))
    rows: list[dict[str, Any]] = []
    ema_db: float | None = None

    with wave.open(str(wav_path), "rb") as wf:
        pos = 0
        idx = 0
        while pos < n_frames:
            take = min(win_frames, n_frames - pos)
            raw = wf.readframes(take)
            frame_bytes = 2 * ch
            usable = len(raw) - (len(raw) % frame_bytes)
            if usable <= 0:
                break
            arr = np.frombuffer(raw[:usable], dtype=np.int16).reshape(-1, ch)
            if ch > 2:
                # For raw >2ch captures, inspect FL/FR explicitly as a quick diagnostic
                stereo = arr[:, :2]
            else:
                stereo = arr
            rms_l, rms_r = compute_stereo_rms(stereo)
            l_dig = _level_digit(rms_l)
            r_dig = _level_digit(rms_r)
            rms_mix = math.sqrt(0.5 * (rms_l * rms_l + rms_r * rms_r))
            mix_db = -96.0 if rms_mix <= 1e-5 else round(20.0 * math.log10(rms_mix), 1)
            ild_db = round(20.0 * math.log10((rms_l + 1e-6) / (rms_r + 1e-6)), 1)
            onset_db = 0.0 if ema_db is None else round(mix_db - ema_db, 1)
            ema_db = mix_db if ema_db is None else (0.75 * ema_db + 0.25 * mix_db)

            rows.append(
                {
                    "w": idx,
                    "t_start": round(pos / float(sr), 2),
                    "t_end": round((pos + take) / float(sr), 2),
                    "tag": f"L{l_dig}/R{r_dig}",
                    "rms_dbfs": mix_db,
                    "ild_db": ild_db,
                    "onset_db": onset_db,
                }
            )
            pos += take
            idx += 1
    return rows


def _build_pack_readme(has_mp4: bool, ffmpeg_note: str) -> str:
    mp4_section = (
        "- `stereo_pan_test_blind.mp4` — 10 s 720p 5 FPS blind test clip (`-ac 2 -b:a 96k` stereo AAC; zero L/R visual labels)\n"
        "- `stereo_pan_test_mono_ctrl.mp4` — identical video with `-ac 1 -b:a 64k` mono AAC (control check)\n"
        if has_mp4
        else f"- *(MP4s skipped: {ffmpeg_note}. Re-run after installing ffmpeg.)*\n"
    )
    return f"""# EchoSight Audio Calibration & Horizon Benchmark Pack

Generated by `scripts/audio_calibration_pack.py build`.

## Files Included
- `stereo_pan_test.wav` — 10.0 s 48 kHz stereo PCM test wave
{mp4_section}- `stereo_pan_answer_key.json` — exact ground-truth LEFT / CENTER / RIGHT timestamps (do **not** send to Gemini!)
- `l_r_levels_preview.jsonl` — deterministic perceptual `L<0-9>/R<0-9>` tags per 200 ms window
- `frame_720p.jpg` — neutral 1280×720 test frame for Gemma 4 benchmarking
- `audio_200ms.wav`, `audio_800ms.wav`, `audio_1600ms.wav` — 16 kHz mono PCM slices for horizon benchmarking
- `labels_template.jsonl` — starter template for tagging 30–60 s real gameplay or compilation clips

---

## Test 1: CLAP2 Cue Threshold Calibration (30–60 s per pilot game)
Copy `labels_template.jsonl` to `labels.jsonl` and log real timestamps from either:
- **Existing recorded sessions** (best for final threshold & `negative_margin` calibration because wind/music/combat mix is realistic), or
- **Isolated game sound compilations** (great for comparing which descriptive CLAP2 prompt phrasing matches best).

Quickly inspect perceptual `L/R` levels and onset spikes on any session WAV:
```powershell
python scripts/audio_calibration_pack.py check-levels --wav "D:\\EchoSightData\\<session>\\audio_stereo.wav"
```

---

## Test 2: Gemini Stereo Preservation Check (~2 min)
1. Upload `stereo_pan_test_blind.mp4` (and optionally `stereo_pan_test_mono_ctrl.mp4`) in **Google AI Studio** (no API token needed) or via `google-genai` (uses `GEMINI_API_KEY` env var).
2. Paste this exact **blind prompt**:
   ```text
   Listen carefully to the stereo audio in this 10-second clip. Do not rely on visuals.
   List every group of chime pulses you hear with its approximate start-end timestamp (seconds)
   and whether it sounds LEFT only, RIGHT only, or CENTER (both ears equally).
   ```
3. Compare against `stereo_pan_answer_key.json`:
   - `2.0–3.5 s`: **LEFT only**
   - `5.0–6.5 s`: **CENTER**
   - `8.0–9.5 s`: **RIGHT only**
   - If Gemini gets LEFT/RIGHT right on `stereo_pan_test_blind.mp4` (and reports CENTER on the mono control), switching `mux_chunk_mp4` to `-ac 2` is confirmed useful!
   - If Gemini reports all 3 as CENTER/unknown, rely primarily on our deterministic `L<0-9>/R<0-9>` text tags instead.

---

## Test 3: Gemma 4 12B Unified Audio Horizon & Speed Benchmark on R9700 (~3 min)
With your local Gemma 4 12B Unified server running (Unsloth Studio typically listens on `:8888/v1` and **requires an API token** via `UNSLOTH_API_KEY`; `llama-server` typically listens on `:8080/v1` with optional `ECHOSIGHT_LOCAL_API_KEY`):
```powershell
# For Unsloth Studio (set your token in the current shell only; never commit or pass on CLI):
$env:UNSLOTH_API_KEY = "sk-unsloth-..."
python scripts/audio_calibration_pack.py bench-gemma4 --pack data/calibration_pack --base-url http://127.0.0.1:8888/v1 --model gemma-4-12b-unified --runs 5

# Or for llama-server (usually port 8080, no token unless --api-key is configured):
python scripts/audio_calibration_pack.py bench-gemma4 --pack data/calibration_pack --base-url http://127.0.0.1:8080/v1 --model gemma-4-12b-unified --runs 5
```
`bench-gemma4` reads `--api-key-env` (if given), otherwise checks `ECHOSIGHT_LOCAL_API_KEY` and then `UNSLOTH_API_KEY`. It refuses to send a token over non-loopback plaintext `http://`.

Optional — test against a real recorded game frame + real trailing 0.2 / 0.8 / 1.6 s audio:
```powershell
python scripts/audio_calibration_pack.py bench-gemma4 --session-dir "D:\\EchoSightData\\<session>" --window 120 --base-url http://127.0.0.1:8888/v1 --model gemma-4-12b-unified
```
Look at `delta_audio_tok` and `p50_ms` / `p95_ms` vs the **200 ms** (5 Hz) reflex target.
"""


def cmd_build(args: argparse.Namespace) -> int:
    pack_dir = Path(args.out).resolve()
    pack_dir.mkdir(parents=True, exist_ok=True)

    pan_wav = pack_dir / "stereo_pan_test.wav"
    answer_key = _generate_stereo_pan_wav(pan_wav)
    (pack_dir / "stereo_pan_answer_key.json").write_text(
        json.dumps(answer_key, indent=2) + "\n", encoding="utf-8"
    )

    frame_img = _generate_blind_frame_image(1280, 720, label="t=00.0s")
    frame_img.save(pack_dir / "frame_720p.jpg", quality=90)

    horizon_wavs = _generate_horizon_wavs(pack_dir)

    lr_rows = compute_lr_levels_report(pan_wav, window_ms=200)
    (pack_dir / "l_r_levels_preview.jsonl").write_text(
        "\n".join(json.dumps(r, separators=(",", ":")) for r in lr_rows) + "\n",
        encoding="utf-8",
    )

    template_rows = [
        {
            "game": "palworld",
            "source_wav": "PATH_TO_SESSION_OR_COMPILATION.wav",
            "source_kind": "gameplay_mix",
            "t_start": 12.40,
            "t_end": 12.80,
            "tag": "pal_sphere_throw",
            "notes": "replace with real timestamps (30-60s per game)",
        },
        {
            "game": "cyberpunk",
            "source_wav": "PATH_TO_SESSION_OR_COMPILATION.wav",
            "source_kind": "gameplay_mix",
            "t_start": 4.10,
            "t_end": 4.65,
            "tag": "quickhack_upload_tone",
            "notes": "also note 1-2 quiet negative spans like wind/music",
        },
    ]
    (pack_dir / "labels_template.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in template_rows) + "\n",
        encoding="utf-8",
    )

    ffmpeg_bin = find_ffmpeg()
    has_mp4 = False
    ffmpeg_note = "ffmpeg not found"
    if ffmpeg_bin:
        _mux_blind_pan_mp4s(pack_dir, pan_wav, ffmpeg_bin)
        has_mp4 = True
    (pack_dir / "README.md").write_text(_build_pack_readme(has_mp4, ffmpeg_note), encoding="utf-8")

    summary = {
        "pack_dir": str(pack_dir),
        "ffmpeg_used": bool(ffmpeg_bin),
        "stereo_mp4": str(pack_dir / "stereo_pan_test_blind.mp4") if has_mp4 else None,
        "mono_ctrl_mp4": str(pack_dir / "stereo_pan_test_mono_ctrl.mp4") if has_mp4 else None,
        "horizon_wavs": horizon_wavs,
        "lr_preview_windows": len(lr_rows),
    }
    print(json.dumps(summary, indent=2))
    return 0


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> Any:
        raise RuntimeError(f"Refusing HTTP {code} redirect to {redact_url(str(newurl))}")


def _post_json(url: str, payload: dict[str, Any], *, api_key: str, timeout_s: float) -> dict[str, Any]:
    norm_url, insecure_remote = validate_endpoint_url(url)
    if insecure_remote and api_key:
        raise RuntimeError(
            f"Refusing to send API key over plaintext http:// to {redact_url(norm_url)} (use https:// or loopback)."
        )
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(  # noqa: S310
        norm_url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    opener = urllib.request.build_opener(_NoRedirectHandler())
    with opener.open(req, timeout=timeout_s) as resp:  # noqa: S310
        data = json.loads(resp.read().decode("utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object from {redact_url(norm_url)}")
    return data


def _extract_real_session_assets(session_dir: Path, window_idx: int, tmp_dir: Path) -> tuple[Path, dict[int, Path]]:
    """Pull one real non-redacted 720p frame + 0.2 / 0.8 / 1.6 s causal mono WAV slices."""
    meta = json.loads((session_dir / "meta.json").read_text(encoding="utf-8"))
    target_row: dict[str, Any] | None = None
    with (session_dir / "ticks.jsonl").open("r", encoding="utf-8") as fh:
        for raw in fh:
            if not raw.strip():
                continue
            row = json.loads(raw)
            if int(row.get("window_idx", -1)) == window_idx:
                target_row = row
                break
    if target_row is None:
        raise ValueError(f"window_idx={window_idx} not found in {session_dir / 'ticks.jsonl'}")
    if is_non_game_fg_window(target_row.get("fg_window"), str(meta.get("game") or "")):
        raise RuntimeError(f"Refusing redacted non-game window_idx={window_idx} ({target_row.get('fg_window')!r}).")
    frame_rel = str(target_row.get("frame_rel") or "").strip()
    if not frame_rel:
        raise ValueError(f"window_idx={window_idx} has empty frame_rel.")
    base_resolved = session_dir.resolve()
    src_jpg = (base_resolved / frame_rel).resolve()
    if not src_jpg.is_relative_to(base_resolved) or not src_jpg.is_file():
        raise ValueError(f"Invalid or missing frame_rel: {frame_rel}")

    frame_out = tmp_dir / "real_frame_720p.jpg"
    with Image.open(src_jpg) as im:
        im.convert("RGB").resize((1280, 720), Image.Resampling.LANCZOS).save(frame_out, quality=90)

    a_end = int(target_row.get("audio_sample_end", 0))
    wavs: dict[int, Path] = {}
    reader = _SegmentedWavReader(session_dir, meta)
    try:
        sr = reader.sample_rate
        for dur_ms in (200, 800, 1600):
            n_src = int(round(sr * (dur_ms / 1000.0)))
            a_start = max(0, a_end - n_src)
            pcm = reader.read_slice(a_start, a_end)
            if pcm.ndim == 2:
                mono = pcm.astype(np.float32).mean(axis=1)
            else:
                mono = pcm.astype(np.float32)
            if sr != 16000 and len(mono) > 1:
                from math import gcd

                target_n = int(round(16000 * (dur_ms / 1000.0)))
                try:
                    from scipy.signal import resample_poly  # type: ignore[import-not-found]

                    g = gcd(sr, 16000)
                    mono = resample_poly(mono, 16000 // g, sr // g).astype(np.float32)
                except ImportError:
                    x_old = np.linspace(0.0, 1.0, num=len(mono), endpoint=False)
                    x_new = np.linspace(0.0, 1.0, num=target_n, endpoint=False)
                    mono = np.interp(x_new, x_old, mono).astype(np.float32)
            target_samples = int(round(16000 * (dur_ms / 1000.0)))
            if len(mono) < target_samples:
                mono = np.pad(mono, (0, target_samples - len(mono)), mode="constant")
            elif len(mono) > target_samples:
                mono = mono[-target_samples:]
            out_wav = tmp_dir / f"real_{dur_ms}ms.wav"
            _write_wav_int16(out_wav, mono, sample_rate=16000, channels=1)
            wavs[dur_ms] = out_wav
    finally:
        reader.close()
    return frame_out, wavs


def _build_bench_payload(model: str, img_b64: str, wav_b64: str | None, *, include_think_kwarg: bool) -> dict[str, Any]:
    parts: list[dict[str, Any]] = [
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}},
    ]
    if wav_b64 is not None:
        parts.append({"type": "input_audio", "input_audio": {"data": wav_b64, "format": "wav"}})
    parts.append({"type": "text", "text": "Tag: exploration. Output one short action line."})
    payload: dict[str, Any] = {
        "model": model,
        "temperature": 0.0,
        "max_tokens": 32,
        "messages": [
            {"role": "system", "content": "You are EchoSight, an autonomous game agent."},
            {"role": "user", "content": parts},
        ],
    }
    if include_think_kwarg:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    return payload


def _resolve_bench_api_key(api_key_env: str | None) -> tuple[str, str]:
    """Read API token strictly from env vars (never CLI args or disk)."""
    if api_key_env:
        val = os.environ.get(api_key_env, "").strip()
        if not val:
            raise RuntimeError(f"Environment variable {api_key_env!r} is empty or unset.")
        return val, api_key_env
    for var_name in ("ECHOSIGHT_LOCAL_API_KEY", "UNSLOTH_API_KEY"):
        val = os.environ.get(var_name, "").strip()
        if val:
            return val, var_name
    return "", "none"


def cmd_bench_gemma4(args: argparse.Namespace) -> int:
    norm_base, _ = validate_endpoint_url(args.base_url)
    endpoint = norm_base if norm_base.endswith("/chat/completions") else f"{norm_base}/chat/completions"
    api_key, key_source = _resolve_bench_api_key(args.api_key_env)
    runs = max(1, int(args.runs))

    with tempfile.TemporaryDirectory(prefix="echosight_audio_bench_") as tmp_str:
        if args.session_dir is not None:
            if args.window is None:
                raise ValueError("--window is required when --session-dir is provided.")
            img_path, wav_map = _extract_real_session_assets(Path(args.session_dir), int(args.window), Path(tmp_str))
        else:
            pack_dir = Path(args.pack)
            img_path = pack_dir / "frame_720p.jpg"
            wav_map = {
                200: pack_dir / "audio_200ms.wav",
                800: pack_dir / "audio_800ms.wav",
                1600: pack_dir / "audio_1600ms.wav",
            }
            if not img_path.is_file():
                raise FileNotFoundError(f"Missing {img_path}; run 'build' first.")

        img_b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
        cases: list[tuple[int, str | None]] = [(0, None)]
        for ms in (200, 800, 1600):
            wp = wav_map[ms]
            if not wp.is_file():
                raise FileNotFoundError(f"Missing {wp}; run 'build' first.")
            cases.append((ms, base64.b64encode(wp.read_bytes()).decode("ascii")))

        print(f"Benchmarking {redact_url(endpoint)} | model={args.model} | auth={key_source} | runs={runs} (+1 warmup)")
        print(f"{'audio_ms':>8} | {'prompt_tok':>10} | {'delta_tok':>9} | {'avg_ms':>7} | {'p50_ms':>7} | {'p95_ms':>7} | {'<=200ms':>7}")
        print("-" * 74)

        baseline_prompt_tok: int | None = None
        use_think_kwarg = True
        for dur_ms, wav_b64 in cases:
            latencies: list[float] = []
            prompt_tok: int | None = None

            # Warmup
            try:
                resp = _post_json(
                    endpoint,
                    _build_bench_payload(args.model, img_b64, wav_b64, include_think_kwarg=use_think_kwarg),
                    api_key=api_key,
                    timeout_s=args.timeout,
                )
            except urllib.error.HTTPError as exc:
                if exc.code == 400 and use_think_kwarg:
                    use_think_kwarg = False
                    resp = _post_json(
                        endpoint,
                        _build_bench_payload(args.model, img_b64, wav_b64, include_think_kwarg=False),
                        api_key=api_key,
                        timeout_s=args.timeout,
                    )
                else:
                    body = exc.read().decode("utf-8", errors="replace")[:300]
                    hint = (
                        " (set $env:UNSLOTH_API_KEY or $env:ECHOSIGHT_LOCAL_API_KEY and retry)"
                        if exc.code in (401, 403)
                        else ""
                    )
                    raise RuntimeError(f"HTTP {exc.code} for audio_ms={dur_ms}{hint}: {body}") from exc

            usage = resp.get("usage") if isinstance(resp.get("usage"), dict) else {}
            if isinstance(usage.get("prompt_tokens"), int):
                prompt_tok = usage["prompt_tokens"]

            for _ in range(runs):
                t0 = time.perf_counter()
                resp = _post_json(
                    endpoint,
                    _build_bench_payload(args.model, img_b64, wav_b64, include_think_kwarg=use_think_kwarg),
                    api_key=api_key,
                    timeout_s=args.timeout,
                )
                latencies.append((time.perf_counter() - t0) * 1000.0)
                usage = resp.get("usage") if isinstance(resp.get("usage"), dict) else {}
                if isinstance(usage.get("prompt_tokens"), int):
                    prompt_tok = usage["prompt_tokens"]

            if dur_ms == 0 and prompt_tok is not None:
                baseline_prompt_tok = prompt_tok
            delta_tok = (
                f"{prompt_tok - baseline_prompt_tok:+d}"
                if (prompt_tok is not None and baseline_prompt_tok is not None)
                else "n/a"
            )
            avg_ms = statistics.fmean(latencies)
            sorted_lat = sorted(latencies)
            p50 = statistics.median(sorted_lat)
            p95 = sorted_lat[min(len(sorted_lat) - 1, int(math.ceil(0.95 * len(sorted_lat))) - 1)]
            fits = "YES" if p50 <= 200.0 else "NO"
            pt_str = str(prompt_tok) if prompt_tok is not None else "n/a"
            print(f"{dur_ms:>8} | {pt_str:>10} | {delta_tok:>9} | {avg_ms:>7.1f} | {p50:>7.1f} | {p95:>7.1f} | {fits:>7}")
    return 0


def cmd_check_levels(args: argparse.Namespace) -> int:
    wav_path = Path(args.wav).resolve()
    if not wav_path.is_file():
        raise FileNotFoundError(f"WAV file not found: {wav_path}")
    rows = compute_lr_levels_report(wav_path, window_ms=max(20, int(args.window_ms)))
    sr, ch, _sw, n_frames = read_wav_header_info(wav_path)
    print(f"# {wav_path.name} | {sr} Hz | {ch}ch | {n_frames / float(sr):.2f}s | {len(rows)} windows ({args.window_ms} ms)")
    if ch > 2:
        print("# Note: >2ch raw WAV detected; displaying FL/FR pair preview.")
    shown = rows[: max(1, int(args.max_rows))]
    for r in shown:
        spike = "  <-- ONSET" if r["onset_db"] >= 8.0 and r["rms_dbfs"] > -42.0 else ""
        print(
            f"[{r['t_start']:05.2f}-{r['t_end']:05.2f}s] {r['tag']}  "
            f"rms={r['rms_dbfs']:>6.1f} dBFS  ild={r['ild_db']:>+5.1f} dB  onset={r['onset_db']:>+5.1f} dB{spike}"
        )
    if len(rows) > len(shown):
        print(f"... ({len(rows) - len(shown)} more window(s); pass --max-rows N to inspect more)")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="EchoSight audio calibration & horizon benchmark pack.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_build = sub.add_parser("build", help="Generate calibration WAV/JPG/MP4 assets and README.")
    p_build.add_argument("--out", type=Path, default=DEFAULT_PACK_DIR, help=f"Output directory (default: {DEFAULT_PACK_DIR}).")

    p_bench = sub.add_parser("bench-gemma4", help="Benchmark 0 / 200 / 800 / 1600 ms audio on a local Gemma 4 endpoint.")
    p_bench.add_argument("--pack", type=Path, default=DEFAULT_PACK_DIR, help="Calibration pack directory.")
    p_bench.add_argument("--session-dir", type=Path, default=None, help="Optional real session dir (overrides --pack).")
    p_bench.add_argument("--window", type=int, default=None, help="Target window_idx when using --session-dir.")
    p_bench.add_argument("--base-url", default=DEFAULT_BASE_URL, help=f"OpenAI-compatible base URL (default: {DEFAULT_BASE_URL}; Unsloth Studio is usually http://127.0.0.1:8888/v1).")
    p_bench.add_argument("--model", default=DEFAULT_MODEL, help=f"Model ID (default: {DEFAULT_MODEL}).")
    p_bench.add_argument(
        "--api-key-env",
        default=None,
        help="Optional env var name holding the Bearer token (default auto-checks ECHOSIGHT_LOCAL_API_KEY, then UNSLOTH_API_KEY).",
    )
    p_bench.add_argument("--runs", type=int, default=5, help="Timed runs per duration after 1 warmup (default: 5).")
    p_bench.add_argument("--timeout", type=float, default=60.0, help="HTTP timeout per request in seconds (default: 60).")

    p_lvl = sub.add_parser("check-levels", help="Inspect perceptual L0..L9 / R0..R9 tags and onset spikes for any WAV.")
    p_lvl.add_argument("--wav", type=Path, required=True, help="Path to PCM16 WAV file.")
    p_lvl.add_argument("--window-ms", type=int, default=200, help="Window size in ms (default: 200).")
    p_lvl.add_argument("--max-rows", type=int, default=60, help="Max rows printed (default: 60).")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "build":
        return cmd_build(args)
    if args.command == "bench-gemma4":
        return cmd_bench_gemma4(args)
    if args.command == "check-levels":
        return cmd_check_levels(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
