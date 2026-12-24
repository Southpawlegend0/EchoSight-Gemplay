#!/usr/bin/env python3
"""Simulated 5 Hz Closed-Loop Game-Agent Latency Benchmark (RF-003).

Simulates EchoSight / GemPlay driving a local OpenAI-compatible Gemma 4 12B Unified
endpoint (Unsloth Studio / llama-server) with realistic:
  - Lumine-style action output tokens:
    `<|action_start|> dX dY dZ ; k1 ; k2 ; k3 ; k4 ; k5 ; k6 <|action_end|>`
  - Distinct per-tick 720p JPEG frames (so caches cannot cheat on identical bytes)
  - Causal trailing 16 kHz mono WAV audio (`200 ms`, `800 ms`, or incremental `200 ms` per turn)
  - SSE streaming (`stream=True`) to split **TTFT (upload + prefill)** from **decode**

Modes benchmarked (select one or `all`):
  - `stateless_1f` : 1 new 720p frame + full audio slice per tick (no history frames)
  - `stateless_4f` : 4 frames (`w-3..w`) + full audio slice re-uploaded every tick (worst case)
  - `stateful_kv`  : multi-turn rolling window appending ONLY 1 new frame + 1 new 200 ms audio
                     chunk per tick (tests real KV prefix reuse & minimum PCIe bandwidth)
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import math
import os
import statistics
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _REPO_ROOT / "src"
if _SRC_DIR.exists() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from echosight.config import is_non_game_fg_window, redact_url, validate_endpoint_url  # noqa: E402
from echosight.wav_utils import _SegmentedWavReader  # noqa: E402

DEFAULT_BASE_URL = "http://127.0.0.1:8888/v1"
DEFAULT_MODEL = "unsloth/gemma-4-12B-it-qat-GGUF"

SYSTEM_PROMPT = (
    "You are EchoSight, an autonomous single-player game agent running at 5 Hz. "
    "Respond ONLY with one action chunk token and nothing else: "
    "<|action_start|> dX dY dZ ; k1 ; k2 ; k3 ; k4 ; k5 ; k6 <|action_end|>\n"
    "Example: <|action_start|> 15 -5 0 ; W Shift ; W Shift ; W ; W ; W ; W <|action_end|>"
)


@dataclass
class TickMetrics:
    tick: int
    kb_sent: float
    ttft_ms: float
    decode_ms: float
    e2e_ms: float
    prompt_tok: int | None
    cached_tok: int | None
    comp_tok: int | None
    output_preview: str


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> Any:
        raise RuntimeError(f"Refusing HTTP {code} redirect to {redact_url(str(newurl))}")


def _resolve_api_key(api_key_env: str | None) -> tuple[str, str]:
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


def _wav_bytes_from_f32(samples: np.ndarray, sample_rate: int = 16000) -> bytes:
    import wave

    pcm = np.clip(np.round(samples * 32767.0), -32768, 32767).astype(np.int16)
    bio = io.BytesIO()
    with wave.open(bio, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return bio.getvalue()


def _make_synthetic_tick_assets(
    num_ticks: int,
    *,
    width: int = 1280,
    height: int = 720,
    jpeg_quality: int = 80,
) -> tuple[list[bytes], list[bytes]]:
    """Generate distinct game-like 720p JPEGs + 200 ms 16 kHz mono WAV chunks."""
    rng = np.random.default_rng(123)
    frames: list[bytes] = []
    audio_200ms: list[bytes] = []
    sr = 16000
    n200 = int(sr * 0.2)

    for i in range(num_ticks):
        # Distinct shifting rectangle + texture noise so JPEG bytes & image tokens vary realistically
        base = np.full((height, width, 3), (24, 30, 38), dtype=np.uint8)
        grain = rng.integers(-6, 7, size=(height // 4, width // 4, 3), dtype=np.int16)
        grain_up = np.repeat(np.repeat(grain, 4, axis=0), 4, axis=1)
        arr = np.clip(base.astype(np.int16) + grain_up, 0, 255).astype(np.uint8)
        img = Image.fromarray(arr, mode="RGB")
        draw = ImageDraw.Draw(img)

        dx = (i * 43) % (width - 240)
        dy = 180 + ((i * 29) % 240)
        draw.rectangle([(dx, dy), (dx + 140, dy + 110)], fill=(70, 120, 165), outline=(190, 220, 240), width=3)
        draw.rectangle([(0, height - 64), (width, height)], fill=(16, 20, 26))
        draw.rectangle([(24, 24), (240, 56)], fill=(45, 95, 65), outline=(150, 220, 170), width=2)
        cx, cy = width // 2, height // 2
        draw.ellipse([(cx - 12, cy - 12), (cx + 12, cy + 12)], outline=(240, 240, 240), width=2)
        draw.text((34, 34), f"HP 88  AMMO {30 - (i % 12)}  T={i * 0.2:.1f}s", fill=(235, 240, 245))

        bio = io.BytesIO()
        img.save(bio, format="JPEG", quality=jpeg_quality)
        frames.append(bio.getvalue())

        t = np.arange(n200, dtype=np.float32) / float(sr)
        sig = rng.normal(0.0, 0.01, size=n200).astype(np.float32)
        if i % 3 == 0:
            env = np.exp(-t / 0.045)
            sig += 0.20 * env * np.sin(2.0 * math.pi * (480.0 + 40.0 * (i % 5)) * t)
        audio_200ms.append(_wav_bytes_from_f32(sig, sample_rate=sr))

    return frames, audio_200ms


def _load_real_tick_assets(
    session_dir: Path,
    start_window: int,
    num_ticks: int,
    *,
    width: int = 1280,
    height: int = 720,
    jpeg_quality: int = 80,
) -> tuple[list[bytes], list[bytes]]:
    meta = json.loads((session_dir / "meta.json").read_text(encoding="utf-8"))
    game = str(meta.get("game") or "")
    rows_by_win: dict[int, dict[str, Any]] = {}
    with (session_dir / "ticks.jsonl").open("r", encoding="utf-8") as fh:
        for raw in fh:
            if not raw.strip():
                continue
            r = json.loads(raw)
            wi = int(r.get("window_idx", -1))
            if start_window <= wi < start_window + num_ticks:
                rows_by_win[wi] = r

    base_resolved = session_dir.resolve()
    frames: list[bytes] = []
    audio_200ms: list[bytes] = []
    reader = _SegmentedWavReader(session_dir, meta)
    try:
        sr = reader.sample_rate
        n_src = int(round(sr * 0.2))
        for offset in range(num_ticks):
            wi = start_window + offset
            row = rows_by_win.get(wi)
            if row is None:
                raise ValueError(f"Missing window_idx={wi} in {session_dir / 'ticks.jsonl'}")
            if is_non_game_fg_window(row.get("fg_window"), game):
                raise RuntimeError(f"Refusing redacted non-game window_idx={wi} ({row.get('fg_window')!r}).")
            rel = str(row.get("frame_rel") or "").strip()
            src_jpg = (base_resolved / rel).resolve()
            if not rel or not src_jpg.is_relative_to(base_resolved) or not src_jpg.is_file():
                raise ValueError(f"Missing or invalid frame_rel at window_idx={wi}: {rel!r}")
            with Image.open(src_jpg) as im:
                bio = io.BytesIO()
                im.convert("RGB").resize((width, height), Image.Resampling.LANCZOS).save(
                    bio, format="JPEG", quality=jpeg_quality
                )
                frames.append(bio.getvalue())

            a_end = int(row.get("audio_sample_end", 0))
            a_start = max(0, a_end - n_src)
            pcm = reader.read_slice(a_start, a_end)
            mono = pcm.astype(np.float32).mean(axis=1) / 32768.0 if pcm.ndim == 2 else pcm.astype(np.float32) / 32768.0
            if sr != 16000 and len(mono) > 1:
                from math import gcd

                try:
                    from scipy.signal import resample_poly  # type: ignore[import-not-found]

                    g = gcd(sr, 16000)
                    mono = resample_poly(mono, 16000 // g, sr // g).astype(np.float32)
                except ImportError:
                    x_old = np.linspace(0.0, 1.0, num=len(mono), endpoint=False)
                    x_new = np.linspace(0.0, 1.0, num=3200, endpoint=False)
                    mono = np.interp(x_new, x_old, mono).astype(np.float32)
            if len(mono) < 3200:
                mono = np.pad(mono, (0, 3200 - len(mono)), mode="constant")
            elif len(mono) > 3200:
                mono = mono[-3200:]
            audio_200ms.append(_wav_bytes_from_f32(mono, sample_rate=16000))
    finally:
        reader.close()
    return frames, audio_200ms


def _concat_wav_pcm(wav_list: list[bytes], sample_rate: int = 16000) -> bytes:
    """Concatenate raw PCM16 bodies of mono WAV slices seamlessly."""
    import wave

    chunks: list[bytes] = []
    for raw in wav_list:
        with wave.open(io.BytesIO(raw), "rb") as wf:
            chunks.append(wf.readframes(wf.getnframes()))
    bio = io.BytesIO()
    with wave.open(bio, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(sample_rate)
        out.writeframes(b"".join(chunks))
    return bio.getvalue()


def _stream_chat_completion(
    endpoint: str,
    payload: dict[str, Any],
    *,
    api_key: str,
    timeout_s: float,
) -> tuple[float, float, float, int | None, int | None, int | None, str, float]:
    """POST streaming SSE chat completion and return timing/usage stats."""
    norm_url, insecure_remote = validate_endpoint_url(endpoint)
    if insecure_remote and api_key:
        raise RuntimeError(f"Refusing to send API key over insecure http:// to {redact_url(norm_url)}")
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    kb_sent = len(body) / 1024.0
    req = urllib.request.Request(norm_url, data=body, headers=headers, method="POST")  # noqa: S310
    opener = urllib.request.build_opener(_NoRedirectHandler())

    t_start = time.perf_counter()
    t_first: float | None = None
    out_parts: list[str] = []
    prompt_tok: int | None = None
    cached_tok: int | None = None
    comp_tok: int | None = None

    with opener.open(req, timeout=timeout_s) as resp:  # noqa: S310
        ctype = str(resp.headers.get("Content-Type") or "").lower()
        if "text/event-stream" not in ctype:
            # Server ignored stream=True and returned plain JSON
            data = json.loads(resp.read().decode("utf-8"))
            t_end = time.perf_counter()
            usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
            prompt_tok = usage.get("prompt_tokens") if isinstance(usage.get("prompt_tokens"), int) else None
            comp_tok = usage.get("completion_tokens") if isinstance(usage.get("completion_tokens"), int) else None
            pdet = usage.get("prompt_tokens_details") if isinstance(usage.get("prompt_tokens_details"), dict) else {}
            cached_tok = pdet.get("cached_tokens") if isinstance(pdet.get("cached_tokens"), int) else None
            choices = data.get("choices") or []
            msg = choices[0].get("message", {}) if choices else {}
            text = str(msg.get("content") or "").strip()
            total_ms = (t_end - t_start) * 1000.0
            return total_ms, 0.0, total_ms, prompt_tok, cached_tok, comp_tok, text, kb_sent

        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            try:
                evt = json.loads(data_str)
            except json.JSONDecodeError:
                continue
            choices = evt.get("choices") or []
            if choices and isinstance(choices[0], dict):
                delta = choices[0].get("delta") or {}
                piece = delta.get("content")
                if isinstance(piece, str) and piece:
                    if t_first is None:
                        t_first = time.perf_counter()
                    out_parts.append(piece)
            usage = evt.get("usage")
            if isinstance(usage, dict):
                if isinstance(usage.get("prompt_tokens"), int):
                    prompt_tok = usage["prompt_tokens"]
                if isinstance(usage.get("completion_tokens"), int):
                    comp_tok = usage["completion_tokens"]
                pdet = usage.get("prompt_tokens_details")
                if isinstance(pdet, dict) and isinstance(pdet.get("cached_tokens"), int):
                    cached_tok = pdet["cached_tokens"]

    t_end = time.perf_counter()
    if t_first is None:
        t_first = t_end
    ttft_ms = (t_first - t_start) * 1000.0
    decode_ms = (t_end - t_first) * 1000.0
    e2e_ms = (t_end - t_start) * 1000.0
    return ttft_ms, decode_ms, e2e_ms, prompt_tok, cached_tok, comp_tok, "".join(out_parts).strip(), kb_sent


def _pct(values: list[float], p: float) -> float:
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(math.ceil(p * len(s))) - 1))
    return s[idx]


def _make_media_parts(frame_bytes_list: list[bytes], wav_bytes: bytes | None, label: str) -> list[dict[str, Any]]:
    parts: list[dict[str, Any]] = []
    for raw_jpg in frame_bytes_list:
        b64 = base64.b64encode(raw_jpg).decode("ascii")
        parts.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
    if wav_bytes is not None:
        wb64 = base64.b64encode(wav_bytes).decode("ascii")
        parts.append({"type": "input_audio", "input_audio": {"data": wb64, "format": "wav"}})
    parts.append({"type": "text", "text": label})
    return parts


def _run_mode(
    mode: str,
    *,
    endpoint: str,
    model: str,
    api_key: str,
    frames: list[bytes],
    audio_200ms: list[bytes],
    audio_ms: int,
    max_tokens: int,
    history_turns: int,
    warmup: int,
    timeout_s: float,
) -> list[TickMetrics]:
    """Run one simulated closed-loop streaming mode across all ticks."""
    use_think_kwarg = True
    use_cache_prompt = True
    use_stream_options = True

    def _call(messages: list[dict[str, Any]]) -> tuple[float, float, float, int | None, int | None, int | None, str, float]:
        nonlocal use_think_kwarg, use_cache_prompt, use_stream_options
        for _attempt in range(4):
            payload: dict[str, Any] = {
                "model": model,
                "temperature": 0.0,
                "max_tokens": max_tokens,
                "stream": True,
                "stop": ["<|action_end|>"],
                "messages": messages,
            }
            if use_stream_options:
                payload["stream_options"] = {"include_usage": True}
            if use_think_kwarg:
                payload["chat_template_kwargs"] = {"enable_thinking": False}
            if use_cache_prompt:
                payload["cache_prompt"] = True
            try:
                return _stream_chat_completion(endpoint, payload, api_key=api_key, timeout_s=timeout_s)
            except urllib.error.HTTPError as exc:
                body = exc.read().decode("utf-8", errors="replace")[:300]
                if exc.code == 400:
                    if use_cache_prompt and "cache_prompt" in body.lower():
                        use_cache_prompt = False
                        continue
                    if use_stream_options and "stream_options" in body.lower():
                        use_stream_options = False
                        continue
                    if use_think_kwarg and ("chat_template" in body.lower() or "thinking" in body.lower()):
                        use_think_kwarg = False
                        continue
                    if use_cache_prompt:
                        use_cache_prompt = False
                        continue
                    if use_stream_options:
                        use_stream_options = False
                        continue
                    if use_think_kwarg:
                        use_think_kwarg = False
                        continue
                raise RuntimeError(f"HTTP {exc.code} in mode={mode}: {body}") from exc
        raise RuntimeError(f"Exhausted fallback attempts in mode={mode}")

    n_slices = max(1, audio_ms // 200) if audio_ms > 0 else 0
    metrics: list[TickMetrics] = []
    history_messages: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT}]

    for i in range(len(frames)):
        if mode == "stateless_1f":
            wav_slice = None
            if n_slices > 0:
                lo = max(0, i - n_slices + 1)
                wav_slice = _concat_wav_pcm(audio_200ms[lo : i + 1])
            msgs = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": _make_media_parts([frames[i]], wav_slice, "Tag: exploration.")},
            ]
        elif mode == "stateless_4f":
            idxs = [max(0, i - k) for k in (3, 2, 1, 0)]
            wav_slice = None
            if n_slices > 0:
                lo = max(0, i - n_slices + 1)
                wav_slice = _concat_wav_pcm(audio_200ms[lo : i + 1])
            msgs = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": _make_media_parts([frames[k] for k in idxs], wav_slice, "Tag: exploration.")},
            ]
        elif mode == "stateful_kv":
            # Unsloth Studio only allows `input_audio` on the LATEST user message:
            # strip audio parts from any earlier user turns (matching Audio-SASH!).
            for prev_msg in history_messages[1:]:
                if prev_msg.get("role") == "user" and isinstance(prev_msg.get("content"), list):
                    prev_msg["content"] = [
                        p for p in prev_msg["content"] if p.get("type") != "input_audio"
                    ]
            # Append ONLY 1 new frame + latest rolling audio slice (matching KV prefix reuse!)
            wav_inc = None
            if n_slices > 0:
                lo = max(0, i - n_slices + 1)
                wav_inc = _concat_wav_pcm(audio_200ms[lo : i + 1])
            history_messages.append(
                {"role": "user", "content": _make_media_parts([frames[i]], wav_inc, "Tag: exploration.")}
            )
            # Keep system prompt + last `history_turns` user/assistant exchanges
            if history_turns > 0 and len(history_messages) > 1 + history_turns * 2:
                history_messages = [history_messages[0], *history_messages[-(history_turns * 2 - 1) :]]
            msgs = history_messages
        else:
            raise ValueError(f"Unknown mode: {mode}")

        ttft_ms, decode_ms, e2e_ms, pt, ct, compt, out_txt, kb_sent = _call(msgs)

        if mode == "stateful_kv":
            # Keep realistic action echo in assistant history so next turn has clean context
            echo = out_txt if out_txt else "<|action_start|> 0 0 0 ; W ; W ; W ; W ; W ; W"
            if "<|action_end|>" not in echo:
                echo = f"{echo} <|action_end|>"
            history_messages.append({"role": "assistant", "content": echo})

        if i >= warmup:
            metrics.append(
                TickMetrics(
                    tick=i,
                    kb_sent=kb_sent,
                    ttft_ms=ttft_ms,
                    decode_ms=decode_ms,
                    e2e_ms=e2e_ms,
                    prompt_tok=pt,
                    cached_tok=ct,
                    comp_tok=compt,
                    output_preview=out_txt.replace("\n", " ")[:60],
                )
            )
    return metrics


def _print_summary(mode: str, audio_ms: int, rows: list[TickMetrics]) -> None:
    if not rows:
        print(f"{mode} (audio={audio_ms}ms): no measured ticks")
        return
    ttfts = [r.ttft_ms for r in rows]
    decs = [r.decode_ms for r in rows]
    e2es = [r.e2e_ms for r in rows]
    kbs = [r.kb_sent for r in rows]
    pts = [r.prompt_tok for r in rows if r.prompt_tok is not None]
    cts = [r.cached_tok for r in rows if r.cached_tok is not None]
    compts = [r.comp_tok for r in rows if r.comp_tok is not None]

    within_200 = sum(1 for v in e2es if v <= 200.0)
    pct_200 = 100.0 * within_200 / len(e2es)
    avg_comp = statistics.fmean(compts) if compts else None
    avg_dec_s = max(1e-6, statistics.fmean(decs) / 1000.0)
    tok_s = (avg_comp / avg_dec_s) if (avg_comp is not None and statistics.fmean(decs) > 1.0) else None
    p50_e2e = _pct(e2es, 0.50)
    sustained_hz = 1000.0 / max(1.0, p50_e2e)

    pt_str = f"{int(statistics.fmean(pts))}" if pts else "n/a"
    ct_str = f"{int(statistics.fmean(cts))}" if cts else "n/a"
    cp_str = f"{avg_comp:.1f}" if avg_comp is not None else "n/a"
    tps_str = f"{tok_s:.1f}" if tok_s is not None else "n/a"

    print(
        f"{mode:<12} | {audio_ms:>4}ms | {statistics.fmean(kbs):>6.1f}KB | "
        f"pt={pt_str:>4} (cache={ct_str:>3}) | out={cp_str:>4} ({tps_str:>5} t/s) | "
        f"TTFT={_pct(ttfts, 0.50):>5.1f}ms | DEC={_pct(decs, 0.50):>5.1f}ms | "
        f"E2E p50={p50_e2e:>5.1f} p95={_pct(e2es, 0.95):>5.1f} max={max(e2es):>5.1f}ms | "
        f"<=200ms:{pct_200:>5.1f}% | ~{sustained_hz:.2f} Hz"
    )
    print(f"  sample out: {rows[-1].output_preview!r}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Simulate 5 Hz EchoSight/GemPlay latency against a local Gemma 4 endpoint.")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL, help=f"OpenAI-compatible base URL (default: {DEFAULT_BASE_URL}).")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"Model ID (default: {DEFAULT_MODEL}).")
    parser.add_argument("--api-key-env", default=None, help="Env var holding Bearer token (auto-checks ECHOSIGHT_LOCAL_API_KEY, UNSLOTH_API_KEY).")
    parser.add_argument(
        "--modes",
        nargs="+",
        default=["stateless_1f", "stateless_4f", "stateful_kv"],
        choices=["stateless_1f", "stateless_4f", "stateful_kv"],
        help="Modes to simulate (default: all three).",
    )
    parser.add_argument("--audio-ms", type=int, nargs="+", default=[200, 800], help="Audio window sizes in ms for stateless modes (default: 200 800).")
    parser.add_argument("--ticks", type=int, default=12, help="Measured ticks per run (default: 12).")
    parser.add_argument("--warmup", type=int, default=2, help="Warmup ticks excluded from stats (default: 2).")
    parser.add_argument("--max-tokens", type=int, default=28, help="Max output tokens (default: 28 for reflex action chunk; ~64-80 for thinking).")
    parser.add_argument("--history-turns", type=int, default=4, help="Rolling turns kept in stateful_kv mode (default: 4).")
    parser.add_argument("--width", type=int, default=1280, help="Frame width (default: 1280).")
    parser.add_argument("--height", type=int, default=720, help="Frame height (default: 720).")
    parser.add_argument("--jpeg-quality", type=int, default=80, help="JPEG quality 1-100 (default: 80).")
    parser.add_argument("--same-frame", action="store_true", help="Repeat tick 0 frame bytes to test image-embedding cache hits.")
    parser.add_argument("--session-dir", type=Path, default=None, help="Optional real EchoSight session dir.")
    parser.add_argument("--start-window", type=int, default=10, help="Start window_idx when using --session-dir.")
    parser.add_argument("--timeout", type=float, default=120.0, help="HTTP timeout per tick in seconds (default: 120).")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    norm_base, _ = validate_endpoint_url(args.base_url)
    endpoint = norm_base if norm_base.endswith("/chat/completions") else f"{norm_base}/chat/completions"
    api_key, key_source = _resolve_api_key(args.api_key_env)

    total_ticks = max(1, int(args.warmup) + int(args.ticks))
    if args.session_dir is not None:
        frames, audio_200ms = _load_real_tick_assets(
            Path(args.session_dir),
            int(args.start_window),
            total_ticks,
            width=args.width,
            height=args.height,
            jpeg_quality=args.jpeg_quality,
        )
        src_desc = f"real({args.session_dir.name}@{args.start_window})"
    else:
        frames, audio_200ms = _make_synthetic_tick_assets(
            total_ticks,
            width=args.width,
            height=args.height,
            jpeg_quality=args.jpeg_quality,
        )
        src_desc = f"synthetic({args.width}x{args.height}, q={args.jpeg_quality}, avg {statistics.fmean(len(f) for f in frames) / 1024:.1f}KB/jpg)"

    if args.same_frame:
        frames = [frames[0]] * len(frames)
        src_desc += " [SAME_FRAME]"

    print(
        f"Simulating {redact_url(endpoint)} | model={args.model} | auth={key_source} | "
        f"src={src_desc} | measured={args.ticks} warmup={args.warmup} max_tok={args.max_tokens}"
    )
    print("-" * 124)

    for mode in args.modes:
        if mode == "stateful_kv":
            for ams in args.audio_ms:
                rows = _run_mode(
                    mode,
                    endpoint=endpoint,
                    model=args.model,
                    api_key=api_key,
                    frames=frames,
                    audio_200ms=audio_200ms,
                    audio_ms=ams,
                    max_tokens=args.max_tokens,
                    history_turns=args.history_turns,
                    warmup=args.warmup,
                    timeout_s=args.timeout,
                )
                _print_summary(mode, ams, rows)
        else:
            for ams in args.audio_ms:
                rows = _run_mode(
                    mode,
                    endpoint=endpoint,
                    model=args.model,
                    api_key=api_key,
                    frames=frames,
                    audio_200ms=audio_200ms,
                    audio_ms=ams,
                    max_tokens=args.max_tokens,
                    history_turns=args.history_turns,
                    warmup=args.warmup,
                    timeout_s=args.timeout,
                )
                _print_summary(mode, ams, rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
