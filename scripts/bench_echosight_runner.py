#!/usr/bin/env python3
"""Benchmark & smoke-test client for C:\\EchoSight\\runtime\\bin\\echosight_runner.exe.

Drives the isolated Thin C++ Runner over raw binary stdin -> JSON-lines stdout IPC
(zero HTTP, zero JPEG encode/decode, zero base64) to measure:
  - Stateful SWA Ring Buffer latency (Pinned Zone A + 1 frame + 200 ms F32 PCM per tick)
  - Hardwired L0 empty-thought prefill (<|channel>thought\\n<channel|>) + draft-mtp speed
  - Vision budget comparison: 80 vs 128 vs 266 vs Foveated Dual-Crop (peripheral + 1:1 fovea)
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np

DEFAULT_RUNNER = r"C:\EchoSight\runtime\bin\echosight_runner.exe"
DEFAULT_SNAP = (
    r"C:\Users\south\.cache\huggingface\hub\models--unsloth--gemma-4-12B-it-qat-GGUF"
    r"\snapshots\980b060c40a8539ac159e0501a3e0f66a6365af3"
)
DEFAULT_MODEL = rf"{DEFAULT_SNAP}\gemma-4-12B-it-qat-UD-Q4_K_XL.gguf"
DEFAULT_MMPROJ = rf"{DEFAULT_SNAP}\mmproj-BF16.gguf"
DEFAULT_MTP = rf"{DEFAULT_SNAP}\mtp-gemma-4-12B-it.gguf"

SYSTEM_PROMPT = (
    "<|think|>\n"
    "You are EchoSight, an autonomous single-player game agent running at 5 Hz. "
    "Respond ONLY with threat level and one action chunk token and nothing else: "
    "T0 <|action_start|> dX dY dZ ; k1 ; k2 ; k3 ; k4 ; k5 ; k6 <|action_end|>\n"
    "Example: T0 <|action_start|> 15 -5 0 ; W Shift ; W Shift ; W ; W ; W ; W <|action_end|>"
)


class EchoSightRunnerClient:
    """Thin binary-IPC client for echosight_runner.exe."""

    def __init__(
        self,
        *,
        runner_exe: str = DEFAULT_RUNNER,
        model_path: str = DEFAULT_MODEL,
        mmproj_path: str = DEFAULT_MMPROJ,
        mtp_path: str = DEFAULT_MTP,
        device: str = "ROCm1",
        ctx_size: int = 4096,
        image_max_tokens: int = 80,
        mtp_n_max: int = 6,
        swa_full: bool = False,
    ) -> None:
        cmd = [
            runner_exe,
            "-m",
            model_path,
            "--mmproj",
            mmproj_path,
            "--device",
            device,
            "-sm",
            "none",
            "-ngl",
            "99",
            "-fa",
            "on",
            "-c",
            str(ctx_size),
            "-np",
            "1",
            "--fit",
            "off",
            "-rea",
            "off",
            "-b",
            "2048",
            "-ub",
            "1024",
            "-ctk",
            "q8_0",
            "-ctv",
            "q8_0",
            "--image-max-tokens",
            str(image_max_tokens),
        ]
        if swa_full:
            cmd.append("--swa-full")
        if mtp_path and mtp_n_max > 0:
            cmd.extend(
                [
                    "--spec-type",
                    "draft-mtp",
                    "-md",
                    mtp_path,
                    "-ngld",
                    "99",
                    "--spec-draft-n-max",
                    str(mtp_n_max),
                ]
            )

        self._stderr_path = Path(r"C:\EchoSight\runtime\runner_stderr.log")
        self._stderr_fp = self._stderr_path.open("wb")
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._stderr_fp,
            bufsize=0,
        )
        if self.proc.stdout is None:
            raise RuntimeError("Runner stdout unavailable")
        ready_line = self.proc.stdout.readline().decode("utf-8", errors="replace").strip()
        if not ready_line:
            self._stderr_fp.flush()
            err = self._stderr_path.read_text(encoding="utf-8", errors="replace")
            raise RuntimeError(f"Runner failed to start:\n{err[-1500:]}")
        self.ready_info = json.loads(ready_line)

    def _send_str(self, s: str) -> None:
        if self.proc.stdin is None:
            raise RuntimeError("Runner stdin unavailable")
        b = s.encode("utf-8")
        self.proc.stdin.write(struct.pack("<I", len(b)))
        if b:
            self.proc.stdin.write(b)

    def _read_resp(self) -> dict[str, Any]:
        if self.proc.stdout is None:
            raise RuntimeError("Runner stdout unavailable")
        line = self.proc.stdout.readline().decode("utf-8", errors="replace").strip()
        if not line:
            self._stderr_fp.flush()
            err = self._stderr_path.read_text(encoding="utf-8", errors="replace")
            raise RuntimeError(f"Runner exited unexpectedly:\n{err[-1500:]}")
        return json.loads(line)

    def init_zone_a(self, system_prompt: str) -> dict[str, Any]:
        if self.proc.stdin is None:
            raise RuntimeError("Runner stdin unavailable")
        self.proc.stdin.write(b"INIT")
        self._send_str(system_prompt)
        self.proc.stdin.flush()
        return self._read_resp()

    def reset_zone_b(self) -> dict[str, Any]:
        if self.proc.stdin is None:
            raise RuntimeError("Runner stdin unavailable")
        self.proc.stdin.write(b"RSTB")
        self.proc.stdin.flush()
        return self._read_resp()

    def tick(
        self,
        images_rgb: list[np.ndarray],
        audio_f32: np.ndarray | None,
        user_text: str,
        *,
        max_tokens: int = 24,
        l0_prefill: bool = True,
        reset_first: bool = False,
        stop_str: str = "<|action_end|>",
    ) -> dict[str, Any]:
        if self.proc.stdin is None:
            raise RuntimeError("Runner stdin unavailable")
        flags = (1 if l0_prefill else 0) | (2 if reset_first else 0)
        self.proc.stdin.write(b"TICK")
        self.proc.stdin.write(struct.pack("<III", flags, max_tokens, len(images_rgb)))
        for img in images_rgb:
            if img.ndim != 3 or img.shape[2] != 3:
                raise ValueError(f"Expected HxWx3 RGB array, got {img.shape}")
            c_img = np.ascontiguousarray(img, dtype=np.uint8)
            h, w, _ = c_img.shape
            self.proc.stdin.write(struct.pack("<II", w, h))
            self.proc.stdin.write(c_img.tobytes())
        if audio_f32 is not None and audio_f32.size > 0:
            c_aud = np.ascontiguousarray(audio_f32.reshape(-1), dtype=np.float32)
            self.proc.stdin.write(struct.pack("<I", c_aud.size))
            self.proc.stdin.write(c_aud.tobytes())
        else:
            self.proc.stdin.write(struct.pack("<I", 0))
        self._send_str(user_text)
        self._send_str(stop_str)
        self.proc.stdin.flush()
        return self._read_resp()

    def close(self) -> None:
        if self.proc.poll() is None:
            try:
                if self.proc.stdin is not None:
                    self.proc.stdin.write(b"QUIT")
                    self.proc.stdin.flush()
                self.proc.wait(timeout=5)
            except Exception:
                self.proc.kill()
        try:
            self._stderr_fp.close()
        except Exception:
            pass


def make_synthetic_frames_and_audio(
    num_ticks: int,
    *,
    width: int = 1280,
    height: int = 720,
    audio_ms: int = 200,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    rng = np.random.default_rng(123)
    frames: list[np.ndarray] = []
    audios: list[np.ndarray] = []
    sr = 16000
    n_samples = int(sr * (audio_ms / 1000.0))

    for i in range(num_ticks):
        base = np.full((height, width, 3), (24, 30, 38), dtype=np.uint8)
        grain = rng.integers(-6, 7, size=(height // 4, width // 4, 3), dtype=np.int16)
        grain_up = np.repeat(np.repeat(grain, 4, axis=0), 4, axis=1)
        arr = np.clip(base.astype(np.int16) + grain_up, 0, 255).astype(np.uint8)
        dx = (i * 43) % (width - 240)
        dy = 180 + ((i * 29) % 240)
        cv2.rectangle(arr, (dx, dy), (dx + 140, dy + 110), (70, 120, 165), -1)
        cv2.rectangle(arr, (24, 24), (240, 56), (45, 95, 65), -1)
        cv2.putText(arr, f"HP 88  AMMO {30 - (i % 12)}  T={i * 0.2:.1f}s", (32, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (235, 240, 245), 1)
        frames.append(arr)

        if n_samples > 0:
            t = np.arange(n_samples, dtype=np.float32) / float(sr)
            sig = rng.normal(0.0, 0.01, size=n_samples).astype(np.float32)
            if i % 3 == 0:
                sig += 0.20 * np.exp(-t / 0.045) * np.sin(2.0 * math.pi * (480.0 + 40.0 * (i % 5)) * t)
            audios.append(sig)
        else:
            audios.append(np.zeros(0, dtype=np.float32))
    return frames, audios


def make_foveated_pair(frame_1080p: np.ndarray, *, cx: int | None = None, cy: int | None = None) -> list[np.ndarray]:
    h, w, _ = frame_1080p.shape
    periph = cv2.resize(frame_1080p, (1280, 720), interpolation=cv2.INTER_AREA)
    cw, ch = min(640, w), min(360, h)
    cx = w // 2 if cx is None else cx
    cy = h // 2 if cy is None else cy
    x0 = max(0, min(w - cw, cx - cw // 2))
    y0 = max(0, min(h - ch, cy - ch // 2))
    fovea = frame_1080p[y0 : y0 + ch, x0 : x0 + cw]
    return [periph, fovea]


def pct(vals: list[float], p: float) -> float:
    s = sorted(vals)
    return s[min(len(s) - 1, max(0, int(math.ceil(p * len(s))) - 1))]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image-max-tokens", type=int, default=80)
    ap.add_argument("--audio-ms", type=int, default=200)
    ap.add_argument("--ticks", type=int, default=12)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--max-tokens", type=int, default=22)
    ap.add_argument("--mtp-n-max", type=int, default=6)
    ap.add_argument("--swa-full", action="store_true")
    ap.add_argument("--dual-crop", action="store_true")
    ap.add_argument("--stateless", action="store_true", help="Reset Zone B before every tick")
    ap.add_argument("--device", default="ROCm1")
    args = ap.parse_args()

    client = EchoSightRunnerClient(
        device=args.device,
        image_max_tokens=args.image_max_tokens,
        mtp_n_max=args.mtp_n_max,
        swa_full=args.swa_full,
    )
    try:
        print("READY:", json.dumps(client.ready_info))
        init_res = client.init_zone_a(SYSTEM_PROMPT)
        print("INIT :", json.dumps(init_res))

        total = args.warmup + args.ticks
        w, h = (1920, 1080) if args.dual_crop else (1280, 720)
        frames, audios = make_synthetic_frames_and_audio(total, width=w, height=h, audio_ms=args.audio_ms)

        measured: list[dict[str, Any]] = []
        for i in range(total):
            imgs = make_foveated_pair(frames[i]) if args.dual_crop else [frames[i]]
            aud = audios[i] if args.audio_ms > 0 else None
            hdr = "[T0_5m OK LOCK AUD:L2/R3 L0]"
            res = client.tick(
                imgs,
                aud,
                hdr,
                max_tokens=args.max_tokens,
                l0_prefill=True,
                reset_first=args.stateless,
            )
            tag = "WARM" if i < args.warmup else f"T{i - args.warmup:02d}"
            print(
                f"  [{tag}] ttft={res['ttft_ms']:6.1f}ms dec={res['decode_ms']:5.1f}ms "
                f"e2e={res['e2e_ms']:6.1f}ms tok={res['comp_tok']:2d} ({res['tok_s']:5.1f} t/s) "
                f"mtp={res['draft_acc']}/{res['draft_tot']} ptok={res['prompt_tok']} npast={res['n_past']} "
                f"out={res['text'][:42]!r}"
            )
            if i >= args.warmup:
                measured.append(res)

        ttfts = [r["ttft_ms"] for r in measured]
        decs = [r["decode_ms"] for r in measured]
        e2es = [r["e2e_ms"] for r in measured]
        tps = [r["tok_s"] for r in measured if r["tok_s"] > 0]
        p50_e2e = statistics.median(e2es)
        print(
            f"\nSUMMARY (mode={'stateless' if args.stateless else 'stateful_swa'} "
            f"img_max={args.image_max_tokens} dual={args.dual_crop} aud={args.audio_ms}ms "
            f"swa_full={args.swa_full} mtp={args.mtp_n_max}):\n"
            f"  TTFT p50={statistics.median(ttfts):.1f}ms (p95={pct(ttfts, 0.95):.1f}ms)\n"
            f"  DEC  p50={statistics.median(decs):.1f}ms ({statistics.median(tps) if tps else 0:.1f} tok/s)\n"
            f"  E2E  p50={p50_e2e:.1f}ms (p95={pct(e2es, 0.95):.1f}ms) -> ~{1000.0 / p50_e2e:.2f} Hz"
        )
    finally:
        client.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
