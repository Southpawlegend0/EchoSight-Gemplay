#!/usr/bin/env python3
"""Offline deterministic replay evaluator for Layer 2 Arbiter.

Replays recorded raw EchoSight sessions (`ticks.jsonl` + frames + stereo WAV)
through `DeterministicArbiter` to measure:
  - Per-tick CPU overhead (must stay well under 5 ms/tick)
  - State distributions (`CTRL`, `CUR`, `AUD`, `THINK`, `is_safe_pause`)
  - False-positive rate on healthy human gameplay (`STALL` + `LOOP_WARN` + `RECOVERY_1` + `MENU_STUCK`)
    against the `< 0.5%` acceptance gate from `docs/STATEFUL_V1_HARNESS_PLAN.md`.
"""

from __future__ import annotations

import argparse
import collections
import json
import statistics
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from echosight.action_format import parse_action_token
from echosight.arbiter import ArbiterConfig, DeterministicArbiter, TickObservation, downsample_gray
from echosight.wav_utils import _SegmentedWavReader


def replay_session(session_dir: Path, *, max_ticks: int | None = None, with_audio: bool = True) -> dict:
    meta_path = session_dir / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    game = str(meta.get("game") or session_dir.parent.name)

    arb = DeterministicArbiter(ArbiterConfig())
    audio_reader = _SegmentedWavReader(session_dir, meta) if with_audio else None

    ctrl_counts: collections.Counter[str] = collections.Counter()
    cur_counts: collections.Counter[str] = collections.Counter()
    think_counts: collections.Counter[str] = collections.Counter()
    aud_spk = 0
    safe_pauses = 0
    step_ms: list[float] = []
    prev_dxgi: float | None = None
    total = 0

    try:
        with (session_dir / "ticks.jsonl").open("r", encoding="utf-8") as fh:
            for line in fh:
                if max_ticks is not None and total >= max_ticks:
                    break
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                frame_rel = row.get("frame_rel")
                gray_small = None
                if frame_rel:
                    fpath = session_dir / frame_rel
                    if fpath.exists():
                        raw = np.fromfile(str(fpath), dtype=np.uint8)
                        bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
                        if bgr is not None:
                            gray_small = downsample_gray(bgr)

                aud_slice = None
                if audio_reader is not None:
                    a0 = int(row.get("audio_sample_start", 0) or 0)
                    a1 = int(row.get("audio_sample_end", a0) or a0)
                    if a1 > a0:
                        aud_slice = audio_reader.read_slice(a0, a1)

                dxgi_ts = row.get("dxgi_frame_ts")
                stale = dxgi_ts is not None and prev_dxgi is not None and dxgi_ts == prev_dxgi
                if dxgi_ts is not None:
                    prev_dxgi = dxgi_ts

                tok = str(row.get("action_token", ""))
                dx = dy = 0
                keys: tuple[str, ...] = ()
                try:
                    win = parse_action_token(tok)
                    dx, dy = win.dx, win.dy
                    key_set: list[str] = []
                    for sl in win.slices:
                        for k in sl:
                            if k not in key_set:
                                key_set.append(k)
                    keys = tuple(key_set)
                except ValueError:
                    pass

                obs = TickObservation(
                    t_s=float(row.get("t_start", total * 0.2)),
                    frame_gray_small=gray_small,
                    audio_stereo=aud_slice,
                    cursor_visible=row.get("cursor_visible"),
                    cursor_x=row.get("cursor_x"),
                    cursor_y=row.get("cursor_y"),
                    fg_window=row.get("fg_window"),
                    target_game=game,
                    stale_dxgi=stale,
                    last_dx=dx,
                    last_dy=dy,
                    last_keys=keys,
                    last_action_sig=tok,
                    model_threat="T0",
                )
                t0 = time.perf_counter()
                dec = arb.step(obs)
                step_ms.append((time.perf_counter() - t0) * 1000.0)

                ctrl_counts[dec.ctrl] += 1
                cur_counts[dec.cur] += 1
                think_counts[dec.think] += 1
                if dec.aud.startswith("AUD:SPK"):
                    aud_spk += 1
                if dec.is_safe_pause:
                    safe_pauses += 1
                total += 1
    finally:
        if audio_reader is not None:
            audio_reader.close()

    fp_count = ctrl_counts["STALL"] + ctrl_counts["LOOP_WARN"] + ctrl_counts["RECOVERY_1"] + ctrl_counts["MENU_STUCK"]
    fp_pct = (100.0 * fp_count / total) if total else 0.0
    return {
        "session": session_dir.name,
        "ticks": total,
        "duration_min": round(total * 0.2 / 60.0, 2),
        "fp_count": fp_count,
        "fp_pct": round(fp_pct, 3),
        "ctrl": dict(ctrl_counts),
        "cur": dict(cur_counts),
        "think": dict(think_counts),
        "aud_spikes": aud_spk,
        "safe_pauses": safe_pauses,
        "cpu_p50_ms": round(statistics.median(step_ms), 3) if step_ms else 0.0,
        "cpu_p95_ms": round(sorted(step_ms)[int(0.95 * (len(step_ms) - 1))], 3) if step_ms else 0.0,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("sessions", nargs="+", type=Path)
    ap.add_argument("--max-ticks", type=int, default=None)
    ap.add_argument("--no-audio", action="store_true")
    args = ap.parse_args()

    tot_ticks = 0
    tot_fp = 0
    for s in args.sessions:
        res = replay_session(s, max_ticks=args.max_ticks, with_audio=not args.no_audio)
        tot_ticks += res["ticks"]
        tot_fp += res["fp_count"]
        print(json.dumps(res))

    agg_fp = (100.0 * tot_fp / tot_ticks) if tot_ticks else 0.0
    print(f"\nAGGREGATE: {tot_ticks} ticks ({tot_ticks * 0.2 / 60.0:.1f} min) | FP={tot_fp} ({agg_fp:.3f}%) | gate=<0.5% -> {'PASS' if agg_fp < 0.5 else 'TUNE'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
