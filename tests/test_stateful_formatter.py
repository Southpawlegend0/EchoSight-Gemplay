"""Unit tests for the Milestone 4 Stateful SWA Trajectory Formatter & threat_level schema."""

from __future__ import annotations

import json
import wave
from pathlib import Path

import cv2
import numpy as np

from echosight.arbiter import EMPTY_THOUGHT_PREFILL
from echosight.distillation import TargetAnnotation
from echosight.format_dataset import format_stateful_dataset


def _make_synthetic_session(session_dir: Path, n_ticks: int = 22) -> None:
    frames_dir = session_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    sr = 48000
    samples_per_tick = int(sr * 0.2)
    total_samples = samples_per_tick * n_ticks

    wav_path = session_dir / "audio_stereo.wav"
    audio = np.zeros((total_samples, 2), dtype=np.int16)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(audio.tobytes())

    meta = {
        "game": "palworld",
        "game_slug": "palworld",
        "tag": "exploration",
        "video_hz": 5,
        "input_hz": 30,
        "subticks_per_window": 6,
        "audio_filename": "audio_stereo.wav",
        "audio_sample_rate": sr,
        "windows_recorded": n_ticks,
    }
    (session_dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")

    lines: list[str] = []
    for i in range(n_ticks):
        img = np.full((1080, 1920, 3), (30, 40, 60), dtype=np.uint8)
        cv2.rectangle(img, ((i * 70) % 1400, 120), ((i * 70) % 1400 + 360, 760), (180, 110, 60), -1)
        cv2.circle(img, (960, 540), 180, (220, 230, 240), -1)
        cv2.imwrite(str(frames_dir / f"{i:06d}.jpg"), img)
        is_menu = i == 10
        row = {
            "window_idx": i,
            "t_start": round(i * 0.2, 3),
            "t_end": round((i + 1) * 0.2, 3),
            "frame_rel": f"frames/{i:06d}.jpg",
            "audio_sample_start": i * samples_per_tick,
            "audio_sample_end": (i + 1) * samples_per_tick,
            "action_token": "<|action_start|> 10 0 0 ; W ; W ; W ; W ; W ; W <|action_end|>",
            "cursor_visible": is_menu,
            "cursor_x": 960 if is_menu else 0,
            "cursor_y": 540 if is_menu else 0,
            "fg_window": {"exe": "Palworld-Win64-Shipping.exe", "title": "Palworld"},
            "dxgi_frame_ts": 100.0 + i * 0.2,
        }
        lines.append(json.dumps(row))
    (session_dir / "ticks.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_format_stateful_dataset_packs_trajectories_with_parity(tmp_path: Path):
    raw_dir = tmp_path / "raw" / "palworld_01"
    out_dir = tmp_path / "formatted_stateful"
    distill_dir = tmp_path / "distill"
    distill_dir.mkdir(parents=True)
    _make_synthetic_session(raw_dir, n_ticks=20)

    # Provide 2 teacher annotations: tick 4 (normal thought, T0) and tick 15 (T4 damage lockout!)
    ann_rows = [
        {
            "assistant": "<|channel>thought\nClear path ahead, sprinting forward.\n<channel|><|action_start|> 10 0 0 ; W ; W ; W ; W ; W ; W <|action_end|>",
            "meta": {
                "window_idx": 4,
                "session_dir": str(raw_dir),
                "ui_mode": "gameplay",
                "event_type": "movement_std",
                "threat_level": "T0",
            },
        },
        {
            "assistant": "<|channel>thought\nTaking hit from boss, dodge now.\n<channel|><|action_start|> 10 0 0 ; W ; W ; W ; W ; W ; W <|action_end|>",
            "meta": {
                "window_idx": 15,
                "session_dir": str(raw_dir),
                "ui_mode": "gameplay",
                "event_type": "combat_evade",
                "threat_level": "T4",
            },
        },
    ]
    (distill_dir / "train_gemma4.jsonl").write_text(
        "\n".join(json.dumps(r) for r in ann_rows) + "\n", encoding="utf-8"
    )

    manifest = format_stateful_dataset(
        raw_dir=raw_dir,
        out_dir=out_dir,
        pack_ticks=20,
        min_pack_ticks=8,
        telemetry_dropout=0.25,
        action_dropout=0.40,
        hi_res_menus=True,
        distill_dir=distill_dir,
    )
    assert manifest.exists()
    trajs = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(trajs) == 1
    traj = trajs[0]
    assert traj["num_ticks"] == 20
    assert "<|think|>" in traj["system"]

    turns = traj["turns"]
    assert len(turns) == 20
    assert turns[-1]["action_history_masked"] is False
    assert any(t["action_history_masked"] for t in turns[:-1])

    # Gameplay frame resized to 864x480
    img0 = cv2.imread(str(out_dir / turns[0]["image"]))
    assert img0 is not None and (img0.shape[1], img0.shape[0]) == (864, 480)

    # Menu frame (tick 10, CUR:FREE, safe T0) resized to 1056x576 hi-res with cursor painted
    assert turns[10]["hi_res"] is True
    img_menu = cv2.imread(str(out_dir / turns[10]["image"]))
    assert img_menu is not None and (img_menu.shape[1], img_menu.shape[0]) == (1056, 576)

    # Tick 4 has distilled thought; tick 0 has empty L0 prefill; tick 15 (T4 lockout!) forces L0!
    assert turns[0]["has_thought"] is False
    assert turns[0]["assistant"].startswith(EMPTY_THOUGHT_PREFILL)
    assert turns[4]["has_thought"] is True
    assert "Clear path ahead" in turns[4]["assistant"]
    assert turns[15]["threat"] == "T4"
    assert turns[15]["has_thought"] is False
    assert turns[15]["assistant"].startswith(f"{EMPTY_THOUGHT_PREFILL}T4 ")


def test_target_annotation_threat_level_validation_and_default():
    a1 = TargetAnnotation(
        window_idx=1,
        ui_mode="gameplay",
        event_type="combat_engage",
        threat_level="t4",
        thought="Taking heavy fire, dodging left.",
    )
    assert a1.threat_level == "T4"

    # Backwards-compatible default when omitted
    a2 = TargetAnnotation(
        window_idx=2,
        ui_mode="gameplay",
        event_type="movement_std",
        thought="Walking forward down street.",
    )
    assert a2.threat_level == "T?"
