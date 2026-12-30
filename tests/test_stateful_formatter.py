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

    # Provide 3 teacher annotations: tick 4 (normal thought, T0), tick 15 (empty-thought T4 lockout!), and tick 18 (empty-thought T0 L0!)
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
            "assistant": "<|channel>thought\n<channel|><|action_start|> 10 0 0 ; W ; W ; W ; W ; W ; W <|action_end|>",
            "meta": {
                "window_idx": 15,
                "session_dir": str(raw_dir),
                "ui_mode": "gameplay",
                "event_type": "combat_evade",
                "threat_level": "T4",
                "needs_thought": False,
            },
        },
        {
            "assistant": "<|channel>thought\n<channel|><|action_start|> 10 0 0 ; W ; W ; W ; W ; W ; W <|action_end|>",
            "meta": {
                "window_idx": 18,
                "session_dir": str(raw_dir),
                "ui_mode": "gameplay",
                "event_type": "movement_std",
                "threat_level": "T0",
                "needs_thought": False,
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

    # Gameplay frame resized to 864x480 with 4:4:4 chroma (no subsampling)
    img0_path = out_dir / turns[0]["image"]
    img0 = cv2.imread(str(img0_path))
    assert img0 is not None and (img0.shape[1], img0.shape[0]) == (864, 480)
    assert _jpeg_sampling_factors(img0_path.read_bytes()) == [(1, 1), (1, 1), (1, 1)]

    # Menu frame (tick 10, CUR:FREE, safe T0) resized to 1056x576 hi-res with cursor painted & 4:4:4 chroma
    assert turns[10]["hi_res"] is True
    img_menu_path = out_dir / turns[10]["image"]
    img_menu = cv2.imread(str(img_menu_path))
    assert img_menu is not None and (img_menu.shape[1], img_menu.shape[0]) == (1056, 576)
    assert _jpeg_sampling_factors(img_menu_path.read_bytes()) == [(1, 1), (1, 1), (1, 1)]

    # Tick 4 has distilled thought; tick 0 has empty L0 prefill; tick 15 (T4 lockout!) forces L0!
    assert turns[0]["has_thought"] is False
    assert turns[0]["assistant"].startswith(EMPTY_THOUGHT_PREFILL)
    assert turns[4]["has_thought"] is True
    assert "Clear path ahead" in turns[4]["assistant"]
    assert turns[15]["threat"] == "T4"
    assert turns[15]["has_thought"] is False
    assert turns[15]["assistant"].startswith(f"{EMPTY_THOUGHT_PREFILL}T4 ")
    # Tick 18 (empty-thought T0 L0 row) must also be retained so calm anchors override prior T4!
    assert turns[18]["threat"] == "T0"
    assert turns[18]["has_thought"] is False
    assert turns[18]["assistant"].startswith(f"{EMPTY_THOUGHT_PREFILL}T0 ")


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


def test_stateful_formatter_no_leakage_think_parity_native_cursor_and_legacy_tags(tmp_path: Path):
    """Regression test for P0-3, P1-3, P1-4, P1-8, P2-5."""
    raw_dir = tmp_path / "raw" / "palworld_1440p"
    out_dir = tmp_path / "formatted_stateful"
    distill_dir = tmp_path / "distill"
    distill_dir.mkdir(parents=True)
    _make_synthetic_session(raw_dir, n_ticks=20)

    # Rewrite meta.json to simulate 1280x720 downscaled JPEGs captured from a 2560x1440 native desktop
    meta_path = raw_dir / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["native_frame_shape"] = [2560, 1440]
    meta_path.write_text(json.dumps(meta), encoding="utf-8")

    # Downscale tick 10 JPEG to 1280x720 and set cursor at native desktop center (1280, 720)
    f10_path = raw_dir / "frames" / "000010.jpg"
    img10 = cv2.imread(str(f10_path))
    assert img10 is not None
    cv2.imwrite(str(f10_path), cv2.resize(img10, (1280, 720)))

    ticks_path = raw_dir / "ticks.jsonl"
    rows = [json.loads(line) for line in ticks_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows[10]["cursor_visible"] = True
    rows[10]["cursor_x"] = 1280
    rows[10]["cursor_y"] = 720
    ticks_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    # Legacy pre-v0.6.0 annotations: threat_level=null + canonical tags + needs_thought=False
    ann_rows = [
        {
            "assistant": "<|channel>thought\nClear path ahead.\n<channel|><|action_start|> 10 0 0 ; W ; W ; W ; W ; W ; W <|action_end|>",
            "meta": {
                "window_idx": 4,
                "session_dir": str(raw_dir),
                "ui_mode": "gameplay",
                "event_type": "state_menu",
                "threat_level": None,
            },
        },
        {
            "assistant": "<|channel>thought\nSuppressed thought.\n<channel|><|action_start|> 10 0 0 ; W ; W ; W ; W ; W ; W <|action_end|>",
            "meta": {
                "window_idx": 6,
                "session_dir": str(raw_dir),
                "ui_mode": "gameplay",
                "event_type": "movement_std",
                "threat_level": "T0",
                "needs_thought": False,
            },
        },
        {
            "assistant": "<|channel>thought\nHazard hit, dodge!\n<channel|><|action_start|> 10 0 0 ; W ; W ; W ; W ; W ; W <|action_end|>",
            "meta": {
                "window_idx": 15,
                "session_dir": str(raw_dir),
                "ui_mode": "gameplay",
                "event_type": "state_hazard",
                "threat_level": None,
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
        telemetry_dropout=0.0,
        action_dropout=0.0,
        hi_res_menus=True,
        distill_dir=distill_dir,
    )
    trajs = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    turns = trajs[0]["turns"]

    # P0-3: Tick 15 input header must see t-1 threat (T0), NOT leaked T4, while target is T4
    assert turns[15]["header"].startswith("[T0 ")
    assert turns[15]["threat"] == "T4"
    assert turns[15]["assistant"].startswith(f"{EMPTY_THOUGHT_PREFILL}T4 ")

    # P0-3: Unannotated ticks after tick 15 must NOT stay permanently frozen at T4
    assert turns[17]["threat"] == "T3"
    assert turns[19]["threat"] == "T2"

    # P1-3: Header THINK slot must ALWAYS agree with has_thought across every turn
    for t in turns:
        assert t["header"].endswith(f" {t['think']}]")
        if t["has_thought"]:
            assert t["think"] in ("L1", "L2")
            assert not t["assistant"].startswith(EMPTY_THOUGHT_PREFILL)
        else:
            assert t["think"] == "L0"
            assert t["assistant"].startswith(EMPTY_THOUGHT_PREFILL)

    # needs_thought=False suppresses thought even when thought text is present
    assert turns[6]["has_thought"] is False
    assert turns[6]["think"] == "L0"

    # P1-4: Cursor at native (1280, 720) on 2560x1440 desktop painted at center (528, 288) of 1056x576
    img_menu = cv2.imread(str(out_dir / turns[10]["image"]))
    assert img_menu is not None and (img_menu.shape[1], img_menu.shape[0]) == (1056, 576)
    # BGR for magenta aim dot (RGB 255, 40, 180 -> BGR ~ 180, 40, 255)
    b, g, r = [int(v) for v in img_menu[288, 528]]
    assert r > 200 and b > 140 and g < 80


def test_swa_runner_config_defaults_and_prepare_frame_validation():
    from echosight.swa_runner import SWARunnerConfig, prepare_frame_rgb

    assert SWARunnerConfig().ctx_size == 16384
    assert SWARunnerConfig().image_max_tokens == 266
    rgb = np.zeros((720, 1280, 3), dtype=np.uint8)
    out = prepare_frame_rgb(rgb, image_max_tokens=192)
    assert out.shape == (480, 864, 3)

    try:
        prepare_frame_rgb(np.zeros((480, 864), dtype=np.uint8))
        raised = False
    except ValueError:
        raised = True
    assert raised is True


def _jpeg_sampling_factors(jpeg_bytes: bytes) -> list[tuple[int, int]] | None:
    """Parse JPEG SOF0/SOF2 marker to return component (H, V) sampling factors."""
    i = 2
    n = len(jpeg_bytes)
    while i + 9 < n:
        if jpeg_bytes[i] != 0xFF:
            i += 1
            continue
        marker = jpeg_bytes[i + 1]
        if marker in (0xC0, 0xC2):
            n_comp = jpeg_bytes[i + 9]
            if i + 10 + 3 * n_comp > n:
                return None
            return [
                (jpeg_bytes[i + 10 + 3 * k + 1] >> 4, jpeg_bytes[i + 10 + 3 * k + 1] & 0x0F)
                for k in range(n_comp)
            ]
        if marker in (0xD8, 0xD9) or (0xD0 <= marker <= 0xD7) or marker == 0x01:
            i += 2
            continue
        seg_len = int.from_bytes(jpeg_bytes[i + 2 : i + 4], "big")
        if seg_len < 2:
            return None
        i += 2 + seg_len
    return None


def test_jpeg_encode_uses_444_chroma(tmp_path: Path):
    from echosight.capture_video import AsyncFrameWriter
    from echosight.config import jpeg_encode_params

    params = jpeg_encode_params(cv2, 90)
    img = np.zeros((64, 64, 3), dtype=np.uint8)
    img[:, :, 2] = 255
    ok, buf = cv2.imencode(".jpg", img, params)
    assert ok
    assert _jpeg_sampling_factors(buf.tobytes()) == [(1, 1), (1, 1), (1, 1)]

    dst = tmp_path / "captured.jpg"
    writer = AsyncFrameWriter(jpeg_quality=90)
    assert writer.jpeg_chroma == "4:4:4"
    writer.start()
    assert writer.enqueue(dst, img) is True
    writer.stop(timeout=5.0)
    assert dst.exists()
    assert _jpeg_sampling_factors(dst.read_bytes()) == [(1, 1), (1, 1), (1, 1)]


def test_jpeg_chroma_detection_and_dataset_filtering(tmp_path: Path):
    import pytest

    from echosight.config import (
        detect_jpeg_chroma,
        jpeg_chroma_mode,
        jpeg_encode_params,
        normalize_jpeg_chroma,
    )
    from echosight.format_dataset import format_dataset

    assert jpeg_chroma_mode(cv2) == "4:4:4"
    assert normalize_jpeg_chroma("4:4:4") == "444"
    assert normalize_jpeg_chroma("420") == "420"
    assert normalize_jpeg_chroma("bogus") is None

    raw_root = tmp_path / "raw"
    s420 = raw_root / "legacy_420"
    s444_meta = raw_root / "new_444_meta"
    s444_sof = raw_root / "new_444_sof"
    _make_synthetic_session(s420, n_ticks=10)
    _make_synthetic_session(s444_meta, n_ticks=10)
    _make_synthetic_session(s444_sof, n_ticks=10)

    # Legacy s420 has OpenCV default 4:2:0 JPEGs and no meta jpeg_chroma
    assert detect_jpeg_chroma(s420 / "frames" / "000000.jpg") == "4:2:0"

    # s444_meta declares jpeg_chroma="4:4:4" in meta.json
    meta = json.loads((s444_meta / "meta.json").read_text(encoding="utf-8"))
    meta["jpeg_chroma"] = "4:4:4"
    (s444_meta / "meta.json").write_text(json.dumps(meta), encoding="utf-8")

    # s444_sof has NO meta jpeg_chroma, only 4:4:4 SOF headers on disk
    p444 = jpeg_encode_params(cv2, 90)
    sample_img = np.full((120, 160, 3), (40, 80, 200), dtype=np.uint8)
    ok, enc = cv2.imencode(".jpg", sample_img, p444)
    assert ok
    (s444_sof / "frames" / "000000.jpg").write_bytes(enc.tobytes())
    assert detect_jpeg_chroma(s444_sof / "frames" / "000000.jpg") == "4:4:4"

    # Control formatter filters cleanly on 444 vs 420
    out_444 = tmp_path / "fmt_444"
    m444 = format_dataset(raw_root, out_444, jpeg_chroma="444")
    ids_444 = {json.loads(ln)["session_id"] for ln in m444.read_text(encoding="utf-8").splitlines() if ln.strip()}
    assert ids_444 == {"palworld_new_444_meta", "palworld_new_444_sof"}

    out_420 = tmp_path / "fmt_420"
    m420 = format_dataset(raw_root, out_420, jpeg_chroma="420")
    ids_420 = {json.loads(ln)["session_id"] for ln in m420.read_text(encoding="utf-8").splitlines() if ln.strip()}
    assert ids_420 == {"palworld_legacy_420"}

    # Stateful formatter also filters cleanly
    out_st = tmp_path / "fmt_st_444"
    mst = format_stateful_dataset(raw_root, out_st, pack_ticks=10, min_pack_ticks=4, jpeg_chroma="444")
    st_ids = {json.loads(ln)["session_id"] for ln in mst.read_text(encoding="utf-8").splitlines() if ln.strip()}
    assert st_ids == {"palworld_new_444_meta", "palworld_new_444_sof"}

    # Invalid filter and zero-match filter fail loudly
    with pytest.raises(ValueError):
        format_dataset(raw_root, tmp_path / "fmt_bad", jpeg_chroma="422")
    with pytest.raises(FileNotFoundError):
        format_dataset(s420, tmp_path / "fmt_none", jpeg_chroma="444")


def test_stateful_zone_a_parity_no_action_leakage_thought_protection_and_session_split(tmp_path: Path):
    """Verify byte-for-byte Zone A parity, tick t-1 action lag, thought protection, and whole-session val split."""
    from echosight.game_profiles import build_stateful_zone_a_prompt, load_game_profile

    raw_root = tmp_path / "raw"
    s1 = raw_root / "palworld_s1"
    s2 = raw_root / "palworld_s2"
    s3 = raw_root / "palworld_s3"
    for sdir in (s1, s2, s3):
        _make_synthetic_session(sdir, n_ticks=12)

    # Make s1 frames static and put a menu-toggle key (`Tab`) ONLY on tick 5 with cursor_visible=False.
    # Without tick t-1 lagging, tick 5 itself would see `Tab` and flip CUR:LOCK -> CUR:?.
    # With proper t-1 lagging, tick 5 sees tick 4's action (`None`) so tick 5 stays LOCK,
    # and tick 6 sees tick 5's `Tab` so tick 6 flips to `?`.
    static_img = np.full((1080, 1920, 3), (40, 50, 70), dtype=np.uint8)
    cv2.rectangle(static_img, (200, 200), (600, 600), (160, 120, 80), -1)
    for i in range(12):
        cv2.imwrite(str(s1 / "frames" / f"{i:06d}.jpg"), static_img)
    ticks_p = s1 / "ticks.jsonl"
    rows = [json.loads(ln) for ln in ticks_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    for i, r in enumerate(rows):
        r["cursor_visible"] = False
        if i == 5:
            r["action_token"] = "<|action_start|> 0 0 0 ; Tab ; None ; None ; None ; None ; None <|action_end|>"
        else:
            r["action_token"] = "<|action_start|> 0 0 0 ; None ; None ; None ; None ; None ; None <|action_end|>"
    ticks_p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    # Add a distilled thought on tick 3 of s1 and verify action_dropout=1.0 NEVER masks it
    distill_dir = tmp_path / "distill"
    distill_dir.mkdir(parents=True)
    ann = {
        "assistant": "<|channel>thought\nPlanning next base expansion.\n<channel|><|action_start|> 0 0 0 ; None ; None ; None ; None ; None ; None <|action_end|>",
        "meta": {
            "window_idx": 3,
            "session_dir": str(s1),
            "ui_mode": "gameplay",
            "event_type": "world_explore",
            "threat_level": "T0",
        },
    }
    (distill_dir / "train_gemma4.jsonl").write_text(json.dumps(ann) + "\n", encoding="utf-8")

    out_single = tmp_path / "fmt_s1"
    m_single = format_stateful_dataset(
        raw_dir=s1,
        out_dir=out_single,
        pack_ticks=12,
        min_pack_ticks=8,
        telemetry_dropout=0.0,
        action_dropout=1.0,
        distill_dir=distill_dir,
    )
    traj_s1 = json.loads(m_single.read_text(encoding="utf-8").strip())

    # Exact byte-for-byte Zone A parity with live AgentService canonical prompt
    expected_zone_a = build_stateful_zone_a_prompt(
        load_game_profile("palworld"), fallback_game="palworld", include_zeroshot_examples=False
    )
    assert traj_s1["system"] == expected_zone_a

    # Tick 5 must NOT see its own Tab key (remains LOCK); tick 6 sees tick 5's Tab key (becomes ?)
    turns = traj_s1["turns"]
    assert turns[5]["cur"] == "LOCK"
    assert turns[6]["cur"] == "?"

    # Distilled thought turn (tick 3) must NOT be masked even at action_dropout=1.0
    assert turns[3]["has_thought"] is True
    assert turns[3]["action_history_masked"] is False
    # Non-thought non-final turns are masked at action_dropout=1.0
    assert turns[4]["action_history_masked"] is True
    assert turns[-1]["action_history_masked"] is False

    # Whole-session stratified split across 3 Palworld sessions -> 2 train + 1 val, zero overlap
    out_split = tmp_path / "fmt_split"
    train_path = format_stateful_dataset(
        raw_dir=raw_root,
        out_dir=out_split,
        pack_ticks=12,
        min_pack_ticks=8,
        telemetry_dropout=0.25,
        action_dropout=0.35,
        val_ratio=0.34,
        seed=1337,
    )
    val_path = out_split / "val_trajectories.jsonl"
    split_meta = json.loads((out_split / "split_manifest.json").read_text(encoding="utf-8"))
    assert train_path.name == "train_trajectories.jsonl"
    assert train_path.exists() and val_path.exists()

    train_sids = {json.loads(ln)["session_id"] for ln in train_path.read_text(encoding="utf-8").splitlines() if ln.strip()}
    val_sids = {json.loads(ln)["session_id"] for ln in val_path.read_text(encoding="utf-8").splitlines() if ln.strip()}
    assert len(train_sids) == 2 and len(val_sids) == 1
    assert train_sids.isdisjoint(val_sids)
    assert split_meta["train"]["trajectories"] == 2
    assert split_meta["val"]["trajectories"] == 1
    # Held-out validation turns must have zero random action dropout
    val_traj = json.loads(val_path.read_text(encoding="utf-8").strip())
    assert all(not t["action_history_masked"] for t in val_traj["turns"])


def test_stateful_stride_jitter_bounds_and_event_protection(tmp_path: Path):
    """Verify stride_jitter mixes 200ms/400ms gaps (never >=600ms) while preserving thoughts, threat shifts, and menu edges."""
    raw_dir = tmp_path / "raw" / "palworld_jitter"
    distill_dir = tmp_path / "distill"
    distill_dir.mkdir(parents=True)
    _make_synthetic_session(raw_dir, n_ticks=24)

    # Tick 5: distilled thought (T0); Tick 13: threat escalation T4; Tick 10 is CUR:FREE menu entry in helper
    anns = [
        {
            "assistant": "<|channel>thought\nChecking inventory.\n<channel|><|action_start|> 10 0 0 ; W ; W ; W ; W ; W ; W <|action_end|>",
            "meta": {
                "window_idx": 5,
                "session_dir": str(raw_dir),
                "ui_mode": "gameplay",
                "event_type": "world_explore",
                "threat_level": "T0",
            },
        },
        {
            "assistant": "<|channel>thought\nAmbush hit!\n<channel|><|action_start|> 10 0 0 ; W ; W ; W ; W ; W ; W <|action_end|>",
            "meta": {
                "window_idx": 13,
                "session_dir": str(raw_dir),
                "ui_mode": "gameplay",
                "event_type": "combat_damage_taken",
                "threat_level": "T4",
            },
        },
    ]
    (distill_dir / "train_gemma4.jsonl").write_text(
        "\n".join(json.dumps(r) for r in anns) + "\n", encoding="utf-8"
    )

    out_dir = tmp_path / "fmt_jitter"
    manifest = format_stateful_dataset(
        raw_dir=raw_dir,
        out_dir=out_dir,
        pack_ticks=24,
        min_pack_ticks=8,
        telemetry_dropout=0.0,
        action_dropout=0.0,
        stride_jitter=1.0,  # Maximum skip rate: tests hard non-consecutive + protection guarantees
        distill_dir=distill_dir,
    )
    traj = json.loads(manifest.read_text(encoding="utf-8").strip())
    kept_idxs = [t["window_idx"] for t in traj["turns"]]

    # Must skip some ticks (stride=2) while NEVER skipping two in a row (max window_idx delta == 2)
    deltas = [b - a for a, b in zip(kept_idxs, kept_idxs[1:], strict=False)]
    assert 2 in deltas
    assert max(deltas) <= 2

    # Protected ticks MUST all survive even at stride_jitter=1.0
    assert 0 in kept_idxs   # trajectory start
    assert 5 in kept_idxs   # distilled thought
    assert 10 in kept_idxs  # CUR:FREE menu entry
    assert 11 in kept_idxs  # CUR:FREE -> LOCK menu exit
    assert 13 in kept_idxs  # T4 threat transition
