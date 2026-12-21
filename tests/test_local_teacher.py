"""Unit & regression tests for the EchoSight Local Distillation Pipeline (`local_teacher/` + `local_ingest`)."""

from __future__ import annotations

import json
import sys
import wave
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from echosight.config import ConfigStore
from echosight.local_ingest import (
    ingest_path_to_hopper,
    ingest_session_to_hopper,
    is_worker_heartbeat_fresh,
    normalize_game_slug,
    read_hopper_status,
    reset_active_batch,
)

LOCAL_TEACHER_SCRIPTS = Path(__file__).resolve().parent.parent / "local_teacher" / "scripts"
if str(LOCAL_TEACHER_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(LOCAL_TEACHER_SCRIPTS))

import _common  # noqa: E402
import audio_worker  # noqa: E402
import run_pass1_vision  # noqa: E402
import run_pass2_fusion  # noqa: E402


def _write_test_wav(path: Path, sample_rate: int = 48000, duration_s: float = 1.0, channels: int = 2) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    n_samples = int(sample_rate * duration_s)
    t = np.linspace(0.0, duration_s, n_samples, endpoint=False)
    tone = (np.sin(2.0 * np.pi * 440.0 * t) * 10000).astype(np.int16)
    data = np.stack([tone, tone], axis=1).reshape(-1) if channels == 2 else tone
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(data.tobytes())


def _setup_workspace(tmp_path: Path) -> Path:
    ws = tmp_path / "EchoSight"
    _common.ensure_workspace_dirs(ws)
    manifest = {
        "version": 1,
        "pass1_model": "muse-glimmer-1.5",
        "pass2_model": "qwen4-35b-a3b",
        "batch_size": 10,
        "stop_at": "",
        "hero_criteria": ["failure_or_recovery", "audio_visual_conflict", "dense_combat_chain"],
        "stations": [
            {"station_id": "station_01", "game": "palworld", "raw_subdir": "station_01", "enabled": True},
            {"station_id": "station_02", "game": "cyberpunk", "raw_subdir": "station_02", "enabled": True},
        ],
    }
    _common.atomic_write_json(ws / "config" / "stations_manifest.json", manifest)
    cues = {
        "global": ["hit confirm chime", "gunshot"],
        "palworld": ["pal sphere throw"],
    }
    _common.atomic_write_json(ws / "config" / "clap2_cues.json", cues)
    return ws


class FakeCED:
    def __init__(self, detections: list[audio_worker.AudioDetection]) -> None:
        self._detections = detections

    def detect(self, audio_16k_mono: np.ndarray, sample_rate: int = 16000) -> list[audio_worker.AudioDetection]:
        assert sample_rate == 16000
        assert audio_16k_mono.ndim == 1
        return list(self._detections)


class FakeCLAP2:
    def __init__(self, detections: list[audio_worker.AudioDetection]) -> None:
        self._detections = detections
        self.last_cues: list[str] = []

    def detect(self, audio: np.ndarray, sample_rate: int, cues: list[str]) -> list[audio_worker.AudioDetection]:
        self.last_cues = list(cues)
        return list(self._detections)


class FakeASR:
    def __init__(self, detections: list[audio_worker.AudioDetection]) -> None:
        self._detections = detections
        self.called = False

    def transcribe_segments(
        self, wav_path: Path, speech_windows: list[tuple[float, float]]
    ) -> list[audio_worker.AudioDetection]:
        self.called = True
        return list(self._detections)


class FakeUnslothClient:
    def __init__(self, responses: list[str], loaded_models: list[str] | None = None) -> None:
        self.responses = list(responses)
        self.loaded_models = (
            loaded_models
            if loaded_models is not None
            else ["unsloth/Muse-Glimmer-1.5-GGUF", "unsloth/Qwen4-35B-A3B-GGUF"]
        )
        self.calls: list[dict[str, Any]] = []
        self.base_url = "http://127.0.0.1:8888/v1"

    def list_models(self) -> list[str]:
        return list(self.loaded_models)

    def resolve_model_id(self, alias: str) -> str | None:
        target_exact = alias.strip().lower()
        for m in self.loaded_models:
            if m.lower() == target_exact:
                return m
        target_norm = _common.normalize_model_token(alias)
        for m in self.loaded_models:
            if target_norm and target_norm in _common.normalize_model_token(m):
                return m
        return None

    def is_model_loaded(self, model_name: str) -> bool:
        return self.resolve_model_id(model_name) is not None

    def chat_completions(self, **kwargs: Any) -> str:
        self.calls.append(kwargs)
        if not self.responses:
            raise RuntimeError("Simulated API failure")
        resp = self.responses.pop(0)
        if resp == "__RAISE__":
            raise RuntimeError("Transient API error")
        return resp


def test_pass1_forbids_qwen4_executor() -> None:
    _common.assert_pass1_model_allowed("muse-glimmer-1.5")
    with pytest.raises(ValueError, match="FORBIDDEN during Pass 1"):
        _common.assert_pass1_model_allowed("unsloth/Qwen4-35B-A3B-GGUF")


def test_audio_worker_merges_aliases_and_triggers_audioset_speech(tmp_path: Path) -> None:
    ws = _setup_workspace(tmp_path)
    st_dir = ws / "queue" / "raw" / "station_01"
    wav_path = st_dir / "palworld_001.wav"
    _write_test_wav(wav_path, sample_rate=48000, duration_s=1.0, channels=2)

    clips = _common.discover_clips(ws, station_filter="station_01", require_ext=".wav")
    assert len(clips) == 1

    # P1-2: real AudioSet slugs (gunshot_gunfire -> gunshot; male_speech_man_speaking -> triggers ASR)
    ced = FakeCED(
        [
            audio_worker.AudioDetection(3.20, 3.50, "ced", "gunshot_gunfire", 0.91),
            audio_worker.AudioDetection(6.10, 7.80, "ced", "male_speech_man_speaking", 0.88),
        ]
    )
    clap2 = FakeCLAP2(
        [
            audio_worker.AudioDetection(3.25, 3.50, "clap2", "gunshot", 0.82),
            audio_worker.AudioDetection(3.40, 3.60, "clap2", "hit_confirm_chime", 0.79),
        ]
    )
    asr = FakeASR(
        [
            audio_worker.AudioDetection(6.10, 7.85, "qwen3-asr", None, None, "Behind cover, reloading!"),
        ]
    )

    out_path = audio_worker.process_audio_clip(
        clips[0],
        ws,
        ced_backend=ced,
        clap2_backend=clap2,
        asr_backend=asr,
    )
    assert out_path.exists()
    assert asr.called is True
    rows, malformed = _common.read_jsonl(out_path)
    assert malformed == 0
    gunshot = [r for r in rows if r["sfx"] == "gunshot"][0]
    assert gunshot["src"] == ["ced", "clap2"]
    dialogue = [r for r in rows if r["dialogue"] is not None][0]
    assert dialogue["p"] is None
    assert dialogue["dialogue"] == "Behind cover, reloading!"


def test_audio_worker_skips_asr_when_no_speech(tmp_path: Path) -> None:
    ws = _setup_workspace(tmp_path)
    st_dir = ws / "queue" / "raw" / "station_01"
    _write_test_wav(st_dir / "palworld_002.wav", sample_rate=16000, duration_s=0.5, channels=1)

    clip = _common.discover_clips(ws, station_filter="station_01", require_ext=".wav")[0]
    asr = FakeASR([])
    audio_worker.process_audio_clip(
        clip,
        ws,
        ced_backend=FakeCED([audio_worker.AudioDetection(0.1, 0.4, "ced", "footsteps", 0.7)]),
        clap2_backend=FakeCLAP2([]),
        asr_backend=asr,
    )
    assert asr.called is False


def test_strict_json_schemas_require_all_properties() -> None:
    # P1-4: every property in strict schemas must be listed in `required`
    v_schema = run_pass1_vision.VISION_RESPONSE_SCHEMA["json_schema"]["schema"]
    assert set(v_schema["properties"].keys()) == set(v_schema["required"])
    v_ev = v_schema["properties"]["events"]["items"]
    assert set(v_ev["properties"].keys()) == set(v_ev["required"])

    f_schema = run_pass2_fusion.build_fusion_response_schema(strict_tags=False)["json_schema"]["schema"]
    assert set(f_schema["properties"].keys()) == set(f_schema["required"])
    f_seq = f_schema["properties"]["seq"]["items"]
    assert set(f_seq["properties"].keys()) == set(f_seq["required"])


def test_pass1_vision_sliding_window_and_receipt_gate(tmp_path: Path) -> None:
    ws = _setup_workspace(tmp_path)
    st_dir = ws / "queue" / "raw" / "station_01"
    st_dir.mkdir(parents=True, exist_ok=True)
    (st_dir / "palworld_001.mp4").write_bytes(b"fake-mp4")
    _write_test_wav(st_dir / "palworld_001.wav", sample_rate=16000, duration_s=0.5, channels=1)

    receipt_before = _common.verify_and_write_pass1_receipt(ws)
    assert receipt_before["ready_for_pass2_swap"] is False

    _common.atomic_write_jsonl(
        ws / "queue" / "pass1_audio" / "palworld_001.audio.jsonl",
        [{"clip_id": "palworld_001", "t_start": 3.2, "t_end": 3.5, "src": ["ced"], "sfx": "gunshot", "p": 0.91, "dialogue": None}],
    )

    clip = _common.discover_clips(ws, require_ext="pair")[0]
    fake_client = FakeUnslothClient(
        [
            json.dumps({"duration_s": 10.0, "events": [{"t": 1.0, "visual": "running forward", "hud": None}]}),
            json.dumps({"duration_s": 10.0, "events": [{"t": 3.2, "visual": "muzzle flash", "hud": "HP 100%"}]}),
        ]
    )

    def fake_extractor(_path: Path, _fps: float, _max_w: int) -> tuple[list[run_pass1_vision.SampledFrame], float]:
        return [
            run_pass1_vision.SampledFrame(t=1.0, jpeg_b64="ZmFrZQ=="),
            run_pass1_vision.SampledFrame(t=3.2, jpeg_b64="ZmFrZQ=="),
        ], 10.0

    # window_frames=1 forces 2 sliding-window calls
    out_path = run_pass1_vision.process_vision_clip(
        clip,
        ws,
        client=fake_client,  # type: ignore[arg-type]
        model="unsloth/Muse-Glimmer-1.5-GGUF",
        window_frames=1,
        frame_extractor=fake_extractor,
    )
    assert len(fake_client.calls) == 2
    rows, malformed = _common.read_jsonl(out_path)
    assert malformed == 0
    assert len(rows) == 2

    receipt_after = _common.verify_and_write_pass1_receipt(ws)
    assert receipt_after["ready_for_pass2_swap"] is True


def test_complete_pair_claiming_skips_orphans_and_non_retryable(tmp_path: Path) -> None:
    ws = _setup_workspace(tmp_path)
    st_dir = ws / "queue" / "raw" / "station_01"
    st_dir.mkdir(parents=True, exist_ok=True)
    # Orphan .mp4 without .wav + complete pair
    (st_dir / "orphan_001.mp4").write_bytes(b"fake")
    (st_dir / "palworld_001.mp4").write_bytes(b"fake")
    _write_test_wav(st_dir / "palworld_001.wav", sample_rate=16000, duration_s=0.5, channels=1)

    batch, clips = _common.claim_or_resume_active_batch(ws, batch_size=10, require_ext="pair")
    assert batch is not None
    assert [c.clip_id for c in clips] == ["palworld_001"]

    # P2-8: permanent errors (ValueError) are NOT retried
    attempts = {"n": 0}

    def bad_val() -> str:
        attempts["n"] += 1
        raise ValueError("permanent schema error")

    assert _common.run_with_single_retry(bad_val, workspace=ws, clip_id="c1", stage="test", retry_delay_s=0.0) is None
    assert attempts["n"] == 1


def test_pass2_model_resolution_batch_gate_sft_parity_and_dedup(tmp_path: Path) -> None:
    ws = _setup_workspace(tmp_path)
    st_dir = ws / "queue" / "raw" / "station_01"
    st_dir.mkdir(parents=True, exist_ok=True)
    (st_dir / "palworld_001.mp4").write_bytes(b"fake-mp4")
    _write_test_wav(st_dir / "palworld_001.wav", sample_rate=16000, duration_s=0.5, channels=1)
    _common.atomic_write_json(
        st_dir / "palworld_001.meta.json",
        {
            "clip_id": "palworld_001",
            "session_dir": "C:/Data/palworld_sess_01",
            "game": "Palworld",
            "tag": "combat",
            "audio_filename": "audio_stereo.wav",
            "audio_sample_rate": 96000,
        },
    )
    _common.atomic_write_jsonl(
        st_dir / "palworld_001.input.jsonl",
        [
            {
                "window_idx": 12,
                "t": 3.20,
                "t_start": 3.20,
                "t_end": 3.40,
                "abs_t_start": 13.20,
                "abs_t_end": 13.40,
                "frame_t": 13.10,
                "audio_sample_start": 1000,
                "audio_sample_end": 2000,
                "stale_dxgi": False,
                "action_token": "<|action_start|> 14 -3 0 ; LMB ; None ; None ; None ; None ; None <|action_end|>",
                "subticks": [{"t": 3.22, "dx": 14, "dy": -3, "dz": 0, "keys": ["LMB"]}],
            },
            {
                "window_idx": 13,
                "t": 3.40,
                "t_start": 3.40,
                "stale_dxgi": True,
                "action_token": "<|action_start|> 0 0 0 ; None ; None ; None ; None ; None ; None <|action_end|>",
                "subticks": [],
            },
        ],
    )
    _common.atomic_write_jsonl(
        ws / "queue" / "pass1_audio" / "palworld_001.audio.jsonl",
        [{"clip_id": "palworld_001", "t_start": 3.10, "t_end": 3.25, "src": ["ced", "clap2"], "sfx": "gunshot", "p": 0.91, "dialogue": None}],
    )
    _common.atomic_write_jsonl(
        ws / "queue" / "pass1_visual" / "palworld_001.visual.jsonl",
        [{"clip_id": "palworld_001", "game": "palworld", "duration_s": 10.0, "t": 3.20, "visual": "muzzle flash"}],
    )

    batch, _ = _common.claim_or_resume_active_batch(ws, batch_size=10, require_ext="pair")
    assert batch is not None
    _common.verify_and_write_pass1_receipt(ws)

    # P1-9: stale batch_id in pass1_done.json must fail check_pass1_gate
    p1_path = ws / "receipts" / "pass1_done.json"
    p1_data = json.loads(p1_path.read_text(encoding="utf-8"))
    p1_data["batch_id"] = "batch_stale_old"
    _common.atomic_write_json(p1_path, p1_data)
    with pytest.raises(RuntimeError, match="batch_id mismatch"):
        run_pass2_fusion.check_pass1_gate(ws)

    # Restore valid gate
    _common.verify_and_write_pass1_receipt(ws)

    target_resp = json.dumps(
        {
            "clip": "palworld_001",
            "hero": True,
            "graduate_gemini": True,
            "graduation_reasons": ["audio_visual_conflict"],
            "seq": [{"t": 3.2, "a": "combat_fire_hit", "src": "v+a+i"}],
        }
    )
    client_ok = FakeUnslothClient([target_resp], loaded_models=["unsloth/Qwen4-35B-A3B-GGUF"])
    receipt = run_pass2_fusion.run_pass2_batch(
        ws,
        client=client_ok,  # type: ignore[arg-type]
        model="qwen4-35b-a3b",  # short alias -> must resolve to full GGUF ID!
        export_gemma4=True,
    )
    assert receipt["clean"] is True
    # P0-5: POSTed exact resolved GGUF ID, not raw alias
    assert client_ok.calls[0]["model"] == "unsloth/Qwen4-35B-A3B-GGUF"
    assert receipt["pass2_model"] == "unsloth/Qwen4-35B-A3B-GGUF"

    # P0-6: SFT row matches train_gemma4.jsonl schema (4-frame image refs + audio_slice + meta)
    sft_rows, bad = _common.read_jsonl(ws / "queue" / "pass2_final" / "train_gemma4_local.jsonl")
    assert bad == 0
    assert len(sft_rows) == 1
    row = sft_rows[0]
    assert row["system"] == "You are EchoSight, an autonomous Palworld agent."
    assert len([u for u in row["user"] if u["type"] == "image"]) == 4
    assert row["user"][4]["type"] == "audio_slice"
    assert row["meta"]["session_dir"] == "C:/Data/palworld_sess_01"
    assert "<|action_start|> 14 -3 0 ; LMB" in row["assistant"]

    # P0-6: Re-running Pass 2 deduplicates SFT rows (still 1 row, not 2!)
    client_rerun = FakeUnslothClient([target_resp], loaded_models=["unsloth/Qwen4-35B-A3B-GGUF"])
    run_pass2_fusion.run_pass2_batch(
        ws,
        client=client_rerun,  # type: ignore[arg-type]
        model="qwen4-35b-a3b",
        export_gemma4=True,
        skip_gate=True,
    )
    sft_rows2, _ = _common.read_jsonl(ws / "queue" / "pass2_final" / "train_gemma4_local.jsonl")
    assert len(sft_rows2) == 1

    # P2-7: Graduation file uses workspace-relative path, not container-only absolute path
    grad_rows, _ = _common.read_jsonl(ws / "queue" / "pass2_final" / "gemini_graduation.jsonl")
    assert grad_rows[0]["rel_mp4_path"] == "queue/raw/station_01/palworld_001.mp4"
    assert grad_rows[0]["session_dir"] == "C:/Data/palworld_sess_01"


def test_pass2_rejects_mismatched_clip_id_and_http_guard() -> None:
    # P2-8: clip ID mismatch raises ValueError
    with pytest.raises(ValueError, match="clip ID mismatch"):
        run_pass2_fusion.parse_and_validate_fusion_output(
            '{"clip":"wrong_id","hero":false,"seq":[]}',
            expected_clip_id="palworld_001",
        )

    # P2-12: refuse sending bearer key over plaintext non-loopback http://
    with pytest.raises(ValueError, match="non-loopback"):
        _common.UnslothOpenAIClient(base_url="http://192.168.1.50:8888/v1", api_key="sk-unsloth-secret")


def test_ingest_safety_log_cb_privacy_redaction_and_aliases(tmp_path: Path) -> None:
    hopper_root = _setup_workspace(tmp_path)
    sessions_parent = tmp_path / "nightly_logs"

    # 1. Cyberpunk 2077 session with an alt-tabbed private window tick (P0-3 + P1-7)
    cp_sess = sessions_parent / "20261220_cp_01"
    (cp_sess / "frames").mkdir(parents=True)
    _common.atomic_write_json(
        cp_sess / "meta.json",
        {"game": "Cyberpunk 2077", "game_slug": "cyberpunk2077", "video_hz": 5, "audio_filename": "audio_stereo.wav"},
    )
    _write_test_wav(cp_sess / "audio_stereo.wav", sample_rate=16000, duration_s=1.0, channels=2)
    img = np.zeros((64, 64, 3), dtype=np.uint8)
    for i in range(3):
        cv2.imwrite(str(cp_sess / "frames" / f"{i:06d}.jpg"), img)
    _common.atomic_write_jsonl(
        cp_sess / "ticks.jsonl",
        [
            {
                "window_idx": 0,
                "t_start": 10.0,
                "t_end": 10.2,
                "frame_rel": "frames/000000.jpg",
                "fg_window": {"exe": "Cyberpunk2077.exe", "title": "Cyberpunk 2077"},
                "audio_sample_start": 0,
                "audio_sample_end": 3200,
                "action_token": "<|action_start|> 10 0 0 ; W ; None ; None ; None ; None ; None <|action_end|>",
                "subticks": [{"t": 10.0, "dx": 10, "dy": 0, "dz": 0, "keys": ["W"]}],
            },
            {
                "window_idx": 1,
                "t_start": 10.2,
                "t_end": 10.4,
                "frame_rel": "frames/000001.jpg",
                "fg_window": {"exe": "1password.exe", "title": "1Password - Vault"},
                "audio_sample_start": 3200,
                "audio_sample_end": 6400,
                "action_token": "<|action_start|> 0 0 0 ; LMB ; None ; None ; None ; None ; None <|action_end|>",
                "subticks": [{"t": 10.2, "dx": 0, "dy": 0, "dz": 0, "keys": ["LMB"]}],
            },
        ],
    )

    # 2. Protected online title session with log_cb passed (P0-2 regression!)
    rust_sess = sessions_parent / "20261220_rust_01"
    rust_sess.mkdir(parents=True)
    _common.atomic_write_json(rust_sess / "meta.json", {"game": "Rust", "game_slug": "rust", "video_hz": 5})
    _common.atomic_write_jsonl(rust_sess / "ticks.jsonl", [])

    logs: list[str] = []
    summary = ingest_path_to_hopper(
        sessions_parent,
        local_teacher_root=hopper_root,
        chunk_seconds=15.0,
        log_cb=logs.append,
    )
    assert summary.sessions_skipped_unsafe == 1
    assert any("SAFETY BLOCK" in line for line in logs)
    assert summary.clips_written == 1

    # P1-7: cyberpunk2077 routed to station_02!
    assert normalize_game_slug("cyberpunk2077") == "cyberpunk"
    st2 = hopper_root / "queue" / "raw" / "station_02"
    cid = summary.clip_ids[0]
    assert (st2 / f"{cid}.mp4").exists()
    assert (st2 / f"{cid}.wav").exists()
    assert (st2 / f"{cid}.meta.json").exists()

    # P0-3: alt-tabbed 1Password tick is redacted & stale_dxgi=True
    inp_rows, _ = _common.read_jsonl(st2 / f"{cid}.input.jsonl")
    assert inp_rows[0]["redacted"] is False
    assert inp_rows[1]["redacted"] is True
    assert inp_rows[1]["stale_dxgi"] is True
    assert inp_rows[1]["action_token"] is None

    # P2-4 & P2-5: read_hopper_status counts complete pairs & heartbeat blocks non-forced unlock
    st = read_hopper_status(hopper_root)
    assert st["pending_clips"] == 1
    _common.touch_worker_heartbeat(hopper_root, "pass1_vision")
    with pytest.raises(RuntimeError, match="heartbeat"):
        reset_active_batch(hopper_root, force=False)
    _common.clear_worker_heartbeat(hopper_root)


def test_config_batch_size_clamping_and_stop_clock_bounds(tmp_path: Path) -> None:
    # P2-2: corrupt local_hopper_batch_size is clamped cleanly
    cfg_path = tmp_path / "settings.json"
    cfg_path.write_text(json.dumps({"local_hopper_batch_size": "not-an-int"}), encoding="utf-8")
    loaded = ConfigStore(cfg_path).load()
    assert loaded.local_hopper_batch_size == 10

    # P2-10: batch_size=0 in manifest is preserved (0 = all)
    ws = _setup_workspace(tmp_path)
    m = _common.load_manifest(ws)
    m["batch_size"] = 0
    _common.atomic_write_json(ws / "config" / "stations_manifest.json", m)
    bs, _ = _common.get_manifest_batch_defaults(ws)
    assert bs == 0

    # P2-2: StopClock rejects out-of-range HH:MM
    with pytest.raises(ValueError, match="00-23"):
        _common.StopClock(stop_at="25:99")
    assert _common.StopClock(stop_at="06:30").check()[0] is False


def test_p0_custom_blocklist_enforced_during_hopper_ingest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P0-1: online_safety_custom_blocklist & online_safety_ignored_entries are respected during ingest."""
    hopper_root = _setup_workspace(tmp_path)
    cfg_path = tmp_path / "hub_settings.json"
    store = ConfigStore(cfg_path)
    settings = store.load()
    settings.online_safety_custom_blocklist = ["MySecretOnlineGame"]
    store.save(settings)

    import echosight.local_ingest as li_mod

    monkeypatch.setattr(li_mod, "ConfigStore", lambda: ConfigStore(cfg_path))

    sess = tmp_path / "my_secret_sess"
    sess.mkdir(parents=True)
    _common.atomic_write_json(
        sess / "meta.json",
        {"game": "MySecretOnlineGame", "game_slug": "mysecretonlinegame", "video_hz": 5},
    )
    _common.atomic_write_jsonl(sess / "ticks.jsonl", [])

    logs: list[str] = []
    summary = ingest_session_to_hopper(sess, local_teacher_root=hopper_root, log_cb=logs.append)
    assert summary.sessions_skipped_unsafe == 1
    assert summary.clips_written == 0
    assert any("SAFETY BLOCK" in ln for ln in logs)


def test_p1_stage_scoped_heartbeats_do_not_erase_sibling(tmp_path: Path) -> None:
    """P1-2: Clearing pass1_audio heartbeat leaves pass1_visual heartbeat intact."""
    ws = _setup_workspace(tmp_path)
    _common.touch_worker_heartbeat(ws, "pass1_audio", batch_id="b1")
    _common.touch_worker_heartbeat(ws, "pass1_visual", batch_id="b1")

    _common.clear_worker_heartbeat(ws, "pass1_audio")
    fresh, hb = is_worker_heartbeat_fresh(ws)
    assert fresh is True
    assert hb is not None
    assert hb["stage"] == "pass1_visual"

    _common.clear_worker_heartbeat(ws, "pass1_visual")
    fresh2, _ = is_worker_heartbeat_fresh(ws)
    assert fresh2 is False


def test_p1_http400_fallback_preserves_enable_thinking_false() -> None:
    """P1-3: First HTTP 400 fallback relaxes json_schema while preserving enable_thinking=False."""

    class FallbackClient:
        def __init__(self) -> None:
            self.calls: list[dict[str, Any]] = []

        def chat_completions(self, **kwargs: Any) -> str:
            self.calls.append(kwargs)
            if len(self.calls) == 1:
                raise _common.NonRetryableAPIError("json_schema unsupported", status_code=400)
            return '{"ok": true}'

    c1 = FallbackClient()
    run_pass1_vision._call_vision_with_fallback(c1, model="m", messages=[], max_tokens=512)  # type: ignore[arg-type]
    assert len(c1.calls) == 2
    assert c1.calls[1]["response_format"] == {"type": "json_object"}
    assert c1.calls[1]["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}}

    c2 = FallbackClient()
    run_pass2_fusion._call_fusion_with_fallback(
        c2, model="m", messages=[], max_tokens=512, strict_tags=False  # type: ignore[arg-type]
    )
    assert len(c2.calls) == 2
    assert c2.calls[1]["response_format"] == {"type": "json_object"}
    assert c2.calls[1]["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}}


def test_p1_resolve_model_id_raises_on_auth_or_network_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """P1-4: resolve_model_id propagates 401/network failures instead of returning None."""
    client = _common.UnslothOpenAIClient(base_url="http://127.0.0.1:8888/v1", api_key="sk-test")

    def _fail_auth() -> list[str]:
        raise _common.NonRetryableAPIError("HTTP 401 Unauthorized", status_code=401)

    monkeypatch.setattr(client, "list_models", _fail_auth)
    with pytest.raises(_common.NonRetryableAPIError):
        client.resolve_model_id("unsloth/Muse-Glimmer-1.5-30B-GGUF")


def test_p1_vision_overlapping_stride_and_measured_duration(tmp_path: Path) -> None:
    """P1-5: Default overlapping stride deduplicates by window center and clamps duration_s to measured clip."""
    ws = _setup_workspace(tmp_path)
    st_dir = ws / "queue" / "raw" / "station_01"
    st_dir.mkdir(parents=True, exist_ok=True)
    (st_dir / "palworld_ov.mp4").write_bytes(b"fake")
    _write_test_wav(st_dir / "palworld_ov.wav", sample_rate=16000, duration_s=0.5, channels=1)
    clip = _common.discover_clips(ws, require_ext="pair")[0]

    # 6 frames with window_frames=4 -> default stride=3 -> windows [0..3] (center 1.5s) and [3..5] (center 4.0s)
    # Overlap at t=3.0: dist to 1.5 is 1.5, dist to 4.0 is 1.0 -> second window wins!
    fake_client = FakeUnslothClient(
        [
            json.dumps(
                {
                    "duration_s": 999.0,  # hallucinated LLM duration must be ignored!
                    "events": [
                        {"t": 0.0, "visual": "w1_t0", "hud": None},
                        {"t": 3.0, "visual": "w1_edge_t3", "hud": None},
                    ],
                }
            ),
            json.dumps(
                {
                    "duration_s": 888.0,
                    "events": [
                        {"t": 3.0, "visual": "w2_centered_t3", "hud": None},
                        {"t": 5.0, "visual": "w2_t5", "hud": None},
                    ],
                }
            ),
        ]
    )

    def _extract(_p: Path, _fps: float, _mw: int) -> tuple[list[run_pass1_vision.SampledFrame], float]:
        return [run_pass1_vision.SampledFrame(t=float(i), jpeg_b64="ZmFrZQ==") for i in range(6)], 6.0

    out = run_pass1_vision.process_vision_clip(
        clip,
        ws,
        client=fake_client,  # type: ignore[arg-type]
        model="unsloth/Muse-Glimmer-1.5-GGUF",
        window_frames=4,
        frame_extractor=_extract,
    )
    assert len(fake_client.calls) == 2
    rows, _ = _common.read_jsonl(out)
    by_t = {r["t"]: r for r in rows}
    assert by_t[3.0]["visual"] == "w2_centered_t3"
    assert all(r["duration_s"] == 6.0 for r in rows)


def test_p1_graduation_respects_explicit_false_and_20pct_cap(tmp_path: Path) -> None:
    """P1-6: Explicit graduate_gemini=false is honored and max_graduation_ratio caps batch output."""
    parsed = run_pass2_fusion.parse_and_validate_fusion_output(
        json.dumps(
            {
                "clip": "c0",
                "hero": True,
                "graduate_gemini": False,
                "graduation_reasons": ["dense_combat_chain"],
                "seq": [{"t": 1.0, "a": "combat_engage", "src": "v+i", "ui_mode": "gameplay", "thought": "Engaging."}],
            }
        ),
        expected_clip_id="c0",
    )
    assert parsed["_graduate_gemini"] is False
    assert parsed["_graduation_reasons"] == []

    # 10-clip batch where all 10 request graduation -> 20% cap keeps top 2 only
    ws = _setup_workspace(tmp_path)
    st_dir = ws / "queue" / "raw" / "station_01"
    st_dir.mkdir(parents=True, exist_ok=True)
    responses: list[str] = []
    for i in range(10):
        cid = f"palworld_{i:03d}"
        (st_dir / f"{cid}.mp4").write_bytes(b"fake")
        _write_test_wav(st_dir / f"{cid}.wav", sample_rate=16000, duration_s=0.5, channels=1)
        _common.atomic_write_jsonl(
            ws / "queue" / "pass1_audio" / f"{cid}.audio.jsonl",
            [{"clip_id": cid, "t_start": 1.0, "t_end": 1.5, "src": ["ced"], "sfx": "gunshot", "p": 0.9, "dialogue": None}],
        )
        _common.atomic_write_jsonl(
            ws / "queue" / "pass1_visual" / f"{cid}.visual.jsonl",
            [{"clip_id": cid, "game": "palworld", "duration_s": 5.0, "t": 1.0, "visual": "combat"}],
        )
        reasons = ["audio_visual_conflict", "failure_or_recovery"] if i < 2 else ["dense_combat_chain"]
        responses.append(
            json.dumps(
                {
                    "clip": cid,
                    "hero": True,
                    "graduate_gemini": True,
                    "graduation_reasons": reasons,
                    "seq": [
                        {
                            "t": 1.0,
                            "a": "combat_engage",
                            "src": "v+a",
                            "ui_mode": "gameplay",
                            "thought": "Enemy ahead, returning fire.",
                        }
                    ],
                }
            )
        )

    client = FakeUnslothClient(responses, loaded_models=["unsloth/Qwen4-35B-A3B-GGUF"])
    receipt = run_pass2_fusion.run_pass2_batch(
        ws,
        client=client,  # type: ignore[arg-type]
        model="unsloth/Qwen4-35B-A3B-GGUF",
        skip_gate=True,
        max_graduation_ratio=0.20,
    )
    assert receipt["gemini_graduated_count"] == 2
    grad_rows, _ = _common.read_jsonl(ws / "queue" / "pass2_final" / "gemini_graduation.jsonl")
    assert {r["clip_id"] for r in grad_rows} == {"palworld_000", "palworld_001"}


def test_p1_sft_full_schema_parity_and_dry_run_no_mutation(tmp_path: Path) -> None:
    """P1-7 & P2-2: Full SFT parity (ui_mode, thought, audio_segments, collision-free dedup) + dry-run read-only."""
    ws = _setup_workspace(tmp_path)
    st_dir = ws / "queue" / "raw" / "station_01"
    st_dir.mkdir(parents=True, exist_ok=True)
    (st_dir / "orphan_only.mp4").write_bytes(b"fake")
    batch, clips = _common.claim_or_resume_active_batch(ws, batch_size=5, require_ext="pair", dry_run=True)
    assert batch is None and clips == []
    assert not (ws / "receipts" / "errors.jsonl").exists()
    assert not (ws / "receipts" / "active_batch.json").exists()

    # SFT parity check: two distinct events on the same window_idx must not collide
    (st_dir / "palworld_sft.mp4").write_bytes(b"fake")
    _write_test_wav(st_dir / "palworld_sft.wav", sample_rate=16000, duration_s=0.5, channels=1)
    _common.atomic_write_json(
        st_dir / "palworld_sft.meta.json",
        {
            "clip_id": "palworld_sft",
            "session_dir": "C:/Data/sess_sft",
            "game": "Palworld",
            "tag": "building",
            "audio_filename": "audio_stereo.wav",
            "audio_sample_rate": 48000,
            "audio_segments": [
                {"file": "audio_stereo.wav", "start_frame": 0, "end_frame": 1000, "num_frames": 1000},
                {"file": "audio_stereo_part02.wav", "start_frame": 1000, "end_frame": 3000, "num_frames": 2000},
            ],
        },
    )
    _common.atomic_write_jsonl(
        st_dir / "palworld_sft.input.jsonl",
        [
            {
                "window_idx": 5,
                "t": 1.0,
                "t_start": 1.0,
                "t_end": 1.2,
                "abs_t_start": 11.0,
                "abs_t_end": 11.2,
                "frame_rel": "frames/000005.jpg",
                "audio_sample_start": 1200,
                "audio_sample_end": 1800,
                "stale_dxgi": False,
                "action_token": "<|action_start|> 0 0 0 ; B ; None ; None ; None ; None ; None <|action_end|>",
            }
        ],
    )
    clip = _common.discover_clips(ws, require_ext="pair")[0]
    parsed = run_pass2_fusion.parse_and_validate_fusion_output(
        json.dumps(
            {
                "clip": "palworld_sft",
                "hero": False,
                "graduate_gemini": False,
                "graduation_reasons": [],
                "seq": [
                    {
                        "t": 1.0,
                        "a": "world_build",
                        "src": "v+i",
                        "ui_mode": "build_mode",
                        "thought": "Build menu is open; I will place the foundation.",
                    },
                    {
                        "t": 1.0,
                        "a": "world_interact",
                        "src": "v+i",
                        "ui_mode": "build_mode",
                        "thought": "Confirming placement now.",
                    },
                ],
            }
        ),
        expected_clip_id="palworld_sft",
    )
    rows = run_pass2_fusion.export_gemma4_sft_rows([parsed], {"palworld_sft": clip})
    assert len(rows) == 2
    assert rows[0]["meta"]["ui_mode"] == "build_mode"
    assert "place the foundation" in rows[0]["assistant"]
    assert rows[0]["user"][3]["path"] == "frames/000005.jpg"
    audio_ref = rows[0]["user"][4]
    assert audio_ref["path"] == "audio_stereo_part02.wav"
    assert audio_ref["segment_sample_start"] == 200
    assert len(run_pass2_fusion._deduplicate_sft_rows([], rows)) == 2


def test_p1_ingest_cleans_up_orphans_on_mux_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P1-9: Failing MP4 mux cleans up staged .wav and .input.jsonl so queue/raw has no orphans."""
    hopper_root = _setup_workspace(tmp_path)
    sess = tmp_path / "pal_sess"
    (sess / "frames").mkdir(parents=True)
    _common.atomic_write_json(
        sess / "meta.json",
        {"game": "Palworld", "game_slug": "palworld", "video_hz": 5, "audio_filename": "audio_stereo.wav"},
    )
    _write_test_wav(sess / "audio_stereo.wav", sample_rate=16000, duration_s=1.0, channels=2)
    cv2.imwrite(str(sess / "frames" / "000000.jpg"), np.zeros((32, 32, 3), dtype=np.uint8))
    _common.atomic_write_jsonl(
        sess / "ticks.jsonl",
        [
            {
                "window_idx": 0,
                "t_start": 0.0,
                "t_end": 0.2,
                "frame_rel": "frames/000000.jpg",
                "fg_window": {"exe": "Palworld.exe", "title": "Palworld"},
                "audio_sample_start": 0,
                "audio_sample_end": 3200,
                "action_token": "<|action_start|> 5 0 0 ; W ; None ; None ; None ; None ; None <|action_end|>",
                "subticks": [{"t": 0.0, "dx": 5, "dy": 0, "dz": 0, "keys": ["W"]}],
            }
        ],
    )

    import echosight.local_ingest as li_mod

    monkeypatch.setattr(li_mod, "_mux_frames_to_mp4", lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("mux boom")))
    with pytest.raises(RuntimeError, match="mux boom"):
        ingest_session_to_hopper(sess, local_teacher_root=hopper_root)

    st1 = hopper_root / "queue" / "raw" / "station_01"
    assert list(st1.iterdir()) == []


def test_format_dataset_merges_hopper_train_gemma4_local_with_session_isolation(tmp_path: Path) -> None:
    """format_dataset indexes Hopper pass2_final/train_gemma4_local.jsonl per session_dir without cross-contamination."""
    from echosight.format_dataset import format_dataset, index_distill_outputs

    raw_root = tmp_path / "raw"
    s1 = raw_root / "Palworld" / "combat" / "2026-12-20_01"
    s2 = raw_root / "Palworld" / "building" / "2026-12-20_02"
    for sess, tag, tok in (
        (s1, "combat", "<|action_start|> 10 0 0 ; LMB ; None ; None ; None ; None ; None <|action_end|>"),
        (s2, "building", "<|action_start|> 0 0 0 ; B ; None ; None ; None ; None ; None <|action_end|>"),
    ):
        (sess / "frames").mkdir(parents=True)
        _common.atomic_write_json(
            sess / "meta.json",
            {"game": "Palworld", "tag": tag, "video_hz": 5, "audio_filename": "audio_stereo.wav"},
        )
        _write_test_wav(sess / "audio_stereo.wav", sample_rate=16000, duration_s=1.0, channels=2)
        cv2.imwrite(str(sess / "frames" / "000000.jpg"), np.zeros((32, 32, 3), dtype=np.uint8))
        _common.atomic_write_jsonl(
            sess / "ticks.jsonl",
            [
                {
                    "window_idx": 0,
                    "t_start": 0.0,
                    "t_end": 0.2,
                    "frame_t": 0.0,
                    "frame_rel": "frames/000000.jpg",
                    "audio_sample_start": 0,
                    "audio_sample_end": 3200,
                    "stale_dxgi": False,
                    "action_token": tok,
                }
            ],
        )

    pass2_dir = tmp_path / "EchoSight" / "queue" / "pass2_final"
    pass2_dir.mkdir(parents=True)
    _common.atomic_write_jsonl(
        pass2_dir / "train_gemma4_local.jsonl",
        [
            {
                "assistant": "<|channel>thought\nEnemy ahead, firing now.\n<channel|><|action_start|> 10 0 0 ; LMB ; None ; None ; None ; None ; None <|action_end|>",
                "meta": {
                    "window_idx": 0,
                    "session_dir": str(s1.resolve()),
                    "ui_mode": "gameplay",
                    "event_type": "combat_engage",
                    "event_category": "combat",
                    "audio_cue": True,
                    "needs_thought": True,
                    "teacher_model": "unsloth/Qwen4-35B-A3B-GGUF",
                    "chunk_id": "palworld_s1_c000",
                },
            },
            {
                "assistant": "<|channel>thought\nOpening build menu for foundation.\n<channel|><|action_start|> 0 0 0 ; B ; None ; None ; None ; None ; None <|action_end|>",
                "meta": {
                    "window_idx": 0,
                    "session_dir": str(s2.resolve()),
                    "ui_mode": "build_mode",
                    "event_type": "world_build",
                    "event_category": "world",
                    "audio_cue": False,
                    "needs_thought": True,
                    "teacher_model": "unsloth/Qwen4-35B-A3B-GGUF",
                    "chunk_id": "palworld_s2_c000",
                },
            },
        ],
    )

    by_exact, _ = index_distill_outputs(pass2_dir)
    assert s1.resolve() in by_exact and s2.resolve() in by_exact

    out_dir = tmp_path / "formatted"
    manifest = format_dataset(raw_dir=raw_root, out_dir=out_dir, distill_dir=pass2_dir, distill_only=True)
    rows, bad = _common.read_jsonl(manifest)
    assert bad == 0
    assert len(rows) == 2
    by_tag = {r["tag"]: r for r in rows}
    assert by_tag["combat"]["event_type"] == "combat_engage"
    assert "Enemy ahead" in by_tag["combat"]["thought"]
    assert by_tag["building"]["event_type"] == "world_build"
    assert by_tag["building"]["ui_mode"] == "build_mode"
    assert "Opening build menu" in by_tag["building"]["thought"]
