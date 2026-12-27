"""Tests for teacher-only Think-Aloud Mic narration transcription, routing, and student isolation."""

from __future__ import annotations

import json
import sys
import wave
from pathlib import Path

import cv2
import numpy as np

from echosight.config import ConfigStore, HubSettings
from echosight.distillation import (
    _build_local_chat_payload,
    build_batch_request_line,
    build_chunk_prompt,
    build_teacher_system_instruction,
)
from echosight.format_dataset import format_session
from echosight.mic_transcribe import (
    MIC_PTT_EVENTS_FILENAME,
    MIC_TRANSCRIPT_FILENAME,
    MIC_WAV_FILENAME,
    format_narration_prompt_block,
    select_narration_for_span,
    transcribe_session_mic,
)
from echosight.wav_utils import discover_wav_segments

LOCAL_TEACHER_SCRIPTS = Path(__file__).resolve().parent.parent / "local_teacher" / "scripts"
if str(LOCAL_TEACHER_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(LOCAL_TEACHER_SCRIPTS))


def _write_wav(path: Path, samples: np.ndarray, *, sr: int = 16000, channels: int = 1) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(samples.astype(np.int16).tobytes())


def test_transcribe_session_mic_slices_ptt_and_caches(tmp_path: Path) -> None:
    sr = 16000
    # 4 seconds total: [0..1s] silence, [1..2s] speech tone, [2..3s] silence, [3..4s] all zeros PTT
    pcm = np.zeros(sr * 4, dtype=np.int16)
    pcm[sr : sr * 2] = 6000
    _write_wav(tmp_path / MIC_WAV_FILENAME, pcm, sr=sr, channels=1)

    events = [
        {
            "utterance_id": 1,
            "ptt_down_t": 1.0,
            "ptt_up_t": 2.0,
            "audio_start_sample": sr,
            "audio_end_sample": sr * 2,
            "anchor_window_idx": 5,
        },
        {
            "utterance_id": 2,
            "ptt_down_t": 3.0,
            "ptt_up_t": 3.8,
            "audio_start_sample": sr * 3,
            "audio_end_sample": int(sr * 3.8),
            "anchor_window_idx": 15,
        },
    ]
    (tmp_path / MIC_PTT_EVENTS_FILENAME).write_text(
        "\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8"
    )

    calls: list[int] = []

    def fake_asr(audio_f32: np.ndarray, sample_rate: int) -> str:
        assert sample_rate == sr
        calls.append(len(audio_f32))
        return "flanking left behind the crate"

    records = transcribe_session_mic(tmp_path, transcribe_fn=fake_asr)
    assert len(records) == 1  # Utterance 2 was exact zeros -> skipped
    assert calls == [sr]
    assert records[0]["text"] == "flanking left behind the crate"
    assert records[0]["t_start"] == 1.0
    assert records[0]["t_end"] == 2.0
    assert (tmp_path / MIC_TRANSCRIPT_FILENAME).is_file()

    # Second call uses cache and never invokes ASR again
    cached = transcribe_session_mic(
        tmp_path,
        transcribe_fn=lambda _a, _sr: (_ for _ in ()).throw(AssertionError("should use cache")),
    )
    assert len(cached) == 1
    assert cached[0]["text"] == "flanking left behind the crate"


def test_select_narration_for_span_handles_chunk_overlap() -> None:
    transcripts = [
        {"utterance_id": 1, "t_start": 58.5, "t_end": 62.0, "anchor_window_idx": 292, "text": "reloading before peek"},
        {"utterance_id": 2, "t_start": 125.0, "t_end": 127.0, "anchor_window_idx": 625, "text": "far away"},
    ]
    c0 = select_narration_for_span(transcripts, span_t_start=0.0, span_t_end=60.0, pad_before_s=1.5, pad_after_s=3.0)
    c1 = select_narration_for_span(transcripts, span_t_start=60.0, span_t_end=120.0, pad_before_s=1.5, pad_after_s=3.0)
    assert len(c0) == 1 and c0[0]["t_start"] == 58.5 and c0[0]["t_end"] == 60.0
    assert len(c1) == 1 and c1[0]["t_start"] == 0.0 and c1[0]["t_end"] == 2.0


def test_gemini_and_local_prompts_include_narration_guardrails(tmp_path: Path) -> None:
    sys_no = build_teacher_system_instruction("Palworld", "combat", has_mic_narration=False)
    sys_yes = build_teacher_system_instruction("Palworld", "combat", has_mic_narration=True)
    assert "think-aloud narration" not in sys_no.lower()
    assert "NOT in-game audio" in sys_yes
    assert "NEVER set `audio_cue: true`" in sys_yes

    chunk_info = {
        "chunk_id": "chunk_000",
        "game": "Palworld",
        "tag": "combat",
        "video_hz": 5,
        "duration_s": 10.0,
        "num_windows": 50,
        "window_start": 0,
        "window_end": 49,
        "stale_count": 0,
        "event_summary": "00:01.0..00:02.0 (w=5..10): W+LMB",
        "targets": [{"window_idx": 5, "local_t": 1.0, "local_ts": "00:01.0", "is_idle": False}],
        "mic_narration": [{"utterance_id": 1, "t_start": 0.8, "t_end": 2.2, "text": "pushing with shotgun"}],
    }
    manifest = {"game": "Palworld", "tag": "combat", "video_hz": 5}

    prompt = build_chunk_prompt(chunk_info, manifest)
    assert "pushing with shotgun" in prompt
    assert "NOT in-game audio" in prompt

    req = build_batch_request_line(chunk_info=chunk_info, manifest=manifest, file_uri="files/abc")
    assert "NOT in-game audio" in req["request"]["systemInstruction"]["parts"][0]["text"]
    assert "pushing with shotgun" in req["request"]["contents"][0]["parts"][1]["text"]

    local_payload = _build_local_chat_payload(
        chunk_info=chunk_info,
        manifest=manifest,
        targets=chunk_info["targets"],
        model="gemma-4-12b-unified",
        session_dir=tmp_path,
        tick_by_window={},
        include_images=False,
    )
    assert "NOT in-game audio" in local_payload["messages"][0]["content"]
    user_content = local_payload["messages"][1]["content"]
    user_text = user_content if isinstance(user_content, str) else " ".join(p.get("text", "") for p in user_content)
    assert "pushing with shotgun" in user_text


def test_local_teacher_discovers_narration_and_fuses_with_guardrail(tmp_path: Path) -> None:
    import _common
    import run_pass2_fusion

    cfg_dir = tmp_path / "config"
    cfg_dir.mkdir(parents=True)
    (cfg_dir / "stations_manifest.json").write_text(
        json.dumps(
            {
                "version": 1,
                "stations": [{"station_id": "station_01", "game": "palworld", "raw_subdir": "station_01", "enabled": True}],
            }
        ),
        encoding="utf-8",
    )
    raw_dir = tmp_path / "queue" / "raw" / "station_01"
    raw_dir.mkdir(parents=True)
    (raw_dir / "palworld_s1_c000.mp4").write_bytes(b"mp4")
    (raw_dir / "palworld_s1_c000.wav").write_bytes(b"wav")
    (raw_dir / "palworld_s1_c000.input.jsonl").write_text('{"t":1.0,"keys":["W"]}\n', encoding="utf-8")
    (raw_dir / "palworld_s1_c000.narration.jsonl").write_text(
        '{"utterance_id":1,"t_start":0.8,"t_end":2.0,"text":"kiting back to heal"}\n',
        encoding="utf-8",
    )

    clips = _common.discover_clips(tmp_path, require_ext="pair")
    assert len(clips) == 1
    clip = clips[0]
    assert clip.narration_jsonl_path == raw_dir / "palworld_s1_c000.narration.jsonl"

    payload = run_pass2_fusion.build_unified_merge_payload(
        clip,
        visual_records=[{"t": 1.0, "visual": "enemy lunges", "duration_s": 5.0}],
        audio_records=[],
        input_records=[{"t": 1.0, "keys": ["S"]}],
        narration_records=[{"t_start": 0.8, "t_end": 2.0, "text": "kiting back to heal"}],
    )
    assert payload["mic_narration"] == [{"t_start": 0.8, "t_end": 2.0, "text": "kiting back to heal"}]

    sys_prompt = run_pass2_fusion._build_fusion_system_prompt(strict_tags=False, has_mic_narration=True)
    assert "NEVER add `a` to `src` because of `mic_narration`" in sys_prompt


def test_student_format_dataset_strictly_excludes_mic_audio_and_transcripts(tmp_path: Path) -> None:
    session_dir = tmp_path / "raw" / "palworld_test"
    frames_dir = session_dir / "frames"
    frames_dir.mkdir(parents=True)

    img = np.zeros((180, 320, 3), dtype=np.uint8)
    cv2.imwrite(str(frames_dir / "000000.jpg"), img)

    # Game audio is pure silence (0); mic audio is a loud constant signal (12000)
    game_sr = 48000
    _write_wav(session_dir / "audio_stereo.wav", np.zeros((game_sr, 2), dtype=np.int16), sr=game_sr, channels=2)
    _write_wav(session_dir / MIC_WAV_FILENAME, np.full(16000, 12000, dtype=np.int16), sr=16000, channels=1)
    (session_dir / MIC_PTT_EVENTS_FILENAME).write_text(
        json.dumps({"utterance_id": 1, "ptt_down_t": 0.0, "ptt_up_t": 0.5, "audio_start_sample": 0, "audio_end_sample": 8000})
        + "\n",
        encoding="utf-8",
    )
    (session_dir / MIC_TRANSCRIPT_FILENAME).write_text(
        json.dumps({"utterance_id": 1, "t_start": 0.0, "t_end": 0.5, "text": "secret human narration"}) + "\n",
        encoding="utf-8",
    )

    meta = {
        "game": "Palworld",
        "game_slug": "palworld",
        "tag": "combat",
        "audio_filename": "audio_stereo.wav",
        "audio_sample_rate": game_sr,
        "mic_thinkaloud_enabled": True,
        "mic_filename": MIC_WAV_FILENAME,
    }
    (session_dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    tick = {
        "window_idx": 0,
        "t_start": 0.0,
        "t_end": 0.2,
        "frame_t": 0.0,
        "frame_rel": "frames/000000.jpg",
        "audio_sample_start": 0,
        "audio_sample_end": int(game_sr * 0.2),
        "action_token": "<|action_start|> 0 0 0 ; W ; W ; W ; W ; W ; W <|action_end|>",
        "mic_ptt_active": True,
    }
    (session_dir / "ticks.jsonl").write_text(json.dumps(tick) + "\n", encoding="utf-8")

    # Even if meta.json were corrupted to point audio_filename at mic_thinkaloud.wav, wav_utils blocks it
    assert discover_wav_segments(session_dir, {"audio_filename": MIC_WAV_FILENAME})[0][1].name == "audio_stereo.wav"

    out_root = tmp_path / "formatted"
    records = format_session(session_dir, out_root, target_width=320, target_height=180)
    assert len(records) == 1
    rec = records[0]
    assert "mic_ptt_active" not in rec
    assert "mic_narration" not in rec
    assert "secret human narration" not in json.dumps(rec)

    # Verify formatted student WAV is exact zeros (from audio_stereo.wav), NOT the loud mic_thinkaloud.wav
    student_wav = out_root / rec["audio"]
    with wave.open(str(student_wav), "rb") as wf:
        pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
    assert not np.any(pcm)


def test_config_store_persists_and_coerces_mic_narration_flag(tmp_path: Path) -> None:
    store = ConfigStore(tmp_path / "config.json")
    defaults = HubSettings()
    assert defaults.include_mic_narration_in_distill is False

    defaults.include_mic_narration_in_distill = True
    store.save(defaults)
    loaded = store.load()
    assert loaded.include_mic_narration_in_distill is True

    # Non-bool value coerces safely back to False default
    (tmp_path / "config.json").write_text(json.dumps({"include_mic_narration_in_distill": "yes"}), encoding="utf-8")
    coerced = store.load()
    assert coerced.include_mic_narration_in_distill is False


def test_format_narration_prompt_block_empty_returns_empty() -> None:
    assert format_narration_prompt_block([]) == ""


def test_isolated_mic_narration_worker_and_discover_clips_separation(tmp_path: Path) -> None:
    import _common
    import mic_narration_worker

    from echosight.local_ingest import _write_chunk_mic_sidecar

    # Create a recorded session with mic_thinkaloud.wav + mic_ptt_events.jsonl (NO host ASR needed)
    session_dir = tmp_path / "session"
    sr = 16000
    mic_pcm = np.zeros(sr * 3, dtype=np.int16)
    mic_pcm[sr : sr * 2] = 5000
    _write_wav(session_dir / MIC_WAV_FILENAME, mic_pcm, sr=sr, channels=1)

    ptt_events = [
        {
            "utterance_id": 1,
            "ptt_down_t": 1.0,
            "ptt_up_t": 2.0,
            "audio_start_sample": sr,
            "audio_end_sample": sr * 2,
            "anchor_window_idx": 5,
        }
    ]

    ws = tmp_path / "hopper"
    (ws / "config").mkdir(parents=True)
    (ws / "config" / "stations_manifest.json").write_text(
        json.dumps(
            {
                "version": 1,
                "stations": [{"station_id": "station_01", "game": "palworld", "raw_subdir": "station_01", "enabled": True}],
            }
        ),
        encoding="utf-8",
    )
    raw_dir = ws / "queue" / "raw" / "station_01"
    raw_dir.mkdir(parents=True)
    (raw_dir / "palworld_s1_c000.mp4").write_bytes(b"mp4")
    _write_wav(raw_dir / "palworld_s1_c000.wav", np.zeros(16000, dtype=np.int16), sr=16000, channels=1)
    (raw_dir / "palworld_s1_c000.input.jsonl").write_text('{"t":1.0,"keys":["W"]}\n', encoding="utf-8")

    ok = _write_chunk_mic_sidecar(
        session_dir,
        ptt_events,
        span_t_start=0.0,
        span_t_end=5.0,
        dst_mic_wav=raw_dir / "palworld_s1_c000.mic.wav",
        dst_mic_ptt=raw_dir / "palworld_s1_c000.mic_ptt.jsonl",
    )
    assert ok is True

    # discover_clips MUST keep .wav (game audio) and .mic.wav strictly separate
    clips = _common.discover_clips(ws, require_ext="pair")
    assert len(clips) == 1
    clip = clips[0]
    assert clip.wav_path == raw_dir / "palworld_s1_c000.wav"
    assert clip.mic_wav_path == raw_dir / "palworld_s1_c000.mic.wav"
    assert clip.mic_ptt_path == raw_dir / "palworld_s1_c000.mic_ptt.jsonl"

    # Run isolated mic_narration_worker -> writes ONLY to queue/pass1_narration/
    summary = mic_narration_worker.run_mic_narration_batch(
        ws,
        transcribe_fn=lambda _audio, _sr: "rotating around the cliff to avoid aggro",
    )
    assert summary["clean"] is True
    assert summary["processed"] == 1

    out_narr = ws / "queue" / "pass1_narration" / "palworld_s1_c000.narration.jsonl"
    assert out_narr.is_file()
    assert not list((ws / "queue" / "pass1_audio").glob("*.jsonl"))

    rows, bad = _common.read_jsonl(out_narr)
    assert bad == 0 and len(rows) == 1
    assert rows[0]["text"] == "rotating around the cliff to avoid aggro"
    assert rows[0]["t_start"] == 1.0 and rows[0]["t_end"] == 2.0


def test_transcribe_session_mic_falls_back_to_docker_qwen(tmp_path: Path, monkeypatch) -> None:
    import io
    import struct

    import echosight.mic_transcribe as mt

    sr = 16000
    pcm = np.full(sr, 4000, dtype=np.int16)
    _write_wav(tmp_path / MIC_WAV_FILENAME, pcm, sr=sr, channels=1)
    (tmp_path / MIC_PTT_EVENTS_FILENAME).write_text(
        json.dumps(
            {
                "utterance_id": 7,
                "ptt_down_t": 0.0,
                "ptt_up_t": 1.0,
                "audio_start_sample": 0,
                "audio_end_sample": sr,
                "anchor_window_idx": 3,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(mt, "_try_get_inprocess_asr", lambda: None)
    monkeypatch.setattr(mt, "_find_docker_asr_container", lambda: "echosight-worker")
    monkeypatch.setattr(mt, "_find_docker_bin", lambda: "docker")

    class _FakeStdin(io.BytesIO):
        def __init__(self) -> None:
            super().__init__()
            self.captured = b""

        def close(self) -> None:
            if not self.closed:
                self.captured = self.getvalue()
            super().close()

    sent_buf = _FakeStdin()

    class _FakeProc:
        def __init__(self) -> None:
            self.stdin = sent_buf
            self.stdout = io.BytesIO(
                b"Loading weights warning\n"
                + (mt._DOCKER_ASR_PREFIX + json.dumps({"idx": 0, "text": "catching a foxspark"}) + "\n").encode("utf-8")
            )
            self.stderr = io.BytesIO(b"progress noise\n")

        def wait(self, timeout: int | None = None) -> int:
            return 0

        def poll(self) -> int:
            return 0

    fake_proc = _FakeProc()
    captured_cmd: list[str] = []

    def _fake_popen(cmd, **_kwargs):
        captured_cmd.extend(cmd)
        return fake_proc

    monkeypatch.setattr(mt.subprocess, "Popen", _fake_popen)

    progress_msgs: list[str] = []
    records = transcribe_session_mic(tmp_path, on_progress=progress_msgs.append)
    assert captured_cmd[:4] == ["docker", "exec", "-i", "echosight-worker"]
    assert len(records) == 1
    assert records[0]["utterance_id"] == 7
    assert records[0]["text"] == "catching a foxspark"
    assert records[0]["asr_backend"].startswith("docker-qwen3-asr:")
    assert any("Qwen3-ASR Docker [1/1]" in m for m in progress_msgs)

    # Confirm framing: uint32 len (sr*2 bytes) + PCM bytes + uint32 0 sentinel
    raw = sent_buf.captured
    (n_bytes,) = struct.unpack("<I", raw[:4])
    assert n_bytes == sr * 2
    assert len(raw) == 4 + n_bytes + 4
    assert struct.unpack("<I", raw[-4:])[0] == 0


def test_media_fingerprint_ignores_mic_narration_toggle() -> None:
    from echosight.distillation import _media_fingerprint

    fp_off = {
        "session_dir": "D:/raw/s1",
        "ticks_size": 1000,
        "chunk_duration_s": 60,
        "include_mic_narration": False,
    }
    fp_on = {
        "session_dir": "D:/raw/s1",
        "ticks_size": 1000,
        "chunk_duration_s": 60,
        "include_mic_narration": True,
    }
    fp_none = {
        "session_dir": "D:/raw/s1",
        "ticks_size": 1000,
        "chunk_duration_s": 60,
    }
    fp_changed = {
        "session_dir": "D:/raw/s1",
        "ticks_size": 1001,
        "chunk_duration_s": 60,
        "include_mic_narration": True,
    }
    assert _media_fingerprint(fp_off) == _media_fingerprint(fp_on) == _media_fingerprint(fp_none)
    assert _media_fingerprint(fp_off) != _media_fingerprint(fp_changed)


def test_mic_ptt_auto_caps_stuck_utterance(tmp_path: Path) -> None:
    from echosight.capture_audio import MicThinkAloudRecorder

    wav_path = tmp_path / "mic_cap.wav"
    sr = 16000
    rec = MicThinkAloudRecorder(
        wav_path,
        target_sample_rate=sr,
        preroll_ms=0,
        postroll_ms=100,
        max_ptt_duration_s=1.0,
    )
    rec.open_offline(session_start_mono=10.0)
    block = np.full(1600, 1000, dtype=np.int16)  # 0.1 s per block
    rec.set_ptt_active(True, event_mono=10.2, window_idx=1, frame_t=0.1)
    assert rec.is_ptt_active

    # Advance timeline to 11.5 s (1.3 s held > 1.0 s cap)
    for i in range(1, 16):
        rec.process_mono_block(block, block_end_mono=10.2 + i * 0.1)

    assert not rec.is_ptt_active
    assert rec.consume_auto_capped_count() == 1
    assert rec.consume_auto_capped_count() == 0

    # Late physical mouse-up is a harmless no-op; subsequent press starts utterance #2 cleanly
    rec.set_ptt_active(False, event_mono=15.0, window_idx=25, frame_t=4.9)
    rec.set_ptt_active(True, event_mono=15.5, window_idx=27, frame_t=5.4)
    rec.set_ptt_active(False, event_mono=16.0, window_idx=30, frame_t=5.9)
    rec.flush_and_close_offline(stop_mono=16.5)

    events = rec.get_utterance_events()
    assert len(events) == 2
    assert events[0]["auto_capped"] is True
    assert abs(events[0]["ptt_up_t"] - 1.2) <= 0.11
    assert "auto_capped" not in events[1]
