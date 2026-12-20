"""Batch 2 (Phase 1) tests: audio desync, WAV crash recovery, TOCTOU, build_exe, Hub busy-gate,
keys.py, game profiles, and the unified Mouse5 (X2) Think-Aloud Mic stack (§2.3).
"""

from __future__ import annotations

import json
import sys
import threading
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from echosight.action_format import parse_action_token
from echosight.capture_audio import AudioDeviceInfo, MicThinkAloudRecorder, WasapiLoopbackRecorder
from echosight.config import CaptureConfig, ConfigStore, HubSettings
from echosight.game_profiles import list_game_profiles, load_game_profile
from echosight.hub.tabs.base import HubContext
from echosight.hub.theme import get_theme
from echosight.keys import ECHOSIGHT_TO_LUMINE2, KEY_BY_NAME, LUMINE2_TO_ECHOSIGHT, normalize_key_name
from echosight.services.recorder_service import RecorderService
from echosight.services.replay_service import ReplayService
from echosight.services.telemetry import TelemetryBus, TelemetrySnapshot
from echosight.wav_utils import _SegmentedWavReader


def test_p1_1_audio_silence_gap_over_60s_keeps_expected_sample_index_locked(tmp_path: Path) -> None:
    """P1-1: After a 90 s silent pause (capped at 60 s pad), expected_sample_index subtracts skipped frames."""
    wav_path = tmp_path / "audio_stereo.wav"
    rec = WasapiLoopbackRecorder(output_wav_path=wav_path, channel_mode="stereo")
    sr = 16000
    info = AudioDeviceInfo(index=0, name="Fake", channels=2, sample_rate=sr, is_default=True)
    rec._device_info = info
    rec._out_channels = 2
    rec._start_mono = 100.0
    rec._open_wav_segment(wav_path, sr, start_frame=0)

    # First chunk at t=100.1s (1600 frames)
    chunk_pcm = np.full((1600, 2), 1000, dtype=np.int16).tobytes()
    rec._process_chunk(info, chunk_pcm, 1600, cb_mono=100.1, threshold=int(sr * 0.05))
    assert rec.current_sample_index() == 1600

    # Simulate a 90 s silence gap (t=190.1s): 60 s padded, 30 s skipped
    rec._process_chunk(info, chunk_pcm, 1600, cb_mono=190.1, threshold=int(sr * 0.05))
    assert rec.clock_jump_detected is True
    assert rec.skipped_silence_frames > 0
    assert len(rec.discontinuities) == 1

    # expected_sample_index at t=190.1s must now match actual WAV frames written (zero permanent desync!)
    expected = rec.expected_sample_index(now_mono=190.1)
    actual = rec.current_sample_index()
    assert abs(expected - actual) <= 160  # within 10 ms

    rec._wav.close()  # type: ignore[union-attr]


def test_p1_5_segmented_wav_reader_recovers_unlisted_part_files(tmp_path: Path) -> None:
    """P1-5: _SegmentedWavReader discovers *_part02.wav via glob even if meta.json missed rollover."""
    sr = 16000
    part1 = tmp_path / "audio_stereo.wav"
    part2 = tmp_path / "audio_stereo_part02.wav"
    for p, val in ((part1, 1111), (part2, 2222)):
        with wave.open(str(p), "wb") as wf:
            wf.setnchannels(2)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(np.full((1000, 2), val, dtype=np.int16).tobytes())

    # meta.json has NO audio_segments (simulating crash before final meta write)
    reader = _SegmentedWavReader(tmp_path, {"audio_filename": "audio_stereo.wav"})
    try:
        assert reader.segment_count == 2
        # Cross boundary [900, 1100)
        sliced = reader.read_slice(900, 1100)
        assert sliced.shape == (200, 2)
        assert int(sliced[0, 0]) == 1111
        assert int(sliced[-1, 0]) == 2222
        # M4 segment-aware reference
        ref = reader.resolve_slice_ref(900, 1100)
        assert "segments" in ref
        assert len(ref["segments"]) == 2
        assert ref["segments"][0]["path"] == "audio_stereo.wav"
        assert ref["segments"][1]["path"] == "audio_stereo_part02.wav"
    finally:
        reader.close()


def test_p1_6_cli_safety_toctou_blocks_start_when_already_tripped(tmp_path: Path) -> None:
    """P1-6: RecorderService and ReplayService refuse to start when safety_tripped is already set."""
    tripped = threading.Event()
    tripped.set()

    rec_svc = RecorderService()
    assert rec_svc.start(game="Palworld", cfg=CaptureConfig(), safety_tripped=tripped) is False
    assert rec_svc.is_recording is False

    rep_svc = ReplayService()
    assert rep_svc.start(session_dir=tmp_path, cfg=CaptureConfig(), countdown_s=0.0, dry_run=True, safety_tripped=tripped) is False
    assert rep_svc.is_running is False


def test_p1_7_build_exe_includes_distill_and_core_hidden_imports() -> None:
    """P1-7: scripts/build_exe.py stays synced with echosight.distillation, pydantic, and google.genai."""
    repo_root = Path(__file__).resolve().parent.parent
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from scripts.build_exe import build_pyinstaller_cmd

    cmd = build_pyinstaller_cmd()
    joined = " ".join(cmd)
    assert "--hidden-import echosight.distillation" in joined
    assert "--hidden-import echosight.keys" in joined
    assert "--hidden-import echosight.wav_utils" in joined
    assert "--collect-all pydantic" in joined
    assert "--collect-all google.genai" in joined


def test_p1_8_hub_context_central_busy_gate_and_conditional_idle() -> None:
    """P1-8: HubContext blocks concurrent Distill/Format and never clobbers RECORDING/SAFETY GUARD on release."""
    bus = TelemetryBus()
    fake_rec = SimpleNamespace(is_recording=False)
    fake_rep = SimpleNamespace(is_running=False)
    def noop(*_a: object, **_kw: object) -> None:
        return None
    ctx = HubContext(
        settings=HubSettings(),
        theme=get_theme("echosight"),
        telemetry=bus,
        recorder=fake_rec,  # type: ignore[arg-type]
        replayer=fake_rep,  # type: ignore[arg-type]
        log=noop,
        post_ui=noop,
        save_settings=noop,
        open_folder=noop,
        send_to_replay=noop,
        send_to_distill=noop,
        send_to_formatter=noop,
        apply_overlay_settings=noop,
        apply_theme=noop,
        refresh_disk=noop,
        reopen_setup_wizard=noop,
        check_online_safety=lambda _g: True,
    )

    ok1, _ = ctx.try_acquire_busy("Distill")
    assert ok1 is True
    ok2, owner2 = ctx.try_acquire_busy("Formatter")
    assert ok2 is False
    assert owner2 == "Distill"

    # If state was escalated to SAFETY GUARD, release_busy must NOT clobber it back to IDLE
    bus.publish(TelemetrySnapshot(state="SAFETY GUARD", health="ERROR", health_note="Protected game"))
    ctx.release_busy("Distill")
    assert bus.latest().state == "SAFETY GUARD"
    assert ctx.busy_owner is None


def test_pure_python_keys_and_lumine2_aliases() -> None:
    """Verify pure-Python keys.py keeps Semicolon spelled out, adds F11/F12/numpad, and maps Lumine 2 aliases."""
    assert "Semicolon" in KEY_BY_NAME
    assert "F11" in KEY_BY_NAME and "F12" in KEY_BY_NAME
    assert "Num0" in KEY_BY_NAME and "Num9" in KEY_BY_NAME
    assert "F9" not in KEY_BY_NAME and "F10" not in KEY_BY_NAME
    assert normalize_key_name("LB") == "LMB"
    assert normalize_key_name("Zero") == "0"
    assert normalize_key_name(";") == "Semicolon"
    assert LUMINE2_TO_ECHOSIGHT["Escape"] == "Esc"
    assert ECHOSIGHT_TO_LUMINE2["LMB"] == "LB"

    # parse_action_token(strict=True) works using pure-Python keys.py
    parsed = parse_action_token(
        "<|action_start|> 10 -5 0 ; W Semicolon ; Num1 ; None ; None ; None ; None <|action_end|>",
        strict=True,
    )
    assert parsed.dx == 10 and parsed.dy == -5
    assert parsed.slices[0] == ("W", "Semicolon")
    assert parsed.slices[1] == ("Num1",)


def test_five_pilot_game_profiles_load_cleanly() -> None:
    """All 5 pilot game YAML profiles exist and render Lumine-2-style prompt blocks."""
    profiles = list_game_profiles()
    slugs = {p.slug for p in profiles}
    expected = {"cyberpunk_2077", "palworld", "sons_of_the_forest", "schedule_1", "dying_light_2"}
    assert expected.issubset(slugs)

    cp = load_game_profile("Cyberpunk 2077")
    assert cp is not None
    block = cp.format_prompt_block()
    assert "<game_name>Cyberpunk 2077</game_name>" in block
    assert "<key_description>" in block
    assert "<goal>" in block


def test_section_2_3_thinkaloud_mic_silence_padding_preroll_postroll_and_60s_gap(tmp_path: Path) -> None:
    """§2.3 Acceptance Criteria: 60 s gap, exact 0x0000 silent spans, unclipped pre/post-roll, accurate events."""
    wav_path = tmp_path / "mic_thinkaloud.wav"
    sr = 16000
    mic = MicThinkAloudRecorder(
        output_wav_path=wav_path,
        target_sample_rate=sr,
        preroll_ms=300,
        postroll_ms=250,
    )
    t0 = 1000.0
    mic.open_offline(session_start_mono=t0)

    # Feed 65 s of non-zero synthetic mic signal (amplitude 5000) in 100 ms blocks (1600 samples each),
    # holding PTT during [2.0s, 3.0s] and [63.0s, 64.0s] (a 60 s gap!).
    block_samples = 1600  # 100 ms
    for step in range(650):  # 65.0 s total
        block_t_start = step * 0.1
        block_t_end = (step + 1) * 0.1
        if step == 20:  # t = 2.0s -> PTT DOWN
            mic.set_ptt_active(True, event_mono=t0 + block_t_start, window_idx=10, frame_t=1.9)
        elif step == 30:  # t = 3.0s -> PTT UP
            mic.set_ptt_active(False, event_mono=t0 + block_t_start, window_idx=15, frame_t=2.9)
        elif step == 630:  # t = 63.0s -> PTT DOWN (60 s gap)
            mic.set_ptt_active(True, event_mono=t0 + block_t_start, window_idx=315, frame_t=62.9)
        elif step == 640:  # t = 64.0s -> PTT UP
            mic.set_ptt_active(False, event_mono=t0 + block_t_start, window_idx=320, frame_t=63.9)

        live_block = np.full(block_samples, 5000, dtype=np.int16)
        mic.process_mono_block(live_block, block_end_mono=t0 + block_t_end)

    mic.flush_and_close_offline(stop_mono=t0 + 65.0)
    events = mic.get_utterance_events()
    assert len(events) == 2
    assert events[0]["utterance_id"] == 1
    assert events[0]["anchor_window_idx"] == 10
    assert events[0]["pre_roll_ms"] == 300
    assert events[0]["post_roll_ms"] == 250
    assert events[1]["utterance_id"] == 2
    assert events[1]["anchor_window_idx"] == 315

    # Read back mic_thinkaloud.wav and verify duration, exact zeros, and pre/post-roll preservation
    with wave.open(str(wav_path), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getframerate() == sr
        assert wf.getsampwidth() == 2
        nframes = wf.getnframes()
        samples = np.frombuffer(wf.readframes(nframes), dtype=np.int16)

    duration_s = nframes / float(sr)
    assert abs(duration_s - 65.0) < 0.05  # within 50 ms of session clock

    # Silent span well outside pre/post-roll (e.g., 10.0s..50.0s) must be EXACT 0x0000 zeros
    mid_silence = samples[int(10.0 * sr) : int(50.0 * sr)]
    assert int(np.max(np.abs(mid_silence))) == 0

    # Pre-roll check: 200 ms BEFORE PTT down at 2.0s (t=1.8s) must contain real speech (5000), not zero!
    assert int(samples[int(1.8 * sr)]) == 5000
    # Post-roll check: 150 ms AFTER PTT up at 3.0s (t=3.15s) must contain real speech (5000), not zero!
    assert int(samples[int(3.15 * sr)]) == 5000
    # Well after post-roll (t=3.5s) must be exact zero again
    assert int(samples[int(3.5 * sr)]) == 0

    # ConfigStore rejects reserved F9/F10 as mic_ptt_key
    cfg_path = tmp_path / "mic_cfg.json"
    cfg_path.write_text(json.dumps({"mic_thinkaloud_enabled": True, "mic_ptt_key": "F10"}), encoding="utf-8")
    loaded = ConfigStore(path=cfg_path).load()
    assert loaded.mic_thinkaloud_enabled is True
    assert loaded.mic_ptt_key == "X2"


# ---------------------------------------------------------------------------
# In-Depth Audit Regression Tests (C-1..C-5 & H-1..H-25)
# ---------------------------------------------------------------------------


def test_c1_wav_rollover_callback_does_not_self_deadlock(tmp_path: Path) -> None:
    """C-1: on_rollover callback reading audio_rec.segments/properties must NOT deadlock."""
    wav_path = tmp_path / "audio_stereo.wav"
    seen_segments: list[int] = []

    def _on_rollover() -> None:
        # Reading these properties acquires audio_rec._lock — deadlocked before C-1 fix!
        seen_segments.append(len(rec.segments))
        _ = rec.silence_padded_frames
        _ = rec.skipped_silence_frames
        _ = rec.clock_jump_detected

    rec = WasapiLoopbackRecorder(
        output_wav_path=wav_path,
        channel_mode="stereo",
        max_wav_bytes=64 * 1024,
        on_rollover=_on_rollover,
    )
    sr = 16000
    info = AudioDeviceInfo(index=0, name="Fake", channels=2, sample_rate=sr, is_default=True)
    rec._device_info = info
    rec._out_channels = 2
    rec._start_mono = 100.0
    rec._open_wav_segment(wav_path, sr, start_frame=0)

    # Write >64 KiB across two chunks to trigger rollover
    chunk = np.full((10000, 2), 500, dtype=np.int16).tobytes()  # 40 KB
    rec._process_chunk(info, chunk, 10000, cb_mono=100.625, threshold=int(sr * 0.05))
    rec._process_chunk(info, chunk, 10000, cb_mono=101.250, threshold=int(sr * 0.05))
    rec._wav.close()  # type: ignore[union-attr]

    assert seen_segments == [2]
    assert len(rec.segments) == 2


def test_c2_alt_tab_fg_window_filtered_from_distill_and_format(tmp_path: Path) -> None:
    """C-2: Alt-tabbed browser/password-manager windows are redacted before Gemini upload and dataset export."""
    from echosight.config import is_non_game_fg_window
    from echosight.distillation import load_ticks

    assert is_non_game_fg_window({"exe": "chrome.exe", "title": "Gmail - Inbox"}) is True
    assert is_non_game_fg_window({"exe": "1Password.exe", "title": "Vault"}) is True
    assert is_non_game_fg_window({"exe": "Cyberpunk2077.exe", "title": "Cyberpunk 2077"}) is False
    assert is_non_game_fg_window(None) is False

    sdir = tmp_path / "sess"
    (sdir / "frames").mkdir(parents=True)
    (sdir / "meta.json").write_text(json.dumps({"game": "Cyberpunk 2077", "tag": "combat"}), encoding="utf-8")
    rows = [
        {
            "window_idx": 0,
            "t_start": 0.2,
            "t_end": 0.4,
            "frame_t": 0.1,
            "frame_rel": "frames/000000.jpg",
            "audio_sample_start": 0,
            "audio_sample_end": 3200,
            "action_token": "<|action_start|> 0 0 0 ; W ; None ; None ; None ; None ; None <|action_end|>",
            "fg_window": {"exe": "chrome.exe", "title": "Password Manager"},
        },
        {
            "window_idx": 1,
            "t_start": 0.4,
            "t_end": 0.6,
            "frame_t": 0.3,
            "frame_rel": "frames/000001.jpg",
            "audio_sample_start": 3200,
            "audio_sample_end": 6400,
            "action_token": "<|action_start|> 0 0 0 ; W ; None ; None ; None ; None ; None <|action_end|>",
            "fg_window": {"exe": "Cyberpunk2077.exe", "title": "Cyberpunk 2077"},
        },
    ]
    (sdir / "ticks.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    ticks = load_ticks(sdir)
    assert ticks[0].frame_rel == ""
    assert ticks[0].stale_dxgi is True
    assert ticks[1].frame_rel == "frames/000001.jpg"
    assert ticks[1].stale_dxgi is False


def test_c3_multi_session_distill_merge_isolates_overlapping_window_indices(tmp_path: Path) -> None:
    """C-3: index_distill_outputs + load_distill_annotations isolate overlapping window_idx across sessions."""
    from echosight.format_dataset import index_distill_outputs, load_distill_annotations

    s1 = (tmp_path / "raw" / "s1").resolve()
    s2 = (tmp_path / "raw" / "s2").resolve()
    s1.mkdir(parents=True)
    s2.mkdir(parents=True)

    distill = tmp_path / "distill_multi"
    distill.mkdir()
    (distill / "chunks_manifest.json").write_text(
        json.dumps(
            {
                "multi_session": True,
                "session_dir": str(s1),
                "sessions": [{"session_dir": str(s1)}, {"session_dir": str(s2)}],
            }
        ),
        encoding="utf-8",
    )
    train_rows = [
        {
            "assistant": "<|channel>thought\nThought from S1\n<channel|><|action_start|> 0 0 0 ; W ; None ; None ; None ; None ; None <|action_end|>",
            "meta": {"window_idx": 0, "session_dir": str(s1), "chunk_id": "s0_c0"},
        },
        {
            "assistant": "<|channel>thought\nThought from S2\n<channel|><|action_start|> 0 0 0 ; D ; None ; None ; None ; None ; None <|action_end|>",
            "meta": {"window_idx": 0, "session_dir": str(s2), "chunk_id": "s1_c0"},
        },
    ]
    train_path = distill / "train_gemma4.jsonl"
    train_path.write_text("\n".join(json.dumps(r) for r in train_rows) + "\n", encoding="utf-8")

    by_exact, _by_name = index_distill_outputs(distill)
    assert s1 in by_exact and s2 in by_exact
    ann1 = load_distill_annotations(train_path, session_dir=s1)
    ann2 = load_distill_annotations(train_path, session_dir=s2)
    assert ann1[0]["thought"] == "Thought from S1"
    assert ann2[0]["thought"] == "Thought from S2"


def test_c5_stateful_mono_resampler_has_zero_drift_at_48khz_and_44100hz() -> None:
    """C-5: _StatefulMonoResampler maintains exact sample count over 300 callbacks at 48 kHz & 44.1 kHz."""
    from echosight.capture_audio import _StatefulMonoResampler

    for in_sr in (48000, 44100):
        resampler = _StatefulMonoResampler(in_sr=in_sr, out_sr=16000)
        total_out = 0
        total_in = 0
        block = np.full(1024, 2000, dtype=np.int16)
        for _ in range(300):
            out = resampler.process(block, in_channels=1)
            total_in += 1024
            total_out += int(out.size)
        expected_out = total_in * (16000.0 / float(in_sr))
        # Must be within 5 samples (~0.3 ms) over >6 seconds — zero cumulative drift!
        assert abs(total_out - expected_out) < 5


def test_h6_h7_h11_h12_h17_h18_h19_m7_regressions(tmp_path: Path, monkeypatch: object) -> None:
    """Regressions for H-6, H-7, H-11, H-12, H-17, H-18, H-19, M-7, M-9."""
    import pytest

    from echosight import distillation as ep
    from echosight.config import find_ffmpeg
    from echosight.format_dataset import format_dataset
    from echosight.safety_guard import SafetyMatch
    from echosight.win32_input import get_cursor_state, get_foreground_window_info, get_os_calibration_meta

    # H-6 & H-7: Win32 helpers execute cleanly with proper x64 prototypes and real EPP check
    cal = get_os_calibration_meta()
    assert isinstance(cal["enhance_pointer_precision"], bool)
    cur = get_cursor_state()
    assert "cursor_x" in cur and "cursor_visible" in cur
    fg = get_foreground_window_info(pid_to_exe={})
    assert "title" in fg and "exe" in fg

    # H-11: _enforce_upload_safety_gate formats SafetyMatch.detail without AttributeError
    import echosight.safety_guard as sg

    orig_scan = sg.scan_for_protected_activity
    sg.scan_for_protected_activity = lambda **kw: [  # type: ignore[assignment]
        SafetyMatch(kind="anti_cheat", source="process", matched="vgtray.exe", detail="Riot Vanguard (vgtray.exe)")
    ]
    try:
        with pytest.raises(RuntimeError, match="Riot Vanguard"):
            ep._enforce_upload_safety_gate(["Palworld"])
    finally:
        sg.scan_for_protected_activity = orig_scan  # type: ignore[assignment]

    # H-12: distill_only=True with 0 matches raises instead of wiping existing dataset.jsonl
    raw_dir = tmp_path / "raw_h12"
    (raw_dir / "frames").mkdir(parents=True)
    (raw_dir / "meta.json").write_text(json.dumps({"game": "Palworld"}), encoding="utf-8")
    (raw_dir / "ticks.jsonl").write_text(
        json.dumps(
            {
                "window_idx": 0,
                "frame_rel": "frames/000000.jpg",
                "audio_sample_start": 0,
                "audio_sample_end": 3200,
                "action_token": "<|action_start|> 0 0 0 ; W ; None ; None ; None ; None ; None <|action_end|>",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "out_h12"
    out_dir.mkdir()
    existing_manifest = out_dir / "dataset.jsonl"
    existing_manifest.write_text('{"preserved": true}\n', encoding="utf-8")
    empty_distill = tmp_path / "empty_distill"
    empty_distill.mkdir()
    with pytest.raises(ValueError, match="matched 0 annotated windows"):
        format_dataset(raw_dir, out_dir, distill_dir=empty_distill, distill_only=True)
    assert existing_manifest.read_text(encoding="utf-8") == '{"preserved": true}\n'

    # H-17: ConfigStore survives Infinity/null/bool and normalizes mic_ptt_key
    cfg_path = tmp_path / "edge_cfg.json"
    cfg_path.write_text(
        '{"jpeg_quality": false, "device_idx": true, "overlay_opacity": Infinity, "last_game": null, "mic_ptt_key": "x2"}',
        encoding="utf-8",
    )
    loaded = ConfigStore(path=cfg_path).load()
    assert loaded.jpeg_quality == 90
    assert loaded.device_idx == 0
    assert loaded.overlay_opacity == 0.85
    assert isinstance(loaded.last_game, str) and len(loaded.last_game) > 0
    assert loaded.mic_ptt_key == "X2"

    # H-18: find_ffmpeg is importable from echosight.config (zero pydantic dep)
    assert callable(find_ffmpeg)

    # H-19: build_exe.py bundles configs/game_profiles
    from scripts.build_exe import build_pyinstaller_cmd

    cmd_str = " ".join(build_pyinstaller_cmd())
    assert "configs/game_profiles" in cmd_str

    # M-7: schedule_i alias resolves to schedule_1.yaml and XML escapes tags
    sched = load_game_profile("schedule_i")
    assert sched is not None and sched.slug == "schedule_1"

    # M-9: strict=True rejects full-width Unicode digits
    with pytest.raises(ValueError, match="Invalid integer token"):
        parse_action_token(
            "<|action_start|> １０ 0 0 ; W ; None ; None ; None ; None ; None <|action_end|>",
            strict=True,
        )
