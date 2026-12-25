"""Unit tests for silent/low-audio capture detection and dBFS health telemetry."""

from __future__ import annotations

import math
import time
import wave
from pathlib import Path

import numpy as np

from echosight.capture_audio import AudioDeviceInfo, WasapiLoopbackRecorder, linear_to_dbfs
from echosight.services.recorder_service import classify_audio_health


def test_linear_to_dbfs() -> None:
    assert linear_to_dbfs(0.0) == -120.0
    assert linear_to_dbfs(1e-7) == -120.0
    assert math.isclose(linear_to_dbfs(1.0), 0.0, abs_tol=0.1)
    assert math.isclose(linear_to_dbfs(0.5), -6.0, abs_tol=0.1)


def test_classify_audio_health_cases() -> None:
    # Grace period: never false-alarm during startup
    assert classify_audio_health(5.0, -120.0, -120.0, 5.0)[0] == "ok"
    assert classify_audio_health(9.9, -50.0, -82.8, 9.9)[0] == "ok"

    # Normal gameplay audio
    assert classify_audio_health(60.0, -12.0, -24.0, 0.2)[0] == "ok"
    assert classify_audio_health(60.0, -14.2, -40.6, 1.0)[0] == "ok"

    # Palworld bug: peak=-50 dBFS, rms=-82.8 dBFS
    status, note = classify_audio_health(12.0, -50.0, -82.8, 12.0)
    assert status == "silent"
    assert "Silent audio" in note
    assert len(note) <= 18

    # Completely muted / dead device
    status2, note2 = classify_audio_health(10.5, -120.0, -120.0, 10.5)
    assert status2 == "silent"
    assert note2 == "Silent audio!"

    # Quiet Cyberpunk: peak=-23.5 dBFS, rms=-48.6 dBFS
    status3, note3 = classify_audio_health(20.0, -23.5, -48.6, 0.5)
    assert status3 == "low"
    assert "Low audio" in note3
    assert len(note3) <= 18

    # Mid-session output switch / mute gap
    status4, note4 = classify_audio_health(40.0, -12.0, -28.0, 16.0)
    assert status4 == "gap"
    assert "16s" in note4
    assert len(note4) <= 18


def test_wasapi_recorder_tracks_session_peak_and_rms(tmp_path: Path) -> None:
    wav_path = tmp_path / "audio_stereo.wav"
    rec = WasapiLoopbackRecorder(output_wav_path=wav_path, channel_mode="stereo")
    info = AudioDeviceInfo(index=0, name="Test [Loopback]", channels=2, sample_rate=48000)
    rec._start_mono = time.perf_counter() - 2.0
    rec._out_channels = 2
    wf = wave.open(str(wav_path), "wb")
    wf.setnchannels(2)
    wf.setsampwidth(2)
    wf.setframerate(48000)
    rec._wav = wf
    try:
        # Feed truly dead floor (10 LSB -> -70.3 dBFS RMS, never audible)
        dead = np.full((1024, 2), 10, dtype=np.int16)
        rec._process_chunk(info, dead.tobytes(), 1024, rec._start_mono + 0.5, threshold=2400)
        stats_d = rec.get_audio_health_stats(now_mono=rec._start_mono + 12.0)
        assert stats_d["session_peak_dbfs"] < -65.0
        assert stats_d["seconds_since_audible"] >= 11.9

        # Feed Palworld-like ultra-quiet peak (100 LSB -> ~-50.3 dBFS) — still classified silent
        quiet = np.full((1024, 2), 100, dtype=np.int16)
        rec._process_chunk(info, quiet.tobytes(), 1024, rec._start_mono + 12.2, threshold=2400)
        stats_q = rec.get_audio_health_stats(now_mono=rec._start_mono + 12.5)
        assert -51.0 <= stats_q["session_peak_dbfs"] <= -49.5
        assert classify_audio_health(
            12.5,
            stats_q["session_peak_dbfs"],
            stats_q["session_rms_dbfs"],
            stats_q["seconds_since_audible"],
        )[0] == "silent"

        # Feed audible signal (peak=16384 -> -6.0 dBFS)
        loud = np.full((1024, 2), 16384, dtype=np.int16)
        now = rec._start_mono + 13.0
        rec._process_chunk(info, loud.tobytes(), 1024, now, threshold=2400)
        stats_l = rec.get_audio_health_stats(now_mono=now + 0.1)
        assert -6.5 <= stats_l["session_peak_dbfs"] <= -5.5
        assert stats_l["seconds_since_audible"] <= 0.2
    finally:
        rec._wav.close()
        rec._wav = None
