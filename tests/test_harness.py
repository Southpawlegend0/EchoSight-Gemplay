"""Unit tests for the Lumine Control Hub, Capture, Replay, Streaming Formatter, and Config."""

from __future__ import annotations

import ctypes
import json
import sys
import wave
from pathlib import Path

import cv2
import numpy as np

from echosight.action_format import (
    SubTick,
    format_action_token,
    format_subticks_as_action_token,
    parse_action_token,
)
from echosight.capture_audio import compute_stereo_rms, fold_to_stereo_int16
from echosight.config import ConfigStore, HubSettings
from echosight.format_dataset import format_dataset, read_wav_int16
from echosight.replay import load_replay_subticks
from echosight.services.recorder_service import list_recent_sessions
from echosight.services.telemetry import TelemetryBus, TelemetrySnapshot
from echosight.win32_input import INPUT, KEY_BY_NAME, InputInjector, RawMouseListener


def test_action_token_round_trip() -> None:
    token = format_action_token(
        92,
        -4,
        1,
        [
            ("Shift", "W"),
            ("Shift", "W"),
            ("Shift", "W"),
            ("F", "W"),
            (),
            ("F",),
        ],
    )
    assert (
        token
        == "<|action_start|> 92 -4 1 ; Shift W ; Shift W ; Shift W ; F W ; None ; F <|action_end|>"
    )
    parsed = parse_action_token(token)
    assert (parsed.dx, parsed.dy, parsed.dz) == (92, -4, 1)
    assert parsed.format_token() == token


def test_subticks_aggregation_and_window_replay_sum() -> None:
    subticks = [
        SubTick(t_monotonic=i / 30.0, dx=10 + i, dy=-2, dz=(1 if i == 2 else 0), keys=("W",))
        for i in range(6)
    ]
    token = format_subticks_as_action_token(subticks)
    parsed = parse_action_token(token)
    assert parsed.dx == sum(st.dx for st in subticks)
    assert parsed.dy == sum(st.dy for st in subticks)
    assert parsed.dz == 1


def test_win32_input_struct_size_and_injector_state() -> None:
    if sys.platform == "win32" and ctypes.sizeof(ctypes.c_void_p) == 8:
        assert ctypes.sizeof(INPUT) == 40

    # Verify F9/F10 are intentionally excluded from tracked gameplay keys
    assert "F9" not in KEY_BY_NAME
    assert "F10" not in KEY_BY_NAME
    assert "F1" in KEY_BY_NAME
    assert "Grave" in KEY_BY_NAME

    injector = InputInjector(dry_run=True)
    count = injector.apply_tick(15, -3, 0, ("Shift", "W"))
    assert count == 3
    assert injector.held_keys == frozenset({"Shift", "W"})

    count = injector.apply_tick(0, 0, 0, ("W", "LMB"))
    assert count == 2
    assert injector.held_keys == frozenset({"W", "LMB"})

    released = injector.release_all()
    assert released == 2
    assert injector.held_keys == frozenset()


def test_raw_mouse_listener_lifecycle() -> None:
    import pytest

    listener = RawMouseListener()
    listener.start()
    try:
        dx, dy, dz = listener.pop_deltas()
        assert isinstance(dx, int) and isinstance(dy, int) and isinstance(dz, int)
        # Concurrent second listener must be rejected to protect active mouse capture
        second = RawMouseListener()
        with pytest.raises(RuntimeError):
            second.start()
    finally:
        listener.stop()


def test_stereo_folddown_no_clipping_and_rms() -> None:
    # Simulate 8-channel surround (e.g. SteelSeries Sonar): all channels at 12000 must NOT clip
    pcm_all = np.full((256, 8), 12000, dtype=np.int16)
    stereo_all = fold_to_stereo_int16(pcm_all, channels=8)
    assert stereo_all.shape == (256, 2)
    assert 11900 <= int(np.mean(stereo_all[:, 0])) <= 12100
    assert 11900 <= int(np.mean(stereo_all[:, 1])) <= 12100

    # Directional L/R balance preserved
    pcm8 = np.zeros((256, 8), dtype=np.int16)
    pcm8[:, 0] = 16000  # FL
    pcm8[:, 1] = 2000   # FR
    stereo = fold_to_stereo_int16(pcm8, channels=8)
    rl, rr = compute_stereo_rms(stereo)
    assert rl > rr > 0.0


def test_antialias_lowpass_attenuates_10khz_tone() -> None:
    from echosight.format_dataset import stereo_to_mono_16khz

    # Generate a 200 ms 10 kHz sine wave at 48 kHz (above 8 kHz Nyquist of 16 kHz target)
    sr = 48000
    t = np.arange(int(sr * 0.2), dtype=np.float32) / sr
    tone = (np.sin(2.0 * np.pi * 10000.0 * t) * 20000.0).astype(np.int16)
    stereo = np.stack([tone, tone], axis=1)

    down = stereo_to_mono_16khz(stereo, src_sample_rate=sr, target_sample_rate=16000, target_duration_ms=200)
    # Interior samples (away from boundary transient) should be heavily attenuated (>30 dB)
    interior_rms = float(np.sqrt(np.mean(down[100:-100].astype(np.float32) ** 2)))
    assert interior_rms < 600.0  # < -30 dB vs ~14142 input RMS


def test_config_store_and_api_key_security(tmp_path: Path, monkeypatch) -> None:
    cfg_path = tmp_path / "lumine_config.json"
    store = ConfigStore(path=cfg_path)

    settings = HubSettings(
        setup_completed=True,
        provider_mode="openai_compatible",
        api_base_url="https://api.example.com/v1/",
        api_model_name="custom-model",
        api_key="sk-secret-test-key",
        store_api_key_in_config=False,
    )
    store.save(settings)

    # Key must NOT be written to disk when store_api_key_in_config is False
    loaded = store.load()
    assert loaded.setup_completed is True
    assert loaded.provider_mode == "openai_compatible"
    assert loaded.api_key == ""

    # Env var fallback resolves seamlessly
    monkeypatch.setenv("ECHOSIGHT_API_KEY", "sk-from-env")
    url, model, key = loaded.resolve_active_endpoint()
    assert url == "https://api.example.com/v1"
    assert model == "custom-model"
    assert key == "sk-from-env"

    # Local mode also supports optional Bearer token key + DPAPI encryption when persisted
    local_settings = HubSettings(
        provider_mode="local",
        local_api_key="local-token-123",
        store_api_key_in_config=True,
    )
    store.save(local_settings)
    raw_json = cfg_path.read_text(encoding="utf-8")
    assert "local-token-123" not in raw_json
    assert "dpapi:" in raw_json

    reloaded = store.load()
    l_url, _l_model, l_key = reloaded.resolve_active_endpoint()
    assert l_url == "http://127.0.0.1:8080/v1"
    assert l_key == "local-token-123"


def test_telemetry_bus_pubsub() -> None:
    bus = TelemetryBus()
    received: list[TelemetrySnapshot] = []
    bus.subscribe(received.append)
    snap = TelemetrySnapshot(state="RECORDING", health="OK", windows=10, frames_written=10)
    bus.publish(snap)
    assert bus.latest() == snap
    assert len(received) == 1
    bus.unsubscribe(received.append)


def test_streaming_format_dataset_and_replay_loader(tmp_path: Path) -> None:
    raw_session = tmp_path / "raw" / "schedule_i" / "20261216_190000"
    (raw_session / "frames").mkdir(parents=True)

    frame = np.zeros((1440, 2560, 3), dtype=np.uint8)
    frame[:, :, 1] = 128
    cv2.imwrite(str(raw_session / "frames" / "000000.jpg"), frame)

    sr = 48000
    n_samples = int(sr * 0.4)
    stereo = np.zeros((n_samples, 2), dtype=np.int16)
    stereo[:, 0] = 1000
    stereo[:, 1] = 3000
    with wave.open(str(raw_session / "audio_stereo.wav"), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(stereo.tobytes())

    subticks = [
        SubTick(t_monotonic=(i + 1) / 30.0, dx=5, dy=-1, dz=0, keys=("W",))
        for i in range(6)
    ]
    action_token = format_subticks_as_action_token(subticks)

    (raw_session / "meta.json").write_text(json.dumps({"game": "schedule_i"}), encoding="utf-8")
    row = {
        "window_idx": 0,
        "t_start": 0.0,
        "t_end": 0.2,
        "frame_rel": "frames/000000.jpg",
        "audio_sample_start": 0,
        "audio_sample_end": int(sr * 0.2),
        "action_token": action_token,
        "subticks": [st.to_dict() for st in subticks],
    }
    (raw_session / "ticks.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")

    raw_loaded = load_replay_subticks(raw_session, use_window_deltas=False)
    win_loaded = load_replay_subticks(raw_session, use_window_deltas=True)
    assert len(raw_loaded) == 6
    assert len(win_loaded) == 6
    assert sum(s.dx for s in win_loaded) == 30
    assert sum(s.dy for s in win_loaded) == -6

    progress_events: list[tuple[int, int, str]] = []
    out_dir = tmp_path / "formatted" / "control"
    manifest = format_dataset(
        raw_dir=tmp_path / "raw",
        out_dir=out_dir,
        on_progress=lambda i, t, msg: progress_events.append((i, t, msg)),
    )
    assert len(progress_events) == 1
    lines = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 1
    rec = lines[0]
    assert rec["action_token"] == action_token

    out_img = cv2.imread(str(out_dir / rec["image"]))
    assert out_img is not None
    assert out_img.shape[:2] == (720, 1280)

    out_audio, out_sr = read_wav_int16(out_dir / rec["audio"])
    assert out_sr == 16000
    assert out_audio.shape == (3200, 1)
    assert int(np.mean(out_audio)) == 2000


def test_hub_app_and_overlay_init(tmp_path: Path) -> None:
    import customtkinter as ctk

    from echosight.hub.app import EchoSightHubApp

    sdir = tmp_path / "raw" / "schedule_i" / "20261216_190500"
    sdir.mkdir(parents=True)
    (sdir / "ticks.jsonl").write_text("", encoding="utf-8")
    (sdir / "meta.json").write_text(
        json.dumps({"game": "schedule_i", "duration_s": 12.5, "windows_recorded": 62, "frames_written": 62}),
        encoding="utf-8",
    )

    sessions = list_recent_sessions(tmp_path / "raw")
    assert len(sessions) == 1
    assert sessions[0].game == "schedule_i"

    store = ConfigStore(path=tmp_path / "config.json")
    store.save(HubSettings(setup_completed=True, raw_data_root=str(tmp_path / "raw"), overlay_enabled=False))

    root = ctk.CTk()
    root.withdraw()
    try:
        app = EchoSightHubApp(root, config_store=store, launch_wizard=False)
        assert len(app.recorder_tab.tree.get_children()) == 1
        app.overlay.update_telemetry(TelemetrySnapshot(state="RECORDING", health="OK", frames_written=5))
        # Verify custom game addition persists to dropdown values and config
        app.recorder_tab.game_var.set("Palworld")
        app.recorder_tab._remember_current_game()
        assert "Palworld" in app.settings.game_presets
        assert "Palworld" in app.recorder_tab.game_combo.cget("values")
        reloaded_cfg = store.load()
        assert "Palworld" in reloaded_cfg.game_presets

        # Verify live theme switching between EchoSight Sonar and Classic Dark
        app.settings.ui_theme = "dark"
        app._apply_theme()
        assert app.theme.key == "dark"
        app.settings.ui_theme = "echosight"
        app._apply_theme()
        assert app.theme.key == "echosight"
        root.update_idletasks()
        app.overlay.destroy()
    finally:
        root.destroy()


def test_variable_capture_resolution_writer(tmp_path: Path) -> None:
    from echosight.capture_video import AsyncFrameWriter
    from echosight.config import parse_resolution

    assert parse_resolution("native") is None
    assert parse_resolution("1920x1080") == (1920, 1080)
    assert parse_resolution("1280x720") == (1280, 720)

    writer = AsyncFrameWriter(jpeg_quality=85, target_size=(1280, 720))
    writer.start()
    out_file = tmp_path / "resized.jpg"
    src = np.zeros((1440, 2560, 3), dtype=np.uint8)
    writer.enqueue(out_file, src)
    writer.stop()

    saved = cv2.imread(str(out_file))
    assert saved is not None
    assert saved.shape[:2] == (720, 1280)


def test_session_tag_auto_numbering_and_dbfs_meter(tmp_path: Path) -> None:
    from echosight.capture_audio import rms_to_meter_level
    from echosight.services.recorder_service import build_session_dir

    # Quiet -35 dBFS footsteps should still register clearly (>0.35), silence = 0.0
    assert rms_to_meter_level(0.0) == 0.0
    assert rms_to_meter_level(0.018) > 0.35
    assert rms_to_meter_level(0.5) > 0.90

    d1 = build_session_dir(tmp_path, game="Palworld", tag="combat")
    d1.mkdir(parents=True)
    d2 = build_session_dir(tmp_path, game="Palworld", tag="combat")
    assert d1.name.endswith("_palworld_combat_01")
    assert d2.name.endswith("_palworld_combat_02")
