"""Unit & regression tests for EchoSight // GemPlay (Capture, Replay, Formatter, Config, Safety Guard, Hub)."""

from __future__ import annotations

import ctypes
import gc
import json
import sys
import threading
import time
import wave
from ctypes import wintypes
from pathlib import Path

import cv2
import numpy as np
import pytest

import echosight
from echosight.action_format import (
    SubTick,
    format_action_token,
    format_subticks_as_action_token,
    parse_action_token,
)
from echosight.capture_audio import (
    AudioDeviceInfo,
    WasapiLoopbackRecorder,
    compute_stereo_rms,
    fold_to_stereo_int16,
    rms_to_meter_level,
)
from echosight.capture_video import AsyncFrameWriter
from echosight.config import (
    _DATA_BLOB,
    CaptureConfig,
    ConfigStore,
    HubSettings,
    default_data_root,
    parse_resolution,
    protect_secret,
    redact_url,
    safe_disk_usage_gb,
    sanitize_slug,
    validate_endpoint_url,
)
from echosight.format_dataset import (
    discover_sessions,
    format_dataset,
    read_wav_int16,
    stereo_to_mono_16khz,
)
from echosight.replay import load_replay_subticks
from echosight.safety_guard import (
    check_game_name_safety,
    get_effective_watchlist,
    has_anticheat_match,
    list_running_anticheat_services,
    scan_for_protected_activity,
)
from echosight.services.recorder_service import (
    build_session_dir,
    format_duration,
    list_recent_sessions,
    reorganize_sessions,
    summarize_sessions,
)
from echosight.services.replay_service import ReplayService
from echosight.services.telemetry import TelemetryBus, TelemetrySnapshot
from echosight.win32_input import (
    HARDWAREINPUT,
    INPUT,
    KEY_BY_NAME,
    KEYBDINPUT,
    MOUSEINPUT,
    RAWINPUT_MOUSE_PACKET,
    RAWINPUTDEVICE,
    RAWINPUTHEADER,
    RAWMOUSE,
    WNDCLASSEXW,
    HotkeyWatcher,
    InputInjector,
    RawMouseListener,
    dwmapi,
    kernel32,
    release_all_active_injectors,
    shcore,
    user32,
)


def test_version_synced_with_pyproject() -> None:
    import tomllib

    pyproject_path = Path(__file__).resolve().parent.parent / "pyproject.toml"
    pyproject = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    assert echosight.__version__ == pyproject["project"]["version"]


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
    parsed = parse_action_token(token, strict=True)
    assert (parsed.dx, parsed.dy, parsed.dz) == (92, -4, 1)
    assert parsed.format_token() == token


def test_strict_action_token_validation() -> None:
    valid = "<|action_start|> 10 -20 2 ; W ; None ; Shift W ; None ; None ; LMB <|action_end|>"
    assert parse_action_token(valid, strict=True).dx == 10

    # Missing delimiters
    with pytest.raises(ValueError):
        parse_action_token("10 -20 2 ; W ; None ; None ; None ; None ; None", strict=True)
    # Trailing garbage
    with pytest.raises(ValueError):
        parse_action_token(valid + " extra", strict=True)
    # Unknown key
    with pytest.raises(ValueError):
        parse_action_token(
            "<|action_start|> 0 0 0 ; F10 ; None ; None ; None ; None ; None <|action_end|>",
            strict=True,
        )
    # Out-of-range int32 dx
    with pytest.raises(ValueError):
        parse_action_token(
            f"<|action_start|> {2**31 + 5} 0 0 ; None ; None ; None ; None ; None ; None <|action_end|>",
            strict=True,
        )
    # Out-of-range wheel dz
    with pytest.raises(ValueError):
        parse_action_token(
            "<|action_start|> 0 0 5000 ; None ; None ; None ; None ; None ; None <|action_end|>",
            strict=True,
        )


def test_subticks_aggregation_and_window_replay_sum() -> None:
    subticks = [
        SubTick(t_monotonic=i / 30.0, dx=10 + i, dy=-2, dz=(1 if i == 2 else 0), keys=("W",))
        for i in range(6)
    ]
    token = format_subticks_as_action_token(subticks)
    parsed = parse_action_token(token, strict=True)
    assert parsed.dx == sum(st.dx for st in subticks)
    assert parsed.dy == sum(st.dy for st in subticks)
    assert parsed.dz == 1


def test_win32_argtypes_restype_and_struct_sizes() -> None:
    if sys.platform == "win32" and ctypes.sizeof(ctypes.c_void_p) == 8:
        assert ctypes.sizeof(INPUT) == 40
        assert ctypes.sizeof(WNDCLASSEXW) == 80
        assert ctypes.sizeof(RAWINPUTDEVICE) == 16
        assert ctypes.sizeof(RAWINPUTHEADER) == 24
        assert ctypes.sizeof(RAWMOUSE) == 24
        assert ctypes.sizeof(RAWINPUT_MOUSE_PACKET) == 48
        assert ctypes.sizeof(MOUSEINPUT) == 32
        assert ctypes.sizeof(KEYBDINPUT) == 24
        assert ctypes.sizeof(HARDWAREINPUT) == 8
        assert ctypes.sizeof(_DATA_BLOB) == 16

    # Verify F-04 Win32 x64 ABI signatures
    for fn_name in (
        "GetAsyncKeyState",
        "SendInput",
        "RegisterRawInputDevices",
        "GetRawInputData",
        "DefWindowProcW",
        "CreateWindowExW",
        "RegisterClassExW",
        "UnregisterClassW",
        "DestroyWindow",
        "PostMessageW",
        "GetMessageW",
        "TranslateMessage",
        "DispatchMessageW",
        "PostQuitMessage",
        "SystemParametersInfoW",
        "GetParent",
        "GetWindowLongW",
        "SetWindowLongW",
        "SetWindowPos",
        "SetWindowDisplayAffinity",
        "GetSystemMetrics",
    ):
        fn = getattr(user32, fn_name)
        assert fn.argtypes is not None, f"user32.{fn_name} missing argtypes"

    assert user32.GetParent.restype is wintypes.HWND
    assert kernel32.GetModuleHandleW.argtypes is not None
    assert kernel32.SetConsoleCtrlHandler.argtypes is not None
    if dwmapi is not None and hasattr(dwmapi, "DwmSetWindowAttribute"):
        assert dwmapi.DwmSetWindowAttribute.argtypes is not None
    if shcore is not None and hasattr(shcore, "SetProcessDpiAwareness"):
        assert shcore.SetProcessDpiAwareness.argtypes is not None

    from echosight import config as cfg_mod

    if cfg_mod._crypt32 is not None and cfg_mod._kernel32 is not None:
        assert cfg_mod._crypt32.CryptProtectData.argtypes is not None
        assert cfg_mod._crypt32.CryptUnprotectData.argtypes is not None
        assert cfg_mod._kernel32.LocalFree.argtypes is not None


def test_win32_input_struct_size_and_injector_state() -> None:
    assert "F9" not in KEY_BY_NAME
    assert "F10" not in KEY_BY_NAME
    assert "F1" in KEY_BY_NAME
    assert "Grave" in KEY_BY_NAME

    injector = InputInjector(dry_run=True)
    try:
        count = injector.apply_tick(15, -3, 0, ("Shift", "W"))
        assert count == 3
        assert injector.held_keys == frozenset({"Shift", "W"})

        count = injector.apply_tick(0, 0, 0, ("W", "LMB"))
        assert count == 2
        assert injector.held_keys == frozenset({"W", "LMB"})

        released = injector.release_all()
        assert released == 2
        assert injector.held_keys == frozenset()
    finally:
        injector.close()


def test_input_injector_partial_send_and_thread_safety(monkeypatch) -> None:
    """F-03: Failed key-downs are not committed; failed key-ups remain in _held for retry."""
    send_results: list[int] = [2, 1, 0, 2]

    def _fake_dispatch(events):
        return send_results.pop(0) if send_results else len(events)

    monkeypatch.setattr(InputInjector, "_dispatch", staticmethod(_fake_dispatch))

    inj = InputInjector(dry_run=False)
    try:
        # 3 staged events: mouse move + press Shift + press W; only 2 accepted -> Shift held, W NOT held
        sent = inj.apply_tick(5, 0, 0, ("Shift", "W"))
        assert sent == 2
        assert inj.last_dispatch_shortfall == 1
        assert inj.held_keys == frozenset({"Shift"})

        # Next tick: release Shift (0), press A (1) -> only 1 accepted -> Shift released, A NOT held
        sent = inj.apply_tick(0, 0, 0, ("A",))
        assert sent == 1
        assert inj.held_keys == frozenset()

        # Press W and Space (accept all via fallback)
        send_results.clear()
        inj.apply_tick(0, 0, 0, ("W", "Space"))
        assert inj.held_keys == frozenset({"W", "Space"})

        # Partial release_all returning 0 must KEEP both W and Space in held_keys
        send_results.extend([0, 1, 1])
        assert inj.release_all() == 0
        assert inj.last_dispatch_shortfall == 2
        assert inj.held_keys == frozenset({"W", "Space"})

        # Retry releases 1 ("Space"), keeps "W"
        assert inj.release_all() == 1
        assert inj.held_keys == frozenset({"W"})

        # Final retry releases "W"
        assert inj.release_all() == 1
        assert inj.held_keys == frozenset()
    finally:
        inj.close()

    # Concurrent stress test: apply_tick vs release_all_active_injectors
    monkeypatch.setattr(InputInjector, "_dispatch", staticmethod(lambda ev: len(ev)))
    inj2 = InputInjector(dry_run=False)
    errors: list[Exception] = []

    def _writer() -> None:
        try:
            for i in range(200):
                keys = ("W", "Shift") if i % 2 == 0 else ("A",)
                inj2.apply_tick(1, -1, 0, keys)
        except Exception as exc:
            errors.append(exc)

    def _releaser() -> None:
        try:
            for _ in range(200):
                release_all_active_injectors(force_os_poll=False)
        except Exception as exc:
            errors.append(exc)

    t1 = threading.Thread(target=_writer)
    t2 = threading.Thread(target=_releaser)
    t1.start()
    t2.start()
    t1.join()
    t2.join()
    inj2.close()
    assert not errors
    assert inj2.held_keys == frozenset()


def test_raw_mouse_listener_lifecycle_restart_and_gc_loop() -> None:
    """F-02: 20x create/start/stop/GC loop + restart on same instance without UAF or leak."""
    listener = RawMouseListener()
    listener.start()
    try:
        dx, dy, dz = listener.pop_deltas()
        assert isinstance(dx, int) and isinstance(dy, int) and isinstance(dz, int)
        second = RawMouseListener()
        with pytest.raises(RuntimeError):
            second.start()
    finally:
        listener.stop()

    # Restart on the SAME instance
    listener.start()
    listener.stop()

    # 20x lifecycle + GC stress
    for _ in range(20):
        inst = RawMouseListener()
        inst.start()
        inst.stop()
        del inst
        gc.collect()
    assert not RawMouseListener.is_any_active()


def test_stereo_folddown_all_channel_layouts_and_rms() -> None:
    """F-15: Explicit 1..8+ch fold-down symmetry, no clipping, and >8ch warning."""
    # 8ch all-12000 must not clip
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

    # 3ch (2.1): LFE must be symmetric across L and R
    pcm3 = np.zeros((64, 3), dtype=np.int16)
    pcm3[:, 2] = 12000  # LFE only
    st3 = fold_to_stereo_int16(pcm3, channels=3)
    assert np.array_equal(st3[:, 0], st3[:, 1])
    assert int(st3[0, 0]) == 4000

    # 5ch (5.0): equal signal across all channels -> strictly symmetric L/R
    pcm5 = np.full((64, 5), 10000, dtype=np.int16)
    st5 = fold_to_stereo_int16(pcm5, channels=5)
    assert np.array_equal(st5[:, 0], st5[:, 1])
    assert 9900 <= int(st5[0, 0]) <= 10100

    # 7ch (6.1): Back Center (ch 6) folds symmetrically into both L and R
    pcm7 = np.zeros((64, 7), dtype=np.int16)
    pcm7[:, 6] = 10000
    st7 = fold_to_stereo_int16(pcm7, channels=7)
    assert np.array_equal(st7[:, 0], st7[:, 1])
    assert int(st7[0, 0]) > 2000

    # 1, 2, 4, 6, 10 channels all succeed cleanly
    for ch in (1, 2, 4, 6, 10):
        arr = np.full((32, ch), 8000, dtype=np.int16)
        out = fold_to_stereo_int16(arr, channels=ch)
        assert out.shape == (32, 2)


def test_audio_recorder_single_writer_lag_bounded_pad_and_rollover(tmp_path: Path) -> None:
    """F-01 & F-15: Lagged chunks never push timeline forward permanently; rollover splits cleanly."""
    wav_path = tmp_path / "audio_stereo.wav"
    rec = WasapiLoopbackRecorder(wav_path, channel_mode="stereo", max_wav_bytes=80_000)
    info = AudioDeviceInfo(index=0, name="Mock", channels=2, sample_rate=48000)
    rec._device_info = info
    rec._out_channels = 2
    rec._open_wav_segment(wav_path, info.sample_rate, start_frame=0)
    rec._start_mono = 1000.0
    threshold = int(info.sample_rate * rec.SILENCE_GAP_THRESHOLD_S)

    chunk_frames = 1024
    tone = np.full((chunk_frames, 2), 5000, dtype=np.int16).tobytes()

    # Simulate 5 normal chunks, then 150 ms silence gap, then an overlapping late packet
    t = 1000.0
    for i in range(5):
        t = 1000.0 + (i + 1) * (chunk_frames / 48000.0)
        rec._process_chunk(info, tone, chunk_frames, t, threshold)

    # Call pad_silence_to_now() from outside — must NOT write to WAV
    before_frames = rec.current_sample_index()
    idx_query = rec.pad_silence_to_now(now_mono=1001.0)
    assert idx_query == 48000
    assert rec.current_sample_index() == before_frames

    # Now a real chunk arrives after a 1.0 s gap -> bounded silence pad fills gap cleanly
    rec._process_chunk(info, tone, chunk_frames, 1001.0 + chunk_frames / 48000.0, threshold)
    assert rec.silence_padded_frames > 0
    written_after_gap = rec.current_sample_index()
    assert abs(written_after_gap - (48000 + chunk_frames)) <= 2

    # Late backlogged packet from earlier timestamp (t=1000.5) must be trimmed/dropped, NOT shift timeline forward!
    rec._process_chunk(info, tone, chunk_frames, 1000.5, threshold)
    assert rec.current_sample_index() == written_after_gap

    # Verify rollover created >1 segment because 1s stereo @ 48kHz = 192KB > 80KB limit
    with rec._lock:
        if rec._wav is not None:
            rec._wav.close()
            rec._wav = None
    assert len(rec.segments) >= 2


def test_antialias_lowpass_attenuates_10khz_tone() -> None:
    """F-09: Sample-rate-adaptive FIR achieves >50 dB stopband attenuation across 44.1–192 kHz."""
    for sr in (44100, 48000, 96000, 192000):
        t = np.arange(int(sr * 0.2), dtype=np.float64) / sr

        # Stopband checks: 9 kHz and 10 kHz must be attenuated by >50 dB
        for stop_hz in (9000.0, 10000.0):
            tone = (np.sin(2.0 * np.pi * stop_hz * t) * 20000.0).astype(np.int16)
            stereo = np.stack([tone, tone], axis=1)
            down = stereo_to_mono_16khz(stereo, src_sample_rate=sr, target_sample_rate=16000, target_duration_ms=200)
            in_rms = float(np.sqrt(np.mean(tone.astype(np.float64) ** 2)))
            out_rms = float(np.sqrt(np.mean(down[160:-160].astype(np.float64) ** 2)))
            atten_db = 20.0 * float(np.log10(max(out_rms, 1e-6) / in_rms))
            assert atten_db < -50.0, f"sr={sr} f={stop_hz}: atten={atten_db:.1f} dB"

        # Passband check: 5 kHz droop must be < 1.5 dB
        pass_tone = (np.sin(2.0 * np.pi * 5000.0 * t) * 20000.0).astype(np.int16)
        stereo_p = np.stack([pass_tone, pass_tone], axis=1)
        down_p = stereo_to_mono_16khz(stereo_p, src_sample_rate=sr, target_sample_rate=16000, target_duration_ms=200)
        in_rms_p = float(np.sqrt(np.mean(pass_tone.astype(np.float64) ** 2)))
        out_rms_p = float(np.sqrt(np.mean(down_p[160:-160].astype(np.float64) ** 2)))
        droop_db = 20.0 * float(np.log10(max(out_rms_p, 1e-6) / in_rms_p))
        assert droop_db > -1.5, f"sr={sr} 5 kHz passband droop={droop_db:.2f} dB"


def test_config_store_and_api_key_security(tmp_path: Path, monkeypatch) -> None:
    """F-06, F-11, F-12: Fail-closed DPAPI, local env scoping, URL checks, atomic load/save & corrupt backup."""
    cfg_path = tmp_path / "echosight_config.json"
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

    loaded = store.load()
    assert loaded.setup_completed is True
    assert loaded.provider_mode == "openai_compatible"
    assert loaded.api_key == ""

    # Cloud env var resolves in openai_compatible mode
    monkeypatch.setenv("ECHOSIGHT_API_KEY", "sk-from-env")
    monkeypatch.delenv("ECHOSIGHT_LOCAL_API_KEY", raising=False)
    url, model, key = loaded.resolve_active_endpoint()
    assert url == "https://api.example.com/v1"
    assert model == "custom-model"
    assert key == "sk-from-env"

    # F-11: ECHOSIGHT_API_KEY must NEVER leak into local mode
    local_only = HubSettings(provider_mode="local", local_api_key="")
    _lu, _lm, lk = local_only.resolve_active_endpoint()
    assert lk == ""
    monkeypatch.setenv("ECHOSIGHT_LOCAL_API_KEY", "local-env-token")
    assert local_only.resolve_active_endpoint()[2] == "local-env-token"

    # F-11: Custom env var name does NOT fall back to OPENAI_API_KEY
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-default")
    custom_env = HubSettings(
        provider_mode="openai_compatible",
        api_key="",
        api_key_env_var="MY_CUSTOM_API_KEY",
    )
    assert custom_env.resolve_active_endpoint()[2] == ""

    # F-11: URL validation & redaction
    with pytest.raises(ValueError):
        validate_endpoint_url("file:///C:/Windows/win.ini")
    norm, insecure = validate_endpoint_url("http://127.0.0.1:8080/v1/")
    assert norm == "http://127.0.0.1:8080/v1" and not insecure
    _, insecure_remote = validate_endpoint_url("http://remote.example.com/v1")
    assert insecure_remote is True
    assert redact_url("https://user:pass@api.example.com:8443/v1/models?key=secret") == "https://api.example.com:8443/v1/models"

    # DPAPI encryption round-trip when persisted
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
    assert reloaded.resolve_active_endpoint()[2] == "local-token-123"

    # F-06: Fail closed when CryptProtectData returns 0 (plaintext must NEVER be written)
    from echosight import config as cfg_mod

    if cfg_mod._crypt32 is not None:
        monkeypatch.setattr(cfg_mod._crypt32, "CryptProtectData", lambda *a, **kw: 0)
        with pytest.raises(RuntimeError):
            protect_secret("sk-must-not-leak")
        bad_cfg = HubSettings(api_key="sk-must-not-leak", store_api_key_in_config=True)
        with pytest.raises(RuntimeError):
            store.save(bad_cfg)
        assert "sk-must-not-leak" not in cfg_path.read_text(encoding="utf-8")

    # F-12: JSON null secret, clamping, and corrupt/non-dict backup
    cfg_path.write_text(
        json.dumps({"api_key": None, "jpeg_quality": 999, "overlay_opacity": 0.01, "monitor_idx": -5}),
        encoding="utf-8",
    )
    clamped = store.load()
    assert clamped.api_key == ""
    assert clamped.jpeg_quality == 100
    assert clamped.overlay_opacity == 0.20
    assert clamped.monitor_idx == 0

    cfg_path.write_text("[1, 2, 3]", encoding="utf-8")
    recovered = store.load()
    assert isinstance(recovered, HubSettings)
    assert (tmp_path / "echosight_config.json.corrupt.bak").exists()


def test_safe_disk_usage_and_default_data_root_fallback(monkeypatch) -> None:
    """F-17: Unready drive / OSError falls back cleanly to ~/EchoSightData."""
    import shutil

    def _boom(_path):
        raise OSError("Device not ready")

    monkeypatch.setattr(shutil, "disk_usage", _boom)
    assert safe_disk_usage_gb(Path("D:\\")) is None
    assert default_data_root() == Path.home() / "EchoSightData"


def test_telemetry_bus_pubsub() -> None:
    bus = TelemetryBus()
    received: list[TelemetrySnapshot] = []
    bus.subscribe(received.append)
    snap = TelemetrySnapshot(state="RECORDING", health="OK", windows=10, frames_written=10)
    bus.publish(snap)
    assert bus.latest() == snap
    assert len(received) == 1
    bus.unsubscribe(received.append)


def test_slugs_reserved_names_sorting_and_concurrent_session_dirs(tmp_path: Path) -> None:
    """F-14: Reserved device names, long slugs, natural _99/_100 sorting, concurrent atomic mkdir."""
    assert sanitize_slug("CON") == "game_CON"
    assert sanitize_slug("nul") == "game_nul"
    assert sanitize_slug("AUX") == "game_AUX"
    assert sanitize_slug("com1") == "game_com1"
    assert len(sanitize_slug("a" * 200)) <= 40
    assert sanitize_slug("../../outside") == "outside"

    # Concurrent atomic build_session_dir
    created: list[Path] = []
    lock = threading.Lock()

    def _mk() -> None:
        p = build_session_dir(tmp_path / "conc", game="Palworld", tag="combat")
        with lock:
            created.append(p)

    threads = [threading.Thread(target=_mk) for _ in range(10)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    assert len({p.name for p in created}) == 10

    # Natural sorting: _100 must sort newer than _99
    raw_sort = tmp_path / "sort_test"
    for idx in (98, 99, 100):
        sdir = raw_sort / "Palworld" / f"2026-12-18_palworld_exploration_{idx:02d}"
        sdir.mkdir(parents=True)
        (sdir / "ticks.jsonl").write_text("", encoding="utf-8")
        (sdir / "meta.json").write_text(json.dumps({"game": "Palworld"}), encoding="utf-8")
    sessions = list_recent_sessions(raw_sort)
    assert sessions[0].stamp.endswith("_100")
    assert sessions[1].stamp.endswith("_99")
    disc = discover_sessions(raw_sort)
    assert disc[-1].name.endswith("_100")


def test_streaming_format_dataset_security_cancel_corrupt_and_unicode(tmp_path: Path) -> None:
    """F-05, F-14, F-15, F-16: Path traversal containment, no slug dup, cancel preserves manifest, corrupt JSONL, 24-bit WAV, Unicode path."""
    unicode_root = tmp_path / "José_测试"
    raw_session = unicode_root / "raw" / "Schedule_I" / "2026-12-18_schedule_i_exploration_01"
    (raw_session / "frames").mkdir(parents=True)

    frame = np.zeros((1440, 2560, 3), dtype=np.uint8)
    frame[:, :, 1] = 128
    ok, enc = cv2.imencode(".jpg", frame)
    assert ok
    (raw_session / "frames" / "000000.jpg").write_bytes(enc.tobytes())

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

    (raw_session / "meta.json").write_text(json.dumps({"game": "Schedule I"}), encoding="utf-8")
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
    # Append a truncated/corrupt tail line to verify F-16 tolerance
    (raw_session / "ticks.jsonl").write_text(
        json.dumps(row) + "\n{truncated_json_tail\n", encoding="utf-8"
    )

    raw_loaded = load_replay_subticks(raw_session, use_window_deltas=False)
    win_loaded = load_replay_subticks(raw_session, use_window_deltas=True)
    assert len(raw_loaded) == 6
    assert len(win_loaded) == 6
    assert sum(s.dx for s in win_loaded) == 30
    assert sum(s.dy for s in win_loaded) == -6

    progress_events: list[tuple[int, int, str]] = []
    out_dir = unicode_root / "formatted" / "control"
    manifest = format_dataset(
        raw_dir=unicode_root / "raw",
        out_dir=out_dir,
        on_progress=lambda i, t, msg: progress_events.append((i, t, msg)),
    )
    assert len(progress_events) == 1
    lines = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 1
    rec = lines[0]
    assert rec["action_token"] == action_token
    # F-05: No duplicated Schedule I prefix
    assert rec["session_id"] == "2026-12-18_schedule_i_exploration_01"

    raw_img_bytes = np.fromfile(str(out_dir / rec["image"]), dtype=np.uint8)
    out_img = cv2.imdecode(raw_img_bytes, cv2.IMREAD_COLOR)
    assert out_img is not None
    assert out_img.shape[:2] == (720, 1280)

    out_audio, out_sr = read_wav_int16(out_dir / rec["audio"])
    assert out_sr == 16000
    assert out_audio.shape == (3200, 1)
    assert int(np.mean(out_audio)) == 2000

    # F-16: Cancelling mid-run preserves previous dataset.jsonl intact
    prev_manifest = manifest.read_text(encoding="utf-8")
    cancel_ev = threading.Event()
    cancel_ev.set()
    format_dataset(raw_dir=unicode_root / "raw", out_dir=out_dir, cancel_event=cancel_ev)
    assert manifest.read_text(encoding="utf-8") == prev_manifest
    assert not (out_dir / "dataset.jsonl.tmp").exists()

    # F-05: Malicious path traversal in meta["game"] stays inside out_root
    trav_session = tmp_path / "raw_trav" / "evil" / "2026-12-18_run_01"
    (trav_session / "frames").mkdir(parents=True)
    (trav_session / "frames" / "000000.jpg").write_bytes(enc.tobytes())
    (trav_session / "meta.json").write_text(json.dumps({"game": "../../outside"}), encoding="utf-8")
    (trav_session / "ticks.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    trav_out = tmp_path / "trav_out"
    trav_manifest = format_dataset(raw_dir=tmp_path / "raw_trav", out_dir=trav_out)
    trav_rec = json.loads(trav_manifest.read_text(encoding="utf-8").splitlines()[0])
    assert (trav_out / trav_rec["image"]).resolve().is_relative_to(trav_out.resolve())
    assert not (tmp_path / "outside").exists()

    # F-16: Invalid target width/height rejected
    with pytest.raises(ValueError):
        format_dataset(raw_dir=unicode_root / "raw", out_dir=out_dir, width=0, height=720)

    # F-16: 24-bit WAV rejected with explicit ValueError
    wav24_sess = tmp_path / "raw_24bit" / "g" / "s1"
    (wav24_sess / "frames").mkdir(parents=True)
    (wav24_sess / "frames" / "000000.jpg").write_bytes(enc.tobytes())
    (wav24_sess / "ticks.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    with wave.open(str(wav24_sess / "audio_stereo.wav"), "wb") as wf24:
        wf24.setnchannels(2)
        wf24.setsampwidth(3)
        wf24.setframerate(48000)
        wf24.writeframes(bytes(2 * 3 * 100))
    with pytest.raises(ValueError, match="16-bit"):
        format_dataset(raw_dir=tmp_path / "raw_24bit", out_dir=tmp_path / "out_24bit")


def test_hotkey_idle_edge_and_replay_finite_validation(tmp_path: Path, monkeypatch) -> None:
    """F-19: IDLE F10 edge-triggers once per press; ReplayService rejects inf/nan."""
    from echosight import win32_input

    state = {0x78: False, 0x79: False}
    monkeypatch.setattr(win32_input, "is_vk_down", lambda vk: state.get(vk, False))

    watcher = HotkeyWatcher(debounce_s=0.0)
    assert watcher.poll_idle() == (False, False)
    state[0x79] = True
    assert watcher.poll_idle() == (False, True)
    # Holding F10 while idle must NOT re-trigger edge on subsequent polls
    assert watcher.poll_idle() == (False, False)
    state[0x79] = False
    assert watcher.poll_idle() == (False, False)

    replayer = ReplayService()
    cfg = CaptureConfig()
    with pytest.raises(ValueError):
        replayer.start(tmp_path, cfg, countdown_s=float("inf"), mouse_scale=1.0)
    with pytest.raises(ValueError):
        replayer.start(tmp_path, cfg, countdown_s=1.0, mouse_scale=float("nan"))


def test_online_safety_guard_detection_and_false_positive_filter() -> None:
    """Pure user-mode Last-Chance Safety Guard catches online games/anti-cheat without editor/browser false positives."""
    # Active anti-cheat + protected game processes
    hits = scan_for_protected_activity(
        process_names=["explorer.exe", "EasyAntiCheat_EOS.exe", "helldivers2.exe", "Palworld.exe"],
        window_titles=[
            "EchoSight // Control Hub",
            "Helldivers 2 - Google Chrome",
            "GEMINI.md - Visual Studio Code",
            "Palworld",
        ],
    )
    matched_kinds = {(h.kind, h.source) for h in hits}
    assert ("anti_cheat", "process") in matched_kinds
    assert ("protected_game", "process") in matched_kinds
    # Browser/VS Code/EchoSight titles must NOT produce window hits
    assert all(h.source != "window" for h in hits)

    # Real game window title triggers even if executable name is unfamiliar
    win_hits = scan_for_protected_activity(
        process_names=["custom_launcher.exe"],
        window_titles=["ARC Raiders"],
    )
    assert len(win_hits) == 1
    assert win_hits[0].source == "window"
    assert win_hits[0].matched == "ARC Raiders"

    # Single-player offline titles + idle Vanguard tray stay completely clear
    clean_hits = scan_for_protected_activity(
        process_names=["explorer.exe", "vgtray.exe", "steam.exe", "Palworld-Win64-Shipping.exe", "Schedule I.exe"],
        window_titles=["Palworld", "Schedule I", "EchoSight // Control Hub"],
    )
    assert clean_hits == []

    # Expanded anti-cheat binaries (Denuvo, active Vanguard, EAC Steam bootstrapper, NEAC, Zakynthos, XIGNCODE3, ACE, FACEIT)
    for ac_bin in (
        "denuvo-anti-cheat-update-service.exe",
        "start_protected_game.exe",
        "beservice_x64.exe",
        "vgc.exe",
        "vgm.exe",
        "neacclient.exe",
        "zksvc.exe",
        "ucldr_battlegrounds_gl.exe",
        "xxd-0.xem",
        "sguardupdate64.exe",
        "ace-service64.exe",
        "faceitservice.exe",
    ):
        ac_hits = scan_for_protected_activity(process_names=[ac_bin], window_titles=[])
        assert len(ac_hits) == 1 and ac_hits[0].kind == "anti_cheat", f"Missed {ac_bin}"
        assert has_anticheat_match(ac_hits) is True

    # Active SCM service check (driver-only RICOCHET & NepsKernel) + ignore override
    svc_hits = scan_for_protected_activity(
        process_names=[],
        window_titles=[],
        running_services=["atvi-randgrid_sr", "NEPKernel"],
    )
    assert len(svc_hits) == 2
    assert all(h.kind == "anti_cheat" and h.source == "service" for h in svc_hits)
    assert has_anticheat_match(svc_hits) is True
    assert (
        scan_for_protected_activity(
            process_names=[],
            window_titles=[],
            running_services=["atvi-randgrid_sr"],
            ignored_entries=["service:atvi-randgrid_sr"],
        )
        == []
    )
    # Smoke-test read-only live SCM query (must not raise)
    assert isinstance(list_running_anticheat_services(), list)

    # Game name input-box check & custom blocklist
    assert check_game_name_safety("Helldivers 2") is not None
    assert check_game_name_safety("Palworld") is None
    custom_hits = scan_for_protected_activity(
        process_names=["my_online_mmo.exe"],
        window_titles=[],
        custom_blocklist=["my_online_mmo.exe"],
    )
    assert len(custom_hits) == 1
    assert custom_hits[0].kind == "custom_blocklist"
    assert has_anticheat_match(hits) is True
    assert has_anticheat_match(custom_hits) is False

    # Watchlist helper + ignored built-in entry override
    full_watchlist = get_effective_watchlist(custom_blocklist=["custom_game.exe"])
    assert any(e.key == "easyanticheat_eos.exe" and e.category == "anti_cheat" for e in full_watchlist)
    assert any(e.key == "helldivers2.exe" and e.category == "protected_game" for e in full_watchlist)
    assert any(e.key == "custom_game.exe" and e.category == "custom" for e in full_watchlist)

    filtered_watchlist = get_effective_watchlist(ignored_entries=["helldivers2.exe", "easyanticheat_eos.exe"])
    assert all(e.key not in ("helldivers2.exe", "easyanticheat_eos.exe") for e in filtered_watchlist)
    ignored_hits = scan_for_protected_activity(
        process_names=["helldivers2.exe", "EasyAntiCheat_EOS.exe"],
        window_titles=["Helldivers 2"],
        ignored_entries=["helldivers2.exe", "easyanticheat_eos.exe"],
    )
    assert ignored_hits == []


def test_hub_app_overlay_post_ui_and_wizard_safety_gate(tmp_path: Path) -> None:
    """F-07, F-25: post_ui main-thread dispatch, SetupWizard unchecked safety gate, theme switch."""
    import customtkinter as ctk

    from echosight.hub.app import EchoSightHubApp
    from echosight.hub.setup_wizard import SetupWizard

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
        app = EchoSightHubApp(root, config_store=store, launch_wizard=False, enable_safety_monitor=False)
        deadline = time.perf_counter() + 2.0
        while time.perf_counter() < deadline and not app.recorder_tab.tree.get_children():
            app._poll_ui_queue()
            time.sleep(0.01)
        assert len(app.recorder_tab.tree.get_children()) == 1

        # ES-18: Treeview group iid collision ("a_b","c") vs ("a","b_c") must not raise TclError
        from echosight.services.recorder_service import SessionSummary

        app.recorder_tab._sessions = [
            SessionSummary(tmp_path / "s1", "a_b", "c", "2026-12-18_a_b_c_01", 10.0, 50, 50, 1.0, "1280x720", date="2026-12-18"),
            SessionSummary(tmp_path / "s2", "a", "b_c", "2026-12-18_a_b_c_02", 20.0, 100, 100, 2.0, "1280x720", date="2026-12-18"),
        ]
        app.recorder_tab._dataset_stats = summarize_sessions(app.recorder_tab._sessions)
        app.recorder_tab.view_mode_var.set("By Game / Task / Date")
        app.recorder_tab._render_sessions_view()
        assert len(app.recorder_tab.tree.get_children()) == 2
        app.recorder_tab.view_mode_var.set("Flat")
        app.overlay.update_telemetry(TelemetrySnapshot(state="RECORDING", health="OK", frames_written=5))

        # F-07: post_ui executes background-posted callback on main thread
        ran_on: list[int] = []
        bg = threading.Thread(target=lambda: app.post_ui(lambda: ran_on.append(threading.get_ident())))
        bg.start()
        bg.join()
        app._poll_ui_queue()
        assert ran_on == [threading.get_ident()]

        # F-25: SetupWizard safety checkbox starts unchecked and disables Next/Skip until checked
        wiz = SetupWizard(root, app.settings, on_complete=lambda _s: None, post_ui=app.post_ui)
        assert wiz.safety_ack_var.get() is False
        assert wiz.safety_guard_var.get() is True
        assert wiz.auto_exit_ac_var.get() is True
        assert wiz.btn_next.cget("state") == "disabled"
        assert wiz.btn_skip.cget("state") == "disabled"
        wiz.safety_ack_var.set(True)
        wiz._sync_nav_buttons()
        assert wiz.btn_next.cget("state") == "normal"
        # Destroy wizard BEFORE queued callback runs -> zero TclError
        wiz._schedule_ui(lambda: wiz.step_subtitle.configure(text="should not crash"))
        wiz.destroy()
        app._poll_ui_queue()

        # Verify SettingsTab watchlist dropdown add & restore
        app.settings_tab.custom_watch_var.set("my_test_mmo.exe")
        app.settings_tab._add_custom_watchlist()
        assert "my_test_mmo.exe" in app.settings.online_safety_custom_blocklist
        assert any(e.key == "my_test_mmo.exe" for e in app.settings_tab._watchlist_entries)
        app.settings.online_safety_ignored_entries.append("helldivers2.exe")
        app.settings_tab._refresh_watchlist_dropdown()
        assert app.settings_tab.btn_restore_watch.cget("state") == "normal"
        app.settings_tab._restore_default_watchlist()
        assert app.settings.online_safety_ignored_entries == []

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


def test_variable_capture_resolution_writer_and_unicode(tmp_path: Path) -> None:
    """F-13, F-14: Resize writer with Unicode destination path and clean stop."""
    assert parse_resolution("native") is None
    assert parse_resolution("1920x1080") == (1920, 1080)
    assert parse_resolution("1280x720") == (1280, 720)

    writer = AsyncFrameWriter(jpeg_quality=85, target_size=(1280, 720))
    writer.start()
    out_file = tmp_path / "José_测试" / "resized.jpg"
    src = np.zeros((1440, 2560, 3), dtype=np.uint8)
    writer.enqueue(out_file, src)
    writer.stop()

    raw_bytes = np.fromfile(str(out_file), dtype=np.uint8)
    saved = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)
    assert saved is not None
    assert saved.shape[:2] == (720, 1280)
    assert writer.error_count == 0


def test_session_tag_auto_numbering_and_dbfs_meter(tmp_path: Path) -> None:
    assert rms_to_meter_level(0.0) == 0.0
    assert rms_to_meter_level(0.018) > 0.35
    assert rms_to_meter_level(0.5) > 0.90

    d1 = build_session_dir(tmp_path, game="Palworld", tag="combat")
    d1.mkdir(parents=True, exist_ok=True)
    d2 = build_session_dir(tmp_path, game="Palworld", tag="combat")
    assert d1.name.endswith("_palworld_combat_01")
    assert d2.name.endswith("_palworld_combat_02")
    # Verify Game / Task / YYYY-MM-DD / session hierarchy
    assert d1.parent.parent.name == "combat"
    assert d1.parent.parent.parent.name == "Palworld"
    assert d1.name.startswith(d1.parent.name + "_")


def test_dataset_stats_format_duration_and_reorganize_sessions(tmp_path: Path) -> None:
    assert format_duration(8.4) == "8.4s"
    assert format_duration(45.2) == "45s"
    assert format_duration(45.2, compact=True) == "45.2s"
    assert format_duration(125.0) == "2m 05s"
    assert format_duration(3665.0) == "1h 01m 05s"

    raw_root = tmp_path / "raw"
    # Legacy flat layout sessions
    s1 = raw_root / "Palworld" / "2026-12-17_palworld_exploration_01"
    s2 = raw_root / "Palworld" / "2026-12-18_palworld_combat_01"
    s3 = raw_root / "Minecraft" / "2026-12-18_minecraft_exploration_01"
    for sdir, meta in (
        (s1, {"game": "Palworld", "tag": "exploration", "duration_s": 600.0, "windows_recorded": 3000}),
        (s2, {"game": "Palworld", "tag": "combat", "duration_s": 300.0, "windows_recorded": 1500}),
        (s3, {"game": "Minecraft", "tag": "exploration", "duration_s": 100.0, "windows_recorded": 500}),
    ):
        sdir.mkdir(parents=True)
        (sdir / "ticks.jsonl").write_text("", encoding="utf-8")
        (sdir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")

    # Dry-run should plan 3 moves without touching disk
    dry = reorganize_sessions(raw_root, dry_run=True)
    assert len(dry.moved) == 3
    assert s1.exists()

    # Actual reorganize moves into <Game>/<task>/<YYYY-MM-DD>/<full_stamp>
    res = reorganize_sessions(raw_root, dry_run=False)
    assert len(res.moved) == 3
    assert not res.skipped
    assert (raw_root / "Palworld" / "exploration" / "2026-12-17" / "2026-12-17_palworld_exploration_01" / "ticks.jsonl").exists()
    assert (raw_root / "Palworld" / "combat" / "2026-12-18" / "2026-12-18_palworld_combat_01" / "ticks.jsonl").exists()
    assert (raw_root / "Minecraft" / "exploration" / "2026-12-18" / "2026-12-18_minecraft_exploration_01" / "ticks.jsonl").exists()

    # Idempotent second run
    res2 = reorganize_sessions(raw_root, dry_run=False)
    assert len(res2.moved) == 0
    assert res2.already_organized == 3

    # Verify list_recent_sessions + summarize_sessions totals & percentages
    sessions = list_recent_sessions(raw_root, limit=None)
    assert len(sessions) == 3
    stats = summarize_sessions(sessions)
    assert stats.total_duration_s == 1000.0
    assert stats.total_sessions == 3
    assert [(b.name, b.duration_s, b.pct_of_total) for b in stats.by_game] == [
        ("Palworld", 900.0, 90.0),
        ("Minecraft", 100.0, 10.0),
    ]
    assert [(b.name, b.duration_s, b.pct_of_total) for b in stats.by_task] == [
        ("exploration", 700.0, 70.0),
        ("combat", 300.0, 30.0),
    ]
    assert [(b.name, b.duration_s) for b in stats.by_game_task["Palworld"]] == [
        ("exploration", 600.0),
        ("combat", 300.0),
    ]
    assert [b.name for b in stats.by_date] == ["2026-12-18", "2026-12-17"]


def test_audit_es01_es02_injector_close_and_nonblocking_release(monkeypatch: pytest.MonkeyPatch) -> None:
    """ES-01, ES-02: close() retains injector on shortfall; non_blocking release never deadlocks."""
    from echosight.win32_input import (
        _ACTIVE_INJECTORS,
        _INJECTOR_REGISTRY_LOCK,
        InputInjector,
        release_all_active_injectors,
    )

    inj = InputInjector(dry_run=False)
    try:
        monkeypatch.setattr(inj, "_dispatch", lambda events: len(events))
        inj.apply_tick(0, 0, 0, ("W",))
        assert "W" in inj.held_keys

        # Simulate SendInput shortfall (0 accepted) during close()
        monkeypatch.setattr(inj, "_dispatch", lambda _events: 0)
        monkeypatch.setattr(InputInjector, "_dispatch", staticmethod(lambda _events: 0))
        inj.close()
        with _INJECTOR_REGISTRY_LOCK:
            assert inj in _ACTIVE_INJECTORS
        assert "W" in inj.held_keys

        # ES-02: Holding inj._lock on main thread must not deadlock non_blocking release
        with inj._lock:
            t0 = time.perf_counter()
            release_all_active_injectors(force_os_poll=False, non_blocking=True)
            assert (time.perf_counter() - t0) < 0.5

        # Restore dispatch -> subsequent release_all_active_injectors empties held_keys and unregisters
        monkeypatch.setattr(inj, "_dispatch", lambda events: len(events))
        sent = release_all_active_injectors(force_os_poll=False)
        assert sent >= 1
        assert len(inj.held_keys) == 0
        with _INJECTOR_REGISTRY_LOCK:
            assert inj not in _ACTIVE_INJECTORS
    finally:
        with _INJECTOR_REGISTRY_LOCK:
            _ACTIVE_INJECTORS.discard(inj)


def test_audit_es03_httpx_info_log_suppression(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """ES-03: configure_file_logging suppresses httpx/httpcore INFO URL credential logs."""
    import logging

    import httpx

    import echosight.hub.app as hub_app

    log_file = tmp_path / "echosight.log"
    monkeypatch.setattr(hub_app, "get_log_file_path", lambda: log_file)
    monkeypatch.setattr(hub_app, "_LOGGING_CONFIGURED", False)
    root_logger = logging.getLogger()
    orig_handlers = list(root_logger.handlers)
    try:
        hub_app.configure_file_logging()
        assert logging.getLogger("httpx").level >= logging.WARNING
        assert logging.getLogger("httpcore").level >= logging.WARNING

        transport = httpx.MockTransport(lambda _req: httpx.Response(200, json={"data": []}))
        with httpx.Client(transport=transport) as client:
            client.get("https://user:secretpass@example.com/v1/models?api_key=TOPSECRET")

        for h in root_logger.handlers:
            h.flush()
        content = log_file.read_text(encoding="utf-8") if log_file.exists() else ""
        assert "secretpass" not in content
        assert "TOPSECRET" not in content
    finally:
        for h in list(root_logger.handlers):
            if h not in orig_handlers:
                root_logger.removeHandler(h)
                h.close()


def test_audit_es04_safety_guard_window_title_precision() -> None:
    """ES-04: Anchored window filtering catches Operation/- Steam titles while ignoring browsers/EchoSight."""
    hits = scan_for_protected_activity(
        process_names=[],
        window_titles=[
            "Call of Duty: Black Ops - Operation Midnight",
            "Delta Force - Operation Black Hawk",
            "Helldivers 2 - Steam",
            "Helldivers 2 - Google Chrome",
            "GEMINI.md - Visual Studio Code",
            "EchoSight // Control Hub",
        ],
    )
    matched = {h.matched for h in hits}
    assert "Call of Duty" in matched
    assert "Delta Force" in matched
    assert "Helldivers 2" in matched
    assert len(hits) == 3


def test_audit_es05_es20_video_backoff_and_duplicate_dxgi_ts() -> None:
    """ES-05, ES-20: _grab_loop sleeps on None frames and preserves _last_frame_mono on duplicate dxgi_ts."""
    from echosight.capture_video import ScreenCapturer

    cap = ScreenCapturer()
    calls = 0

    class _NoneCam:
        is_capturing = False

        def get_latest_frame(self, with_timestamp: bool = False):
            nonlocal calls
            calls += 1
            return (None, None) if with_timestamp else None

    cap._camera = _NoneCam()
    cap._running = True
    cap._stop_event.clear()
    th = threading.Thread(target=cap._grab_loop, daemon=True)
    th.start()
    time.sleep(0.12)
    cap._stop_event.set()
    th.join(timeout=1.0)
    assert calls <= 30
    assert cap.is_capture_alive() is False

    # ES-20: Duplicate dxgi_ts does not overwrite _last_frame_mono
    frame = np.zeros((10, 10, 3), dtype=np.uint8)
    seq = iter([(frame, 100.0), (frame, 100.0), (frame, 100.2)])

    class _DupCam:
        is_capturing = True

        def get_latest_frame(self, with_timestamp: bool = False):
            try:
                return next(seq)
            except StopIteration:
                cap._stop_event.set()
                return (None, None)

    cap2 = ScreenCapturer()
    cap2._camera = _DupCam()
    cap2._running = True
    cap2._stop_event.clear()
    # Step manually by letting loop process first 2 then 3rd
    cap2._last_frame = frame
    cap2._last_frame_mono = 50.0
    cap2._last_dxgi_ts = 100.0
    cap2._frame_seq = 1
    # Simulate duplicate check directly via _grab_loop with 1 duplicate then stop
    dup_seq = iter([(frame, 100.0)])

    class _OneDupCam:
        is_capturing = True

        def get_latest_frame(self, with_timestamp: bool = False):
            try:
                return next(dup_seq)
            except StopIteration:
                cap2._stop_event.set()
                return (None, None)

    cap2._camera = _OneDupCam()
    cap2._grab_loop()
    assert cap2._last_frame_mono == 50.0
    assert cap2.last_frame_is_dup is True
    assert cap2.frame_seq == 1


def test_audit_es07_es08_es14_es15_formatter_dsp_and_robustness(tmp_path: Path) -> None:
    """ES-07, ES-08, ES-14, ES-15: Continuous FIR boundary, nested missing meta, 8ch fold, corrupt rows, WAV mismatch."""
    from echosight.format_dataset import _fir_tap_count, _SegmentedWavReader

    # ES-07: Boundary continuity on 48 kHz 1 kHz sine across two 200 ms windows
    sr = 48000
    t = np.arange(int(sr * 0.4), dtype=np.float64) / sr
    sine = np.round(20000.0 * np.sin(2.0 * np.pi * 1000.0 * t)).astype(np.int16)
    stereo = np.stack([sine, sine], axis=1)
    cont = stereo_to_mono_16khz(stereo, src_sample_rate=sr, target_sample_rate=16000, target_duration_ms=400)

    pad = _fir_tap_count(sr, 16000) // 2
    w0_raw = stereo[0 : 9600 + pad]
    w0 = stereo_to_mono_16khz(w0_raw, sr, 16000, 200, left_context=0, right_context=pad)
    w1_raw = stereo[9600 - pad : 19200]
    w1 = stereo_to_mono_16khz(w1_raw, sr, 16000, 200, left_context=pad, right_context=0)
    stitched = np.concatenate([w0, w1])
    boundary_diff = np.max(np.abs(stitched[3190:3210].astype(np.int32) - cont[3190:3210].astype(np.int32)))
    assert boundary_diff <= 2

    # ES-14: 8ch raw audio uses fold_to_stereo_int16 (not flat /8 dilution)
    ch8 = np.zeros((9600, 8), dtype=np.int16)
    ch8[:, 0] = 16000
    ch8[:, 1] = 16000
    mono_8ch = stereo_to_mono_16khz(ch8, src_sample_rate=48000, target_sample_rate=16000, target_duration_ms=200)
    assert float(np.mean(mono_8ch[100:-100])) > 4900.0

    # ES-08 & ES-15: Nested session without meta.json + corrupt window_idx rows
    sdir = tmp_path / "raw" / "Palworld" / "combat" / "2026-12-18" / "session_01"
    (sdir / "frames").mkdir(parents=True)
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    ok, enc = cv2.imencode(".jpg", img)
    assert ok
    (sdir / "frames" / "000000.jpg").write_bytes(enc.tobytes())
    with wave.open(str(sdir / "audio_stereo.wav"), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(48000)
        wf.writeframes(stereo[:9600].tobytes())
    (sdir / "ticks.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"window_idx": "bad", "frame_rel": "frames/000000.jpg", "action_token": "<|action_start|> 0 0 0 ; None ; None ; None ; None ; None ; None <|action_end|>"}),
                json.dumps({"window_idx": -1, "frame_rel": "frames/000000.jpg", "action_token": "<|action_start|> 0 0 0 ; None ; None ; None ; None ; None ; None <|action_end|>"}),
                json.dumps({"window_idx": 0, "frame_rel": "frames/000000.jpg", "audio_sample_start": 0, "audio_sample_end": 9600, "action_token": "<|action_start|> 0 0 0 ; None ; None ; None ; None ; None ; None <|action_end|>"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "formatted"
    manifest = format_dataset(tmp_path / "raw", out_dir)
    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 1
    assert rows[0]["game"] == "Palworld"
    assert rows[0]["tag"] == "combat"
    assert rows[0]["session_id"] == "palworld_session_01"

    # ES-15: _SegmentedWavReader rejects mismatched SR across segments without handle leak
    seg_dir = tmp_path / "seg_mismatch"
    seg_dir.mkdir()
    for fname, rate in (("a1.wav", 48000), ("a2.wav", 44100)):
        with wave.open(str(seg_dir / fname), "wb") as wf:
            wf.setnchannels(2)
            wf.setsampwidth(2)
            wf.setframerate(rate)
            wf.writeframes(np.zeros((100, 2), dtype=np.int16).tobytes())
    with pytest.raises(ValueError, match="format mismatch"):
        _SegmentedWavReader(
            seg_dir,
            {"audio_segments": [{"file": "a1.wav", "start_frame": 0}, {"file": "a2.wav", "start_frame": 100}]},
        )


def test_audit_es11_es12_es13_es16_es19_es22_es25(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """ES-11, ES-12, ES-13, ES-16, ES-19, ES-22, ES-25 regression suite."""
    from echosight.capture_audio import AudioDeviceInfo, WasapiLoopbackRecorder
    from echosight.services.recorder_service import advance_tick_deadline

    # ES-11: Huge 10,000s gap caps silence pad at MAX_SILENCE_PAD_S and sets clock_jump_detected
    wav_path = tmp_path / "gap.wav"
    rec = WasapiLoopbackRecorder(output_wav_path=wav_path)
    info = AudioDeviceInfo(index=0, name="Mock", channels=2, sample_rate=48000)
    rec._device_info = info
    rec._out_channels = 2
    rec._start_mono = 100.0
    rec._open_wav_segment(wav_path, 48000, start_frame=0)
    try:
        chunk = np.zeros((1024, 2), dtype=np.int16).tobytes()
        rec._process_chunk(info, chunk, 1024, cb_mono=10100.0, threshold=2400)
        assert rec.clock_jump_detected is True
        assert rec.silence_padded_frames == int(rec.MAX_SILENCE_PAD_S * 48000)
    finally:
        rec.stop()

    # ES-12: ReplayService preserves health="ERROR" on FileNotFoundError
    bus = TelemetryBus()
    replay_svc = ReplayService(telemetry=bus)
    replay_svc.start(session_dir=tmp_path / "does_not_exist", cfg=CaptureConfig(), countdown_s=0.0, dry_run=True)
    replay_svc.join(timeout=3.0)
    snap = bus.latest()
    assert snap.state == "IDLE"
    assert snap.health == "ERROR"

    # ES-13: advance_tick_deadline resyncs after 1.0s stall
    nxt, stalled = advance_tick_deadline(next_tick=10.0, now=11.0, input_period_s=1 / 30.0, stall_threshold_s=0.2)
    assert stalled is True
    assert nxt > 11.0

    # ES-16 / P1-10: ConfigStore clamps invalid fields while preserving unrelated sibling keys
    cfg_path = tmp_path / "bad_cfg.json"
    cfg_path.write_text(
        json.dumps(
            {
                "last_game": "Cyberpunk 2077",
                "jpeg_quality": 85,
                "overlay_custom_x": "bad",
                "overlay_position": "mars",
                "ui_theme": "neon",
                "capture_resolution": "999",
            }
        ),
        encoding="utf-8",
    )
    loaded = ConfigStore(path=cfg_path).load()
    assert loaded.last_game == "Cyberpunk 2077"
    assert loaded.jpeg_quality == 85
    assert loaded.overlay_custom_x is None
    assert loaded.overlay_position == "top-right"
    assert loaded.ui_theme == "echosight"
    assert loaded.capture_resolution == "native"

    # ES-19: MAX_PATH safety on deep root + 60-char slugs
    deep_root = tmp_path / ("d" * 40) / "raw"
    d = build_session_dir(deep_root, game="a" * 60, tag="b" * 60)
    assert len(str(d / "frames" / "000000.jpg")) < 260

    # ES-22: reorganize_sessions recovers legacy tag without meta.json and survives PermissionError
    mig_root = tmp_path / "mig"
    leg1 = mig_root / "Palworld" / "2026-12-18_palworld_combat_01"
    leg2 = mig_root / "Palworld" / "2026-12-18_palworld_exploration_01"
    for p in (leg1, leg2):
        p.mkdir(parents=True)
        (p / "ticks.jsonl").write_text("", encoding="utf-8")

    import shutil as _shutil

    orig_move = _shutil.move

    def _flaky_move(src: str, dst: str):
        if "combat_01" in src:
            raise PermissionError("locked")
        return orig_move(src, dst)

    monkeypatch.setattr("echosight.services.recorder_service.shutil.move", _flaky_move)
    res = reorganize_sessions(mig_root, dry_run=False)
    assert len(res.skipped) == 1
    assert len(res.moved) == 1
    assert (mig_root / "Palworld" / "exploration" / "2026-12-18" / "2026-12-18_palworld_exploration_01" / "ticks.jsonl").exists()

    # ES-25: strict=True rejects duplicate keys and underscore ints
    with pytest.raises(ValueError, match="Duplicate key"):
        parse_action_token("<|action_start|> 0 0 0 ; W W ; None ; None ; None ; None ; None <|action_end|>", strict=True)
    with pytest.raises(ValueError, match="Invalid integer"):
        parse_action_token("<|action_start|> 1_0 0 0 ; None ; None ; None ; None ; None ; None <|action_end|>", strict=True)
