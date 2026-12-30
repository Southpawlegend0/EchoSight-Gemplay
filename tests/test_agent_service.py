"""Unit tests for EchoSight GemPlay AgentService (zero-shot parsing, safety gates, lifecycle)."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import numpy as np

from echosight.game_profiles import load_game_profile
from echosight.safety_guard import SafetyMatch
from echosight.services.agent_service import (
    DEFAULT_BLOCKED_KEYS,
    AgentRunConfig,
    AgentService,
    build_zeroshot_zone_a_prompt,
    is_target_game_fg,
    parse_and_sanitize_action,
    split_delta_across_slices,
)
from echosight.services.telemetry import TelemetryBus, TelemetrySnapshot
from echosight.swa_runner import SWARunnerConfig


class _FakeRunner:
    def __init__(self, responses: list[str], *, tick_delay_s: float = 0.0) -> None:
        self.responses = list(responses)
        self.tick_delay_s = float(tick_delay_s)
        self.is_running = True
        self.init_prompts: list[str] = []
        self.received_shapes: list[tuple[int, ...]] = []
        self.received_max_tokens: list[int] = []
        self.tick_calls = 0
        self.closed = False

    def init_zone_a(self, prompt: str) -> dict:
        self.init_prompts.append(prompt)
        return {"ok": True, "zone_a_pos": 120}

    def tick(self, images_rgb, audio_f32, user_text, **kwargs) -> dict:
        if images_rgb:
            self.received_shapes.append(tuple(images_rgb[0].shape))
        if "max_tokens" in kwargs:
            self.received_max_tokens.append(int(kwargs["max_tokens"]))
        if self.tick_delay_s > 0.0:
            time.sleep(self.tick_delay_s)
        text = self.responses[min(self.tick_calls, len(self.responses) - 1)]
        self.tick_calls += 1
        return {
            "ok": True,
            "text": text,
            "ttft_ms": 140.0,
            "decode_ms": 120.0,
            "e2e_ms": 260.0,
            "tok_s": 170.0,
            "prompt_tok": 216,
            "draft_acc": 17,
            "draft_tot": 18,
            "n_past": 300 + self.tick_calls * 220,
        }

    def close(self) -> None:
        self.is_running = False
        self.closed = True


class _FakeCapturer:
    def __init__(self, *, width: int = 1280, height: int = 720, fill: int = 42) -> None:
        self.frame = np.full((height, width, 3), fill, dtype=np.uint8)
        self.started = False
        self.stopped = False

    def start(self) -> None:
        self.started = True

    def peek_latest_frame_with_dxgi(self):
        return self.frame, time.perf_counter(), time.perf_counter()

    def stop(self) -> None:
        self.stopped = True


class _FakeAudio:
    def __init__(self) -> None:
        self.stopped = False

    def start(self) -> str:
        return "Fake Loopback (48000 Hz, 2 ch)"

    def snapshot(self):
        stereo = np.zeros((9600, 2), dtype=np.int16)
        mono = np.zeros(3200, dtype=np.float32)
        return stereo, mono, 0.0, 0.0, False

    def stop(self) -> None:
        self.stopped = True


class _FakeInjector:
    def __init__(self, dry_run: bool) -> None:
        self.dry_run = dry_run
        self._lock = threading.Lock()
        self.calls: list[tuple[int, int, int, tuple[str, ...]]] = []
        self.call_times: list[float] = []
        self.released = 0
        self.closed = False

    def apply_tick(self, dx: int, dy: int, dz: int, keys) -> int:
        if not self.dry_run:
            with self._lock:
                self.calls.append((dx, dy, dz, tuple(keys)))
                self.call_times.append(time.perf_counter())
        return 1

    def release_all(self) -> int:
        with self._lock:
            self.released += 1
        return 0

    def close(self) -> None:
        self.closed = True


class _ScriptedHotkeys:
    def __init__(self, script: list[tuple[bool, bool]]) -> None:
        self._script = list(script)
        self._idx = 0

    def reset(self) -> None:
        pass

    def poll(self) -> tuple[bool, bool]:
        if self._idx < len(self._script):
            out = self._script[self._idx]
            self._idx += 1
            return out
        return (False, True)


class _EventHotkeys:
    """Thread-safe manual hotkey controller for deterministic async overlap/safety tests."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pending_toggle = False
        self._kill = False

    def reset(self) -> None:
        pass

    def trigger_f9(self) -> None:
        with self._lock:
            self._pending_toggle = True

    def trigger_f10(self) -> None:
        with self._lock:
            self._kill = True

    def poll(self) -> tuple[bool, bool]:
        with self._lock:
            t = self._pending_toggle
            self._pending_toggle = False
            return (t, self._kill)


def test_parse_and_sanitize_action_modes_and_clamping() -> None:
    blocked = DEFAULT_BLOCKED_KEYS | {"Esc"}
    t, w, mode = parse_and_sanitize_action(
        "T0 <|action_start|> 999 -500 9 ; W Shift Alt F4 ; w ; LB ; None ; E ; Space <|action_end|>",
        max_delta=120,
        max_wheel=3,
        blocked_keys=blocked,
    )
    assert (t, mode) == ("T0", "relaxed")
    assert w is not None
    assert (w.dx, w.dy, w.dz) == (120, -120, 3)
    assert w.slices == (("W", "Shift"), ("W",), ("LMB",), (), ("E",), ("Space",))

    t2, w2, mode2 = parse_and_sanitize_action(
        "T3 <|action_start|> -35 5 0 ; A Shift ; A ; Space ; RMB ; LMB ; LMB <|action_end|>",
        max_delta=120,
        max_wheel=3,
        blocked_keys=blocked,
    )
    assert (t2, mode2) == ("T3", "strict")
    assert w2 is not None and (w2.dx, w2.dy, w2.dz) == (-35, 5, 0)

    t3, w3, mode3 = parse_and_sanitize_action(
        "I see a Lamball standing nearby!",
        max_delta=120,
        max_wheel=3,
        blocked_keys=blocked,
    )
    assert (t3, w3, mode3) == (None, None, "miss")


def test_split_delta_and_target_window_and_prompt() -> None:
    assert sum(split_delta_across_slices(120)) == 120
    assert sum(split_delta_across_slices(-17)) == -17
    assert sum(split_delta_across_slices(0)) == 0

    assert is_target_game_fg({"exe": "Palworld-Win64-Shipping.exe", "title": "Palworld  "}, "palworld", "Palworld")
    assert not is_target_game_fg({"exe": "chrome.exe", "title": "Palworld Wiki - Google Chrome"}, "palworld", "Palworld")
    assert not is_target_game_fg({"exe": "notepad.exe", "title": "palworld.txt"}, "palworld", "Palworld")

    profile = load_game_profile("palworld")
    assert profile is not None
    prompt = build_zeroshot_zone_a_prompt(profile)
    assert "<game_name>Palworld</game_name>" in prompt
    assert "<|action_start|>" in prompt
    assert "<|action_end|>" in prompt


def test_agent_service_dry_run_reuses_runner_and_logs(tmp_path: Path) -> None:
    bus = TelemetryBus()
    snapshots: list[TelemetrySnapshot] = []
    bus.subscribe(snapshots.append)

    runner = _FakeRunner(["T0 <|action_start|> 12 0 0 ; W ; W ; W ; W ; W ; W <|action_end|>"])
    injector = _FakeInjector(dry_run=True)
    stopped = threading.Event()
    log_path = tmp_path / "palworld.jsonl"
    captured_fps: list[int] = []

    def _cap_factory(_m: int, fps: int, _d: int):
        captured_fps.append(fps)
        return _FakeCapturer()

    svc = AgentService(
        telemetry=bus,
        runner_factory=lambda _cfg: runner,
        capturer_factory=_cap_factory,
        audio_factory=lambda _n: _FakeAudio(),
        injector_factory=lambda _dr: injector,
        hotkey_factory=lambda **_kw: _ScriptedHotkeys([(False, False), (False, True)]),
        fg_window_fn=lambda: {"exe": "Palworld-Win64-Shipping.exe", "title": "Palworld"},
        cursor_fn=lambda: {"cursor_x": 0, "cursor_y": 0, "cursor_visible": False},
        safety_scan_fn=lambda **_kw: [],
    )
    cfg = AgentRunConfig(
        game="palworld",
        dry_run=True,
        jsonl_log_path=log_path,
        audio_chimes_enabled=False,
        swa_config=SWARunnerConfig(),
    )
    assert cfg.max_tokens == 44
    assert cfg.capture_fps == 30
    assert svc.start(cfg, existing_runner=runner, on_stopped=stopped.set)
    assert stopped.wait(timeout=5.0)
    svc.join(timeout=5.0)

    # Reused runner must stay open and receive the Palworld Zone A prompt
    assert captured_fps == [30]
    assert not runner.closed
    assert runner.init_prompts and "<game_name>Palworld</game_name>" in runner.init_prompts[0]
    assert runner.tick_calls == 1
    assert runner.received_max_tokens == [44]
    assert runner.received_shapes == [(480, 864, 3)]
    assert injector.calls == []
    assert svc.status().strict == 1
    assert log_path.exists()
    rec = json.loads(log_path.read_text(encoding="utf-8").strip())
    assert rec["parse_mode"] == "strict"
    assert rec["threat"] == "T0"
    assert rec["prompt_tok"] == 216
    assert rec["decode_ms"] == 120.0
    assert rec["draft_acc"] == 17
    assert rec["draft_tot"] == 18
    assert any(s.state == "AGENT_LIVE" for s in snapshots)
    assert snapshots[-1].state == "IDLE"


def test_agent_service_live_starts_paused_then_arms_via_f9() -> None:
    hotkeys = _EventHotkeys()
    injector = _FakeInjector(dry_run=False)
    stopped = threading.Event()

    class _OneTickRunner(_FakeRunner):
        def tick(self, images_rgb, audio_f32, user_text, **kwargs) -> dict:
            if self.tick_calls >= 1:
                # Wait for chunk 1's 6 x 33ms slices (~167ms) to complete, then press F10
                deadline = time.perf_counter() + 1.5
                while len(injector.calls) < 6 and time.perf_counter() < deadline:
                    time.sleep(0.01)
                hotkeys.trigger_f10()
            return super().tick(images_rgb, audio_f32, user_text, **kwargs)

    runner = _OneTickRunner(["T0 <|action_start|> 12 0 0 ; W ; W ; W ; W ; W ; W <|action_end|>"])

    svc = AgentService(
        runner_factory=lambda _cfg: runner,
        capturer_factory=lambda _m, _f, _d: _FakeCapturer(),
        audio_factory=lambda _n: _FakeAudio(),
        injector_factory=lambda _dr: injector,
        hotkey_factory=lambda **_kw: hotkeys,
        fg_window_fn=lambda: {"exe": "Palworld-Win64-Shipping.exe", "title": "Palworld"},
        cursor_fn=lambda: {"cursor_x": 0, "cursor_y": 0, "cursor_visible": False},
        safety_scan_fn=lambda **_kw: [],
    )
    cfg = AgentRunConfig(game="palworld", dry_run=False, audio_chimes_enabled=False)
    assert svc.start(cfg, on_stopped=stopped.set)

    # Confirm starts PAUSED before F9
    deadline = time.perf_counter() + 2.0
    while svc.status().phase != "PAUSED" and time.perf_counter() < deadline:
        time.sleep(0.01)
    assert svc.status().phase == "PAUSED"
    assert injector.calls == []

    hotkeys.trigger_f9()
    assert stopped.wait(timeout=5.0)
    svc.join(timeout=5.0)

    # Owned runner closed cleanly; live chunk dispatched 6 sub-ticks summing to dx=12
    assert runner.closed
    assert runner.tick_calls >= 1
    assert len(injector.calls) == 6
    assert sum(c[0] for c in injector.calls) == 12
    assert injector.closed


def test_agent_service_overlaps_chunk_playback_with_inference() -> None:
    """Verify 30 Hz chunk playback runs concurrently while the next runner.tick() blocks."""
    hotkeys = _EventHotkeys()
    injector = _FakeInjector(dry_run=False)
    stopped = threading.Event()
    tick_windows: list[tuple[float, float]] = []

    class _DelayedRunner(_FakeRunner):
        def tick(self, images_rgb, audio_f32, user_text, **kwargs) -> dict:
            t0 = time.perf_counter()
            res = super().tick(images_rgb, audio_f32, user_text, **kwargs)
            t1 = time.perf_counter()
            tick_windows.append((t0, t1))
            if self.tick_calls >= 3:
                hotkeys.trigger_f10()
            return res

    runner = _DelayedRunner(
        ["T0 <|action_start|> 12 0 0 ; W ; W ; W ; W ; W ; W <|action_end|>"],
        tick_delay_s=0.14,
    )
    svc = AgentService(
        runner_factory=lambda _cfg: runner,
        capturer_factory=lambda _m, _f, _d: _FakeCapturer(),
        audio_factory=lambda _n: _FakeAudio(),
        injector_factory=lambda _dr: injector,
        hotkey_factory=lambda **_kw: hotkeys,
        fg_window_fn=lambda: {"exe": "Palworld-Win64-Shipping.exe", "title": "Palworld"},
        cursor_fn=lambda: {"cursor_x": 0, "cursor_y": 0, "cursor_visible": False},
        safety_scan_fn=lambda **_kw: [],
    )
    assert svc.start(AgentRunConfig(game="palworld", dry_run=False, audio_chimes_enabled=False), on_stopped=stopped.set)

    deadline = time.perf_counter() + 2.0
    while svc.status().phase != "PAUSED" and time.perf_counter() < deadline:
        time.sleep(0.01)

    t_arm = time.perf_counter()
    hotkeys.trigger_f9()
    assert stopped.wait(timeout=5.0)
    elapsed = time.perf_counter() - t_arm
    svc.join(timeout=5.0)

    assert len(tick_windows) >= 3
    # Sequential would take 3 * (140ms + 167ms) = ~920ms; overlapped 3 ticks finish near ~420-550ms
    assert elapsed < 0.75
    # Verify at least one SendInput slice executed DURING tick 2's inference window
    t2_start, t2_end = tick_windows[1]
    assert any(t2_start <= ct <= t2_end for ct in injector.call_times)


def test_agent_service_immediate_release_on_alttab_and_stop() -> None:
    """Verify alt-tab mid-chunk immediately releases keys and stops remaining slices."""
    hotkeys = _EventHotkeys()
    injector = _FakeInjector(dry_run=False)
    stopped = threading.Event()
    fg_state = {"exe": "Palworld-Win64-Shipping.exe", "title": "Palworld"}

    class _SlowSecondTickRunner(_FakeRunner):
        def tick(self, images_rgb, audio_f32, user_text, **kwargs) -> dict:
            if self.tick_calls == 1:
                # Wait for slice 0 to fire, then simulate alt-tab to Chrome
                deadline = time.perf_counter() + 1.0
                while len(injector.calls) < 1 and time.perf_counter() < deadline:
                    time.sleep(0.005)
                fg_state["exe"] = "chrome.exe"
                fg_state["title"] = "Browser"
                time.sleep(0.12)
            return super().tick(images_rgb, audio_f32, user_text, **kwargs)

    runner = _SlowSecondTickRunner(["T0 <|action_start|> 12 0 0 ; W ; W ; W ; W ; W ; W <|action_end|>"])
    svc = AgentService(
        runner_factory=lambda _cfg: runner,
        capturer_factory=lambda _m, _f, _d: _FakeCapturer(),
        audio_factory=lambda _n: _FakeAudio(),
        injector_factory=lambda _dr: injector,
        hotkey_factory=lambda **_kw: hotkeys,
        fg_window_fn=lambda: dict(fg_state),
        cursor_fn=lambda: {"cursor_x": 0, "cursor_y": 0, "cursor_visible": False},
        safety_scan_fn=lambda **_kw: [],
    )
    assert svc.start(AgentRunConfig(game="palworld", dry_run=False, audio_chimes_enabled=False), on_stopped=stopped.set)

    deadline = time.perf_counter() + 2.0
    while svc.status().phase != "PAUSED" and time.perf_counter() < deadline:
        time.sleep(0.01)
    hotkeys.trigger_f9()

    # Wait until auto-paused after alt-tab
    deadline = time.perf_counter() + 3.0
    while svc.status().phase != "AUTO_PAUSED" and time.perf_counter() < deadline:
        time.sleep(0.01)
    assert svc.status().phase == "AUTO_PAUSED"
    assert injector.released >= 1
    # Chunk was aborted early on alt-tab (fewer than 6 slices dispatched)
    assert 1 <= len(injector.calls) < 6

    svc.stop()
    assert stopped.wait(timeout=3.0)
    svc.join(timeout=3.0)


def test_agent_service_resize_first_gameplay_and_menu_cursor() -> None:
    """Verify 1440p BGR frames resize directly to 864x480 (gameplay) and 1056x576 (CUR:FREE menu)."""
    runner = _FakeRunner(["T0 <|action_start|> 0 0 0 ; None ; None ; None ; None ; None ; None <|action_end|>"])
    cursor_seq = [
        {"cursor_x": 1280, "cursor_y": 720, "cursor_visible": False},
        {"cursor_x": 1280, "cursor_y": 720, "cursor_visible": True},
    ]
    cur_idx = {"i": 0}

    def _cursor():
        val = cursor_seq[min(cur_idx["i"], len(cursor_seq) - 1)]
        cur_idx["i"] += 1
        return val

    stopped = threading.Event()
    svc = AgentService(
        runner_factory=lambda _cfg: runner,
        capturer_factory=lambda _m, _f, _d: _FakeCapturer(width=2560, height=1440, fill=80),
        audio_factory=lambda _n: _FakeAudio(),
        injector_factory=lambda _dr: _FakeInjector(True),
        hotkey_factory=lambda **_kw: _ScriptedHotkeys([(False, False), (False, False), (False, True)]),
        fg_window_fn=lambda: {"exe": "Palworld-Win64-Shipping.exe", "title": "Palworld"},
        cursor_fn=_cursor,
        safety_scan_fn=lambda **_kw: [],
    )
    assert svc.start(
        AgentRunConfig(game="palworld", dry_run=True, audio_chimes_enabled=False),
        on_stopped=stopped.set,
    )
    assert stopped.wait(timeout=5.0)
    svc.join(timeout=5.0)
    assert runner.received_shapes == [(480, 864, 3), (576, 1056, 3)]


def test_agent_service_blocks_on_safety_guard() -> None:
    bus = TelemetryBus()
    runner = _FakeRunner([])
    stopped = threading.Event()
    svc = AgentService(
        telemetry=bus,
        runner_factory=lambda _cfg: runner,
        capturer_factory=lambda _m, _f, _d: _FakeCapturer(),
        audio_factory=lambda _n: _FakeAudio(),
        injector_factory=lambda dr: _FakeInjector(dr),
        hotkey_factory=lambda **_kw: _ScriptedHotkeys([]),
        safety_scan_fn=lambda **_kw: [
            SafetyMatch(kind="anti_cheat", source="process", matched="beservice.exe", detail="BattlEye")
        ],
    )
    assert svc.start(AgentRunConfig(game="palworld", dry_run=False, audio_chimes_enabled=False), on_stopped=stopped.set)
    assert stopped.wait(timeout=5.0)
    svc.join(timeout=5.0)
    assert runner.tick_calls == 0
    assert svc.status().phase == "ERROR"


def test_foreground_window_cache_and_hdr_state() -> None:
    from echosight import win32_input

    calls: list[int] = []

    def _fake_proc_map() -> dict[int, str]:
        calls.append(1)
        return {4242: "Palworld-Win64-Shipping.exe"}

    cache = win32_input.ForegroundWindowCache(refresh_ttl_s=10.0, process_map_fn=_fake_proc_map)
    # Smoke-test real DisplayConfig HDR state and OS calibration meta fields
    hdr = win32_input.get_display_hdr_state(monitor_idx=0)
    assert "hdr_enabled" in hdr and "monitors" in hdr
    cal = win32_input.get_os_calibration_meta(monitor_idx=0)
    assert "hdr_enabled" in cal and "display_hdr" in cal

    # Exercise cache hit vs hwnd change vs TTL refresh with stubbed Win32 calls
    orig_fg = win32_input.user32.GetForegroundWindow
    orig_txt = win32_input.user32.GetWindowTextW
    orig_pid = win32_input.user32.GetWindowThreadProcessId
    state = {"hwnd": 1001, "pid": 4242, "title": "Palworld"}

    def _stub_fg():
        return state["hwnd"]

    def _stub_txt(_hwnd, buf, _n):
        buf.value = state["title"]
        return len(state["title"])

    def _stub_pid(_hwnd, pid_ptr):
        pid_ptr._obj.value = state["pid"]
        return 1

    try:
        win32_input.user32.GetForegroundWindow = _stub_fg
        win32_input.user32.GetWindowTextW = _stub_txt
        win32_input.user32.GetWindowThreadProcessId = _stub_pid

        fg1 = cache.get()
        fg2 = cache.get()
        assert fg1 == {"title": "Palworld", "exe": "Palworld-Win64-Shipping.exe"}
        assert fg2 == fg1
        assert len(calls) == 1  # cached on second call with unchanged hwnd/pid

        # Title update still reflects immediately without snapshot refresh
        state["title"] = "Palworld - Inventory"
        assert cache.get() == {"title": "Palworld - Inventory", "exe": "Palworld-Win64-Shipping.exe"}
        assert len(calls) == 1

        # HWND change triggers fresh snapshot lookup
        state["hwnd"] = 2002
        cache.get()
        assert len(calls) == 2

        # Expired TTL forces periodic refresh even if HWND/PID unchanged (PID-recycle safety)
        cache._cached_ts -= 20.0
        cache.get()
        assert len(calls) == 3
    finally:
        win32_input.user32.GetForegroundWindow = orig_fg
        win32_input.user32.GetWindowTextW = orig_txt
        win32_input.user32.GetWindowThreadProcessId = orig_pid


def test_agent_service_background_safety_guard_stops_and_releases(monkeypatch) -> None:
    """Verify off-hot-loop safety guard daemon thread stops AgentService and releases keys."""
    import echosight.services.agent_service as mod

    monkeypatch.setattr(mod, "_SAFETY_SCAN_INTERVAL_S", 0.05)
    hotkeys = _EventHotkeys()
    injector = _FakeInjector(dry_run=False)
    stopped = threading.Event()
    scan_count = {"n": 0}

    def _safety_scan(**_kw):
        scan_count["n"] += 1
        # Startup check (1) passes; background scan (2+) trips on BattlEye
        if scan_count["n"] >= 2:
            return [SafetyMatch(kind="anti_cheat", source="process", matched="beservice.exe", detail="BattlEye")]
        return []

    runner = _FakeRunner(
        ["T0 <|action_start|> 12 0 0 ; W ; W ; W ; W ; W ; W <|action_end|>"],
        tick_delay_s=0.05,
    )
    svc = AgentService(
        runner_factory=lambda _cfg: runner,
        capturer_factory=lambda _m, _f, _d: _FakeCapturer(),
        audio_factory=lambda _n: _FakeAudio(),
        injector_factory=lambda _dr: injector,
        hotkey_factory=lambda **_kw: hotkeys,
        fg_window_fn=lambda: {"exe": "Palworld-Win64-Shipping.exe", "title": "Palworld"},
        cursor_fn=lambda: {"cursor_x": 0, "cursor_y": 0, "cursor_visible": False},
        safety_scan_fn=_safety_scan,
    )
    assert svc.start(AgentRunConfig(game="palworld", dry_run=False, audio_chimes_enabled=False), on_stopped=stopped.set)
    assert stopped.wait(timeout=3.0)
    svc.join(timeout=3.0)
    assert scan_count["n"] >= 2
    assert injector.released >= 1
    assert injector.closed


def test_high_res_timer_audio_ring_and_int_decim_resampler() -> None:
    from echosight.capture_audio import _StatefulMonoResampler
    from echosight.services.agent_service import LiveAudioRing
    from echosight.win32_input import high_res_timer

    # Nested ref-counted Windows 1 ms timer enters & exits cleanly
    with high_res_timer(1) as ok1:
        with high_res_timer(1) as ok2:
            assert isinstance(ok1, bool) and isinstance(ok2, bool)

    # Exact 3:1 integer decimation path (48 kHz -> 16 kHz) produces exact length across callbacks
    resamp = _StatefulMonoResampler(48000, 16000)
    assert resamp._int_decim == 3
    total_out = 0
    for _ in range(10):
        chunk = np.zeros(480 * 2, dtype=np.int16)  # 480 stereo frames = 10 ms @ 48 kHz
        out = resamp.process(chunk, in_channels=2)
        total_out += int(out.size)
    assert total_out == 1600  # 100 ms @ 16 kHz

    # Pre-allocated LiveAudioRing circular wrap-around preserves exact chronological order
    ring = LiveAudioRing("default", out_sr=16000, window_ms=200)
    assert ring.frames_per_buffer == 480
    buf = np.zeros(8, dtype=np.float32)
    pos = 0
    pos = ring._write_ring_1d(buf, pos, np.array([1, 2, 3, 4, 5], dtype=np.float32))
    pos = ring._write_ring_1d(buf, pos, np.array([6, 7, 8, 9, 10], dtype=np.float32))
    assert np.array_equal(ring._read_ring(buf, pos), np.array([3, 4, 5, 6, 7, 8, 9, 10], dtype=np.float32))


def test_action_chunk_player_overrun_smoothing() -> None:
    """Verify >200 ms inference overrun holds sustained keys, releases k6 taps, and decays mouse deltas."""
    from echosight.action_format import ActionWindow
    from echosight.services.agent_service import _ActionChunkPlayer

    hotkeys = _EventHotkeys()
    injector = _FakeInjector(dry_run=False)
    stop_ev = threading.Event()
    player = _ActionChunkPlayer(
        injector=injector,
        hotkeys=hotkeys,
        hotkey_lock=threading.Lock(),
        stop_requested=stop_ev,
        is_fg_ok_fn=lambda: True,
        overrun_smooth_slices=3,
    )
    try:
        player.set_armed(True)
        # dx=48 -> 8 per slice; W sustained in k5 & k6, E tapped ONLY in k6
        win = ActionWindow(
            dx=48,
            dy=0,
            dz=0,
            slices=(("W",), ("W",), ("W",), ("W",), ("W",), ("W", "E")),
        )
        player.submit(win)
        deadline = time.perf_counter() + 2.0
        while len(injector.calls) < 9 and time.perf_counter() < deadline:
            time.sleep(0.01)
        assert len(injector.calls) == 9
        # First 6 slices: exact 48 px total, slice 5 has ("W", "E")
        assert sum(c[0] for c in injector.calls[:6]) == 48
        assert injector.calls[5][3] == ("W", "E")
        # Overrun slices 6..8: smooth 0.5x decay (4, 2, 1) holding sustained ("W",) only (E released!)
        assert [c[0] for c in injector.calls[6:9]] == [4, 2, 1]
        assert all(c[3] == ("W",) for c in injector.calls[6:9])
    finally:
        player.stop()


def test_agent_service_thought_tiers_and_max_delta() -> None:
    """Opt-in L1/L2 thoughts open prefill & boost max_tokens on CUR:FREE entry, and respect max_delta=480."""
    hotkeys = _EventHotkeys()
    stopped = threading.Event()
    calls: list[dict] = []

    class _RecordingRunner(_FakeRunner):
        def tick(self, images_rgb, audio_f32, user_text, **kwargs) -> dict:
            calls.append({"user_text": user_text, **kwargs})
            if len(calls) >= 2:
                hotkeys.trigger_f10()
            return super().tick(images_rgb, audio_f32, user_text, **kwargs)

    runner = _RecordingRunner(
        [
            "<|channel>thought\nOpening inventory.\n<channel|>T0 <|action_start|> 360 0 0 ; LMB ; LMB ; None ; None ; None ; None <|action_end|>",
            "T0 <|action_start|> 400 0 0 ; None ; None ; None ; None ; None ; None <|action_end|>",
        ]
    )
    injector = _FakeInjector(dry_run=True)
    svc = AgentService(
        runner_factory=lambda _cfg: runner,
        capturer_factory=lambda _m, _f, _d: _FakeCapturer(),
        audio_factory=lambda _n: _FakeAudio(),
        injector_factory=lambda _dr: injector,
        hotkey_factory=lambda **_kw: hotkeys,
        fg_window_fn=lambda: {"exe": "Palworld-Win64-Shipping.exe", "title": "Palworld"},
        cursor_fn=lambda: {"cursor_x": 640, "cursor_y": 360, "cursor_visible": True},
        safety_scan_fn=lambda **_kw: [],
    )
    cfg = AgentRunConfig(
        game="palworld",
        dry_run=True,
        max_delta=480,
        enable_thought_tiers=True,
        audio_chimes_enabled=False,
    )
    assert svc.start(cfg, on_stopped=stopped.set)
    deadline = time.perf_counter() + 2.0
    while svc.status().phase != "PAUSED" and time.perf_counter() < deadline:
        time.sleep(0.01)
    hotkeys.trigger_f9()
    assert stopped.wait(timeout=5.0)
    svc.join(timeout=5.0)

    assert len(calls) >= 2
    assert "FREE" in calls[0]["user_text"] and "L2" in calls[0]["user_text"]
    assert calls[0]["l0_prefill"] is False
    assert calls[0]["max_tokens"] == 44 + 80 + 24
    assert "L0" in calls[1]["user_text"]
    assert calls[1]["l0_prefill"] is True
    assert calls[1]["max_tokens"] == 44

