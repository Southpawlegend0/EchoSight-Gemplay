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
    def __init__(self, responses: list[str]) -> None:
        self.responses = list(responses)
        self.is_running = True
        self.init_prompts: list[str] = []
        self.tick_calls = 0
        self.closed = False

    def init_zone_a(self, prompt: str) -> dict:
        self.init_prompts.append(prompt)
        return {"ok": True, "zone_a_pos": 120}

    def tick(self, images_rgb, audio_f32, user_text, **kwargs) -> dict:
        text = self.responses[min(self.tick_calls, len(self.responses) - 1)]
        self.tick_calls += 1
        return {
            "ok": True,
            "text": text,
            "ttft_ms": 140.0,
            "e2e_ms": 260.0,
            "tok_s": 170.0,
            "n_past": 300 + self.tick_calls * 220,
        }

    def close(self) -> None:
        self.is_running = False
        self.closed = True


class _FakeCapturer:
    def __init__(self) -> None:
        self.frame = np.full((720, 1280, 3), 42, dtype=np.uint8)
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
        self.calls: list[tuple[int, int, int, tuple[str, ...]]] = []
        self.released = 0
        self.closed = False

    def apply_tick(self, dx: int, dy: int, dz: int, keys) -> int:
        if not self.dry_run:
            self.calls.append((dx, dy, dz, tuple(keys)))
        return 1

    def release_all(self) -> int:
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

    svc = AgentService(
        telemetry=bus,
        runner_factory=lambda _cfg: runner,
        capturer_factory=lambda _m, _f, _d: _FakeCapturer(),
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
    assert svc.start(cfg, existing_runner=runner, on_stopped=stopped.set)
    assert stopped.wait(timeout=5.0)
    svc.join(timeout=5.0)

    # Reused runner must stay open and receive the Palworld Zone A prompt
    assert not runner.closed
    assert runner.init_prompts and "<game_name>Palworld</game_name>" in runner.init_prompts[0]
    assert runner.tick_calls == 1
    assert injector.calls == []
    assert svc.status().strict == 1
    assert log_path.exists()
    rec = json.loads(log_path.read_text(encoding="utf-8").strip())
    assert rec["parse_mode"] == "strict"
    assert rec["threat"] == "T0"
    assert any(s.state == "AGENT_LIVE" for s in snapshots)
    assert snapshots[-1].state == "IDLE"


def test_agent_service_live_starts_paused_then_arms_via_f9() -> None:
    runner = _FakeRunner(["T0 <|action_start|> 12 0 0 ; W ; W ; W ; W ; W ; W <|action_end|>"])
    injector = _FakeInjector(dry_run=False)
    # poll 0: idle/paused, poll 1: F9 arms -> tick 1, polls 2..7: 6 chunk sub-ticks, poll 8: F10 kills
    hotkeys = _ScriptedHotkeys(
        [(False, False), (True, False)] + [(False, False)] * 6 + [(False, True)]
    )
    stopped = threading.Event()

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
    assert stopped.wait(timeout=5.0)
    svc.join(timeout=5.0)

    # Owned runner closed cleanly; live chunk dispatched 6 sub-ticks summing to dx=12
    assert runner.closed
    assert runner.tick_calls == 1
    assert len(injector.calls) == 6
    assert sum(c[0] for c in injector.calls) == 12
    assert injector.closed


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
