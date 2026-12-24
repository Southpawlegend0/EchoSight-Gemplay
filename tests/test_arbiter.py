"""Deterministic unit & synthetic edge-case replay tests for Layer 2 Arbiter."""

from __future__ import annotations

import random

import numpy as np

from echosight.action_format import parse_threat_and_action_token
from echosight.arbiter import (
    EMPTY_THOUGHT_PREFILL,
    OPEN_THOUGHT_PREFILL,
    ArbiterConfig,
    DeterministicArbiter,
    TickObservation,
    map_teacher_to_threat,
    paint_high_contrast_cursor,
)


def _textured_frame(seed: int, shift: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = rng.integers(40, 200, size=(90, 160), dtype=np.uint8)
    if shift:
        base = np.roll(base, shift, axis=1)
    return base


def _stereo_tone(amp_l: float, amp_r: float, n: int = 3200) -> np.ndarray:
    t = np.arange(n, dtype=np.float32) / 16000.0
    wave = np.sin(2.0 * np.pi * 440.0 * t)
    stereo = np.stack([amp_l * wave, amp_r * wave], axis=1)
    return np.clip(stereo * 32767.0, -32768, 32767).astype(np.int16)


def test_header_format_and_dropout():
    arb = DeterministicArbiter()
    dec = arb.step(
        TickObservation(
            t_s=0.0,
            frame_gray_small=_textured_frame(1),
            audio_stereo=_stereo_tone(0.05, 0.35),
            cursor_visible=False,
            model_threat="T0",
        )
    )
    hdr = dec.format_header()
    assert hdr.startswith("[T0 OK LOCK AUD:L")
    assert hdr.endswith(" L0]")

    rng = random.Random(42)  # noqa: S311
    dropped = dec.format_header_with_dropout(rng, dropout_prob=1.0)
    assert dropped == "[T? OK ? AUD:? L0]"


def test_threat_fast_ramp_slow_decay_and_2min_t1_to_t0():
    arb = DeterministicArbiter(ArbiterConfig(t2_hold_s=15.0, t1_to_t0_calm_s=120.0))
    f = _textured_frame(1)

    d = arb.step(TickObservation(t_s=0.0, frame_gray_small=f, model_threat="T4"))
    assert d.threat_base == "T4"
    assert d.think == "L0"

    d = arb.step(TickObservation(t_s=0.2, frame_gray_small=f, model_threat="T0"))
    assert d.threat_base == "T4"

    d = arb.step(TickObservation(t_s=0.4, frame_gray_small=f, model_threat="T0"))
    assert d.threat_base == "T3"

    arb.step(TickObservation(t_s=0.6, frame_gray_small=f, model_threat="T0"))
    d = arb.step(TickObservation(t_s=0.8, frame_gray_small=f, model_threat="T0"))
    assert d.threat_base == "T2"
    assert d.threat.startswith("T2_")

    d = arb.step(TickObservation(t_s=14.8, frame_gray_small=f, model_threat="T0"))
    assert d.threat_base == "T2"

    d = arb.step(TickObservation(t_s=16.0, frame_gray_small=f, model_threat="T0"))
    assert d.threat_base == "T1"

    d = arb.step(TickObservation(t_s=135.0, frame_gray_small=f, model_threat="T0"))
    assert d.threat_base == "T1"

    d = arb.step(TickObservation(t_s=136.2, frame_gray_small=f, model_threat="T0"))
    assert d.threat_base == "T0"
    assert d.threat == "T0"

    d = arb.step(TickObservation(t_s=260.0, frame_gray_small=f, model_threat="T0"))
    assert d.threat == "T0_2m"


def test_t4_hard_locks_out_reasoning_even_in_menu_or_recovery():
    arb = DeterministicArbiter()
    f = _textured_frame(2)

    d = arb.step(
        TickObservation(
            t_s=1.0,
            frame_gray_small=f,
            cursor_visible=True,
            model_threat="T4",
        )
    )
    assert d.threat_base == "T4"
    assert d.think == "L0"
    assert d.thought_prefill == EMPTY_THOUGHT_PREFILL
    assert d.thought_max_tokens == 0
    assert d.allow_inspect_hi_res is False
    assert d.is_safe_pause is False


def test_sprint_and_stealth_never_false_trigger_stall_or_loop():
    arb = DeterministicArbiter()

    for i in range(10):
        d = arb.step(
            TickObservation(
                t_s=i * 0.2,
                frame_gray_small=_textured_frame(10 + i),
                cursor_visible=False,
                last_keys=("W", "Shift"),
                last_action_sig="0 0 0 ; W Shift ; W Shift ; W Shift ; W Shift ; W Shift ; W Shift",
                model_threat="T0",
            )
        )
        assert d.ctrl == "OK"

    static_f = _textured_frame(99)
    for i in range(10, 22):
        d = arb.step(
            TickObservation(
                t_s=i * 0.2,
                frame_gray_small=static_f,
                cursor_visible=False,
                last_keys=(),
                last_action_sig="0 0 0 ; None ; None ; None ; None ; None ; None",
                model_threat="T0",
            )
        )
        assert d.ctrl == "OK"
    assert d.is_safe_pause is True


def test_wall_stuck_triggers_loop_warn_then_recovery_1():
    arb = DeterministicArbiter()
    wall = _textured_frame(55)
    sig = "0 0 0 ; W ; W ; W ; W ; W ; W"

    ctrls: list[str] = []
    last_dec = None
    for i in range(8):
        last_dec = arb.step(
            TickObservation(
                t_s=i * 0.2,
                frame_gray_small=wall,
                cursor_visible=False,
                last_keys=("W",),
                last_action_sig=sig,
                model_threat="T0",
            )
        )
        ctrls.append(last_dec.ctrl)

    assert "LOOP_WARN" in ctrls
    assert "RECOVERY_1" in ctrls
    assert last_dec is not None
    assert last_dec.flush_action_chunk is True


def test_menu_entry_opens_l2_thought_and_hi_res_when_safe():
    arb = DeterministicArbiter()
    f = _textured_frame(7)
    arb.step(TickObservation(t_s=0.0, frame_gray_small=f, cursor_visible=False, model_threat="T0"))
    d = arb.step(TickObservation(t_s=0.2, frame_gray_small=f, cursor_visible=True, model_threat="T0"))
    assert d.cur == "FREE"
    assert d.paint_cursor is True
    assert d.think == "L2"
    assert d.thought_prefill == OPEN_THOUGHT_PREFILL
    assert d.allow_inspect_hi_res is True
    assert d.is_safe_pause is True


def test_software_cursor_safeguard_emits_unknown_not_lock():
    arb = DeterministicArbiter()
    menu_frame = _textured_frame(42)
    arb.step(TickObservation(t_s=0.0, frame_gray_small=menu_frame, cursor_visible=False, last_keys=("Tab",)))
    d = arb.step(
        TickObservation(
            t_s=0.2,
            frame_gray_small=menu_frame,
            cursor_visible=False,
            last_dx=40,
            last_dy=15,
        )
    )
    assert d.cur == "?"
    assert d.paint_cursor is False


def test_spatial_audio_spike_and_pan():
    arb = DeterministicArbiter()
    f = _textured_frame(3)
    d0 = arb.step(TickObservation(t_s=0.0, frame_gray_small=f, audio_stereo=np.zeros((3200, 2), dtype=np.int16)))
    assert d0.aud == "AUD:N"

    d1 = arb.step(TickObservation(t_s=0.2, frame_gray_small=f, audio_stereo=_stereo_tone(0.50, 0.02)))
    assert d1.aud.startswith("AUD:SPK_L")


def test_loading_debounce_and_alt_tab_safe_pause():
    arb = DeterministicArbiter()
    black = np.zeros((90, 160), dtype=np.uint8)
    for i in range(2):
        d = arb.step(TickObservation(t_s=i * 0.2, frame_gray_small=black))
        assert d.ctrl == "OK"
    d3 = arb.step(TickObservation(t_s=0.6, frame_gray_small=black))
    assert d3.ctrl == "LOADING"
    assert d3.is_safe_pause is True
    assert d3.flush_action_chunk is True

    d_tab = arb.step(
        TickObservation(
            t_s=0.8,
            frame_gray_small=_textured_frame(9),
            fg_window={"exe": "chrome.exe", "title": "Google Chrome"},
            target_game="cyberpunk2077",
        )
    )
    assert d_tab.non_game_fg is True
    assert d_tab.is_safe_pause is True
    assert d_tab.flush_action_chunk is True


def test_parse_threat_and_action_token_backwards_compatible():
    th, win = parse_threat_and_action_token(
        "T2 <|action_start|> 15 -5 0 ; W ; W ; W ; None ; None ; None <|action_end|>",
        strict=True,
    )
    assert th == "T2"
    assert (win.dx, win.dy, win.dz) == (15, -5, 0)

    th2, win2 = parse_threat_and_action_token(
        "<|action_start|> 0 0 0 ; None ; None ; None ; None ; None ; None <|action_end|>",
        strict=True,
    )
    assert th2 is None
    assert win2.dx == 0


def test_menu_scanner_key_held_suppresses_false_stall():
    """Holding Tab + S (e.g. Cyberpunk slow-mo Quickhack Scanner) must never trigger STALL/LOOP."""
    arb = DeterministicArbiter()
    frozen = _textured_frame(77)
    for i in range(10):
        d = arb.step(
            TickObservation(
                t_s=i * 0.2,
                frame_gray_small=frozen,
                cursor_visible=False,
                last_keys=("S", "Tab"),
                last_action_sig="0 0 0 ; S Tab ; S Tab ; S Tab ; S Tab ; S Tab ; S Tab",
                model_threat="T0",
            )
        )
        assert d.ctrl == "OK"


def test_paint_high_contrast_cursor_draws_scaled_marker():
    frame = np.zeros((480, 864, 3), dtype=np.uint8)
    painted = paint_high_contrast_cursor(frame, 960, 540, src_width=1920, src_height=1080)
    assert frame.sum() == 0
    assert painted[240, 432].tolist() == [255, 40, 180]


def test_map_teacher_to_threat():
    assert map_teacher_to_threat(event_type="combat_attack") == "T3"
    assert map_teacher_to_threat(event_type="stealth_hide") == "T1"
    assert map_teacher_to_threat(event_type="movement_sprint") == "T0"
    assert map_teacher_to_threat(event_type="combat_attack", threat_level="T4") == "T4"
    assert map_teacher_to_threat(event_type="unknown_custom") is None


def test_kv_lifecycle_directives_and_safe_step():
    arb = DeterministicArbiter()
    f = _textured_frame(5)

    d1 = arb.step(
        TickObservation(t_s=0.0, frame_gray_small=f, cursor_visible=False, model_threat="T0", n_past=500, n_ctx=4096)
    )
    assert d1.kv_action == "APPEND"

    d2 = arb.step(
        TickObservation(t_s=0.2, frame_gray_small=f, cursor_visible=True, model_threat="T0", n_past=2800, n_ctx=4096)
    )
    assert d2.is_safe_pause is True
    assert d2.kv_action == "RESET_ZONE_B"

    d3 = arb.step(
        TickObservation(
            t_s=0.4, frame_gray_small=f, cursor_visible=True, model_threat="T0", n_past=600, n_ctx=4096, zone_a_dirty=True
        )
    )
    assert d3.kv_action == "REFRESH_ZONE_A"

    d4 = arb.step(
        TickObservation(t_s=0.6, frame_gray_small=f, cursor_visible=False, model_threat="T3", n_past=3700, n_ctx=4096)
    )
    assert d4.kv_action == "RESET_ZONE_B"

    bad_obs = TickObservation(t_s=0.8, frame_gray_small="not-an-array")  # type: ignore[arg-type]
    d_safe = arb.safe_step(bad_obs)
    assert d_safe.format_header() == "[T? OK ? AUD:? L0]"
