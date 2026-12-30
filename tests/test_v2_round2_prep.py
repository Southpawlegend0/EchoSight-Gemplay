"""Unit tests for Round 2 (`stateful_v2`) prep: mouse buckets, RLE, recovery priority, L/R check, rebalancing."""

from __future__ import annotations

import random

import pytest

from echosight.action_format import (
    decode_mouse_bucket,
    encode_mouse_bucket,
    format_action_token_v2,
    parse_action_token,
    parse_threat_and_action_token,
)
from echosight.distillation import TickRecord, select_target_windows
from echosight.format_dataset import _trajectory_rebalance_copies, has_thought_lr_sign_mismatch


def test_mouse_bucket_roundtrip_and_symmetry() -> None:
    assert encode_mouse_bucket(0) == "0"
    assert decode_mouse_bucket("0") == 0
    for val, expected in [
        (1, "P1"), (3, "P1"), (4, "P2"), (9, "P2"), (15, "P3"),
        (30, "P4"), (70, "P5"), (150, "P6"), (300, "P7"), (500, "P8"),
        (-1, "N1"), (-30, "N4"), (-150, "N6"), (-339, "N7"), (-500, "N8"),
    ]:
        tok = encode_mouse_bucket(val)
        assert tok == expected
        mid = decode_mouse_bucket(tok)
        assert mid is not None
        assert (mid > 0) == (val > 0)


def test_format_and_parse_v2_rle_and_buckets() -> None:
    s_idle = format_action_token_v2(0, 0, 0, [()] * 6)
    assert s_idle == "<|action_start|> 0 0 0 ; 6xNone <|action_end|>"
    aw_idle = parse_action_token(s_idle, strict=True)
    assert aw_idle.dx == 0 and aw_idle.dy == 0 and aw_idle.slices == ((),) * 6

    s_mix = format_action_token_v2(
        -140, 6, 0,
        [("W",), ("W",), ("W",), ("Space", "W"), ("Space", "W"), ()],
    )
    assert s_mix == "<|action_start|> N6 P2 0 ; 3xW ; 2xSpace W ; None <|action_end|>"
    th, aw_mix = parse_threat_and_action_token(f"T2 {s_mix}", strict=True)
    assert th == "T2"
    assert aw_mix.dx == -140 and aw_mix.dy == 6
    assert aw_mix.slices == (("W",), ("W",), ("W",), ("Space", "W"), ("Space", "W"), ())

    # Invalid total slice count rejected strictly
    with pytest.raises(ValueError):
        parse_action_token("<|action_start|> 0 0 0 ; 5xW <|action_end|>", strict=True)
    with pytest.raises(ValueError):
        parse_action_token("<|action_start|> 0 0 0 ; 7xW <|action_end|>", strict=True)
    with pytest.raises(ValueError):
        parse_action_token("<|action_start|> P9 0 0 ; 6xNone <|action_end|>", strict=True)


def _mk_tick(idx: int, *, dx: int = 0, keys: frozenset[str] = frozenset(), click: bool = False) -> TickRecord:
    return TickRecord(
        window_idx=idx,
        t_start=idx * 0.2,
        t_end=(idx + 1) * 0.2,
        frame_t=idx * 0.2,
        frame_rel=f"frames/{idx:06d}.jpg",
        audio_sample_start=idx * 9600,
        audio_sample_end=(idx + 1) * 9600,
        action_token="<|action_start|> 0 0 0 ; None ; None ; None ; None ; None ; None <|action_end|>",
        subticks=[],
        dxgi_frame_ts=float(idx),
        stale_dxgi=False,
        total_dx=dx,
        total_dy=0,
        total_dz=0,
        active_keys=keys,
        is_idle=not keys and dx == 0,
        has_click=click,
        has_ui_key=False,
        has_interact_key=False,
    )


def test_select_target_windows_prioritizes_recovery_over_clicks() -> None:
    ticks = [
        _mk_tick(0, keys=frozenset({"LMB"}), click=True),
        _mk_tick(1, keys=frozenset({"W"})),
        _mk_tick(2, keys=frozenset({"W"})),
        _mk_tick(3, keys=frozenset({"S"})),
    ]
    picked = select_target_windows(ticks, max_targets=1, recovery_window_indices={2})
    assert [r.window_idx for r in picked] == [2]


def test_has_thought_lr_sign_mismatch() -> None:
    assert has_thought_lr_sign_mismatch("I will turn right to check the area.", -339) is True
    assert has_thought_lr_sign_mismatch("I will turn left to check the wall.", 120) is True
    assert has_thought_lr_sign_mismatch("Turning right past the crate.", 45) is False
    assert has_thought_lr_sign_mismatch("Turning left around the corner.", -45) is False
    assert has_thought_lr_sign_mismatch("I will turn right slightly.", -5) is False
    assert has_thought_lr_sign_mismatch("Check left and right.", -80) is False


def test_trajectory_rebalance_copies_rules() -> None:
    def _rec(game: str, turns: list[dict]) -> dict:
        return {"game": game, "turns": turns}

    w_turn = {
        "ctrl": "OK", "cur": "LOCK", "threat": "T0", "has_thought": False,
        "assistant": "<|channel>thought\n<channel|>T0 <|action_start|> 0 0 0 ; W ; W ; W ; W ; W ; W <|action_end|>",
    }
    rec_turn = dict(w_turn, ctrl="RECOVERY_1")
    portal_shot = {
        "ctrl": "OK", "cur": "LOCK", "threat": "T0", "has_thought": False,
        "assistant": "<|channel>thought\n<channel|>T0 <|action_start|> 0 0 0 ; LMB ; None ; None ; None ; None ; None <|action_end|>",
    }
    menu_click = dict(portal_shot, cur="FREE")
    rng = random.Random(0)  # noqa: S311
    assert _trajectory_rebalance_copies(_rec("Palworld", [w_turn, rec_turn]), rng) == 4
    assert _trajectory_rebalance_copies(_rec("Portal_2", [w_turn, portal_shot]), rng) == 2
    assert _trajectory_rebalance_copies(_rec("schedule_i", [w_turn, menu_click]), rng) == 2

    # Deranking lowers average copies strictly below 1.0 on pure-W stretches
    kept = sum(_trajectory_rebalance_copies(_rec("Palworld", [w_turn] * 10), rng) for _ in range(200))
    assert 40 <= kept <= 120
