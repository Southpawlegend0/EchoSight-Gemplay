"""Lumine action token formatting and parsing.

Format (per 200 ms observation window = 6 x 33.33 ms control slices):
    <|action_start|> dX dY dZ ; k1 ; k2 ; k3 ; k4 ; k5 ; k6 <|action_end|>

Example:
    <|action_start|> 92 0 0 ; Shift W ; Shift W ; Shift W ; F W ; F W ; F <|action_end|>
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

_STRICT_INT_RE = re.compile(r"^[+-]?\d+$", re.ASCII)

ACTION_START = "<|action_start|>"
ACTION_END = "<|action_end|>"
NONE_KEY_TOKEN = "None"  # noqa: S105

_INT32_MIN = -(2**31)
_INT32_MAX = 2**31 - 1
_WHEEL_MAX = 1000


@dataclass(frozen=True)
class SubTick:
    """A single 33.33 ms (30 Hz) control slice."""

    t_monotonic: float
    dx: int
    dy: int
    dz: int  # Mouse wheel notches (+1 up, -1 down)
    keys: tuple[str, ...]

    def to_dict(self) -> dict:
        return {
            "t": round(self.t_monotonic, 6),
            "dx": int(self.dx),
            "dy": int(self.dy),
            "dz": int(self.dz),
            "keys": list(self.keys),
        }

    @classmethod
    def from_dict(cls, data: dict) -> SubTick:
        return cls(
            t_monotonic=float(data["t"]),
            dx=int(data["dx"]),
            dy=int(data["dy"]),
            dz=int(data["dz"]),
            keys=tuple(str(k) for k in data.get("keys", [])),
        )


@dataclass(frozen=True)
class ActionWindow:
    """Parsed representation of one 200 ms Lumine action token string."""

    dx: int
    dy: int
    dz: int
    slices: tuple[tuple[str, ...], ...]  # Always length 6 for standard 30 Hz / 5 Hz

    def format_token(self) -> str:
        return format_action_token(self.dx, self.dy, self.dz, self.slices)


def format_action_token(
    dx: int,
    dy: int,
    dz: int,
    key_slices: Sequence[Sequence[str]],
) -> str:
    """Serialize mouse deltas and 6 key slices into the Lumine action token string."""
    if len(key_slices) != 6:
        raise ValueError(f"Expected 6 key slices per 200 ms window, got {len(key_slices)}")

    slice_strs: list[str] = []
    for keys in key_slices:
        if keys:
            slice_strs.append(" ".join(keys))
        else:
            slice_strs.append(NONE_KEY_TOKEN)

    body = f"{int(dx)} {int(dy)} {int(dz)} ; " + " ; ".join(slice_strs)
    return f"{ACTION_START} {body} {ACTION_END}"


def format_subticks_as_action_token(subticks: Sequence[SubTick]) -> str:
    """Aggregate 6 raw 30 Hz sub-ticks into a single Lumine action token string."""
    if len(subticks) != 6:
        raise ValueError(f"Expected 6 subticks per 200 ms window, got {len(subticks)}")
    total_dx = sum(st.dx for st in subticks)
    total_dy = sum(st.dy for st in subticks)
    total_dz = sum(st.dz for st in subticks)
    return format_action_token(total_dx, total_dy, total_dz, [st.keys for st in subticks])


def parse_action_token(token: str, *, strict: bool = False) -> ActionWindow:
    """Parse a Lumine action token string back into mouse deltas and 6 key slices.

    When `strict=True`, requires exact `<|action_start|> ... <|action_end|>` delimiters
    with no trailing garbage, validates every key name against `KEY_BY_NAME`, and enforces
    int32 range bounds on `dx`/`dy` and wheel bounds on `dz`.
    """
    text = token.strip()
    if strict:
        if not text.startswith(ACTION_START) or not text.endswith(ACTION_END):
            raise ValueError(
                f"Strict mode requires leading {ACTION_START!r} and trailing {ACTION_END!r}: {token!r}"
            )
        inner = text[len(ACTION_START) : -len(ACTION_END)].strip()
        if ACTION_START in inner or ACTION_END in inner:
            raise ValueError(f"Unexpected nested action delimiters in token: {token!r}")
        text = inner
    else:
        if ACTION_START in text:
            text = text[text.find(ACTION_START) + len(ACTION_START) :].strip()
        if ACTION_END in text:
            text = text[: text.find(ACTION_END)].strip()

    parts = [p.strip() for p in text.split(";")]
    if len(parts) != 7:
        raise ValueError(
            f"Expected 7 semicolon-delimited fields (dX dY dZ + 6 key slices), got {len(parts)}: {token!r}"
        )

    delta_tokens = parts[0].split()
    if len(delta_tokens) != 3:
        raise ValueError(f"Expected 3 integer mouse deltas (dX dY dZ), got {parts[0]!r}")
    if strict:
        for dt_tok in delta_tokens:
            if not _STRICT_INT_RE.fullmatch(dt_tok):
                raise ValueError(f"Invalid integer token in strict mode: {dt_tok!r}")
    dx, dy, dz = int(delta_tokens[0]), int(delta_tokens[1]), int(delta_tokens[2])

    if strict:
        if not (_INT32_MIN <= dx <= _INT32_MAX and _INT32_MIN <= dy <= _INT32_MAX):
            raise ValueError(f"Mouse deltas out of int32 range: dx={dx}, dy={dy}")
        if not (-_WHEEL_MAX <= dz <= _WHEEL_MAX):
            raise ValueError(f"Mouse wheel delta out of valid range [-{_WHEEL_MAX}, {_WHEEL_MAX}]: dz={dz}")

    valid_keys = None
    if strict:
        from echosight.keys import KEY_BY_NAME

        valid_keys = KEY_BY_NAME

    slices: list[tuple[str, ...]] = []
    for raw_slice in parts[1:]:
        if not raw_slice or raw_slice == NONE_KEY_TOKEN:
            slices.append(())
        else:
            names = tuple(raw_slice.split())
            if strict:
                if len(set(names)) != len(names):
                    raise ValueError(f"Duplicate key name(s) in strict mode slice: {names!r}")
                if valid_keys is not None:
                    unknown = [k for k in names if k not in valid_keys]
                    if unknown:
                        raise ValueError(f"Unknown key name(s) in strict mode: {unknown!r}")
            slices.append(names)

    return ActionWindow(dx=dx, dy=dy, dz=dz, slices=tuple(slices))


_LEADING_THOUGHT_RE = re.compile(
    r"^(?:<\|channel>thought.*?<channel\|>|<thought>.*?</thought>)\s*",
    re.DOTALL,
)
_THREAT_PREFIX_STRICT_RE = re.compile(r"^(T[0-4?])\s+(<\|action_start\|>.*)$", re.DOTALL)
_THREAT_PREFIX_RELAXED_RE = re.compile(r"^(T[0-4?])\s*(<\|action_start\|>.*)$", re.DOTALL)


def parse_threat_and_action_token(
    text: str, *, strict: bool = False
) -> tuple[str | None, ActionWindow]:
    """Parse an optional leading thought block + `T0`..`T4` / `T?` threat prefix + Lumine action token."""
    cleaned = text.strip()
    cleaned = _LEADING_THOUGHT_RE.sub("", cleaned, count=1).strip()
    pat = _THREAT_PREFIX_STRICT_RE if strict else _THREAT_PREFIX_RELAXED_RE
    m = pat.match(cleaned)
    if m:
        return m.group(1), parse_action_token(m.group(2), strict=strict)
    return None, parse_action_token(cleaned, strict=strict)
