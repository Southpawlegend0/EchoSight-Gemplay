"""Lumine action token formatting and parsing.

Format (per 200 ms observation window = 6 x 33.33 ms control slices):
    <|action_start|> dX dY dZ ; k1 ; k2 ; k3 ; k4 ; k5 ; k6 <|action_end|>

Example:
    <|action_start|> 92 0 0 ; Shift W ; Shift W ; Shift W ; F W ; F W ; F <|action_end|>
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

ACTION_START = "<|action_start|>"
ACTION_END = "<|action_end|>"
NONE_KEY_TOKEN = "None"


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


def parse_action_token(token: str) -> ActionWindow:
    """Parse a Lumine action token string back into mouse deltas and 6 key slices."""
    text = token.strip()
    if text.startswith(ACTION_START):
        text = text[len(ACTION_START) :].strip()
    if text.endswith(ACTION_END):
        text = text[: -len(ACTION_END)].strip()

    parts = [p.strip() for p in text.split(";")]
    if len(parts) != 7:
        raise ValueError(
            f"Expected 7 semicolon-delimited fields (dX dY dZ + 6 key slices), got {len(parts)}: {token!r}"
        )

    delta_tokens = parts[0].split()
    if len(delta_tokens) != 3:
        raise ValueError(f"Expected 3 integer mouse deltas (dX dY dZ), got {parts[0]!r}")
    dx, dy, dz = int(delta_tokens[0]), int(delta_tokens[1]), int(delta_tokens[2])

    slices: list[tuple[str, ...]] = []
    for raw_slice in parts[1:]:
        if not raw_slice or raw_slice == NONE_KEY_TOKEN:
            slices.append(())
        else:
            slices.append(tuple(raw_slice.split()))

    return ActionWindow(dx=dx, dy=dy, dz=dz, slices=tuple(slices))
