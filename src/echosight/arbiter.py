"""Layer 2 Deterministic Arbiter (CPU State Machine, <5 ms/tick, 0 extra LLM turns).

Implements the locked EchoSight Stateful V1 Arbiter contract from
`docs/STATEFUL_V1_HARNESS_PLAN.md`:
  - 5-slot compact plain-text tick header: `[THREAT CTRL CUR AUD THINK]`
  - Path A threat hysteresis + time-since-threat decay (`T4` -> `T3` -> `T2` 15s -> `T1` 2m -> `T0`)
  - `T4` reflex lockout (forces `L0` empty-thought prefill whenever taking damage)
  - Motion-coupled `STALL` and `LOOP_WARN -> RECOVERY_1` (zero false positives on normal sprint/mining/stealth)
  - 3-state resilient `CUR` (`FREE` / `LOCK` / `?`) with software-cursor safeguard
  - Perceptual stereo L/R audio tag + onset spike detector (`AUD:L2/R7`, `AUD:SPK_L7`, `AUD:N`, `AUD:?`)
  - `is_safe_pause` & menu-safe `inspect_hi_res()` gating
  - 100% deterministic offline replay support for recorded `ticks.jsonl` + frames + stereo WAVs
"""

from __future__ import annotations

import math
import random
from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

from echosight.config import is_non_game_fg_window

THREAT_LEVELS: tuple[str, ...] = ("T0", "T1", "T2", "T3", "T4", "T?")
_THREAT_RANK: dict[str, int] = {"T0": 0, "T1": 1, "T2": 2, "T3": 3, "T4": 4}

_MOVEMENT_KEYS = frozenset({"W", "A", "S", "D", "Up", "Down", "Left", "Right"})
_COMBAT_KEYS = frozenset({"LMB", "RMB", "LB", "RB", "Q", "E", "R", "F", "G", "Space", "Shift", "Ctrl", "C"})
_INTERACT_SUPPRESS_KEYS = frozenset({"LMB", "RMB", "E", "F", "Ctrl", "C"})
_MENU_TOGGLE_KEYS = frozenset({"Tab", "I", "M", "Esc", "B", "J", "K", "O", "P"})

EMPTY_THOUGHT_PREFILL = "<|channel>thought\n<channel|>"
OPEN_THOUGHT_PREFILL = "<|channel>thought\n"


@dataclass(frozen=True)
class ArbiterConfig:
    """Tunable thresholds and timers for the Layer 2 Deterministic Arbiter."""

    tick_period_s: float = 0.20  # 5 Hz nominal

    # Threat hysteresis & decay timers
    threat_step_down_ticks: int = 2
    t2_hold_s: float = 15.0
    t1_to_t0_calm_s: float = 120.0  # 2 minutes of T1 with zero escalation -> T0

    # Visual motion / loading thresholds (computed on 160x90 grayscale downscale)
    frame_eval_w: int = 160
    frame_eval_h: int = 90
    loading_black_mean: float = 8.0
    loading_flat_std: float = 4.0
    loading_debounce_ticks: int = 3

    # Motion-coupled STALL / LOOP_WARN / RECOVERY_1
    stall_mad_thresh: float = 2.0        # mean absolute pixel diff [0..255]
    stall_pan_min: int = 25              # |dx|+|dy| considered active camera pan intent
    stall_ticks: int = 4                 # ~0.8 s of active movement with flat screen
    loop_mad_thresh: float = 3.0         # flat visual progress threshold for loop detection
    loop_warn_ticks: int = 3             # 3 repeated chunks with flat visual -> LOOP_WARN
    recovery_ticks: int = 5              # 5 repeated chunks with flat visual -> RECOVERY_1
    menu_stuck_s: float = 15.0           # 15 s in CUR:FREE with near-zero visual change

    # Software-cursor safeguard (when OS cursor_visible == False)
    soft_cursor_menu_window_ticks: int = 15  # ~3 s after Tab/I/M/Esc key with low global flow
    soft_cursor_flow_thresh: float = 1.5

    # Spatial audio (perceptual L/R 0..9 scale + onset spike)
    audio_floor_dbfs: float = -55.0
    audio_ceil_dbfs: float = -6.0
    audio_spike_delta_db: float = 10.0
    audio_spike_min_level: int = 5

    # Thinking gating budgets & cooldowns
    think_l1_max_tokens: int = 32
    think_l2_max_tokens: int = 80
    think_gameplay_cooldown_s: float = 2.0
    think_menu_cooldown_s: float = 1.5
    think_menu_periodic_ticks: int = 4

    # is_safe_pause calm idle threshold
    safe_pause_calm_idle_s: float = 2.0

    # KV lifecycle thresholds (for global layers kv_base)
    kv_soft_reset_ratio: float = 0.65  # trigger RSTB on is_safe_pause once n_past >= 65% of n_ctx
    kv_hard_reset_margin: int = 512    # force RSTB if remaining global KV < 512 tokens


@dataclass(frozen=True)
class TickObservation:
    """CPU-side inputs consumed by Layer 2 on each tick (live or offline replay)."""

    t_s: float
    frame_gray_small: np.ndarray | None = None  # optional 160x90 uint8 gray; computed if frame_rgb/bgr given
    audio_stereo: np.ndarray | None = None      # shape (N, 2) int16 or float32, or None if unavailable
    cursor_visible: bool | None = None
    cursor_x: int | None = None
    cursor_y: int | None = None
    fg_window: dict | None = None
    target_game: str = ""
    stale_dxgi: bool = False

    # Previous tick's executed action (for motion-coupled stall/loop & calm idle tracking)
    last_dx: int = 0
    last_dy: int = 0
    last_keys: tuple[str, ...] = ()
    last_action_sig: str = ""

    # Previous model-emitted threat tag (or teacher-derived tag during offline formatting)
    model_threat: str | None = None

    # Optional KV cache telemetry from Layer 3 (echosight_runner.exe)
    n_past: int = 0
    n_ctx: int = 16384
    zone_a_dirty: bool = False


@dataclass(frozen=True)
class ArbiterDecision:
    """Immutable Layer 2 output for a single tick."""

    threat: str                  # e.g. "T0", "T0_2m", "T1", "T2_15s", "T3", "T4", "T?"
    threat_base: str             # canonical "T0".."T4" or "T?"
    ctrl: str                    # "OK" | "STALL" | "LOOP_WARN" | "RECOVERY_1" | "MENU_STUCK" | "LOADING"
    cur: str                     # "LOCK" | "FREE" | "?"
    aud: str                     # "AUD:N" | "AUD:L2/R7" | "AUD:SPK_L7" | "AUD:?"
    think: str                   # "L0" | "L1" | "L2"

    # Execution directives for Layer 3 / Runtime
    thought_prefill: str         # EMPTY_THOUGHT_PREFILL for L0, OPEN_THOUGHT_PREFILL for L1/L2
    thought_max_tokens: int      # 0 for L0, 32 for L1, 80 for L2
    flush_action_chunk: bool     # True on RECOVERY_1, MENU_STUCK, LOADING, non-game fg_window
    is_safe_pause: bool          # True when safe to refresh Zone A / prune global KV / run active tools
    allow_inspect_hi_res: bool   # True when safe CUR:FREE menu allows 266-tok hi-res inspection
    paint_cursor: bool           # True strictly when OS cursor is confirmed visible (CUR:FREE)
    kv_action: str               # "APPEND" | "RESET_ZONE_B" | "REFRESH_ZONE_A"

    # Diagnostics
    frame_mad: float
    non_game_fg: bool

    def format_header(
        self,
        *,
        threat_override: str | None = None,
        cur_override: str | None = None,
        aud_override: str | None = None,
        think_override: str | None = None,
    ) -> str:
        """Serialize the locked 5-slot plain-text header: `[THREAT CTRL CUR AUD THINK]`."""
        th = threat_override if threat_override is not None else self.threat
        cu = cur_override if cur_override is not None else self.cur
        au = aud_override if aud_override is not None else self.aud
        tk = think_override if think_override is not None else self.think
        return f"[{th} {self.ctrl} {cu} {au} {tk}]"

    def format_header_with_dropout(
        self,
        rng: random.Random,
        *,
        dropout_prob: float = 0.25,
        think_override: str | None = None,
    ) -> str:
        """Apply independent 20-30% random telemetry dropout to neutral sentinels for SFT parity."""
        if dropout_prob <= 0.0:
            return self.format_header(think_override=think_override)
        th = "T?" if rng.random() < dropout_prob else self.threat
        cu = "?" if rng.random() < dropout_prob else self.cur
        au = "AUD:?" if rng.random() < dropout_prob else self.aud
        return self.format_header(
            threat_override=th,
            cur_override=cu,
            aud_override=au,
            think_override=think_override,
        )


def downsample_gray(
    frame: np.ndarray,
    width: int = 160,
    height: int = 90,
    *,
    is_rgb: bool = False,
) -> np.ndarray:
    """Fast CPU downsample to 160x90 uint8 grayscale for <0.5 ms optical-flow / MAD checks."""
    if frame.ndim == 3:
        code = cv2.COLOR_RGB2GRAY if is_rgb else cv2.COLOR_BGR2GRAY
        gray = cv2.cvtColor(frame, code)
    else:
        gray = frame
    if gray.shape[1] != width or gray.shape[0] != height:
        gray = cv2.resize(gray, (width, height), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(gray, dtype=np.uint8)


def paint_high_contrast_cursor(
    frame_rgb: np.ndarray,
    cursor_x: int | None,
    cursor_y: int | None,
    *,
    src_width: int = 2560,
    src_height: int = 1440,
) -> np.ndarray:
    """Paint a crisp high-contrast sonar-cyan/magenta ring + aim-dot onto an RGB frame (copy).

    Intended strictly for `dec.paint_cursor == True` (`CUR:FREE`) so live inference and
    offline `format_dataset.py` share identical visual cursor grounding.
    """
    out = frame_rgb.copy()
    if cursor_x is None or cursor_y is None or src_width <= 0 or src_height <= 0:
        return out
    h, w = out.shape[:2]
    cx = max(0, min(w - 1, int(round(cursor_x * (w / float(src_width))))))
    cy = max(0, min(h - 1, int(round(cursor_y * (h / float(src_height))))))
    cv2.circle(out, (cx, cy), 10, (0, 0, 0), 3, lineType=cv2.LINE_AA)
    cv2.circle(out, (cx, cy), 10, (0, 245, 255), 2, lineType=cv2.LINE_AA)
    cv2.circle(out, (cx, cy), 3, (255, 40, 180), -1, lineType=cv2.LINE_AA)
    return out


def map_teacher_to_threat(
    event_type: str | None = None,
    threat_level: str | None = None,
) -> str | None:
    """Map explicit teacher `threat_level` (T0-T4) or canonical 27-tag `event_type` to `T0..T4`."""
    if threat_level:
        tl = threat_level.strip().upper()
        if tl in ("T0", "T1", "T2", "T3", "T4", "T?"):
            return tl
    if not event_type:
        return None
    et = event_type.strip().lower()
    if et in ("state_death", "state_hazard", "state_damage", "combat_damage_taken", "combat_critical"):
        return "T4"
    if et.startswith("combat_"):
        return "T3"
    if et == "state_recover":
        return "T2"
    if et in ("stealth_hide", "state_alert") or et.startswith("audio_react"):
        return "T1"
    if et.startswith(("movement_", "world_", "puzzle_", "ui_")) or et in ("state_menu", "none"):
        return "T0"
    return None


def _rms_to_dbfs(rms: float) -> float:
    if rms <= 1e-9:
        return -120.0
    return 20.0 * math.log10(rms)


def _dbfs_to_level(db: float, floor_db: float, ceil_db: float) -> int:
    if db <= floor_db:
        return 0
    if db >= ceil_db:
        return 9
    frac = (db - floor_db) / max(1e-6, ceil_db - floor_db)
    return max(1, min(9, int(round(frac * 9.0))))


def compute_spatial_audio_tag(
    audio_stereo: np.ndarray | None,
    *,
    baseline_db: float,
    cfg: ArbiterConfig,
    allow_spike: bool = True,
) -> tuple[str, float]:
    """Compute perceptual L/R tag (`AUD:N`, `AUD:L2/R7`, `AUD:SPK_L7`, `AUD:?`) and updated baseline dBFS."""
    if not math.isfinite(baseline_db):
        baseline_db = cfg.audio_floor_dbfs
    if audio_stereo is None or audio_stereo.size == 0:
        return "AUD:?", baseline_db

    arr = np.asarray(audio_stereo)
    if arr.dtype == np.int16:
        f = arr.astype(np.float32) * (1.0 / 32768.0)
    else:
        f = np.nan_to_num(arr.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)

    if f.ndim == 1:
        rms_l = rms_r = float(np.sqrt(np.mean(f * f)))
    elif f.shape[1] == 2:
        rms_l = float(np.sqrt(np.mean(f[:, 0] * f[:, 0])))
        rms_r = float(np.sqrt(np.mean(f[:, 1] * f[:, 1])))
    elif f.shape[1] > 2:
        left_ch = f[:, 0::2].mean(axis=1)
        right_ch = f[:, 1::2].mean(axis=1)
        rms_l = float(np.sqrt(np.mean(left_ch * left_ch)))
        rms_r = float(np.sqrt(np.mean(right_ch * right_ch)))
    else:
        rms_l = rms_r = float(np.sqrt(np.mean(f * f)))

    db_l = _rms_to_dbfs(rms_l)
    db_r = _rms_to_dbfs(rms_r)
    db_max = max(db_l, db_r)

    lvl_l = _dbfs_to_level(db_l, cfg.audio_floor_dbfs, cfg.audio_ceil_dbfs)
    lvl_r = _dbfs_to_level(db_r, cfg.audio_floor_dbfs, cfg.audio_ceil_dbfs)
    lvl_max = max(lvl_l, lvl_r)

    clamped_db = max(cfg.audio_floor_dbfs, db_max)
    if not allow_spike:
        is_spike = False
        new_baseline = clamped_db
    else:
        is_spike = (lvl_max >= cfg.audio_spike_min_level) and ((db_max - baseline_db) >= cfg.audio_spike_delta_db)
        new_baseline = 0.85 * baseline_db + 0.15 * clamped_db

    if lvl_l == 0 and lvl_r == 0:
        return "AUD:N", new_baseline

    if is_spike:
        if lvl_l >= lvl_r + 2:
            return f"AUD:SPK_L{lvl_l}", new_baseline
        if lvl_r >= lvl_l + 2:
            return f"AUD:SPK_R{lvl_r}", new_baseline
        return f"AUD:SPK_C{lvl_max}", new_baseline

    return f"AUD:L{lvl_l}/R{lvl_r}", new_baseline


class DeterministicArbiter:
    """Stateful, deterministic CPU Layer 2 Arbiter (<5 ms/tick)."""

    def __init__(self, cfg: ArbiterConfig | None = None) -> None:
        self.cfg = cfg or ArbiterConfig()
        self.reset()

    def reset(self) -> None:
        self._prev_gray: np.ndarray | None = None
        self._last_t: float | None = None
        self._clock_s: float = 0.0

        # Threat state machine
        self._threat_base: str = "T?"
        self._step_down_streak: int = 0
        self._t2_entered_t: float = 0.0
        self._t1_entered_t: float = 0.0
        self._t0_entered_t: float = 0.0

        # Control / deadlock counters
        self._loading_streak: int = 0
        self._stall_streak: int = 0
        self._loop_streak: int = 0
        self._recent_actions: deque[str] = deque(maxlen=6)
        self._menu_static_s: float = 0.0

        # Cursor / software-cursor heuristic state
        self._prev_cur: str = "?"
        self._menu_key_cooldown_ticks: int = 0

        # Audio baseline
        self._audio_baseline_db: float = self.cfg.audio_floor_dbfs
        self._audio_initialized: bool = False

        # Thinking & safe-pause timers
        self._last_think_t: float = -999.0
        self._last_think_level: str = "L0"
        self._menu_ticks_since_think: int = 0
        self._calm_idle_s: float = 0.0

    def _bucket_action_sig(self, sig: str, dx: int, dy: int) -> str:
        """Normalize raw action signature with coarse dx/dy buckets so ±1 px jitter doesn't defeat loop detection."""
        s = sig.strip()
        if not s:
            return ""
        step = max(1, int(self.cfg.stall_pan_min))
        bx = int(round(dx / float(step)))
        by = int(round(dy / float(step)))
        parts = s.split(";", 1)
        tail = parts[1].strip() if len(parts) > 1 else s
        return f"{bx},{by};{tail}"

    def _snapshot_state(self) -> dict:
        snap = dict(self.__dict__)
        snap["_recent_actions"] = deque(self._recent_actions, maxlen=self._recent_actions.maxlen)
        return snap

    def _restore_state(self, snap: dict) -> None:
        self.__dict__.clear()
        self.__dict__.update(snap)

    def _normalize_threat_input(self, raw: str | None) -> str | None:
        if not raw:
            return None
        s = raw.strip().upper()
        if s.startswith("T0"):
            return "T0"
        if s.startswith("T2"):
            return "T2"
        if s in ("T1", "T3", "T4", "T?"):
            return s
        return None

    def _update_threat(self, raw_threat: str | None, t_s: float) -> tuple[str, str]:
        """Update threat hysteresis & decay timers; returns (formatted_tag, base_level)."""
        obs = self._normalize_threat_input(raw_threat)

        # First valid threat observation initializes state immediately
        if self._threat_base == "T?":
            if obs is None or obs == "T?":
                return "T?", "T?"
            self._threat_base = obs
            self._step_down_streak = 0
            if obs == "T2":
                self._t2_entered_t = t_s
            elif obs == "T1":
                self._t1_entered_t = t_s
            elif obs == "T0":
                self._t0_entered_t = t_s
            return self._format_threat(t_s), self._threat_base

        cur_rank = _THREAT_RANK[self._threat_base]

        # Fast-ramp escalation (1 tick) and same-tier hold-timer refresh
        if obs in _THREAT_RANK and _THREAT_RANK[obs] >= cur_rank:
            if _THREAT_RANK[obs] > cur_rank:
                self._threat_base = obs
            self._step_down_streak = 0
            if obs == "T2":
                self._t2_entered_t = t_s
            elif obs == "T1":
                self._t1_entered_t = t_s
            return self._format_threat(t_s), self._threat_base

        # Slow-decay rules (only explicit lower-rank T0..T3 counts as calm evidence; T? and None do not)
        is_lower_calm = obs in _THREAT_RANK and _THREAT_RANK[obs] < cur_rank
        if self._threat_base == "T4":
            if is_lower_calm:
                self._step_down_streak += 1
                if self._step_down_streak >= self.cfg.threat_step_down_ticks:
                    self._threat_base = "T3"
                    self._step_down_streak = 0
            else:
                self._step_down_streak = 0
        elif self._threat_base == "T3":
            if is_lower_calm:
                self._step_down_streak += 1
                if self._step_down_streak >= self.cfg.threat_step_down_ticks:
                    self._threat_base = "T2"
                    self._t2_entered_t = t_s
                    self._step_down_streak = 0
            else:
                self._step_down_streak = 0
        elif self._threat_base == "T2":
            if (t_s - self._t2_entered_t) >= self.cfg.t2_hold_s:
                self._threat_base = "T1"
                self._t1_entered_t = t_s
                self._step_down_streak = 0
        elif self._threat_base == "T1":
            if (t_s - self._t1_entered_t) >= self.cfg.t1_to_t0_calm_s:
                self._threat_base = "T0"
                self._t0_entered_t = t_s
                self._step_down_streak = 0

        return self._format_threat(t_s), self._threat_base

    def _format_threat(self, t_s: float) -> str:
        if self._threat_base == "T2":
            elapsed = max(0.0, t_s - self._t2_entered_t)
            rem = max(1, min(int(math.ceil(self.cfg.t2_hold_s)), int(math.ceil(self.cfg.t2_hold_s - elapsed))))
            return f"T2_{rem}s"
        if self._threat_base == "T0":
            elapsed = max(0.0, t_s - self._t0_entered_t)
            mins = int(elapsed // 60.0)
            if mins >= 1:
                return f"T0_{min(mins, 99)}m"
            return "T0"
        return self._threat_base

    def step(self, obs: TickObservation) -> ArbiterDecision:
        """Advance the Arbiter by one tick and return the deterministic decision."""
        t_valid = isinstance(obs.t_s, (int, float)) and math.isfinite(obs.t_s)
        if self._last_t is None:
            dt = self.cfg.tick_period_s
            self._clock_s = float(obs.t_s) if t_valid else 0.0
            if t_valid:
                self._last_t = float(obs.t_s)
        else:
            if t_valid:
                raw_dt = max(0.0, float(obs.t_s) - self._last_t)
                dt = min(2.0, raw_dt)
                self._clock_s += raw_dt
                self._last_t = float(obs.t_s)
            else:
                dt = self.cfg.tick_period_s
                self._clock_s += dt
        now_s = self._clock_s

        # 1. Foreground window safety check
        non_game_fg = is_non_game_fg_window(obs.fg_window, obs.target_game)

        # Pre-compute key intent before loading & cursor checks
        keys_set = set(obs.last_keys)
        has_move_key = bool(keys_set & _MOVEMENT_KEYS)
        has_menu_key_held = bool(keys_set & _MENU_TOGGLE_KEYS)
        has_interact_suppress = bool(keys_set & _INTERACT_SUPPRESS_KEYS)
        has_movement_intent = has_move_key and not has_menu_key_held and not has_interact_suppress

        # 2. Frame-delta (MAD) & blackout/loading detection
        frame_mad = 0.0
        is_black_or_flat = False
        if obs.frame_gray_small is not None and obs.frame_gray_small.size > 0:
            cur_gray = obs.frame_gray_small
            mean_arr, std_arr = cv2.meanStdDev(cur_gray)
            mean_val = float(mean_arr[0, 0])
            std_val = float(std_arr[0, 0])
            if self._prev_gray is not None and self._prev_gray.shape == cur_gray.shape:
                frame_mad = float(cv2.absdiff(cur_gray, self._prev_gray).mean())
            else:
                frame_mad = 10.0  # first frame assumed non-stalled
            self._prev_gray = cur_gray
            is_solid_flat = std_val <= 1.5
            is_dark_static = (
                mean_val <= self.cfg.loading_black_mean
                and std_val <= 10.0
                and frame_mad < self.cfg.stall_mad_thresh
                and not has_movement_intent
            )
            is_flat_static = (
                std_val <= self.cfg.loading_flat_std
                and frame_mad < self.cfg.stall_mad_thresh
                and not has_movement_intent
            )
            is_black_or_flat = is_solid_flat or is_dark_static or is_flat_static
        else:
            frame_mad = 10.0

        # 3. 3-state resilient cursor detection (FREE / LOCK / ?)
        if keys_set & _MENU_TOGGLE_KEYS:
            self._menu_key_cooldown_ticks = self.cfg.soft_cursor_menu_window_ticks
        elif self._menu_key_cooldown_ticks > 0:
            self._menu_key_cooldown_ticks -= 1

        if obs.cursor_visible is True:
            cur = "FREE"
            paint_cursor = True
        elif obs.cursor_visible is None:
            cur = "?"
            paint_cursor = False
        else:
            # OS cursor hidden: guard against games that draw software cursors in menus
            mouse_moved = (abs(obs.last_dx) + abs(obs.last_dy)) > 15
            ui_like_static = frame_mad < self.cfg.soft_cursor_flow_thresh
            if ui_like_static and (mouse_moved or self._menu_key_cooldown_ticks > 0):
                cur = "?"
            else:
                cur = "LOCK"
            paint_cursor = False

        # 4. Loading debounce (black/flat screen OR stale DXGI with zero input outside FREE menus)
        stale_loading = (
            obs.stale_dxgi
            and cur != "FREE"
            and not obs.last_keys
            and obs.last_dx == 0
            and obs.last_dy == 0
        )
        if is_black_or_flat or stale_loading:
            self._loading_streak += 1
        else:
            self._loading_streak = 0
        is_loading = self._loading_streak >= self.cfg.loading_debounce_ticks

        # 5. Spatial stereo audio (seed ambient baseline on first valid slice so tick 0 never false-spikes)
        has_aud = obs.audio_stereo is not None and obs.audio_stereo.size > 0
        aud_tag, self._audio_baseline_db = compute_spatial_audio_tag(
            obs.audio_stereo,
            baseline_db=self._audio_baseline_db,
            cfg=self.cfg,
            allow_spike=self._audio_initialized,
        )
        if has_aud:
            self._audio_initialized = True

        # 6. Threat hysteresis & time-since-threat decay (driven by monotonic clock)
        threat_tag, threat_base = self._update_threat(obs.model_threat, now_s)

        # 7. Motion-coupled STALL, LOOP_WARN -> RECOVERY_1, and MENU_STUCK
        if not is_loading and cur != "FREE" and has_movement_intent and frame_mad < self.cfg.stall_mad_thresh:
            self._stall_streak += 1
        else:
            self._stall_streak = 0

        # Loop detection: ONLY increments when visual progress is ALSO flat!
        sig = self._bucket_action_sig(obs.last_action_sig, obs.last_dx, obs.last_dy)
        if not is_loading and cur != "FREE" and sig and has_movement_intent and frame_mad < self.cfg.loop_mad_thresh:
            is_repeat = len(self._recent_actions) >= 1 and (
                self._recent_actions[-1] == sig
                or (len(self._recent_actions) >= 2 and self._recent_actions[-2] == sig)
            )
            if is_repeat:
                self._loop_streak += 1
            else:
                self._loop_streak = 1
            self._recent_actions.append(sig)
        else:
            self._loop_streak = 0
            if sig:
                self._recent_actions.append(sig)

        # Menu stuck timer: only advances when menu input was attempted without visual progress
        has_menu_input = bool(obs.last_keys) or abs(obs.last_dx) >= 3 or abs(obs.last_dy) >= 3
        if cur in ("FREE", "?") and not is_loading and frame_mad < self.cfg.stall_mad_thresh:
            if has_menu_input:
                self._menu_static_s += dt
        else:
            self._menu_static_s = 0.0

        # Strict priority order for CTRL (sustained STALL also escalates to RECOVERY_1)
        if is_loading:
            ctrl = "LOADING"
        elif self._menu_static_s >= self.cfg.menu_stuck_s:
            ctrl = "MENU_STUCK"
        elif self._loop_streak >= self.cfg.recovery_ticks or self._stall_streak >= self.cfg.recovery_ticks + 2:
            ctrl = "RECOVERY_1"
        elif self._loop_streak >= self.cfg.loop_warn_ticks:
            ctrl = "LOOP_WARN"
        elif self._stall_streak >= self.cfg.stall_ticks:
            ctrl = "STALL"
        else:
            ctrl = "OK"

        # 8. Calm idle tracking & is_safe_pause
        is_idle_input = (
            not (keys_set & _MOVEMENT_KEYS)
            and not (keys_set & _COMBAT_KEYS)
            and abs(obs.last_dx) < 5
            and abs(obs.last_dy) < 5
        )
        if threat_base in ("T0", "T?") and is_idle_input and not is_loading:
            self._calm_idle_s += dt
        else:
            self._calm_idle_s = 0.0

        safe_threat = threat_base in ("T0", "T1", "T?")
        is_safe_pause = (
            is_loading
            or non_game_fg
            or (cur == "FREE" and safe_threat)
            or (threat_base in ("T0", "T?") and self._calm_idle_s >= self.cfg.safe_pause_calm_idle_s)
        )

        # 9. KV-safe Thinking Gating (T4 hard reflex lockout has highest priority!)
        entered_menu = cur == "FREE" and self._prev_cur != "FREE"
        if cur == "FREE":
            self._menu_ticks_since_think += 1
        else:
            self._menu_ticks_since_think = 0

        think = "L0"
        thought_max_tokens = 0
        since_think = now_s - self._last_think_t

        if threat_base == "T4":
            # Hard reflex lockout: NEVER stall for thought when actively taking damage!
            think = "L0"
            thought_max_tokens = 0
        elif ctrl in ("RECOVERY_1", "MENU_STUCK"):
            if since_think >= self.cfg.think_gameplay_cooldown_s or self._last_think_level != "L2":
                think = "L2"
                thought_max_tokens = self.cfg.think_l2_max_tokens
                self._last_think_t = now_s
                self._last_think_level = "L2"
        elif ctrl in ("STALL", "LOOP_WARN"):
            if since_think >= self.cfg.think_gameplay_cooldown_s:
                think = "L1"
                thought_max_tokens = self.cfg.think_l1_max_tokens
                self._last_think_t = now_s
                self._last_think_level = "L1"
        elif cur == "FREE" and not is_loading:
            if entered_menu:
                think = "L2"
                thought_max_tokens = self.cfg.think_l2_max_tokens
                self._last_think_t = now_s
                self._last_think_level = "L2"
                self._menu_ticks_since_think = 0
            elif (
                self._menu_ticks_since_think >= self.cfg.think_menu_periodic_ticks
                and since_think >= self.cfg.think_menu_cooldown_s
            ):
                think = "L1"
                thought_max_tokens = self.cfg.think_l1_max_tokens
                self._last_think_t = now_s
                self._last_think_level = "L1"
                self._menu_ticks_since_think = 0

        thought_prefill = EMPTY_THOUGHT_PREFILL if think == "L0" else OPEN_THOUGHT_PREFILL
        flush_action_chunk = non_game_fg or ctrl in ("LOADING", "RECOVERY_1", "MENU_STUCK")
        allow_inspect_hi_res = (cur == "FREE") and safe_threat and (threat_base != "T4") and (not is_loading)

        # 10. KV Lifecycle directive (Zone A refresh or opportunistic/hard Zone B reset)
        n_ctx = max(1024, int(obs.n_ctx))
        if is_safe_pause and obs.zone_a_dirty:
            kv_action = "REFRESH_ZONE_A"
        elif obs.n_past + self.cfg.kv_hard_reset_margin >= n_ctx:
            kv_action = "RESET_ZONE_B"
        elif is_safe_pause and obs.n_past >= int(n_ctx * self.cfg.kv_soft_reset_ratio):
            kv_action = "RESET_ZONE_B"
        else:
            kv_action = "APPEND"

        self._prev_cur = cur

        return ArbiterDecision(
            threat=threat_tag,
            threat_base=threat_base,
            ctrl=ctrl,
            cur=cur,
            aud=aud_tag,
            think=think,
            thought_prefill=thought_prefill,
            thought_max_tokens=thought_max_tokens,
            flush_action_chunk=flush_action_chunk,
            is_safe_pause=is_safe_pause,
            allow_inspect_hi_res=allow_inspect_hi_res,
            paint_cursor=paint_cursor,
            kv_action=kv_action,
            frame_mad=round(frame_mad, 3),
            non_game_fg=non_game_fg,
        )

    def safe_step(self, obs: TickObservation) -> ArbiterDecision:
        """Isolated exception guard: rolls back partial state and falls back to neutral sentinels."""
        snap = self._snapshot_state()
        try:
            return self.step(obs)
        except Exception:
            self._restore_state(snap)
            try:
                non_game_fg = is_non_game_fg_window(obs.fg_window, obs.target_game)
            except Exception:
                non_game_fg = False
            return ArbiterDecision(
                threat="T?",
                threat_base="T?",
                ctrl="OK",
                cur="?",
                aud="AUD:?",
                think="L0",
                thought_prefill=EMPTY_THOUGHT_PREFILL,
                thought_max_tokens=0,
                flush_action_chunk=non_game_fg,
                is_safe_pause=non_game_fg,
                allow_inspect_hi_res=False,
                paint_cursor=False,
                kv_action="APPEND",
                frame_mad=0.0,
                non_game_fg=non_game_fg,
            )
