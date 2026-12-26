"""Pass 2 Final Fusion Executor for EchoSight Local Distillation Pipeline.

Runs ONCE per locked hopper batch after Pass 1 finishes and the R9700 swaps
from `Muse Glimmer 1.5` to `Qwen4-35B-A3B` in Unsloth Studio.

Fuses:
  - Pass 1 visual drafts (`queue/pass1_visual/<clip_id>.visual.jsonl`)
  - Pass 1 audio tracks (`queue/pass1_audio/<clip_id>.audio.jsonl`)
  - 30 Hz input logs (`queue/raw/**/<clip_id>.input.jsonl`)

Into:
  - Minified `prefix_action` JSONL (`queue/pass2_final/prefix_action.jsonl`):
      {"clip":"palworld_001","hero":false,"seq":[{"t":3.2,"a":"combat_fire_hit","src":"v+a+i"}]}
  - Hero clip list (`queue/pass2_final/hero_clips.txt`)
  - Gemini Graduation Rubric queue (`queue/pass2_final/gemini_graduation.jsonl`)
  - Verification receipt (`receipts/pass2_done.json`)
  - Optional Gemma 4 SFT companion JSONL (`--export-gemma4`, aligned to `train_gemma4.jsonl`)
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from _common import (  # noqa: E402
    CANONICAL_EVENT_TAGS,
    DEFAULT_HERO_CRITERIA,
    PASS2_DEFAULT_MODEL,
    ClipItem,
    NonRetryableAPIError,
    StopClock,
    UnslothOpenAIClient,
    append_completed_clip_ids,
    atomic_write_json,
    atomic_write_jsonl,
    atomic_write_text,
    clear_worker_heartbeat,
    default_workspace_root,
    discover_clips,
    ensure_workspace_dirs,
    get_manifest_batch_defaults,
    load_active_batch,
    load_completed_clip_ids,
    load_manifest,
    read_jsonl,
    run_with_single_retry,
    slugify_label,
    touch_worker_heartbeat,
    update_active_batch_state,
    utc_now_iso,
)

VALID_SRC_VALUES = frozenset({"v", "a", "i", "v+a", "v+i", "a+i", "v+a+i"})

# Canonical 10-mode screen/UI taxonomy (full parity with src/echosight/distillation.py)
UI_MODE_TAGS: tuple[str, ...] = (
    "gameplay",
    "build_mode",
    "inventory",
    "crafting",
    "menu",
    "dialogue",
    "map",
    "radial_wheel",
    "loading",
    "cutscene",
)
UI_MODE_SET: frozenset[str] = frozenset(UI_MODE_TAGS)

GEMINI_GRADUATION_RUBRIC: tuple[str, ...] = (
    "audio_visual_conflict",
    "failure_or_recovery",
    "dense_combat_chain",
    "complex_ui_or_ocr",
    "low_confidence_or_sparse_visual",
)

GAME_DISPLAY_NAMES: dict[str, str] = {
    "palworld": "Palworld",
    "cyberpunk": "Cyberpunk 2077",
    "cyberpunk2077": "Cyberpunk 2077",
    "cp2077": "Cyberpunk 2077",
}


def _display_game(slug: str) -> str:
    low = slug.strip().lower()
    if low in GAME_DISPLAY_NAMES:
        return GAME_DISPLAY_NAMES[low]
    return slug.replace("_", " ").title() if low != "unknown" else "Unknown"


def _event_category(event_type: str) -> str:
    if event_type.startswith("movement_"):
        return "movement"
    if event_type.startswith(("combat_", "stealth_")):
        return "combat"
    if event_type.startswith(("world_", "puzzle_", "audio_")):
        return "world"
    if event_type.startswith("state_") or event_type == "none":
        return "state"
    return "custom"


def _build_fusion_system_prompt(strict_tags: bool, *, has_mic_narration: bool = False) -> str:
    if strict_tags:
        tag_rule = (
            "Each `a` value MUST be strictly one of these 27 canonical tags: "
            + ", ".join(CANONICAL_EVENT_TAGS)
            + "."
        )
    else:
        tag_rule = (
            "Each `a` value should be a concise, rich lowercase snake_case semantic action label "
            "(e.g. `combat_fire_hit`, `reload_behind_cover`, `pal_sphere_throw`, `ui_inventory_open`, "
            "`evade_dodge_roll`, `audio_react_footsteps`) capturing exact player intent and outcome."
        )
    return (
        "You are EchoSight Pass 2 Fusion Executor running on Qwen4-35B-A3B. "
        "Given clock-aligned visual, preceding audio, and causal 30 Hz response inputs for a single-player "
        "gameplay clip, fuse them into ONE minified JSON object with keys `clip`, `hero`, `graduate_gemini`, "
        "`graduation_reasons`, and `seq`.\n"
        f"- {tag_rule}\n"
        "- `src` must indicate which modalities corroborated the event using `+`-joined letters from "
        "{v, a, i} in order: one of `v`, `a`, `i`, `v+a`, `v+i`, `a+i`, `v+a+i`.\n"
        "- `ui_mode` must be one of the 10 canonical screen modes: "
        + ", ".join(UI_MODE_TAGS)
        + ".\n"
        "- `threat_level` must be one of: T0 (safe), T1 (alert), T2 (recent threat), "
        "T3 (active combat), T4 (actively taking damage / imminent danger), or T? (ambiguous).\n"
        "- `needs_thought` must be false for routine steady-state reflex windows (`movement_std` or `none` "
        "with no decision/transition) and ALWAYS false when `threat_level` is `T4` (taking damage forces "
        "L0 reflex lockout); set true for non-T4 combat, transitions, UI/menu entry, building, audio cues, "
        "hazards, or recovery.\n"
        "- `thought` must be 1-2 short first-person agent sentences (<=35 words, Observation -> Intent) "
        "grounded in visuals/audio at or before `t`.\n"
        "- Set `hero` to true ONLY if the clip satisfies one or more of the provided `hero_criteria`.\n"
        "- Gemini Graduation Rubric (STRICT — target only the top ~10-20% hardest/highest-value clips): "
        "set `graduate_gemini` to true and list matching `graduation_reasons` from ["
        + ", ".join(GEMINI_GRADUATION_RUBRIC)
        + "] ONLY when a clip has genuine ambiguity or high training value: "
        "(a) `audio_visual_conflict`: audio cue directly contradicts visual draft; "
        "(b) `failure_or_recovery`: player death, shield break, panic heal, or stuck-recovery; "
        "(c) `dense_combat_chain`: rapid multi-target combat with 3+ distinct combat exchanges; "
        "(d) `complex_ui_or_ocr`: ONLY ambiguous/conflicting error banners (e.g. Build Mode red-banner false positives "
        "where placement may have succeeded) or unreadable critical UI — NEVER normal game HUDs, HP bars, compasses, "
        "standard inventory/stats/radial menus, or routine gathering; "
        "(e) `low_confidence_or_sparse_visual`: visual draft is missing/contradicts heavy 30 Hz inputs. "
        "For normal exploration, gathering, standard menus, and clean routine gameplay, ALWAYS set "
        "`graduate_gemini: false` and `graduation_reasons: []`.\n"
        "- Output ONLY valid JSON matching the schema. No markdown fences or prose."
        + (
            "\n- Optional `mic_narration` entries are human think-aloud intent hints ONLY — NEVER in-game audio. "
            "NEVER add `a` to `src` because of `mic_narration` (`a` is strictly in-game audio). "
            "NEVER leak future info into an earlier `thought`, and NEVER copy conversational filler or PTT chatter."
            if has_mic_narration
            else ""
        )
    )


def build_fusion_response_schema(strict_tags: bool = False) -> dict[str, Any]:
    """Strict OpenAI/GBNF JSON schema with every property listed in `required` (P1-4)."""
    action_schema: dict[str, Any] = {"type": "string"}
    if strict_tags:
        action_schema["enum"] = list(CANONICAL_EVENT_TAGS)

    return {
        "type": "json_schema",
        "json_schema": {
            "name": "pass2_prefix_action",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {
                    "clip": {"type": "string"},
                    "hero": {"type": "boolean"},
                    "graduate_gemini": {"type": "boolean"},
                    "graduation_reasons": {
                        "type": "array",
                        "items": {"type": "string", "enum": list(GEMINI_GRADUATION_RUBRIC)},
                    },
                    "seq": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "t": {"type": "number"},
                                "a": action_schema,
                                "src": {"type": "string", "enum": sorted(VALID_SRC_VALUES)},
                                "ui_mode": {"type": "string", "enum": list(UI_MODE_TAGS)},
                                "threat_level": {"type": "string", "enum": ["T0", "T1", "T2", "T3", "T4", "T?"]},
                                "needs_thought": {"type": "boolean"},
                                "thought": {"type": "string"},
                            },
                            "required": ["t", "a", "src", "ui_mode", "threat_level", "needs_thought", "thought"],
                            "additionalProperties": False,
                        },
                    },
                },
                "required": ["clip", "hero", "graduate_gemini", "graduation_reasons", "seq"],
                "additionalProperties": False,
            },
        },
    }


def _format_audio_entry(rec: dict[str, Any]) -> str:
    p = rec.get("p")
    p_str = f" ({float(p):.2f})" if p is not None else ""
    if rec.get("dialogue"):
        return f'dialogue="{rec["dialogue"]}"{p_str}'
    sfx = rec.get("sfx") or "unknown"
    return f"sfx={sfx}{p_str}"


def _summarize_input_window(
    input_records: list[dict[str, Any]],
    t_anchor: float,
    *,
    forward_window_s: float = 0.25,
) -> list[str]:
    """Summarize causal 30 Hz response inputs in [t_anchor, t_anchor + forward_window_s] (P1-6).

    Skips `stale_dxgi=True` and `redacted=True` rows.
    """
    t_lo = t_anchor - 0.02
    t_hi = t_anchor + forward_window_s
    matched: list[dict[str, Any]] = []
    for rec in input_records:
        if rec.get("stale_dxgi") or rec.get("redacted"):
            continue
        t_val = rec.get("t_start", rec.get("t"))
        if t_val is None:
            continue
        t_float = float(t_val)
        if t_lo <= t_float <= t_hi:
            matched.append(rec)

    if not matched:
        return []

    tokens: list[str] = []
    seen_keys: set[str] = set()
    dx_sum = 0
    dy_sum = 0
    dz_sum = 0

    for rec in matched:
        subticks = rec.get("subticks")
        rows = subticks if isinstance(subticks, list) else [rec]
        for row in rows:
            dx_sum += int(row.get("dx", 0) or 0)
            dy_sum += int(row.get("dy", 0) or 0)
            dz_sum += int(row.get("dz", 0) or 0)
            for key_field in ("keys", "buttons", "events"):
                vals = row.get(key_field)
                if isinstance(vals, list):
                    for k in vals:
                        k_str = str(k).strip()
                        if k_str and k_str not in seen_keys:
                            seen_keys.add(k_str)
                            tokens.append(k_str)
            if row.get("mouse_left") in (True, "down", 1) and "LMB" not in seen_keys:
                seen_keys.add("LMB")
                tokens.append("LMB")
            if row.get("mouse_right") in (True, "down", 1) and "RMB" not in seen_keys:
                seen_keys.add("RMB")
                tokens.append("RMB")

    if dx_sum != 0 or dy_sum != 0:
        tokens.append(f"dx:{dx_sum:+d},dy:{dy_sum:+d}")
    if dz_sum != 0:
        tokens.append(f"dz:{dz_sum:+d}")
    return tokens


def build_unified_merge_payload(
    clip: ClipItem,
    *,
    visual_records: list[dict[str, Any]],
    audio_records: list[dict[str, Any]],
    input_records: list[dict[str, Any]],
    narration_records: list[dict[str, Any]] | None = None,
    hero_criteria: list[str] | None = None,
    audio_lookback_s: float = 0.35,
    input_lookahead_s: float = 0.25,
) -> dict[str, Any]:
    """Build causal Unified Merge Schema (Pass 2 Input) JSON object for a clip (P1-6)."""
    duration_s = 0.0
    for rec in visual_records:
        duration_s = max(duration_s, float(rec.get("duration_s", 0.0) or 0.0), float(rec.get("t", 0.0) or 0.0))
    for rec in audio_records:
        duration_s = max(duration_s, float(rec.get("t_end", 0.0) or 0.0))
    for rec in input_records:
        duration_s = max(duration_s, float(rec.get("t_end", rec.get("t", 0.0)) or 0.0))

    anchors: list[tuple[float, str]] = []
    for rec in visual_records:
        t_val = round(float(rec.get("t", 0.0)), 2)
        vis = str(rec.get("visual", "")).strip()
        hud = str(rec.get("hud") or "").strip()
        full_vis = f"{vis} | HUD: {hud}" if hud else vis
        anchors.append((t_val, full_vis))

    for rec in audio_records:
        t_audio = round(float(rec.get("t_start", 0.0)), 2)
        if not any(abs(t_audio - t_vis) <= audio_lookback_s for t_vis, _ in anchors):
            anchors.append((t_audio, ""))

    anchors.sort(key=lambda item: item[0])

    events: list[dict[str, Any]] = []
    for t_val, vis_text in anchors:
        # Causal audio window: audio audible at or just before t_val ([t_val - lookback, t_val + 0.05])
        audio_near = [
            _format_audio_entry(a)
            for a in audio_records
            if float(a.get("t_start", 0.0)) <= t_val + 0.05
            and float(a.get("t_end", a.get("t_start", 0.0))) >= t_val - audio_lookback_s
        ]
        # Causal input window: player response in [t_val, t_val + lookahead]
        input_near = _summarize_input_window(input_records, t_val, forward_window_s=input_lookahead_s)
        events.append(
            {
                "t": round(t_val, 2),
                "visual": vis_text,
                "audio": audio_near,
                "input": input_near,
            }
        )

    payload: dict[str, Any] = {
        "clip_id": clip.clip_id,
        "game": _display_game(clip.game),
        "duration_s": round(duration_s, 2),
        "events": events,
        "hero_criteria": list(hero_criteria or DEFAULT_HERO_CRITERIA),
    }
    if narration_records:
        clean_narr = [
            {
                "t_start": round(float(n.get("t_start", 0.0) or 0.0), 2),
                "t_end": round(float(n.get("t_end", n.get("t_start", 0.0)) or 0.0), 2),
                "text": str(n.get("text") or "").strip(),
            }
            for n in narration_records
            if str(n.get("text") or "").strip()
        ]
        if clean_narr:
            payload["mic_narration"] = clean_narr
    return payload


def _normalize_src(raw_src: str) -> str:
    parts = [p.strip().lower() for p in raw_src.replace(",", "+").split("+") if p.strip()]
    ordered = [m for m in ("v", "a", "i") if m in parts]
    joined = "+".join(ordered)
    if joined not in VALID_SRC_VALUES:
        raise ValueError(f"Invalid modality src: {raw_src!r}")
    return joined


def parse_and_validate_fusion_output(
    raw_content: str,
    *,
    expected_clip_id: str,
    strict_tags: bool = False,
) -> dict[str, Any]:
    """Validate and normalize Pass 2 output into Target minified output line.json (P2-8)."""
    text = raw_content.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    parsed = json.loads(text.strip())
    if not isinstance(parsed, dict):
        raise ValueError("Pass 2 fusion output must be a JSON object")

    clip_id = str(parsed.get("clip") or "").strip()
    if clip_id != expected_clip_id:
        raise ValueError(f"Pass 2 clip ID mismatch: expected '{expected_clip_id}', got '{clip_id}'")

    hero = bool(parsed.get("hero", False))
    raw_seq = parsed.get("seq")
    if not isinstance(raw_seq, list):
        raise ValueError(f"Missing or invalid 'seq' array for clip '{expected_clip_id}'")

    clean_seq: list[dict[str, Any]] = []
    canonical_set = set(CANONICAL_EVENT_TAGS)
    for item in raw_seq:
        if not isinstance(item, dict):
            continue
        t_val = round(float(item["t"]), 2)
        action = slugify_label(str(item["a"]))
        if strict_tags and action not in canonical_set:
            raise ValueError(f"Action '{action}' is not in the 27 canonical tags (--strict-tags)")
        src = _normalize_src(str(item["src"]))
        raw_ui = str(item.get("ui_mode") or "gameplay").strip().lower()
        ui_mode = raw_ui if raw_ui in UI_MODE_SET else "gameplay"
        raw_th = str(item.get("threat_level") or "T?").strip().upper()
        threat_level = raw_th if raw_th in ("T0", "T1", "T2", "T3", "T4", "T?") else "T?"
        needs_thought = bool(item.get("needs_thought", True)) and threat_level != "T4"
        thought = str(item.get("thought") or "").strip()
        step_entry: dict[str, Any] = {
            "t": t_val,
            "a": action,
            "src": src,
            "_ui_mode": ui_mode,
            "_threat_level": threat_level,
            "_needs_thought": needs_thought,
        }
        if thought:
            step_entry["_thought"] = thought
        clean_seq.append(step_entry)

    clean_seq.sort(key=lambda e: e["t"])
    result: dict[str, Any] = {"clip": clip_id, "hero": hero, "seq": clean_seq}
    if "graduate_gemini" in parsed or "graduation_reasons" in parsed:
        raw_reasons = parsed.get("graduation_reasons") or []
        valid_rubric = set(GEMINI_GRADUATION_RUBRIC)
        reasons = [str(r) for r in raw_reasons if str(r) in valid_rubric]
        # Respect explicit `graduate_gemini: false` (P1-6)
        grad_flag = bool(parsed.get("graduate_gemini", False))
        result["_graduate_gemini"] = grad_flag
        result["_graduation_reasons"] = reasons if grad_flag else []
    return result


def strip_internal_fields(record: dict[str, Any]) -> dict[str, Any]:
    """Return the exact Target minified output line.json dict without internal rubric/SFT keys."""
    clean_seq = [{"t": s["t"], "a": s["a"], "src": s["src"]} for s in record.get("seq", [])]
    return {"clip": record["clip"], "hero": bool(record["hero"]), "seq": clean_seq}


def _merge_jsonl_by_key(existing: list[dict[str, Any]], incoming: list[dict[str, Any]], key: str) -> list[dict[str, Any]]:
    merged: dict[str, dict[str, Any]] = {}
    for row in existing:
        k = str(row.get(key, ""))
        if k:
            merged[k] = row
    for row in incoming:
        k = str(row.get(key, ""))
        if k:
            merged[k] = row
    return list(merged.values())


def check_pass1_gate(workspace: Path) -> dict[str, Any]:
    receipt_path = workspace / "receipts" / "pass1_done.json"
    if not receipt_path.exists():
        raise RuntimeError(
            f"Pass 1 gate missing: {receipt_path} does not exist. "
            "Complete Pass 1 and run `run_pass1_vision.py --verify-only` before starting Pass 2."
        )
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    if not receipt.get("ready_for_pass2_swap", False):
        raise RuntimeError(
            f"Pass 1 gate NOT ready (ready_for_pass2_swap=false, failed={receipt.get('failed_clip_ids', [])}). "
            "Fix missing Pass 1 outputs before swapping to Pass 2."
        )
    active = load_active_batch(workspace)
    if active is not None and receipt.get("batch_id") != active.get("batch_id"):
        raise RuntimeError(
            f"Pass 1 gate batch_id mismatch: pass1_done.json is for '{receipt.get('batch_id')}', "
            f"but active_batch.json is '{active.get('batch_id')}'. Re-verify Pass 1 first."
        )
    return receipt


def _load_clip_sidecar(clip: ClipItem | None) -> dict[str, Any]:
    if clip is None or clip.meta_json_path is None or not clip.meta_json_path.exists():
        return {}
    try:
        data = json.loads(clip.meta_json_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _resolve_audio_slice_ref(
    sidecar: dict[str, Any],
    sample_start: int | None,
    sample_end: int | None,
    *,
    fallback_filename: str = "audio_stereo.wav",
    sample_rate: int = 96000,
) -> dict[str, Any]:
    """Build segment-aware audio_slice metadata matching wav_utils.resolve_slice_ref (P1-7)."""
    segments = sidecar.get("audio_segments")
    if (
        isinstance(segments, list)
        and segments
        and sample_start is not None
        and sample_end is not None
    ):
        s_lo = int(sample_start)
        s_hi = int(sample_end)
        matching: list[dict[str, Any]] = []
        for seg in segments:
            if not isinstance(seg, dict) or not seg.get("file"):
                continue
            seg_start = int(seg.get("start_frame", 0))
            seg_end = int(seg.get("end_frame", seg_start + int(seg.get("num_frames", 0))))
            lo = max(s_lo, seg_start)
            hi = min(s_hi, seg_end)
            if hi > lo:
                matching.append(
                    {
                        "path": str(seg["file"]),
                        "sample_start": lo - seg_start,
                        "sample_end": hi - seg_start,
                        "global_sample_start": lo,
                        "global_sample_end": hi,
                    }
                )
        if matching:
            primary = matching[0]
            ref: dict[str, Any] = {
                "type": "audio_slice",
                "path": primary["path"],
                "sample_start": s_lo,
                "sample_end": s_hi,
                "segment_sample_start": primary["sample_start"],
                "segment_sample_end": primary["sample_end"],
                "sample_rate": sample_rate,
            }
            if len(matching) > 1:
                ref["segments"] = matching
            return ref

    return {
        "type": "audio_slice",
        "path": fallback_filename,
        "sample_start": sample_start,
        "sample_end": sample_end,
        "sample_rate": sample_rate,
    }


def _synthesize_first_person_thought(event_type: str, modalities: str, ui_mode: str) -> str:
    """Fallback first-person Observation -> Intent thought when a legacy response omits `thought`."""
    readable = event_type.replace("_", " ")
    cues: list[str] = []
    mod_set = set(modalities.split("+"))
    if "v" in mod_set:
        cues.append("visual cues")
    if "a" in mod_set:
        cues.append("audio cues")
    cue_str = " and ".join(cues) if cues else "the current state"
    mode_hint = f" in {ui_mode.replace('_', ' ')}" if ui_mode != "gameplay" else ""
    return f"Based on {cue_str}{mode_hint}, I need to execute {readable} now."


def export_gemma4_sft_rows(
    fused_records: list[dict[str, Any]],
    clips_by_id: dict[str, ClipItem],
    *,
    teacher_model: str = PASS2_DEFAULT_MODEL,
) -> list[dict[str, Any]]:
    """Export Gemma 4 SFT rows at full schema parity with `train_gemma4.jsonl` (P1-7).

    - Resolves 4-frame image refs from recorded `frame_rel` (or `frames/{i:06d}.jpg`) + segment-aware `audio_slice`.
    - Emits validated 10-mode `ui_mode` enum and natural-language first-person `thought`.
    - Strictly skips `stale_dxgi`, `redacted`, and unmatched rows (never emits empty actions).
    - Enforces causal alignment (`t_val <= inp_t <= t_val + 0.25`).
    """
    sft_rows: list[dict[str, Any]] = []
    for rec in fused_records:
        clip_id = rec["clip"]
        clip = clips_by_id.get(clip_id)
        sidecar = _load_clip_sidecar(clip)
        game = str(sidecar.get("game") or (_display_game(clip.game) if clip else "Unknown"))
        tag = str(sidecar.get("tag") or "gameplay")
        session_dir = str(sidecar.get("session_dir") or "")
        audio_filename = str(sidecar.get("audio_filename") or "audio_stereo.wav")
        audio_sample_rate = int(sidecar.get("audio_sample_rate") or 96000)

        input_records: list[dict[str, Any]] = []
        if clip and clip.input_jsonl_path and clip.input_jsonl_path.exists():
            input_records, _ = read_jsonl(clip.input_jsonl_path)

        frame_rel_by_win: dict[int, str] = {}
        for inp in input_records:
            wi = inp.get("window_idx")
            fr = str(inp.get("frame_rel") or "").strip()
            if wi is not None and fr:
                frame_rel_by_win[int(wi)] = fr.replace("\\", "/")

        for step in rec.get("seq", []):
            t_val = float(step["t"])
            matched_inp: dict[str, Any] | None = None
            best_dt = 0.25
            for inp in input_records:
                if inp.get("stale_dxgi") or inp.get("redacted"):
                    continue
                tok = inp.get("action_token")
                if not tok:
                    continue
                inp_t = float(inp.get("t_start", inp.get("t", 0.0)))
                dt = inp_t - t_val
                if -0.02 <= dt <= best_dt:
                    best_dt = dt
                    matched_inp = inp

            if matched_inp is None:
                continue

            w_idx = matched_inp.get("window_idx")
            if w_idx is not None:
                w_int = int(w_idx)
                history_indices = [max(0, w_int - k) for k in (3, 2, 1, 0)]
                image_refs = [
                    {
                        "type": "image",
                        "path": frame_rel_by_win.get(i) or f"frames/{i:06d}.jpg",
                    }
                    for i in history_indices
                ]
            else:
                image_refs = []

            audio_ref = _resolve_audio_slice_ref(
                sidecar,
                matched_inp.get("audio_sample_start"),
                matched_inp.get("audio_sample_end"),
                fallback_filename=audio_filename,
                sample_rate=audio_sample_rate,
            )
            event_type = str(step["a"])
            modalities = str(step["src"])
            raw_ui = str(step.get("_ui_mode") or "gameplay").strip().lower()
            ui_mode = raw_ui if raw_ui in UI_MODE_SET else "gameplay"
            thought = str(step.get("_thought") or "").strip() or _synthesize_first_person_thought(
                event_type, modalities, ui_mode
            )
            verbatim_token = str(matched_inp["action_token"])

            threat_level = str(step.get("_threat_level") or "T?")
            needs_thought = bool(step.get("_needs_thought", True)) and threat_level != "T4"
            sft_rows.append(
                {
                    "system": f"You are EchoSight, an autonomous {game} agent.",
                    "user": [*image_refs, audio_ref, {"type": "text", "text": f"Tag: {tag}."}],
                    "assistant": f"<|channel>thought\n{thought}\n<channel|>{verbatim_token}",
                    "meta": {
                        "window_idx": w_idx,
                        "chunk_id": clip_id,
                        "session_dir": session_dir,
                        "ui_mode": ui_mode,
                        "event_type": event_type,
                        "event_category": _event_category(event_type),
                        "threat_level": threat_level,
                        "audio_cue": "a" in modalities.split("+"),
                        "needs_thought": needs_thought,
                        "teacher_model": teacher_model,
                        "game": game,
                        "tag": tag,
                        "is_idle": bool(matched_inp.get("is_idle", False)),
                        "frame_t": matched_inp.get("frame_t"),
                        "t_start": matched_inp.get("abs_t_start", matched_inp.get("t_start")),
                        "t_end": matched_inp.get("abs_t_end", matched_inp.get("t_end")),
                        "enable_thinking": needs_thought,
                    },
                }
            )
    return sft_rows


def _deduplicate_sft_rows(existing: list[dict[str, Any]], incoming: list[dict[str, Any]]) -> list[dict[str, Any]]:
    merged: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    for idx, row in enumerate(existing + incoming):
        meta = row.get("meta") if isinstance(row.get("meta"), dict) else {}
        scope = str(meta.get("session_dir") or meta.get("chunk_id") or f"row_{idx}")
        win = str(meta.get("window_idx") if meta.get("window_idx") is not None else meta.get("t_start", idx))
        t_key = str(meta.get("t_start", ""))
        ev_key = str(meta.get("event_type", ""))
        merged[(scope, win, t_key, ev_key)] = row
    return list(merged.values())


def _call_fusion_with_fallback(
    client: UnslothOpenAIClient,
    *,
    model: str,
    messages: list[dict[str, Any]],
    max_tokens: int,
    strict_tags: bool,
) -> str:
    extra_body = {"chat_template_kwargs": {"enable_thinking": False}}
    try:
        return client.chat_completions(
            model=model,
            messages=messages,
            temperature=0.1,
            max_tokens=max_tokens,
            response_format=build_fusion_response_schema(strict_tags=strict_tags),
            extra_body=extra_body,
        )
    except NonRetryableAPIError as exc:
        if exc.status_code != 400:
            raise
        # First HTTP 400 fallback: relax strict json_schema while PRESERVING enable_thinking=False (P1-3)
        try:
            return client.chat_completions(
                model=model,
                messages=messages,
                temperature=0.1,
                max_tokens=max_tokens,
                response_format={"type": "json_object"},
                extra_body=extra_body,
            )
        except NonRetryableAPIError as exc2:
            if exc2.status_code != 400:
                raise
            return client.chat_completions(
                model=model,
                messages=messages,
                temperature=0.1,
                max_tokens=max_tokens,
                response_format={"type": "json_object"},
            )


def fuse_clip(
    clip: ClipItem,
    workspace: Path,
    *,
    client: UnslothOpenAIClient,
    model: str = PASS2_DEFAULT_MODEL,
    hero_criteria: list[str] | None = None,
    strict_tags: bool = False,
    include_mic_narration: bool = True,
) -> dict[str, Any]:
    dirs = ensure_workspace_dirs(workspace)
    audio_path = dirs["pass1_audio"] / f"{clip.clip_id}.audio.jsonl"
    visual_path = dirs["pass1_visual"] / f"{clip.clip_id}.visual.jsonl"

    if not audio_path.exists():
        raise FileNotFoundError(f"Missing Pass 1 audio file: {audio_path}")
    if not visual_path.exists():
        raise FileNotFoundError(f"Missing Pass 1 visual file: {visual_path}")

    audio_records, audio_bad = read_jsonl(audio_path)
    visual_records, visual_bad = read_jsonl(visual_path)
    if audio_bad > 0:
        raise ValueError(f"Malformed lines ({audio_bad}) in {audio_path.name}")
    if visual_bad > 0:
        raise ValueError(f"Malformed lines ({visual_bad}) in {visual_path.name}")

    input_records: list[dict[str, Any]] = []
    if clip.input_jsonl_path and clip.input_jsonl_path.exists():
        input_records, _ = read_jsonl(clip.input_jsonl_path)

    narration_records: list[dict[str, Any]] = []
    if include_mic_narration:
        pass1_narr_path = dirs["pass1_narration"] / f"{clip.clip_id}.narration.jsonl"
        if pass1_narr_path.exists():
            narration_records, _ = read_jsonl(pass1_narr_path)
        elif clip.narration_jsonl_path and clip.narration_jsonl_path.exists():
            narration_records, _ = read_jsonl(clip.narration_jsonl_path)

    merge_payload = build_unified_merge_payload(
        clip,
        visual_records=visual_records,
        audio_records=audio_records,
        input_records=input_records,
        narration_records=narration_records,
        hero_criteria=hero_criteria,
    )

    max_tok = max(2048, min(6144, len(merge_payload.get("events", [])) * 90))
    messages = [
        {
            "role": "system",
            "content": _build_fusion_system_prompt(
                strict_tags=strict_tags,
                has_mic_narration=bool(merge_payload.get("mic_narration")),
            ),
        },
        {"role": "user", "content": json.dumps(merge_payload, ensure_ascii=False, separators=(",", ":"))},
    ]
    raw = _call_fusion_with_fallback(
        client,
        model=model,
        messages=messages,
        max_tokens=max_tok,
        strict_tags=strict_tags,
    )
    return parse_and_validate_fusion_output(
        raw,
        expected_clip_id=clip.clip_id,
        strict_tags=strict_tags,
    )


def run_pass2_batch(
    workspace: Path,
    *,
    client: UnslothOpenAIClient,
    model: str | None = None,
    station_filter: str | None = None,
    strict_tags: bool = False,
    export_gemma4: bool = False,
    skip_gate: bool = False,
    skip_model_check: bool = False,
    require_loaded: bool = False,
    auto_graduate_heroes: bool = True,
    max_graduation_ratio: float = 0.20,
    stop_at: str | None = None,
    max_minutes: float | None = None,
    include_mic_narration: bool = True,
) -> dict[str, Any]:
    dirs = ensure_workspace_dirs(workspace)
    if not skip_gate:
        check_pass1_gate(workspace)

    manifest = load_manifest(workspace)
    requested_model = model or str(manifest.get("pass2_model") or PASS2_DEFAULT_MODEL)
    resolved_model = requested_model
    if not skip_model_check:
        found = client.resolve_model_id(requested_model)
        if found:
            resolved_model = found
        elif require_loaded or "/" not in requested_model:
            raise RuntimeError(
                f"Pass 2 model '{requested_model}' is not reported as loaded at {client.base_url}/models. "
                "Swap R9700 to Qwen4-35B-A3B or pass its full Unsloth Studio saved ID "
                "(e.g. 'unsloth/Qwen4-35B-A3B-GGUF') for on-demand auto-load."
            )
        else:
            # Full Unsloth Studio saved ID: let Unsloth Studio auto-load it on first request
            resolved_model = requested_model

    _, default_stop = get_manifest_batch_defaults(workspace)
    clock = StopClock(stop_at=stop_at if stop_at is not None else default_stop, max_minutes=max_minutes)

    hero_criteria = manifest.get("hero_criteria", DEFAULT_HERO_CRITERIA)
    active = load_active_batch(workspace)
    clips = discover_clips(workspace, station_filter=station_filter, require_ext="pair")
    if active is not None:
        locked = {str(cid) for cid in active.get("clip_ids", [])}
        clips = [c for c in clips if c.clip_id in locked]
        update_active_batch_state(workspace, "pass2_running")
    clips_by_id = {c.clip_id: c for c in clips}
    batch_id = active.get("batch_id") if active else "manual"

    fused_raw: list[dict[str, Any]] = []
    failed_clips: list[str] = []
    stopped_early = False
    stop_reason: str | None = None
    try:
        for clip in clips:
            should_stop, reason = clock.check()
            if should_stop:
                stopped_early = True
                stop_reason = reason
                break
            touch_worker_heartbeat(workspace, "pass2_fusion", batch_id=str(batch_id))
            result = run_with_single_retry(
                lambda c=clip: fuse_clip(
                    c,
                    workspace,
                    client=client,
                    model=resolved_model,
                    hero_criteria=hero_criteria,
                    strict_tags=strict_tags,
                    include_mic_narration=include_mic_narration,
                ),
                workspace=workspace,
                clip_id=clip.clip_id,
                stage="pass2_fusion",
            )
            if result is not None:
                fused_raw.append(result)
            else:
                failed_clips.append(clip.clip_id)
    finally:
        clear_worker_heartbeat(workspace, "pass2_fusion")

    clean_new = [strip_internal_fields(r) for r in fused_raw]

    out_name = "prefix_action.jsonl" if not station_filter or station_filter == "all" else f"{station_filter}_prefix_action.jsonl"
    out_jsonl = dirs["pass2_final"] / out_name
    existing_out, bad_existing_out = read_jsonl(out_jsonl)
    all_out = _merge_jsonl_by_key(existing_out, clean_new, "clip")
    atomic_write_jsonl(out_jsonl, all_out)

    # Derive hero_clips.txt directly from current merged records (clears re-fused non-heroes — P3)
    hero_txt = dirs["pass2_final"] / "hero_clips.txt"
    hero_list = [rec["clip"] for rec in all_out if rec.get("hero")]
    atomic_write_text(hero_txt, ("\n".join(hero_list) + "\n") if hero_list else "")

    # Write Gemini Graduation Rubric queue with workspace-relative paths, sidecar provenance, and ratio cap (P1-6)
    grad_candidates: list[tuple[tuple[int, int, int, int], dict[str, Any]]] = []
    for rec in fused_raw:
        explicit_grad = bool(rec.get("_graduate_gemini", False))
        hero_flag = bool(rec.get("hero", False))
        # Respect explicit `graduate_gemini: false` when present unless auto_graduate_heroes is True
        # and the model didn't explicitly reject graduation
        explicitly_rejected = "_graduate_gemini" in rec and not explicit_grad
        flagged = explicit_grad or (auto_graduate_heroes and hero_flag and not explicitly_rejected)
        if flagged:
            reasons = list(rec.get("_graduation_reasons") or [])
            if not reasons and hero_flag:
                reasons = ["hero_clip"]
            clip_obj = clips_by_id.get(rec["clip"])
            sidecar = _load_clip_sidecar(clip_obj)
            rel_mp4: str | None = None
            if clip_obj and clip_obj.mp4_path:
                try:
                    rel_mp4 = str(clip_obj.mp4_path.resolve().relative_to(workspace.resolve())).replace("\\", "/")
                except ValueError:
                    rel_mp4 = clip_obj.mp4_path.name
            priority = (int(explicit_grad), len(reasons), int(hero_flag), len(rec.get("seq", [])))
            grad_candidates.append(
                (
                    priority,
                    {
                        "clip_id": rec["clip"],
                        "game": clip_obj.game if clip_obj else "unknown",
                        "batch_id": batch_id,
                        "hero": hero_flag,
                        "reasons": reasons,
                        "seq_len": len(rec.get("seq", [])),
                        "rel_mp4_path": rel_mp4,
                        "session_dir": sidecar.get("session_dir"),
                        "window_idx_start": sidecar.get("window_idx_start"),
                        "window_idx_end": sidecar.get("window_idx_end"),
                        "timestamp": utc_now_iso(),
                    },
                )
            )
    grad_candidates.sort(key=lambda item: item[0], reverse=True)
    if grad_candidates and 0.0 < max_graduation_ratio < 1.0 and len(fused_raw) > 0:
        cap = max(1, int(math.ceil(len(fused_raw) * max_graduation_ratio)))
        grad_new = [entry for _, entry in grad_candidates[:cap]]
    else:
        grad_new = [entry for _, entry in grad_candidates]

    grad_jsonl = dirs["pass2_final"] / "gemini_graduation.jsonl"
    existing_grad, bad_existing_grad = read_jsonl(grad_jsonl)
    all_grad = _merge_jsonl_by_key(existing_grad, grad_new, "clip_id")
    atomic_write_jsonl(grad_jsonl, all_grad)

    gemma4_path: Path | None = None
    bad_existing_sft = 0
    if export_gemma4:
        sft_rows = export_gemma4_sft_rows(fused_raw, clips_by_id, teacher_model=resolved_model)
        gemma4_path = dirs["pass2_final"] / "train_gemma4_local.jsonl"
        existing_sft, bad_existing_sft = read_jsonl(gemma4_path)
        atomic_write_jsonl(gemma4_path, _deduplicate_sft_rows(existing_sft, sft_rows))

    # Record completed clips and only close active_batch if EVERY locked clip is completed (P1-6)
    completed_ids = [rec["clip"] for rec in clean_new]
    if completed_ids:
        append_completed_clip_ids(workspace, str(batch_id), completed_ids)
    if active is not None and not stopped_early and len(failed_clips) == 0:
        all_completed = load_completed_clip_ids(workspace)
        locked_ids = [str(cid) for cid in active.get("clip_ids", [])]
        if locked_ids and all(cid in all_completed for cid in locked_ids):
            update_active_batch_state(workspace, "completed", completed_clips=len(locked_ids))

    verified_records, malformed_count = read_jsonl(out_jsonl)
    receipt = {
        "stage": "pass2",
        "timestamp": utc_now_iso(),
        "batch_id": batch_id,
        "pass2_model": resolved_model,
        "station_filter": station_filter or "all",
        "strict_tags": strict_tags,
        "output_jsonl": str(out_jsonl),
        "total_clips_attempted": len(clips),
        "batch_clips_fused": len(clean_new),
        "total_clips_fused": len(verified_records),
        "failed_clip_ids": failed_clips,
        "malformed_line_count": malformed_count,
        "discarded_malformed_existing": {
            "prefix_action": bad_existing_out,
            "gemini_graduation": bad_existing_grad,
            "train_gemma4_local": bad_existing_sft,
        },
        "hero_clips_count": len(hero_list),
        "hero_clips_file": str(hero_txt),
        "gemini_graduated_count": len(all_grad),
        "gemini_graduation_file": str(grad_jsonl),
        "gemma4_sft_file": str(gemma4_path) if gemma4_path else None,
        "stopped_early": stopped_early,
        "stop_reason": stop_reason,
        "clean": malformed_count == 0 and len(failed_clips) == 0 and not stopped_early,
    }
    atomic_write_json(dirs["receipts"] / "pass2_done.json", receipt)
    return receipt


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="EchoSight Pass 2 Final Fusion Executor (Qwen4-35B-A3B)")
    parser.add_argument(
        "--model",
        default=None,
        help="Pass 2 executor model ID (default: stations_manifest.json pass2_model or unsloth/Qwen4-35B-A3B-GGUF)",
    )
    parser.add_argument("--workspace", type=Path, default=None, help="Workspace root (default: auto-detect)")
    parser.add_argument("--station", default="all", help="Station ID from stations_manifest.json, or 'all'")
    parser.add_argument("--base-url", default=None, help="Unsloth Studio API base URL override")
    parser.add_argument(
        "--strict-tags",
        action="store_true",
        help="Constrain `a` labels to the 27 canonical tags in Teacher_systemprompt.md",
    )
    parser.add_argument(
        "--export-gemma4",
        action="store_true",
        help="Also export companion Gemma 4 SFT JSONL (queue/pass2_final/train_gemma4_local.jsonl)",
    )
    parser.add_argument("--skip-gate", action="store_true", help="Bypass receipts/pass1_done.json gate check")
    parser.add_argument("--skip-model-check", action="store_true", help="Bypass /v1/models loaded check")
    parser.add_argument(
        "--require-loaded",
        action="store_true",
        help="Fail if model is not already loaded (disables Unsloth Studio on-demand auto-load)",
    )
    parser.add_argument(
        "--max-graduation-ratio",
        type=float,
        default=0.20,
        help="Max fraction of batch clips graduated to Gemini (default: 0.20; 0 or >=1 disables cap)",
    )
    parser.add_argument("--stop-at", default=None, help="Clean Cron stop time in 24h HH:MM (e.g. 06:30)")
    parser.add_argument("--max-minutes", type=float, default=None, help="Max runtime minutes before clean pause")
    parser.add_argument(
        "--no-mic-narration",
        action="store_true",
        help="Ignore optional <clip_id>.narration.jsonl sidecars (for A/B comparison without re-ingesting).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    workspace = (args.workspace or default_workspace_root()).resolve()
    client = UnslothOpenAIClient(base_url=args.base_url)
    receipt = run_pass2_batch(
        workspace,
        client=client,
        model=args.model,
        station_filter=args.station,
        strict_tags=args.strict_tags,
        export_gemma4=args.export_gemma4,
        skip_gate=args.skip_gate,
        skip_model_check=args.skip_model_check,
        require_loaded=args.require_loaded,
        max_graduation_ratio=args.max_graduation_ratio,
        stop_at=args.stop_at,
        max_minutes=args.max_minutes,
        include_mic_narration=not args.no_mic_narration,
    )
    print(json.dumps(receipt, separators=(",", ":")))
    return 0 if receipt["clean"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
