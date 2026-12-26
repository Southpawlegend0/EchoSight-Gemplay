"""Pass 1 Vision worker for EchoSight Local Distillation Pipeline.

Calls Unsloth Studio OpenAI-compatible API with `Muse Glimmer 1.5 (30B)`
(pinned to R9700 32 GB) across the locked hopper batch, producing
clock-aligned `.visual.jsonl` drafts for Pass 2 fusion.

Enforces `soul.md` & audit guardrails:
  - Resolves exact `/v1/models` ID before sending images (P0-5).
  - FORBIDDEN to call `qwen4-35b-a3b` during Pass 1 (checked on both alias & resolved ID).
  - Decodes MP4 frames sequentially (P2-9) and processes in overlapping sliding windows
    (`window_frames=4`, default stride `window_frames - 1`) so 1 Hz cadence is preserved with
    temporal continuity across window boundaries without overflowing context.
  - Strict JSON schema lists every property in `required`, disables thinking tokens, and falls
    back once on HTTP 400 schema rejection (P1-4).
"""

from __future__ import annotations

import argparse
import base64
import json
import re
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from _common import (  # noqa: E402
    PASS1_DEFAULT_MODEL,
    ClipItem,
    NonRetryableAPIError,
    StopClock,
    UnslothOpenAIClient,
    assert_pass1_model_allowed,
    atomic_write_jsonl,
    claim_or_resume_active_batch,
    clear_worker_heartbeat,
    default_workspace_root,
    ensure_workspace_dirs,
    get_manifest_batch_defaults,
    load_manifest,
    run_with_single_retry,
    touch_worker_heartbeat,
    verify_and_write_pass1_receipt,
)

VISION_SYSTEM_PROMPT = (
    "You are a precise gameplay visual analyst for EchoSight Pass 1 distillation. "
    "Given ordered gameplay frames with timestamps (seconds from t=0.0), output ONLY valid JSON "
    "describing observable visual state at each timestamp: crosshair/target alignment, combat VFX "
    "(muzzle flash, hit markers, explosions), player-damage indicators (HP drop, red vignette/screen "
    "flash, shield break, hit-direction arc), HUD/UI overlays and menu/inventory cursor visibility "
    "(free cursor vs locked 3D camera), OCR of key alerts/counters, and spatial hazards. "
    "Be factual and concise; never invent unseen events."
)

# Strict OpenAI/GBNF schema: every property is listed in `required` (P1-4)
VISION_RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "json_schema",
    "json_schema": {
        "name": "pass1_visual_events",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "duration_s": {"type": "number"},
                "events": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "t": {"type": "number"},
                            "visual": {"type": "string"},
                            "hud": {"type": ["string", "null"]},
                        },
                        "required": ["t", "visual", "hud"],
                        "additionalProperties": False,
                    },
                },
            },
            "required": ["duration_s", "events"],
            "additionalProperties": False,
        },
    },
}


@dataclass(frozen=True)
class SampledFrame:
    t: float
    jpeg_b64: str


FrameExtractor = Callable[[Path, float, int], tuple[list[SampledFrame], float]]


def extract_mp4_frames(
    mp4_path: Path,
    sample_fps: float = 1.0,
    max_width: int = 1280,
) -> tuple[list[SampledFrame], float]:
    """Sequentially decode MP4 frames at `sample_fps` (no random seeking — P2-9)."""
    import cv2  # type: ignore[import-not-found]

    cap = cv2.VideoCapture(str(mp4_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {mp4_path}")

    try:
        native_fps = float(cap.get(cv2.CAP_PROP_FPS) or 5.0)
        if native_fps <= 0:
            native_fps = 5.0
        step = max(1, int(round(native_fps / max(0.1, sample_fps))))

        sampled: list[SampledFrame] = []
        frame_idx = 0
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            if frame_idx % step == 0:
                h, w = frame.shape[:2]
                if w > max_width:
                    scale = max_width / float(w)
                    frame = cv2.resize(
                        frame,
                        (max_width, max(1, int(round(h * scale)))),
                        interpolation=cv2.INTER_AREA,
                    )
                ok_enc, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
                if ok_enc:
                    t_sec = round(frame_idx / native_fps, 2)
                    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
                    sampled.append(SampledFrame(t=t_sec, jpeg_b64=b64))
            frame_idx += 1

        if not sampled:
            raise RuntimeError(f"No frames could be decoded from {mp4_path}")
        duration_s = round(max(frame_idx / native_fps, sampled[-1].t), 2)
        return sampled, duration_s
    finally:
        cap.release()


def _strip_json_fences(raw_text: str) -> str:
    text = raw_text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


def build_vision_messages(clip: ClipItem, frames: list[SampledFrame], duration_s: float) -> list[dict[str, Any]]:
    content: list[dict[str, Any]] = []
    for fr in frames:
        content.append(
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{fr.jpeg_b64}"},
            }
        )
    ts_list = ", ".join(f"{fr.t:.2f}s" for fr in frames)
    content.append(
        {
            "type": "text",
            "text": (
                f"Clip ID: {clip.clip_id} | Game: {clip.game} | Clip Duration: {duration_s:.2f}s.\n"
                f"The {len(frames)} frames above correspond in order to timestamps: [{ts_list}].\n"
                'Return JSON: {"duration_s": <number>, "events": [{"t": <number>, "visual": <string>, "hud": <string or null>}]} '
                "with one concise visual entry per timestamp."
            ),
        }
    )
    return [
        {"role": "system", "content": VISION_SYSTEM_PROMPT},
        {"role": "user", "content": content},
    ]


def parse_vision_response(
    raw_content: str,
    *,
    clip_id: str,
    game: str,
    duration_s: float,
) -> list[dict[str, Any]]:
    cleaned = _strip_json_fences(raw_content)
    parsed = json.loads(cleaned)
    events = parsed.get("events", [])
    if not isinstance(events, list) or not events:
        raise ValueError(f"Vision model returned no events for clip '{clip_id}'")

    records: list[dict[str, Any]] = []
    for ev in events:
        if not isinstance(ev, dict):
            continue
        t_val = round(float(ev.get("t", 0.0)), 2)
        visual = str(ev.get("visual", "")).strip()
        if not visual:
            continue
        rec: dict[str, Any] = {
            "clip_id": clip_id,
            "game": game,
            "duration_s": round(float(duration_s), 2),
            "t": t_val,
            "visual": visual,
        }
        hud = str(ev.get("hud") or "").strip()
        if hud:
            rec["hud"] = hud
        records.append(rec)

    if not records:
        raise ValueError(f"Vision model returned only empty visual strings for clip '{clip_id}'")
    records.sort(key=lambda r: r["t"])
    return records


def _call_vision_with_fallback(
    client: UnslothOpenAIClient,
    *,
    model: str,
    messages: list[dict[str, Any]],
    max_tokens: int,
    repeat_penalty: float | None = None,
) -> str:
    extra_body: dict[str, Any] = {"chat_template_kwargs": {"enable_thinking": False}}
    if repeat_penalty is not None and repeat_penalty > 0:
        extra_body["repeat_penalty"] = float(repeat_penalty)
    try:
        return client.chat_completions(
            model=model,
            messages=messages,
            temperature=0.1,
            max_tokens=max_tokens,
            response_format=VISION_RESPONSE_SCHEMA,
            extra_body=extra_body,
        )
    except NonRetryableAPIError as exc:
        if exc.status_code != 400:
            raise
        # First HTTP 400 fallback: relax strict json_schema to json_object while PRESERVING enable_thinking=False (P1-3)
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
            # Second HTTP 400 fallback: server rejected chat_template_kwargs / repeat_penalty
            return client.chat_completions(
                model=model,
                messages=messages,
                temperature=0.1,
                max_tokens=max_tokens,
                response_format={"type": "json_object"},
            )


def process_vision_clip(
    clip: ClipItem,
    workspace: Path,
    *,
    client: UnslothOpenAIClient,
    model: str = PASS1_DEFAULT_MODEL,
    sample_fps: float = 1.0,
    window_frames: int = 4,
    window_stride: int | None = None,
    max_width: int = 1280,
    repeat_penalty: float | None = None,
    window_retries: int = 1,
    skip_existing: bool = True,
    frame_extractor: FrameExtractor = extract_mp4_frames,
) -> Path:
    assert_pass1_model_allowed(model, workspace=workspace)
    if clip.mp4_path is None or not clip.mp4_path.exists():
        raise FileNotFoundError(f"Missing .mp4 for clip '{clip.clip_id}'")

    dirs = ensure_workspace_dirs(workspace)
    out_path = dirs["pass1_visual"] / f"{clip.clip_id}.visual.jsonl"
    if skip_existing and out_path.exists():
        return out_path

    frames, duration_s = frame_extractor(clip.mp4_path, sample_fps, max_width)
    win_size = max(1, int(window_frames))
    if window_stride is None:
        stride = max(1, win_size - 1) if win_size > 1 else 1
    else:
        stride = max(1, min(win_size, int(window_stride)))

    starts: list[int] = []
    pos = 0
    while pos < len(frames):
        starts.append(pos)
        if pos + win_size >= len(frames):
            break
        pos += stride

    # Deduplicate overlapping timestamps by preferring the window where each timestamp is most centered
    best_by_t: dict[float, tuple[float, dict[str, Any]]] = {}
    max_attempts = max(1, 1 + int(window_retries))
    for start_idx in starts:
        win_frames = frames[start_idx : start_idx + win_size]
        messages = build_vision_messages(clip, win_frames, duration_s)
        max_tok = max(512, min(1536, len(win_frames) * 200))
        parsed_win: list[dict[str, Any]] | None = None
        last_exc: Exception | None = None
        for attempt in range(max_attempts):
            try:
                raw = _call_vision_with_fallback(
                    client,
                    model=model,
                    messages=messages,
                    max_tokens=max_tok,
                    repeat_penalty=repeat_penalty,
                )
                parsed_win = parse_vision_response(raw, clip_id=clip.clip_id, game=clip.game, duration_s=duration_s)
                break
            except NonRetryableAPIError:
                raise
            except Exception as exc:
                last_exc = exc
                if attempt + 1 < max_attempts:
                    time.sleep(1.0)
        if parsed_win is None:
            raise last_exc if last_exc is not None else RuntimeError(f"Vision window failed for '{clip.clip_id}'")
        win_center_t = (win_frames[0].t + win_frames[-1].t) / 2.0
        for rec in parsed_win:
            t_key = round(float(rec["t"]), 2)
            dist = abs(t_key - win_center_t)
            prev = best_by_t.get(t_key)
            if prev is None or dist < prev[0]:
                best_by_t[t_key] = (dist, rec)

    all_records = [item[1] for _, item in sorted(best_by_t.items(), key=lambda kv: kv[0])]
    atomic_write_jsonl(out_path, all_records)
    return out_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="EchoSight Pass 1 Vision worker (Muse Glimmer 1.5)")
    parser.add_argument(
        "--model",
        default=None,
        help="Pass 1 VLM model ID (default: stations_manifest.json pass1_model or unsloth/Muse-Glimmer-1.5-30B-GGUF)",
    )
    parser.add_argument("--workspace", type=Path, default=None, help="Workspace root (default: auto-detect)")
    parser.add_argument("--station", default="all", help="Station ID from stations_manifest.json, or 'all'")
    parser.add_argument("--batch-size", type=int, default=None, help="Locked hopper batch size (default: manifest or 10; 0=all)")
    parser.add_argument("--stop-at", default=None, help="Clean Cron stop time in 24h HH:MM (e.g. 06:30)")
    parser.add_argument("--max-minutes", type=float, default=None, help="Max runtime minutes before clean pause")
    parser.add_argument("--base-url", default=None, help="Unsloth Studio API base URL override")
    parser.add_argument("--fps", type=float, default=1.0, help="Frame sampling cadence (Hz)")
    parser.add_argument("--window-frames", type=int, default=4, help="Frames per VLM call (compact HTTP body, preserves 1 Hz)")
    parser.add_argument(
        "--window-stride",
        type=int,
        default=None,
        help="Sliding-window stride in frames (default: window_frames - 1 for 1-frame overlap)",
    )
    parser.add_argument("--max-width", type=int, default=1280, help="Max frame width for model input (720p = 1280)")
    parser.add_argument("--timeout", type=float, default=420.0, help="Per-request HTTP timeout in seconds (default: 420)")
    parser.add_argument(
        "--repeat-penalty",
        type=float,
        default=None,
        help="Optional llama.cpp/Unsloth repeat_penalty (e.g. 1.1) to prevent repetition loops",
    )
    parser.add_argument("--force", action="store_true", help="Re-process clips even if .visual.jsonl exists")
    parser.add_argument("--skip-model-check", action="store_true", help="Bypass /v1/models loaded check")
    parser.add_argument(
        "--require-loaded",
        action="store_true",
        help="Fail if model is not already loaded (disables Unsloth Studio on-demand auto-load)",
    )
    parser.add_argument("--write-receipt", action="store_true", help="Verify file counts and write receipts/pass1_done.json")
    parser.add_argument("--verify-only", action="store_true", help="Only verify Pass 1 counts and write pass1_done.json")
    parser.add_argument("--dry-run", action="store_true", help="List discovered complete clip pairs without API calls")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    workspace = (args.workspace or default_workspace_root()).resolve()
    ensure_workspace_dirs(workspace)
    manifest = load_manifest(workspace)
    requested_model = args.model or str(manifest.get("pass1_model") or PASS1_DEFAULT_MODEL)
    assert_pass1_model_allowed(requested_model, workspace=workspace)

    if args.verify_only:
        receipt = verify_and_write_pass1_receipt(
            workspace,
            station_filter=args.station,
            model_name=requested_model,
        )
        print(json.dumps(receipt, separators=(",", ":")))
        return 0 if receipt["ready_for_pass2_swap"] else 1

    default_bs, default_stop = get_manifest_batch_defaults(workspace)
    batch_size = args.batch_size if args.batch_size is not None else default_bs
    stop_at = args.stop_at if args.stop_at is not None else default_stop
    clock = StopClock(stop_at=stop_at, max_minutes=args.max_minutes)
    batch_info, clips = claim_or_resume_active_batch(
        workspace,
        batch_size=batch_size,
        station_filter=args.station,
        require_ext="pair",
        dry_run=args.dry_run,
    )
    if args.dry_run:
        print(
            json.dumps(
                {
                    "stage": "pass1_visual",
                    "dry_run": True,
                    "model": requested_model,
                    "station": args.station,
                    "batch_id": batch_info.get("batch_id") if batch_info else None,
                    "clips_found": len(clips),
                    "clip_ids": [c.clip_id for c in clips],
                },
                separators=(",", ":"),
            )
        )
        return 0

    client = UnslothOpenAIClient(base_url=args.base_url, timeout_s=args.timeout)
    resolved_model = requested_model
    if not args.skip_model_check:
        found = client.resolve_model_id(requested_model)
        if found:
            assert_pass1_model_allowed(found, workspace=workspace)
            resolved_model = found
        elif args.require_loaded or "/" not in requested_model:
            raise RuntimeError(
                f"Pass 1 model '{requested_model}' is not loaded at {client.base_url}/models. "
                "Load Muse Glimmer 1.5 on the R9700 or pass its full Unsloth Studio saved ID "
                "(e.g. 'unsloth/Muse-Glimmer-1.5-30B-GGUF') for on-demand auto-load."
            )
        else:
            # Full Unsloth Studio saved ID: let Unsloth Studio auto-load it on first request
            resolved_model = requested_model

    processed = 0
    failed = 0
    stopped_early = False
    stop_reason: str | None = None
    batch_id = batch_info.get("batch_id") if batch_info else None
    try:
        for clip in clips:
            should_stop, reason = clock.check()
            if should_stop:
                stopped_early = True
                stop_reason = reason
                break
            touch_worker_heartbeat(workspace, "pass1_visual", batch_id=batch_id)
            result = run_with_single_retry(
                lambda c=clip: process_vision_clip(
                    c,
                    workspace,
                    client=client,
                    model=resolved_model,
                    sample_fps=args.fps,
                    window_frames=args.window_frames,
                    window_stride=args.window_stride,
                    max_width=args.max_width,
                    repeat_penalty=args.repeat_penalty,
                    skip_existing=not args.force,
                ),
                workspace=workspace,
                clip_id=clip.clip_id,
                stage="pass1_visual",
            )
            if result is not None:
                processed += 1
            else:
                failed += 1
    finally:
        clear_worker_heartbeat(workspace, "pass1_visual")

    summary: dict[str, Any] = {
        "stage": "pass1_visual",
        "model": resolved_model,
        "station": args.station,
        "batch_id": batch_id,
        "total": len(clips),
        "processed": processed,
        "failed": failed,
        "stopped_early": stopped_early,
        "stop_reason": stop_reason,
    }
    if args.write_receipt:
        summary["pass1_receipt"] = verify_and_write_pass1_receipt(
            workspace,
            station_filter=args.station,
            model_name=resolved_model,
        )
    print(json.dumps(summary, separators=(",", ":")))
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
