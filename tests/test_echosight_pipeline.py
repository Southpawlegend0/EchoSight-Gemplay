"""Unit tests for echosight_pipeline.py (EchoSight -> Gemini Distillation Pipeline)."""

from __future__ import annotations

import json
import sys
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

# Ensure repository root is importable for standalone script import
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

pydantic = pytest.importorskip("pydantic")

from echosight import distillation as ep  # noqa: E402


def _make_session(
    base_dir: Path,
    *,
    num_windows: int = 30,
    game: str = "Palworld",
    tag: str = "building",
    stale_indices: set[int] | None = None,
    idle_indices: set[int] | None = None,
    click_indices: set[int] | None = None,
    ui_indices: set[int] | None = None,
    pan_indices: set[int] | None = None,
    scroll_indices: set[int] | None = None,
    with_audio: bool = True,
) -> Path:
    stale_indices = stale_indices or set()
    idle_indices = idle_indices or set()
    click_indices = click_indices or set()
    ui_indices = ui_indices or set()
    pan_indices = pan_indices or set()
    scroll_indices = scroll_indices or set()

    session_dir = base_dir / f"{game}_{tag}_01"
    frames_dir = session_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    meta = {
        "game": game,
        "game_slug": game.lower(),
        "tag": tag,
        "video_hz": 5,
        "input_hz": 30,
        "subticks_per_window": 6,
        "audio_filename": "audio_stereo.wav",
        "audio_sample_rate": 96000,
        "audio_alignment": "causal_preceding_200ms",
        "frame_shape": [1920, 1080],
        "windows_recorded": num_windows,
        "frames_written": num_windows + 1,
    }
    (session_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    if with_audio:
        wav_path = session_dir / "audio_stereo.wav"
        with wave.open(str(wav_path), "wb") as wf:
            wf.setnchannels(2)
            wf.setsampwidth(2)
            wf.setframerate(96000)
            total_frames = num_windows * 19200
            wf.writeframes(np.zeros((total_frames, 2), dtype=np.int16).tobytes())

    lines: list[str] = []
    prev_ts = 1000.0
    for i in range(num_windows):
        t_start = 0.2 + i * 0.2
        t_end = t_start + 0.2
        frame_t = t_start - 0.1
        dx = 0
        dy = 0
        dz = 0
        keys: list[str] = []

        if i not in idle_indices:
            if i in click_indices:
                keys.append("LMB")
            if i in ui_indices:
                keys.append("B")
            if i in pan_indices:
                dx = 220
                dy = -15
            if i in scroll_indices:
                dz = 1
            if not keys and dx == 0 and dy == 0 and dz == 0:
                keys.append("W")

        if i in stale_indices and i > 0:
            dxgi_ts = prev_ts
        else:
            dxgi_ts = 1000.0 + i * 0.2
            prev_ts = dxgi_ts

        key_tok = " ".join(keys) if keys else "None"
        action_token = f"<|action_start|> {dx} {dy} {dz} ; {key_tok} ; {key_tok} ; None ; None ; None ; None <|action_end|>"
        subticks = [
            {"t": round(t_start + 0.033 * (k + 1), 6), "dx": dx if k == 0 else 0, "dy": dy if k == 0 else 0, "dz": dz if k == 0 else 0, "keys": keys if k < 2 else []}
            for k in range(6)
        ]
        row = {
            "window_idx": i,
            "t_start": round(t_start, 6),
            "t_end": round(t_end, 6),
            "frame_t": round(frame_t, 6),
            "frame_rel": f"frames/{i:06d}.jpg",
            "audio_sample_start": i * 19200,
            "audio_sample_end": (i + 1) * 19200,
            "action_token": action_token,
            "subticks": subticks,
            "dxgi_frame_ts": round(dxgi_ts, 6),
        }
        lines.append(json.dumps(row))
        (frames_dir / f"{i:06d}.jpg").write_bytes(b"\xff\xd8\xff\xe0dummy")

    (frames_dir / f"{num_windows:06d}.jpg").write_bytes(b"\xff\xd8\xff\xe0dummy")
    (session_dir / "ticks.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return session_dir


class _FakeFilesAPI:
    def __init__(self, download_payload: bytes = b"") -> None:
        self.uploads: list[tuple[str, str]] = []
        self.deleted: list[str] = []
        self.download_payload = download_payload
        self._counter = 0

    def upload(self, *, file: str, config: object = None) -> SimpleNamespace:
        self._counter += 1
        name = f"files/fake_{self._counter}"
        uri = f"https://generativelanguage.googleapis.com/v1beta/{name}"
        mime_type = getattr(config, "mime_type", None) or (config.get("mime_type") if isinstance(config, dict) else "application/octet-stream")
        self.uploads.append((file, mime_type))
        return SimpleNamespace(name=name, uri=uri, mime_type=mime_type, state=SimpleNamespace(name="ACTIVE"))

    def get(self, *, name: str) -> SimpleNamespace:
        return SimpleNamespace(
            name=name,
            uri=f"https://generativelanguage.googleapis.com/v1beta/{name}",
            mime_type="video/mp4",
            state=SimpleNamespace(name="ACTIVE"),
        )

    def download(self, *, file: str) -> bytes:
        assert file
        return self.download_payload

    def delete(self, *, name: str) -> None:
        self.deleted.append(name)


class _FakeBatchesAPI:
    def __init__(self, result_file_name: str = "files/results_1") -> None:
        self.created: list[dict[str, object]] = []
        self.result_file_name = result_file_name
        self._counter = 0

    def create(self, *, model: str, src: str, config: object = None) -> SimpleNamespace:
        self._counter += 1
        name = f"batches/job_{self._counter}"
        self.created.append({"model": model, "src": src, "config": config, "name": name})
        return SimpleNamespace(name=name, state=SimpleNamespace(name="JOB_STATE_PENDING"))

    def get(self, *, name: str) -> SimpleNamespace:
        return SimpleNamespace(
            name=name,
            state=SimpleNamespace(name="JOB_STATE_SUCCEEDED"),
            dest=SimpleNamespace(file_name=self.result_file_name),
            error=None,
        )


def test_load_ticks_flags_stale_dxgi_and_idle(tmp_path: Path) -> None:
    session_dir = _make_session(
        tmp_path,
        num_windows=10,
        stale_indices={2, 3},
        idle_indices={5, 6},
        click_indices={4},
    )
    records = ep.load_ticks(session_dir)
    assert len(records) == 10
    assert records[0].stale_dxgi is False
    assert records[1].stale_dxgi is False
    assert records[2].stale_dxgi is True
    assert records[3].stale_dxgi is True
    assert records[4].stale_dxgi is False
    assert records[4].has_click is True
    assert records[5].is_idle is True
    assert records[6].is_idle is True


def test_compress_events_and_select_targets_exclude_stale(tmp_path: Path) -> None:
    session_dir = _make_session(
        tmp_path,
        num_windows=60,
        stale_indices={10, 11, 12},
        click_indices={15, 45},
        ui_indices={20},
        pan_indices={25},
        scroll_indices={30},
        idle_indices={0, 1, 2, 58, 59},
    )
    records = ep.load_ticks(session_dir)
    summary = ep.compress_chunk_events(records)
    assert "STALE_DXGI" in summary
    assert "w10-w12: STALE_DXGI" in summary
    assert "press:LMB" in summary
    assert "press:B" in summary
    assert "pan(+220,-15)" in summary
    assert "scroll(+1)" in summary

    targets = ep.select_target_windows(records, max_targets=12)
    target_ids = {t.window_idx for t in targets}
    assert len(targets) <= 12
    assert target_ids.isdisjoint({10, 11, 12})
    assert {15, 20, 45}.issubset(target_ids)
    assert [t.window_idx for t in targets] == sorted(target_ids)


def test_media_resolution_routing(tmp_path: Path) -> None:
    move_session = _make_session(tmp_path / "move", num_windows=100, tag="exploration")
    move_res, move_reason = ep.determine_media_resolution(ep.load_ticks(move_session), tag="exploration")
    assert move_res == "MEDIA_RESOLUTION_LOW"
    assert move_reason == "plain_movement"

    # P2-1: 1 stray click in 100 windows (1%) stays LOW instead of collapsing cost to HIGH
    stray_click_session = _make_session(tmp_path / "stray", num_windows=100, tag="exploration", click_indices={3})
    stray_res, stray_reason = ep.determine_media_resolution(ep.load_ticks(stray_click_session), tag="exploration")
    assert stray_res == "MEDIA_RESOLUTION_LOW"
    assert stray_reason.startswith("sparse_ui")

    # >=4 LMB clicks with 0 UI keys and <5% ratio stays LOW (avoids FPS HIGH-res cost spikes)
    few_click_session = _make_session(tmp_path / "few_click", num_windows=100, tag="exploration", click_indices={3, 10, 20, 30})
    few_click_res, few_click_reason = ep.determine_media_resolution(ep.load_ticks(few_click_session), tag="exploration")
    assert few_click_res == "MEDIA_RESOLUTION_LOW"
    assert few_click_reason.startswith("sparse_ui")

    # >=8 LMB/RMB clicks (or >=5% ratio) with 0 UI keys routes to HIGH
    click_session = _make_session(
        tmp_path / "click",
        num_windows=300,
        tag="exploration",
        click_indices={3, 10, 20, 30, 40, 50, 60, 70},
    )
    click_res, _ = ep.determine_media_resolution(ep.load_ticks(click_session), tag="exploration")
    assert click_res == "MEDIA_RESOLUTION_HIGH"

    # MMB-only zoom clicks are excluded from UI HIGH-res routing
    mmb_ticks = [
        ep.TickRecord(
            window_idx=i,
            t_start=i * 0.2,
            t_end=(i + 1) * 0.2,
            frame_t=i * 0.2,
            frame_rel=f"frames/{i:06d}.jpg",
            audio_sample_start=i * 9600,
            audio_sample_end=(i + 1) * 9600,
            action_token="",
            subticks=[],
            dxgi_frame_ts=float(i + 1),
            stale_dxgi=False,
            total_dx=0,
            total_dy=0,
            total_dz=0,
            active_keys=frozenset({"MMB"}) if i < 20 else frozenset(),
            is_idle=i >= 20,
            has_click=i < 20,
            has_ui_key=False,
            has_interact_key=False,
        )
        for i in range(100)
    ]
    mmb_res, mmb_reason = ep.determine_media_resolution(mmb_ticks, tag="exploration")
    assert mmb_res == "MEDIA_RESOLUTION_LOW"
    assert mmb_reason == "plain_movement"

    # UI key + click >=4 routes to HIGH; 1 UI key in 10 windows (10%) routes to HIGH
    ui_session = _make_session(tmp_path / "ui", num_windows=10, tag="exploration", ui_indices={2})
    ui_res, _ = ep.determine_media_resolution(ep.load_ticks(ui_session), tag="exploration")
    assert ui_res == "MEDIA_RESOLUTION_HIGH"


def test_prepare_skips_afk_chunks_and_is_resumable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # 300 windows = 1 chunk (60 s at 5 Hz); 600 = 2 chunks
    # Chunk 0 active, Chunk 1 >95% idle AFK
    idle_chunk1 = set(range(300, 595))
    session_dir = _make_session(
        tmp_path,
        num_windows=600,
        idle_indices=idle_chunk1,
        click_indices={50, 100},
        ui_indices={200},
    )
    work_dir = tmp_path / "work"
    mux_calls: list[str] = []

    def fake_mux(*, out_mp4: Path, **kwargs: object) -> None:
        mux_calls.append(out_mp4.name)
        out_mp4.parent.mkdir(parents=True, exist_ok=True)
        out_mp4.write_bytes(b"fake-mp4-data")

    monkeypatch.setattr(ep, "mux_chunk_mp4", fake_mux)

    manifest1 = ep.prepare_session(session_dir, work_dir, ffmpeg_bin="ffmpeg")
    assert len(manifest1["chunks"]) == 1
    assert manifest1["chunks"][0]["chunk_id"] == "chunk_000"
    assert manifest1["chunks"][0]["media_resolution"] == "MEDIA_RESOLUTION_HIGH"
    assert len(manifest1["chunks"][0]["targets"]) == 36
    assert len(manifest1["skipped_chunks"]) == 1
    assert manifest1["skipped_chunks"][0]["reason"] == "idle_afk"
    assert mux_calls == ["chunk_000.mp4"]

    # Second run skips already-muxed MP4
    ep.prepare_session(session_dir, work_dir, ffmpeg_bin="ffmpeg")
    assert mux_calls == ["chunk_000.mp4"]


def test_submit_and_collect_end_to_end_with_retry_merge(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    session_dir = _make_session(
        tmp_path,
        num_windows=600,
        click_indices={20, 40, 320, 340},
        idle_indices={5, 6, 7, 8, 9, 10},
    )
    work_dir = tmp_path / "work"

    def fake_mux(*, out_mp4: Path, **kwargs: object) -> None:
        out_mp4.parent.mkdir(parents=True, exist_ok=True)
        out_mp4.write_bytes(b"fake-mp4")

    monkeypatch.setattr(ep, "mux_chunk_mp4", fake_mux)
    manifest = ep.prepare_session(session_dir, work_dir, max_targets=2, ffmpeg_bin="ffmpeg")
    assert len(manifest["chunks"]) == 2

    # 1. Submit max-chunks 2
    files_api = _FakeFilesAPI()
    batches_api = _FakeBatchesAPI()
    fake_client = SimpleNamespace(files=files_api, batches=batches_api)

    state = ep.submit_batch(work_dir, max_chunks=2, client=fake_client)
    assert state["job_name"] == "batches/job_1"
    assert batches_api.created[0]["model"] == "gemini-3.8-flash"

    # Verify camelCase batch JSONL structure
    req_lines = (work_dir / "batch_requests.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(req_lines) == 2
    req0 = json.loads(req_lines[0])
    assert req0["key"] == "chunk_000"
    part0 = req0["request"]["contents"][0]["parts"][0]
    assert part0["fileData"]["mimeType"] == "video/mp4"
    assert part0["videoMetadata"]["fps"] == 5.0
    assert part0["mediaProcessing"] == "STATIC"
    gen_cfg = req0["request"]["generationConfig"]
    assert gen_cfg["thinkingConfig"]["thinkingLevel"] == "LOW"
    assert gen_cfg["responseMimeType"] == "application/json"
    assert "responseJsonSchema" in gen_cfg
    assert gen_cfg["mediaResolution"] == "MEDIA_RESOLUTION_HIGH"

    # Re-running submit reuses already-uploaded MP4 URIs
    uploads_before = len(files_api.uploads)
    ep.submit_batch(work_dir, max_chunks=2, client=fake_client)
    # Only the new batch_requests.jsonl is uploaded (not the 2 MP4s)
    assert len(files_api.uploads) == uploads_before + 1

    # 2. Collect: chunk_000 succeeds (all 2 targets), chunk_001 fails validation
    c0_targets = manifest["chunks"][0]["targets"]
    assert len(c0_targets) == 2
    c0_payload = {
        "chunk_id": "chunk_000",
        "annotations": [
            {
                "window_idx": c0_targets[0]["window_idx"],
                "ui_mode": "build_mode",
                "event_type": "world_build",
                "audio_cue": False,
                "needs_thought": True,
                "thought": "Ghost snapped cleanly; wood count decreased before the next ghost banner flashed.",
            },
            {
                "window_idx": c0_targets[1]["window_idx"],
                "ui_mode": "gameplay",
                "event_type": "movement_std",
                "audio_cue": False,
                "needs_thought": False,
                "thought": "Path ahead is clear, moving forward toward the workbench.",
            },
        ],
    }
    output_lines = [
        json.dumps(
            {
                "key": "chunk_000",
                "response": {
                    "usageMetadata": {"promptTokenCount": 1200, "candidatesTokenCount": 90, "totalTokenCount": 1290},
                    "candidates": [
                        {
                            "content": {
                                "parts": [
                                    {"thought": True, "text": "internal scratch"},
                                    {"text": json.dumps(c0_payload)},
                                ]
                            }
                        }
                    ],
                },
            }
        ),
        json.dumps(
            {
                "key": "chunk_001",
                "response": {"candidates": [{"content": {"parts": [{"text": "{bad json"}]}}]},
            }
        ),
    ]
    files_api.download_payload = ("\n".join(output_lines) + "\n").encode("utf-8")

    res1 = ep.collect_batch(work_dir, poll=True, cleanup=False, max_idle_ratio=1.0, client=fake_client)
    assert res1["rows_exported"] == 2
    assert res1["retry_chunks"] == ["chunk_001"]
    assert res1["usage_metadata"]["promptTokenCount"] == 2400
    assert (work_dir / "retry_chunks.txt").read_text(encoding="utf-8").strip() == "chunk_001"

    rows = [json.loads(line) for line in (work_dir / "train_gemma4.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 2
    r0 = rows[0]
    # P0-1: native Gemma 4 format — system free of literal <|think|>, assistant uses <|channel>thought\n...<channel|>
    assert r0["system"] == "You are EchoSight, an autonomous Palworld agent."
    assert "<|think|>" not in r0["system"]
    # Media before text: 4 images + 1 audio_slice + 1 text
    assert [item["type"] for item in r0["user"]] == ["image", "image", "image", "image", "audio_slice", "text"]
    assert r0["user"][-1]["text"] == "Tag: building."
    assert r0["user"][4]["sample_rate"] == 96000
    assert r0["assistant"].startswith("<|channel>thought\nGhost snapped cleanly;")
    # Verbatim ground-truth action token joined back
    ticks_by_idx = {t.window_idx: t for t in ep.load_ticks(session_dir)}
    assert r0["assistant"].endswith("\n<channel|>" + ticks_by_idx[c0_targets[0]["window_idx"]].action_token)

    assert r0["meta"]["event_type"] == "world_build"
    assert r0["meta"]["event_category"] == "world"
    assert r0["meta"]["audio_cue"] is False
    assert r0["meta"]["needs_thought"] is True
    assert r0["meta"]["teacher_model"] == ep.DEFAULT_MODEL
    assert res1["event_type_counts"] == {"movement_std": 1, "world_build": 1}

    # 3. Retry chunk_001 only and verify merge preserves chunk_000 rows + cleanup deletes remote files
    ep.submit_batch(work_dir, only_retry=True, client=fake_client)
    c1_targets = manifest["chunks"][1]["targets"]
    c1_payload = {
        "chunk_id": "chunk_001",
        "annotations": [
            {
                "window_idx": t["window_idx"],
                "ui_mode": "gameplay",
                "event_type": "combat_engage",
                "thought": "Target entered crosshair range; clicking to attack.",
            }
            for t in c1_targets
        ],
    }
    files_api.download_payload = (
        json.dumps(
            {
                "key": "chunk_001",
                "response": {"candidates": [{"content": {"parts": [{"text": json.dumps(c1_payload)}]}}]},
            }
        )
        + "\n"
    ).encode("utf-8")

    res2 = ep.collect_batch(work_dir, poll=True, cleanup=True, max_idle_ratio=1.0, client=fake_client)
    assert res2["rows_exported"] == 4
    assert res2["retry_chunks"] == []
    assert res2["deleted_remote"] > 0
    assert (work_dir / "retry_chunks.txt").read_text(encoding="utf-8") == ""


def test_downsample_idle_rows_caps_ratio() -> None:
    rows = [
        {"meta": {"window_idx": i, "is_idle": i < 50}}
        for i in range(150)  # 50 idle + 100 active = 33.3% idle
    ]
    capped = ep._downsample_idle_rows(rows, max_idle_ratio=0.08)
    idle_kept = sum(1 for r in capped if r["meta"]["is_idle"])
    active_kept = sum(1 for r in capped if not r["meta"]["is_idle"])
    assert active_kept == 100
    assert 0 < idle_kept <= 9
    assert (idle_kept / len(capped)) <= 0.08 + 1e-9


def test_env_status_and_work_dir_summary(tmp_path: Path) -> None:
    status = ep.check_environment_status(configured_api_key="test-key")
    assert status["genai_ok"] is True
    assert status["pydantic_ok"] is True
    assert status["api_key_ok"] is True

    summary = ep.load_work_dir_summary(tmp_path / "missing_dir")
    assert summary["exists"] is False
    assert summary["exported_rows"] == 0
    assert summary["retry_chunks"] == []


def test_hub_distill_tab_module_imports_and_config_key() -> None:
    from echosight.config import HubSettings
    from echosight.hub.tabs.distill_tab import DistillTab
    from echosight.hub.tabs.formatter_tab import FormatterTab

    settings = HubSettings()
    assert settings.gemini_api_key == ""
    assert settings.distill_model == "gemini-3.8-flash"
    assert hasattr(DistillTab, "apply_theme")
    assert hasattr(DistillTab, "sync_from_settings")
    assert hasattr(DistillTab, "cancel")
    assert hasattr(DistillTab, "set_session")
    assert hasattr(FormatterTab, "set_sources")


def _write_real_jpegs(session_dir: Path, count: int) -> None:
    import cv2

    frames_dir = session_dir / "frames"
    img = np.full((360, 640, 3), 90, dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    payload = buf.tobytes()
    for i in range(count):
        (frames_dir / f"{i:06d}.jpg").write_bytes(payload)


def test_format_dataset_skips_stale_dxgi_by_default(tmp_path: Path) -> None:
    from echosight.format_dataset import format_dataset

    session_dir = _make_session(tmp_path / "raw", num_windows=8, stale_indices={2, 3, 6})
    _write_real_jpegs(session_dir, 9)

    out_skip = tmp_path / "fmt_skip"
    manifest_skip = format_dataset(session_dir, out_skip, width=320, height=180, skip_stale_dxgi=True)
    rows_skip = [json.loads(ln) for ln in manifest_skip.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert [r["window_idx"] for r in rows_skip] == [0, 1, 4, 5, 7]
    assert "has_thought" not in rows_skip[0]  # Control baseline schema untouched

    out_all = tmp_path / "fmt_all"
    manifest_all = format_dataset(session_dir, out_all, width=320, height=180, skip_stale_dxgi=False)
    rows_all = [json.loads(ln) for ln in manifest_all.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(rows_all) == 8


def test_format_dataset_merges_distill_hybrid_and_distill_only(tmp_path: Path) -> None:
    from echosight.format_dataset import format_dataset

    session_dir = _make_session(tmp_path / "raw", num_windows=10, stale_indices={2}, click_indices={5})
    _write_real_jpegs(session_dir, 11)

    distill_dir = tmp_path / "distill" / session_dir.name
    distill_dir.mkdir(parents=True, exist_ok=True)
    (distill_dir / "chunks_manifest.json").write_text(
        json.dumps({"session_dir": str(session_dir.resolve())}),
        encoding="utf-8",
    )
    train_row = {
        "system": "<|think|>You are EchoSight, an autonomous Palworld agent.",
        "user": [{"type": "text", "text": "Tag: building."}],
        "assistant": "<thought>Ghost snapped green on foundation; clicking to place.</thought>\n<|action_start|> 0 0 0 ; LMB ; LMB ; None ; None ; None ; None <|action_end|>",
        "meta": {
            "window_idx": 5,
            "chunk_id": "chunk_000",
            "ui_mode": "build_mode",
            "event_type": "world_build",
            "audio_cue": True,
            "needs_thought": True,
            "teacher_model": "local/gemma-4-12b-unified",
        },
    }
    (distill_dir / "train_gemma4.jsonl").write_text(json.dumps(train_row) + "\n", encoding="utf-8")

    # 1. Hybrid mode: all non-stale windows kept; window 5 gets <thought> + history_images
    out_hybrid = tmp_path / "fmt_hybrid"
    manifest_hybrid = format_dataset(
        session_dir,
        out_hybrid,
        width=320,
        height=180,
        skip_stale_dxgi=True,
        distill_dir=tmp_path / "distill",
        distill_only=False,
    )
    rows_hybrid = [json.loads(ln) for ln in manifest_hybrid.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(rows_hybrid) == 9  # 10 - 1 stale (window 2)
    by_idx = {r["window_idx"]: r for r in rows_hybrid}
    assert by_idx[5]["has_thought"] is True
    assert by_idx[5]["thought"] == "Ghost snapped green on foundation; clicking to place."
    assert by_idx[5]["ui_mode"] == "build_mode"
    assert by_idx[5]["event_type"] == "world_build"
    assert by_idx[5]["event_category"] == "world"
    assert by_idx[5]["audio_cue"] is True
    assert by_idx[5]["needs_thought"] is True
    assert by_idx[5]["teacher_model"] == "local/gemma-4-12b-unified"
    assert by_idx[5]["target"].startswith("<|channel>thought\nGhost snapped green on foundation; clicking to place.\n<channel|>")
    assert by_idx[5]["action_token"] in by_idx[5]["target"]
    assert by_idx[4]["has_thought"] is False
    assert by_idx[4]["target"] == by_idx[4]["action_token"]

    # 2. Distill-only mode: only window 5 exported, but history frames {2, 3, 4, 5} resized on disk
    out_only = tmp_path / "fmt_distill_only"
    manifest_only = format_dataset(
        session_dir,
        out_only,
        width=320,
        height=180,
        skip_stale_dxgi=True,
        distill_dir=distill_dir,
        distill_only=True,
    )
    rows_only = [json.loads(ln) for ln in manifest_only.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(rows_only) == 1
    row5 = rows_only[0]
    assert row5["window_idx"] == 5
    assert row5["has_thought"] is True
    assert len(row5["history_images"]) == 4
    for rel_img in row5["history_images"]:
        assert (out_only / rel_img).exists()
    assert (out_only / row5["audio"]).exists()


def test_load_ticks_and_prepare_handle_null_frame_fields(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """P0 (H2): Recorder writes frame_t=null and frame_rel=null before first frame or on drop."""
    session_dir = _make_session(tmp_path, num_windows=10, click_indices={4})
    ticks_path = session_dir / "ticks.jsonl"
    rows = [json.loads(ln) for ln in ticks_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    rows[0]["frame_t"] = None
    rows[0]["frame_rel"] = None
    rows[3]["frame_t"] = None
    rows[3]["frame_rel"] = None
    ticks_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    records = ep.load_ticks(session_dir)
    assert len(records) == 10
    assert records[0].stale_dxgi is True
    assert records[0].frame_rel == ""
    assert records[0].frame_t >= 0.0
    assert records[3].stale_dxgi is True
    assert records[4].stale_dxgi is False

    work_dir = tmp_path / "work_null"
    monkeypatch.setattr(ep, "mux_chunk_mp4", lambda **kw: kw["out_mp4"].write_bytes(b"fake"))
    manifest = ep.prepare_session(session_dir, work_dir, ffmpeg_bin="ffmpeg")
    assert len(manifest["chunks"]) == 1
    target_ids = {t["window_idx"] for t in manifest["chunks"][0]["targets"]}
    assert 0 not in target_ids
    assert 3 not in target_ids


def test_collect_handles_partially_succeeded_and_failed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """P0 (H1): Polling terminates on JOB_STATE_PARTIALLY_SUCCEEDED and JOB_STATE_FAILED."""
    session_dir = _make_session(tmp_path, num_windows=20, click_indices={4, 12})
    work_dir = tmp_path / "work_partial"
    monkeypatch.setattr(ep, "mux_chunk_mp4", lambda **kw: kw["out_mp4"].write_bytes(b"fake"))
    manifest = ep.prepare_session(session_dir, work_dir, ffmpeg_bin="ffmpeg")
    c0 = manifest["chunks"][0]
    t0 = c0["targets"][0]

    files_api = _FakeFilesAPI()
    batches_api = _FakeBatchesAPI()
    fake_client = SimpleNamespace(files=files_api, batches=batches_api)

    ep.submit_batch(work_dir, video_fps=5.0, client=fake_client)
    req_line = json.loads((work_dir / "batch_requests.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert req_line["request"]["contents"][0]["parts"][0]["videoMetadata"]["fps"] == 5.0

    # Simulate PARTIALLY_SUCCEEDED
    c0_payload = {
        "chunk_id": "chunk_000",
        "annotations": [
            {
                "window_idx": t0["window_idx"],
                "ui_mode": "gameplay",
                "event_type": "world_interact",
                "thought": "Valid target in partial batch.",
            }
        ],
    }
    files_api.download_payload = (
        json.dumps(
            {
                "key": "chunk_000",
                "response": {"candidates": [{"content": {"parts": [{"text": json.dumps(c0_payload)}]}}]},
            }
        )
        + "\n"
    ).encode("utf-8")
    batches_api.get = lambda *, name: SimpleNamespace(  # type: ignore[method-assign]
        name=name,
        state=SimpleNamespace(name="JOB_STATE_PARTIALLY_SUCCEEDED"),
        dest=SimpleNamespace(file_name="files/partial_out"),
        error=None,
    )
    res = ep.collect_batch(work_dir, poll=True, client=fake_client)
    assert res["status"] == "succeeded"
    assert res["rows_exported"] == 1

    # Simulate FAILED on a fresh work_dir
    work_fail = tmp_path / "work_fail"
    ep.prepare_session(session_dir, work_fail, ffmpeg_bin="ffmpeg")
    ep.submit_batch(work_fail, client=fake_client)
    batches_api.get = lambda *, name: SimpleNamespace(  # type: ignore[method-assign]
        name=name,
        state=SimpleNamespace(name="JOB_STATE_FAILED"),
        dest=None,
        error="quota exceeded",
    )
    with pytest.raises(RuntimeError, match="JOB_STATE_FAILED"):
        ep.collect_batch(work_fail, poll=True, client=fake_client)
    assert "chunk_000" in (work_fail / "retry_chunks.txt").read_text(encoding="utf-8")


def test_formatter_cancel_preserves_previous_manifest_and_files(tmp_path: Path) -> None:
    """P0 (H4): Cancelling a second formatter run leaves the prior dataset.jsonl and its JPEGs/WAVs intact."""
    import threading

    from echosight.format_dataset import format_dataset

    session_dir = _make_session(tmp_path / "raw", num_windows=6)
    _write_real_jpegs(session_dir, 7)
    out_dir = tmp_path / "fmt"

    manifest = format_dataset(session_dir, out_dir, width=320, height=180)
    orig_rows = [json.loads(ln) for ln in manifest.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(orig_rows) == 6

    cancel_ev = threading.Event()
    cancel_ev.set()
    format_dataset(session_dir, out_dir, width=320, height=180, cancel_event=cancel_ev)

    # Previous manifest and every referenced file must still exist on disk
    after_rows = [json.loads(ln) for ln in manifest.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert after_rows == orig_rows
    for row in after_rows:
        assert (out_dir / row["image"]).exists()
        assert (out_dir / row["audio"]).exists()
    assert not list(out_dir.glob(".staging_*"))


def test_retry_merge_newest_wins_and_scoped_cleanup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """P1 (M1, M2, M3): Newest batch output wins on retry, and --cleanup preserves in-flight job files."""
    session_dir = _make_session(tmp_path, num_windows=400, click_indices={10, 310})
    work_dir = tmp_path / "work_merge"
    monkeypatch.setattr(ep, "mux_chunk_mp4", lambda **kw: kw["out_mp4"].write_bytes(b"fake"))
    manifest = ep.prepare_session(session_dir, work_dir, max_targets=1, ffmpeg_bin="ffmpeg")
    assert len(manifest["chunks"]) == 2
    t0 = manifest["chunks"][0]["targets"][0]

    files_api = _FakeFilesAPI()
    batches_api = _FakeBatchesAPI()
    fake_client = SimpleNamespace(files=files_api, batches=batches_api)

    # Job 1 submits chunk_000, Job 2 submits chunk_000 (retry) & chunk_001
    ep.submit_batch(work_dir, max_chunks=1, client=fake_client)
    ep.submit_batch(work_dir, max_chunks=2, client=fake_client)

    # Job 1 returns old thought; Job 2 is still RUNNING
    old_payload = {
        "chunk_id": "chunk_000",
        "annotations": [{"window_idx": t0["window_idx"], "ui_mode": "gameplay", "event_type": "world_interact", "thought": "OLD"}],
    }
    files_api.download_payload = (
        json.dumps(
            {
                "key": "chunk_000",
                "response": {"candidates": [{"content": {"parts": [{"text": json.dumps(old_payload)}]}}]},
            }
        )
        + "\n"
    ).encode("utf-8")

    def _get_job(*, name: str) -> SimpleNamespace:
        if name == "batches/job_1":
            return SimpleNamespace(
                name=name,
                state=SimpleNamespace(name="JOB_STATE_SUCCEEDED"),
                dest=SimpleNamespace(file_name="files/res_1"),
                error=None,
            )
        return SimpleNamespace(name=name, state=SimpleNamespace(name="JOB_STATE_RUNNING"), dest=None, error=None)

    batches_api.get = _get_job  # type: ignore[method-assign]
    ep.collect_batch(work_dir, poll=False, cleanup=True, client=fake_client)
    # chunk_000's uploaded MP4 is still referenced by in-flight job_2, so it must NOT be deleted (M3)
    state_mid = json.loads((work_dir / "batch_state.json").read_text(encoding="utf-8"))
    assert "chunk_000" in state_mid["uploaded_files"]

    # Now Job 2 finishes with NEW thought for the same window_idx -> NEW must overwrite OLD (M1)
    new_payload = {
        "chunk_id": "chunk_000",
        "annotations": [{"window_idx": t0["window_idx"], "ui_mode": "gameplay", "event_type": "world_interact", "thought": "NEW"}],
    }
    files_api.download_payload = (
        json.dumps(
            {
                "key": "chunk_000",
                "response": {"candidates": [{"content": {"parts": [{"text": json.dumps(new_payload)}]}}]},
            }
        )
        + "\n"
    ).encode("utf-8")
    batches_api.get = lambda *, name: SimpleNamespace(  # type: ignore[method-assign]
        name=name,
        state=SimpleNamespace(name="JOB_STATE_SUCCEEDED"),
        dest=SimpleNamespace(file_name="files/res_2"),
        error=None,
    )
    ep.collect_batch(work_dir, poll=False, cleanup=True, client=fake_client)
    exported = [json.loads(ln) for ln in (work_dir / "train_gemma4.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert exported[0]["assistant"].startswith("<|channel>thought\nNEW\n<channel|>")


def test_distill_only_without_distill_dir_raises(tmp_path: Path) -> None:
    """P1 (M6): distill_only=True requires distill_dir in the Python API too."""
    from echosight.format_dataset import format_dataset

    session_dir = _make_session(tmp_path / "raw", num_windows=4)
    with pytest.raises(ValueError, match="distill_only=True requires distill_dir"):
        format_dataset(session_dir, tmp_path / "out", distill_dir=None, distill_only=True)


# ---------------------------------------------------------------------------
# Batch 1 (Phase 0) Regression & Security Tests
# ---------------------------------------------------------------------------


def test_p0_3_path_traversal_and_safety_gate_block_uploads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """P0-3: Path traversal rejected in mux_chunk_mp4 / submit_batch / collect_batch; safety gate blocks online games."""
    session_dir = _make_session(tmp_path, num_windows=6, click_indices={2})
    ticks = ep.load_ticks(session_dir)
    # 1. Traversal in frame_rel
    bad_tick = ep.TickRecord(
        **{**ticks[0].__dict__, "frame_rel": "../secret.jpg"},
    )
    with pytest.raises(ValueError, match="Refusing frame_rel outside"):
        ep.mux_chunk_mp4(
            ffmpeg_bin="ffmpeg",
            session_dir=session_dir,
            chunk=[bad_tick],
            video_hz=5,
            audio_path=None,
            audio_sample_rate=96000,
            out_mp4=tmp_path / "out.mp4",
        )

    # 2. Protected game blocked at prepare AND submit before any upload (P0-3 / F-03)
    bad_session = _make_session(tmp_path / "bad_game", num_windows=6, game="ARC Raiders", click_indices={2})
    work_bad = tmp_path / "work_bad"
    monkeypatch.setattr(ep, "mux_chunk_mp4", lambda **kw: kw["out_mp4"].write_bytes(b"fake"))
    with pytest.raises(RuntimeError, match="Safety Guard blocked cloud upload"):
        ep.prepare_session(bad_session, work_bad, ffmpeg_bin="ffmpeg")

    # Even if a tampered manifest already exists on disk, submit_batch still blocks before upload
    ep.prepare_session(session_dir, work_bad, ffmpeg_bin="ffmpeg")
    bad_manifest_path = work_bad / "chunks_manifest.json"
    bad_manifest = json.loads(bad_manifest_path.read_text(encoding="utf-8"))
    bad_manifest["game"] = "ARC Raiders"
    bad_manifest["chunks"][0]["game"] = "ARC Raiders"
    bad_manifest_path.write_text(json.dumps(bad_manifest), encoding="utf-8")
    fake_client = SimpleNamespace(files=_FakeFilesAPI(), batches=_FakeBatchesAPI())
    with pytest.raises(RuntimeError, match="Safety Guard blocked cloud upload"):
        ep.submit_batch(work_bad, client=fake_client)
    assert len(fake_client.files.uploads) == 0

    # 3. Traversal in mp4_rel in chunks_manifest.json
    work_trav = tmp_path / "work_trav"
    ep.prepare_session(session_dir, work_trav, ffmpeg_bin="ffmpeg")
    m_path = work_trav / "chunks_manifest.json"
    m = json.loads(m_path.read_text(encoding="utf-8"))
    m["chunks"][0]["mp4_rel"] = "../outside.mp4"
    m_path.write_text(json.dumps(m), encoding="utf-8")
    with pytest.raises(ValueError, match="Refusing mp4_rel outside"):
        ep.submit_batch(work_trav, client=fake_client)


def test_p0_3_dry_run_and_preflight_model_check(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """P0-3: --dry-run estimates cost with zero uploads; pre-flight models.get(model) runs before MP4 uploads."""
    session_dir = _make_session(tmp_path, num_windows=20, click_indices={2, 4, 6, 8})
    work_dir = tmp_path / "work_dry"
    monkeypatch.setattr(ep, "mux_chunk_mp4", lambda **kw: kw["out_mp4"].write_bytes(b"fake"))
    ep.prepare_session(session_dir, work_dir, ffmpeg_bin="ffmpeg")

    files_api = _FakeFilesAPI()
    batches_api = _FakeBatchesAPI()
    models_checked: list[str] = []

    class _ModelsAPI:
        def get(self, *, model: str) -> SimpleNamespace:
            models_checked.append(model)
            if model == "bad-model":
                raise RuntimeError("404 NOT_FOUND")
            return SimpleNamespace(name=model)

    fake_client = SimpleNamespace(files=files_api, batches=batches_api, models=_ModelsAPI())

    dry = ep.submit_batch(work_dir, dry_run=True, client=fake_client)
    assert dry["dry_run"] is True
    assert dry["chunks_count"] == 1
    assert dry["est_input_tokens"] > 0
    assert len(files_api.uploads) == 0

    with pytest.raises(RuntimeError, match="Pre-flight model check failed"):
        ep.submit_batch(work_dir, model="bad-model", client=fake_client)
    assert len(files_api.uploads) == 0
    assert models_checked == ["bad-model"]


def test_p0_4_downscale_referenced_frames_handles_empty_frame_rel(tmp_path: Path) -> None:
    """P0-4: Empty frame_rel does not crash _downscale_referenced_frames; valid frames write atomically."""
    session_dir = _make_session(tmp_path, num_windows=4)
    _write_real_jpegs(session_dir, 5)
    ticks = ep.load_ticks(session_dir)
    tick_map = {t.window_idx: t for t in ticks}
    tick_map[0] = ep.TickRecord(**{**tick_map[0].__dict__, "frame_rel": ""})

    work_dir = tmp_path / "work_ds"
    written = ep._downscale_referenced_frames(
        session_dir=session_dir,
        work_dir=work_dir,
        tick_by_window=tick_map,
        referenced_indices=[0, 1],
    )
    assert written == 1
    assert not (work_dir / "frames_720p" / "000000.jpg").exists()
    assert (work_dir / "frames_720p" / "000001.jpg").is_file()


def test_p0_5_prompt_is_strictly_clip_relative(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """P0-5: build_chunk_prompt uses clip-relative video_time/clip_t and omits session-relative frame_t."""
    session_dir = _make_session(tmp_path, num_windows=10, click_indices={5})
    work_dir = tmp_path / "work_prompt"
    monkeypatch.setattr(ep, "mux_chunk_mp4", lambda **kw: kw["out_mp4"].write_bytes(b"fake"))
    manifest = ep.prepare_session(session_dir, work_dir, ffmpeg_bin="ffmpeg")
    prompt = ep.build_chunk_prompt(manifest["chunks"][0], manifest)
    assert "clip_t=" in prompt
    assert "frame_t=" not in prompt


def test_p1_12_real_mux_chunk_mp4_null_frames_and_wav_header_sr(tmp_path: Path) -> None:
    """P0/P1-12: Un-mocked mux_chunk_mp4 handles leading/middle null frames and reads real WAV header SR."""
    ffmpeg_bin = ep.find_ffmpeg()
    if not ffmpeg_bin:
        pytest.skip("ffmpeg not installed in test environment")

    session_dir = _make_session(tmp_path, num_windows=6, with_audio=False)
    _write_real_jpegs(session_dir, 7)

    # Write a 48 kHz WAV even though meta.json claims 96 kHz — mux_chunk_mp4 must read header SR (48 kHz)
    wav_path = session_dir / "audio_stereo.wav"
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(48000)
        wf.writeframes(np.zeros((6 * 9600, 2), dtype=np.int16).tobytes())

    ticks = ep.load_ticks(session_dir)
    # Null out leading (idx 0) and middle (idx 3) frames
    patched = [
        ep.TickRecord(
            **{
                **t.__dict__,
                "frame_rel": "" if t.window_idx in (0, 3) else t.frame_rel,
                "audio_sample_start": t.window_idx * 9600,
                "audio_sample_end": (t.window_idx + 1) * 9600,
            }
        )
        for t in ticks
    ]
    out_mp4 = tmp_path / "real_chunk.mp4"
    ep.mux_chunk_mp4(
        ffmpeg_bin=ffmpeg_bin,
        session_dir=session_dir,
        chunk=patched,
        video_hz=5,
        audio_path=wav_path,
        audio_sample_rate=96000,  # intentionally wrong meta SR; header is 48000
        out_mp4=out_mp4,
    )
    assert out_mp4.is_file()
    assert out_mp4.stat().st_size > 1000


def test_p2_2_multi_session_prepare_and_partial_retry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """P2-2 & M1: prepare_multi_session queues multiple short sessions; partial chunk responses re-queue."""
    s1 = _make_session(tmp_path / "s1", num_windows=12, game="Palworld", tag="building", click_indices={2, 4, 6, 8})
    s2 = _make_session(tmp_path / "s2", num_windows=12, game="Cyberpunk 2077", tag="combat", click_indices={1, 3, 5, 7})
    work_dir = tmp_path / "work_multi"
    monkeypatch.setattr(ep, "mux_chunk_mp4", lambda **kw: kw["out_mp4"].write_bytes(b"fake"))

    manifest = ep.prepare_multi_session([s1, s2], work_dir, max_targets=2, ffmpeg_bin="ffmpeg")
    assert manifest["multi_session"] is True
    assert len(manifest["chunks"]) == 2
    assert {c["game"] for c in manifest["chunks"]} == {"Palworld", "Cyberpunk 2077"}

    files_api = _FakeFilesAPI()
    batches_api = _FakeBatchesAPI()
    fake_client = SimpleNamespace(files=files_api, batches=batches_api)
    ep.submit_batch(work_dir, client=fake_client)

    # Return only 1 of 2 targets for chunk 0 -> M1 must re-queue chunk 0
    c0 = manifest["chunks"][0]
    c0_partial = {
        "chunk_id": c0["chunk_id"],
        "annotations": [
            {
                "window_idx": c0["targets"][0]["window_idx"],
                "ui_mode": "gameplay",
                "event_type": "world_interact",
                "thought": "Partial response covering 1 of 2 targets.",
            }
        ],
    }
    files_api.download_payload = (
        json.dumps(
            {
                "key": c0["chunk_id"],
                "response": {"candidates": [{"content": {"parts": [{"text": json.dumps(c0_partial)}]}}]},
            }
        )
        + "\n"
    ).encode("utf-8")
    res = ep.collect_batch(work_dir, poll=True, client=fake_client)
    assert c0["chunk_id"] in res["retry_chunks"]


def test_p0_formatter_mid_run_exception_preserves_previous_manifest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """P0 (H4): Mid-run exception during format_dataset preserves previous dataset.jsonl and assets."""
    from echosight import format_dataset as fd

    session_dir = _make_session(tmp_path / "raw", num_windows=6)
    _write_real_jpegs(session_dir, 7)
    out_dir = tmp_path / "fmt"
    manifest = fd.format_dataset(session_dir, out_dir, width=320, height=180)
    orig_text = manifest.read_text(encoding="utf-8")

    def _boom(*args: object, **kwargs: object) -> object:
        raise OSError("Simulated mid-run disk failure")

    monkeypatch.setattr(fd, "write_mono_wav_int16", _boom)
    with pytest.raises(OSError, match="Simulated mid-run disk failure"):
        fd.format_dataset(session_dir, out_dir, width=320, height=180)

    assert manifest.read_text(encoding="utf-8") == orig_text
    assert not list(out_dir.glob(".staging_*"))


def test_p1_2_stall_audio_keeps_trailing_causal_window_and_p1_11_hybrid_history(tmp_path: Path) -> None:
    """P1-2: >200 ms audio span keeps trailing 200 ms; P1-11: hybrid mode preserves stale history frames."""
    from echosight.format_dataset import format_dataset, stereo_to_mono_16khz

    # P1-2 unit test: first 200 ms = silence (0), trailing 200 ms = loud (+10000)
    sr = 16000
    first_200ms = np.zeros((3200, 2), dtype=np.int16)
    last_200ms = np.full((3200, 2), 10000, dtype=np.int16)
    combined = np.concatenate([first_200ms, last_200ms], axis=0)
    out = stereo_to_mono_16khz(combined, src_sample_rate=sr, target_sample_rate=16000, target_duration_ms=200)
    assert len(out) == 3200
    assert int(np.mean(out)) > 9000

    # P1-11 hybrid mode: window 4 is stale DXGI, window 5 is annotated -> frame 4 must exist on disk for history
    session_dir = _make_session(tmp_path / "raw_h", num_windows=8, stale_indices={4}, click_indices={5})
    _write_real_jpegs(session_dir, 9)
    distill_dir = tmp_path / "distill_h"
    distill_dir.mkdir()
    (distill_dir / "chunks_manifest.json").write_text(json.dumps({"session_dir": str(session_dir.resolve())}), encoding="utf-8")
    (distill_dir / "train_gemma4.jsonl").write_text(
        json.dumps(
            {
                "system": "You are EchoSight, an autonomous Palworld agent.",
                "user": [{"type": "text", "text": "Tag: building."}],
                "assistant": "<|channel>thought\nChecking history frame 4.\n<channel|><|action_start|> 0 0 0 ; LMB ; LMB ; None ; None ; None ; None <|action_end|>",
                "meta": {"window_idx": 5, "chunk_id": "chunk_000", "ui_mode": "gameplay", "event_type": "world_interact"},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    out_hybrid = tmp_path / "fmt_h"
    manifest = format_dataset(
        session_dir,
        out_hybrid,
        width=320,
        height=180,
        skip_stale_dxgi=True,
        distill_dir=distill_dir,
        distill_only=False,
    )
    rows = [json.loads(ln) for ln in manifest.read_text(encoding="utf-8").splitlines() if ln.strip()]
    by_idx = {r["window_idx"]: r for r in rows}
    assert 4 not in by_idx  # stale row not emitted as training target
    assert 5 in by_idx
    # C-4: Stale history frame 000004.jpg MUST actually be written to disk and referenced!
    assert any(rel.endswith("000004.jpg") for rel in by_idx[5]["history_images"])
    for rel_img in by_idx[5]["history_images"]:
        assert (out_hybrid / rel_img).is_file()


def test_teacher_event_type_taxonomy_schema_prompt_and_validation() -> None:
    """Canonical 27-tag event_type & 10-tag ui_mode taxonomies are enforced across prompt, schema, and Pydantic."""
    from pydantic import ValidationError

    from echosight.distillation import (
        EVENT_TYPE_GROUPS,
        EVENT_TYPE_TAGS,
        EVENT_TYPE_TO_CATEGORY,
        RESPONSE_JSON_SCHEMA,
        UI_MODE_TAGS,
        TargetAnnotation,
        build_teacher_system_instruction,
    )

    assert len(EVENT_TYPE_TAGS) == 27
    assert len(set(EVENT_TYPE_TAGS)) == 27
    assert "world_build" in EVENT_TYPE_TAGS
    assert set(EVENT_TYPE_GROUPS.keys()) == {"movement", "combat", "world", "state"}
    assert len(UI_MODE_TAGS) == 10

    # Schema enums & required booleans match canonical definitions verbatim
    item_schema = RESPONSE_JSON_SCHEMA["properties"]["annotations"]["items"]
    assert item_schema["properties"]["event_type"]["enum"] == list(EVENT_TYPE_TAGS)
    assert item_schema["properties"]["ui_mode"]["enum"] == list(UI_MODE_TAGS)
    assert item_schema["properties"]["audio_cue"]["type"] == "boolean"
    assert item_schema["properties"]["needs_thought"]["type"] == "boolean"
    assert {"audio_cue", "needs_thought"}.issubset(set(item_schema["required"]))

    # Teacher system instruction embeds every canonical tag, ui_mode, and tightened rules
    sys_prompt = build_teacher_system_instruction("Dying Light 2", "parkour")
    assert "In this frame" in sys_prompt  # explicitly banned captioner phrasing
    assert "audio_cue" in sys_prompt
    assert "needs_thought" in sys_prompt
    for mode in UI_MODE_TAGS:
        assert mode in sys_prompt
    for category, tags in EVENT_TYPE_GROUPS.items():
        assert category in sys_prompt
        for tag in tags:
            assert tag in sys_prompt
            assert EVENT_TYPE_TO_CATEGORY[tag] == category

    # Pydantic accepts and normalizes valid tags & ui_mode
    ann = TargetAnnotation(
        window_idx=10,
        ui_mode="  Gameplay ",
        event_type="  Movement_Parkour ",
        audio_cue=True,
        needs_thought=True,
        thought="Footsteps behind me; vaulting the ledge to break line of sight.",
    )
    assert ann.ui_mode == "gameplay"
    assert ann.event_type == "movement_parkour"
    assert ann.audio_cue is True
    assert ann.needs_thought is True

    # Pydantic rejects out-of-vocabulary event_type and ui_mode
    with pytest.raises(ValidationError, match="Invalid event_type"):
        TargetAnnotation(
            window_idx=10,
            ui_mode="gameplay",
            event_type="place_structure",
            thought="Invalid legacy tag should be rejected.",
        )
    with pytest.raises(ValidationError, match="Invalid ui_mode"):
        TargetAnnotation(
            window_idx=10,
            ui_mode="pause_screen_custom",
            event_type="state_menu",
            thought="Invalid ui_mode should be rejected.",
        )


def test_distill_local_openai_compatible_batching(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """distill_local batches targets to an OpenAI-compatible server with JSON-schema output and exports train_gemma4.jsonl."""
    session_dir = _make_session(tmp_path / "raw", num_windows=30, click_indices={5, 18})
    _write_real_jpegs(session_dir, 31)
    work_dir = tmp_path / "work_local"
    monkeypatch.setattr(ep, "mux_chunk_mp4", lambda **kw: kw["out_mp4"].write_bytes(b"fake"))
    manifest = ep.prepare_session(session_dir, work_dir, max_targets=2, ffmpeg_bin="ffmpeg")
    assert len(manifest["chunks"]) == 1
    c0 = manifest["chunks"][0]
    assert len(c0["targets"]) == 2

    captured_payloads: list[dict[str, object]] = []

    def _fake_post(url: str, payload: dict[str, object], *, api_key: str | None = None, timeout_s: float = 180.0) -> dict[str, object]:
        del api_key, timeout_s
        assert url == "http://127.0.0.1:8080/v1/chat/completions"
        captured_payloads.append(payload)
        # Verify strict JSON-schema response_format and attached base64 image parts
        rf = payload["response_format"]
        assert isinstance(rf, dict) and rf["type"] == "json_schema"
        user_content = payload["messages"][1]["content"]  # type: ignore[index]
        assert any(isinstance(p, dict) and p.get("type") == "image_url" for p in user_content)

        # Extract the target window_idx from the user text
        text_part = next(p["text"] for p in reversed(user_content) if isinstance(p, dict) and p.get("type") == "text")
        m = ep.re.search(r"window_idx=(\d+)", text_part)
        assert m is not None
        win_idx = int(m.group(1))
        body = {
            "chunk_id": c0["chunk_id"],
            "annotations": [
                {
                    "window_idx": win_idx,
                    "ui_mode": "build_mode",
                    "event_type": "world_build",
                    "audio_cue": False,
                    "needs_thought": True,
                    "thought": "Foundation snapped green; placing it now.",
                }
            ],
        }
        return {
            "choices": [{"message": {"content": json.dumps(body)}}],
            "usage": {"prompt_tokens": 500, "completion_tokens": 45, "total_tokens": 545},
        }

    res = ep.distill_local(
        work_dir,
        base_url="http://127.0.0.1:8080/v1",
        model="gemma-4-12b-unified",
        api_key="super-secret-local-key-never-write",
        batch_size=1,
        max_idle_ratio=1.0,
        http_post=_fake_post,
    )
    # Security check: API key must never be written in plaintext to any output file in work_dir
    for artifact in work_dir.rglob("*"):
        if artifact.is_file() and artifact.suffix in {".json", ".jsonl", ".txt"}:
            assert "super-secret-local-key-never-write" not in artifact.read_text(encoding="utf-8")
    assert len(captured_payloads) == 2
    assert res["status"] == "succeeded"
    assert res["backend"] == "local"
    assert res["teacher_model"] == "local/gemma-4-12b-unified"
    assert res["rows_exported"] == 2
    assert res["retry_chunks"] == []
    assert res["event_type_counts"] == {"world_build": 2}

    rows = [json.loads(ln) for ln in (work_dir / "train_gemma4.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(rows) == 2
    assert rows[0]["meta"]["teacher_model"] == "local/gemma-4-12b-unified"
    assert rows[0]["meta"]["event_type"] == "world_build"
    assert rows[0]["meta"]["event_category"] == "world"
    assert rows[0]["meta"]["ui_mode"] == "build_mode"
    assert rows[0]["meta"]["needs_thought"] is True
    assert rows[0]["assistant"].startswith("<|channel>thought\nFoundation snapped green; placing it now.\n<channel|>")


def test_distill_local_manual_collect_and_separate_dpapi_keys(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """auto_collect=False stages local batch as ready_to_collect until collect_batch runs; keys stay separate & DPAPI-protected."""
    from echosight.config import DPAPI_PREFIX, ConfigStore, HubSettings

    # 1. Separate DPAPI key storage check (never plaintext on disk)
    cfg_path = tmp_path / "echosight_config.json"
    store = ConfigStore(path=cfg_path)
    s = HubSettings(
        store_api_key_in_config=True,
        gemini_api_key="cloud-gemini-secret-xyz",
        distill_local_api_key="local-distill-token-abc",
        distill_backend_mode="local",
        distill_local_auto_collect=False,
    )
    store.save(s)
    raw_disk = cfg_path.read_text(encoding="utf-8")
    assert "cloud-gemini-secret-xyz" not in raw_disk
    assert "local-distill-token-abc" not in raw_disk
    disk_json = json.loads(raw_disk)
    assert disk_json["gemini_api_key"].startswith(DPAPI_PREFIX)
    assert disk_json["distill_local_api_key"].startswith(DPAPI_PREFIX)
    loaded = store.load()
    assert loaded.gemini_api_key == "cloud-gemini-secret-xyz"
    assert loaded.distill_local_api_key == "local-distill-token-abc"
    assert loaded.distill_backend_mode == "local"
    assert loaded.distill_local_auto_collect is False

    # 2. Local batch with auto_collect=False -> ready_to_collect -> manual collect_batch exports rows
    session_dir = _make_session(tmp_path / "raw", num_windows=20, click_indices={5})
    _write_real_jpegs(session_dir, 21)
    work_dir = tmp_path / "work_manual"
    monkeypatch.setattr(ep, "mux_chunk_mp4", lambda **kw: kw["out_mp4"].write_bytes(b"fake"))
    manifest = ep.prepare_session(session_dir, work_dir, max_targets=1, ffmpeg_bin="ffmpeg")
    c0 = manifest["chunks"][0]
    w0 = c0["targets"][0]["window_idx"]

    def _fake_post(url: str, payload: dict[str, object], *, api_key: str | None = None, timeout_s: float = 180.0) -> dict[str, object]:
        del url, payload, api_key, timeout_s
        body = {
            "chunk_id": c0["chunk_id"],
            "annotations": [
                {
                    "window_idx": w0,
                    "ui_mode": "gameplay",
                    "event_type": "world_interact",
                    "audio_cue": False,
                    "needs_thought": True,
                    "thought": "Interacting with crate ahead.",
                }
            ],
        }
        return {"choices": [{"message": {"content": json.dumps(body)}}]}

    res_stage = ep.distill_local(work_dir, auto_collect=False, max_idle_ratio=1.0, http_post=_fake_post)
    assert res_stage["status"] == "ready_to_collect"
    assert res_stage["rows_exported"] == 0
    assert not (work_dir / "train_gemma4.jsonl").exists()

    res_col = ep.collect_batch(work_dir, poll=False, cleanup=False, max_idle_ratio=1.0)
    assert res_col["status"] == "succeeded"
    assert res_col["rows_exported"] == 1
    assert (work_dir / "train_gemma4.jsonl").exists()


def test_f01_local_mode_blocks_cloud_client_init_in_collect_and_submit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F-01: allow_cloud=False and distill_local(auto_collect=True) never initialize Gemini client."""
    session_dir = _make_session(tmp_path / "raw", num_windows=20, click_indices={5})
    _write_real_jpegs(session_dir, 21)
    work_dir = tmp_path / "work_hybrid_local"
    monkeypatch.setattr(ep, "mux_chunk_mp4", lambda **kw: kw["out_mp4"].write_bytes(b"fake"))
    manifest = ep.prepare_session(session_dir, work_dir, max_targets=1, ffmpeg_bin="ffmpeg")
    c0 = manifest["chunks"][0]
    w0 = c0["targets"][0]["window_idx"]

    # Seed an uncollected remote Gemini job in batch_state.json
    (work_dir / "batch_state.json").write_text(
        json.dumps(
            {
                "session_fingerprint": manifest["session_fingerprint"],
                "job_name": "batches/remote-pending-1",
                "last_state": "JOB_STATE_PENDING",
                "submitted_chunks": [c0["chunk_id"]],
                "jobs": [
                    {
                        "job_name": "batches/remote-pending-1",
                        "chunk_ids": [c0["chunk_id"]],
                        "state": "JOB_STATE_PENDING",
                        "collected": False,
                        "created_utc": "2026-12-20T00:00:00+00:00",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    def _boom_client(*args: object, **kwargs: object) -> None:
        raise AssertionError(f"Gemini client must NEVER be initialized in Local mode! ({args}, {kwargs})")

    monkeypatch.setattr(ep, "_make_genai_client", _boom_client)

    with pytest.raises(RuntimeError, match="allow_cloud=False"):
        ep.submit_batch(work_dir, allow_cloud=False)

    def _fake_post(url: str, payload: dict[str, object], *, api_key: str | None = None, timeout_s: float = 180.0) -> dict[str, object]:
        del url, payload, api_key, timeout_s
        body = {
            "chunk_id": c0["chunk_id"],
            "annotations": [
                {
                    "window_idx": w0,
                    "ui_mode": "gameplay",
                    "event_type": "world_interact",
                    "audio_cue": False,
                    "needs_thought": True,
                    "thought": "Opening the crate right ahead.",
                }
            ],
        }
        return {"choices": [{"message": {"content": json.dumps(body)}}]}

    res = ep.distill_local(work_dir, auto_collect=True, max_idle_ratio=1.0, http_post=_fake_post)
    assert res["status"] == "succeeded"
    assert res["rows_exported"] == 1

    # Also verify terminal remote job is not re-polled even when allow_cloud=True
    state = json.loads((work_dir / "batch_state.json").read_text(encoding="utf-8"))
    state["jobs"][0]["state"] = "JOB_STATE_SUCCEEDED"
    state["jobs"][0]["collected"] = True
    (work_dir / "batch_state.json").write_text(json.dumps(state), encoding="utf-8")
    res_terminal = ep.collect_batch(work_dir, allow_cloud=True, poll=False, cleanup=False, max_idle_ratio=1.0)
    assert res_terminal["status"] == "succeeded"


def test_f02_local_url_validation_ipv6_redaction_and_error_sanitization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F-02: Block insecure remote HTTP with key, bracket IPv6 URLs, and redact secrets from errors/artifacts."""
    from echosight.config import redact_url

    assert redact_url("http://user:pw@127.0.0.1:8080/v1?token=SUPERSECRET#frag") == "http://127.0.0.1:8080/v1"
    assert redact_url("http://user:pw@[::1]:8080/v1?token=SECRET") == "http://[::1]:8080/v1"
    assert redact_url("user:pw@host/v1") == "<invalid-url>"

    session_dir = _make_session(tmp_path / "raw", num_windows=12, click_indices={4})
    _write_real_jpegs(session_dir, 13)
    work_dir = tmp_path / "work_sec"
    monkeypatch.setattr(ep, "mux_chunk_mp4", lambda **kw: kw["out_mp4"].write_bytes(b"fake"))
    ep.prepare_session(session_dir, work_dir, max_targets=1, ffmpeg_bin="ffmpeg")

    # Insecure non-loopback http:// with API key must be blocked in both distill_local and _default_local_post
    with pytest.raises(RuntimeError, match="insecure remote http"):
        ep.distill_local(
            work_dir,
            base_url="http://remote.example.com:8080/v1",
            api_key="tok-secret-1234",
            auto_collect=False,
        )
    with pytest.raises(RuntimeError, match="insecure remote http"):
        ep._default_local_post(
            "http://remote.example.com:8080/v1/chat/completions",
            {},
            api_key="tok-secret-1234",
        )

    # Error messages and progress logs must redact Bearer tokens, keys, and query-bearing URLs
    emitted: list[str] = []

    def _failing_post(url: str, payload: dict[str, object], *, api_key: str | None = None, timeout_s: float = 180.0) -> dict[str, object]:
        del url, payload, api_key, timeout_s
        raise RuntimeError(
            "POST http://user:pw@[::1]:8080/v1/chat/completions?api_key=MYSECRETKEY "
            "failed with Bearer MYBEARERTOK"
        )

    res = ep.distill_local(
        work_dir,
        base_url="http://user:pw@[::1]:8080/v1?token=URLSECRET",
        model="org/gemma-4-12b",
        api_key="MYSECRETKEY",
        auto_collect=False,
        on_progress=emitted.append,
        http_post=_failing_post,
    )
    assert res["status"] == "failed"
    joined_logs = "\n".join(emitted)
    for forbidden in ("user:pw", "MYSECRETKEY", "MYBEARERTOK", "URLSECRET"):
        assert forbidden not in joined_logs
    state = json.loads((work_dir / "batch_state.json").read_text(encoding="utf-8"))
    assert state["jobs"][-1]["base_url"] == "http://[::1]:8080/v1/chat/completions"
    assert state["jobs"][-1]["model"] == "local/org/gemma-4-12b"
    assert state["last_state"] == "JOB_STATE_FAILED"
    out_text = Path(res["output_file"]).read_text(encoding="utf-8")
    for forbidden in ("user:pw", "MYSECRETKEY", "MYBEARERTOK", "URLSECRET"):
        assert forbidden not in out_text


def test_f03_f05_f06_f08_f10_f12_local_safety_prompts_and_edge_cases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F-03/F-05/F-06/F-08/F-10/F-12: Slug safety check, no-audio prompt, max_tokens, causal summary, unique run_id."""
    session_dir = _make_session(tmp_path / "raw", num_windows=20, click_indices={5, 12})
    _write_real_jpegs(session_dir, 21)
    work_dir = tmp_path / "work_edges"
    monkeypatch.setattr(ep, "mux_chunk_mp4", lambda **kw: kw["out_mp4"].write_bytes(b"fake"))
    manifest = ep.prepare_session(session_dir, work_dir, max_targets=2, ffmpeg_bin="ffmpeg")
    c0 = manifest["chunks"][0]

    # F-03: Tampered game_slug must still be blocked by distill_local
    tampered = json.loads((work_dir / "chunks_manifest.json").read_text(encoding="utf-8"))
    tampered["game"] = "safe_game"
    tampered["game_slug"] = "helldivers2"
    tampered["chunks"][0]["game"] = "safe_game"
    tampered["chunks"][0]["game_slug"] = "helldivers2"
    tampered_path = tmp_path / "work_tampered"
    tampered_path.mkdir()
    (tampered_path / "chunks_manifest.json").write_text(json.dumps(tampered), encoding="utf-8")
    def _never_post(*args: object, **kwargs: object) -> dict[str, object]:
        raise AssertionError(f"http_post must not be called when blocked ({args}, {kwargs})")

    with pytest.raises(RuntimeError, match="Safety Guard blocked cloud upload"):
        ep.distill_local(tampered_path, auto_collect=False, http_post=_never_post)

    # F-12: max_chunks <= 0 raises ValueError
    with pytest.raises(ValueError, match="positive integer"):
        ep.distill_local(work_dir, max_chunks=0, auto_collect=False)

    # F-05: Local prompt explicitly forbids hallucinated audio cues and supports text-only mode
    sys_no_audio = ep.build_teacher_system_instruction("Palworld", "building", has_audio=False, has_images=True)
    assert "NO audio track is attached" in sys_no_audio
    assert "audio_cue: false" in sys_no_audio
    sys_text_only = ep.build_teacher_system_instruction("Palworld", "building", has_audio=False, has_images=False)
    assert "text-only, NO audio or images attached" in sys_text_only

    # F-10: Event summary filter must NOT include future windows past max(target_windows)
    sample_summary = "[00:00.2] w2: press:W\n[00:01.0] w5: press:E\n[00:02.0] w10: press:LMB\n[00:04.0] w20: press:R"
    filtered = ep._filter_event_summary_for_targets(sample_summary, [5])
    assert "w2:" in filtered
    assert "w5:" in filtered
    assert "w10:" not in filtered
    assert "w20:" not in filtered

    # F-06: Local payload includes max_tokens & uses no-audio instruction
    ticks = {t.window_idx: t for t in ep.load_ticks(session_dir)}
    payload = ep._build_local_chat_payload(
        chunk_info=c0,
        manifest=manifest,
        targets=c0["targets"],
        model="gemma-4-12b-unified",
        session_dir=session_dir,
        tick_by_window=ticks,
        include_images=True,
    )
    assert payload["max_tokens"] >= 512
    assert "NO audio track is attached" in payload["messages"][0]["content"]

    # F-08 + F-12: Two runs in same second yield unique job_name/output_file and dedup window_idx
    w0 = c0["targets"][0]["window_idx"]

    def _dup_post(url: str, p: dict[str, object], *, api_key: str | None = None, timeout_s: float = 180.0) -> dict[str, object]:
        del url, p, api_key, timeout_s
        body = {
            "chunk_id": c0["chunk_id"],
            "annotations": [
                {
                    "window_idx": w0,
                    "ui_mode": "gameplay",
                    "event_type": "world_interact",
                    "audio_cue": False,
                    "needs_thought": True,
                    "thought": "First pass.",
                },
                {
                    "window_idx": w0,
                    "ui_mode": "gameplay",
                    "event_type": "world_loot",
                    "audio_cue": False,
                    "needs_thought": True,
                    "thought": "Second pass wins.",
                },
            ],
        }
        return {"choices": [{"message": {"content": json.dumps(body)}}]}

    r1 = ep.distill_local(work_dir, batch_size=2, auto_collect=False, http_post=_dup_post)
    r2 = ep.distill_local(work_dir, batch_size=2, auto_collect=False, http_post=_dup_post)
    assert r1["output_file"] != r2["output_file"]
    lines = [json.loads(ln) for ln in Path(r2["output_file"]).read_text(encoding="utf-8").splitlines() if ln.strip()]
    anns = json.loads(lines[0]["response"]["candidates"][0]["content"]["parts"][0]["text"])["annotations"]
    assert len(anns) == 1
    assert anns[0]["event_type"] == "world_loot"


def test_f04_distill_tab_badge_state_machine() -> None:
    """F-04: compute_batch_badge_state never shows green READY on failed local jobs and flags partial/failed runs."""
    from echosight.hub.tabs.distill_tab import compute_batch_badge_state

    assert compute_batch_badge_state(None)[0] == "Batch: Idle"

    failed_local = {
        "last_state": "JOB_STATE_FAILED",
        "jobs": [{"backend": "local", "state": "JOB_STATE_FAILED", "collected": False}],
    }
    lbl, fg, _ = compute_batch_badge_state(failed_local, exported_rows=0)
    assert "FAILED" in lbl
    assert fg == "#4c1515"

    ready_local = {
        "last_state": "JOB_STATE_SUCCEEDED",
        "jobs": [{"backend": "local", "state": "JOB_STATE_SUCCEEDED", "collected": False}],
    }
    assert compute_batch_badge_state(ready_local)[0] == "LOCAL DONE — READY TO COLLECT"

    failed_cloud_with_old_rows = {
        "last_state": "JOB_STATE_FAILED",
        "jobs": [
            {"backend": "local", "state": "JOB_STATE_SUCCEEDED", "collected": True},
            {"job_name": "batches/x", "state": "JOB_STATE_FAILED", "collected": True},
        ],
    }
    assert "JOB_STATE_FAILED" in compute_batch_badge_state(failed_cloud_with_old_rows, exported_rows=10)[0]

    partial_ok = {
        "last_state": "JOB_STATE_SUCCEEDED",
        "jobs": [{"backend": "local", "state": "JOB_STATE_SUCCEEDED", "collected": True}],
    }
    assert "PARTIAL — 10 ROWS (2 RETRY)" == compute_batch_badge_state(partial_ok, exported_rows=10, retry_count=2)[0]
    assert "BATCH DONE — 10 ROWS COLLECTED" == compute_batch_badge_state(partial_ok, exported_rows=10, retry_count=0)[0]


def test_f07_config_store_partial_dpapi_failure_preserves_blobs_and_env_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F-07/F-14: Failed save does not drop preserved blobs; legacy warning matches opt-in flag; cloud ignores local env."""
    import echosight.config as cfg_mod

    cfg_path = tmp_path / "echosight_config.json"
    cfg_path.write_text(
        json.dumps(
            {
                "store_api_key_in_config": False,
                "api_key": "legacy-plain",
            }
        ),
        encoding="utf-8",
    )
    store = cfg_mod.ConfigStore(path=cfg_path)
    _ = store.load()
    assert store.last_load_warning is not None
    assert "will clear it from disk" in store.last_load_warning

    # Simulate two unreadable DPAPI blobs where replacing field 2 fails DPAPI encryption
    store._preserved_encrypted = {"api_key": "dpapi:blob1", "gemini_api_key": "dpapi:blob2"}

    def _flaky_protect(plain: str) -> str:
        if plain == "new-gem":
            raise RuntimeError("DPAPI boom")
        return f"dpapi:enc:{plain}"

    monkeypatch.setattr(cfg_mod, "protect_secret", _flaky_protect)
    s = cfg_mod.HubSettings(store_api_key_in_config=True, api_key="new-api", gemini_api_key="new-gem")
    with pytest.raises(RuntimeError, match="DPAPI boom"):
        store.save(s)
    assert store._preserved_encrypted == {"api_key": "dpapi:blob1", "gemini_api_key": "dpapi:blob2"}

    # Cloud provider must ignore ECHOSIGHT_LOCAL_API_KEY even if set as api_key_env_var
    monkeypatch.setenv("ECHOSIGHT_LOCAL_API_KEY", "local-only-secret")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    cloud = cfg_mod.HubSettings(
        provider_mode="openai_compatible",
        api_key="",
        api_key_env_var="ECHOSIGHT_LOCAL_API_KEY",
    )
    _url, _model, resolved_key = cloud.resolve_active_endpoint()
    assert resolved_key == ""


def test_f06_response_schema_omits_minlength_while_pydantic_rejects_blank() -> None:
    """F-06: RESPONSE_JSON_SCHEMA omits minLength for GBNF compat while Pydantic still rejects blank fields."""
    from pydantic import ValidationError

    from echosight.distillation import (
        RESPONSE_JSON_SCHEMA,
        TargetAnnotation,
        format_gemma4_thought_assistant,
    )

    assert "minLength" not in json.dumps(RESPONSE_JSON_SCHEMA)
    with pytest.raises(ValidationError):
        TargetAnnotation(
            window_idx=1,
            ui_mode="gameplay",
            event_type="combat_aim",
            audio_cue=False,
            needs_thought=True,
            thought="   ",
        )
    # Empty thought is valid for L0 reflex (needs_thought=False) and T4 lockout
    reflex = TargetAnnotation(
        window_idx=2,
        ui_mode="gameplay",
        event_type="movement_std",
        threat_level="T0",
        audio_cue=False,
        needs_thought=False,
        thought="",
    )
    assert reflex.thought == ""
    assert (
        format_gemma4_thought_assistant(reflex.thought, "<|action_start|> 0 0 0 ; W ; W ; W ; W ; W ; W <|action_end|>")
        == "<|channel>thought\n<channel|><|action_start|> 0 0 0 ; W ; W ; W ; W ; W ; W <|action_end|>"
    )
    t4 = TargetAnnotation(
        window_idx=3,
        ui_mode="gameplay",
        event_type="state_hazard",
        threat_level="T4",
        audio_cue=False,
        needs_thought=True,
        thought="",
    )
    assert t4.needs_thought is False


def test_clear_distill_work_dir_and_narration_interlock(tmp_path: Path) -> None:
    from echosight.distillation import check_mic_narration_interlock, clear_distill_work_dir

    # Build a synthetic session with recorded PTT narration
    sdir = tmp_path / "raw_session"
    sdir.mkdir()
    (sdir / "mic_thinkaloud.wav").write_bytes(b"RIFFfake")
    (sdir / "mic_ptt_events.jsonl").write_text('{"utterance_id":1,"t_start":1.0,"t_end":2.0}\n', encoding="utf-8")

    # 1. Hard block when switch ON but manifest built WITHOUT narration
    act, msg = check_mic_narration_interlock(
        {"session_dir": str(sdir), "include_mic_narration": False, "mic_transcript_count": 0},
        include_mic_enabled=True,
    )
    assert act == "block" and "WITHOUT transcripts" in msg

    # 2. Confirm when switch ON, manifest True, but 0 transcripts on a narrated session
    act2, _ = check_mic_narration_interlock(
        {"session_dir": str(sdir), "include_mic_narration": True, "mic_transcript_count": 0},
        include_mic_enabled=True,
    )
    assert act2 == "confirm"

    # 3. Confirm when switch OFF on a narrated session
    act3, _ = check_mic_narration_interlock(
        {"session_dir": str(sdir), "include_mic_narration": False, "mic_transcript_count": 0},
        include_mic_enabled=False,
    )
    assert act3 == "confirm"

    # 4. OK when switch ON and transcripts are present
    act4, _ = check_mic_narration_interlock(
        {"session_dir": str(sdir), "include_mic_narration": True, "mic_transcript_count": 46},
        include_mic_enabled=True,
    )
    assert act4 == "ok"

    # 5. Clear work dir removes distill artifacts, backs up train_gemma4.jsonl, preserves unrelated files
    wdir = tmp_path / "work"
    (wdir / "chunks").mkdir(parents=True)
    (wdir / "frames_720p").mkdir(parents=True)
    (wdir / "chunks" / "chunk_000.mp4").write_bytes(b"mp4data")
    (wdir / "frames_720p" / "000000.jpg").write_bytes(b"jpgdata")
    (wdir / "chunks_manifest.json").write_text("{}", encoding="utf-8")
    (wdir / "batch_requests.jsonl").write_text("{}", encoding="utf-8")
    (wdir / "batch_state.json").write_text("{}", encoding="utf-8")
    (wdir / "batch_output_abc.jsonl").write_text("{}", encoding="utf-8")
    (wdir / "retry_chunks.txt").write_text("chunk_000\n", encoding="utf-8")
    (wdir / "train_gemma4.jsonl").write_text('{"row":1}\n', encoding="utf-8")
    (wdir / "notes.txt").write_text("keep me", encoding="utf-8")

    res = clear_distill_work_dir(wdir, backup_train_jsonl=True)
    assert res["removed_files"] == 7
    assert len(res["backups"]) == 1
    assert (wdir / res["backups"][0]).read_text(encoding="utf-8") == '{"row":1}\n'
    assert not (wdir / "chunks").exists()
    assert not (wdir / "frames_720p").exists()
    assert not (wdir / "batch_state.json").exists()
    assert (wdir / "notes.txt").read_text(encoding="utf-8") == "keep me"


def test_f08_default_local_post_cancels_midflight(monkeypatch: pytest.MonkeyPatch) -> None:
    """F-08: Setting cancel_event closes the active httpx.Client and raises InterruptedError."""
    import threading

    import httpx

    from echosight.distillation import _default_local_post

    cancel_event = threading.Event()
    closed = threading.Event()
    entered_post = threading.Event()

    class _BlockingClient:
        def __init__(self, **_kwargs: object) -> None:
            pass

        def __enter__(self) -> _BlockingClient:
            return self

        def __exit__(self, *_args: object) -> None:
            self.close()

        def close(self) -> None:
            closed.set()

        def post(self, *_args: object, **_kwargs: object) -> object:
            entered_post.set()
            assert closed.wait(timeout=2.0), "client.close() was not called on cancel"
            raise httpx.ReadError("connection closed by cancel")

    monkeypatch.setattr(httpx, "Client", _BlockingClient)

    def _trigger_cancel() -> None:
        if entered_post.wait(timeout=2.0):
            cancel_event.set()

    t = threading.Thread(target=_trigger_cancel, daemon=True)
    t.start()
    try:
        with pytest.raises(InterruptedError, match="cancelled"):
            _default_local_post(
                "http://127.0.0.1:8080/v1/chat/completions",
                {"model": "test"},
                cancel_event=cancel_event,
            )
    finally:
        t.join(timeout=2.0)
    assert closed.is_set()


def test_f13_format_session_cleans_orphan_history_only_jpeg_on_rejected_target(tmp_path: Path) -> None:
    """F-13: Stale history-only JPEG is removed if its annotated target is rejected for action_token mismatch."""
    import cv2
    import numpy as np

    from echosight.format_dataset import format_session

    sdir = tmp_path / "raw_session"
    frames_dir = sdir / "frames"
    frames_dir.mkdir(parents=True)
    img = np.zeros((90, 160, 3), dtype=np.uint8)
    for idx in range(3):
        cv2.imwrite(str(frames_dir / f"{idx:06d}.jpg"), img)

    (sdir / "session_meta.json").write_text(
        json.dumps({"game": "TestGame", "tag": "gameplay", "audio_sample_rate": 16000}),
        encoding="utf-8",
    )
    # Window 0 = normal, Window 1 = stale DXGI (same dxgi_frame_ts as 0, history-only), Window 2 = annotated target
    rows = [
        {"window_idx": 0, "dxgi_frame_ts": 100.0, "frame_rel": "frames/000000.jpg", "action_token": "A0"},
        {"window_idx": 1, "dxgi_frame_ts": 100.0, "frame_rel": "frames/000001.jpg", "action_token": "A1"},
        {"window_idx": 2, "dxgi_frame_ts": 101.0, "frame_rel": "frames/000002.jpg", "action_token": "A2_ACTUAL"},
    ]
    (sdir / "ticks.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    out_root = tmp_path / "formatted"
    annotations = {
        2: {
            "thought": "Test thought.",
            "ui_mode": "gameplay",
            "event_type": "combat_aim",
            "event_category": "combat",
            "audio_cue": False,
            "needs_thought": True,
            "teacher_model": "local/test",
            "chunk_id": "chunk_000",
            "expected_action_token": "A2_DIFFERENT",
        }
    }
    recs = format_session(
        session_dir=sdir,
        out_root=out_root,
        target_width=160,
        target_height=90,
        skip_stale_dxgi=True,
        annotations_by_window=annotations,
        distill_only=False,
    )
    assert [r["window_idx"] for r in recs] == [0, 2]
    assert recs[1]["has_thought"] is False
    out_frames = (out_root / recs[0]["image"]).parent
    assert (out_frames / "000000.jpg").exists()
    assert not (out_frames / "000001.jpg").exists()
    assert (out_frames / "000002.jpg").exists()


def test_validate_distill_work_dir_blocks_raw_and_frames(tmp_path: Path) -> None:
    from echosight.distillation import validate_distill_work_dir

    raw_root = tmp_path / "raw"
    session = raw_root / "Palworld" / "freeplay_01"
    frames = session / "frames"
    frames.mkdir(parents=True)
    (session / "meta.json").write_text("{}", encoding="utf-8")

    ok_frames, msg_frames = validate_distill_work_dir(frames, raw_data_root=raw_root, session_dir=session)
    assert not ok_frames and "frames" in msg_frames.lower()

    ok_sess, _ = validate_distill_work_dir(session)
    assert not ok_sess

    ok_nested, _ = validate_distill_work_dir(raw_root / "other" / "work", raw_data_root=raw_root)
    assert not ok_nested

    ok_good, _ = validate_distill_work_dir(
        tmp_path / "formatted" / "distill" / "freeplay_01",
        raw_data_root=raw_root,
        session_dir=session,
    )
    assert ok_good


def test_mux_chunk_mp4_preserves_stereo_for_stereo_wav_and_mono_for_mono_wav(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured_cmds: list[list[str]] = []

    class _FakeProc:
        returncode = 0

        def communicate(self, timeout: float | None = None) -> tuple[str, str]:
            out_path = Path(captured_cmds[-1][-1])
            out_path.write_bytes(b"mp4")
            return "", ""

    def _fake_popen(cmd: list[str], **kwargs: object) -> _FakeProc:
        captured_cmds.append(list(cmd))
        return _FakeProc()

    monkeypatch.setattr(ep.subprocess, "Popen", _fake_popen)

    for channels, exp_ac, exp_br in ((2, "2", "96k"), (1, "1", "64k")):
        sdir = _make_session(tmp_path / f"ch_{channels}", num_windows=4, with_audio=False)
        _write_real_jpegs(sdir, 5)
        wav_path = sdir / "audio_stereo.wav"
        with wave.open(str(wav_path), "wb") as wf:
            wf.setnchannels(channels)
            wf.setsampwidth(2)
            wf.setframerate(48000)
            wf.writeframes(np.zeros(4 * 9600 * channels, dtype=np.int16).tobytes())
        ticks = ep.load_ticks(sdir)
        patched = [
            ep.TickRecord(
                **{
                    **t.__dict__,
                    "audio_sample_start": t.window_idx * 9600,
                    "audio_sample_end": (t.window_idx + 1) * 9600,
                }
            )
            for t in ticks
        ]
        ep.mux_chunk_mp4(
            ffmpeg_bin="ffmpeg",
            session_dir=sdir,
            chunk=patched,
            video_hz=5,
            audio_path=wav_path,
            audio_sample_rate=48000,
            out_mp4=tmp_path / f"out_{channels}.mp4",
        )
        cmd = captured_cmds[-1]
        assert cmd[cmd.index("-ac") + 1] == exp_ac
        assert cmd[cmd.index("-b:a") + 1] == exp_br


def test_stereo_level_tags_game_profile_and_prompt_routing(tmp_path: Path) -> None:
    sdir = _make_session(tmp_path / "stereo_tags", num_windows=4, with_audio=False)
    wav_path = sdir / "audio_stereo.wav"
    sr = 48000
    n_win = 9600
    buf = np.zeros((4 * n_win, 2), dtype=np.int16)
    # w0: silence, w1: hard left (~-20 dBFS), w2: equal center, w3: hard right
    buf[n_win : 2 * n_win, 0] = 3276
    buf[2 * n_win : 3 * n_win, :] = 3276
    buf[3 * n_win : 4 * n_win, 1] = 3276
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(buf.tobytes())

    ticks = [
        ep.TickRecord(
            **{
                **t.__dict__,
                "audio_sample_start": t.window_idx * n_win,
                "audio_sample_end": (t.window_idx + 1) * n_win,
            }
        )
        for t in ep.load_ticks(sdir)
    ]
    levels, notable = ep.compute_chunk_audio_level_tags(ticks, sdir, audio_path=wav_path)
    assert levels[0] == "L0/R0"
    assert levels[1].startswith("L6/R0 +") and levels[1].endswith("dB")
    assert levels[2] == "L6/R6"
    assert levels[3] == "L0/R6"
    assert any("w1: audio:L6/R0 +" in line for line in notable)
    assert any("w3: audio:L0/R6" in line for line in notable)

    sys_portal = ep.build_teacher_system_instruction("Portal 2", "freeplay")
    assert "<game_name>Portal 2</game_name>" in sys_portal
    assert "LMB fire blue portal" in sys_portal
    assert "Single-player offline only" not in sys_portal  # notes excluded
    assert "audio=L<0-9>/R<0-9>" in sys_portal

    chunk_info = {
        "chunk_id": "chunk_000",
        "game": "Portal 2",
        "tag": "freeplay",
        "video_hz": 5,
        "duration_s": 0.8,
        "num_windows": 4,
        "window_start": 0,
        "window_end": 3,
        "stale_count": 0,
        "event_summary": "(none)",
        "stereo_audio_events": notable,
        "targets": [
            {"window_idx": 1, "local_t": 0.2, "local_ts": "00:00.2", "is_idle": False, "audio_level": levels[1]}
        ],
    }
    manifest = {"game": "Portal 2", "tag": "freeplay", "video_hz": 5}
    cloud_prompt = ep.build_chunk_prompt(chunk_info, manifest)
    assert "| audio=L6/R0 +" in cloud_prompt
    assert "Stereo audio peaks/onsets" in cloud_prompt

    local_payload = ep._build_local_chat_payload(
        chunk_info=chunk_info,
        manifest=manifest,
        targets=chunk_info["targets"],
        model="gemma-4-12b-unified",
        session_dir=sdir,
        tick_by_window={},
        include_images=False,
    )
    local_user = " ".join(p.get("text", "") for p in local_payload["messages"][1]["content"])
    assert "audio=L6/R0" not in local_user
    assert "Stereo audio peaks/onsets" not in local_user


def test_collect_sets_enable_thinking_from_needs_thought_and_thought_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from echosight.format_dataset import _extract_thought_text

    assert _extract_thought_text("<|channel>thought\nhello\n<channel|><|action_start|> 0 0 0 <|action_end|>") == "hello"
    assert _extract_thought_text("<|channel>thought\n<channel|><|action_start|> 0 0 0 <|action_end|>") == ""

    sdir = _make_session(tmp_path / "sess", num_windows=6, tag="freeplay")
    work_dir = tmp_path / "work"
    monkeypatch.setattr(ep, "mux_chunk_mp4", lambda **kw: kw["out_mp4"].write_bytes(b"mp4"))
    manifest = ep.prepare_session(sdir, work_dir, max_targets=3, ffmpeg_bin="ffmpeg")
    targets = manifest["chunks"][0]["targets"]
    assert len(targets) == 3
    # Inject a narration overlapping only the second target
    t_mid = targets[1]
    manifest["chunks"][0]["mic_narration"] = [
        {
            "utterance_id": 1,
            "t_start": t_mid["local_t"],
            "t_end": t_mid["local_t"] + 0.2,
            "session_t_start": t_mid["t_start"],
            "session_t_end": t_mid["t_end"],
            "text": "shooting a portal now",
        }
    ]
    (work_dir / "chunks_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    # Simulate collected job output: target[0] routine (nt=False), target[1] decision (nt=True), target[2] T4 (nt forced False)
    ann_payload = {
        "chunk_id": "chunk_000",
        "annotations": [
            {"window_idx": targets[0]["window_idx"], "ui_mode": "gameplay", "event_type": "movement_std", "threat_level": "T0", "audio_cue": False, "needs_thought": False, "thought": ""},
            {"window_idx": targets[1]["window_idx"], "ui_mode": "gameplay", "event_type": "puzzle_solve", "threat_level": "T0", "audio_cue": False, "needs_thought": True, "thought": "Aiming at the white panel."},
            {"window_idx": targets[2]["window_idx"], "ui_mode": "gameplay", "event_type": "state_hazard", "threat_level": "T4", "audio_cue": False, "needs_thought": True, "thought": "Taking damage!"},
        ],
    }
    out_file = work_dir / "batch_output_job1.jsonl"
    out_file.write_text(
        json.dumps(
            {
                "key": "chunk_000",
                "response": {"candidates": [{"content": {"parts": [{"text": json.dumps(ann_payload)}]}}]},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    state = {
        "session_fingerprint": manifest["session_fingerprint"],
        "submitted_chunks": ["chunk_000"],
        "jobs": [
            {
                "job_name": "batches/job1",
                "model": "gemini-3.8-flash",
                "chunk_ids": ["chunk_000"],
                "state": "JOB_STATE_SUCCEEDED",
                "collected": True,
                "output_file": out_file.name,
            }
        ],
    }
    (work_dir / "batch_state.json").write_text(json.dumps(state), encoding="utf-8")

    ep.collect_batch(work_dir, poll=False, downscale_720p=False, client=SimpleNamespace())
    rows = [
        json.loads(line)
        for line in (work_dir / "train_gemma4.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    by_w = {r["meta"]["window_idx"]: r["meta"] for r in rows}
    assert by_w[targets[0]["window_idx"]]["needs_thought"] is False
    assert by_w[targets[0]["window_idx"]]["enable_thinking"] is False
    assert by_w[targets[0]["window_idx"]]["thought_source"] == "teacher_only"
    assert by_w[targets[1]["window_idx"]]["needs_thought"] is True
    assert by_w[targets[1]["window_idx"]]["enable_thinking"] is True
    assert by_w[targets[1]["window_idx"]]["thought_source"] == "human_hinted"
    assert by_w[targets[2]["window_idx"]]["needs_thought"] is False
    assert by_w[targets[2]["window_idx"]]["enable_thinking"] is False
