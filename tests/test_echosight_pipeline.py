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
    move_session = _make_session(tmp_path / "move", num_windows=10, tag="exploration")
    move_res, move_reason = ep.determine_media_resolution(ep.load_ticks(move_session), tag="exploration")
    assert move_res == "MEDIA_RESOLUTION_LOW"
    assert move_reason == "plain_movement"

    click_session = _make_session(tmp_path / "click", num_windows=10, tag="exploration", click_indices={3})
    click_res, _ = ep.determine_media_resolution(ep.load_ticks(click_session), tag="exploration")
    assert click_res == "MEDIA_RESOLUTION_HIGH"

    ui_session = _make_session(tmp_path / "ui", num_windows=10, tag="exploration", ui_indices={2})
    ui_res, _ = ep.determine_media_resolution(ep.load_ticks(ui_session), tag="exploration")
    assert ui_res == "MEDIA_RESOLUTION_HIGH"


def test_prepare_skips_afk_chunks_and_is_resumable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # 900 windows = 1 chunk (3 min at 5 Hz); 1800 = 2 chunks
    # Chunk 0 active, Chunk 1 >95% idle AFK
    idle_chunk1 = set(range(900, 1790))
    session_dir = _make_session(
        tmp_path,
        num_windows=1800,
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
        num_windows=1800,
        click_indices={20, 40, 920, 940},
        idle_indices={5, 6, 7, 8, 9, 10},
    )
    work_dir = tmp_path / "work"

    def fake_mux(*, out_mp4: Path, **kwargs: object) -> None:
        out_mp4.parent.mkdir(parents=True, exist_ok=True)
        out_mp4.write_bytes(b"fake-mp4")

    monkeypatch.setattr(ep, "mux_chunk_mp4", fake_mux)
    manifest = ep.prepare_session(session_dir, work_dir, ffmpeg_bin="ffmpeg")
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
    assert part0["videoMetadata"]["fps"] == 1.0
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

    # 2. Collect: chunk_000 succeeds (2 active targets), chunk_001 fails validation
    c0_targets = [t for t in manifest["chunks"][0]["targets"] if not t["is_idle"]][:2]
    assert len(c0_targets) == 2
    c0_payload = {
        "chunk_id": "chunk_000",
        "annotations": [
            {
                "window_idx": c0_targets[0]["window_idx"],
                "ui_mode": "build_mode",
                "event_type": "place_structure",
                "thought": "Ghost snapped cleanly; wood count decreased before the next ghost banner flashed.",
            },
            {
                "window_idx": c0_targets[1]["window_idx"],
                "ui_mode": "gameplay",
                "event_type": "move",
                "thought": "Path ahead is clear, moving forward toward the workbench.",
            },
        ],
    }
    output_lines = [
        json.dumps(
            {
                "key": "chunk_000",
                "response": {
                    "candidates": [
                        {
                            "content": {
                                "parts": [
                                    {"thought": True, "text": "internal scratch"},
                                    {"text": json.dumps(c0_payload)},
                                ]
                            }
                        }
                    ]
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

    # Wait briefly between jobs so batch_output filenames differ
    res1 = ep.collect_batch(work_dir, poll=True, cleanup=False, client=fake_client)
    assert res1["rows_exported"] == 2
    assert res1["retry_chunks"] == ["chunk_001"]
    assert (work_dir / "retry_chunks.txt").read_text(encoding="utf-8").strip() == "chunk_001"

    rows = [json.loads(line) for line in (work_dir / "train_gemma4.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 2
    r0 = rows[0]
    assert r0["system"].startswith("<|think|>You are EchoSight, an autonomous Palworld agent")
    # Media before text: 4 images + 1 audio_slice + 1 text
    assert [item["type"] for item in r0["user"]] == ["image", "image", "image", "image", "audio_slice", "text"]
    assert r0["user"][-1]["text"] == "Tag: building."
    assert r0["user"][4]["sample_rate"] == 96000
    assert r0["assistant"].startswith("<thought>Ghost snapped cleanly;")
    # Verbatim ground-truth action token joined back
    ticks_by_idx = {t.window_idx: t for t in ep.load_ticks(session_dir)}
    assert r0["assistant"].endswith("\n" + ticks_by_idx[c0_targets[0]["window_idx"]].action_token)

    # 3. Retry chunk_001 only and verify merge preserves chunk_000 rows + cleanup deletes remote files
    ep.submit_batch(work_dir, only_retry=True, client=fake_client)
    c1_target = manifest["chunks"][1]["targets"][0]
    c1_payload = {
        "chunk_id": "chunk_001",
        "annotations": [
            {
                "window_idx": c1_target["window_idx"],
                "ui_mode": "gameplay",
                "event_type": "combat_attack",
                "thought": "Target entered crosshair range; clicking to attack.",
            }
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

    res2 = ep.collect_batch(work_dir, poll=True, cleanup=True, client=fake_client)
    assert res2["rows_exported"] == 3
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
            "event_type": "place_structure",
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
    assert by_idx[5]["target"].startswith("<thought>Ghost snapped green on foundation; clicking to place.</thought>\n")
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
                "event_type": "click",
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
    session_dir = _make_session(tmp_path, num_windows=1000, click_indices={10, 910})
    work_dir = tmp_path / "work_merge"
    monkeypatch.setattr(ep, "mux_chunk_mp4", lambda **kw: kw["out_mp4"].write_bytes(b"fake"))
    manifest = ep.prepare_session(session_dir, work_dir, ffmpeg_bin="ffmpeg")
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
        "annotations": [{"window_idx": t0["window_idx"], "ui_mode": "gameplay", "event_type": "click", "thought": "OLD"}],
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
        "annotations": [{"window_idx": t0["window_idx"], "ui_mode": "gameplay", "event_type": "click", "thought": "NEW"}],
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
    assert exported[0]["assistant"].startswith("<thought>NEW</thought>")


def test_distill_only_without_distill_dir_raises(tmp_path: Path) -> None:
    """P1 (M6): distill_only=True requires distill_dir in the Python API too."""
    from echosight.format_dataset import format_dataset

    session_dir = _make_session(tmp_path / "raw", num_windows=4)
    with pytest.raises(ValueError, match="distill_only=True requires distill_dir"):
        format_dataset(session_dir, tmp_path / "out", distill_dir=None, distill_only=True)
