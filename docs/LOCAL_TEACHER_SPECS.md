# EchoSight — Local Teacher &amp; Two-Pass Hopper Specification (`v0.6.1`)

Authoritative specification for the optional, Docker-hardened **Two-Pass Local Teacher Distillation Pipeline** (`local_teacher/` + `src/echosight/local_ingest.py`) that generates Gemma 4 SFT annotations (`train_gemma4_local.jsonl`) and Gemini graduation queues from offline single-player captures with **1 compute-GPU model swap per batch**.

---

## 1. Architecture &amp; Hardware Pinning

| Stage | Hardware | Model(s) | Settings / Notes | Role |
| :--- | :--- | :--- | :--- | :--- |
| **Ingest** | Host (`EchoSight.exe` Tab 3) | `ffmpeg` + Safety Guard | 30 s CFR `.mp4` + `.wav` + `.input.jsonl` + `.meta.json` (+ opt `.mic.wav` / `.mic_ptt.jsonl`) | Redacts alt-tabbed non-game windows; enforces single-player Safety Guard before writing to Hopper. |
| **Live Orchestrator** *(optional)* | Display GPU (RX 9070 16 GB) | `Gemma 4 12B` (`QAT Q4`) | `c=8192` (~6k auto-compact) · `q8_0` KV | Runs Hermes with [`local_teacher/soul.md`](../local_teacher/soul.md); dispatches Pass 1/2, enforces gates &amp; Cron stop windows. |
| **Pass 1a — Game Audio Team** *(parallel)* | CPU (64 GB RAM, Docker) | `CED` (`mispeech/ced-base` ONNX) + `CLAP2` (`laion/clap2-medium-audioxl-s1B`) + conditional `Qwen3-ASR 1.7B` &amp; `ForcedAligner-0.6B` | `--device cpu` · zero GPU contention | Emits clock-aligned AudioSet SFX probabilities, per-game zero-shot cues (`clap2_cues.json`), and word-timestamped NPC dialogue. |
| **Pass 1b — Think-Aloud Mic Worker** *(optional, isolated)* | CPU (Docker) | `Qwen3-ASR 1.7B` | Reads **only** `.mic.wav` + `.mic_ptt.jsonl` | Transcribes player Mouse5 (`X2`) commentary as teacher intent hints only (**never** exported to student training audio/inputs). |
| **Pass 1c — Vision Worker** | Compute GPU (R9700 32 GB) | `Muse Glimmer 1.5 (30B)` (`UD-Q4_K_XL` + BF16 `mmproj`) | `c=16384` · `q8_0` KV · 1 Hz overlapping 4-frame windows (`stride=3`) | Generates clock-aligned visual descriptions, HUD/UI states, OCR, and spatial cues; writes `receipts/pass1_done.json`. |
| **Pass 2 — Fusion &amp; Rubric** *(1 GPU swap)* | Compute GPU (R9700 32 GB) | `Qwen4-35B-A3B` (`UD-Q4_K_XL`) | `c=16384` · `q8_0` KV · `mtp+ngram` | Fuses Pass 1 visual + game audio + 30 Hz inputs (+ optional mic hints) into `prefix_action.jsonl`, `train_gemma4_local.jsonl`, `hero_clips.txt`, and capped `gemini_graduation.jsonl`. |

---

## 2. Hardened Docker Sandbox &amp; Mount Layout

`local_teacher/docker-compose.yml` mounts raw captures, config, scripts, and `soul.md` **read-only (`:ro`)** so no unattended worker can ever alter or delete recorded gameplay:

```text
<HOPPER_ROOT>/                            # Mounted in Docker as /workspace
├── soul.md                               # (:ro) Orchestrator rules
├── Dockerfile & docker-compose.yml       # Non-root CPU audio + API worker container
├── config/                               # (:ro)
│   ├── stations_manifest.json            # Batch size, 24h stop window, enabled stations
│   └── clap2_cues.json                   # Per-game zero-shot CLAP2 cue prompts
├── scripts/                              # (:ro)
│   ├── _common.py                        # Locking, heartbeats, StopClock, receipts
│   ├── audio_worker.py                   # Pass 1 CPU Game Audio Team (CED + CLAP2 + Qwen3-ASR)
│   ├── mic_narration_worker.py           # Optional isolated Pass 1 Think-Aloud Mic Worker
│   ├── run_pass1_vision.py               # Pass 1 Vision (Muse Glimmer 1.5 30B)
│   └── run_pass2_fusion.py               # Pass 2 Fusion + Graduation Rubric + Gemma 4 SFT export
├── queue/
│   ├── raw/station_XX/                   # (:ro) Ingested 30 s Hopper chunks
│   ├── pass1_audio/                      # (:rw) .audio.jsonl (game audio only)
│   ├── pass1_narration/                  # (:rw) Optional .narration.jsonl (teacher-only mic hints)
│   ├── pass1_visual/                     # (:rw) .visual.jsonl
│   └── pass2_final/                      # (:rw) prefix_action.jsonl, train_gemma4_local.jsonl,
│                                         #       hero_clips.txt, gemini_graduation.jsonl
└── receipts/                             # (:rw) active_batch.json, completed_clips.jsonl,
                                          #       pass1_done.json, pass2_done.json, errors.jsonl,
                                          #       .batch.lock, worker.<stage>.heartbeat
```

---

## 3. Data Schemas (Pass 1 &rarr; Pass 2)

### Pass 1 Audio (`pass1_audio/<clip>.audio.jsonl`)
```json
{"clip_id": "2026-12-18_palworld_01_c000", "t_start": 3.2, "t_end": 3.5, "src": ["ced", "clap2"], "sfx": "gunshot", "p": 0.91, "dialogue": null}
```

### Pass 1 Vision (`pass1_visual/<clip>.visual.jsonl`)
```json
{"clip_id": "2026-12-18_palworld_01_c000", "game": "palworld", "duration_s": 30.0, "t": 3.2, "visual": "crosshair on target; muzzle flash", "hud": "HP 851/851; Pal Sphere 51"}
```

### Pass 2 Minified Sequence (`pass2_final/prefix_action.jsonl`)
```json
{"clip": "2026-12-18_palworld_01_c000", "hero": false, "seq": [{"t": 3.2, "a": "combat_engage", "src": "v+a+i"}]}
```

### Pass 2 Gemma 4 SFT Export (`pass2_final/train_gemma4_local.jsonl`)
Compatible with both `format_dataset.py` (Control + Distill merge) and `format_dataset.py --stateful`:
- **Taxonomy:** 27 canonical `event_type` tags (`movement_*`, `combat_*`, `world_*`, `state_*`) + 10-mode `ui_mode` enum ([`docs/Teacher_systemprompt.md`](Teacher_systemprompt.md)).
- **Threat Level (`v0.6.x`):** Required `threat_level` (`T0`–`T4`, defaulting to `T?` on legacy rows) plus `audio_cue`, `needs_thought`, `teacher_model`, and `session_dir` provenance.
- **Assistant Target:** Native first-person Gemma 4 thought trace (`<|channel>thought\n...\n<channel|>`) paired with verbatim recorded `action_token` (never overwriting human ground-truth actions).

---

## 4. Gemini Graduation Rubric &amp; Operational Guardrails

- **Graduation Cap (`--max-graduation-ratio 0.20`):** Pass 2 routes only the top ~10–20% hardest, ambiguous, or hero clips to `gemini_graduation.jsonl` for optional cloud Gemini review; 80–90% stay 100% local.
- **Deterministic Gate &amp; Stage-Scoped Heartbeats:** Pass 2 refuses to run until `receipts/pass1_done.json` confirms Pass 1 completion; heartbeats are scoped per stage (`worker.<stage>.heartbeat`) so parallel workers never clobber sibling status.
- **Mode &amp; Key Isolation:** Local runs enforce `allow_cloud=False` and read `UNSLOTH_API_KEY` (or `ECHOSIGHT_LOCAL_API_KEY`) strictly from environment variables / DPAPI — never hardcoded.

See [`local_teacher/README.md`](../local_teacher/README.md) for deployment and Docker run commands.
