# EchoSight Local Distillation Pipeline (`local_teacher/`)

Local two-pass teacher distillation pipeline for EchoSight (single-player offline captures only), authored here and synced to `C:\EchoSight` (mounted into Hermes's Docker sandbox as `/workspace`).

## Hardware Pinning & Two-Pass Flow
1. **Live Orchestrator (always hot, RX 9070 16 GB):** `Gemma 4 12B` (`QAT Q4`, `c=8192` with `~6000` auto-compaction, `q8_0` KV) running Hermes with `soul.md`.
2. **Ingest (30s CFR Hopper Triplets):** `EchoSight.exe` Tab 3 (`Local Hopper`) slices offline single-player sessions into `30s` `.mp4` + `.wav` + `.input.jsonl` + `.meta.json` provenance sidecars in `queue/raw/<station>/`.
3. **Pass 1 — Audio Team (parallel, CPU 64 GB RAM, Docker or `.venv_audio`):**
   - `CED` (`mispeech/ced-base` ONNX) + `CLAP2` (`laion/clap2-medium-audioxl-s1B`) + conditional `Qwen3-ASR 1.7B` + `Qwen3-ForcedAligner-0.6B`.
   - Command: `python scripts/audio_worker.py --device cpu --station all`
4. **Pass 1 — Vision Worker (R9700 32 GB):**
   - `Muse Glimmer 1.5 (30B)` (`UD-Q4_K_XL` + BF16 `mmproj`, `c=16384`, `q8_0` KV) via Unsloth Studio OpenAI-compatible API using 1 Hz overlapping 4-frame sliding windows (`--window-frames 4`, default `--window-stride 3`).
   - Command: `python scripts/run_pass1_vision.py --model unsloth/Muse-Glimmer-1.5-30B-GGUF --station all --write-receipt`
   - Writes deterministic gate receipt `receipts/pass1_done.json`.
5. **One R9700 Model Swap:** Swap `unsloth/Muse-Glimmer-1.5-30B-GGUF` -> `unsloth/Qwen4-35B-A3B-GGUF` in Unsloth Studio.
6. **Pass 2 — Final Fusion Executor (R9700 32 GB):**
   - `Qwen4-35B-A3B` (`UD-Q4_K_XL`, `c=16384`, `q8_0` KV, `mtp+ngram`) fuses visual drafts + audio tracks + 30 Hz input logs into minified `prefix_action.jsonl` + `hero_clips.txt` + capped `gemini_graduation.jsonl` (`--max-graduation-ratio 0.20`) + `receipts/pass2_done.json`.
   - Command: `python scripts/run_pass2_fusion.py --model unsloth/Qwen4-35B-A3B-GGUF --station all --export-gemma4`
   - Optional flags: `--strict-tags` (constrain `a` to the 27 canonical tags from `docs/Teacher_systemprompt.md`), `--export-gemma4` (emit `train_gemma4_local.jsonl` with 10-mode `ui_mode`, first-person `thought`, and segment-aware `audio_slice`), `--max-graduation-ratio 0.20`.

## Deploy to `C:\EchoSight`
```powershell
.\local_teacher\scripts\sync_to_echosight.ps1
```

## Hardened Docker Runtime (Recommended for Unattended Runs)
`docker-compose.yml` mounts `queue/raw`, `config`, `scripts`, and `soul.md` **read-only (`:ro`)** so no unattended agent or script can ever modify or delete your raw captures. Only `queue/pass1_audio`, `queue/pass1_visual`, `queue/pass2_final`, and `receipts` are writable, and CPU-only PyTorch + CED/CLAP2/Qwen3-ASR deps live inside the Linux container.

```powershell
cd C:\EchoSight
$env:UNSLOTH_API_KEY = "sk-unsloth-..."
docker compose build
docker compose up -d

# Pass 1 (CPU Audio + R9700 Muse Glimmer 1.5)
docker compose exec echosight-worker python /workspace/scripts/audio_worker.py --device cpu --station all
docker compose exec echosight-worker python /workspace/scripts/run_pass1_vision.py --model unsloth/Muse-Glimmer-1.5-30B-GGUF --station all --write-receipt

# Swap R9700 in Unsloth Studio: unsloth/Muse-Glimmer-1.5-30B-GGUF -> unsloth/Qwen4-35B-A3B-GGUF

# Pass 2 (R9700 Qwen4-35B-A3B Final Fusion + Gemma 4 SFT Export)
docker compose exec echosight-worker python /workspace/scripts/run_pass2_fusion.py --model unsloth/Qwen4-35B-A3B-GGUF --station all --export-gemma4
```

*(If running on Windows host without Docker, you can still pass `-SetupAudioVenv` to `sync_to_echosight.ps1` to create `C:\EchoSight\.venv_audio`.)*

## Environment Variables
- `TZ`: IANA timezone for `StopClock` 24h `--stop-at` stop windows inside Docker (defaults to `America/New_York` in `docker-compose.yml`).
- `UNSLOTH_API_KEY`: Unsloth Studio API key (`sk-unsloth-*`). Never hardcode keys in scripts or configs.
- `UNSLOTH_API_BASE`: Optional override for API endpoint (defaults to `http://host.docker.internal:8888/v1` inside Docker or `http://127.0.0.1:8888/v1` on Windows host).
- `CED_MODEL_REVISION`: Optional pinned Hugging Face commit SHA for `mispeech/ced-base`.
