# EchoSight Local Distillation Pipeline — Master Spec (Antigravity Handoff)

> **Scope:** EchoSight-only batch distillation (GrowSim paused).  
> **Workstation:** Windows · AMD Radeon AI PRO R9700 (32 GB VRAM) · AMD Radeon RX 9070 (16 GB VRAM, 1440p display) · 64 GB RAM.  
> **Serving Layer:** Unsloth Studio (native multi-model serving, OpenAI-compatible API requiring `sk-unsloth-*` key).  
> **Goal:** Generate minified JSON `prefix_action` training shards from 720p gameplay captures, raw WASAPI audio, and 30 Hz input logs with **1 R9700 model swap per full batch**.

---

## 1. Architecture & Hardware Pinning

| Layer | Hardware | Model(s) | Settings / Notes | Role |
| :--- | :--- | :--- | :--- | :--- |
| **Live Orchestrator** *(always hot)* | **RX 9070 (16 GB)** | `Gemma 4 12B` (`QAT Q4`) | `c=8192` · `q8_0` KV · `LLAMA_ARG_DEVICE=<RX9070>` | Drives Hermes continuously inside Docker; dispatches Pass 1/2 scripts, retries failures, verifies receipts. Leaves ~6–8 GB VRAM free for Windows at 1440p. |
| **Audio Team** *(parallel)* | **CPU (64 GB RAM)** | `CED` (`mispeech/ced-base` ONNX) + `CLAP2` (`laion/clap2-medium-audioxl-s1B`) + `Qwen3-ASR 1.7B` + `Qwen3-ForcedAligner-0.6B` | Isolated `.venv_audio` · `--device cpu` | Produces clock-aligned SFX probabilities, custom game cues, and word/phrase-timestamped NPC dialogue with zero GPU contention. |
| **Pass 1: Vision / Visual / Text** | **R9700 (32 GB)** | `Muse Glimmer 1.5 (30B)` (`UD-Q4_K_XL` + BF16 `mmproj`) | `c=16384` · `q8_0` KV · `LLAMA_ARG_DEVICE=<R9700>` | Stays hot across **all queued clips/stations** for frame descriptions, HUD/UI states, OCR, and spatial cues. |
| **Pass 2: Final Executor** *(1 swap)* | **R9700 (32 GB)** | `Qwen4-35B-A3B` (`Q4_K_XL`) | `c=16384` · `q8_0` KV · `mtp+ngram` (`Q8_0` n-gram table) · `LLAMA_ARG_DEVICE=<R9700>` | Loads **once** after Pass 1 finishes to fuse visual drafts, audio tracks, and 30 Hz input logs into minified `prefix_action` JSONL + flag hero clips. |

---

## 2. Folder Layout & Docker Sandbox Mapping

Mount only `C:\EchoSight` into Hermes's Docker container as `/workspace` (`docker_mount_cwd_to_workspace: false` in `%USERPROFILE%\.hermes\config.yaml`).

```text
C:\EchoSight\                     # Mounted in Docker as /workspace
├── soul.md                       # Hermes live orchestrator rules (Gemma 4 12B)
├── .venv_audio\                  # Isolated Python venv for CPU audio trio
├── config\
│   ├── stations_manifest.json    # Station 01–10 queue definition
│   └── clap2_cues.json           # Per-game zero-shot CLAP2 cue prompts
├── scripts\
│   ├── audio_worker.py           # CED (ONNX) + CLAP2 + conditional Qwen3-ASR + ForcedAligner
│   ├── run_pass1_vision.py       # Calls Unsloth API with model="muse-glimmer-1.5"
│   └── run_pass2_fusion.py       # Calls Unsloth API with model="qwen4-35b-a3b"
├── queue\
│   ├── raw\                      # .mp4, .wav (WASAPI), .input.jsonl (30 Hz)
│   ├── pass1_audio\              # .audio.jsonl
│   ├── pass1_visual\             # .visual.jsonl
│   └── pass2_final\              # Final minified prefix_action .jsonl + hero_clips.txt
└── receipts\
    ├── pass1_done.json           # Deterministic gate before swapping R9700
    ├── pass2_done.json
    └── errors.jsonl