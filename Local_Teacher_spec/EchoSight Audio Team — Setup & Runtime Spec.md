# EchoSight Audio Team — Setup & Runtime Spec

> **Pipeline Role:** Parallel CPU audio extraction running alongside `Muse Glimmer 1.5 (30B)` on the R9700 (32 GB) and `Gemma 4 12B` on the RX 9070 (16 GB).  
> **Output:** Clock-aligned `.audio.jsonl` shards anchored to `t=0.0` of each clip for final fusion inside `Qwen4-35B-A3B`.

---

## 1. Selected Models & Official Sources

| Model | Role | Source / Checkpoint | Sample Rate | License |
| :--- | :--- | :--- | :--- | :--- |
| **`CED`** (`ced-mini` / `ced-base`) | General AudioSet SFX & ambient tagger (527 classes) | `mispeech/ced-base` (HF) / `RicherMans/CED` | **16 kHz mono** | Apache 2.0 *(weights)* |
| **`CLAP2`** | Zero-shot custom game-cue matcher (`"hit confirm"`, `"reload"`, `"bow draw"`) | `laion/clap2-medium-audioxl-s1B` (HF) / `LAION-AI/clap2` | **Any** *(handled by `preprocess()`)* | Apache 2.0 *(weights)* / MIT *(code)* |
| **`Qwen3-ASR 1.7B`** | High-accuracy NPC dialogue & callout transcription | `Qwen/Qwen3-ASR-1.7B-hf` or `unslothai/Qwen3-ASR-1.7B-GGUF` | Resamples internally | Apache 2.0 |
| **`Qwen3-ForcedAligner-0.6B`** | Exact word/phrase timestamps (up to 5 min/pass) | `Qwen/Qwen3-ForcedAligner-0.6B` | Resamples internally | Apache 2.0 |

> **Why `CLAP2` instead of v1 `LAION-CLAP`:** v1 strictly requires 48 kHz int16-quantized audio. `CLAP2` accepts arbitrary sample rates/channels natively, eliminating a second FFmpeg resample pass.

---

## 2. Unsloth Studio vs. Dedicated Python Venv

* **Can Unsloth Studio run `Qwen3-ASR`?** Yes—Unsloth Studio retired `whisper.cpp` and supports `Qwen3-ASR` directly (including `unslothai/Qwen3-ASR-1.7B-GGUF`).
* **Why we still run the trio in a CPU Python venv during Pass 1:** Running `CED` + `CLAP2` + `Qwen3-ASR 1.7B` (+ `ForcedAligner-0.6B`) inside one isolated CPU venv keeps **100% of your R9700 VRAM dedicated to `Muse Glimmer 1.5`** and **zero extra load on your RX 9070** (1440p desktop + `Gemma 4 12B` Hermes orchestrator).
* **Alternative fallback (`Whisper large-v3-turbo`):** Only swap in `Whisper large-v3-turbo` if `Qwen3-ASR` setup ever slows you down—it gives native segment timestamps in one model, but requires a VAD gate so quiet gameplay doesn't trigger phantom text hallucinations.

---

## 3. Environment Setup (Windows PowerShell)

Create a dedicated venv inside `C:\EchoSight` so audio dependencies never collide with Unsloth Studio:

```powershell
cd C:\EchoSight
python -m venv .venv_audio
.\.venv_audio\Scripts\Activate.ps1

pip install --upgrade pip
pip install torch torchaudio soundfile numpy
pip install optimum[onnxruntime] transformers   # CED (fast CPU via ONNX Runtime)
pip install "open_clip_torch>=4.2.1"           # CLAP2
pip install qwen-asr                           # Qwen3-ASR 1.7B + Qwen3-ForcedAligner-0.6B