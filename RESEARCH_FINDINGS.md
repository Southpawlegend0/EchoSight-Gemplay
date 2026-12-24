# EchoSight — Empirical Research Findings Log

A reproducible, evidence-first record of measured hardware benchmarks, multimodal token budgets, and architectural experiments driving **EchoSight // GemPlay** (`v0.6.1`) on **Gemma 4 12B Unified** with native audio-visual perception.

> **Benchmark Discipline:** Measured numbers only (unrun checks marked `PENDING`). Single-variable A/B comparisons against the clean Control baseline. Zero API keys, tokens, or private capture data.

---

## Summary Index

| ID | Date | Status | Experiment | Headline Result |
| :--- | :--- | :---: | :--- | :--- |
| **[RF-001](#rf-001-gemma-4-12b-audio-token-rate--horizon-cost)** | 2026-12-22 | `VERIFIED` | Gemma 4 12B audio token rate &amp; horizon latency (RX 9070 vs R9700) | Exact **`25 tok/s + 2`** wrapper tokens; `200 → 800 ms` costs only **`+15` tok** (`+8.8 ms` on RX 9070 / `+25.3 ms` on R9700). |
| **[RF-003](#rf-003-http-baseline--tuning-progression-rf-003--rf-003e)** | 2026-12-22 | `VERIFIED` | R9700 HTTP agent sim: Unsloth `:8888` &rarr; tuned `llama-server` + MTP + PL + ASPM | MTP doubles decode (`82.7 → 244.9 tok/s`); tuned flags cut HTTP E2E **`2.0–3.8×`**; `-30%` PL has **`±1–3%`** impact; BIOS **ASPM OFF** saves **`5–40 ms`**. |
| **[RF-007](#rf-007-isolated-thin-c-swa-runner-echosight_runnerexe)** | 2026-12-24 | `VERIFIED` | Isolated Thin C++ SWA Runner (`swa_full=false`, binary RGB24/PCM IPC, `draft-mtp n6`) | **`2.25×–3.79×` faster stateful TTFT!** `img=80`: **`140.1 ms` TTFT (`3.82 Hz`)**; **`img=192` single-pass `864×480`**: **`135.2 ms` image-only TTFT** with 100% HUD legibility; `img=266`: **`217.7 ms` (`2.91 Hz`)**. |
| **[RF-002](#pending-experiments-queue)** | — | `PENDING` | Gemini `3.8-flash` blind stereo AAC L/C/R preservation | Blind stereo vs mono test pack ready (`scripts/audio_calibration_pack.py`). |
| **[RF-004](#pending-experiments-queue)** | — | `PENDING` | Corpus 7.1 fold-down headroom &amp; HRTF phase correlation (`lr_corr`) | Quantify 7.1 fold-down attenuation and mono cancellation risk. |
| **[RF-005](#pending-experiments-queue)** | — | `PENDING` | CLAP2 zero-shot acoustic prompt &amp; threshold calibration (5 games) | Target precision `≥ 0.80` on real in-game mixes. |
| **[RF-006](#pending-experiments-queue)** | — | `PENDING` | Phase 2 counterfactual audio ablation (Mute / L↔R Swap / Wrong-Clip) | Verify LoRA adapters causally depend on audio rather than visual shortcuts. |

---

## Reference Hardware

| Role | GPU | Notes |
| :--- | :--- | :--- |
| **Display &amp; Game Render** | AMD Radeon RX 9070 (16 GB) | Direct CPU PCIe root port; native 1440p Windows 11 |
| **Dedicated Compute** | AMD Radeon AI PRO R9700 (32 GB) | `ROCm1` via chipset slot (`PCIe x1 4.0`, `-30%` PL, BIOS ASPM OFF) |
| **Model** | `unsloth/gemma-4-12B-it-qat-GGUF` | `UD-Q4_K_XL` + `mmproj-BF16.gguf` + `mtp-gemma-4-12B-it.gguf` |

---

## RF-001: Gemma 4 12B Audio Token Rate &amp; Horizon Cost

**Question:** How many prompt tokens and milliseconds does widening Gemma 4's causal trailing audio slice (`0 → 200 → 800 → 1600 ms`) cost on RX 9070 vs R9700?  
**Script:** [`scripts/audio_calibration_pack.py`](scripts/audio_calibration_pack.py) (`1 × 720p` JPEG + `16 kHz` mono PCM16 WAV, `enable_thinking=false`, `max_tokens=32`, 5 timed runs).

| `audio_ms` | `prompt_tok` | `Δ tok` vs `0 ms` | RX 9070 `p50` (ms) | R9700 `p50` (ms) | `Δ p50` vs `200 ms` (9070 / R9700) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| `0` *(img only)* | `304` | `+0` | `265.3` | `353.1` | `+1.7` / `+33.7` |
| `200` | `311` | `+7` | `263.6` | `319.4` | `+0.0` / `+0.0` |
| `800` | `326` | `+22` | `272.4` | `344.7` | **`+8.8`** / **`+25.3`** |
| `1600` | `346` | `+42` | `290.8` | `385.7` | **`+27.2`** / **`+66.3`** |

**Key Findings:**
- **Exact Audio Token Rate:** $\text{audio\_tokens} = 2 + 25 \times \text{seconds}$ (**25 tok/s** = 1 token per 40 ms + 2 framing tokens), identical on both GPUs.
- **Audio Scales Far Cheaper Than Vision:** 1.4 s of extra raw audio costs only **35 tokens** — a fraction of a single 720p frame (~266 tokens).

---

## RF-003: HTTP Baseline &amp; Tuning Progression (`RF-003`–`RF-003e`)

**Question:** Can standard OpenAI `/v1/chat/completions` (`Unsloth Studio` or `llama-server.exe` on `ROCm1` R9700) sustain a 5 Hz (`≤ 200 ms`) closed-loop agent?  
**Script:** [`scripts/sim_agent_latency.py`](scripts/sim_agent_latency.py) (`max_tokens=28`, distinct per-tick frames, `200 ms` &amp; `800 ms` audio).

| Stage | Config (`ROCm1` R9700) | `stateless_1f` `200ms` (`TTFT / E2E p50`) | `stateful_kv` `4t 200ms` (`TTFT / E2E p50`) | Peak Decode |
| :--- | :--- | :--- | :--- | ---: |
| **`RF-003`** | Unsloth Studio `:8888` (`720p`, `-30%` PL) | `510.4 / 673.2 ms` | `1,204.1 / 1,353.6 ms` | `189.8 tok/s` |
| **`RF-003b`** | Bare `llama-server` No-MTP vs MTP `n_max=4` | `557.8 / 725.8 ms` *(MTP)* | `1,513.2 / 1,656.5 ms` *(MTP)* | `204.9 tok/s` |
| **`RF-003c`** | Tuned `llama-server` (`q8_0` KV, `--swa-full`, `-ub 1024`, `img=80`, `n_max=6`) | `204.1 / 359.1 ms` | `324.9 / 441.7 ms` | `237.2 tok/s` |
| **`RF-003d`** | Power-limit A/B (`-30%` PL vs `0%` stock PL) | `199.0 / 354.8 ms` (`−4.3 ms`) | `311.0 / 427.8 ms` (`−13.9 ms`) | `237.2 tok/s` |
| **`RF-003e`** | BIOS **ASPM OFF + PCIe Auto** (`-30%` PL) | **`198.4 / 345.6 ms`** | **`314.9 / 429.7 ms`** | **`244.9 tok/s`** |

**Key Findings:**
1. **MTP Is Mandatory (`2.0×–2.4×` faster decode):** Lifted decode from `82.7 tok/s` to **`204.9–244.9 tok/s`** (~74–90 ms for an 18-token action chunk).
2. **Power Limit &amp; BIOS ASPM:** Batch-1 Q4 inference is memory/dispatch-bound, not TDP-bound — **`-30%` PL** matches stock `0%` PL within `±1–3%` while running far cooler and quieter. Disabling PCIe **ASPM** shaved `5–40 ms` across 11 of 12 rows.
3. **Hard HTTP Bottleneck:** Even with 75–91% KV cache hits, OpenAI chat history forces re-sending base64 JPEGs and strips prior `input_audio` turns (HTTP 400 on earlier-turn audio), leaving `stateful_kv` TTFT stuck at `315–826 ms`. **Conclusion:** Reaching near-5 Hz stateful inference requires bypassing HTTP/base64 history via a persistent native C++ runner (`RF-007`).

---

## RF-007: Isolated Thin C++ SWA Runner (`echosight_runner.exe`)

**Question:** How much stateful latency does an isolated Thin C++ Runner ([`runtime/echosight_runner.cpp`](runtime/echosight_runner.cpp), build guide in [`runtime/README.md`](runtime/README.md)) recover using raw RGB24 + 16 kHz F32 PCM binary IPC, **Pinned Zone A**, **true 1,024-token SWA ring buffer (`swa_full=false`)**, **native `draft-mtp` (`n_max=6`)**, and **hardwired L0 prefill (`<|channel>thought\n<channel|>`)**?  
**Script:** [`scripts/bench_echosight_runner.py`](scripts/bench_echosight_runner.py) (`ROCm1` R9700, `-30%` PL, ASPM OFF, `200 ms` audio, `10` stateful ticks + `2` warmup, `max_tokens=22`).

| Vision Config | `RF-003e` HTTP `stateful_kv` (`TTFT / E2E`) | **`echosight_runner.exe` `TTFT p50` (`p95`)** | `DEC p50` (`tok/s`, 22 tok) | **`E2E p50` (`p95`)** | Effective Hz | Projected 18-tok Action |
| :--- | :--- | :--- | :--- | :--- | ---: | :--- |
| **`img=80`** (single 720p) | `314.9 / 429.7 ms` | **`140.1 ms`** (`143.0`) | `121.0 ms` (`173.5`) | **`261.7 ms`** (`265.5`) | **`3.82 Hz`** | `~238 ms` (`~4.20 Hz`) |
| **`img=128`** (single 720p) | `374.9 / 506.5 ms` *(RF-003c)* | **`161.6 ms`** (`165.6`) | `123.1 ms` (`170.6`) | **`284.5 ms`** (`290.2`) | **`3.51 Hz`** | `~261 ms` (`~3.83 Hz`) |
| **`img=266`** (full 720p) | `825.9 / 957.3 ms` | **`217.7 ms`** (`225.2`) | `124.7 ms` (`168.4`) | **`343.8 ms`** (`350.7`) | **`2.91 Hz`** | `~320 ms` (`~3.13 Hz`) |
| **Dual-Crop (`80 + 64`)** | — | **`205.0 ms`** (`210.3`) | `123.2 ms` (`170.4`) | **`327.3 ms`** (`334.0`) | **`3.06 Hz`** | `~304 ms` (`~3.29 Hz`) |

**Key Conclusions &amp; `v0.6.1` Architecture Decisions:**
1. **`2.25×–3.79×` Faster Stateful TTFT:** Eliminating HTTP/base64 history JPEG re-encoding cut stateful TTFT by **`-175 ms`** at `img=80` (`314.9 → 140.1 ms`) and **`-608 ms`** at full `img=266` (`825.9 → 217.7 ms`).
2. **Gemma 4 Split-Layer SWA Ring Buffer Verified:** Across 40 local SWA layers (`n_swa=1024`) + 8 global full-attention layers (`n_ctx=4096`), `n_past` rolled continuously past 1,024 tokens with **zero stutter** (`139.6 → 139.2 → 142.4 ms`). In `v0.6.1`, `reset_zone_b()` also checks `llama_memory_seq_pos_min(mem, 0)` and re-evaluates cached Zone A tokens whenever `kv_swa` evicts pos `0` past 2,048 tokens.
3. **Real-Frame Vision Sweet Spot (`img=192`, Single-Pass `864×480`):** Zero-shot legibility tests on real *Cyberpunk 2077* combat &amp; inventory frames showed `img=80` hallucinated HUD numbers (`100/100`) and `img=128` had single-digit slips (`95 → 56`), while **`img=192`** read **100% exact HP/ammo/menu text** at **`135.2 ms`** image-only TTFT (halving IPC bytes vs. 1080p). `SWARunnerConfig.image_max_tokens` defaults to **`266`** at startup so `1056×576` safe-menu `inspect_hi_res()` frames are never silently downscaled while `864×480` gameplay frames stay `≤ 192` tokens.
4. **MTP Overlap Caveat (`v0.6.1` Audit):** On Gemma 4 12B Unified (`is_mem_shared=true`), `llama.cpp` disables `dev_rows` target-draft overlap (`mtp_overlap=false`), so `draft-mtp` runs synchronously with `~170–174 tok/s` decode in the thin runner; `cur_tok_in_kv` tracking and EOG-before-accept checks were added in `v0.6.1` to prevent double-committed tokens on fine-tuned `<|action_end|>` stops.

**Reproduction:**
```powershell
.\.venv\Scripts\python.exe scripts\bench_echosight_runner.py --image-max-tokens 192 --audio-ms 200 --ticks 10 --warmup 2 --max-tokens 22
```

---

## Pending Experiments Queue

- **RF-002 (Gemini Stereo AAC Spatial Preservation):** Run blind stereo (`-ac 2`) vs mono (`-ac 1`) localization test clips generated by [`scripts/audio_calibration_pack.py`](scripts/audio_calibration_pack.py) against `gemini-3.8-flash`.
- **RF-004 (Corpus 7.1 Headroom &amp; HRTF Phase Audit):** Measure RMS headroom, 7.1 fold-down attenuation, and `lr_corr` across recorded pilot sessions.
- **RF-005 (CLAP2 Zero-Shot Prompt &amp; Threshold Calibration):** Sweep descriptive prompts and `negative_margin` across all 5 pilot games (target precision `≥ 0.80`).
- **RF-006 (Phase 2 Counterfactual Audio Ablation):** Run Mute, L↔R Swap, and Wrong-Clip ablations on held-out `audio_react` / `combat_sfx` windows after Milestone 4 LoRA training to verify causal audio reliance.
