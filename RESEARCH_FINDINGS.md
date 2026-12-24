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
| **[RF-008](#rf-008-context-horizon-kv-cache-type--flashattention-sweep)** | 2026-12-24 | `VERIFIED` | Context horizon (`4K→256K`), `q8_0` vs `f16` KV, FA on/off, `img`/`audio` budgets (`ROCm1`) | **`-c 16384`** is the V1 sweet spot (**`208 / 335 ms`, `2.98 Hz`, `~22 s`** before `15.5 ms` `RSTB`). Slope is pure $O(Q \times N)$ attention (**`+4.63 ms` TTFT + `+0.83 ms` dec / `1K`** at `img=192`); `f16` vs `q8_0` ties; `64K+` unpruned drops below `1.6 Hz`. |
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

## RF-008: Context Horizon, KV Cache Type &amp; FlashAttention Sweep

**Question:** How far can `n_ctx` (`-c`) scale on the dedicated R9700 (`swa_full=false`) before global-layer attention latency breaks real-time play, and does `q8_0` vs `f16` KV cache or FlashAttention change the slope?  
**Setup:** `echosight_runner.exe` on `ROCm1` R9700 (`draft-mtp n6`, `swa_full=false`, `-ub 1024`, `max_tokens=22`, `l0_prefill=true`, single-pass `prepare_frame_rgb`, `zone_a=116 tok`, test stride **`243 tok/tick`** at `img=192` + `200 ms` audio: `219` ptok + `22` gen + `2` `<turn|>\n`).

### A. KV Buffer Allocation (`q8_0`, `fa=on`, `swa_full=false`)

| `-c` (`n_ctx`) | `kv_swa` (40 layers, `2048` cells) | `kv_base` (8 global layers)* | Target compute | MTP compute | `RSTB` ms |
| ---: | ---: | ---: | ---: | ---: | ---: |
| `4,096` | `340.00 MiB` | `34.00 MiB` | `1,096 MiB` | `146 MiB` | `0.09 ms` *(pre-evict)* |
| `16,384` | `340.00 MiB` | `136.00 MiB` | `1,120 MiB` | `194 MiB` | `15.54 ms` |
| `32,768` | `340.00 MiB` | `272.00 MiB` | `1,152 MiB` | `258 MiB` | `16.68 ms` |
| `65,536` | `340.00 MiB` | `544.00 MiB` | `1,216 MiB` | `386 MiB` | `18.67 ms` |
| `131,072` | `340.00 MiB` | `1,088.00 MiB` | `1,344 MiB` | `642 MiB` | `22.20 ms` |
| `262,144` | `340.00 MiB` | `2,176.00 MiB` | `1,600 MiB` | `1,154 MiB` | *(allocated OK)* |

*\*`llama.cpp` allocates separate `K` and `V` buffers (`8.5 KiB/tok` total, not deduplicated `K=V`). MTP drafter shares K/V pointers with target layers 46 &amp; 47. Even full `-c 262144` allocates cleanly inside 32 GB.*

### B. Real Multimodal Fill Latency (`img=192`, `200 ms` audio, `q8_0` KV)

| `-c` | `n_past` range (ticks) | `TTFT p50` (tail) | `DEC p50` (`tok/s`) | `E2E p50` (tail) | Effective Hz (median → tail) | Real wall-clock horizon |
| ---: | :--- | :--- | :--- | :--- | :--- | :--- |
| **`4,096`** | `359 → 4,004` (`16` ticks) | `184.4` (`190.2`) ms | `123.9 ms` (`169.5`) | `308.3` (`314.8`) ms | `3.24 → 3.18 Hz` | **`~4.9 s`** *(auto-reset @ T016)* |
| **`16,384`** | `359 → 14,210` (`58` ticks) | `208.1` (`239.8`) ms | `128.0 ms` (`164.0`) | `335.3` (`373.1`) ms | `2.98 → 2.68 Hz` | **`~22 s`** *(~65 ticks usable)* |
| **`32,768`** | `359 → 29,276` (`120` ticks) | `243.5` (`308.9`) ms | `134.4 ms` (`156.3`) | `378.2` (`455.4`) ms | `2.64 → 2.20 Hz` | **`~50 s`** *(~132 ticks usable)* |

### C. Deep-KV Probe Slope (`-c 65536` / `131072`, `img=192`, `200 ms` audio, `q8_0` KV)

| Actual `n_past` | `TTFT p50` | `DEC p50` (`tok/s`) | `E2E p50` | Effective Hz |
| ---: | ---: | ---: | ---: | ---: |
| `1,697` | `175.2 ms` | `121.8 ms` (`172.4`) | `299.7 ms` | `3.34 Hz` |
| `8,950` | `213.9 ms` | `129.0 ms` (`162.8`) | `344.0 ms` | `2.91 Hz` |
| `17,121` | `250.0 ms` | `136.1 ms` (`154.3`) | `387.9 ms` | `2.58 Hz` |
| `33,525` | `327.7 ms` | `148.8 ms` (`141.1`) | `478.3 ms` | `2.09 Hz` |
| `49,886` | `405.2 ms` | `164.1 ms` (`128.0`) | `568.6 ms` | `1.76 Hz` |
| `66,271` | `477.8 ms` | `177.7 ms` (`118.2`) | `655.4 ms` | `1.53 Hz` |
| `99,052` | `630.8 ms` | `202.6 ms` (`103.7`) | `833.7 ms` | `1.20 Hz` |
| `125,778` | `749.6 ms` | `225.2 ms` (`93.2`) | `976.8 ms` | `1.02 Hz` |

### D. `f16` vs `q8_0` KV, FlashAttention, `img` &amp; `audio` A/B

| Config (`ROCm1`) | `~2.6–3.1K` (`TTFT / E2E / Hz`) | `~8.7–9.3K` | `~14.5–17.1K` | `~30.7K` |
| :--- | :--- | :--- | :--- | :--- |
| **`q8_0` KV, `fa=on`, `img=192`, `200ms`** | `184.1 / 306.1 / 3.27` *(2.3K)* | `213.9 / 344.0 / 2.91` | `250.0 / 387.9 / 2.58` | `308.9 / 455.4 / 2.20` *(29.3K)* |
| **`f16` KV, `fa=on`, `img=192`, `200ms`** | `184.5 / 308.7 / 3.24` | `212.5 / 342.9 / 2.92` | `250.2 / 385.6 / 2.59` | `313.2 / 457.0 / 2.19` |
| **`f16` KV, `fa=off`, `img=192`, `200ms`** | `217.9 / 348.7 / 2.87` | — | `283.5 / 438.8 / 2.28` | `354.1 / 537.9 / 1.86` |
| **`q8_0` KV, `img=128`, `200ms`** (`159` ptok) | `159.8 / 284.8 / 3.51` | `180.9 / 309.4 / 3.23` | `201.2 / 338.0 / 2.96` | — |
| **`q8_0` KV, `img=266`, `200ms`** (`303` ptok) | `218.6 / 347.1 / 2.88` | `258.5 / 392.0 / 2.55` | `296.4 / 431.1 / 2.32` | — |
| **`q8_0` KV, `img=192`, `800ms`** (`234` ptok) | `212.1 / 337.7 / 2.96` | `243.0 / 373.0 / 2.68` | `270.4 / 404.1 / 2.47` | — |

**Key Conclusions &amp; `v0.6.1+` Defaults:**
1. **Pure $O(\text{query\_tok} \times N)$ Attention Slope (Not `q8_0` Dequant Overhead):** Across `img=128` (`+3.33 ms/1K`), `img=192` (`+4.63 ms/1K`), and `img=266` (`+6.25 ms/1K`), normalized TTFT growth is constant at **`~21 µs` per `(query_tok × 1K_ctx)`**. `f16` vs `q8_0` KV ties within `~2–4 ms` (`q8_0` requires `fa=on` and stays default; `f16` with `fa=off` blows up global `V` cache to `1,024 MiB` and slows `30.7K` E2E to `537.9 ms`).
2. **Default Context Bumped `4,096 → 16,384`:** Updated `SWARunnerConfig.ctx_size` ([`src/echosight/swa_runner.py`](src/echosight/swa_runner.py)) and `TickObservation.n_ctx` ([`src/echosight/arbiter.py`](src/echosight/arbiter.py)) to **`16384`** (`~22 s` real-time horizon at `~2.98 Hz` median / `2.68 Hz` tail before a **`15.5 ms` `RSTB`**). `-c 32768` (`~50 s`, `2.20 Hz` tail) remains viable for slower titles; unpruned `64K+` (`655–977 ms` E2E) drops out of real time.
3. **Global-Layer Visual Pruning Is Primarily a Latency Win:** Evicting old image tokens past 1–2 ticks from the 8 global layers (`~243 → ~40 tok/tick`) keeps **~1 full minute** inside **`~8K` global tokens (`~214 ms` TTFT / `~344 ms` E2E, `~2.9 Hz`)** instead of `~50K` tokens (`~569 ms` E2E, `1.76 Hz`).
4. **Audio &amp; Reset Tradeoffs:** Incremental `200 ms` slices avoid the **`+28–30 ms` E2E** audio-encoder cost of rolling `800 ms` slices (consistent with `RF-001`'s `+25.3 ms`). `RSTB` re-evaluates Zone A in `15.5–22.2 ms` once `pos_min != 0`, with a brief 1-tick cold/MTP miss (`~20–30 ms`, `mtp=17/22` vs `18/18` steady-state).

---

## Pending Experiments Queue

- **RF-002 (Gemini Stereo AAC Spatial Preservation):** Run blind stereo (`-ac 2`) vs mono (`-ac 1`) localization test clips generated by [`scripts/audio_calibration_pack.py`](scripts/audio_calibration_pack.py) against `gemini-3.8-flash`.
- **RF-004 (Corpus 7.1 Headroom &amp; HRTF Phase Audit):** Measure RMS headroom, 7.1 fold-down attenuation, and `lr_corr` across recorded pilot sessions.
- **RF-005 (CLAP2 Zero-Shot Prompt &amp; Threshold Calibration):** Sweep descriptive prompts and `negative_margin` across all 5 pilot games (target precision `≥ 0.80`).
- **RF-006 (Phase 2 Counterfactual Audio Ablation):** Run Mute, L↔R Swap, and Wrong-Clip ablations on held-out `audio_react` / `combat_sfx` windows after Milestone 4 LoRA training to verify causal audio reliance.
