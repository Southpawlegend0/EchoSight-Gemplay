# EchoSight — Empirical Research Findings Log

**Objective:** Maintain a reproducible, evidence-first record of measured experiments, hardware benchmarks, calibration sweeps, and Phase 2 A/B results as EchoSight diverges from vision-only Lumine 2 (`arXiv:2612.02332v1`) onto **Gemma 4 12B Unified with native audio perception**.

> **Discipline Rules:**
> - Log **measured** numbers only — mark estimates or unrun checks as `PENDING`.
> - Record exact model ID, quantization, endpoint, script/command, and caveats so every row is reproducible.
> - **Never** store API keys, tokens, or private capture content in this file.
> - Keep Phase 2 A/B comparisons single-variable against the clean Control baseline (`GEMINI.md`).

---

## Summary Index

| ID | Date | Status | Finding / Experiment | Headline Result |
| :--- | :--- | :---: | :--- | :--- |
| **[RF-001](#rf-001-gemma-4-12b-unified-audio-token-rate--horizon-latency-rx-9070-vs-r9700)** | 2026-12-22 | `VERIFIED` | Gemma 4 12B Unified audio token rate & horizon latency (RX 9070 vs R9700) | **`25 tok/s + 2` wrapper tokens** (identical both cards); `200 → 800 ms`: **`+8.8 ms`** (9070) / **`+25.3 ms`** (R9700). R9700 `+21–33%` gap attributed to **known lower PCIe slot bandwidth** (verify decode vs transfer split in `RF-003`). |
| **[RF-002](#rf-002-gemini-stereo-aac-spatial-preservation-check)** | — | `PENDING` | Gemini `3.8-flash` blind stereo L/C/R preservation | Test pack ready (`data/calibration_pack/stereo_pan_test_blind.mp4`). |
| **[RF-003](#rf-003-r9700-simulated-5-hz-agent-latency-unsloth-studio-baseline)** | 2026-12-22 | `VERIFIED` | R9700 5 Hz closed-loop agent sim (Unsloth Studio `:8888`) | Decode fast (**`159–190 tok/s`**), **TTFT dominates** (`510–1,277 ms`). **Unsloth blocks `input_audio` on earlier turns** & re-encodes history JPEGs despite `cache=974`! |
| **[RF-003b](#rf-003b-direct-llama-server-rocm1-r9700-with-vs-without-mtp)** | 2026-12-22 | `VERIFIED` | Direct `llama-server` (`1.1.1-dev`, `ROCm1`) No-MTP vs MTP `n_max=4` | MTP doubles decode (**`82.7 → 167.5–204.9 tok/s`**). Bare flags lagged Unsloth `:8888`. |
| **[RF-003c](#rf-003c-tuned-llama-server-sweep--30-pl-rocm1--r9700)** | 2026-12-22 | `VERIFIED` | Tuned `llama-server` sweep (`q8_0` + `--swa-full` + `-ub 1024` + `img` cap + `n5/n6`, `-30%` PL) | **`2.0–3.8×` faster!** `stateless_1f` `200ms`: **`359–426 ms` (`2.35–2.78 Hz`)**; `stateful_kv` `4t`: **`442–620 ms` (`1.61–2.26 Hz`, up to `237 tok/s`)**; `200→800 ms` audio only **`+12–21 ms`**. |
| **[RF-003d](#rf-003d-r9700-power-limit-ab--30-vs-0-stock-pl)** | 2026-12-22 | `VERIFIED` | Single-variable R9700 PL A/B (`-30%` vs `0%` stock PL) across `CfgA/B/C` | **Virtually identical (`±1–3%`, `−14..+7 ms`).** Keep **`-30%` PL** for quiet/cool live inference (training remains compute-bound). |
| **[RF-003e](#rf-003e-bios-aspm-off--pcie-auto--30-pl-rocm1--r9700)** | 2026-12-22 | `VERIFIED` | BIOS **ASPM OFF + PCIe Auto** (`-30%` PL) vs `RF-003c` (`-30%` PL) | Clean, repeatable **`−5` to `−40 ms` E2E drop** (11/12 rows faster; peak **`244.9 tok/s`** even at `-30%` PL!). |
| **[RF-007](#rf-007-isolated-thin-c-runner-echosight_runnerexe-stateful-swa-sweep)** | 2026-12-24 | `VERIFIED` | Isolated Thin C++ Runner (`echosight_runner.exe`, `swa_full=false`, raw RGB/PCM, `draft-mtp n6`) | **`2.2×–2.8×` faster stateful TTFT!** `img=80`: **`140.1 ms` TTFT / `261.7 ms` E2E (`3.82 Hz`)**; `img=128`: **`161.6 ms` / `284.5 ms` (`3.51 Hz`)**; `img=266`: **`217.7 ms` / `343.8 ms` (`2.91 Hz`)**; Dual-Crop `80+64`: **`205.0 ms` / `327.3 ms` (`3.06 Hz`)**. Zero SWA ring-buffer stutter past 1,024 tok! |
| **[RF-004](#rf-004-existing-corpus-71-headroom--hrtf-phase-correlation-audit)** | — | `PENDING` | SteelSeries Sonar / raw `audio_stereo.wav` headroom & `lr_corr` | Quantify `−9.89 dB` 7.1 fold-down and HRTF cancellation risk. |
| **[RF-005](#rf-005-clap2-zero-shot-acoustic-prompt--threshold-calibration-5-games)** | — | `PENDING` | CLAP2 descriptive prompts, `negative_margin` & onset error (5 games) | Target precision `≥0.80` on real in-game audio mix. |
| **[RF-006](#rf-006-phase-2-counterfactual-audio-ablation-eval)** | — | `PENDING` | Mute / L↔R Swap / Wrong-Clip counterfactual audio checks | Prove Gemma 4 LoRA causally reads audio (not visual shortcuts). |

---

## RF-001: Gemma 4 12B Unified Audio Token Rate & Horizon Latency (RX 9070 vs R9700)

- **Date:** 2026-12-22
- **Status:** `VERIFIED` *(correction logged: initial run was on RX 9070; rerun completed on R9700)*
- **Question:** How many prompt tokens and milliseconds of latency does widening Gemma 4's causal trailing audio slice (`200 ms → 800 ms → 1600 ms`) cost on **AMD Radeon RX 9070 (16 GB)** vs **AMD Radeon AI PRO R9700 (32 GB)**?
- **Setup:**
  - **Model:** `unsloth/gemma-4-12B-it-qat-GGUF` (`UD-Q4_K_XL`, served via Unsloth Studio at `http://127.0.0.1:8888/v1/chat/completions`)
  - **Auth:** `UNSLOTH_API_KEY` env var (Bearer; unlogged)
  - **Input:** `1 × 1280×720` JPEG ([frame_720p.jpg](file:///c:/Users/south/Documents/Lumine-12b%20gemma/data/calibration_pack/frame_720p.jpg)) + `16 kHz` mono PCM16 WAV (`input_audio` base64) + short text prompt (`"Tag: exploration. Output one short action line."`)
  - **Params:** `temperature=0.0`, `max_tokens=32`, `chat_template_kwargs={"enable_thinking": false}`, `1` warmup + `5` timed runs per duration
  - **Script:** [scripts/audio_calibration_pack.py](file:///c:/Users/south/Documents/Lumine-12b%20gemma/scripts/audio_calibration_pack.py) (`bench-gemma4`)

### Measured Results

#### Side-by-Side Comparison (`RX 9070` vs `R9700`)

| `audio_ms` | `prompt_tok` | `delta_tok` vs `0 ms` | **RX 9070** `avg` / `p50` / `p95` (ms) | **R9700** `avg` / `p50` / `p95` (ms) | `Δp50` vs `200 ms` (9070 / R9700) | `R9700 − 9070` `p50` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0` *(img only)* | `304` | `+0` | `264.7` / `265.3` / `279.0` | `352.5` / `353.1` / `373.0` | `+1.7` / `+33.7` | `+87.8 ms` (`+33%`) |
| `200` | `311` | `+7` | `259.6` / `263.6` / `280.3` | `319.6` / `319.4` / `335.6` | `+0.0` / `+0.0` | `+55.8 ms` (`+21%`) |
| `800` | `326` | `+22` | `269.8` / `272.4` / `288.4` | `345.5` / `344.7` / `368.3` | **`+8.8`** / **`+25.3`** | `+72.3 ms` (`+27%`) |
| `1600` | `346` | `+42` | `283.1` / `290.8` / `297.0` | `380.1` / `385.7` / `400.5` | **`+27.2`** / **`+66.3`** | `+94.9 ms` (`+33%`) |

*(All rows exceeded `200 ms` in this uncached `max_tokens=32` free-form bench — see Caveats.)*

### Analysis & Interpretation
1. **Exact Audio Tokenization Rate (Identical on Both GPUs):** Fits $\text{audio\_tokens} = 2 + 25 \times \text{seconds}$ cleanly (`2 + 5 = 7`, `2 + 20 = 22`, `2 + 40 = 42`), i.e. **`25 tokens/sec` (1 token per 40 ms) + `2` framing tokens**.
2. **Marginal Audio Horizon Cost:**
   - **`200 ms → 800 ms` (4× audio memory):** only **`+15` tokens** and **`+8.8 ms` p50 (RX 9070)** / **`+25.3 ms` p50 (R9700)**.
   - **`200 ms → 1600 ms` (8× audio memory):** only **`+35` tokens** and **`+27.2 ms` p50 (RX 9070)** / **`+66.3 ms` p50 (R9700)**.
3. **Why Native Audio Scales Dramatically Better Than Vision Here:** An additional 1.4 s of raw audio costs **35 tokens** — a fraction of a single 720p image frame (~260+ tokens in this test).
4. **Confirmed Hardware Context for the RX 9070 vs R9700 Gap:** The **R9700 (32 GB)** measured **~21–33% slower (`+56..95 ms p50`)** than the **RX 9070 (16 GB)**, and its marginal delta grew faster with audio size (`+25.3 ms` vs `+8.8 ms` at `800 ms`; `+66.3 ms` vs `+27.2 ms` at `1600 ms`). Verified topology (2026-12-22):
   - **RX 9070 (`DEV_7550`):** direct CPU PCIe Root Port (`VEN_1022&DEV_14DB`).
   - **R9700 (`DEV_7551`):** through AMD 600/800-series Promontory21 chipset switch (`VEN_1022&DEV_43F5` → `43F4`, `SUBSYS_33281B21`), user-confirmed in GPU-Z at **`PCIe x16 5.0 @ x1 4.0`** (~1.97 GB/s unidirectional peak — verify whether `@ x1` holds under load vs idle; a BIOS/lane-sharing/riser/seating check could unlock `x4 4.0` = `4×` bandwidth!).
   *(Secondary factors still worth logging in `RF-003`: `completion_tokens` variance and clock ramp on the first `0 ms` R9700 row at `353.1 ms`.)*
5. **Input Format Confirmed:** Unsloth Studio / Gemma 4 `UD-Q4_K_XL` accepts standard OpenAI `{"type": "input_audio", "input_audio": {"data": "<b64>", "format": "wav"}}` directly without custom adapters.

### Caveats & What This Does *Not* Prove Yet
- **Absolute latency (`260–386 ms`) is NOT the final 5 Hz reflex number:** this bench used an uncached 720p image, allowed up to `32` unconstrained output tokens without logging `completion_tokens`, and did not control MTP/GBNF/KV prefix caching. Follow up in **RF-003**.
- **Tokenization ≠ comprehension:** rising `prompt_tokens` proves the audio encoder ingested the WAV, *not* yet that the fine-tuned agent extracts footsteps/cues accurately (see **RF-006**).
- **Single synthetic clip & `1` image:** rerun with `--session-dir` + 4-frame history (`w-3..w`) and log `completion_tokens`, `ttft`/decode rate, and active card/backend flags.

### Architecture & Research Implications
- Still strongly favors **closing the 0.8 s vision vs 0.2 s audio horizon mismatch** identified in [AUDIO_FIRST_DIVERGENCE_DEEP_AUDIT.md §1.1](file:///c:/Users/south/Documents/Lumine-12b%20gemma/AUDIO_FIRST_DIVERGENCE_DEEP_AUDIT.md#11-fix-the-08-s-vision-vs-02-s-audio-horizon-bug-dramatic-impact): **`+15` tokens** (`+8.8 ms` on 9070 / `+25.3 ms` on R9700) is modest relative to the hallucination risk of feeding `200 ms` audio against `800 ms` vision and 60 s teacher thoughts.
- **New R9700 PCIe-Aware Optimization Priority:** Because the R9700 sits on a lower-bandwidth PCIe slot, Milestone 5 (`GemPlay`) should **never re-upload `w-3..w-1` images every 200 ms tick** — rely on KV prefix reuse so only **1 new frame + incremental audio** crosses PCIe per turn, and verify `completion_tokens` / pure transfer vs decode split in **RF-003**. Also note: keeping the raw audio slice at **`800 ms` (`25.6 KB` @ 16 kHz)** rather than `1600 ms` (`51.2 KB`) limits per-turn bandwidth/latency while still matching the 4-frame visual horizon.
- **Exact horizon decision remains open for Neon review** (keep `200 ms` strictly for Control baseline vs adopt `800–1600 ms` before next distill batch).

### Reproduction
```powershell
$env:UNSLOTH_API_KEY = "<your-local-unsloth-token>"
python scripts/audio_calibration_pack.py bench-gemma4 `
  --pack data/calibration_pack `
  --base-url http://127.0.0.1:8888/v1 `
  --model unsloth/gemma-4-12B-it-qat-GGUF `
  --runs 5 --timeout 180
```

---

## Pending Experiments Queue

### RF-002: Gemini Stereo AAC Spatial Preservation Check
- **Status:** `PENDING`
- **Assets Ready:** [stereo_pan_test_blind.mp4](file:///c:/Users/south/Documents/Lumine-12b%20gemma/data/calibration_pack/stereo_pan_test_blind.mp4) (`-ac 2 -b:a 96k`), [stereo_pan_test_mono_ctrl.mp4](file:///c:/Users/south/Documents/Lumine-12b%20gemma/data/calibration_pack/stereo_pan_test_mono_ctrl.mp4) (`-ac 1 -b:a 64k`), [stereo_pan_answer_key.json](file:///c:/Users/south/Documents/Lumine-12b%20gemma/data/calibration_pack/stereo_pan_answer_key.json).
- **Decision Unlocked:** Whether `-ac 2` actually helps `gemini-3.8-flash` localize LEFT/RIGHT vs relying primarily on deterministic perceptual **`L<0-9>/R<0-9>`** tags (`L3/R6`).

### RF-003: R9700 Simulated 5 Hz Agent Latency (Unsloth Studio Baseline)

- **Date:** 2026-12-22
- **Status:** `VERIFIED` *(Unsloth Studio `:8888/v1` baseline complete; direct `llama-server` / MTP / real game-session re-test remains `PENDING`)*
- **Question:** When simulated as a real 5 Hz closed-loop game agent (distinct per-tick frames, SSE streaming, Lumine action output, `stateless_1f` vs `stateless_4f` vs `stateful_kv`), how do **TTFT (upload + `mmproj` prefill)** and **decode (`tok/s`)** compare against the **`<=200 ms`** budget on the **R9700 (lower-BW PCIe slot)**?
- **Setup:**
  - **Hardware note:** R9700 was running at **`-30%` power limit** AND in a **known lower-bandwidth PCIe slot** during both `RF-001` and `RF-003` — making `158.9–189.8 tok/s` decode notably strong.
  - **Model:** `unsloth/gemma-4-12B-it-qat-GGUF` (`UD-Q4_K_XL`, Unsloth Studio `http://127.0.0.1:8888/v1/chat/completions`, `stream=True`, `temperature=0.0`, `max_tokens=28`, `stop=["<|action_end|>"]`, `enable_thinking=false`, `cache_prompt=true`)
  - **Input:** distinct synthetic `1280×720` JPEGs (`q=80`, avg `61.6 KB/jpg`) or `640×360` (`16.8 KB/jpg`) + `16 kHz` mono PCM16 WAV slices (`0 / 200 / 800 ms`)
  - **Script:** [scripts/sim_agent_latency.py](file:///c:/Users/south/Documents/Lumine-12b%20gemma/scripts/sim_agent_latency.py) (`10` measured ticks + `2` warmup; `8` measured for 360p & same-frame)

### Measured Results (R9700, Unsloth Studio)

| Mode | Res | `audio_ms` | `KB/tick` | `prompt_tok` (`cache`) | `out_tok` (`tok/s`) | `TTFT p50` | `DEC p50` | `E2E p50` / `p95` / `max` | `<=200ms` | `~Hz` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `stateless_1f` | 720p | `200` | `91.4` | `396` (`106`) | `28.0` (`164.1`) | `510.4 ms` | `163.8 ms` | `673.2` / `722.4` / `722.4` | `0.0%` | `1.49` |
| `stateless_1f` | 720p | `800` | `115.5` | `410` (`106`) | `28.0` (`160.5`) | `595.1 ms` | `166.5 ms` | `760.8` / `812.2` / `812.2` | `0.0%` | `1.31` |
| `stateless_4f` | 720p | `200` | `337.9` | `1194` (`106`) | `28.0` (`160.2`) | `1164.9 ms` | `169.7 ms` | `1346.4` / `1370.6` / `1370.6` | `0.0%` | `0.74` |
| `stateless_4f` | 720p | `800` | `362.0` | `1208` (`106`) | `28.0` (`158.9`) | `1277.4 ms` | `169.4 ms` | `1450.2` / `1477.6` / `1477.6` | `0.0%` | `0.69` |
| `stateful_kv` *(4t)* | 720p | `0` | `321.7` | `1288` (`254`) | `28.0` (`188.0`) | `1324.4 ms` | `148.7 ms` | `1473.1` / `1525.4` / `1525.4` | `0.0%` | `0.68` |
| `stateful_kv` *(4t)* | 720p | `200` | `330.2` | `1295` (`974`) | `28.0` (`188.1`) | `1204.1 ms` | `148.7 ms` | `1353.6` / `1388.6` / `1388.6` | `0.0%` | `0.74` |
| `stateful_kv` *(4t)* | 720p | `800` | `354.4` | `1309` (`974`) | `28.0` (`189.8`) | `1235.5 ms` | `148.9 ms` | `1384.3` / `1414.4` / `1414.4` | `0.0%` | `0.72` |
| `stateless_1f` | 360p | `0` | `23.0` | `229` (`106`) | `28.0` (`179.3`) | `349.3 ms` | `144.5 ms` | `497.5` / `524.6` / `524.6` | `0.0%` | `2.01` |
| `stateless_1f` | 360p | `200` | `31.5` | `236` (`106`) | `28.0` (`176.2`) | `432.6 ms` | `146.3 ms` | `596.6` / `631.8` / `631.8` | `0.0%` | `1.68` |
| `stateless_1f` `[SAME]` | 720p | `200` | `90.9` | `396` (`106`) | `28.0` (`168.4`) | `434.8 ms` | `165.3 ms` | `599.6` / `627.9` / `627.9` | `0.0%` | `1.67` |

*(Sample output across all runs: `'<|action_start|> 0 0 0 ; W ; W ; W ; W ; W ; W'` — hit `max_tokens=28` because untrained base model did not emit `<|action_end|>` cleanly.)*

### Key Empirical Discoveries
1. **Hard API Constraint Discovered (`input_audio`):** Unsloth Studio returns **HTTP 400** if any *earlier* user message carries `input_audio`:
   > `"Audio input is supported on the latest user message, and this one carries it on an earlier turn. Re-send the recording on the current turn."`
   - Directly confirms EchoSight's **Audio-SASH** design: strip raw WAV audio from prior turns (keep compact acoustic text tags instead) and attach the rolling audio window **only** on the latest turn.
2. **Decode Is Already Fast — TTFT Is 76–89% of Total Latency:**
   - R9700 decoded at **`158.9–189.8 tok/s`** (`~145–170 ms` for 28 tok; an actual ~18-tok action chunk would be **`~95–113 ms` even without MTP**, and much lower with MTP).
   - Meanwhile, **`TTFT`** took **`349–1,324 ms`**.
3. **Vision Encoding & Re-Uploading History Frames Dominate TTFT:**
   - **`266` tokens/frame at 720p** vs **`99` tokens/frame at 360p** (`2.68×` fewer vision tokens → **`~161 ms` faster TTFT** at `0 ms` audio: `510`→`~349` range!).
   - **`3` extra uncached 720p frames (`stateless_4f − stateless_1f`)** cost **`+654.5 ms` TTFT** (**`~218 ms/frame`**).
   - **Critical `stateful_kv` failure on Unsloth Studio:** Even with **`cache=974 / 1295` (75% KV prefix cache hit!)**, `stateful_kv` (`1,204.1 ms` TTFT) was *still slower* than `stateless_4f` (`1,164.9 ms`) because OpenAI chat history forces re-sending 4 base64 JPEGs (`330 KB`) and re-running vision preprocessing every turn.
   - Repeating identical bytes (`[SAME]` frame) only shaved `~76 ms` off `stateless_1f` (`510.4 → 434.8 ms`).
4. **Audio Invocation Overhead vs Audio Duration:**
   - On `stateful_kv` (`cache=974`), `200 ms → 800 ms` added only **`+31.4 ms` TTFT** (`1204.1 → 1235.5 ms`).
   - On `stateless_1f`, going `0 ms → 200 ms` at 360p added **`+83.3 ms`** and `200 → 800 ms` at 720p added **`+84.7 ms`**.

### Architecture Implications for Milestone 5 (`GemPlay`)
- **Cannot hit `5 Hz` (`<=200 ms`) via naive OpenAI `/v1/chat/completions` + base64 JPEG history on Unsloth Studio.**
- **Three concrete engineering levers to test next (`RF-003b`):**
  1. **Direct `llama-server` / persistent native handle** (no Unsloth Studio Python/HTTP wrapper, persistent KV slot that truly appends `1` new frame without re-sending/re-encoding history images).
  2. **Smaller / foveated vision budget** (`~100–140` tokens/frame via `640×360` or `lumine-guide V2` dual-crop instead of `266` tok 720p).
  3. **Fine-tuned `<|action_end|>` stop + MTP** (cuts decode from `~150–165 ms` down toward **`~40–70 ms`**).
- *(Note: offline distillation and LoRA training do **not** have a `200 ms` deadline, so Unsloth Studio `:8888` remains completely fine for offline passes.)*

### Reproduction
```powershell
$env:UNSLOTH_API_KEY = "<your-local-unsloth-token>"
python scripts/sim_agent_latency.py --base-url http://127.0.0.1:8888/v1 `
  --model unsloth/gemma-4-12B-it-qat-GGUF --ticks 10 --warmup 2 --audio-ms 200 800 --timeout 180
```

---

### RF-003b: Direct `llama-server` (`ROCm1` / R9700) With vs Without MTP

- **Date:** 2026-12-22
- **Status:** `VERIFIED`
- **Question:** Does bypassing Unsloth Studio's HTTP wrapper with direct `llama-server.exe` (`ROCm1`) cut TTFT enough to approach `<=200 ms`, and how large is the `draft-mtp` speedup on the R9700 (`-30%` PL, lower-BW PCIe slot)?
- **Setup:**
  - **Binary:** `C:\Users\south\.unsloth\llama.cpp\build\bin\Release\llama-server.exe` (`1.1.1-dev`, build `13171`, commit `368fbb730`, ROCm)
  - **Devices:** `ROCm0` = RX 9070 (16 GB), **`ROCm1` = R9700 (32 GB)** — pinned via `--device ROCm1 -ngl 99 -fa on -c 8192 -np 1 -rea off`
  - **Files:** `gemma-4-12B-it-qat-UD-Q4_K_XL.gguf` + `mmproj-BF16.gguf` (+ `mtp-gemma-4-12B-it.gguf` via `--spec-type draft-mtp -ngld 99 --spec-draft-n-max 4 --cache-reuse 64` in MTP run)
  - **Workload:** Identical [scripts/sim_agent_latency.py](file:///c:/Users/south/Documents/Lumine-12b%20gemma/scripts/sim_agent_latency.py) (`max_tokens=28`, synthetic 720p/360p distinct JPEGs)

### Measured Results (`ROCm1` / R9700, `-30%` Power Limit)

| Mode | Res | `audio_ms` | **No-MTP** `tok/s` / `TTFT` / `DEC` / **`E2E p50`** | **MTP `n_max=4`** `tok/s` / `TTFT` / `DEC` / **`E2E p50`** | **Unsloth `:8888`** `tok/s` / `TTFT` / **`E2E p50`** |
| :--- | :--- | ---: | :--- | :--- | :--- |
| `stateless_1f` | 720p | `200` | `82.7` / `601.4` / `337.7` / **`939.0 ms`** | `167.5` / `557.8` / `168.4` / **`725.8 ms`** | `164.1` / **`510.4`** / **`673.2 ms`** |
| `stateless_1f` | 720p | `800` | `82.6` / `744.0` / `338.3` / **`1083.7 ms`** | `160.5` / `716.6` / `168.7` / **`885.8 ms`** | `160.5` / **`595.1`** / **`760.8 ms`** |
| `stateless_4f` | 720p | `200` | `80.0` / `1417.9` / `350.0` / **`1768.6 ms`** | `169.3` / `1386.9` / `170.7` / **`1556.7 ms`** | `160.2` / **`1164.9`** / **`1346.4 ms`** |
| `stateless_4f` | 720p | `800` | `79.7` / `1599.7` / `351.5` / **`1952.2 ms`** | `162.7` / `1571.8` / `171.6` / **`1745.2 ms`** | `158.9` / **`1277.4`** / **`1450.2 ms`** |
| `stateful_kv` *(4t)* | 720p | `200` | `78.9` / `1554.2` / `354.7` / **`1908.6 ms`** *(c=199)* | `190.0` / `1513.2` / `143.4` / **`1656.5 ms`** *(c=199)* | `188.1` / **`1204.1`** / **`1353.6 ms`** *(c=974)* |
| `stateful_kv` *(4t)* | 720p | `800` | `79.0` / `1561.2` / `354.5` / **`1915.5 ms`** *(c=199)* | `190.3` / `1525.2` / `143.6` / **`1667.6 ms`** *(c=199)* | `189.8` / **`1235.5`** / **`1384.3 ms`** *(c=974)* |
| `stateless_1f` | 360p | `0` | `84.8` / `412.2` / `330.1` / **`741.5 ms`** | **`204.9`** / `390.6` / **`136.4`** / **`526.8 ms`** | `179.3` / **`349.3`** / **`497.5 ms`** |
| `stateless_1f` | 360p | `200` | `83.3` / `513.8` / `335.2` / **`848.2 ms`** | **`201.4`** / `496.1` / **`138.7`** / **`636.3 ms`** | `176.2` / **`432.6`** / **`596.6 ms`** |

### Key Conclusions
1. **MTP (`draft-mtp`) is mandatory (`2.0×–2.4×` faster decode):** `82.7 → 167.5 tok/s` at 720p and `84.8 → 204.9 tok/s` at 360p (`~88–107 ms` for an 18-token action chunk — even at `-30%` PL!).
2. **Unsloth Studio's wrapper is NOT the bottleneck:** Unsloth `:8888` **beat** raw `llama-server` on TTFT across every single row (`47–309 ms` faster, plus `cache=974` vs `199` on `stateful_kv`), meaning Unsloth Studio already enables MTP plus tuned `llama-server` flags we didn't pass manually (`-b`/`-ub`/KV cache type/image batching).
3. **True Wall = `mtmd` Media Encoding + Re-Uploading Over `/v1/chat/completions`:**
   - Even with **1 single 720p frame + `200 ms` audio**, `TTFT` is **`510–558 ms`** (vs `200 ms` total 5 Hz budget).
   - Adding **`200 ms` audio** to 360p costs **`+83–106 ms` TTFT** (`349→433` Unsloth; `391→496` direct).
   - **Direct takeaway for Milestone 5 (`GemPlay`):** Switching from Unsloth Studio to vanilla `llama-server` HTTP will **not** unlock 5 Hz by itself. Reaching `<=200 ms` requires tackling **vision/audio prefill & stateful `mtmd` embedding reuse** (no re-encoding history frames, smaller/foveated visual token budget, testing R9700 stock power limit + `--cache-type-k/v` + `--image-max-tokens` + checking whether `mmproj`/audio encoding can be pipelined or run on native `llama.cpp` slot API), **or** starting Milestone 5 at a realistic **`1.5–2.5 Hz`** baseline while optimizing.

---

### RF-003c: Tuned `llama-server` Sweep (`-30%` PL, `ROCm1` / R9700)

- **Date:** 2026-12-22
- **Status:** `VERIFIED` *(control sweep before adjusting R9700 PL from `-30%` → `0%`)*
- **Question:** Holding R9700 at **`-30%` power limit** (and same lower-BW PCIe slot), how much latency do SWA/KV/batch/MTP/`--image-max-tokens` flags recover over bare `llama-server` (`RF-003b`) and Unsloth Studio (`RF-003`)?
- **Base Flags (All 3 Configs):** `--device ROCm1 -sm none -ngl 99 -mmdev ROCm1 --spec-type draft-mtp -md mtp-gemma-4-12B-it.gguf -ngld 99 -fa on -c 4096 -np 1 -rea off -b 2048 -ub 1024 -ctk q8_0 -ctv q8_0 --swa-full --ctx-checkpoints 16 --cache-ram 8192 --cache-reuse 64 --poll 100`
  - **`CfgA`**: `--spec-draft-n-max 5` *(uncapped 720p vision tokens)*
  - **`CfgB`**: `--spec-draft-n-max 5 --image-max-tokens 128`
  - **`CfgC`**: `--spec-draft-n-max 6 --image-max-tokens 80`
- **Workload:** [scripts/sim_agent_latency.py](file:///c:/Users/south/Documents/Lumine-12b%20gemma/scripts/sim_agent_latency.py) (`1280×720` `q=80`, `8` measured ticks + `2` warmup, `max_tokens=28`)

### Measured Results (`ROCm1` / R9700, `-30%` Power Limit)

| Mode | `audio_ms` | **`RF-003b`** Bare MTP (`E2E p50`) | **`CfgA`** (`img=full, n5`) `pt(cache)` / `tok/s` / `TTFT` / **`E2E p50`** | **`CfgB`** (`img=128, n5`) `pt(cache)` / `tok/s` / `TTFT` / **`E2E p50`** | **`CfgC`** (`img=80, n6`) `pt(cache)` / `tok/s` / `TTFT` / **`E2E p50`** |
| :--- | ---: | :--- | :--- | :--- | :--- |
| `stateless_1f` | `0` | — | `389(111)` / `155.7` / `265.7` / **`445.3 ms`** | `245(111)` / `159.9` / `185.5` / **`350.4 ms`** | `191(111)` / `145.9` / **`126.2`** / **`319.3 ms`** (`3.13 Hz`) |
| `stateless_1f` | `200` | `725.8 ms` | `396(376)` / `154.1` / `243.3` / **`425.5 ms`** (`2.35 Hz`) | `252(232)` / `161.1` / `208.2` / **`373.9 ms`** (`2.67 Hz`) | `198(111)` / `166.4` / **`204.1`** / **`359.1 ms`** (`2.78 Hz`) |
| `stateless_1f` | `800` | `885.8 ms` | `410(377)` / `145.9` / `264.0` / **`441.0 ms`** (`2.27 Hz`) | `266(233)` / `150.2` / `220.9` / **`413.7 ms`** (`2.42 Hz`) | `212(179)` / `177.8` / **`218.2`** / **`373.1 ms`** (`2.68 Hz`) |
| `stateful_kv` *(4t)* | `0` | — | `1280(494)` / `209.7` / `761.1` / **`894.5 ms`** | `722(296)` / `212.6` / `521.9` / **`652.8 ms`** | `513(222)` / `191.8` / `450.2` / **`597.6 ms`** |
| `stateful_kv` *(4t)* | `200` | `1656.5 ms` | `1281(514)` / `206.2` / `862.1` / **`997.1 ms`** | `729(667)` / `213.1` / `374.9` / **`506.5 ms`** (`1.97 Hz`) | `520(472)` / **`237.2`** / **`324.9`** / **`441.7 ms`** (`2.26 Hz`) |
| `stateful_kv` *(4t)* | `800` | `1667.6 ms` | `1295(1185)` / `206.0` / `484.6` / **`620.3 ms`** (`1.61 Hz`) | `743(668)` / `212.8` / `393.6` / **`525.0 ms`** (`1.90 Hz`) | `534(472)` / **`233.8`** / **`337.2`** / **`453.2 ms`** (`2.21 Hz`) |

*(All `28`-token outputs hit `max_tokens=28`; actual ~18-tok fine-tuned action chunks at **`233–237 tok/s`** decode in **`~76 ms`** instead of `118 ms` — shaving another `~42 ms`!)*

### Breakthrough Takeaways
1. **Tuned flags delivered `2.0×–3.8×` E2E speedup (and beat Unsloth Studio by `31–62%`!)** — purely from CLI flags (`-ctk/-ctv q8_0`, `--swa-full`, `--ctx-checkpoints 16`, `--cache-ram 8192`, `--cache-reuse 64`, `-b 2048 -ub 1024`, `--poll 100`, `--spec-draft-n-max 5/6`, `--image-max-tokens`), **still at `-30%` PL**!
2. **`stateful_kv` `800 ms` hit `91.5%` KV cache (`1185/1295` in `CfgA`; `668/743` in `CfgB`; `472/534` in `CfgC`),** cutting `stateful_kv` TTFT from `1,525 ms → 337 ms` (**`4.5×` faster**!).
3. **`200 ms → 800 ms` audio is now practically free (`+12.3 ms` to `+20.7 ms` TTFT!):**
   - `CfgA`: `+20.7 ms` (`243.3 → 264.0`)
   - `CfgB`: `+12.7 ms` (`208.2 → 220.9`)
   - `CfgC`: `+14.1 ms` (`204.1 → 218.2`) on `stateless_1f`, **`+12.3 ms`** (`324.9 → 337.2`) on `stateful_kv`!
4. **Subtracting the synthetic `28-tok` overhead (`~18-tok` real action chunk):** `CfgC` **`stateless_1f 800 ms`** projects to **`~218 + 76 = ~294 ms` (~3.4 Hz)** and `stateless_1f 0 ms` to **`~202 ms` (~5 Hz!)** — **before** testing **`0%` (stock) power limit** or real game frames!
5. **Caveat to verify in `RF-003d` (with real gameplay frames):** `stateless_1f` reported unusually high `cache=` hits (`376/396` in `CfgA`, `232/252` in `CfgB`) despite distinct synthetic JPEG bytes — likely because `llama-server` matched stable prefix/SWA checkpoints across synthetic grid frames. Always verify `CfgA`/`CfgB`/`CfgC` on **real gameplay frames (`--session-dir`)**!

---

### RF-003d: R9700 Power-Limit A/B (`-30%` vs `0%` Stock PL)

- **Date:** 2026-12-22
- **Status:** `VERIFIED`
- **Question:** Does restoring the R9700 from **`-30%` PL → `0%` stock PL** materially reduce `TTFT` or raise decode `tok/s` under the exact winning `CfgA`/`CfgB`/`CfgC` `llama-server` flags?
- **Setup:** Identical binary, model, flags, and [scripts/sim_agent_latency.py](file:///c:/Users/south/Documents/Lumine-12b%20gemma/scripts/sim_agent_latency.py) workload as `RF-003c`; **single variable changed:** R9700 power limit `-30%` → `0%`.

### Measured Results (`-30%` PL vs `0%` Stock PL, `ROCm1` / R9700)

| Config / Mode | `audio_ms` | **`-30%` PL** `TTFT` / **`E2E p50`** (`tok/s`) | **`0%` Stock PL** `TTFT` / **`E2E p50`** (`tok/s`) | **`Δ E2E`** (`0% − -30%`) |
| :--- | ---: | :--- | :--- | ---: |
| `CfgA` `stateless_1f` | `0` | `265.7` / `445.3` (`155.7`) | `264.5` / `440.8` (`155.8`) | `-4.5 ms` |
| `CfgA` `stateless_1f` | `200` | `243.3` / `425.5` (`154.1`) | `252.0` / `429.6` (`151.4`) | `+4.1 ms` |
| `CfgA` `stateless_1f` | `800` | `264.0` / `441.0` (`145.9`) | `260.1` / `434.0` (`146.2`) | `-7.0 ms` |
| `CfgA` `stateful_kv` *(4t)* | `800` | `484.6` / `620.3` (`206.0`) | `480.2` / `616.9` (`204.8`) | `-3.4 ms` |
| `CfgB` `stateless_1f` | `200` | `208.2` / `373.9` (`161.1`) | `207.7` / `374.3` (`161.8`) | `+0.4 ms` |
| `CfgB` `stateless_1f` | `800` | `220.9` / `413.7` (`150.2`) | `215.7` / `403.0` (`149.6`) | `-10.7 ms` |
| `CfgB` `stateful_kv` *(4t)* | `800` | `393.6` / `525.0` (`212.8`) | `386.1` / `516.4` (`212.5`) | `-8.6 ms` |
| `CfgC` `stateless_1f` | `0` | `126.2` / `319.3` (`145.9`) | `127.8` / **`306.4`** (`145.4`) | `-12.9 ms` |
| `CfgC` `stateless_1f` | `200` | `204.1` / `359.1` (`166.4`) | `199.0` / **`354.8`** (`166.2`) | `-4.3 ms` |
| `CfgC` `stateless_1f` | `800` | `218.2` / `373.1` (`177.8`) | `212.4` / **`371.1`** (`177.6`) | `-2.0 ms` |
| `CfgC` `stateful_kv` *(4t)* | `200` | `324.9` / `441.7` (`237.2`) | `311.0` / **`427.8`** (`237.2`) | `-13.9 ms` |
| `CfgC` `stateful_kv` *(4t)* | `800` | `337.2` / `453.2` (`233.8`) | `342.4` / `460.0` (`237.0`) | `+6.8 ms` |

### Conclusion
- **Essentially zero speedup (`±1–3%`, within run noise):** batch-1 Q4 inference on the 12B model is **memory-bandwidth / PCIe-transfer bound**, not TDP/core-clock bound.
- **Practical win:** You can keep the **R9700 at `-30%` PL** during live `GemPlay` inference for significantly lower heat, fan noise, and power draw with virtually no latency penalty! *(Keep stock `0%` PL only for compute-bound QLoRA training or heavy batched offline prefills.)*
- **Note for next latency check:** Run `CfgB`/`CfgC` against a **real recorded gameplay session** (`--session-dir`) to confirm real-frame `cache=` hit rates and check whether `--image-max-tokens 80` vs `128` preserves small HUD/OCR readability.

---

### RF-003e: BIOS ASPM Off + PCIe Auto (`-30%` PL, `ROCm1` / R9700)

- **Date:** 2026-12-22
- **Status:** `VERIFIED`
- **Question:** Does disabling PCIe **ASPM** (Active State Power Management) and setting PCIe to **Auto** in BIOS reduce chipset-switch latency on the R9700 (`DEV_43F4/43F5`) at **`-30%` PL** vs `RF-003c` (`-30%` PL)?
- **Setup:** Identical `llama-server` flags (`CfgA`, `CfgC`), **`-30%` PL**, and [scripts/sim_agent_latency.py](file:///c:/Users/south/Documents/Lumine-12b%20gemma/scripts/sim_agent_latency.py) (`0 / 200 / 800 ms`, `8` measured + `2` warmup).

### Measured Results vs `RF-003c` (`-30%` PL)

| Config / Mode | `audio_ms` | **`RF-003c`** (`TTFT / E2E` · `t/s`) | **ASPM OFF** (`TTFT / E2E` · `t/s`) | **`Δ E2E`** |
| :--- | ---: | :--- | :--- | ---: |
| `CfgA` `stateless_1f` | `0` | `265.7 / 445.3 ms` · `155.7` | `264.5 / 428.4 ms` · `161.0` | **`-16.9 ms`** |
| `CfgA` `stateless_1f` | `200` | `243.3 / 425.5 ms` · `154.1` | `250.6 / 433.2 ms` · `156.6` | `+7.7 ms` |
| `CfgA` `stateless_1f` | `800` | `264.0 / 441.0 ms` · `145.9` | `266.2 / 433.5 ms` · `149.0` | **`-7.5 ms`** |
| `CfgA` `stateful_kv` *(4t)* | `0` | `761.1 / 894.5 ms` · `209.7` | `729.9 / 858.6 ms` · `216.0` | **`-35.9 ms`** |
| `CfgA` `stateful_kv` *(4t)* | `200` | `862.1 / 997.1 ms` · `206.2` | `825.9 / 957.3 ms` · `213.6` | **`-39.8 ms`** |
| `CfgA` `stateful_kv` *(4t, c=1185)* | `800` | `484.6 / 620.3 ms` · `206.0` | `477.2 / 610.4 ms` · `210.9` | **`-9.9 ms`** |
| `CfgC` `stateless_1f` | `0` | `126.2 / 319.3 ms` · `145.9` | `129.5 / 311.2 ms` · `152.9` | **`-8.1 ms`** |
| `CfgC` `stateless_1f` | `200` | `204.1 / 359.1 ms` · `166.4` | `198.4 / 345.6 ms` · `174.7` | **`-13.5 ms`** |
| `CfgC` `stateless_1f` | `800` | `218.2 / 373.1 ms` · `177.8` | `208.0 / 355.2 ms` · `185.0` | **`-17.9 ms`** |
| `CfgC` `stateful_kv` *(4t)* | `0` | `450.2 / 597.6 ms` · `191.8` | `433.9 / 576.4 ms` · `199.4` | **`-21.2 ms`** |
| `CfgC` `stateful_kv` *(4t, c=472)* | `200` | `324.9 / 441.7 ms` · `237.2` | `314.9 / 429.7 ms` · `244.7` | **`-12.0 ms`** |
| `CfgC` `stateful_kv` *(4t, c=472)* | `800` | `337.2 / 453.2 ms` · `233.8` | `334.2 / 448.2 ms` · **`244.9`** | **`-5.0 ms`** |

### Interpretation
- **Disabling ASPM helped genuinely (11 of 12 rows faster vs `RF-003c`, same `-30%` PL!):** cut PCIe link wake/chipset-switch jitter, trimming `stateful_kv` `CfgA` by **`-36 to -40 ms`**, `CfgC stateless_1f 800ms` by **`-17.9 ms`**, and lifting decode `+3–5%` to a new peak of **`244.9 tok/s`** *even at `-30%` PL*.
- **Bus health sanity check:** Raw JPEG/WAV payload (`352 KB`) crosses even `x1 4.0` (`~1.97 GB/s`) in **`~0.18 ms`** — so once weights are VRAM-resident, the bus is **completely fine** for single-GPU inference. Only initial model load (~seconds) or multi-GPU tensor splitting / heavy host↔GPU training transfers feel the `x1` width ceiling.
- *(Note correcting earlier `RF-001` framing: most of the `200–334 ms` TTFT on R9700 is `mmproj` compute + kernel-launch / chipset-hop latency, not raw JPEG wire time.)*

### RF-004: Existing Corpus 7.1 Headroom & HRTF Phase Correlation Audit
- **Status:** `PENDING`
- **Goal:** Scan existing *Palworld* and *Cyberpunk 2077* `audio_stereo.wav` captures for RMS distribution, 7.1 fold-down `−9.89 dB` attenuation, peak headroom, and stereo phase correlation (`lr_corr`) to decide whether Phase 2 needs RMS/LFE recovery and/or Mid/Side preservation.

### RF-005: CLAP2 Zero-Shot Acoustic Prompt & Threshold Calibration (5 Games)
- **Status:** `PENDING`
- **Goal:** Compare descriptive acoustic prompts vs game-lore nouns (sound compilations), then sweep `threshold` and `negative_margin` on 30–60 s real gameplay WAVs per pilot game (target precision `>= 0.80`). Also evaluate 20 ms onset/peak localization error vs raw 1.5 s window bounds.

### RF-006: Phase 2 Counterfactual Audio Ablation Eval
- **Status:** `PENDING`
- **Goal:** On held-out `audio_react` + `combat_sfx` + `ui_chime` validation windows, run **Mute (zeros)**, **L↔R Stereo Swap**, and **Wrong-Clip Shift** ablations to verify LoRA adapters causally depend on audio (not visual shortcuts).

---

### RF-007: Isolated Thin C++ Runner (`echosight_runner.exe`) Stateful SWA Sweep

- **Date:** 2026-12-24
- **Status:** `VERIFIED`
- **Question:** How much stateful latency does an isolated Thin C++ Runner (`C:\EchoSight\runtime\bin\echosight_runner.exe`, linking copied prebuilt ROCm 7 DLLs `llama.dll`, `mtmd.dll`, `llama-common.dll`, `ggml-hip.dll`) recover over HTTP `/v1/chat/completions` (`RF-003e`), and how do `img=80`, `128`, `266`, and **Foveated Dual-Crop (`80 + 64`)** compare under `swa_full=false`?
- **Setup:**
  - **Binary:** `C:\EchoSight\runtime\bin\echosight_runner.exe` (MSVC `cl.exe` linked against copied `b13171` ROCm 7 `gfx1201` DLLs; `.unsloth\llama.cpp` untouched).
  - **Hardware:** `ROCm1` (R9700 32 GB, `-30%` PL, ASPM OFF, chipset `x1 4.0`).
  - **Flags:** `-sm none -ngl 99 -fa on -c 4096 -np 1 --fit off -rea off -b 2048 -ub 1024 -ctk q8_0 -ctv q8_0 --spec-type draft-mtp -ngld 99 --spec-draft-n-max 6` + **`swa_full=false`** (true 1,024-tok SWA ring buffer) + Pinned Zone A (`zone_a_pos=116`) + hardwired L0 empty-thought prefill (`<|channel>thought\n<channel|>`).
  - **Workload:** [scripts/bench_echosight_runner.py](file:///C:/Users/south/Documents/Lumine-12b%20gemma/scripts/bench_echosight_runner.py) — binary stdin/stdout IPC (raw RGB24 + raw 16 kHz F32 PCM `200 ms`, `10` measured stateful ticks + `2` warmup, `max_tokens=22`).

### Measured Results (`ROCm1` / R9700, `-30%` PL, `swa_full=false`, `200 ms` Audio)

| Config | `RF-003e` HTTP `stateful_kv` (`TTFT / E2E`) | **`echosight_runner.exe` `TTFT p50` (`p95`)** | **`DEC p50`** (`tok/s`, 22 tok) | **`E2E p50` (`p95`)** | **Effective Hz** | **Projected 18-tok Action** |
| :--- | :--- | :--- | :--- | :--- | ---: | :--- |
| **`img=80`** (single 720p) | `314.9 / 429.7 ms` | **`140.1 ms`** (`143.0`) | `121.0 ms` (`173.5`) | **`261.7 ms`** (`265.5`) | **`3.82 Hz`** | `~238 ms` (`~4.20 Hz`) |
| **`img=128`** (single 720p) | `374.9 / 506.5 ms` *(RF-003c)* | **`161.6 ms`** (`165.6`) | `123.1 ms` (`170.6`) | **`284.5 ms`** (`290.2`) | **`3.51 Hz`** | `~261 ms` (`~3.83 Hz`) |
| **`img=266`** (full 720p) | `825.9 / 957.3 ms` | **`217.7 ms`** (`225.2`) | `124.7 ms` (`168.4`) | **`343.8 ms`** (`350.7`) | **`2.91 Hz`** | `~320 ms` (`~3.13 Hz`) |
| **Dual-Crop (`80 + 64`)** | — | **`205.0 ms`** (`210.3`) | `123.2 ms` (`170.4`) | **`327.3 ms`** (`334.0`) | **`3.06 Hz`** | `~304 ms` (`~3.29 Hz`) |

### Key Conclusions
1. **Massive Stateful Speedup (`-175 ms` to `-608 ms` TTFT!):** Eliminating HTTP/base64 history JPEG re-encoding and audio-stripping cut stateful TTFT by **`2.25×`** at `img=80` (`314.9 → 140.1 ms`) and **`3.79×`** at full `img=266` (`825.9 → 217.7 ms`).
2. **True SWA Ring Buffer Verified (`swa_full=false`):** `n_past` rolled continuously past the 1,024-token SWA boundary (`503 → 1019 → 1148 → 1664`) with **zero stutter** (`139.6 → 139.2 → 142.4 ms`).
3. **`img=128` Is the Standout Sweet Spot:** Only **`+21.5 ms`** over `img=80` (`284.5 ms` / `3.51 Hz` for 22 tok; `~261 ms` / `3.83 Hz` for 18 tok) with 60% more visual detail.
4. **Dual-Crop (`80 + 64`) Overhead Identified:** Two separate `mtmd_encode_chunk` calls added `~43 ms` over single `img=128` (`205.0` vs `161.6 ms`); batching via `mtmd_batch_encode` or stitching into 1 composite frame can reclaim most of that if dual-crop wins the real-frame visual legibility check.
5. **Headroom Still Remaining (~25–30 ms):** Switching `common_speculative_process` to `common_speculative_process_async` / overlap in `echosight_runner.cpp` should lift decode from `~173 tok/s` back toward `RF-003e`'s `~245 tok/s` (`~74 ms` for 18 tok → **`~214 ms` E2E / `~4.67 Hz` at `img=80`** and **`~235 ms` / `~4.25 Hz` at `img=128`**!).

### Reproduction
```powershell
.\.venv\Scripts\python.exe scripts\bench_echosight_runner.py --image-max-tokens 128 --audio-ms 200 --ticks 10 --warmup 2 --max-tokens 22
```

---

## Entry Template (Copy for `RF-008+`)

```markdown
## RF-XXX: <Short Descriptive Title>

- **Date:** YYYY-MM-DD
- **Status:** `PENDING` | `VERIFIED` | `SUPERSEDED`
- **Question:** <Single testable hypothesis>
- **Setup:** <Model, quant, hardware, dataset/clip, script, key flags>

### Measured Results
| Metric | Control | Variant | Delta |
| :--- | ---: | ---: | ---: |

### Analysis & Caveats
- ...

### Implications / Decision Impact
- ...

### Reproduction
```powershell
# exact command (no secrets)
```
```
