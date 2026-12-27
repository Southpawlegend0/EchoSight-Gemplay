# EchoSight // GemPlay: Fine-Tuning, Merging & Quantization Plan

A 4-phase training, latency-adaptation, and quantization roadmap tailored to **EchoSight // GemPlay (`v0.6.4`)** on an **AMD Radeon AI PRO R9700 (32 GB VRAM, `ROCm1`, `-30%` PL, ASPM OFF)** and **Gemma 4 12B Unified**.

> **Repo Status Alignment (`v0.6.4`):**
> * **Active in code today:** `12+` hrs raw gameplay across 5 single-player titles (`Palworld`, `Cyberpunk 2077`, `Dying Light: The Beast`, `Schedule I`, `Portal 2`); `echosight_runner.exe` (`swa_full=false`, `n_ctx=16384`, `-fa on`, `q8_0` KV, `draft-mtp n6`, `L0` empty-thought prefill); 5-slot plain-text header (`[THREAT CTRL CUR AUD THINK]`) with `L0`/`L1`/`L2` budgets (`0 / 32 / 80` tok); byte-for-byte unified compact `GameProfile` **Zone A** across `format_dataset.py` and `agent_service.py`; causal `t-1` action lagging; `4:4:4` JPEG capture & `--jpeg-chroma` filtering; `--val-ratio` per-game whole-session holdout splitting; `--stride-jitter` latency-adapted formatting; smooth `>200 ms` `SendInput` overrun decay; live `draft_acc` / `draft_tot` / `decode_ms` JSONL telemetry; hardened Colab BF16 LoRA notebook (`notebooks/train_gemma4_stateful_lora.ipynb`); and `152` passing tests.
> * **Explicitly deferred/skipped:** `<unused*>` special token registries and `L3` reasoning tiers.
> * **Planned roadmap items (*not yet in code*):** offline runner evaluation script (`scripts/eval_stateful_offline.py`), Milestone 5 one-key DAgger takeover, two-phase `L1`/`L2` thought capping in `echosight_runner.cpp`, persistent `MEM:` scratchpad + `[COMPACT_MEM]` + `SEED` IPC + `ARB:` hints, and `k1..k6` top-2 logit-margin export in `echosight_runner.cpp` for Calibrated-Confidence Cascade (CCC).

---

## Realistic Latency Targets & Single-GPU Adaptations (`RF-007` / `RF-008`)

Measured on R9700 (`ROCm1`, `-30%` PL, ASPM OFF) with `unsloth/gemma-4-12B-it-qat-GGUF` (`UD-Q4_K_XL` + `mmproj-BF16` + `mtp-gemma-4-12B-it`, `200 ms` audio, `max_tokens=22`):

| Model | `img` (`ptok`) | `TTFT p50` | `DEC p50` (`tok/s`) | `E2E p50` (`Hz`) | Notes |
| :--- | :--- | ---: | :--- | :--- | :--- |
| **Gemma 4 12B Unified** | `192` (`219`) | `184.9 ms` | `122.4 ms` (`171.6`) | **`307.7 ms` (`3.25 Hz`)** | HUD-legible sweet spot (`335 ms` / `2.98 Hz` median across `-c 16384`) |
| **Gemma 4 12B Unified** | `128` (`159`) | `161.6 ms` | `123.1 ms` (`170.6`) | **`284.5 ms` (`3.51 Hz`)** | Minor digit slips on base (`95 → 56`); candidate after LoRA/vision tuning |
| **Gemma 4 12B Unified** | `80` (`111`) | `140.1 ms` | `121.0 ms` (`173.5`) | **`261.7 ms` (`3.82 Hz`)** | Fastest floor (`~238 ms` / `4.20 Hz` est. at 18 tok); base hallucinates HUD digits |
| **Gemma 4 E4B** | `192` (`219`) | `96.0 ms` | `78.7 ms` (`266.9`) | **`174.4 ms` (`5.73 Hz`)** | Hits **5+ Hz (`<=200 ms`)** today |
| **Gemma 4 E4B** | `128` (`159`) | `81.3 ms` | `78.4 ms` (`267.8`) | **`159.7 ms` (`6.26 Hz`)** | Widens `n_swa=512` from `2.1` → `2.8` frames |

### Adapting to the Single-GPU 12B Latency Floor (`~3.0–3.3 Hz`)
ByteDance Seed's Lumine recipe assumes multi-GPU cluster serving at strict `5 Hz` (`<=200 ms`). On a single consumer R9700, Gemma 4 12B at HUD-legible `img=192` hits a physical **`~308–373 ms` (`~3.0–3.3 Hz`)** floor. Rather than pretending 12B runs at 5 Hz, EchoSight `v0.6.4` adapts on three fronts while keeping the `5 Hz` raw capture & `k1..k6` schema untouched:
1. **Variable-Stride SWA Training (`format_dataset.py --stride-jitter 0.45`):** Mixes `200 ms` (`stride=1`) and `400 ms` (`stride=2`) steps inside training trajectories (`~290 ms` / `~3.45 Hz` average) so Gemma 4's SWA layers see realistic `~300–375 ms` inter-frame motion instead of treating live jumps as `1.7×` too fast. Hard guards prevent consecutive skips (`max gap = 400 ms`) and never drop trajectory starts, distilled `has_thought` turns, threat transitions, or cursor/menu transitions.
2. **Smooth `>200 ms` Action-Chunk Overrun Decay (`agent_service.py`):** When inference takes `>200 ms`, `_ActionChunkPlayer` holds only keys sustained across both `k5` and `k6` (releasing single-slice `k6` taps cleanly) and decays mouse `dX/dY` by `0.5× → 0` per 33 ms sub-tick rather than stuttering to a dead stop.
3. **Wall-Clock `dt`-Aware CPU Arbiter (`arbiter.py`):** `DeterministicArbiter` already drives all threat decay, menu-stuck, and cooldown timers from real wall-clock `dt` (`obs.t_s`) on CPU, keeping the 5-slot prompt header free of noisy out-of-distribution millisecond tags.

### What Fine-Tuning Can (and Cannot) Speed Up
* **Cannot lower fixed math time per forward pass:** A 12B `Q4` matrix multiply at the same token count takes the same milliseconds before and after LoRA. Fine-tuning alone will **not** drop 12B `img=192` from `308 ms` to `<=200 ms`.
* **Can meaningfully speed up real-world reaction time in 4 ways:**
  1. **Tight, reliable stops (fewer decoded tokens):** Zero-shot models can miss `<|action_end|>` or ramble to `max_tokens=44` (`~250 ms` decode). Fine-tuning reliably terminates at `~18–20` tokens (`~105–120 ms`), cutting `~120–140 ms`/tick over rambling outputs. *(Going shorter than ~18 tok requires a separate Phase 2 action-schema A/B — e.g., RLE key chunks — not silently shrinking `k1..k6`.)*
  2. **Consistent MTP acceptance (`draft_acc / draft_tot`):** Reinforcing the rigid `T0 <|action_start|> dX dY dZ ; k1..k6 <|action_end|>` syntax keeps `draft-mtp n6` acceptance near its steady-state peak (`18/18` in `RF-008`) on varied live actions so decode does not slip toward the `~83 tok/s` no-MTP floor.
  3. **Behavioral reaction latency (ticks-to-react):** Eliminates zero-shot hesitation and unnecessary `L1`/`L2` stalls, teaching tick-0 `L0` audio/visual reflexes (`AUD:SPK_*` snap-turns, immediate dodge/block).
  4. **Lower `img` token viability (TTFT lever):** After diverse multi-game training (especially once vision/audio layers unfreeze at `>=40–50 hrs` / `>=12–15 games` on `4:4:4` captures), 12B *may* read HUDs reliably at `img=128` (`~285 ms` / `3.5 Hz`) or `img=80` (`~238–262 ms` / `3.8–4.2 Hz`).
* **Bottom line:** Plan **12B** for **`~3.0–4.0 Hz`** high-IQ play (primary V1 path). Reserve true **`5+ Hz (<=200 ms)`** targets for **E4B** as a back-pocket latency fallback only if live evals show repeated pure-latency deaths that `12B` (`0%` PL + `img=128` + overrun smoothing) cannot clear.

---

## Phase 1: Baseline Sweep, 10-Hour Distilled BF16 LoRA Pilot & DAgger POC

* **Run a 5-minute R9700 quant & power-limit baseline gate:** Stay on `UD-Q4_K_XL` (QAT) for live zero-shot testing, and measure exact R9700 `TTFT`/`DEC`/`E2E` across `UD-Q4_K_XL`, `Q5_K_M`, `Q6_K`, and `Q8_0` (plus `0%` PL and `img=128` vs `img=192`) via `scripts/bench_echosight_runner.py` before deciding whether E4B warrants pilot compute.
* **Train all LoRAs in BF16 on the standard non-QAT base (`unsloth/gemma-4-12B-it`):** Matches `notebooks/train_gemma4_stateful_lora.ipynb` (`load_in_4bit=False` on Colab **A100 80 GB**, `r=64`, `lora_alpha=64`). BF16 LoRA incurs **zero runtime latency penalty** once merged and exported to GGUF (`q4_k_m` / `UD-Q4_K_XL`), trains faster than 4-bit QLoRA on A100, and produces cleaner merges. *(Note: local 4-bit QLoRA on Windows 11 + R9700 ROCm 7 is secondary/experimental due to Windows ROCm tooling friction; Colab A100 is the primary Phase 1 trainer.)*
* **Keep vision/audio layers frozen during pilot (`FINETUNE_VISION_LAYERS = False`):** Gemma 4 12B is encoder-free (`~35M` linear patch/audio embedders). At `~10–12 hrs` / `5 games` (including legacy `4:2:0` captures), freezing prevents overfitting to 5 art styles and chroma artifacts.
* **10-Hour All-Distilled Pilot SFT (`--val-ratio 0.10 --stride-jitter 0.45`):**
  * **Why 100% distilled beats raw-only:** Teacher distillation supplies **`threat_level` (`T0–T4`)** across the corpus (preventing `T?` target collapse in `DeterministicArbiter`) plus selective `L1`/`L2` `<|channel>thought` traces while keeping routine ticks at fast `L0` (`needs_thought: false`). Spot-check `has_thought` ratio (target ~5–25%) and ~10–15 local-distill rows before packing to guard against chatty or hallucinated teacher thoughts.
  * **Built-in `v0.6.4` training hygiene:** Unified compact `GameProfile` **Zone A** byte-parity (`format_dataset.py` ↔ `agent_service.py`), causal `t-1` action lag, `has_thought` protection from `action_history_masked`, defensive `-100` loss masking on any stray `T?` prefix token, whole-session per-game holdout (`train_trajectories.jsonl` + `val_trajectories.jsonl`), hard Cell 6 assertions (single `<|channel>thought` per turn + HF `processor` image-token count check), mid-run `eval_dataset` (`MAX_EVAL_SAMPLES=200`), and `final_adapter/` + optional `SAVE_MERGED_16BIT` export to Google Drive.
  * **Expected Colab A100 80 GB runtime:** `10 hrs` ≈ `180,000` ticks → `~6,500–8,100` train trajectories (`20` ticks/traj, `GRAD_ACCUM=8` → `~800–1,012` steps/epoch) ≈ **~2.5–4.5 hrs/epoch**. Always run Cell 7 with `SMOKE_TEST=True` (10 steps) first to confirm measured ETA before flipping `SMOKE_TEST=False, AUTO_SHUTDOWN=True`.
* **Post-Pilot Verification & Milestone 5 DAgger POC:**
  1. Build a lightweight offline runner eval script (`scripts/eval_stateful_offline.py`) driving `echosight_runner.exe` over `val_trajectories.jsonl` to score strict parse rate, `k1..k6` F1, `dX/dY` MAE, threat accuracy, `draft_acc / draft_tot`, and `RF-006` audio ablation.
  2. Live-test in *Palworld* with **Log JSONL** enabled (`agent_service.py` now logs `draft_acc`, `draft_tot`, and `decode_ms` automatically).
  3. Wire **Milestone 5 one-key DAgger takeover** (pause `SendInput` → record 10–30 s human recovery tagged `dagger_correction` → resume) and run short continued BF16 LoRA updates on failure-state corrections, preserving the clean Control baseline and changing one variable per A/B run.
  4. Wire two-phase `thought_max_tokens` capping in `echosight_runner.cpp` before turning live `L1`/`L2` reasoning on (preventing mid-thought `max_tokens` truncation from producing `MISS` ticks).

---

## Phase 2: Modular LoRA Merges, Scratchpad Rollout & Grant Proof (15–100 Hours of Data)

* **Scale deliberately (`15 → 100 hrs`):** Use raw-data-first single-variable A/B runs (`format_dataset.py` never mutates raw captures) — testing transition oversampling, `+1`-tick (`+200 ms`) predictive action lookahead, and RLE action-token compression one factor at a time.
* **Train genre-specialist BF16 LoRAs on an identical contract:** Same base model (`gemma-4-12B-it` BF16), unified compact `GameProfile` Zone A (critical so `<key_description>` prevents cross-game keybind interference when merging), `[THREAT CTRL CUR AUD THINK]` header, dropout rates, LoRA rank/alpha scaling, and vision/audio freeze settings.
  * **Unfreezing vision/audio gate:** Keep `FINETUNE_VISION_LAYERS = False` until **`>=40–50 hrs` across `>=12–15` diverse games captured at `4:4:4` chroma** (filtered via `format_dataset.py --jpeg-chroma 444`, which excludes legacy `4:2:0` raw sessions; `v0.6.4` capture and formatter outputs already encode `4:4:4`).
* **Persistent Arbiter Scratchpad (`MEM:`) rollout (V1.5 prerequisite work):**
  * **Prerequisites before training:** Add a teacher synthesis pass to generate `[COMPACT_MEM] → MEM:` (`<=120` tok, 4 fixed lines: `OBJ / STATE / WORLD / LAST`) trajectories from multi-minute sessions, and add a `SEED` / `RSTB_MEM` IPC command to `echosight_runner.cpp` so `MEM:` + 2 keyframes re-seed cleanly after `RSTB` (`15.5–18.4 ms`) when `n_past >= 0.70 * n_ctx` during `dec.is_safe_pause`. Keep `ARB:` soft hints (`ARB: ZOOM=1`, `ARB: PIN`) as a V1.5b follow-up.
  * **General VLM/reasoning replay (5–15%):** Update `StatefulMultimodalCollator` to accept single-turn text/image replay rows (optional audio) so `L1`/`L2` reasoning and HUD OCR stay sharp without relying solely on post-hoc weight mixing.
* **Merge on CPU for `$0` (64 GB system RAM):**
  * **Adapter-space merging first (recommended for same-base LoRAs):** PEFT `add_weighted_adapter` (`linear`, `ties`, `dare_ties`, `dare_linear`) directly on `~0.5–1 GB` adapters — fast, low disk/RAM, zero risk of disturbing frozen multimodal embedders.
  * **`mergekit-yaml --lazy-unpickle` (for SLERP / full-weight merges):** Verify Gemma 4 12B unified config (`tie_word_embeddings: true`) and untouched vision/audio embedders before relying on it (or use a short PyTorch delta-SLERP script targeting LM linear layers only).
  * **Mandatory post-merge gates:** Re-run `eval_stateful_offline.py` for strict parse rate, `k1..k6` F1, `dX/dY` MAE, `draft_acc / draft_tot`, `MEM:` compliance, and (once CCC is active) **re-fit CCC calibration curves** strictly on discrete `k1..k6` tokens inside `L0` (never `dX/dY/dZ` or `;`, and never escalate to `L1`/`L2` during `T2–T4`).
* **Compute grant packaging:** 60-second unedited gameplay clip, Apache 2.0 GitHub repo + `RESEARCH_FINDINGS.md`, pilot LoRA adapter on Hugging Face (zero proprietary game frames), baseline-vs-pilot metrics, offline single-player `SECURITY.md` framing, and a tight compute ask.
  * **NVIDIA GPU grants (CloudRift, Together AI Research Credits):** Directly run the existing PyTorch/Unsloth/FSDP2 stack.
  * **Google TPU Research Cloud (TRC):** Strong option for independent researchers, but budget engineering time to port/validate a **JAX / MaxText / EasyDeL / PyTorch-XLA** multimodal trainer before committing.

---

## Pre-Phase 3 Mandatory Evaluation & Hygiene Gates

Clear **all 5 gates** before funding a Phase 3 cluster run. Each catches a silent failure where training loss looks healthy but live play degrades or slows down:

1. **Session-Level Holdout Split *(Prevents temporal leakage)*:** Adjacent 5 Hz frames (`200 ms` apart) are nearly identical. Hold out **entire recorded play sessions** per game (`format_dataset.py --val-ratio 0.10`), keeping a separate held-out slice for `llama-imatrix` calibration vs. final grading.
2. **`draft_acc / draft_tot` (MTP Acceptance) Tracking *(Protects `2×` decode speed)*:** `echosight_runner.exe` runs `mtp-gemma-4-12B-it.gguf` synchronously (`is_mem_shared=true`, `mtp_overlap=false`), sharing K/V pointers with target layers 46–47. Track `draft_acc / draft_tot` (logged automatically in `agent_service.py` JSONL) after every LoRA, merge, FT, and quant so hidden-state drift never silently collapses decode toward `~83 tok/s`.
3. **`RF-006` Counterfactual Audio Ablation *(Proves causal audio reliance)*:** On held-out `audio_react` / `combat_sfx` windows, run **Mute**, **L↔R Stereo Swap**, and **Wrong-Clip** swaps. If predicted actions barely shift, fix data/loss balancing *before* scaling compute.
4. **`Zone A` & Processor Byte-Parity *(Prevents KV-anchor & patch-grid mismatch)*:** Confirm exact byte-for-byte Zone A parity (`build_stateful_zone_a_prompt`), exact HF `processor` image-token parity (`182` for `864×480` / `266` for `1056×576`), and single `<|channel>thought` channel formatting (enforced in notebook Cell 6).
5. **Vision-Layer Freeze & `4:4:4` Chroma Gate *(Prevents artifact overfitting)*:** Keep `FINETUNE_VISION_LAYERS = False` until **`>=40–50 hrs` across `>=12–15` games filtered to `4:4:4` raw captures** (`format_dataset.py --jpeg-chroma 444`), preserving zero-shot HUD/OCR legibility.

---

## Phase 3: Scaled High-Rank LoRA (`100–200h`) & Unified Full BF16 Fine-Tune (`250–500h`)

At `~245 tok/tick`, `1 hr` = `~4.4M` total tokens (`100 hrs ≈ 440M tok/epoch`, `500 hrs ≈ 2.2B tok/epoch`). **Crucial sparsity caveat:** with `~22` assistant tokens per `~245`-token tick and `35%` action-history dropout, **only ~5.5% of tokens carry cross-entropy loss** (`~48M` supervised tokens across `100h × 2 epochs`, vs. `~240M` across `500h × 2 epochs`).

* **`100–200h` band → High-Rank BF16 LoRA (`r=128/256`) + Unfrozen Vision/Audio Embedders:** Keeps target layers 46–47 closer to base (preserving stock `mtp-gemma-4-12B-it.gguf` acceptance) and avoids representation drift on `<100M` supervised tokens.
* **`250–500h` band → One Unified 1–2 Epoch Full BF16 Fine-Tune:** Justified once supervised token volume is large and a **Gemma 4 `draft-mtp` retraining/distillation recipe** is validated in advance.

**Static memory floor (FP32 AdamW):** `12B × (2B weights + 2B grads + 12B FP32 master/m/v) = ~192 GB` before activations, sharding overhead, or XLA/CUDA buffers.

### Hardware Options & 2-Epoch Estimates

*Includes ~15% overhead for checkpoints and validation; assumes sequence packing and `~35–45%` MFU.*

| Hardware Setup | Combined VRAM/HBM | 100h (2 Epochs) | 500h (2 Epochs) | Est. Cost (100h / 500h) | Fit Notes (FP32 AdamW `192 GB` Floor) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **8× H100 SXM** (Specialist Cloud) | `640 GB` | `~6–7 hrs` | `~30–35 hrs` | `$120–$210` / `$600–$1,050` | Preferred PyTorch/FSDP2 match |
| **8× B200 SXM** (Specialist Cloud) | `1,440 GB` | `~3–3.5 hrs` | `~14–16 hrs` | `$145–$250` / `$670–$1,150` | Fastest turnaround; large activation headroom |
| **TPU v6e-8** (8-chip, On-Demand `$2.70`/chip-hr) | `256 GB` | `~7–8 hrs` | `~36–41 hrs` | `~$150–$175` / `~$780–$885` | **Tight:** only `8 GB/chip` left for activations/XLA |
| **TPU v6e-8** (8-chip, Flex-start `$1.35`/chip-hr) | `256 GB` | `~7–8 hrs` | `~36–41 hrs` | `~$75–$90` / `~$390–$445` | Same tight fit; queued/preemptible (max 7 days) |
| **TPU v6e-16** (16-chip, Flex-start `$1.35`/chip-hr) | `512 GB` | `~3.5–4.5 hrs` | `~18–22 hrs` | `~$75–$95` / `~$390–$475` | Preferred TPU slice for comfortable HBM margin |
| **TPU v6e-4** (4-chip, Flex-start `$1.35`/chip-hr) | `128 GB` | *(>14–16 hrs w/ offload)* | *(>72–82 hrs w/ offload)* | `~$75–$90+` / `~$390–$445+` | **Cannot fit FP32 AdamW** (`128 < 192 GB`); needs Adafactor / BF16+SR / 8-bit AdamW or host offload |

### Mandatory Cluster Execution Rules
* **Data sharding & NVMe sizing:** `500 hrs × 18,000 ticks/hr = 9M ticks` (`~0.6–1.3 TB` at `864×480` JPEG + WAV). Pack into **WebDataset / tar / MDS / Parquet shards** before upload and provision **`>=2 TB` local NVMe**.
* **Replay mix:** Include **5–15% general text/VLM/reasoning data** + **`MEM:` compaction trajectories** to preserve OCR, UI reading, and `L1`/`L2` reasoning.
* **Cluster hygiene:** Rent SXM (NVLink), not PCIe; validate loss-masking and packing on **1 GPU first**; enable gradient checkpointing + resumable optimizer checkpoints; automate upload + shutdown.
* **Two mandatory post-full-FT steps (do NOT skip):**
  1. **Re-export paired `mmproj-BF16.gguf`:** Whenever vision/audio embedders train, stock `mmproj-BF16.gguf` is obsolete — export a fresh paired `mmproj` from the finished checkpoint.
  2. **Re-validate / retrain the MTP drafter (`mtp-gemma-4-12B-it.gguf`):** Measure `draft_acc / draft_tot` immediately; if full FT collapses acceptance under the frozen stock drafter, distill/retrain a matched GemPlay MTP head before deploying.
* **Afterward:** Treat the finished BF16 checkpoint (+ paired `mmproj` + matched MTP drafter) as the new **"GemPlay Base"** and return to cheap LoRAs + merges for new games, `MEM:` updates, or DAgger patches.

---

## Phase 4: GemPlay-Specific Calibration & Fast Quantization

Build a deployment quant tuned to **GemPlay's actual operating distribution** using the **exact `llama.cpp` commit matching `C:\EchoSight\runtime\bin\llama.dll`** (avoiding GGUF metadata/quant ABI drift from mismatched Colab `llama.cpp` builds).

* **Skip IQ quants (`IQ4_XS` / `IQ4_NL`):** Non-linear lookup tables add decode overhead on AMD ROCm/HIP. Benchmark fast **K-quants** (`Q4_K_M`, `Q5_K_M`, `Q6_K`, custom mixed-precision `--target-bpw`) and **`Q8_0`** (`~15 GB` total with KV/compute — fits comfortably on 32 GB R9700).
* **Generate a GemPlay-specific `llama-imatrix` (with an honest modality caveat):**
  * Run `llama-imatrix --parse-special` on a held-out **~70/30 text calibration corpus** (~50k–200k tokens): **70% real GemPlay text** (`[THREAT CTRL CUR AUD THINK]`, `<|action_start|>...<|action_end|>`, `dX/dY/dZ` + `k1..k6`, `[COMPACT_MEM]` / `MEM:`, `L1`/`L2` thoughts) + **30% general English**.
  * `--parse-special` protects Gemma 4's chat/channel/control tokens (`<|turn>`, `<turn|>`, `<|channel>thought`, `<channel|>`, `<|think|>`).
  * **Honest limitation:** `llama-imatrix -f` is **text-only** — zero image patches and zero audio frames pass through `llama_decode` during calibration. It strongly tunes syntax, headers, `MEM:`, actions, and thoughts, but does **not** observe visual/audio patch activation outliers.
* **Build a custom mixed-precision K-quant:**
  * Lock `--token-embedding-type q8_0` and `--output-tensor-type q8_0` to protect action/header/`MEM:` tokens and keep future CCC `k1..k6` logits sharp (`gemma-4-12b-it` uses `tie_word_embeddings: true` with `vocab_size=262144`, `hidden_size=3840`, costing only `~0.5 GB` over `Q4_K`).
  * Keep the **re-exported paired `mmproj`** unquantized in **`BF16`/`F16`** (`~0.16 GB` for 12B).
* **Multimodal quantization eval (mandatory — do NOT judge by text perplexity):** Compare custom `imatrix` K-quant vs plain `Q4_K_M` / `Q5_K_M` / `Q6_K` vs `Q8_0` on `eval_stateful_offline.py` (held-out image+audio frames):
  * Target pass gates vs `Q8_0` reference: strict parse `>= 99%`, `k1..k3` key-group agreement `>= 95%`, `dX/dY` MAE delta `<= 5%`, HUD OCR exact match `>= 98%`, `draft_acc / draft_tot` drop `<= 3 pp`, and R9700 `TTFT`/`DEC`/`E2E`.
* **Optional true multimodal QAT:** Only if text-only `imatrix` drops multimodal accuracy vs `Q8_0` and `Q5_K_M`/`Q6_K`/`Q8_0` are too slow on R9700, run a short **PyTorch QAT conditioning pass** (Unsloth/TorchAO) on real **image+audio+action** batches before GGUF export.
* **Public Apache 2.0 release VRAM check:** `12B Q4_0` (`~7.0 GB`) + `mmproj` (`0.16 GB`) + `mtp` (`0.24 GB`) + `16K` KV (`~0.5 GB`) + compute (`~1.2 GB`) ≈ **`~9.1 GB`** → targets **`10–12 GB+` GPUs** and **OOMs 8 GB GPUs** (target **E4B** for 8 GB community releases; zero proprietary game frames, Apache 2.0 attribution + `SECURITY.md` single-player framing).
* **Active runtime flags (`echosight_runner.exe`):** `-fa on`, `-ctk q8_0 -ctv q8_0`, `swa_full=false`, `n_ctx=16384`, `draft-mtp n6`, `L0` empty-thought prefill, and `img=192` (`864×480` gameplay; `img=266` / `1056×576` reserved for safe-menu `inspect_hi_res()`).

---

## Quick Reference: Stage-by-Stage Payoff

| Stage | Technique | Primary Payoff for GemPlay |
| :--- | :--- | :--- |
| **Phase 1: 10h Pilot** | All-distilled BF16 LoRA (`--stride-jitter 0.45`, `--val-ratio 0.10`) → DAgger | Fixes stop reliability & `~3.2 Hz` motion shift, teaches tick-0 reflexes, validates audio + MTP |
| **Phase 2: Multi-Game** | Adapter/CPU Merges + `MEM:` + Replay Mix | Combines genres for `$0`, adds persistent Arbiter scratchpad, guards `L1`/`L2` reasoning |
| **Pre-Phase 3 Gate** | 5 Eval Gates (`RF-006`, holdout, `draft_acc`, Zone A, `4:4:4`) | Prevents spending cluster budget on leaked evals, audio-blind models, or broken parity |
| **Phase 3: Scaled Base** | High-rank LoRA (`100–200h`) → Sharded Full BF16 FT (`250–500h`) + `mmproj` + MTP | Aligns encoder-free projections & cross-game priors while protecting `2×` MTP decode |
| **Phase 4: Deployment** | Pinned `llama.cpp` + `imatrix` K-quant (`q8_0` head) / `Q5_K_M`–`Q8_0` sweep | Protects action/`MEM:`/CCC precision on R9700 (`~3–4 Hz` 12B; `5+ Hz` E4B) |

---

## Resolved `v0.6.4` Decisions & Open Research Items

| Topic | Status / Decision |
| :--- | :--- |
| **Canonical `Zone A` prompt** | **Resolved (`v0.6.4`):** Unified compact `GameProfile` builder (`build_stateful_zone_a_prompt` in `game_profiles.py`) shared byte-for-byte by `format_dataset.py`, `agent_service.py`, and `agent_tab.py`; 3 zero-shot examples kept behind `include_zeroshot_examples=True` for untuned base tests only. |
| **3.2 Hz single-GPU latency adaptation** | **Resolved (`v0.6.4`):** Opt-in `--stride-jitter 0.45` (`200/400 ms` mixed SWA stride) + `_ActionChunkPlayer` smooth `>200 ms` overrun decay + wall-clock `dt`-aware CPU Arbiter (no `DT:` tag added to the 5-slot prompt header). |
| **CCC logit extraction in `echosight_runner.cpp`** | **Verified in code:** `draft-mtp` verification already sets `logits=true` on `cur_tok` and every `draft_tokens[i]` and pulls logits onto CPU for AVX2 `argmax_logits`. Extending `argmax_logits` to track `second_max_v` yields exact Top-1 vs Top-2 logit margin at **`<0.1 ms`** with zero extra GPU↔CPU sync; passive logging on `k1..k6` + `AUROC > 0.70` offline gate slated for V1.5. |
| **`Q5_K_M` / `Q6_K` / `Q8_0` + `0%` PL + `img=128` sweep** | **Pending (5-min gate):** Run via `scripts/bench_echosight_runner.py` to set Phase 4 quant floor and confirm whether E4B remains shelved. |
| **RLE action-token compression (`<18` tok)** | **Phase 2 A/B:** Test RLE key compression (e.g., `6xW`) as a single-variable A/B to push 12B `img=192` toward `~3.8–4.0 Hz` while monitoring `draft_acc / draft_tot`. |
| **Two-phase `L1`/`L2` decode & `MEM:` `SEED` IPC** | **V1.5 roadmap:** Add separate `thought_max_tokens` decode capping and `SEED`/`RSTB_MEM` IPC in `echosight_runner.cpp`, paired with offline teacher `[COMPACT_MEM] → MEM:` trajectory synthesis. |
| **Gemma 4 `draft-mtp` retraining recipe** | **Phase 3 gate:** Validate an open-source MTP distillation + GGUF export pipeline before committing to a full BF16 fine-tune at `250–500h`. |
