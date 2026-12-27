# **EchoSight // GemPlay: Fine-Tuning, Merging & Quantization Plan**

A 4-phase roadmap tailored to the current EchoSight // GemPlay repository (`v0.6.1`) — scaling from baseline testing and pilot LoRA runs through modular self-merges, a unified 100–500 hour full BF16 fine-tune, and GemPlay-specific quantization on an **AMD Radeon AI PRO R9700 (32 GB VRAM, `ROCm1`, `-30%` PL, ASPM OFF)**.

> **Repo Status Alignment:** Current corpus is ~12+ hrs raw across 5 single-player titles. Active runtime is `echosight_runner.exe` (`swa_full=false`, `n_ctx=16384`, `-fa on`, `q8_0` KV, `draft-mtp n6`, `L0` empty-thought prefill). Current V1 uses a **5-slot plain-text header** (`[THREAT CTRL CUR AUD THINK]`) with **`L0`/`L1`/`L2`** budgets (`0 / 32 / 80` tok) — `<unused*>` special token registries are **deferred/skipped** and there is no `L3` tier. **Planned additions** referenced below (*not yet in code*): persistent `MEM:` scratchpad + `[COMPACT_MEM]` + `ARB:` hints inside `DeterministicArbiter`, `k1..k6` logprob export in `echosight_runner.cpp` for CCC, and Milestone 5 one-key DAgger takeover.

---

## **Realistic Latency & Reaction-Speed Targets (`RF-007` / `RF-008`)**

Measured on R9700 with `unsloth/gemma-4-12B-it-qat-GGUF` (`UD-Q4_K_XL` + `mmproj-BF16` + `mtp-gemma-4-12B-it`, `200 ms` audio, `max_tokens=22`):

| Model | `img` (`ptok`) | `TTFT p50` | `DEC p50` (`tok/s`) | `E2E p50` (`Hz`) | Notes |
| :--- | :--- | ---: | :--- | :--- | :--- |
| **Gemma 4 12B Unified** | `192` (`219`) | `184.9 ms` | `122.4 ms` (`171.6`) | **`307.7 ms` (`3.25 Hz`)** | HUD-legible sweet spot (`335 ms` / `2.98 Hz` median across `-c 16384`) |
| **Gemma 4 12B Unified** | `128` (`159`) | `161.6 ms` | `123.1 ms` (`170.6`) | **`284.5 ms` (`3.51 Hz`)** | Minor digit slips on base (`95 → 56`); candidate after LoRA/vision tuning |
| **Gemma 4 12B Unified** | `80` (`111`) | `140.1 ms` | `121.0 ms` (`173.5`) | **`261.7 ms` (`3.82 Hz`)** | Fastest floor (`~238 ms` / `4.20 Hz` est. at 18 tok); base hallucinates HUD digits |
| **Gemma 4 E4B** | `192` (`219`) | `96.0 ms` | `78.7 ms` (`266.9`) | **`174.4 ms` (`5.73 Hz`)** | Hits **5+ Hz (`<=200 ms`)** today |
| **Gemma 4 E4B** | `128` (`159`) | `81.3 ms` | `78.4 ms` (`267.8`) | **`159.7 ms` (`6.26 Hz`)** | Widens `n_swa=512` from `2.1` → `2.8` frames |

### **What QLoRA / Fine-Tuning Can (and Cannot) Speed Up**
* **Cannot lower fixed math time per forward pass:** A 12B `Q4` matrix multiply at the same token count takes the same milliseconds before and after LoRA. Fine-tuning alone will **not** drop 12B `img=192` from `308 ms` to `<=200 ms`.
* **Can meaningfully speed up real-world reaction time in 4 ways:**
  1. **Tight, reliable stops (fewer decoded tokens):** Zero-shot models can miss `<|action_end|>` or ramble to `max_tokens=44` (~`250 ms` decode). Fine-tuning reliably terminates at ~`18–20` tokens (~`105–120 ms`), cutting ~`120–140 ms`/tick over rambling outputs. *(Going shorter than ~18 tok requires a separate Phase 2 action-schema A/B — e.g., compressed/RLE chunks — not silently shrinking `k1..k6`.)*
  2. **Consistent MTP acceptance (`draft_acc / draft_tot`):** Fine-tuning reinforces the rigid `T0 <|action_start|> dX dY dZ ; k1..k6 <|action_end|>` syntax, keeping `draft-mtp n6` acceptance near its steady-state peak (`18/18` in `RF-008`) on varied live actions so decode does not slip toward the `~83 tok/s` no-MTP floor.
  3. **Behavioral reaction latency (ticks-to-react):** Zero-shot hesitation, extra glances, or unnecessary `L1/L2` thoughts cost `0.5–1.5 s`. Fine-tuning teaches tick-0 `L0` audio/visual reflexes (`AUD:SPK_*` snap-turns, immediate dodge/block), making the agent *react* hundreds of milliseconds sooner even at `~3.0–3.5 Hz`.
  4. **Lower `img` token viability (TTFT lever):** After sufficient diverse training (especially once vision/audio layers unfreeze at `>=40–50 hrs` / `>=12–15 games` at `4:4:4`), 12B *may* learn to read HUDs reliably at `img=128` (`~285 ms` / `3.5 Hz`) or `img=80` (`~238–262 ms` / `3.8–4.2 Hz`).
* **Bottom line:** Plan **12B** for **`~3.0–4.0 Hz`** high-IQ play (with `Solo 12B + Arbiter MEM:/RSTB` as the primary V1 path). Reserve true **`5+ Hz (<=200 ms)`** wall-clock targets for **E4B** (kept shelved as a back-pocket latency fallback unless live evals show repeated pure-latency deaths that `12B` at `0%` PL + `img=128` cannot clear).

---

## **Phase 1: Baseline & Pilot SFT / LoRA (5–12 Hours of Data)**

* **Stay on `UD-Q4_K_XL` (QAT) for live baseline testing:** Holds strong accuracy at 4-bit speed on R9700. Treat the estimated `~35–45%` `Q8_0` decode penalty as **unmeasured** — run a quick 5-min A/B benchmark (`Q8_0` vs `UD-Q4_K_XL`, plus `12B` at `0%` PL + `img=128` vs `img=192`) before deciding whether **E4B** merits pilot compute.
* **Train on the standard non-QAT base (`unsloth/gemma-4-12B-it` BF16):** Matches `notebooks/train_gemma4_stateful_lora.ipynb`. Always run LoRA and full fine-tunes against regular BF16 weights, never the QAT checkpoint.
* **Keep vision/audio layers frozen during pilot (`FINETUNE_VISION_LAYERS = False`):** Gemma 4 12B is encoder-free (lightweight ~35M linear patch/audio embedders, not heavy ViT/Conformer towers). At ~12 hrs / 5 games (especially with `4:2:0` JPEGs), freezing prevents overfitting to 5 art styles and chroma artifacts.
* **Run pilot SFT (2–5 hrs curated, session-split) before DAgger:**
  * **Gemma 4 12B pilot (primary):** Run `notebooks/train_gemma4_stateful_lora.ipynb` on Colab **A100 (80 GB)** (~6.8–13.1 compute units/hr ≈ ~15–29 hrs/month on 200 monthly Google AI Pro units), or local QLoRA on R9700. Always unpack `stateful_v1.tar` to local `/content` SSD (already wired in the notebook) — never stream loose files from Google Drive.
  * **Gemma 4 E4B pilot (optional back-pocket fallback):** Fits on Colab TPU v6e-1 (32 GB HBM, ~4.1 units/hr) or local R9700 if live 12B evals reveal repeated pure-latency deaths.
* **Immediate Phase 1 blocker to fix before live pilot eval:** Align **`Zone A` system prompt byte-for-byte** between `format_dataset.py` (`_build_stateful_zone_a_prompt`, currently 3 short lines without YAML `GameProfile`) and `agent_service.py` (`build_zeroshot_zone_a_prompt`, currently ~24 lines with `GameProfile`, status legend, and 3 few-shot examples), and raise live `max_tokens` for `L1/L2` turns once reasoning is turned on. Note also that `train_gemma4_stateful_lora.ipynb` currently defaults `EXPORT_GGUF` to `q4_k_m` (no custom `imatrix`, no automatic `merged_16bit` copy to Drive) — fine for quick pilot checks, but keep `final_adapter/` saved for Phase 2 merges and Phase 4 quantization.
* **Transition to DAgger:** Once Milestone 5's one-key DAgger takeover is implemented and the pilot plays coherently, collect targeted failure-state corrections (`dagger_correction`) while keeping the **Control baseline** intact and changing **one variable per A/B run**.

---

## **Phase 2: Modular LoRA Merges, Scratchpad Rollout & Grant Proof (10–100 Hours of Data)**

* **Note on corpus bands:** You are already near the bottom of this band (~12+ hrs raw across 5 games). Bridge `50–100 hrs` deliberately using single-variable A/B experiments (`format_dataset.py` keeps raw captures untouched).
* **Train genre-specialist LoRAs on an identical contract:** Use the exact same base model (`gemma-4-12b-it` BF16), `Zone A` prompt, `format_dataset.py --stateful` header (`[THREAT CTRL CUR AUD THINK]`), dropout rates, LoRA rank/alpha scaling, and vision/audio freeze settings.
  * **Prefer 16-bit BF16 LoRA** (over 4-bit QLoRA) for adapters intended for permanent merging (less precision drift). Note that 200 monthly Colab units are tight for training multiple 50-hr BF16 specialists.
  * **Unfreezing vision/audio gate:** Keep `FINETUNE_VISION_LAYERS = False` until **`>=40–50 hrs` across `>=12–15` diverse games captured at `4:4:4` chroma** (`format_dataset.py --jpeg-chroma 444`).
* **Include persistent Arbiter scratchpad (`MEM:`) once wired in:**
  * Train on `[COMPACT_MEM]` turns producing bounded **`MEM:` (`<=120` tok, 4 fixed overwrite slots: `OBJ / STATE / WORLD / LAST`)** plus optional calm/`L1` **`ARB:`** hints (`ARB: ZOOM=1`, `ARB: PIN`, `ARB: REFLEX`, `ARB: DONE`) so 12B learns to refresh and read its own scratchpad across `RSTB` (`18.4 ms`) compactions without bloating KV or polluting `L0`. *(Keep `MEM:` strictly on 12B — if Dual-Brain `E4B` is ever revived later, never inject `MEM:` per frame into `E4B`'s `n_swa=512` window, and add `10–15%` stale/conflicting `GOAL:` perturbation.)*
  * Include **5–15% general English/VLM/reasoning replay** in training runs to prevent catastrophic forgetting in `L1/L2` reasoning and OCR — use this as the *primary* defense rather than relying solely on post-hoc weight mixing.
* **Merge on CPU for `$0` (64 GB system RAM + ~100 GB NVMe if storing full copies):**
  * **Adapter-space merging first (recommended for same-base LoRAs):** Use PEFT `add_weighted_adapter` (`linear`, `ties`, `dare_ties`, `dare_linear`) directly on `~0.5–1 GB` adapters — fast, low disk/RAM, zero risk of mangling frozen base weights or multimodal tensors.
  * **`mergekit-yaml --lazy-unpickle` (for SLERP / full-weight merges):** Verify your installed `mergekit` version handles Gemma 4 12B's nested encoder-free config (`gemma4_unified_text`, `tie_word_embeddings: true`) and preserves vision/audio embedder weights untouched before relying on it. *(Alternative: a short PyTorch delta-SLERP script targeting LM linear layers only.)*
  * **SLERP:** Blending 2 genre specialists, or 80/20 with untouched base Gemma as a *fallback* to recover `L1/L2` reasoning (watch out for dilution of strict `<|action_start|>...<|action_end|>` syntax, `T0..T4`, and mouse-delta scale!).
  * **TIES / DARE-TIES:** Combining 3+ genre specialists without sign conflicts.
  * **Linear / Model Stock ("model soup"):** Averaging 2–3 checkpoints from the same run to smooth jittery action predictions.
  * **Mandatory post-merge checks:** Verify strict parse rate, `draft_acc / draft_tot`, `MEM:` formatting compliance, and (once `echosight_runner.cpp` exports `k1..k6` logprobs and passes offline `AUROC > 0.70`) **re-fit CCC calibration curves** strictly on discrete `k1..k6` tokens inside `L0` (never `dX/dY/dZ` or `;`, and never escalate to `L1/L2` during `T2–T4`).
* **Apply for compute grants:** Package a 60-second unedited gameplay clip, the Apache 2.0 GitHub repo, pilot LoRA on Hugging Face (no proprietary game frames!), baseline-vs-pilot metrics (parse rate, `dX/dY` spread, held-out loss), offline single-player research framing (`SECURITY.md`), and a tight compute ask.
  * **NVIDIA GPU grants (CloudRift, Together AI Research Credits):** Directly run your existing PyTorch/Unsloth training stack.
  * **Google TPU Research Cloud (TRC):** Strong option for independent researchers, but grants **TPUs** — budget engineering time to port/validate a **JAX / MaxText / EasyDeL / PyTorch-XLA** trainer before committing.

---

## **Pre-Phase 3 Mandatory Evaluation & Hygiene Gates**

Clear **all 5 gates** before spending `$400–$1,150` on a Phase 3 cluster run. Each gate catches a silent failure where training loss looks healthy but live play degrades or slows down:

1. **Session-Level Holdout Split *(Why: prevents temporal leakage)*:** At 5 Hz, adjacent frames (`200 ms` apart) are nearly identical. Random tick splits let the model memorize a room in train and cheat on the next tick in val. Hold out **entire recorded play sessions** for eval (and keep a *separate* held-out slice for `llama-imatrix` calibration vs. final grading).
2. **`draft_acc / draft_tot` (MTP Acceptance) Tracking *(Why: protects 2× decode speed)*:** `echosight_runner.exe` reports accepted/drafted tokens from `mtp-gemma-4-12B-it.gguf` (which shares K/V pointers with target layers 46–47 and runs **synchronously**, `mtp_overlap=false`). Log acceptance after every LoRA, merge, full FT, and quant so hidden-state drift does not silently pull decode back toward `~83 tok/s`.
3. **`RF-006` Counterfactual Audio Ablation *(Why: proves the model actually listens)*:** Because pixels are dense and key sound cues are sparse, networks easily take visual shortcuts and ignore audio. On held-out `audio_react` / `combat_sfx` windows, run **Mute**, **L↔R Stereo Swap**, and **Wrong-Clip** swaps. If predicted actions barely shift, fix data/loss balancing *before* funding 500 hrs of compute.
4. **`Zone A` Prompt Byte-Parity *(Why: prevents KV-anchor mismatch)*:** Zone A (`0..zone_a_pos`) stays pinned for every tick in an episode. Confirm exact byte-for-byte parity between `format_dataset.py --stateful` and live `agent_service.py` (including `MEM:` instructions once added) so inference never starts in an out-of-distribution KV state.
5. **Vision-Layer Freeze & `4:4:4` Chroma Gate *(Why: avoids artifact overfitting)*:** Standard `4:2:0` JPEG discards 75% of color resolution, blurring 1–2 px HUD digits, reticles, and colored outlines. Because Gemma 4 12B feeds patches straight into ~35M linear embedders (no heavy ViT), keep `FINETUNE_VISION_LAYERS = False` until **`>=40–50 hrs` across `>=12–15` games captured at `4:4:4` chroma** (`format_dataset.py --jpeg-chroma 444`), preserving zero-shot OCR/UI legibility.

---

## **Phase 3: Unified Full BF16 Fine-Tune (100–500 Hours of Data)**

Once the corpus reaches **100–500 hours** (~`4.4M` tok/hr at `RF-008`'s `~243–246` tok/tick → **~440M–2.5B tokens per epoch**, ~`1.0B–5.0B` tokens for 2 epochs — note 100h is borderline where `r=128/256` LoRA + projector tuning may still compete, while 500h strongly justifies full FT), run one unified 1–2 epoch full BF16 fine-tune.

**Static memory floor (standard FP32 AdamW):** `12B × (2B weights + 2B grads + 12B FP32 master/m/v) = ~192 GB` **before** activations, optimizer sharding overhead, or XLA/CUDA buffers. *(Each TPU v6e chip has 32 GB HBM, so a **multi-chip slice** pools `N × 32 GB` total HBM.)*

### **Hardware Options & 2-Epoch Estimates**

*Includes ~15% overhead for checkpoints and validation; assumes sequence packing and `~35–45%` MFU (variable unpadded multimodal batches run slower).*

| Hardware Setup | Combined VRAM/HBM | 100h (2 Epochs) | 500h (2 Epochs) | Est. Cost (100h / 500h) | Fit Notes (FP32 AdamW `192 GB` Floor) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **8× H100 SXM** (Specialist Cloud) | `640 GB` | `~6–7 hrs` | `~30–35 hrs` | `$120–$210` / `$600–$1,050` | Comfortable; matches PyTorch/FSDP2 stack |
| **8× B200 SXM** (Specialist Cloud) | `1,440 GB` | `~3–3.5 hrs` | `~14–16 hrs` | `$145–$250` / `$670–$1,150` | Fastest turnaround; huge activation headroom |
| **TPU v6e-8** (8-chip slice, On-Demand `$2.70`/chip-hr) | `256 GB` | `~7–8 hrs` | `~36–41 hrs` | `~$150–$175` / `~$780–$885` | **Tight:** only `8 GB/chip` left for activations/XLA |
| **TPU v6e-8** (8-chip slice, Flex-start `$1.35`/chip-hr) | `256 GB` | `~7–8 hrs` | `~36–41 hrs` | `~$75–$90` / `~$390–$445` | Same tight fit; queued/preemptible (max 7 days) |
| **TPU v6e-16** (16-chip slice, Flex-start `$1.35`/chip-hr) | `512 GB` | `~3.5–4.5 hrs` | `~18–22 hrs` | `~$75–$95` / `~$390–$475` | Preferred TPU slice for comfortable HBM margin |
| **TPU v6e-4** (4-chip slice, Flex-start `$1.35`/chip-hr) | `128 GB` | *(>14–16 hrs w/ offload)* | *(>72–82 hrs w/ offload)* | `~$75–$90+` / `~$390–$445+` | **Cannot fit FP32 AdamW** (`128 < 192 GB`); requires Adafactor / BF16+SR / 8-bit AdamW or host-RAM offload |

### **Mandatory Cluster Execution Rules**
* **Data sharding & NVMe sizing:** `500 hrs × 18,000 ticks/hr = 9M ticks` ≈ **~18M loose files (`~0.6–1.3 TB` at `864×480` JPEG + WAV)**. **Pack into WebDataset / tar / MDS / Parquet shards** before upload and provision **`>=2 TB` local NVMe** (never download loose files onto rented clusters).
* **Replay mix:** Keep **5–15% general text/VLM/reasoning data** + **`MEM:` compaction trajectories** inside the Phase 3 mix so the full fine-tune preserves OCR, UI reading, and `L1/L2` reasoning.
* **Cluster hygiene:** Rent SXM (NVLink), never PCIe; validate loss-masking and packing on **1 GPU first**; enable gradient checkpointing + resumable optimizer checkpoints; automate cloud upload + shutdown on completion.
* **Two mandatory post-full-FT steps (do NOT skip):**
  1. **Re-export paired `mmproj-BF16.gguf`:** If vision/audio embedders trained in Phase 3, stock `mmproj-BF16.gguf` is obsolete — export a fresh paired `mmproj` from the finished Phase 3 checkpoint.
  2. **Re-validate / retrain the MTP drafter (`mtp-gemma-4-12B-it.gguf`):** Because the MTP drafter shares K/V pointers with target layers 46–47, a full BF16 fine-tune can collapse acceptance rate under the frozen stock drafter. Measure `draft_acc / draft_tot` immediately and budget for **retraining/distilling a matched GemPlay MTP head** if acceptance drops.
* **Afterward:** Treat this finished BF16 checkpoint (+ paired `mmproj` + matched MTP drafter) as the new **"GemPlay Base"** and return to cheap local LoRAs + merges for new games, `MEM:` tweaks, or DAgger patches.

---

## **Phase 4: GemPlay-Specific Calibration & Fast Quantization**

Once you own the finished BF16 GemPlay Base, build a deployment quant tuned to **GemPlay's actual operating distribution** rather than generic web text.

* **Skip IQ quants (`IQ4_XS` / `IQ4_NL`):** Non-linear lookup tables can add decode overhead on AMD ROCm/HIP. Stick to fast **K-quants** (`Q4_K_M`, `--target-bpw`, or custom dynamic per-tensor overrides) or **`Q8_0`** (A/B test both on R9700).
* **Generate a GemPlay-specific `llama-imatrix` (with an honest modality caveat):**
  * Run `llama-imatrix --parse-special` on a held-out **~70/30 text calibration corpus** (~50k–200k tokens): **70% real GemPlay text** (`[THREAT CTRL CUR AUD THINK]` headers, `<|action_start|>...<|action_end|>`, `dX/dY/dZ` + `k1..k6`, `[COMPACT_MEM]` / `MEM:` `OBJ/STATE/WORLD/LAST` scratchpad turns, `ARB:` hints, and `L1/L2` thoughts) + **30% general English**.
  * `--parse-special` protects Gemma 4's chat/channel/control tokens (`<|turn>`, `<turn|>`, `<|channel>thought`, `<channel|>`, `<|think|>`).
  * **Important limitation:** `llama-imatrix -f` is **text-only** — zero image patches and zero raw audio frames pass through `llama_decode` during calibration. On encoder-free Gemma 4 12B, visual/audio projections enter the shared 48-layer decoder directly, so `imatrix` strongly tunes **syntax, headers, `MEM:`, actions, and thought channels**, but does **not** observe visual/audio patch activation outliers.
* **Build a custom mixed-precision K-quant:**
  * Note that Unsloth's `UD-Q4_K_XL` uses **per-tensor dynamic mixed-precision overrides**, not merely `Q4_K_M` + `q8_0` head. Check your local `llama-quantize` version for `--target-bpw` (e.g., ~`4.5–5.0` bpw) or explicit per-tensor type overrides.
  * Lock `--token-embedding-type q8_0` and `--output-tensor-type q8_0` to protect the action/header/`MEM:` tokens and keep future CCC `k1..k6` logprobs sharp. *(Verify tensor names in the converted GGUF: `gemma-4-12b-it` sets `tie_word_embeddings: true` with `vocab_size=262144`, `hidden_size=3840`, so keeping the tied matrix at `q8_0` costs only ~0.5 GB over `Q4_K` — easy on 32 GB R9700.)*
  * Keep the **re-exported paired `mmproj`** unquantized in **`BF16`/`F16`** (`~0.16 GB` for 12B).
* **Multimodal quantization eval (mandatory — do NOT judge by text perplexity):** A/B compare custom `imatrix` K-quant vs plain `Q4_K_M` vs `Q8_0` on **held-out image+audio EchoSight frames** measuring: strict parse rate, `k1..k6` agreement, `dX/dY` MAE, HUD OCR legibility, `MEM:` compaction fidelity, `draft_acc / draft_tot`, and R9700 `TTFT`/`DEC`/`E2E`.
* **Optional true multimodal activation-aware quant / QAT:** If text-only `imatrix` drops multimodal accuracy, run a short **PyTorch QAT / GPTQ / AWQ conditioning pass** (Unsloth/TorchAO) on real **image+audio+action+`MEM:`** batches *before* GGUF export — that observes true visual/audio activations, unlike text-only `llama-imatrix`.
  * **Public Apache 2.0 release VRAM check:** `12B Q4_0` (~7.0 GB) + `mmproj` (0.16 GB) + `mtp` (0.24 GB) + `16K` KV (~0.5 GB) + compute (~1.2 GB) ≈ **`~9.1 GB`**. That targets **`10–12 GB+` GPUs** tightly and **OOMs 8 GB GPUs** — target **E4B** for 8 GB community releases (and verify Apache 2.0 license attribution + single-player Safety Guard framing, with zero proprietary game frames).
* **Runtime flags (already active in `echosight_runner.exe`):** Keep `-fa on`, `-ctk q8_0 -ctv q8_0`, `swa_full=false`, `n_ctx=16384`, `draft-mtp n6`, `L0` empty-thought prefill, and `img=192` (`864×480` gameplay; `img=266` / `1056×576` reserved for safe-menu `inspect_hi_res()`).

---

## **Quick Reference: Why Each Technique Earns Its Spot**

| Stage | Technique | Primary Payoff for GemPlay |
| :--- | :--- | :--- |
| **Phase 1: Early Pilot** | Non-QAT BF16 LoRA (`2–5h`) → DAgger | Fixes stop reliability, boosts tick-0 reflex reaction speed, validates harness & audio usage |
| **Phase 2: Multi-Game** | Adapter/CPU Merges + `MEM:` + Replay Mix | Combines genres for `$0`, adds persistent Arbiter scratchpad, guards `L1/L2` reasoning |
| **Pre-Phase 3 Gate** | 5 Eval Gates (`RF-006`, holdout, `draft_acc`, Zone A, `4:4:4`) | Prevents spending `$400–$1,150` on leaked evals, audio-blind models, or broken parity |
| **Phase 3: Unified Base** | Sharded Full BF16 FT (`100–500h`) + `mmproj` + MTP | Deeply aligns encoder-free projections, `MEM:`, cross-game priors, and preserves fast decode |
| **Phase 4: Deployment** | Text `imatrix` + Dynamic K-quant (`q8_0` head) / optional QAT | Protects action/`MEM:`/CCC precision on R9700 (`~3–4 Hz` 12B; `5+ Hz` E4B) |

---

## **Open Decisions for Neon Review**

1. **Canonical `Zone A` prompt format:** Should `format_dataset.py --stateful` expand to include the YAML `GameProfile` block (keybinds/goals) from `agent_service.py`, or should live `agent_service.py` match the minimal 3-line Zone A prompt?
2. **`Q8_0` / `0%` PL / `img=128` baseline gate:** Confirm exact R9700 `Q8_0` vs `UD-Q4_K_XL` latency delta and `12B` `0%` PL `img=128` headroom to decide whether **E4B** stays shelved or gets a Phase 1 pilot slot.
3. **Exact `MEM:` & `ARB:` contract:** Lock `[COMPACT_MEM]` trigger rule (e.g., `KV >= 70%` in calm `T0`), exact `OBJ / STATE / WORLD / LAST` formatting (`<=120` tok), re-seed keyframes count, and whether `ARB:` hints ship with V1 `MEM:` or wait for V1.5.
4. **CCC logprob extraction in `echosight_runner.cpp`:** Confirm whether `draft-mtp n6` verification exposes target `top_k`/chosen-token logprobs for *accepted* draft tokens, and measure host/GPU sync overhead on Gemma 4's `262,144`-token vocab strictly at `k1..k6` positions (plus whether `MTP accept rate + chosen-token logprob` alone passes `AUROC > 0.70`).
5. **Action-token compression A/B priority:** Is a tighter `<18`-tok chunk schema (e.g., RLE key transitions) worth adding as a Phase 2 A/B experiment to push 12B closer to `4+ Hz` without hurting precision?
6. **Phase 3 stack & full-FT threshold:** Confirm `8× H100/B200` PyTorch/FSDP2 vs `TPU v6e-8/16` JAX/PyTorch-XLA (especially if applying to Google TRC), whether `100h` should stay high-rank LoRA (`r=128/256` + projector tuning) until `200h+`, and the **MTP drafter retraining/distillation recipe** post-full-FT.
7. **Phase 4 quantization verification:** Confirm `llama-quantize` in the local runtime supports `--target-bpw`, inspect `tie_word_embeddings` tensor naming on the exported Gemma 4 12B GGUF, and define exact multimodal pass thresholds comparing custom `imatrix` K-quant vs `Q8_0` vs optional PyTorch multimodal QAT.
