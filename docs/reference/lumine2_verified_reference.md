# Lumine 2 (`arXiv:2612.02332v1`) — On-Demand Verified Reference Catalog

> [!CAUTION]
> **DO NOT KEEP IN ALWAYS-ON CONTEXT.**  
> Do **not** auto-load, import into `GEMINI.md`, or paste this file into routine agent prompts. Read it **only when explicitly called upon** for grounding, spec verification, or resolving a specific Lumine 2 ambiguity.  
> **Important:** EchoSight intentionally deviates from Lumine 2 in several core areas — see **§7 (Deliberate EchoSight Deviances)** before copying any detail directly.

**Source:** `2612.02332v1_lumine2_Research.pdf` (57 pages, 1 Dec 2026 — read in full). Items obtained from public release/web lookup rather than the PDF are explicitly tagged `[web-verified]`.

---

## 1. Lineage, Licenses & Safety Ethics
- **Paper:** *Lumine 2* (Weihao Tan, Zhiyuan Hu, Bairen Yi, Longtao Zheng, Yuze Ma, ..., Bo An, Mengyue Yang, Yingtian Zou; NTU, NUS, Independent, Bristol, ETH Zurich, SMU, SJTU). Builds on Lumine 1 (`arXiv:2511.08892`). Project: `https://lumine2-ai.org`.
- **Licenses (p.35):**
  - Code & model weights (`LumineResearch/Lumine2`): **Apache 2.0**.
  - Dataset & annotations (`Lumine2-data`): **CC BY 4.0** (raw commercial game footage remains publisher IP, subject to publisher EULA/guidelines; removal requests honored).
- **OS-Wide `SendInput` Risk (Ethics, p.35):** Notes `SendInput` acts OS-wide outside the game window and recommends running inside an isolated VM / restricted account without personal data.

---

## 2. Action Space, Key Vocabulary & Sampling Defaults
- **Syntax (p.6–7, Appendix E p.50–51):**
  `<|action_start|> X Y Z <|action_sep|> K1 <|action_sep|> ... <|action_sep|> K6 <|action_end|>`
  - Lumine 2 replaced `;` (used in Lumine 1) with `<|action_sep|>` **because `;` is a literal key in its 85-key vocabulary**.
- **85 Canonical Keys (Table 1, p.7):**
  - Mouse: `LB RB MB` *(no `X1`/`X2` side buttons)*
  - Digits *(spelled out)*: `Zero One Two Three Four Five Six Seven Eight Nine`
  - Letters: `A`–`Z`
  - Function: `F1`–`F12`
  - Control/Modifiers *(right modifiers distinct)*: `Caps Esc Alt Ctrl Shift RAlt RCtrl RShift Space Tab Backspace Enter`
  - Navigation/Edit: `PrintScreen Insert Delete Home End PageUp PageDown Left Up Right Down`
  - Punctuation: `; = , - . / \` [ \ ] '`
  - *(No numpad keys.)*
- **Mouse Quantization (§5.1, p.9):** Relative `(X, Y)` quantized to **integer multiples of 5** during training trajectory construction. **No explicit clamp range is stated in the PDF**; invalid outputs and semantic range checks are enforced at inference (p.43).
- **Sub-Tick Timing Wording (p.50):** *"The actions consist of 6 time steps spaced 33ms apart; each action starts at its corresponding time and lasts 33ms, until the next step begins."* (PDF does not prescribe splitting `(X, Y)` uniformly vs burst across sub-ticks.)
- **Sampling Temperatures (p.16, p.20):**
  - `Instant` / CPT eval: `temp=1.0, top_p=1.0`
  - `Adaptive Thinking` eval: `temp=1.0, top_p=0.95` (thoughts), `top_p=0.99` (actions, to curb malformed outputs).

---

## 3. Game-Conditioned System Prompt (Appendix E, p.50–55)
Shared template across all games, conditioned on:
- `<game_name>`
- `<key_description>` (explicit per-game keybind mapping table)
- `<thinking_mode>` (`Instant` or `Adaptive Thinking`)
- `<goal>` (overall objective / annotated instruction)
- `**Historical Reasoning**` block (up to 15 prior episodes)

**Language caveat (p.53):** *"In practice, Lumine 2 performs better with the Chinese prompt."*

---

## 4. `Lumine2-data` & Pilot Game Overlap
- **Scale (§4.1–4.2, p.7–9, Appendix A p.39–41):**
  - **8,788 h released** across **134 games / 13 genres / 7,689 videos**.
  - Duration skew: **99.2% ≥30 min**, **72.6% ≥1 h**, mean **68.6 min**.
  - Plus ~2,000 extra guideline hours on 4 focal games (*Cyberpunk 2077*, *Genshin Impact*, *Spider-Man 2*, *World of Warcraft*) → **>10,000 h total training**.
  - **288 h manually annotated thoughts** total (mostly *Cyberpunk 2077*, *Genshin*, *Spider-Man 2*; little *WoW*).
  - **263 h auto-annotated instruction data** (rule-based activity labels → VLM receives sampled frames + label, writes objective, discards inconsistent segments).
- **Recording Specs:** 1080p @ 60 Hz, 100% Windows scaling, default pointer sensitivity, Enhance Pointer Precision OFF, **relative mouse deltas AND absolute cursor coordinates**. **No webcam, no voice, and zero audio modality anywhere in the paper.**
- **Chinese UI Caveat:** Primarily Chinese HUDs/UI (e.g., Fig. 9 p.16 shows Chinese *Witcher 3* menus). `[web-verified]`: a `Lumine2-EN` release variant exists with more English data for English reasoning.
- **Overlap With EchoSight's 5-Game Pilot (Fig. 4, p.8):**
  - **`Cyberpunk 2077`:** **410 h** *(largest game in the entire dataset)*
  - **`Dying Light 2`:** **108 h**
  - **`Sons Of The Forest`:** **20 h** *(plus `The Forest`: 25 h)*
  - *`Palworld`:* absent (survival/crafting peers: *No Man's Sky* 173 h, *Rust* 127 h, *Valheim* 47 h, *Grounded* 27 h, *ARK* 24 h, *Subnautica* 24 h)
  - *`Schedule 1`:* absent (peer: *Drug Dealer Simulator* 12 h)

---

## 5. Two-Stage Training Recipe & Loss Masking (p.9–10, §5.1–5.3, Table 2)

| Setting | Stage 1 — Continual Pretraining (CPT) | Stage 2 — Adaptive Reasoning |
| :--- | :--- | :--- |
| **Mode** | `Instant` | `Adaptive Thinking` |
| **Context** | `T ≤ 135` consecutive obs (27 s) | Upper Sash ≤15 `(O, R, A)` episodes + Lower Sash ≤120 obs–action pairs ending at next thought |
| **Loss Mask** | **Action tokens ONLY** (system + observations masked) | **Upper Sash ALL MASKED;** Lower Sash loss on **actions AND reasoning** (every lower-sash step supervises first token: `<\|thought_start\|>` vs `<\|action_start\|>`) |
| **Tokens / Scale** | **399.2B tokens** (256× H100, 250 h; batch pack 131,072, global batch 256) | **32.3B tokens** (5 epochs over 288 h thoughts; 256× H100, 21 h) |
| **Data Mix** | 86.1% gameplay (3 ep), 3.0% game instruction (3 ep), **10.9% general multimodal (`LLaVA-OneVision`, 43.4B tok)**, 0.1% game reasoning | 100% manually annotated thought trajectories |
| **Trainable Parts & LR** | ViT (`6e-6`) + Aligner (`2e-5`) + LLM (`2e-5`) | **ViT FROZEN**; Aligner + LLM (`2e-5`, cosine to `1e-6`) |
| **Auxiliary Loss** | **MTP loss (`0.1` weight, 1 prediction layer)** | — |

---

## 6. Key Empirical Findings, Failures & Custom Serving Engine
- **Multi-Game Beats Single-Game (§7.2, Table 3, p.18–19):** On the *exact same* game data:
  - *Black Myth: Wukong* (118 h alone, 3 ep): **28% (7/25)** specialist vs **68% (17/25)** generalist.
  - *Forza Horizon 5* (19 h alone, 3 ep): **2.4%** route coverage (93% stationary, can't reverse) vs **23.3% (771 m)** generalist.
- **Bad Reasoning Hurts Unfamiliar Rule Regimes (§7.3, p.19):** In fixed-position *CS2* Aim Botz (zero reasoning data for it), reasoning dropped kills/min (`6.79 → 2.46` single, `21.25 → 11.23` multi): hallucinated *"walk closer"*, tried moving, suspected a bug, pressed `Esc`.
- **Documented Long-Horizon Failure Modes (§8–9, p.22–34):**
  - *Spider-Man 2*: **3 h 55 m stall** inside a dark cave ceiling corner misclassified as a cutscene (EchoSight's stall detector targets this).
  - *Genshin Impact*: repeated drowning crossing rivers (no stamina reflection); never cooks.
  - *World of Warcraft*: 4 human interventions (cave corpse run + broken weapon durability); hovers every bag slot on open.
  - *Cyberpunk 2077*: 23.7 h, 24 deaths, 43 quests; distracted by calls/side quests; uncoordinated perks/weapons.
  - *Phantom Liberty* (OOD): 22.9 h + 12 h drift, 76 deaths (43 game bugs).
  - **Paper's #1 takeaway:** Low-level control is no longer the bottleneck; **two-timescale multimodal memory & in-context learning** is.
- **Custom Serving Engine (`server/`, §6, Appendix B p.41–46):**
  - Needed because vLLM/SGLang can't rewind **24 Gated DeltaNet (GDN) recurrent states** or shift cached **M-RoPE** positions mid-session.
  - **6 mechanisms:** (1) single-session GPU streaming + frame overlap (`1.3 ms p50` upload during 200 ms chunk, `T=892` prefill/turn); (2) SASH Meeting Rail checkpointing (24 GDN states + 3-slot 4-tap convs + 8 KV cursors; cached ViT embeddings); (3) in-place Upper Sash KV compaction + inverse M-RoPE rotation (**5.15 ms** at 124.7K; KL `3e-4` pre-slide, `5e-4..0.047` over 13–30 slides, `4.9e-5` w/ periodic refresh every 10 episodes); (4) async off-critical-path compaction (`48.4 ms p50 / 52.5 ms p95`) + `6.5 KiB` frame-ref handles vs `5.59 MiB` base64 (IPC `10.09 → 1.36 ms`); (5) chained linear `T=4` MTP (`3.14` tok/step, not tree — GDN branching hurts 1.11×) + CUDA graphs + 64K reasoning / 4K action draft shortlists (`16.8 MB` vs `1,017.1 MB`) + 473-token sparse grammar target head + 6-slot syntax automaton/semantic validator; (6) FP8 weights/KV + ~230 AOT kernels + optional `TP=2`.
  - **Latency (RTX 5090 D v2, 24 GB, 123K KV):** `R0` eager BF16 `745 ms` (22.4 GB) → `R1` `402 ms` → `R2` `232 ms` (16.1 GB) → `R3` **`156 ms`** (14.1 GB, 71.7% SOL). Live co-run 30 fps *Genshin* (mean 41.4K KV): **`136.4 ms mean / 186.9 ms p99` (99.6% ≤200 ms)** vs FIFO `78.9%` at `184.9 ms`. Reasoning turns (65–82.6 tok): ~350–475 ms standalone, `11.84 ± 9.84 s` apart. Remote H100 adds `7.3 ms`.

---

## 7. Deliberate EchoSight Deviances (Adapt, Do Not Blindly Copy)

| Area | Lumine 2 | EchoSight (Intentional Deviation) | Why |
| :--- | :--- | :--- | :--- |
| **Backbone** | Qwen3.5-9B (24 GDN + 8 full-attn, 128K) | **Gemma 4 12B Unified** (encoder-free vision + raw audio + text, MTP) | Native audio + Apache 2.0 + no GDN recurrent rewind drift |
| **Audio** | None (vision-only, zero voice) | **Native 200 ms 16 kHz mono PCM** (+ raw stereo logged + L/R tag A/B) | Uncontested research axis (footsteps, threats, dialogue, stingers) |
| **Inference Engine** | Custom Linux/CUDA FP8 + ~230 AOT kernels (RTX 5090) | **`llama-server` on dedicated 32 GB R9700** (MTP + GBNF + pinned KV prefix) | Dual-AMD Windows topology; RX 9070 isolates game render |
| **OS / Capture** | Linux research stack, 1080p/60 Hz offline videos | **Pure Windows user-mode desktop Hub** (`dxcam`, `PyAudioWPatch`, `WM_INPUT`, `SendInput`) | Live single-player safety, zero kernel drivers, `F9`/`F10` fail-safes |
| **Action Delimiter** | `<\|action_sep\|>` (literal `;` key exists) | **Keep `;` delimiter** *(EchoSight spells `Semicolon`!)* + alias map in `keys.py` | Zero collision in EchoSight; avoids breaking existing corpus/tests |
| **Language / UI** | Mostly Chinese HUDs/prompts | **English UI/HUD + 5-game 20 h pilot** (*Cyberpunk*, *Palworld*, *Sons of the Forest*, *Schedule 1*, *Dying Light 2*) | Native audio + English OCR; optional `Lumine2-data` warm-start only |
| **Thought Source** | 288 h post-hoc manual annotation | **Hybrid Mouse5 PTT Think-Aloud** (separate silence-padded `mic_thinkaloud.wav`) + Gemini cleanup | Captures real causal intent (esp. audio cues) at low annotation cost |
| **Anti-Looping** | No optical-flow detector; relies on SASH + thoughts | **Optical-flow stall detector + recovery drills + DAgger takeover** | Directly targets dark-cave/drowning/menu loops |
