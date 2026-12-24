# EchoSight — Stateful Gemma 4 12B Harness Plan (V1 & Stage 1 Runtime)

**Status:** V1 & Layer 2 Arbiter Spec LOCKED (Ready for Implementation / Validation)  
**Target Model:** Gemma 4 12B Unified (`UD-Q4_K_XL` + `mmproj-BF16` + `mtp-gemma-4-12B-it`) on dedicated AMD Radeon AI PRO R9700 (32 GB, `ROCm1`, `-30%` PL, ASPM OFF)  
**Primary Guardrails:** [SECURITY.md](../SECURITY.md) · **Empirical Baseline:** [RESEARCH_FINDINGS.md](../RESEARCH_FINDINGS.md) (`RF-001`, `RF-003c`–`RF-007`)

---

## 1. Core Architectural Shift: The "1,024-Token Sensory Window"

Rather than running stateless 4-frame windows (`stateless_4f`) or forcing Lumine 2's 120-frame Qwen3.5 SASH onto Gemma 4, EchoSight V1 aligns directly with **Gemma 4 12B Unified's native silicon**:
- **40 Local SWA Layers (1,024-token sliding window)** + **8 Global Attention Layers (K=V, p-RoPE)**
- **Encoder-Free Vision + Audio:** Native 48×48 image patches and 40 ms audio frames (`2 + 25 × seconds` verified in `RF-001`) projecting directly into the shared decoder stream.
- **Built-In 400M MTP Drafter:** Verified `244.9 tok/s` peak decode on R9700 (`RF-003e`, `-30%` PL), thriving on fixed-schema action outputs (~74 ms for an 18-token chunk).

### Two-Zone Context Layout
1. **Zone A — Pinned Global Anchor (~200–350 tokens):**
   - Holds the system prompt, static `<|think|>` tag, game keybind mapping, and rules (plus future M0/M1/M2 memory block).
   - **Strict Immutability Rule:** Zone A is **never mutated mid-stream** during active play (mutating prefix tokens invalidates the entire KV cache). Updates occur strictly at clean flush/compaction boundaries (`is_safe_pause` or window resets).
2. **Zone B — Append-Only SWA Sensory Buffer (capped at ~1,024 tokens / 6–8 ticks):**
   - Per-tick budget (`CfgC` baseline):
     - Vision (`--image-max-tokens 80`, pending real-frame HUD/OCR check vs `128`): `~80 tok`
     - Incremental `200 ms` audio (`RF-001`): `7 tok` *(or `22 tok` for rolling `800 ms`)*
     - Compact plain-text passive telemetry header: `~8–12 tok`
     - Action chunk output (`<|action_start|> dX dY dZ ; k1..k6 <|action_end|>`): `~18 tok`
     - **Total:** `~115–132 tok/tick` → **6–8 consecutive ticks (~2–3 s)** of continuous vision, audio, and proprioception fit natively inside Gemma 4's 1,024-token SWA window.

### V1 SWA Strategy (Locked — Thin C++ Runner + True SWA Ring Buffer)
- **Primary Path (Thin C++ Runner over Isolated Prebuilt DLLs):** Copy the prebuilt ROCm 7 DLLs (`llama.dll`, `mtmd.dll`, `llama-common.dll`, `ggml-hip.dll`) into an isolated folder (e.g., `C:\EchoSight\runtime\`, never touching `.unsloth\llama.cpp`) and build a lightweight standalone C++ runner (MSVC Build Tools only — **no ROCm/HIP recompilation needed**).
  - Runs **Pinned Zone A (`0..P`) + True 1,024-tok SWA Ring Buffer (`swa_full=false`, `P+1..N`)** from day 1, lifting the 8-tick hard cap.
  - Uses `common_speculative_impl_draft_mtp` natively (`245 tok/s` MTP decode) + raw RGB/PCM `mtmd` injection + hardwired L0 prefill (`<|channel>thought\n<channel|>`).
  - `is_safe_pause` triggers Zone A memory refreshes, global-layer resets/pruning, and future active tools.
- **Fallback (Stock `llama-server.exe`):** Kept only for quick benchmarking/fallback (`--swa-full` ON + 6–8 tick flush).
- **Possible Future Expansion (Full ROCm Rebuild):** **Global-Layer Visual Pruning** (`src/llama-kv-cache-iswa.cpp`, selective eviction of old image/audio tokens from the 8 global layers) is pinned strictly as an optional future expansion—not part of V1/Stage 1.

---

## 2. Layer 1 & Layer 2 Architecture (V1 Scope)

### Layer 1 — Sensor & Capture Bus (CPU, Continuous)
Reuse existing Windows user-mode stack ([recorder_service.py](../src/echosight/services/recorder_service.py), `dxcam`, `PyAudioWPatch`, `WM_INPUT`, `SendInput`):
- 5 Hz DXGI framebuffer capture (1440p native → 720p model/dataset downscale).
- 16 kHz WASAPI loopback audio (raw stereo logged first for L/R directional math, then 200 ms mono PCM).
- 30 Hz Raw Input mouse deltas (`dX`, `dY`, `dZ`) + scan-code key states (`6 × 33.3 ms = 200 ms` chunks).
- Already logged in `ticks.jsonl`: `cursor_x`, `cursor_y`, `cursor_visible`, `fg_window`, `dxgi_frame_ts`, `input_edges`.

### Layer 2 — Deterministic Arbiter (CPU State Machine, `<5 ms/tick`, 0 extra LLM turns)
- **Clock & Safety Ownership:** Tick pacing, `F9`/`F10` fail-safes, [safety_guard.py](../src/echosight/safety_guard.py), alt-tab/`fg_window` pause gating.
- **Locked 5-Slot Plain-Text Header (`[THREAT CTRL CUR AUD THINK]`):**
  1. **`THREAT` (Path A — Model-Emitted + CPU Time-Since-Threat Decay):**
     - **Output syntax (backwards-compatible):** Model emits a 1-token threat prefix immediately before the action tag: `T2 <|action_start|> dX dY dZ ; k1 ; k2 ; k3 ; k4 ; k5 ; k6 <|action_end|>` (`action_format.py` strict parser accepts optional leading `T0`–`T4` / `T?`).
     - **Fast-ramp, slow-decay hysteresis (CPU-owned):**
       - **1 tick** to escalate (`T3`/`T4`), **2 ticks** to step down.
       - **Taking damage → model emits `T4` (imminent danger).**
       - **`T4` hard-locks out reasoning (`THINK:L0` forced)** so the agent never stalls for thought while actively taking damage.
       - **`T3 → T2`** holds for **15 s** (`T2_15s`), then steps down to `T1`.
       - **`T1 → T0`** requires **2 minutes (`120 s`)** of `T1` with zero escalation before relaxing to `T0` (preventing premature `is_safe_pause` after alerts/skirmishes); `T0` then tracks calm minutes (`T0_2m`, `T0_5m`).
       - **`T?`** sentinel for ambiguous/uncovered ticks and 20–30% training dropout.
     - *Training parity:* Add an explicit `threat_level` (`T0`–`T4` / `T?`, with `T4` = actively taking damage / critical danger) to `local_teacher` Pass 2 and Gemini `echosight_pipeline.py` for new batches; fall back to `event_type` mapping (`combat_*` → `T3`, `stealth_hide`/`audio_react` → `T1`, `movement_*` → `T0`) on existing distilled chunks, propagating/decaying across each 60 s chunk.
  2. **`CTRL` (Non-Destructive Recovery Ladder):**
     - `OK` → `STALL` / `LOOP_WARN` → `RECOVERY_1` / `MENU_STUCK` / `LOADING`.
     - **False-Positive Protection:** `STALL` requires *active movement intent* (movement keys or mouse pan) **AND** near-zero visual flow. `LOOP_WARN` / `RECOVERY_1` requires repeating/oscillating actions **AND** lack of visual progress (so normal sprinting, mining, or dialogue never false-triggers).
     - **Non-Destructive Overrides:** `RECOVERY_1` flushes the stale action chunk and forces `L2` thought (unless `T4` reflex lockout is active) so Gemma recalls trained recovery tactics (paired with a dedicated recovery drills training course). No blind synthetic `Esc`/`Tab` injection during gameplay (strictly opt-in / `MENU_STUCK`-only if ever enabled).
     - **Acceptance Gate:** Offline deterministic replay over ≥1 hour of real human gameplay must show `<0.5%` false-positive rate on `STALL`/`LOOP_WARN`/`RECOVERY_1`/`MENU_STUCK` before training.
  3. **`CUR` (3-State Resilient Cursor Mode):** `FREE` (OS cursor confirmed visible & unlocked; activates high-contrast cursor overlay), `LOCK` (OS cursor hidden + active gameplay motion), or **`?` (`CUR:?` neutral sentinel)**.
     - *Software-cursor safeguard:* If `cursor_visible == False` while the screen is static/UI-like (low global optical flow with free mouse movement, or immediately after `Tab`/`I`/`M`/`Esc`), Layer 2 emits **`CUR:?`** instead of falsely claiming `CUR:LOCK`.
     - *Dropout:* Apply 20–30% random dropout to `CUR:?` during SFT so Gemma stays visually self-reliant on menus even when OS cursor info is unavailable.
  4. **`AUD` (Spatial Stereo Audio):** Perceptual L/R level pair + spike flag computed on CPU from raw stereo WASAPI (`AUD:L2/R7`, `AUD:SPK_L7`, `AUD:N`, `AUD:?` sentinel for 20–30% dropout).
  5. **`THINK` (Budget & KV-Safe Gating):** `L0` (prefill `<|channel>thought\n<channel|>`, 0 tok), `L1` (~16–32 tok), `L2` (~64–96 tok).
     - **`T4` Reflex Lockout:** Forces `L0` unconditionally whenever `THREAT == T4`.
     - Gameplay (`CUR:LOCK`, non-`T4`): Strict `L0` reflex except on deadlock triggers (`STALL`, `LOOP_WARN`, `RECOVERY_1`) with cooldown.
     - Menus (`CUR:FREE`, non-`T4`): Open `L2` on menu entry (`LOCK → FREE`) to orient/plan builds, Pal teams, or inventory, plus periodic `L1/L2` reasoning while in menus (e.g., every 3–4 ticks or post-click screen change, ~1.5–2 s cooldown), keeping `L0` for simple cursor-move ticks in between.
     - **Menu-Safe `inspect_hi_res()` Tool:** Allowed when `CUR:FREE` and safe (`T0`/`T1`/`T?`, non-`T4`) so Gemma can bump a single menu frame from `80` → `256–512` tokens to read fine stats, crafting recipes, or Pal passives without hurting combat reflex latency.
- **`is_safe_pause` Criteria (Locked):** Triggers on any of:
  1. `LOADING` / blackout screen (3-tick debounce),
  2. Alt-tab / non-game `fg_window`,
  3. `CUR:FREE` menu while `THREAT` is `T0`, `T1`, or `T?`, or
  4. Calm gameplay (`T0` + zero combat/movement keys for ≥2 s).
  *Used for clean Zone A memory refreshes, global-layer resets/pruning, and future active tools.*

### Compact Plain-Text Header (Scaffoldable)
- **Approved for V1:** Fixed-order, human-readable 5-slot plain-text header (`[T0_5m OK LOCK AUD:L2/R7 L0]`, ~8–12 tokens) serialized by Layer 2 rather than `<unused*>` special tokens.
  - Zero `embed_tokens` / `lm_head` surgery (clean BF16 LoRA, local 4-bit QLoRA, and GGUF export).
  - Works zero-shot with base Gemma 4 and teacher models (`local_teacher` / Gemini); human-readable in logs and replay tests.
  - Cleanly scaffoldable: if single-token `<unused*>` compression is ever wanted in V2, only the Layer 2 serializer swaps.
- **Training Discipline:** 100% training coverage across the dataset + neutral sentinels (`T?`, `CUR:?`, `AUD:?`) + **20–30% random telemetry dropout** during training so raw vision/audio stay sharp.

### Visual Grounding
- **Approved for V1:** **High-contrast cursor overlay** painted strictly when `cur_free` (`cursor_visible == True`) at `(cursor_x, cursor_y)`—applied identically offline in [format_dataset.py](../src/echosight/format_dataset.py) and live on the DXGI buffer.

---

## 3. Staged Inference Engine Roadmap (Dedicated R9700)

Empirical motivation from [RESEARCH_FINDINGS.md](../RESEARCH_FINDINGS.md) (`RF-003e`, `CfgC`, `-30%` PL, ASPM OFF):
- `stateless_1f` (`800 ms` audio): `208 ms` TTFT → projected `~282 ms` E2E (~3.5 Hz) for 18-tok action.
- `stateful_kv` (`4t`, `800 ms` audio over `/v1/chat/completions`): `334 ms` TTFT → projected `~408 ms` E2E (~2.45 Hz).
- The `+126 ms` TTFT penalty comes from OpenAI HTTP chat history re-sending older base64 JPEGs (re-decoding/re-hashing) and stripping prior turns' `input_audio`.

### V1 Runtime (Immediate — Unblocks Milestones 4 & 5)
- Direct `llama-server` (`ROCm1`, `CfgC` flags, `--swa-full` ON, Option A 6–8 tick flush) or thin persistent-slot client.
- **Double-Buffered Pipelined Execution & Cadence Matching:** Start capturing & inferring tick `t+1` *while* tick `t`'s action chunk is playing out on the `SendInput` thread, and match chunk playout cadence to steady-state E2E latency (~250–280 ms / ~3.6–4.0 Hz) so there are zero dead input gaps or micro-stutters.
- **One-Key DAgger Takeover (Milestone 5):** Dedicated hotkey that pauses `SendInput`, records a 10–30 s human recovery tagged `dagger_correction` (with `RECOVERY_1` context) using Layer 1's existing `WM_INPUT` + DXGI + WASAPI capture, and hands control back.

### Stage 1 Runtime Upgrade: Forked `llama.cpp` / Direct `libllama` C++ Wrapper
Strips out HTTP/base64/JSON/chat-template overhead and targets four specific cache & latency wins (80% of custom-engine gain, lowest risk):
1. **Pinned Zone A + True SWA Ring Buffer:** Hard-pin Zone A at positions `0..P` (never evicted or recomputed; refreshed only on `is_safe_pause`). For `P+1..N`, drop `--swa-full` and run the 40 local layers as a strict 1,024-token circular ring buffer with zero KV-shift/defrag stalls.
2. **Possible Expansion — Global-Layer Visual Pruning (Pinned, Not Committed for Stage 1):** On the 8 global layers (`kv_base` in `llama-kv-cache-iswa.cpp`), evict raw image/audio tokens (`~87 tok/tick`) once >1–2 ticks old while retaining the compact telemetry headers and action-chunk tokens (`~30 tok/tick`). Cuts global KV growth by **~4×** (~40 s of unbroken tactical history in `-c 4096` or ~3+ min in `-c 16384`, vs ~10 s unpruned) while `kv_swa` still holds full raw pixels/audio for the last 6–8 ticks. *(Requires full ROCm rebuild + empirical A/B against full-sequence SFT.)*
3. **In-Process Raw Tensor Injection:** Bypass HTTP/JPEG/base64 entirely. Layer 1/2 passes downsampled RGB patches, 40 ms PCM chunks, and the compact header tokens over shared memory (or in-process C++/Rust FFI) straight into Gemma 4's native projection path.
4. **Hardwired L0 Reflex Fast-Path:** Bake the prefilled empty thought channel (`<|channel>thought\n<channel|>`) and fixed-length 6-slice action-chunk decode directly into the C++ decode loop, skipping generic grammar/sampler overhead on 90%+ of ticks.

---

## 4. Training ↔ Inference Parity
- Preserve raw-data-first decoupling (re-format existing captures without re-recording).
- **Vision Token Budget Parity:** Match the exact visual token cap (`80` or `128` tokens/frame — whichever wins the real-frame HUD legibility check) identically in both Unsloth SFT and live inference, and include a small mix of `256–512` tok menu frames in SFT so `inspect_hi_res()` works natively.
- Update [format_dataset.py](../src/echosight/format_dataset.py) to export **16–24 tick multi-turn packed trajectories (~2,000–3,000 tok / 3.2–4.8 s)** so Gemma 4's 40 local SWA layers cross the 1,024-token sliding boundary during SFT and the 8 global layers practice attending back to pinned Zone A:
  - Deterministic Layer 2 plain-text headers computed from raw `ticks.jsonl` + frames + raw stereo WAV (with 20–30% dropout to `T?`, `CUR:?`, `AUD:?`).
  - High-contrast cursor overlay when `CUR:FREE`.
  - Empty `<|channel>thought\n<channel|>` prefix on all L0 ticks; distilled teacher thoughts on annotated ticks.
  - Loss masked on observations/headers and applied to assistant outputs, with **30–50% action-history dropout** to mitigate behavioral cloning inertia.

---

## 5. Non-Negotiable Safety & Anti-Cheat Guardrails
Per [SECURITY.md](../SECURITY.md):
- **Single-player offline titles only.** Terminate all harness processes before launching any online or anti-cheat-protected title.
- **100% Windows user-mode only** (`dxcam`, `PyAudioWPatch`, `WM_INPUT`, `SendInput`).
- **Zero game memory hooks, DLL injection, or kernel input drivers**—never target commercial game memory or binaries. Any future internal telemetry hooks are restricted strictly to **owned sandboxes / eval gyms** (e.g., GrowSim via benign local UDP/HTTP).
- Preserve global `F9` toggle and `F10` emergency kill-switch (immediately releases all held keys/buttons).

---

## 6. Explicitly Skipped / Deferred Past V1
- **`<unused*>` special token registry & embedding training** → replaced by scaffoldable plain-text header.
- **Menu coordinate grid (`0.2–0.8`)** → skipped (low value for relative `dX/dY` deltas; adds visual clutter over UI text).
- **Pixel-ROI health bar sampling** → skipped (brittle across games/HUDs; rely on Gemma 4's native vision + audio).
- **Commercial game memory hooks** (world-space threat vectors, geometry occlusion, stance hooks) → permanently rejected for commercial games (GrowSim-only if ever built).
- **Layer 4 Async Sidecar & Remaining Active Tools** (`mem_propose(k, v)`, `consult_backup(q)` 26B-A4B, cold-start briefing synthesis) → keep hook points in Layer 2, defer implementation past V1. *(Note: menu-only `inspect_hi_res()` is promoted into `CUR:FREE` safe-menu reasoning above.)*

---

## 7. Next Steps (Execution Order)
1. **Real-Frame Vision Budget Benchmark (`RF-003d` follow-up):** On real 1080p recorded gameplay frames (including distant enemies & menus), compare zero-shot recognition and TTFT across:
   - Single `128`-tok frame (`CfgB`) vs. single `266`-tok full 720p frame (`CfgA`) vs. single `80`-tok frame (`CfgC`), AND
   - **Foveated Dual-Crop** (`~80`-tok full-screen peripheral + `~64`-tok 1:1 native `640×360` center-crosshair / cursor crop — 33% of 1080p screen width, 1.5× sharper than 720p with zero peripheral loss), testing 2-image vs. stitched 1-image TTFT. Lock the winner identically for both SFT and live inference.
2. **Build Layer 2 Arbiter & Offline Replay Suite (`src/echosight/arbiter.py` + tests):** Implement the locked 5-slot state machine (`[THREAT CTRL CUR AUD THINK]`), motion-coupled stall/loop detectors, and run deterministic replay over ≥1 hour of real human captures to confirm `<0.5%` false-positive rate.
3. **Update `action_format.py` & `format_dataset.py`:** Add optional leading `T0`–`T4`/`T?` threat prefix parsing, 6–8 tick packed trajectories, teacher `event_type` → `T0–T4` propagation/decay, high-contrast cursor overlay (`cur_free`), and empty `<|channel>thought\n<channel|>` L0 parity.
4. **Build Isolated Thin C++ Runner (`C:\EchoSight\runtime\`):** Copy prebuilt ROCm 7 DLLs, wire `llama.dll` + `mtmd.dll` + `llama-common.dll` (`draft-mtp`), Pinned Zone A + `swa_full=false` ring buffer, raw RGB/PCM injection, and L0 prefill fast-path; benchmark live latency against `RF-003e`.
