# EchoSight // GemPlay — Harness Specification (`v0.6.1`)

Authoritative technical specification for the **EchoSight** user-mode Windows multimodal game-agent harness targeting **Gemma 4 12B Unified** (5 Hz audio-visual observation &rarr; 30 Hz keyboard &amp; mouse action chunks).

---

## 1. Three-Layer Runtime Architecture

| Layer | Component | Cadence / Budget | Responsibility |
| :--- | :--- | :--- | :--- |
| **Layer 1** | Sensor &amp; Capture Bus (`dxcam`, `PyAudioWPatch`, `WM_INPUT`, `SendInput`) | 5 Hz video · 200 ms causal audio · 30 Hz inputs | Passive capture, raw stereo logging, cursor/foreground-window telemetry, and 1:1 user-mode input injection. |
| **Layer 2** | Deterministic Arbiter ([`src/echosight/arbiter.py`](../src/echosight/arbiter.py)) | `< 5 ms/tick` (CPU) | Threat hysteresis, deadlock/stall detection, 3-state cursor detection, spatial audio tagging, thinking-level gating (`L0`/`L1`/`L2`), `is_safe_pause`, and KV lifecycle directives. |
| **Layer 3** | Isolated Thin C++ SWA Runner ([`runtime/echosight_runner.cpp`](../runtime/echosight_runner.cpp)) | `~135–218 ms` TTFT (`ROCm1` R9700) | Binary RGB24 + 16 kHz F32 PCM IPC over `llama.cpp` / `mtmd`, Pinned Zone A, 1,024-token SWA ring buffer (`swa_full=false`), `draft-mtp`, and hardwired L0 prefill. |

*(Layer 4 Async Sidecar — e.g., long-horizon memory curation or secondary model consult — is deferred past V1; menu-safe `inspect_hi_res()` is integrated directly into Layer 2.)*

---

## 2. Gemma 4 Split-Layer Attention &amp; Two-Zone KV Layout

EchoSight aligns directly with **Gemma 4 12B Unified's hybrid attention**:
- **40 Local Sliding-Window Attention (SWA) Layers (`n_swa = 1,024`, `swa_full=false`):** True ring buffer covering the most recent ~4–5 ticks of high-frequency visual/audio reflexes with zero rollover stutter past 1,024 tokens.
- **8 Global Full-Attention Layers (`n_ctx = 4,096`):** Retain **Pinned Zone A (`0..zone_a_pos`)** plus longer multi-turn episode state.
- **Zone A Eviction Safeguard (`v0.6.1`):** On `RSTB` or auto-reset, `echosight_runner.cpp` checks `llama_memory_seq_pos_min(mem, 0)`; if `kv_swa` evicted pos `0` past 2,048 tokens, it clears and re-evaluates cached `zone_a_toks` so all 40 local layers stay grounded.

### Vision &amp; Audio Budgets
- **Gameplay Vision:** Single-pass `cv2.INTER_AREA` downscale to **`864×480`** (`img=192`, aligned to Gemma 4's `48×48` effective patch stride) — 100% HUD/text legibility at `135.2 ms` image-only TTFT (`RF-007`).
- **Safe-Menu Hi-Res (`inspect_hi_res()`):** **`1056×576`** (`img=266`) when `CUR:FREE` and threat is safe (`T0`/`T1`/`T?`, non-`T4`). Runner startup `image_max_tokens` defaults to `266` so menu frames are never silently downscaled.
- **Causal Audio:** Preceding **200 ms** (`[t - 200ms, t]`) WASAPI loopback slice — raw stereo used for CPU spatial L/R + spike math, then windowed-sinc anti-aliased to 16 kHz mono PCM (`7` tokens at `25 tok/s + 2`).

---

## 3. Layer 2 Deterministic Arbiter Contract

### 5-Slot Plain-Text Header: `[THREAT CTRL CUR AUD THINK]`
Plain-text header (~8–12 tokens) with zero `embed_tokens`/`lm_head` surgery, 100% training coverage, and **25% independent sentinel dropout** (`T?`, `?`, `AUD:?`) during SFT.

1. **`THREAT` (Fast-Ramp, Slow-Decay Hysteresis):**
   - Model emits a 1-token threat prefix before `<|action_start|>`: `T0`–`T4` or `T?` (`T4` = actively taking damage / critical hazard).
   - **1 tick** to escalate; **2 ticks** of lower-rank evidence to step down (`T?` and `None` never step down `T4`/`T3`).
   - `T4` forces **`THINK:L0` reflex lockout** unconditionally.
   - `T3 → T2` holds for **15 s** (`T2_15s`, refreshed on repeated `T2`), then `T2 → T1` holds for **120 s** before relaxing to `T0` (`T0_2m`, `T0_5m`).
2. **`CTRL` (Non-Destructive Recovery Ladder):**
   - Priority: `LOADING` &gt; `MENU_STUCK` &gt; `RECOVERY_1` &gt; `LOOP_WARN` &gt; `STALL` &gt; `OK`.
   - `LOADING` requires solid flat frame (`std ≤ 1.5`) or dark/flat static screen with no movement intent (`3`-tick debounce); `stale_dxgi` on `CUR:FREE` menus never triggers `LOADING`.
   - `STALL` / `LOOP_WARN` / `RECOVERY_1` are suppressed while holding interaction/crouch keys (`LMB`, `RMB`, `E`, `F`, `Ctrl`, `C`) or menu-toggle keys (`Tab`, `I`, `M`, `Esc`), and bucket `dX`/`dY` via `stall_pan_min` so `±1 px` jitter doesn't defeat loop detection.
   - `MENU_STUCK` advances only when menu inputs are attempted without visual progress.
3. **`CUR` (3-State Resilient Cursor):** `FREE` (OS cursor confirmed visible; paints high-contrast sonar cursor scaled from `native_frame_shape`, default `2560×1440`), `LOCK` (active gameplay), or `?` (software-cursor safeguard / sentinel).
4. **`AUD` (Spatial Stereo + Onset Spike):** `AUD:N`, `AUD:L<0-9>/R<0-9>`, `AUD:SPK_L/R/C<5-9>`, or `AUD:?` (NaN/Inf-sanitized, multi-channel folded).
5. **`THINK` (KV-Safe Thinking Gating):**
   - `L0` (0 tok, prefill `<|channel>thought\n<channel|>`), `L1` (32 tok), `L2` (80 tok).
   - `L0` default during normal gameplay and mandatory under `T4`; `L1`/`L2` opened on menu entry, periodic menu planning, `STALL`/`LOOP_WARN`, and `RECOVERY_1`/`MENU_STUCK`.

### `is_safe_pause` &amp; KV Lifecycle
Triggers on `LOADING`, alt-tab (`non_game_fg`), safe `CUR:FREE` menus (`T0`/`T1`/`T?`), or calm idle (`≥ 2 s` without movement/combat input). Drives `REFRESH_ZONE_A`, opportunistic `RESET_ZONE_B` (`≥ 65%` `n_ctx`), and hard `RESET_ZONE_B` (`n_past + 512 ≥ n_ctx`).

---

## 4. Action Token &amp; Stateful SFT Format

- **Lumine Action Chunk (30 Hz = 6 × 33.33 ms slices per 200 ms tick):**
  ```text
  <|action_start|> dX dY dZ ; k1 ; k2 ; k3 ; k4 ; k5 ; k6 <|action_end|>
  ```
- **Stateful V1 Assistant Output:**
  ```text
  <|channel>thought
  <optional L1/L2 thought>
  <channel|>T0 <|action_start|> dX dY dZ ; k1 ; k2 ; k3 ; k4 ; k5 ; k6 <|action_end|>
  ```
- **Training ↔ Inference Parity (`format_dataset.py --stateful`):**
  - Packs **16–24 tick trajectories** (`stateful_trajectories.jsonl`) so SWA layers cross the 1,024-token boundary during SFT.
  - Feeds **`t-1` threat** into tick `t`'s Arbiter header (zero target leakage) with bounded gap decay across unannotated ticks.
  - Reconciles header `THINK` slot (`L0`/`L1`/`L2`) strictly with assistant thought presence (`needs_thought` respected).
  - Applies **25% telemetry sentinel dropout** and **35% non-final action-history dropout** (`action_history_masked`).

---

## 5. Non-Negotiable Safety &amp; Anti-Cheat Guardrails

See [`SECURITY.md`](../SECURITY.md) for full policy:
- **Single-player offline titles only.** Always close `EchoSight.exe` and any SWA runner before launching online or anti-cheat-protected games.
- **Strictly Windows user-mode:** `dxcam`, `PyAudioWPatch`, `WM_INPUT`, `SendInput`, `GetCursorInfo`, read-only `CreateToolhelp32Snapshot` / `QueryServiceStatus` / `EnumWindows`. Zero kernel drivers, zero `OpenProcess`, zero game memory hooks.
- **Fail-Safe Controls:** Global `F9` toggle, `F10` emergency kill-switch (immediate key/button release), and 1 Hz Last-Chance Safety Guard (async SWA runner shutdown + auto-exit on active anti-cheat).

---

## Related Docs
- Detailed V1 design rationale &amp; roadmap: [`docs/STATEFUL_V1_HARNESS_PLAN.md`](STATEFUL_V1_HARNESS_PLAN.md)
- C++ SWA Runner build guide: [`runtime/README.md`](../runtime/README.md)
- Empirical R9700 benchmarks (`RF-001`–`RF-007`): [`RESEARCH_FINDINGS.md`](../RESEARCH_FINDINGS.md)
