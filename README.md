<div align="center">
  <img src="assets/EchoSight_banner.png" alt="EchoSight // GemPlay Logo" width="280" />
  <h1>EchoSight // GemPlay</h1>
  <p><strong>Open-source, user-space Windows multimodal game-agent harness built for Gemma 4 12B Unified &amp; OpenAI-compatible APIs.</strong></p>
  <p>5 Hz native DXGI vision + causally aligned WASAPI audio loopback &rarr; 30 Hz keyboard &amp; mouse control loop on consumer hardware.</p>

  <p>
    <a href="https://github.com/Southpawlegend0/EchoSight-Gemplay/actions/workflows/ci.yml"><img src="https://github.com/Southpawlegend0/EchoSight-Gemplay/actions/workflows/ci.yml/badge.svg" alt="Windows CI" /></a>
    <img src="https://img.shields.io/badge/Version-0.6.5-0ea5e9" alt="Version 0.6.5" />
    <img src="https://img.shields.io/badge/Platform-Windows%2010%20%2F%2011-0078D6?logo=windows" alt="Windows 10 / 11" />
    <img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white" alt="Python 3.11+" />
    <img src="https://img.shields.io/badge/Target-Gemma%204%2012B%20Unified-1fd4f4" alt="Gemma 4 12B Unified" />
    <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-blue.svg" alt="Apache 2.0 License" /></a>
  </p>
</div>

---

## Why EchoSight?

Large-scale game-agent research (such as ByteDance Seed's Lumine recipe) relies on thousands of hours of gameplay and massive GPU clusters. **EchoSight** is a lightweight, open-source consumer-hardware harness built to test how far a single **Gemma 4 12B Unified** rig (or any OpenAI-compatible multimodal endpoint) can go by trading raw scale for **higher-signal data, English-UI captures, native audio-visual perception, and hardware-aware KV caching**.

* **Native Audio + Vision (Causal, Zero Label Leakage):** Captures non-blocking, timestamped DXGI frames at **5 Hz** paired with the *preceding* **200 ms** of silence-aligned WASAPI loopback audio (normalized 7.1/5.1 &rarr; stereo fold-down, windowed-sinc anti-aliased to 16 kHz mono for training).
* **Decoupled 5 Hz / 30 Hz Control Loop:** Logs 30 Hz relative mouse deltas (`WM_INPUT`) and ANSI hardware scan-code key states (6 × 33.33 ms slices per 200 ms window) and replays them 1:1 via user-mode `SendInput` (typically `<1 ms` timing drift using high-precision sleep + short spin-wait scheduling).
* **Raw-Data-First A/B Discipline:** Keeps raw captures untouched on disk (variable capture resolution up to native 1440p + stereo audio + 30 Hz sub-ticks) and decouples formatting into a streaming, low-RAM `format_dataset.py` so experiments require **zero re-recording**.
* **Strictly Windows User-Mode (No Kernel Drivers or Game Hooking):** Zero kernel drivers, zero game memory reads, and zero DirectX/Vulkan hooking. The floating HUD uses a click-through desktop window (`WS_EX_TRANSPARENT | WS_EX_NOACTIVATE`) with `WDA_EXCLUDEFROMCAPTURE` so it stays hidden from training frames, backed by a read-only **Last-Chance Online/Anti-Cheat Safety Guard**.

---

## Custom C++ SWA Runner &amp; Gemma 4 Split-Layer Attention

Standard OpenAI `/v1/chat/completions` servers re-send base64 JPEGs and drop prior `input_audio` turns on every tick, adding a `+126–608 ms` stateful TTFT penalty. EchoSight solves this with an **Isolated Thin C++ SWA Runner** ([runtime/echosight_runner.cpp](runtime/echosight_runner.cpp) + [src/echosight/swa_runner.py](src/echosight/swa_runner.py), build guide in [runtime/README.md](runtime/README.md)) engineered specifically around **Gemma 4 12B Unified's split-layer hybrid attention**:

* **How Gemma 4's Split-Layer Attention Works Here (40 Local SWA + 8 Global Layers):**
  * **40 Local Sliding-Window Attention (SWA) Layers (`n_swa = 1,024`, `swa_full=false`):** Operate as a true ring buffer covering the most recent ~4–5 ticks of high-frequency visual/audio reflexes with constant memory and **zero rollover stutter** past 1,024 tokens.
  * **8 Global Full-Attention Layers (`n_ctx = 16,384` default, `RF-008`):** Keep **Pinned Zone A (`0..zone_a_pos`)** — system rules, controls, and objective context — plus ~22 s of multi-turn episode state accessible before a `15.5 ms` `RSTB` reset. When `kv_swa` wraps past 2,048 tokens on a Zone B reset (`RSTB`/auto-reset), `echosight_runner.cpp` automatically detects `kv_swa` eviction and re-evaluates cached Zone A tokens so all 40 local layers stay grounded.
* **2.25×–3.79× Faster Stateful TTFT &amp; Zero-Copy Overlapped Execution (`RF-007`–`RF-008`):** Links directly against prebuilt `llama.cpp` shared libraries (`llama.dll`, `mtmd.dll`, `llama-common.dll`, `ggml-hip.dll`) over zero-copy `memoryview` raw **RGB24 + 16 kHz F32 PCM binary stdin / JSON-lines stdout IPC**, with native **`draft-mtp` speculative decoding (`n_max=6`)**, **AVX2 SIMD `argmax_logits`**, **pre-commit stdout replies** (flushing the JSON action before batched post-tick KV commit), overlap-gated `ECHOSIGHT_ASYNC_MTP`, and hardwired **L0 empty-thought prefill (`<|channel>thought\n<channel|>`)**. On a dedicated **AMD Radeon AI PRO R9700 (32 GB, ROCm 7)**:
  * Stateful TTFT dropped from **`315 → 140 ms`** (`img=80`) and **`826 → 218 ms`** (`img=266`); verified `img=192` + 200 ms audio at **`180.2 ms` TTFT / `302.0 ms` E2E (`3.31 Hz`, `172.9 tok/s`, 18/18 MTP)**.
  * **Real-Frame Vision Sweet Spot (`img=192` Single-Pass `864×480`):** Verified 1:1 `mtmd` ingestion with zero internal resize (`864×480` = `180` patches / `182` image tokens; `1056×576` = `264` patches / `266` image tokens). Zero-shot legibility tests on *Cyberpunk 2077* combat &amp; inventory frames confirmed **`img=192`** reads **100% exact HP/ammo/menu text** while reserving `img=266` (`1056×576`) for safe-menu `inspect_hi_res()`.
  * **Opt-In Runner Controls (`v0.6.5`):** Adds opt-in `ECHOSIGHT_PROFILE=1` phase timings, `ECHOSIGHT_LOGITS_TOPK=1` (`LLAMA_LOGITS_TOPK=1`) GPU top-1 (`-13 ms/tick` greedy speedup), `PRUN` IPC for global-layer visual pruning probes, and post-`<|action_start|>` sampling (`ECHOSIGHT_TEMP`, `ECHOSIGHT_TOP_P`, `ECHOSIGHT_TOP_K`; keeps `T0..T4` and thoughts strictly greedy `temp=0.0` and auto-disables `topk=1` when `temp > 0`). All default OFF.
* **Backend Support:** Verified on **AMD ROCm 7**. Because `echosight_runner.cpp` targets standard `llama.cpp` / `mtmd` C APIs, an optional **CUDA-backed `llama.cpp`** runner build is slated for NVIDIA users *(currently unverified locally; standard HTTP `llama-server`, vLLM, and Ollama already work on CUDA today)*.

<p align="center">
  <img src="assets/echosight_v060_architecture.png" alt="EchoSight Stateful Gemma 4 12B Split-Layer SWA Architecture & RF-007 Benchmarks" width="960" />
</p>

Full reproducible hardware logs live in [RESEARCH_FINDINGS.md](RESEARCH_FINDINGS.md) (`RF-001`–`RF-008`), the locked 3-layer spec lives in [docs/STATEFUL_V1_HARNESS_PLAN.md](docs/STATEFUL_V1_HARNESS_PLAN.md), and the 4-phase training &amp; quantization roadmap lives in [docs/FINETUNING_AND_QUANTIZATION_PLAN.md](docs/FINETUNING_AND_QUANTIZATION_PLAN.md).

---

## Control Hub Architecture &amp; Walkthrough

**`EchoSight.exe`** is the standalone Windows desktop Control Hub (4-step **Guided Setup Wizard**, dual **EchoSight Sonar / Classic Dark** themes, and a variable-transparency floating HUD) with **GemPlay** as the live agent mode:

1. **Recorder (Passive Capture + Think-Aloud Mic):** Captures variable-resolution frames (`native` 1440p, 1080p, 720p, or 540p via `dxcam`), selectable WASAPI loopback audio with a live VU meter, 30 Hz `WM_INPUT` mouse + scan-code keys + cursor/foreground-window metadata, `<1 GB` low-disk auto-stop, and optional **Mouse5 (`X2`) Think-Aloud Mic Commentary** (`mic_thinkaloud.wav` + `mic_ptt_events.jsonl`, automatically masking `X2` out of `action_token`).
2. **Replay (1:1 Calibration):** Executes 1:1 hardware scan-code `SendInput` replay with countdown, sub-pixel mouse scaling, 5 Hz window-token verification, foreground-window focus guard, and a level-triggered **`F10` kill-switch** + `atexit` key release.
3. **Distill (Cloud, Local &amp; Two-Pass Hopper):** Chunks raw sessions in parallel (**6 `ffmpeg` workers**, `libx264 -preset veryfast`, `~2.5×` faster) into **60-second 1080p MP4s** (redacting alt-tabbed windows) and uploads via **4-worker pipelined uploads + batch `ACTIVE` polling** for **Gemini Batch API** (`gemini-3.8-flash`), **`distill-local`** OpenAI-compatible servers, or the Docker-hardened **Two-Pass Local Teacher Hopper** (`local_teacher/`). Enforces strict `Local` / `Cloud` / `Both` isolation, a **27-tag `event_type` taxonomy**, **10-mode `ui_mode` enum**, teacher **`threat_level` (`T0`–`T4`)**, **Arbiter recovery-window priority** in `select_target_windows()`, explicit mouse sign conventions (`-dX` LEFT / `+dX` RIGHT), and native Gemma 4 `<|channel>thought\n...\n<channel|>` traces without overwriting ground-truth actions.
4. **Dataset Formatter (`format_dataset.py` — Control &amp; Stateful SWA):** Streams raw captures directly from disk (cached sample-rate-adaptive anti-alias FIR filtering, trailing-200 ms stall clamping, `stale_dxgi` &amp; alt-tab filtering) into either Control-baseline `dataset.jsonl` (`1280×720`) **or** **`--stateful` 16–24 tick SWA trajectories** (`stateful_trajectories.jsonl` with `DeterministicArbiter` headers, `864×480` gameplay + `1056×576` safe menus, native-scaled cursor painting, `L0`/`L1`/`L2` thought parity incl. empty-thought `L0`/`T4` retention, telemetry/action dropout, and **opt-in `stateful_v2` flags**: `--mouse-buckets`, `--rle-keys`, `--drop-lr-mismatch-thoughts`, and train-only `--rebalance-v2`).
5. **GemPlay (Live Agent — Local Server, C++ SWA Runner &amp; API):** Runs closed-loop **Gemma 4 12B Unified** control via **`EchoSight C++ SWA`** (persistent **Launch / Stop SWA Server**, **Browse…** GGUF picker, **Temp / Top-P / Top-K**, **Logits Top-1** switch, **L1/L2 Thought (menus/recovery)** switch with automatic repeated-thought `RSTB` loop-breaker, **Max ±dX/dY** up to `600`, **Health Check `PING` / smoke check**, overlapped 30 Hz background action-chunk execution with immediate **F9/F10/alt-tab/flush/stop** key release, 30 fps direct-RGB live capture, Windows 1 ms `timeBeginPeriod(1)` pacing, pre-allocated circular `LiveAudioRing`, HWND-cached foreground checks, and off-hot-loop Safety Guard), standard HTTP (`Unsloth Studio` / `llama-server`), or any **OpenAI-compatible API** with fail-closed Windows DPAPI key encryption.
6. **Health &amp; Settings (Tabs 6–7):** OS readiness dashboard (100% DPI scaling, **Windows Display HDR SDR check** also logged in `meta.json`, Enhance Pointer Precision OFF, `WDA_EXCLUDEFROMCAPTURE`, DXGI, WASAPI, `WM_INPUT`), overlay/theme controls, DPAPI key opt-in, Think-Aloud Mic controls, per-game YAML profiles (`configs/game_profiles/`), and the configurable **Last-Chance Online/Anti-Cheat Safety Guard**.

### All 7 Control Hub Tabs

| 1. Recorder &amp; Session Preview | 2. 1:1 SendInput Replay |
| :---: | :---: |
| ![1. Recorder](assets/screenshots/tab1_recorder.png) | ![2. Replay](assets/screenshots/tab2_replay.png) |

| 3a. Teacher Distillation (Single Session) | 3b. Local Teacher Hopper (30s Docker) |
| :---: | :---: |
| ![3a. Distill Single Session](assets/screenshots/tab3_distill.png) | ![3b. Distill Local Hopper](assets/screenshots/tab3_distill_hopper.png) |

| 4. Dataset Formatter (Control &amp; Stateful SWA) | 5. GemPlay (C++ SWA Runner &amp; API) |
| :---: | :---: |
| ![4. Dataset Formatter](assets/screenshots/tab4_formatter.png) | ![5. GemPlay](assets/screenshots/tab5_gemplay.png) |

| 6. Environment Health Dashboard | 7. Settings, Overlay &amp; Safety Guard |
| :---: | :---: |
| ![6. Health](assets/screenshots/tab6_health.png) | ![7. Settings &amp; Safety Guard](assets/screenshots/tab7_settings.png) |

---

## Action Token &amp; Stateful Turn Spec (Lumine vs. EchoSight)

EchoSight preserves the core **Lumine 5 Hz &rarr; 30 Hz** action-chunk contract verbatim in Control-baseline `dataset.jsonl`, and extends it in **`--stateful` V1** (`stateful_trajectories.jsonl`) for audio-visual perception, reflex safety, and split-layer SWA inference.

### Core Action Token (Lumine Spec)
Every 200 ms observation window (5 Hz) maps to six 33.33 ms control slices (30 Hz):
```text
<|action_start|> dX dY dZ ; k1 ; k2 ; k3 ; k4 ; k5 ; k6 <|action_end|>
```
* **`dX`, `dY`:** Summed raw relative mouse movement counts across the 200 ms window (`WM_INPUT`).
* **`dZ`:** Summed mouse wheel scroll notches (`+` up / `-` down).
* **`k1`–`k6`:** Active held keyboard/mouse inputs for each 33.33 ms slice (`None` when idle).

### Where EchoSight Stateful V1 Deviates from Lumine

| Dimension | Lumine Spec (Control Baseline) | EchoSight Stateful V1 (`--stateful`) |
| :--- | :--- | :--- |
| **Modalities** | Vision + text only | **Native Vision + Causal 200 ms 16 kHz Audio** (WASAPI loopback) + stereo L/R &amp; spike tags (`AUD:L2/R7`, `AUD:SPK_L7`) |
| **Input Resolution** | `1280×720` (uniform) | **Single-pass `864×480`** (`img=192` gameplay sweet spot) + **`1056×576`** (`img=266` safe-menu `inspect_hi_res()`) |
| **Per-Tick Telemetry** | None (raw frames only) | **5-slot Layer 2 Arbiter header:** `[THREAT CTRL CUR AUD THINK]` with 25% random sentinel dropout (`T?`, `?`, `AUD:?`) |
| **Cursor Grounding** | Raw game cursor only | **3-state `CUR` (`FREE` / `LOCK` / `?`)** + native-scaled high-contrast sonar cursor overlay on `CUR:FREE` |
| **Assistant Output** | `<|action_start|> ... <|action_end|>` | **Gemma 4 thought channel + threat prefix:** `<|channel>thought\n...\n<channel|>T0..T4 <|action_start|> ... <|action_end|>` |
| **Thinking Control** | Model-driven / always-on | **Arbiter-gated `L0`/`L1`/`L2`** with hardwired `L0` empty-thought prefill and **`T4` damage reflex lockout** |
| **Context Packing** | Short clips / full-attention | **16–24 tick SWA trajectories** (`~2–3K` tokens crossing Gemma 4's 1,024-token SWA boundary) + **35% action-history dropout** |
| **Hardware Latency Adaptation** | Assumes 5 Hz (`≤200 ms`) cluster serving | **Tailored for single-GPU 12B (`~3.0–3.3 Hz` / `308–373 ms` floor):** opt-in `--stride-jitter` (`200/400 ms` mixed training stride, protecting thoughts/transitions), smooth `>200 ms` `SendInput` overrun decay, and wall-clock `dt`-aware CPU Arbiter *(keeps 5-slot header latency-free)* |
| **Serving &amp; Tuning** | Multi-GPU full fine-tune + HTTP | **Consumer single-GPU LoRA** + **Isolated Thin C++ SWA Runner** (binary RGB24/PCM IPC + `draft-mtp`, `~135 ms` TTFT) |

### Example Comparison

**Control Baseline (`dataset.jsonl` — Lumine Spec):**
```json
{"session_id": "2026-12-18_palworld_exploration_01", "game": "Palworld", "tag": "exploration", "window_idx": 42, "image": "2026-12-18_palworld_exploration_01/frames/000042.jpg", "audio": "2026-12-18_palworld_exploration_01/audio/000042.wav", "action_token": "<|action_start|> 92 0 0 ; Shift W ; Shift W ; Shift W ; F W ; F W ; F <|action_end|>"}
```

**EchoSight Stateful V1 (`stateful_trajectories.jsonl` — Turn Example):**
```text
User:      <image 864x480> <audio 200ms 16kHz> [T0 OK LOCK AUD:L2/R7 L0]
Assistant: <|channel>thought
<channel|>T1 <|action_start|> 92 0 0 ; Shift W ; Shift W ; Shift W ; F W ; F W ; F <|action_end|>
```
*(When the Arbiter opens `L1`/`L2` — e.g., menu entry or `STALL`/`RECOVERY_1` — the thought block is populated; when `THREAT == T4`, `L0` is hard-locked so reflex latency is never stalled by reasoning.)*

---

## Current Status &amp; Milestones

> **Safety &amp; Anti-Cheat Disclaimer:** Intended strictly for **single-player / offline** gameplay research and local benchmarking. **Not recommended or supported for use with anti-cheat-protected or online/multiplayer games.** Even standard Windows user-mode input (`SendInput`) can violate game Terms of Service or trigger anti-cheat detection—always close `EchoSight.exe` before launching any online or protected title. See [SECURITY.md](SECURITY.md).

* **5-Game 20 h Pilot Corpus:** Targeted, English-UI single-player gameplay across **Cyberpunk 2077**, **Palworld**, **Sons of the Forest**, **Schedule 1**, and **Dying Light 2** (with bundled per-game keybinding/goal profiles in `configs/game_profiles/*.yaml`).
* **Milestones:**
  * [x] **Harness &amp; Hub (`EchoSight // GemPlay`):** Modular desktop Control Hub, Guided Setup Wizard, selectable WASAPI audio + stereo fold-down, variable capture resolution (up to native 1440p), click-through `WDA_EXCLUDEFROMCAPTURE` HUD, DPAPI key encryption, CI lint &amp; unit tests.
  * [x] **Milestone 2 (Live Verified on *Palworld*):** Passive 5 Hz / 30 Hz recorder, 1:1 `SendInput` replay verification, and streaming `format_dataset.py` Control-baseline pipeline.
  * [x] **v0.6.4 Stateful Architecture, Live Latency Optimization &amp; SWA Runner (`RF-001`–`RF-008`):** Verified thin C++ SWA runner ([runtime/echosight_runner.cpp](runtime/echosight_runner.cpp)) with pre-commit replies, AVX2 SIMD `argmax_logits`, overlap-gated `ECHOSIGHT_ASYNC_MTP`, zero-copy `memoryview` IPC, overlapped 30 Hz background GemPlay execution with smooth `>200 ms` overrun decay &amp; MTP telemetry logging, opt-in `--stride-jitter` (`200/400 ms`) latency-adapted SWA formatting, 30 fps direct-RGB live capture, `4:4:4` JPEG chroma capture/filtering, Windows 1 ms timer pacing, HDR Health/meta.json diagnostics, parallel Distill chunk muxing &amp; pipelined cloud uploads, byte-aligned `Zone A` &amp; whole-session holdout Colab BF16 LoRA notebook ([notebooks/train_gemma4_stateful_lora.ipynb](notebooks/train_gemma4_stateful_lora.ipynb)).
  * [x] **Milestone 3 (Stage 1 Corpus Complete — `14.0 h` Modern Distilled):** `38` modern single-player sessions across *Cyberpunk 2077*, *Palworld*, *Dying Light: The Beast*, *Schedule I*, and *Portal 2* (`28,665` distilled rows: `73.8%` `gemini-3.8-flash` / `26.2%` `local/unsloth/Qwen4-35B-A3B-GGUF`), exported to `stateful_v1` (`31` train / `7` pinned val sessions, `204,927` train / `42,869` val turns, retaining all `T4` &amp; empty-thought `L0` rows).
  * [x] **Milestone 4 — Stage 1 Pilot LoRA &amp; Quant Sweep (`v0.6.5`):** Trained 1-epoch BF16 LoRA (`r=128`, `alpha=128`, `lr=1e-4`, `MAX_SEQ_LENGTH=8192`, vision frozen, Colab A100 80 GB, `14.06 hr`, **`eval_loss = 0.2279`**), converted locally to GGUF (`convert_hf_to_gguf.py` + `llama-quantize.exe` matching isolated `llama.dll`). **`Q4_K_M` (`q8_0` emb/out, `7.10 GiB`) beat `base_QAT_Q4` on speed** (`289.4 ms` / `3.46 Hz` synth, `214.3 tok/s`; `Q4_0` collapsed MTP to `64%`, `Q6_K` hit a slow R9700 prefill kernel). Held-out val jumped from `0.0%` &rarr; **`100.0%` strict parse &amp; stop** (`max_tokens=48`) and **`87.9%` threat acc**.
  * [ ] **Milestone 5 (POC Live-Verified — Round 2 &amp; DAgger Next):** First closed-loop live tests of `v1_Q4_K_M` across *Palworld* (`1,908` ticks) and *Portal 2* (`2,273` ticks) achieved **`100.00%` strict parse (`4,181/4,181`)**, **`80.1–81.1%` MTP acceptance**, active stereo audio (`98.8%` in *Portal 2*), and live `L1`/`L2` thought reasoning (`F`/`Space`/`D`/`-339` actions). Remaining bottlenecks (digit-by-digit Benford pooling, `32–41` tok raw delimiters, `0.29%` recovery coverage, `14.0%` L/R sign mismatch, greedy thought copy-loops) are solved/queued in **`stateful_v2`** — see [docs/ROUND2_BACKLOG.md](docs/ROUND2_BACKLOG.md) and [docs/BATCH_PREPARE_CHUNKS_PLAN.md](docs/BATCH_PREPARE_CHUNKS_PLAN.md).
  * [ ] **Phase 2 A/B Experiments (`stateful_v2` — Jan):** Compact action delimiters (`41 &rarr; 12–14 tok`), atomic log-scaled mouse buckets (`0`, `P1..P8`, `N1..N8`), RLE key chunks (`6xW`), `--rebalance-v2` (4× recovery, 2× Portal shots/menu clicks, derank pure-`W`/pure-`None`), `--stride-jitter 0.45`, real wall-stall/menu-stuck recovery drills, one-key DAgger takeover, and `llama-imatrix` K-quant calibration.

---

## Online &amp; Anti-Cheat Last-Chance Safety Guard

EchoSight includes a built-in, **pure Windows user-mode** safety net (enabled by default in both the **First-Run Setup Wizard** and **Tab 7: Settings**) in case you forget to close `EchoSight.exe` before launching an online or anti-cheat-protected game:

* **Zero Invasive APIs:** Polls every **1 second** using strictly read-only standard Windows APIs: `CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS)` (executable names only — **zero `OpenProcess` calls**), read-only Service Control Manager (SCM) status checks (`OpenSCManagerW(SC_MANAGER_CONNECT)` + `QueryServiceStatus` for `SERVICE_RUNNING` only — never blocking on stopped services or idle boot-resident kernel drivers like `vgk.sys`), and `EnumWindows` / `GetWindowTextW` (ignoring browsers, VS Code, terminals, Discord, Steam, `vgtray.exe`, and EchoSight itself to avoid false positives).
* **Auto-Exit on Anti-Cheat (Toggleable, Default ON):** If an active per-session anti-cheat runtime launches, EchoSight immediately halts any recording/replay/SWA server, releases all held keys, logs the trigger to `%APPDATA%\EchoSight\logs\echosight.log`, and **closes `EchoSight.exe` automatically**.
* **Last-Chance Alert on Protected Titles:** If a protected online game window or `.exe` opens (or Auto-Exit is toggled OFF), EchoSight immediately halts capture/replay/SWA server, releases all held keys, and pops a top-most warning dialog with a 1-click **"Close EchoSight Now (Recommended)"** button.
* **Configurable Watchlist:** Inspect all monitored entries via the dropdown in **Tab 7 (`Settings`)**, add custom `.exe` / window titles, override entries *(not recommended)*, or restore built-in defaults in one click.

<p align="center">
  <img src="assets/screenshots/setup_wizard_safety.png" alt="EchoSight Setup Wizard — Safety Guard & Offline Gate" width="540" />
</p>

<details>
<summary><strong>Default Monitored Anti-Cheat Runtimes, Active Services &amp; Protected Online Games (85 Built-in Entries — Click to Expand)</strong></summary>

#### Active Anti-Cheat User-Mode Binaries (34 — Trigger Auto-Exit When Enabled)
| Anti-Cheat System | Monitored Binaries |
| :--- | :--- |
| **Easy Anti-Cheat (EAC)** | `easyanticheat.exe`, `easyanticheat_eos.exe`, `start_protected_game.exe` |
| **BattlEye** | `beservice.exe`, `beservice_x64.exe`, `beclient_x64.exe` |
| **EA Anti-Cheat (Javelin)** | `eaanticheat.gameservicelauncher.exe`, `eaanticheat.gameservice.exe` |
| **Denuvo Anti-Cheat** | `denuvo-anti-cheat-update-service.exe`, `denuvo-anti-cheat-crash-report.exe` |
| **Riot Vanguard (Active Session)** | `vgc.exe`, `vgm.exe` *(keeps `vgtray.exe` excluded)* |
| **NetEase Anti-Cheat (NEAC)** | `neacclient.exe`, `neacloader.exe` |
| **Zakynthos (Krafton / PUBG)** | `zksvc.exe` |
| **Wellbia / XIGNCODE3** | `ucldr_battlegrounds_gl.exe`, `xm.exe`, `xxd-0.xem`, `xcorona.xem` |
| **nProtect GameGuard** | `gamemon.des`, `gamemon64.des`, `gameguard.des` |
| **Tencent ACE** | `sguard64.exe`, `sguardsvc64.exe`, `sguardupdate64.exe`, `sguard32.exe`, `sguardupdate32.exe`, `sguardsvc32.exe`, `ace-service64.exe` |
| **FACEIT / ESEA** | `faceitclient.exe`, `faceitservice.exe`, `eseaclient.exe` |
| **PunkBuster** | `pnkbstra.exe`, `pnkbstrb.exe` |

#### Active Anti-Cheat Windows Services (6 — Queried Only for `SERVICE_RUNNING`)
| Service Name | Anti-Cheat System | Notes |
| :--- | :--- | :--- |
| `atvi-randgrid_sr` | **RICOCHET** (*Call of Duty*) | Driver-backed service (`randgrid.sys`) |
| `vgc` | **Riot Vanguard** | Active session service only (`vgk.sys` / `vgtray.exe` excluded) |
| `FACEITService` | **FACEIT Anti-Cheat** | Service behind the FACEIT AC client |
| `denuvo-anti-cheat-update-service`, `Denuvo Anti-Cheat Update Service` | **Denuvo Anti-Cheat** | *ARC Raiders*, *THE FINALS* |
| `NEPKernel` | **NepsKernel** (*Aniimo*) | Active service check only |

*(Always-on idle background trays like Steam / `vgtray.exe` and stopped/boot-resident kernel drivers like `vgk.sys`, `ACE-BASE.sys`, `HoYoKProtect.sys`, and `NeacSafe64.sys` are intentionally NOT blocked on their own so offline single-player games do not false-positive.)*

#### Protected Online / Multiplayer Games (45 Executables + Window Titles)
| Title | Monitored Executable(s) |
| :--- | :--- |
| **ARC Raiders** | `pioneergame.exe`, `arcraiders.exe`, `arcraiders-win64-shipping.exe` |
| **Helldivers 2** | `helldivers2.exe` |
| **WARDOGS** | `wardogs.exe`, `wardogs-win64-shipping.exe` |
| **EA SPORTS WRC** | `wrc.exe` |
| **Bodycam** | `bodycam.exe`, `bodycam-win64-shipping.exe` |
| **Rust** | `rustclient.exe`, `rust.exe` |
| **SMITE 2** | `smite2.exe`, `hem-win64-shipping.exe` |
| **F1 23 / 24 / 25** | `f1_23.exe`, `f1_24.exe`, `f1_25.exe` |
| **No More Room in Hell 2** | `nmrih2.exe`, `nmrih2-win64-shipping.exe` |
| **The Outlast Trials** | `totclient-win64-shipping.exe` |
| **GTA V / GTA Online** | `gta5.exe`, `gta5_enhanced.exe` |
| **VALORANT** | `valorant-win64-shipping.exe` |
| **Counter-Strike 2** | `cs2.exe` |
| **Apex Legends** | `r5apex.exe` |
| **Fortnite** | `fortniteclient-win64-shipping.exe` |
| **Call of Duty** | `cod.exe` |
| **Escape from Tarkov** | `escapefromtarkov.exe` |
| **PUBG: BATTLEGROUNDS** | `tslgame.exe` |
| **Destiny 2** | `destiny2.exe` |
| **Dead by Daylight** | `deadbydaylight-win64-shipping.exe` |
| **Rainbow Six Siege** | `rainbowsix.exe`, `rainbowsix_vulkan.exe`, `rainbowsix_be.exe` |
| **Overwatch 2** | `overwatch.exe` |
| **Marvel Rivals** | `marvel-win64-shipping.exe` |
| **THE FINALS** | `discovery.exe` |
| **Delta Force** | `deltaforceclient-win64-shipping.exe` |
| **League of Legends** | `league of legends.exe` |
| **Genshin Impact** | `genshinimpact.exe` |
| **Honkai: Star Rail** | `starrail.exe` |
| **Zenless Zone Zero** | `zenlesszonezero.exe` |
| **NARAKA: BLADEPOINT** | `narakabladepoint.exe` |
| **FragPunk** | `fragpunk.exe` |
| **Once Human** | `once_human.exe` |
| **Aniimo** | `aniimo.exe` |

> **Note:** The Safety Guard is a last-chance safety net, not a guarantee against anti-cheat detection. Always close `EchoSight.exe` manually before launching online or competitive titles.

</details>

---

## Optional Two-Pass Local Teacher &amp; Read-Only Hopper Architecture

`EchoSight.exe` stays a lightweight Windows app with zero Docker or PyTorch dependencies bundled. For users who want to self-host an **automated, zero-thrashing local distillation pipeline** alongside EchoSight, the repository includes the optional `local_teacher/` architecture (Docker-sandboxed with kernel-enforced `:ro` raw dataset mounts):

```mermaid
flowchart TB
    ORCH["Gemma 4 12B Orchestrator<br/>Hermes Agent · Display GPU · c=8192 (~6k auto-compact)<br/>Dispatches Pass 1/2, enforces gates & Cron windows"]

    HUB["EchoSight.exe<br/>Tab 3: Local Hopper Workflow<br/>Safety Guard + Alt-Tab Redaction"]
    HOPPER["Read-Only Hopper (:ro)<br/>queue/raw/station_XX/<br/>.mp4 + .wav + .input.jsonl + .meta.json<br/><i>(optional: .mic.wav + .mic_ptt.jsonl)</i>"]

    subgraph AUDIO["Pass 1 — CPU Game Audio Team (3 Stacked · Zero GPU Contention)"]
        direction TB
        CED["1. CED (mispeech/ced-base ONNX)<br/>16 kHz AudioSet SFX + Speech Gate"]
        CLAP["2. CLAP2 (laion/clap2-medium-audioxl-s1B)<br/>Zero-Shot Custom Game Cues"]
        ASR["3. Qwen3-ASR 1.7B + ForcedAligner-0.6B<br/>Conditional Word-Timestamped NPC Dialogue"]
        CED --> CLAP --> ASR
    end

    MIC["Pass 1 — Optional Think-Aloud Mic Worker (Isolated CPU)<br/>mic_narration_worker.py · Qwen3-ASR 1.7B<br/>Reads ONLY .mic.wav + .mic_ptt.jsonl (Never Game Audio)<br/>Teacher Intent Hints Only · Excluded from Student Training"]

    GLIMMER["Pass 1 — Vision (Compute GPU)<br/>Meta Muse Glimmer 1.5 (30B)<br/>UD-Q4_K_XL + BF16 mmproj · 1 Hz Overlapping 4-Frame Windows"]

    GATE{{"Deterministic Gate<br/>receipts/pass1_done.json<br/>(1 GPU Swap / Batch)"}}

    QWEN["Pass 2 — Fusion & Rubric Review (Compute GPU)<br/>Qwen4-35B-A3B (UD-Q4_K_XL · mtp+ngram)<br/>Fuses Visual + Game Audio + 30 Hz Inputs (+ Optional Mic Hints)"]

    OUT_LOCAL["Local Training Shards (80–90%)<br/>prefix_action.jsonl<br/>train_gemma4_local.jsonl"]
    OUT_GEM["Gemini Graduation Queue (Top 10–20% Cap)<br/>gemini_graduation.jsonl<br/>Ambiguous / Hero / Conflict Clips"]

    HUB -->|"30s CFR Chunks"| HOPPER
    ORCH -.->|"Locks N-Clip Batch"| AUDIO
    ORCH -.->|"Optional Mic Pass"| MIC
    ORCH -.->|"Dispatches Pass 1"| GLIMMER
    ORCH -.->|"Dispatches Pass 2"| QWEN

    HOPPER -->|".wav (Game Only)"| AUDIO
    HOPPER -.->|"Optional .mic.wav"| MIC
    HOPPER -->|".mp4"| GLIMMER
    AUDIO -->|"pass1_audio/.audio.jsonl"| GATE
    MIC -.->|"pass1_narration/.narration.jsonl"| GATE
    GLIMMER -->|"pass1_visual/.visual.jsonl"| GATE
    GATE --> QWEN
    QWEN --> OUT_LOCAL
    QWEN --> OUT_GEM
```

### Anonymized Folder &amp; Docker Mount Layout

```text
<DATA_ROOT>/                              # EchoSight raw captures (any drive)
└── raw/<Game>/<Tag>/<YYYY-MM-DD>/<SESSION_ID>/
    ├── meta.json
    ├── frames/000000.jpg ...             # 5 Hz native/1080p JPEGs
    ├── audio_stereo.wav                  # Continuous WASAPI stereo loopback
    └── ticks.jsonl                       # 30 Hz inputs + verbatim action_token

        │  [EchoSight.exe -> "Send to Local Hopper"]
        ▼

<HOPPER_ROOT>/                            # User-chosen folder (mounted into Docker as /workspace)
├── soul.md                               # (:ro) Hermes orchestrator rules
├── Dockerfile & docker-compose.yml       # Non-root CPU audio + API worker container
├── config/                               # (:ro)
│   ├── stations_manifest.json            # Batch size, 24h stop window, enabled stations
│   └── clap2_cues.json                   # Per-game zero-shot audio cues
├── scripts/                              # (:ro)
│   ├── audio_worker.py                   # Pass 1 CPU Game Audio Team (CED + CLAP2 + Qwen3-ASR)
│   ├── mic_narration_worker.py           # Optional isolated Pass 1 Think-Aloud Mic Worker (Qwen3-ASR 1.7B)
│   ├── run_pass1_vision.py               # Pass 1 Vision (Meta Muse Glimmer 1.5 30B)
│   └── run_pass2_fusion.py               # Pass 2 Fusion + Graduation Rubric (Qwen4-35B-A3B)
├── queue/
│   ├── raw/station_01/                   # (:ro) Hopper — .mp4, .wav, .input.jsonl, .meta.json (+ opt .mic.wav/.mic_ptt.jsonl)
│   ├── pass1_audio/                      # (:rw) Clock-aligned .audio.jsonl (in-game audio only)
│   ├── pass1_narration/                  # (:rw) Optional .narration.jsonl (teacher-only mic hints)
│   ├── pass1_visual/                     # (:rw) Clock-aligned .visual.jsonl
│   └── pass2_final/                      # (:rw) prefix_action.jsonl, train_gemma4_local.jsonl,
│                                         #       hero_clips.txt, gemini_graduation.jsonl
└── receipts/                             # (:rw) active_batch.json, completed_clips.jsonl,
                                          #       pass1_done.json, pass2_done.json, errors.jsonl,
                                          #       .batch.lock, worker.<stage>.heartbeat
```

### Schema Flow (Pass 1 &rarr; Pass 2 Output)

- **Pass 1 Audio (`.audio.jsonl`):** `{"clip_id":"...","t_start":3.2,"t_end":3.5,"src":["ced","clap2"],"sfx":"gunshot","p":0.91,"dialogue":null}`
- **Pass 1 Vision (`.visual.jsonl`):** `{"clip_id":"...","game":"palworld","duration_s":30.0,"t":3.2,"visual":"crosshair on target; muzzle flash","hud":"HP 851/851; Pal Sphere 51"}`
- **Pass 2 Minified Sequence (`prefix_action.jsonl`):** `{"clip":"...","hero":false,"seq":[{"t":3.2,"a":"combat_fire_hit","src":"v+a+i"}]}`
- **Pass 2 Gemma 4 SFT (`train_gemma4_local.jsonl`):** 4-frame recorded `frame_rel` refs + segment-aware `audio_slice` + validated 10-mode `ui_mode` + teacher `threat_level` (`T0`–`T4`) + first-person `<|channel>thought\n...\n<channel|><|action_start|>...<|action_end|>`

---

## System Requirements

EchoSight works on **any modern Windows 10/11 PC** (NVIDIA, AMD, or Intel display GPUs) — no specialized hardware is required for recording, 1:1 replay, or dataset formatting:

* **OS:** Windows 10 / 11 (64-bit) with Python 3.11+ (or standalone `EchoSight.exe`).
* **Display &amp; Audio:** Any DXGI-compatible GPU and active Windows audio output (variable capture resolution from `540p` up to native `1440p+`).
* **Storage:** ~8 GB/hr observed at 1080p (plan ~10–14 GB/hr for native 1440p captures, or ~160–250 GB for a 20-hour pilot); configurable to any drive in Setup with automatic `<1 GB` low-disk stop protection.
* **Inference (Optional — for Milestone 5 GemPlay):** Isolated **EchoSight C++ SWA Runner** ([runtime/README.md](runtime/README.md), verified on ROCm 7; CUDA option slated), any local OpenAI-compatible server (`llama.cpp`, Unsloth Studio, vLLM, LM Studio, Ollama on NVIDIA or AMD GPUs), **or** any remote OpenAI-compatible API key.

<details>
<summary>Author's PoC Reference Rig (Dual-AMD Local Setup)</summary>

| Component | Specification | Role |
| :--- | :--- | :--- |
| **Compute GPU** | AMD Radeon AI PRO R9700 (32 GB) | Local Gemma 4 12B Unified (`UD-Q4_K_XL` / `Q8_0`) inference &amp; local QLoRA |
| **Display GPU** | AMD Radeon RX 9070 | Windows 11 desktop &amp; 1440p native game rendering |
| **Raw Data Storage** | Dedicated NVMe (`D:\EchoSightData\`) | Raw JPEGs, stereo WAVs &amp; 30 Hz input logs |

</details>

---

## Quick Start

### Option A: Run From Source (PowerShell)
```powershell
git clone https://github.com/Southpawlegend0/EchoSight-Gemplay.git
cd EchoSight-Gemplay

python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"

# Launch the EchoSight // Control Hub GUI (opens Guided Setup on first run)
python -m echosight.hub
```

### Option B: Build Standalone `EchoSight.exe` (&amp; Optional C++ SWA Runner)
```powershell
.\.venv\Scripts\python.exe scripts\build_exe.py
# Output: dist\EchoSight.exe (built with --noupx, certifi CA bundle, and rotating crash logs)
```
> **Note on Windows SmartScreen:** Locally built `EchoSight.exe` binaries are unsigned (`codesign_identity=None`), so Windows SmartScreen may show an "Unknown publisher" prompt on another machine. Build locally from source (or run directly via `python -m echosight.hub`) if you prefer transparent Python execution. Runtime logs and unhandled tracebacks are written to `%APPDATA%\EchoSight\logs\echosight.log`.  
> **Optional C++ SWA Runner:** See [runtime/README.md](runtime/README.md) for MSVC x64 build instructions for `echosight_runner.exe`.

### Headless CLI Tools
```powershell
# Verify Windows scaling, pointer precision, DXGI, WASAPI, and WM_INPUT
python scripts/verify_env.py

# Passive recorder (F9 start/stop, F10 emergency stop)
python -m echosight.recorder --game Palworld --resolution native --audio-mode stereo

# 1:1 SendInput replay calibration
python -m echosight.replay `
  --session D:\EchoSightData\raw\Palworld\exploration\2026-12-18\<SESSION_ID> `
  --countdown 5

# Optional teacher distillation (Gemini Batch API or local OpenAI-compatible server)
python echosight_pipeline.py prepare D:\EchoSightData\raw\Palworld\building\2026-12-18\<SESSION_ID> --out D:\EchoSightData\distill\run1
python echosight_pipeline.py submit D:\EchoSightData\distill\run1 --max-chunks 2 --dry-run
python echosight_pipeline.py distill-local D:\EchoSightData\distill\run1 --base-url http://127.0.0.1:8080/v1 --model gemma-4-12b-unified --batch-size 2

# Stream-format raw captures into Control baseline (720p + 16 kHz mono)
python -m echosight.format_dataset `
  --raw-dir D:\EchoSightData\raw\Palworld `
  --out-dir D:\EchoSightData\formatted\control

# Format into 16-24 tick stateful SWA trajectories (864x480 gameplay + 1056x576 safe menus + Arbiter headers)
python -m echosight.format_dataset `
  --stateful --pack-ticks 20 `
  --raw-dir D:\EchoSightData\raw\Palworld `
  --distill-dir D:\EchoSightData\distill\run1 `
  --out-dir D:\EchoSightData\formatted\stateful

# Offline deterministic Layer 2 Arbiter replay check on recorded sessions
python scripts/eval_arbiter_replay.py D:\EchoSightData\raw\Palworld\exploration\2026-12-18\<SESSION_ID>
```

---

## Uninstalling
`EchoSight.exe` is a portable, single-file user-mode application — it writes no Windows Registry entries, installs no kernel drivers, and registers no background services. To remove it completely:
1. Close `EchoSight.exe` (and any running CLI harness processes).
2. Delete `EchoSight.exe` (and any desktop shortcuts you created).
3. *(Optional)* Delete `%APPDATA%\EchoSight` to remove saved settings and logs, and delete your recordings directory (default `D:\EchoSightData`) if you no longer need your captured data.

---

## References &amp; Inspiration
- **Lumine 2:** *An Open Generalist Agent for Completing Full-Length AAA Games* ([arXiv:2612.02332](https://arxiv.org/abs/2612.02332)) — Inspired the decoupled capture-rate and OS-level input architecture used here. `EchoSight-Gemplay` is an independent project and is not affiliated with or endorsed by Lumine Research.

---

## Contributing &amp; License
Contributions are welcome — see [CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md).  
Licensed under the **Apache License, Version 2.0** ([LICENSE](LICENSE)).
