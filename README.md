<div align="center">
  <img src="assets/EchoSight_banner.png" alt="EchoSight // GemPlay Logo" width="280" />
  <h1>EchoSight // GemPlay</h1>
  <p><strong>Open-source, user-space Windows multimodal game-agent harness built for Gemma 4 12B Unified &amp; OpenAI-compatible APIs.</strong></p>
  <p>5 Hz native DXGI vision + causally aligned WASAPI audio loopback &rarr; 30 Hz keyboard &amp; mouse control loop on consumer hardware.</p>

  <p>
    <a href="https://github.com/Southpawlegend0/EchoSight-Gemplay/actions/workflows/ci.yml"><img src="https://github.com/Southpawlegend0/EchoSight-Gemplay/actions/workflows/ci.yml/badge.svg" alt="Windows CI" /></a>
    <img src="https://img.shields.io/badge/Version-0.6.1-0ea5e9" alt="Version 0.6.1" />
    <img src="https://img.shields.io/badge/Platform-Windows%2010%20%2F%2011-0078D6?logo=windows" alt="Windows 10 / 11" />
    <img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white" alt="Python 3.11+" />
    <img src="https://img.shields.io/badge/Target-Gemma%204%2012B%20Unified-1fd4f4" alt="Gemma 4 12B Unified" />
    <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-blue.svg" alt="Apache 2.0 License" /></a>
  </p>
</div>

---

## Why EchoSight?

Large-scale game-agent research (such as ByteDance Seed's Lumine recipe) relies on thousands of hours of gameplay and massive GPU clusters. **EchoSight** is a lightweight, open-source consumer-hardware harness built to test how far a single **Gemma 4 12B Unified** rig (or any OpenAI-compatible multimodal endpoint) can go by trading raw scale for **higher-signal data, English-UI captures, and native audio-visual perception**.

* **Native Audio + Vision (Causal, Zero Label Leakage):** Captures non-blocking, timestamped DXGI frames at **5 Hz** paired with the *preceding* **200 ms** of silence-aligned WASAPI loopback audio (normalized 7.1/5.1 &rarr; stereo fold-down, windowed-sinc anti-aliased to 16 kHz mono for training).
* **Decoupled 5 Hz / 30 Hz Control Loop:** Logs 30 Hz relative mouse deltas (`WM_INPUT`) and ANSI hardware scan-code key states (6 × 33.33 ms slices per 200 ms window) and replays them 1:1 via user-mode `SendInput` (typically `<1 ms` timing drift using high-precision sleep + short spin-wait scheduling).
* **Raw-Data-First A/B Discipline:** Keeps raw captures untouched on disk (variable capture resolution up to native 1440p + stereo audio + 30 Hz sub-ticks) and decouples formatting into a streaming, low-RAM `format_dataset.py` so Phase 2 experiments require **zero re-recording**.
* **Strictly Windows User-Mode (No Kernel Drivers or Game Hooking):** Zero kernel drivers, zero game memory reads, and zero DirectX/Vulkan hooking. The floating HUD overlay uses a click-through desktop window (`WS_EX_TRANSPARENT | WS_EX_NOACTIVATE`) with `WDA_EXCLUDEFROMCAPTURE` (Borderless Windowed on Windows 10 2004+ / Windows 11) so it stays hidden from training frames, backed by a read-only **Last-Chance Online/Anti-Cheat Safety Guard**.

---

## Architecture Overview

**`EchoSight.exe`** is the standalone Windows desktop Control Hub (with a 4-step **Guided Setup Wizard**, dual **EchoSight Sonar / Classic Dark** themes, and a variable-transparency floating HUD), with **GemPlay** as the live runner mode:

1. **Recorder (Passive Capture + Think-Aloud Mic):** Captures variable-resolution frames (`native` 1440p, 1080p, 720p, or 540p via `dxcam` with selectable `device_idx` / `monitor_idx`), selectable WASAPI loopback audio (e.g., *SteelSeries Sonar*, *Windows Default Output*) with a live VU meter, 30 Hz K&amp;M events (`WM_INPUT` relative mouse + keyboard/button edge timestamps + cursor position/visibility + foreground window metadata), `<1 GB` low-disk auto-stop, and optional **Mouse5 (`X2`) Think-Aloud Mic Commentary** (`mic_thinkaloud.wav` silence-padded 16 kHz mono with 300 ms pre-roll / 250 ms post-roll, `mic_ptt_events.jsonl`, and automatic `X2` masking out of `action_token`).
2. **Replay (1:1 Calibration):** Executes 1:1 hardware scan-code `SendInput` replay with countdown, sub-pixel mouse scaling, 5 Hz window-token verification mode, automatic foreground-window focus guard (releases &amp; aborts if focus leaves the target game), and a level-triggered **`F10` emergency kill-switch** + `atexit` key release.
3. **Distill (`echosight_pipeline.py` &amp; `local_teacher/` — Cloud, Local &amp; Two-Pass Hopper Distillation):** Chunks single or multiple raw sessions into **60-second 1080p MP4s** (redacting alt-tabbed non-game windows and enforcing the Safety Guard before mux/upload), runs either file-based **Gemini Batch API** (`gemini-3.8-flash`, default `5.0 FPS`, density-gated `MEDIA_RESOLUTION_HIGH`, `--dry-run` cost estimation, pre-flight `models.get`, and `usageMetadata` tracking) **or** the **`distill-local`** OpenAI-compatible batch runner. **New in v0.5.0:** Includes a standalone, Docker-hardened **Two-Pass Local Teacher &amp; Read-Only Hopper Pipeline** (`local_teacher/` + `src/echosight/local_ingest.py`) with 1-click **Send to Local Hopper** and a configurable **Local Teacher Hopper &amp; Batch Manager** card in Tab 3 (custom Hopper Root, fixed batch-size locking, 24h `HH:MM` Cron stop windows, parallel CPU Audio Team via `CED` ONNX + `CLAP2` + conditional `Qwen3-ASR 1.7B` &amp; `ForcedAligner`, Pass 1 sliding-window Vision, Pass 2 fusion with a **Gemini Graduation Rubric** targeting the top ~10–20% hardest/ambiguous clips, and `train_gemma4.jsonl`-compatible SFT export). Supports strict **`Local` / `Cloud` / `Both`** mode isolation (hard `allow_cloud=False` block in Local mode + separate DPAPI-encrypted cloud vs. local keys), enforces a **27-tag canonical `event_type` taxonomy** (across `movement`, `combat`, `world`, `state`), **10-mode `ui_mode` enum**, `audio_cue` &amp; `needs_thought` training flags, compact first-person agent POV rules, and `teacher_model` provenance to generate native Gemma 4 **`<|channel>thought\n...\n<channel|>`** traces without overwriting ground-truth actions.
4. **Dataset Formatter (`format_dataset.py` — Control &amp; Stateful SWA Trajectories):** Streams audio slices directly from disk (atomic manifest swap, sample-rate-adaptive anti-alias FIR filtering for 44.1–192 kHz, trailing-200 ms stall clamping, `stale_dxgi` &amp; alt-tab filtering enabled by default) into either clean Control-baseline datasets (`1280×720` JPEGs + causally aligned `200 ms` `16 kHz` mono PCM WAVs + `dataset.jsonl`, with optional Distill merge) **or** **`--stateful` 16–24 tick multi-turn SWA trajectories** (`stateful_trajectories.jsonl` with `DeterministicArbiter` 5-slot headers, single-pass `864×480` gameplay + `1056×576` hi-res menu frames, native-scaled high-contrast cursor painting, teacher `threat_level` `T0`–`T4` mapping without target leakage, `L0`/`L1`/`L2` thought parity, and configurable telemetry &amp; action-history dropout).
5. **GemPlay (Live Agent — Local Server, Isolated C++ SWA Runner &amp; API):** Configures local **Gemma 4 12B Unified** via either standard HTTP (`Unsloth Studio` / `llama-server`), the **Isolated Thin C++ SWA Runner (`EchoSight C++ SWA`)**, or any **OpenAI-compatible API** (with fail-closed Windows DPAPI encryption or `ECHOSIGHT_API_KEY` env var). **`EchoSight C++ SWA`** (`runtime/echosight_runner.cpp` + `src/echosight/swa_runner.py`) links against isolated prebuilt ROCm 7 `llama.cpp` DLLs (`llama.dll`, `mtmd.dll`, `llama-common.dll`, `ggml-hip.dll`), delivering **Pinned Zone A** (with automatic `kv_swa` eviction re-eval past 2,048 tokens), a **true 1,024-token SWA ring buffer (`swa_full=false`)**, **raw RGB24 + 16 kHz F32 PCM binary IPC** (zero HTTP/JPEG/base64), **native `draft-mtp` speculative decoding**, **hardwired L0 empty-thought prefill (`<|channel>thought\n<channel|>`)**, `image_max_tokens=266` default for `hi_res_menus` parity, and persistent **Launch / Stop SWA Server**, **Health Check (`PING` / smoke check)**, and **Async MTP** controls in Tab 5—cutting stateful R9700 TTFT by **`2.25×–3.79×`** (`140 ms` at `img=80`, `162 ms` at `img=128`, **`135 ms` single-pass `864×480` at `img=192`**, `218 ms` at full `img=266`; see [RESEARCH_FINDINGS.md](RESEARCH_FINDINGS.md) `RF-007` and [docs/STATEFUL_V1_HARNESS_PLAN.md](docs/STATEFUL_V1_HARNESS_PLAN.md)). *(Verified on AMD ROCm 7; an optional **CUDA-backed `llama.cpp`** runner build is slated for NVIDIA users—currently unverified locally, though standard HTTP `llama-server` / vLLM / Ollama already works on CUDA today.)*
6. **Health &amp; Settings (Tabs 6–7):** Built-in OS readiness dashboard (100% DPI scaling, Enhance Pointer Precision OFF, `WDA_EXCLUDEFROMCAPTURE` OS support, DXGI, WASAPI, `WM_INPUT`, plus optional Distillation toolchain checks), live overlay/theme controls, **DPAPI key-storage opt-in**, **Think-Aloud Mic Commentary** controls, per-game YAML profiles (`configs/game_profiles/`), and the configurable **Last-Chance Online/Anti-Cheat Safety Guard**.

### Control Hub Walkthrough (All 7 Tabs)

| 1. Recorder &amp; Session Preview | 2. 1:1 SendInput Replay |
| :---: | :---: |
| ![1. Recorder](assets/screenshots/tab1_recorder.png) | ![2. Replay](assets/screenshots/tab2_replay.png) |

| 3a. Teacher Distillation (Single Session) | 3b. Local Teacher Hopper (30s Docker) |
| :---: | :---: |
| ![3a. Distill Single Session](assets/screenshots/tab3_distill.png) | ![3b. Distill Local Hopper](assets/screenshots/tab3_distill_hopper.png) |

| 4. Dataset Formatter (Control &amp; Distill Merge) | 5. GemPlay (Live Agent / API) |
| :---: | :---: |
| ![4. Dataset Formatter](assets/screenshots/tab4_formatter.png) | ![5. GemPlay](assets/screenshots/tab5_gemplay.png) |

| 6. Environment Health Dashboard | 7. Settings, Overlay &amp; Safety Guard |
| :---: | :---: |
| ![6. Health](assets/screenshots/tab6_health.png) | ![7. Settings &amp; Safety Guard](assets/screenshots/tab7_settings.png) |

---

## Online &amp; Anti-Cheat Last-Chance Safety Guard

EchoSight includes a built-in, **pure Windows user-mode** safety net (enabled by default in both the **First-Run Setup Wizard** and **Tab 7: Settings**) in case you forget to close `EchoSight.exe` before launching an online or anti-cheat-protected game:

* **Zero Invasive APIs:** Polls every **1 second** using strictly read-only standard Windows APIs: `CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS)` (executable names only — **zero `OpenProcess` calls**), read-only Service Control Manager (SCM) status checks (`OpenSCManagerW(SC_MANAGER_CONNECT)` + `QueryServiceStatus` for `SERVICE_RUNNING` only — never blocking on stopped services or idle boot-resident kernel drivers like `vgk.sys`), and `EnumWindows` / `GetWindowTextW` (ignoring browsers, VS Code, terminals, Discord, Steam, `vgtray.exe`, and EchoSight itself to avoid false positives).
* **Auto-Exit on Anti-Cheat (Toggleable, Default ON):** If an active per-session anti-cheat runtime launches, EchoSight immediately halts any recording/replay, releases all held keys, logs the trigger to `%APPDATA%\EchoSight\logs\echosight.log`, and **closes `EchoSight.exe` automatically**.
* **Last-Chance Alert on Protected Titles:** If a protected online game window or `.exe` opens (or Auto-Exit is toggled OFF), EchoSight immediately halts capture/replay, releases all held keys, and pops a top-most warning dialog with a 1-click **"Close EchoSight Now (Recommended)"** button.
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

## Current Status & Milestones

> **Safety &amp; Anti-Cheat Disclaimer:** Intended strictly for **single-player / offline** gameplay research and local benchmarking. **Not recommended or supported for use with anti-cheat-protected or online/multiplayer games.** Even standard Windows user-mode input (`SendInput`) can violate game Terms of Service or trigger anti-cheat detection—always close `EchoSight.exe` before launching any online or protected title. See [SECURITY.md](SECURITY.md).

* **5-Game 20 h Pilot Corpus:** Targeted, English-UI single-player gameplay across **Cyberpunk 2077**, **Palworld**, **Sons of the Forest**, **Schedule 1**, and **Dying Light 2** (with bundled per-game keybinding/goal profiles in `configs/game_profiles/*.yaml`).
* **Milestones:**
  * [x] **Harness &amp; Hub (`EchoSight // GemPlay`):** Modular desktop Control Hub, Guided Setup Wizard, selectable WASAPI audio + stereo fold-down, variable capture resolution, click-through `WDA_EXCLUDEFROMCAPTURE` HUD, DPAPI key encryption, CI lint &amp; unit tests.
  * [x] **Milestone 2 (Live Verified on *Palworld*):** Passive 5 Hz / 30 Hz recorder, 1:1 `SendInput` replay verification, and streaming `format_dataset.py` Control-baseline pipeline.
  * [x] **v0.6.1 Stateful Architecture, Layer 2 Arbiter &amp; SWA Runner (`RF-001`–`RF-007`):** Verified stateful Gemma 4 12B C++ runner (`runtime/echosight_runner.cpp` + `src/echosight/swa_runner.py`), Tab 5 `EchoSight C++ SWA` Launch/Stop/PING/Async MTP controls, Layer 2 `DeterministicArbiter` (`src/echosight/arbiter.py`), `--stateful` 16–24 tick trajectory packer (`format_dataset.py`), teacher `threat_level` (`T0`–`T4`), and full adversarial audit fixes (`125` passing tests).
  * [ ] **Milestone 3 (In Progress):** Passively accumulate the 15–30 hour 5-game pilot corpus.
  * [ ] **Milestone 4:** Unsloth BF16 LoRA (`r=64`/`128` on Colab/cloud) or 4-bit QLoRA (local R9700) fine-tune &amp; GGUF adapter export for Gemma 4 12B Unified (`UD-Q4_K_XL` / `Q8_0`).
  * [ ] **Milestone 5:** Closed-loop `GemPlay` 5 Hz streaming inference + DAgger human-takeover logging *(plus slated CUDA-backed `llama.cpp` SWA runner option for NVIDIA users)*.
  * [ ] **Phase 2 A/B Experiments:** Log-scaled mouse buckets, transition oversampling &amp; action-history dropout, stereo `[AUDIO:L80]`/`[AUDIO:R60]` tags, foveated dual-crop vision, and 8-px self-HUD telemetry strip.

---

## v0.6.0 Empirical Findings &amp; Architecture Adjustments (`RF-001`–`RF-007`)

Real hardware benchmarking on the dedicated **AMD Radeon AI PRO R9700 (32 GB, `ROCm1`, `-30%` PL, ASPM OFF)** drove four concrete architectural adjustments over the initial stateless 4-frame baseline (full reproducible logs in [RESEARCH_FINDINGS.md](RESEARCH_FINDINGS.md) and locked spec in [docs/STATEFUL_V1_HARNESS_PLAN.md](docs/STATEFUL_V1_HARNESS_PLAN.md)):

<p align="center">
  <img src="assets/echosight_v060_architecture.png" alt="EchoSight v0.6.0 Stateful Gemma 4 12B Architecture & RF-007 Benchmarks" width="960" />
</p>

1. **Isolated Thin C++ SWA Runner (`2.25×–3.79×` Faster Stateful TTFT — `RF-007`):** Standard OpenAI `/v1/chat/completions` history re-sent base64 JPEGs and stripped prior `input_audio`, causing a `+126–608 ms` stateful TTFT penalty. Linking a lean standalone C++ runner (`runtime/echosight_runner.cpp` + `src/echosight/swa_runner.py`, toggleable in **Tab 5: GemPlay**) directly against isolated prebuilt ROCm 7 DLLs (`llama.dll`, `mtmd.dll`, `llama-common.dll`, `ggml-hip.dll`) with **Pinned Zone A (`0..P`)**, a **true 1,024-token SWA ring buffer (`swa_full=false`)**, **raw RGB24 + F32 PCM binary IPC**, **native `draft-mtp` (`n_max=6`)**, and **hardwired L0 prefill (`<|channel>thought\n<channel|>`)** dropped stateful TTFT from **`315 → 140 ms`** (`img=80`) and **`826 → 218 ms`** (`img=266`) with zero rollover stutter past 1,024 tokens.
2. **Real-Frame Vision Sweet Spot (`img=192` Single-Pass `864×480`):** Zero-shot legibility tests on real 1080p *Cyberpunk 2077* combat &amp; inventory frames proved `img=80` hallucinated HUD numbers (`100/100`), `img=128` had minor single-digit slips (`95 → 56`), while **`img=192`** read **100% exact HP/ammo/menu text** (`130`, `012/0570`, `95`, `012/0540`, `5 LEVEL`, `3 STREET CRED`). Single-pass `cv2.INTER_AREA` downscaling (`1080p → 864×480`, aligned to Gemma 4's `48×48` effective patch stride) cut image-only TTFT to **`135.2 ms`** (`-6.8 ms`) and halved IPC bytes (`2.76 → 1.24 MB`), reserving `img=266` (`1056×576`) for safe-menu `inspect_hi_res()`.
3. **Resilient 5-Slot Plain-Text Arbiter (`[THREAT CTRL CUR AUD THINK]`):** Replaced `<unused*>` embedding surgery with a compact, scaffoldable plain-text header (100% training coverage + 20–30% dropout to neutral sentinels `T?`, `CUR:?`, `AUD:?`). Real *Cyberpunk 2077* captures showed `cursor_visible=True` on `0 / 9,132` frames (software cursor), directly motivating the 3-state **`CUR:?`** sentinel. Added **`T4` damage reflex lockout** (`L0` forced), **`T1 → T0` 2-minute calm decay**, and motion-coupled `STALL`/`LOOP_WARN → RECOVERY_1` gating.
4. **SFT &amp; Live Parity:** Keep raw recordings untouched at 1080p; format Milestone 4 SFT into **16–24 tick packed trajectories** (`~2–3K` tokens so local SWA crosses the 1,024-token boundary and global layers practice attending back to pinned Zone A) with matching `864×480` frames, `30–50%` action-history dropout, and **one-key DAgger takeover** planned for Milestone 5.

---

## Optional Two-Pass Local Teacher &amp; Read-Only Hopper Architecture (v0.5.0)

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
- **Pass 2 Gemma 4 SFT (`train_gemma4_local.jsonl`):** 4-frame recorded `frame_rel` refs + segment-aware `audio_slice` + validated 10-mode `ui_mode` + first-person `<|channel>thought\n...\n<channel|><|action_start|>...<|action_end|>`

---

## System Requirements

EchoSight works on **any modern Windows 10/11 PC** (NVIDIA, AMD, or Intel display GPUs) — no specialized hardware is required for recording, 1:1 replay, or dataset formatting:

* **OS:** Windows 10 / 11 (64-bit) with Python 3.11+ (or standalone `EchoSight.exe`).
* **Display &amp; Audio:** Any DXGI-compatible GPU and active Windows audio output (variable capture resolution from `540p` up to native `1440p+`).
* **Storage:** ~8 GB/hr observed at 1080p (plan ~10–14 GB/hr for native 1440p captures, or ~160–250 GB for a 20-hour pilot); configurable to any drive in Setup with automatic `<1 GB` low-disk stop protection.
* **Inference (Optional — for Milestone 5 GemPlay):** Any local OpenAI-compatible server (`llama.cpp`, Unsloth Studio, vLLM, LM Studio, Ollama on NVIDIA or AMD GPUs) **or** any remote OpenAI-compatible API key.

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

### Option B: Build Standalone `EchoSight.exe`
```powershell
.\.venv\Scripts\python.exe scripts\build_exe.py
# Output: dist\EchoSight.exe (built with --noupx, certifi CA bundle, and rotating crash logs)
```
> **Note on Windows SmartScreen:** Locally built `EchoSight.exe` binaries are unsigned (`codesign_identity=None`), so Windows SmartScreen may show an "Unknown publisher" prompt on another machine. Build locally from source (or run directly via `python -m echosight.hub`) if you prefer transparent Python execution. Runtime logs and unhandled tracebacks are written to `%APPDATA%\EchoSight\logs\echosight.log`.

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

## Action Token &amp; Stateful Turn Spec (Lumine vs. EchoSight)

EchoSight keeps the core **Lumine 5 Hz → 30 Hz** action-chunk contract intact (used verbatim in Control-baseline `dataset.jsonl`), and extends it in **`--stateful` V1** (`stateful_trajectories.jsonl`) for audio-visual perception, reflex safety, and consumer-GPU SWA inference.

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
