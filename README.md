<p align="center">
  <img src="assets/EchoSight_banner.png" alt="EchoSight // GemPlay" width="380" />
</p>

<h1 align="center">EchoSight // GemPlay</h1>

<p align="center">
  <strong>Open-Source Windows User-Mode Audio-Visual Game Agent Harness</strong><br/>
  5 Hz DXGI Vision &bull; 200 ms Causal WASAPI Audio &bull; 30 Hz Raw Input &amp; 1:1 SendInput Replay
</p>

---

**EchoSight** (`Echo` = raw WASAPI audio, `Sight` = 1440p/720p DXGI vision) is an open-source (Apache 2.0), pure Windows user-mode **5 Hz visual / 200 ms audio / 30 Hz action** passive recorder, 1:1 `SendInput` replay calibration harness, streaming dataset formatter, and desktop Control Hub. Its live autonomous runner mode, **GemPlay**, targets **Gemma 4 12B Unified** locally (or any **OpenAI-compatible API**) and is inspired by ByteDance Seed's Lumine action-chunking recipe.

> **Safety Guardrail:** Strictly **single-player offline titles only**. All capture, audio, input, and overlay features run in standard Windows user-space (`dxcam`, `PyAudioWPatch`, `WM_INPUT`, `SendInput`, click-through desktop window) with zero kernel drivers and zero game hooks. Always close `EchoSight.exe` before launching any online or anti-cheat-protected game. See [SECURITY.md](SECURITY.md).

---

## Key Features
- **EchoSight // Control Hub (`EchoSight.exe`):** Layered obsidian/slate Windows desktop app with native Windows 11 dark title bar, Per-Monitor V2 DPI awareness, 1-click Explorer links to your raw and formatted folders, and live storage telemetry.
- **GemPlay Live Agent Tab (Milestone 5 Preview):** Built-in endpoint config & health-check tab for **Gemma 4 12B Unified** (local `Unsloth Studio` / `llama-server`) or any **OpenAI-compatible API** (`ECHOSIGHT_API_KEY`), with rolling RTT latency readout (`<250 ms` target), `enable_thinking` / MTP status indicators, and 1-click **Pause / Take Over** fail-safe key release. *(Closed-loop autonomous inference arrives in Milestone 5.)*
- **Semi-Guided First-Run Setup Wizard:** Automatically guides new users through OS readiness checks, storage paths, WASAPI audio source selection, floating HUD overlay preferences, and **Local Server vs. OpenAI-Compatible API** setup.
- **Selectable WASAPI Loopback Audio:** Choose **Windows Default Output** or any specific loopback device (e.g., *SteelSeries Sonar - Gaming*, headphones, virtual audio cables), with **Stereo 2ch fold-down** (4× smaller files for 7.1/Sonar while preserving L/R directional balance), silence-gap alignment, and a live stereo VU meter.
- **Anti-Cheat-Safe Floating Status Overlay:** Click-through, always-on-top borderless desktop HUD (`WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_NOACTIVATE`) with variable transparency (`20%`–`100%`), corner presets or free drag positioning, and real-time recording/frame/audio/disk health hooks.
- **1:1 `SendInput` Replay Harness:** Hardware scan-code playback (`KEYEVENTF_SCANCODE`) + relative mouse deltas (`MOUSEEVENTF_MOVE`) with sub-pixel mouse scaling, 5 Hz window-token verification mode, and guaranteed key release on `F9` / `F10` / close.
- **Zero-RAM-Spike Streaming Dataset Formatter:** Converts raw 1440p JPEGs + WASAPI audio into clean Control-baseline datasets (`1280×720` JPEGs + `200 ms` `16 kHz` mono PCM WAVs + `dataset.jsonl`) while leaving raw captures untouched for future Phase 2 A/B experiments.
- **Local or OpenAI-Compatible API Support:** Connect to a local `Unsloth Studio` / `llama-server` instance (e.g., Gemma 4 12B on a dedicated compute GPU) or any OpenAI-compatible remote API with Bearer key auth (`ECHOSIGHT_API_KEY` env var or optional local config).

---

## Quick Start

### Option A: Standalone Windows Executable (GitHub Releases or Local Build)
1. Download `EchoSight.exe` from GitHub Releases (or build `dist\EchoSight.exe` locally via `scripts\build_exe.py`, since `dist/` is git-ignored).
2. Complete the 4-step **Guided Setup Wizard** (or click *Skip* to use defaults).
3. In the **1. Recorder** tab, choose your game tag, capture resolution, and WASAPI audio source, then press **`F9`** in-game to start/stop recording (or **`F10`** anytime as a level-triggered emergency stop).

### Option B: Run From Source (PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"

# Launch the Control Hub GUI
python -m echosight.hub
```

### CLI Tools (Headless / Automation)
```powershell
# Verify Windows scaling, pointer precision, DXGI, WASAPI, and WM_INPUT
python scripts/verify_env.py

# Passive recorder (F9 start/stop, F10 exit)
python -m echosight.recorder --game schedule_i --audio-mode stereo

# 1:1 SendInput replay calibration
python -m echosight.replay --session D:\LumineData\raw\schedule_i\<SESSION_ID> --countdown 5

# Stream-format raw captures into Control baseline (720p + 16 kHz mono)
python -m echosight.format_dataset --raw-dir D:\LumineData\raw\schedule_i --out-dir D:\LumineData\formatted\control
```

---

## Building `EchoSight.exe`
```powershell
.\.venv\Scripts\python.exe scripts\build_exe.py
```
The standalone executable is written to `dist\EchoSight.exe`.

---

## Lumine Action Token Format
Every 200 ms observation window (5 Hz) maps to six 33.33 ms control slices (30 Hz):
```text
<|action_start|> dX dY dZ ; k1 ; k2 ; k3 ; k4 ; k5 ; k6 <|action_end|>
```
Example:
```text
<|action_start|> 92 0 0 ; Shift W ; Shift W ; Shift W ; F W ; F W ; F <|action_end|>
```

---

## License
Licensed under the **Apache License, Version 2.0**. See [LICENSE](LICENSE).
