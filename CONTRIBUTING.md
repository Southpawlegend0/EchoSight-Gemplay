# Contributing to EchoSight // GemPlay

Thank you for your interest in contributing to EchoSight!

## Project Architecture
The codebase is intentionally modular so new milestones (Gemma 4 live inference, DAgger human-in-the-loop, Phase 2 A/B experiments) plug in cleanly:

- `src/echosight/config.py` — `CaptureConfig`, `HubSettings`, and JSON `ConfigStore`.
- `src/echosight/win32_input.py` — Pure user-mode `WM_INPUT`, `GetAsyncKeyState`, `SendInput`, DPI awareness, and desktop overlay helpers.
- `src/echosight/capture_video.py` — 5 Hz `dxcam` DXGI capture + async JPEG writer.
- `src/echosight/capture_audio.py` — Selectable WASAPI loopback capture, ITU-R stereo 2ch fold-down, silence padding, and live RMS metering.
- `src/echosight/format_dataset.py` — Streaming Raw-to-Control dataset formatter (`1280×720` JPEG + `200 ms` `16 kHz` mono WAV with rolled-over WAV segment support and boundary-continuous adaptive FIR anti-aliasing).
- `src/echosight/safety_guard.py` — Pure user-mode read-only Last-Chance Online/Anti-Cheat Safety Guard (`CreateToolhelp32Snapshot`, SCM `OpenSCManagerW`/`QueryServiceStatus`, and `EnumWindows`/`GetWindowThreadProcessId`).
- `src/echosight/services/` — Canonical `RecorderService`, `ReplayService`, and `TelemetryBus` shared by both CLI and GUI.
- `src/echosight/hub/` — Modular `customtkinter` Control Hub (`app.py`, `overlay.py`, `setup_wizard.py`, and `tabs/`). Compatibility shims `hub/recorder_service.py` and `hub/replay_service.py` re-export canonical services for legacy imports.

## Development Setup (Windows)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
pytest -v
```

## Contribution Guidelines
1. **Preserve Safety Guardrails:** Pull requests introducing kernel drivers, memory hooks, graphics API hooks, or online/multiplayer game targeting will not be accepted.
2. **Raw-Data-First Discipline:** Keep raw capture decoupled from `format_dataset.py` so Phase 2 A/B experiments can re-format existing captures without re-recording.
3. **Add Tests:** New services, formatters, and Hub components should include unit tests in `tests/`.
4. **Lint & Format:** Run `ruff check src tests scripts` and `pytest -v` before opening a PR.
