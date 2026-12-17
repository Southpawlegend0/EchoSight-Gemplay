# Security & Anti-Cheat Policy

## Strictly Single-Player Offline Titles Only
EchoSight // GemPlay is an open-source research and experimentation harness for **single-player, offline** 3D games and local simulation environments.

- **Never** run this harness against online, multiplayer, competitive, or anti-cheat-protected titles.
- **Not Anti-Cheat Exempt:** Using standard Windows user-mode APIs (`dxcam`, `WASAPI`, `WM_INPUT`, `SendInput`) protects your host OS from kernel-driver instability, but it does **not** make automation safe or permitted in anti-cheat-protected games. Running any input-simulation harness alongside anti-cheat software risks account bans.
- **Always** close `EchoSight.exe` and terminate any background CLI harness processes before launching anti-cheat-protected games.

## Strictly Windows User-Mode Architecture
To protect host OS stability and avoid invasive system modifications, this project enforces the following hard engineering boundaries:

1. **No Kernel Drivers:** Never install or require kernel-level virtual input drivers (such as Interception). All input logging uses `WM_INPUT` + `GetAsyncKeyState`, and all input playback uses standard user-mode `SendInput` with hardware scan codes.
2. **No Game Memory or Graphics Hooking:** Visual capture uses DXGI Desktop Duplication (`dxcam`), audio uses Windows WASAPI loopback (`PyAudioWPatch`), and the floating status overlay is a standard click-through, capture-excluded desktop window (`WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_NOACTIVATE` + `WDA_EXCLUDEFROMCAPTURE`) with zero DirectX/Vulkan hooking or DLL injection.
3. **Fail-Safe Input Release:** Global level-triggered `F10` emergency kill-switch, window-close handlers, and `atexit` hooks release all held keys/buttons (`release_all_active_injectors()`).
4. **Global Input Logging Notice:** While a recording session is actively running, the passive recorder logs keyboard and mouse inputs globally across Windows. Always press `F9` to stop recording before alt-tabbing to browsers, password managers, or sensitive windows.

## API Key Handling
When using an **OpenAI-Compatible API** endpoint instead of a local inference server:
- By default, API keys are **not** written to disk (`store_api_key_in_config: false`).
- Set the `ECHOSIGHT_API_KEY` (or `OPENAI_API_KEY`) environment variable for disk-free operation, or explicitly opt in to storing the key in your local user config (`%APPDATA%\EchoSight\echosight_config.json`), where it is encrypted to your Windows login using **Windows DPAPI** (`CryptProtectData`).
- Never commit `echosight_config.json`, `.env`, or API keys to version control.
