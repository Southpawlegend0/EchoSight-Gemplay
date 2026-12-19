# Security & Anti-Cheat Policy

## Strictly Single-Player Offline Titles Only
EchoSight // GemPlay is an open-source research and experimentation harness for **single-player, offline** 3D games and local simulation environments.

- **Never** run this harness against online, multiplayer, competitive, or anti-cheat-protected titles.
- **Not Anti-Cheat Exempt:** Using standard Windows user-mode APIs (`dxcam`, `WASAPI`, `WM_INPUT`, `SendInput`) protects your host OS from kernel-driver instability, but it does **not** make automation safe or permitted in anti-cheat-protected games. Running any input-simulation harness alongside anti-cheat software risks account bans.
- **Always** close `EchoSight.exe` and terminate any background CLI harness processes before launching anti-cheat-protected games.

## Strictly Windows User-Mode Architecture
To protect host OS stability and avoid invasive system modifications, this project enforces the following hard engineering boundaries:

1. **No Kernel Drivers:** Never install or require kernel-level virtual input drivers (such as Interception). All input logging uses `WM_INPUT` + `GetAsyncKeyState`, and all input playback uses standard user-mode `SendInput` with hardware scan codes.
2. **No Game Memory or Graphics Hooking:** Visual capture uses DXGI Desktop Duplication (`dxcam`), audio uses Windows WASAPI loopback (`PyAudioWPatch`), and the floating status overlay is a standard click-through, capture-excluded desktop window (`WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_NOACTIVATE` + `WDA_EXCLUDEFROMCAPTURE`, requiring Borderless Windowed mode on Windows 10 2004 / build 19041+ or Windows 11) with zero DirectX/Vulkan hooking or DLL injection.
3. **Fail-Safe Input Release:** Global level-triggered `F10` emergency kill-switch (always active even when `F9` toggle is disabled), window-close handlers, `SetConsoleCtrlHandler` / `SIGTERM` / `SIGINT`, and `atexit` hooks release all held keys/buttons (`release_all_active_injectors()`).
4. **Last-Chance Online/Anti-Cheat Safety Guard:** When enabled (default ON in both Setup Wizard and Settings, as well as CLI recorder/replay), EchoSight polls every 1 second using strictly read-only Windows APIs: the process name list (`CreateToolhelp32Snapshot`, zero `OpenProcess` calls), active `SERVICE_RUNNING` status of known anti-cheat services (`QueryServiceStatus`, ignoring stopped services and idle boot drivers), and visible top-level desktop windows (`EnumWindows` + `GetWindowThreadProcessId` to exclude browser/editor/launcher executables rather than loose title substrings). If an active anti-cheat runtime or service starts and **Auto-Exit on Anti-Cheat** is enabled (default ON), EchoSight immediately halts capture/replay, releases all held inputs, writes a log entry, and closes itself automatically. For protected game windows/exes (or when Auto-Exit is disabled), it halts all hooks and displays a top-most 1-click exit alert. Users can inspect or customize the watchlist in Settings (with explicit warnings before overriding built-in protections).
5. **Global Input Logging Notice:** While a recording session is actively running, the passive recorder logs keyboard and mouse inputs globally across Windows. Always press `F9` to stop recording before alt-tabbing to browsers, password managers, or sensitive windows.

## API Key Handling
When using an **OpenAI-Compatible API** endpoint instead of a local inference server:
- By default, API keys are **not** written to disk (`store_api_key_in_config: false`).
- Set `ECHOSIGHT_API_KEY` (for cloud/OpenAI-compatible endpoints) or `ECHOSIGHT_LOCAL_API_KEY` (for local endpoints; `ECHOSIGHT_API_KEY` is never sent to `local` endpoints) for disk-free operation, or explicitly opt in to storing the key in your local user config (`%APPDATA%\EchoSight\echosight_config.json`), where it is encrypted to your Windows login using **Windows DPAPI** (`CryptProtectData`, fail-closed — never falls back to plaintext). Legacy unprefixed plaintext keys found in older config files trigger a load warning and are automatically re-encrypted with DPAPI on the next save.
- `httpx` and `httpcore` loggers are pinned to `WARNING` in file logging so endpoint URLs containing query parameters or credentials are never written to `%APPDATA%\EchoSight\logs\echosight.log`.
- Never commit `echosight_config.json`, `.env`, or API keys to version control.
