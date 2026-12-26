# EchoSight C++ SWA Runner (`echosight_runner.cpp`)

`runtime/echosight_runner.cpp` is the isolated thin C++ runner used by **Tab 5 (`GemPlay`) → `EchoSight C++ SWA`** (`src/echosight/swa_runner.py`). It links directly against prebuilt `llama.cpp` shared libraries (`llama`, `mtmd`, `llama-common`, `ggml`) to eliminate HTTP, JPEG, and base64 overhead during 5 Hz stateful inference:

- **Pinned Zone A + True SWA Ring Buffer (`swa_full=false`):** Keeps the system prompt pinned at `0..zone_a_pos` and automatically re-evaluates cached Zone A tokens on `RSTB`/auto-reset if `kv_swa` evicts pos `0` past 2,048 tokens.
- **Zero-Copy Binary IPC:** Raw RGB24 frames + 16 kHz float32 mono PCM over binary `stdin`, returning JSON-lines on `stdout` (`PING`, `INIT`, `RSTB`, `TICK`, `QUIT`).
- **Native `draft-mtp` + Hardwired L0 Prefill:** Supports Gemma 4 12B Unified MTP speculative decoding (`--spec-type draft-mtp`) and L0 `<|channel>thought\n<channel|>` prefill.

> **Backend Status:** Verified on **Windows 11 + AMD ROCm 7** (`ggml-hip.dll`, Radeon AI PRO R9700). Because `echosight_runner.cpp` only calls standard `llama.cpp` / `mtmd` C APIs, linking against **CUDA-backed `llama.cpp`** DLLs (`ggml-cuda.dll`) is slated as a planned option for NVIDIA users *(currently unverified locally; standard HTTP `llama-server` / vLLM / Ollama already works on CUDA today)*.

---

## Required Runtime Layout

`EchoSight.exe` looks for `C:\EchoSight\runtime\bin\echosight_runner.exe` by default (configurable in Tab 5). Place your prebuilt `llama.cpp` headers, import libraries (`.lib`), and runtime DLLs in:

```text
C:\EchoSight\runtime\
├── bin\
│   ├── echosight_runner.exe      # Compiled output
│   ├── llama.dll
│   ├── mtmd.dll
│   ├── llama-common.dll
│   ├── ggml.dll
│   ├── ggml-base.dll
│   ├── ggml-cpu-*.dll
│   └── ggml-hip.dll (+ ROCm 7 DLLs: amdhip64_7.dll, rocblas/, hipblaslt/, ...)
│       # OR ggml-cuda.dll (+ CUDA runtime DLLs) for planned NVIDIA builds
├── include\
│   ├── llama.h, ggml*.h, ...
│   ├── common\                   # common.h, arg.h, log.h, speculative.h, ...
│   └── mtmd\                     # mtmd.h, mtmd-helper.h, ...
├── lib\
│   ├── llama.lib
│   ├── mtmd.lib
│   ├── llama-common.lib
│   ├── ggml.lib
│   └── ggml-base.lib
└── src\
    └── echosight_runner.cpp
```

> **Note:** `echosight_runner.exe` is intentionally **not** attached as a standalone GitHub Release binary because it dynamically links against the ~1+ GB GPU backend DLLs above.

---

## Building on Windows (MSVC x64)

Prerequisites: **Visual Studio 2022 Build Tools** (Desktop development with C++, x64).

From the repository root in PowerShell:

```powershell
Copy-Item -Force "runtime\echosight_runner.cpp" "C:\EchoSight\runtime\src\echosight_runner.cpp"

cmd.exe /c '"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" && cl.exe /nologo /std:c++17 /O2 /arch:AVX2 /EHsc /MD /DNDEBUG /utf-8 /IC:\EchoSight\runtime\include /IC:\EchoSight\runtime\include\common /IC:\EchoSight\runtime\include\mtmd C:\EchoSight\runtime\src\echosight_runner.cpp /Fo:C:\EchoSight\runtime\src\echosight_runner.obj /Fe:C:\EchoSight\runtime\bin\echosight_runner.exe /link /LIBPATH:C:\EchoSight\runtime\lib llama.lib mtmd.lib llama-common.lib ggml.lib ggml-base.lib'
```

*(If your `llama.cpp` build only ships DLLs without `.lib` import libraries, generate them from the DLL exports using `dumpbin /exports` + `lib /def:... /machine:x64`.)*

---

## Verifying the Build

1. **Via Control Hub (`EchoSight.exe`):** Open **Tab 5 (`5. GemPlay`)**, select **`EchoSight C++ SWA`**, confirm the binary path and device (e.g., `ROCm1`, Vision Tokens `266`), and click **`Launch SWA Server`** or **`Health Check (SWA)`**.
2. **Via CLI Benchmark:**
   ```powershell
   .\.venv\Scripts\python.exe scripts\bench_echosight_runner.py --image-max-tokens 192 --audio-ms 200 --ticks 12
   ```

See [docs/STATEFUL_V1_HARNESS_PLAN.md](../docs/STATEFUL_V1_HARNESS_PLAN.md) for the full Stateful V1 architecture and [RESEARCH_FINDINGS.md](../RESEARCH_FINDINGS.md) (`RF-007`) for R9700 latency benchmarks.
