# Batch Prepare Chunks — Backlog Spec

**Status:** Deferred (do not implement yet — drafted while preparing/recording sessions).  
**Goal:** Queue and prepare multiple finished raw EchoSight sessions in one click/command instead of babysitting `1. Prepare Chunks` one session at a time, while keeping EchoSight's existing one-folder-per-session layout under `formatted/control/distill/<session_name>/`.

---

## Current State (What Already Exists)
- **`src/echosight/distillation.py`:**
  - `prepare_session(...)` prepares a single session into `<work_dir>` (supports `mux_workers`, default `min(6, cpu_count // 2)`, and skips already-muxed MP4s).
  - `prepare_multi_session(...)` already exists and accepts multiple raw sessions, writing them into **one combined** `<work_dir>` manifest.
  - CLI `echosight_pipeline.py prepare <session_dir> [<session_dir> ...] --out <work_dir>` already accepts `nargs="+"`, **but** does **not** expose `--mux-workers` yet.
- **`src/echosight/hub/tabs/distill_tab.py`:**
  - `1. Prepare Chunks` currently calls single-session `prepare_session(...)` only; there is no multi-select queue or sequential batch-prepare runner.

---

## Requirements

### 1. Hub UI (`3. Distill` Tab) — Multi-Session Prepare Queue
- Allow selecting multiple raw sessions (checkboxes or multi-select list, plus quick filters):
  - **Modern only** (has `cursor_visible` + `fg_window` + `audio_stereo.wav`)
  - **Unprepared only** (no existing `chunks_manifest.json` under `formatted/control/distill/<session_name>/`)
  - **Filter by game / tag** (e.g., `recovery`, `combat`, `Palworld`)
- Add a **`Batch Prepare Selected`** action that loops **sequentially** through the queue, calling `prepare_session(...)` into each session's own `formatted/control/distill/<session_name>/` folder (matching existing disk layout and keeping per-session retry/exclusion clean).
- Show per-session progress (`pending` → `transcribing mic` → `muxing k/N` → `done` / `skipped` / `error`) + overall queue progress and a **Cancel** button (cancels cleanly between/within ffmpeg workers without leaving corrupt manifests).
- **Resumable & non-destructive:** Skip sessions that are already prepared & fingerprinted (or offer explicit `Re-prepare` checkbox). On failure in one session, log the error and continue to the next session, printing a final summary (`succeeded / skipped / failed`).
- **Safety / Guardrail Parity:**
  - Never allow preparing an actively recording session (disable/skip current recording path).
  - Run `check_game_name_safety` / Safety Guard check before queueing.
  - Respect the existing **Include Mic Narration** toggle per session (warn cleanly if a session lacks `mic_thinkaloud.wav` rather than aborting the whole queue).

### 2. CLI Ergonomics (`echosight_pipeline.py prepare`)
- Add **`--per-session`** (or separate `--out-root <distill_root>`) so users can pass a list of sessions or a parent directory (`--discover`) and still get one `distill/<session_name>/` folder per session instead of one giant combined manifest.
- Expose **`--mux-workers N`** (default `DEFAULT_MUX_WORKERS`) so users can throttle CPU usage (e.g. `--mux-workers 1` or `2` for quiet background prep vs. max speed overnight).
- Optionally add **`--skip-prepared`** and **`--modern-only`** flags for unattended overnight prep scripts.

### 3. Optional Recording-Time Note (Deferred / Separate Concern)
- Keep heavy `ffmpeg` `libx264` chunk muxing **separate from live recording** by default (saturating CPU/disk risks `stale_dxgi`, 30 Hz input jitter, and audio dropouts).
- If a low-priority background mode is ever desired later, gate it on `--mux-workers 1` + Windows `BELOW_NORMAL_PRIORITY_CLASS` (and validate zero timing impact first).

---

## Nice-to-Have Follow-Ups (Keep Separate From Batch-Prepare PR)
- **Batch Submit / Dry-Run:** Multi-session summary showing total chunks, HIGH/LOW split, and estimated Gemini tokens across queued folders before uploading (still defaulting `Poll until done` to **OFF** per `GEMINI.md`).
- **Recovery Target Priority:** Wire `DeterministicArbiter` `STALL` / `LOOP_WARN` / `RECOVERY_1` transitions into `select_target_windows(...)` so recovery drills aren't dropped by the 36-target/chunk cap.

---

## Minimal Acceptance Criteria When Implemented
1. Selecting 5+ modern raw sessions in `3. Distill` and clicking **Batch Prepare Selected** produces 5 independent, resumable `formatted/control/distill/<session_name>/` folders compatible with existing `submit`, `collect`, and `format_dataset.py --stateful`.
2. Cancelling mid-queue stops cleanly with zero corrupt `chunks_manifest.json` files; re-running skips already-completed sessions.
3. A single bad/incomplete session (e.g., missing `audio_stereo.wav`) is logged and skipped without aborting the rest of the batch.
4. `echosight_pipeline.py prepare ... --out-root ... --mux-workers N` passes unit tests covering per-session isolation, skip-prepared, and worker clamping.
