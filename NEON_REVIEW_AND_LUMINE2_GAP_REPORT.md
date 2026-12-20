# EchoSight // GemPlay — Full Review & Lumine 2 Gap Report (Handoff for Gemini Neon)

**Prepared:** 2026-12-19  
**Reviewed Commit:** `b0a9b07` (v0.3.0)  
**Scope:** Full read-only audit of EchoSight (capture/timing/Win32/safety, distillation/formatter/config/tests, Control Hub GUI/UX/packaging, live screenshots) **plus** architectural comparison against **Lumine 2** (`arXiv:2612.02332`, *Lumine 2: An Open Generalist Agent for Completing Full-Length AAA Games*, Dec 2026).  
**Status:** **Handoff ready for Gemini Neon** — **no code was modified** during this review. All items below include exact file paths, line numbers, and concrete acceptance criteria so Neon can execute in clean, testable batches.  
**Confirmed User Decisions (2026-12-19):** (1) **Phase 0 and Phase 1** are both in scope (Phase 0 → Phase 1). (2) **Keep `;` delimiter** (EchoSight already spells `Semicolon`, zero collision). (3) **Mouse5 (`X2`) Think-Aloud PTT** confirmed — built directly into EchoSight with selectable microphone, PTT/mode options, and `X2` masked out of `action_token` when active. (4) **5-game 20 h pilot** (*Cyberpunk 2077*, *Palworld*, *Sons of the Forest*, *Schedule 1*, *Dying Light 2*). (5) **On-demand Lumine 2 catalog** kept out of always-on context.

> **Note on Non-Negotiable Guardrails (`GEMINI.md` / `SECURITY.md`):** Preserve strictly single-player offline targeting, pure Windows user-mode APIs (`dxcam`, `PyAudioWPatch`, `WM_INPUT`, `SendInput`), zero kernel drivers, global `F9` / level-triggered `F10` fail-safes, fail-closed DPAPI key storage (preferring `GEMINI_API_KEY` env var), and `Poll until done` defaulted OFF in the Hub.

---

## 0. Executive Summary & Real-World Context

EchoSight v0.3.0 has a **solid user-mode engineering core**: x64 Win32 struct sizes/offsets are verified exact, zero kernel drivers or `OpenProcess` calls exist, fail-safe `F10`/exit cleanup is strong, DPAPI encryption is fail-closed, and most pilot blockers from `ECHOSIGHT_AUDIT_REPORT.md` (`H1`, `H2`, `H4`, `M1–M3`, `L4`, `L5`, `L7`, `L8`, `G1`, `G2`, and `E1` via WinGet auto-discovery) are already fixed.

However, **four strategic realities** should govern the next engineering cycle:

1. **Time-Sensitive Distillation Cost Cliff:** `gemini-3.8-flash` is GA and valid. Introductory Batch API pricing (**$0.375 / $1.875 per 1M input/output tokens**) is scheduled to **double on January 1, 2027** ($0.75 / $3.75 per 1M). Fixing Distill P0 items and running any pilot/initial corpus batch before Dec 31 halves spend.
2. **Real Corpus Reality (`audit_screenshots/tab1_min.png`):**
   - Current capture library: **3h 29m 16s across 95 sessions = 28.17 GB** (*Palworld* 70.2%, *Cyberpunk 2077* 29.8%).
   - **~2.2 min average session length** — *shorter* than Distill's 3-minute chunk window, yet Tab 3 only submits 1 session per job.
   - **~8.1 GB/hr observed disk usage** (at 1080p) — ~2× the documented `"~3–5 GB/hr for native 1440p"` estimate in `README.md:167` and the Setup Wizard. Expect **120–200+ GB** for a 15–30 hr pilot (more at native 1440p).
3. **Gemma 4 12B Unified Format Mismatch:** Current code emits `<thought>...</thought>` and puts `<|think|>` verbatim in `system`, unmaterialized 96 kHz stereo audio offset dicts, and unconditioned hybrid Control+Distill rows. Gemma 4's native reasoning format is **`<|channel>thought\n...\n<channel|>`**.
4. **Major Deviations from Lumine 2 (`arXiv:2612.02332`):** Lumine 2 succeeds at full-length AAA completion (*Cyberpunk 2077* in 23.7 h, unseen *Phantom Liberty* zero-shot) largely because of **two-timescale memory (`SASH`)**, **true adaptive thinking**, **mouse quantization (multiples of 5)**, **95% idle-step discard + sequence packing**, **dual relative+absolute cursor logging**, **general multimodal replay mix**, and **288 h of human-authored thoughts**. EchoSight has real advantages (**native audio + encoder-free Gemma 4 12B Unified**, pure user-mode desktop app, recovery drills/DAgger vision), but needs targeted fixes so those advantages actually translate into gameplay skill.

---

## 1. Status of Prior Audit (`ECHOSIGHT_AUDIT_REPORT.md`) — Do Not Re-Work Fixed Items

| ID | Status | Note |
|---|---|---|
| `H1` `PARTIALLY_SUCCEEDED` hang | **FIXED** | `distillation.py:52-66, 1648, 1660`; tested. |
| `H2` `frame_t`/`frame_rel: null` crash | **FIXED** *(new edge bug)* | `load_ticks` handles nulls, but `_downscale_referenced_frames` crashes on `frame_rel == ""` (see **P0-4**). |
| `H3` Causal leak (`fps=1.0`, A/V skew) | **PARTIAL** | Clip-relative `local_t` fixed; `DEFAULT_VIDEO_FPS` is still `1.0` (see **P0-5**). |
| `H4` Formatter wipes files on cancel | **FIXED** *(minor caveats)* | Stages in `.staging_*`, but per-session `os.replace` lacks Windows retry and isn't atomic across multiple sessions; no mid-run exception test. |
| `H5` Stale work-dir reuse / TTL | **MOSTLY FIXED** | Fingerprints `ticks.jsonl` + 40 h upload TTL; ignores `meta.json` edits, legacy `window_bounds=None`, shrinking chunk counts, corrupt cached JPEGs; zero tests. |
| `M1–M3` Retry merge, multi-job collect, cleanup | **FIXED** *(minor edges)* | State isn't flushed per collected job (`M2`); partial chunk responses don't re-queue missing windows (`M1`); `--cleanup` skipped when `newly_collected` is empty (`M3`). |
| `M4` Multi-segment audio | **PARTIAL** | `mux_chunk_mp4` uses `_SegmentedWavReader`, but `train_gemma4.jsonl` `audio_ref` and `chunks_manifest.json` still reference segment 0 only. |
| `M5` Distill-to-session matching | **OPEN** | Name fallback risks wrong/silent-dropped matches; missing check for annotated `window_idx` existence. |
| `M6` `distill_only` zero-match/no-dir | **PARTIAL** | `distill_dir=None` now raises; direct `format_session(staging_root=None)` skips cleanup on 0 matches; stale output session dirs remain. |
| `M7` `history_images` | **PARTIAL** | Fixed length 4, but silently duplicates `[0,0,0,0]` with no mask; **hybrid bug** at `format_dataset.py:623` (see **P1-11**). |
| `M8` Tick parsing mismatch | **OPEN** | `distillation.py` and `format_dataset.py` diverge on corrupt lines, negative `window_idx`, empty `action_token`. *(Fixed sub-item: `expected_action_token` mismatch check added.)* |
| `M9` Concurrent run / telemetry clash | **PARTIAL** | Blocks on Recorder/Replay, but Distill & Format aren't mutually exclusive and `finally:` clobbers `RECORDING`/`SAFETY GUARD` (see **P1-8**). |
| `M10` Cancel vs subprocess/network | **PARTIAL** | `ffmpeg` uses `Popen`, but lacks `CREATE_NO_WINDOW`, risks pipe deadlock, and `files.upload`/`download`/`batches.create` still block. |
| `M11` `distill_model` persistence | **OPEN** | Only saves when `store_api_key_in_config=True`; `settings_tab.py` lacks that toggle (see **P1-9**). |
| `L1` `gemini-3.8-flash` | **CONFIRMED VALID** | GA model ID confirmed; still add pre-flight `client.models.get(model)` before MP4 uploads. |
| `L2` Batch payload / `text/plain` | **VALIDATED** | Matches `google-genai 3.12.0` (`mediaProcessing: "STATIC"`, `videoMetadata`, `thinkingLevel`, `responseJsonSchema`, `mime_type="text/plain"`). |
| `L3` Windows `Path.replace` retry | **PARTIAL** | Fixed in `distillation.py:206-215`; **still open** in `format_dataset.py:854` and `config.py:604`. |
| `L4`, `L5`, `L7`, `L8`, `G1`, `G2`, `E1` | **FIXED** | `ffmpeg` works via WinGet package auto-discovery even though not on `PATH`; `E2` (`GEMINI_API_KEY`) still unset. |
| `G3` Recorder clipping | **PARTIAL** | `Send to Distill`/`Replay` 2×2 grid fixed at 1160×800; `audio_menu` still lacks `dynamic_resizing=False`, `5 Hz Win` clips slightly, `Treeview` has no scrollbars. |

---

## 2. Lumine 2 Research Comparison & Architectural Gap Analysis

> **Lineage Note:** Original *Lumine* was published by ByteDance Seed. **Lumine 2** (`arXiv:2612.02332v1`, Dec 2026, `LumineResearch/Lumine2`, `Lumine2-data`) is authored by Weihao Tan, Zhiyuan Hu, Bairen Yi, Longtao Zheng, Yuze Ma et al.
>
> **On-Demand Reference (DO NOT AUTO-LOAD):** All PDF-verified specs from the full 57-page paper are cataloged separately in [docs/reference/lumine2_verified_reference.md](file:///c:/Users/south/Documents/Lumine-12b%20gemma/docs/reference/lumine2_verified_reference.md). **Do NOT keep that file in always-on context** — load it only when explicitly needed for grounding or clarification. EchoSight intentionally deviates from Lumine 2 in several areas (Gemma 4 12B Unified, native stereo audio, R9700/`llama-server`, Windows user-mode Hub, English UI, `;` with spelled `Semicolon`, hybrid Mouse5 PTT think-aloud, and stall/DAgger recovery).

### 2.1 Side-by-Side Comparison

| Dimension | Lumine 2 (`arXiv:2612.02332`) | EchoSight v0.3.0 (Current) | Verdict / Action Needed |
|---|---|---|---|
| **Backbone** | Fine-tuned **Qwen3.5-9B** (9.65B, hybrid **24 Gated DeltaNet + 8 full-attention** layers, 128K context) | **Gemma 4 12B Unified** (encoder-free vision + raw audio + text, MTP drafter) | Valid differentiation; note standard/sliding-window attention has heavier KV cost than DeltaNet — plan KV-cache reuse carefully on R9700 (32 GB). |
| **Visual Input** | **720p at 5 Hz** | Native 1440p (or 1080p) capture → **1280×720 at 5 Hz** model input | **Aligned.** (Raw 1440p enables Phase 2 foveated crop.) |
| **Audio Perception** | **None (vision-only)** — relies on subtitles/HUD | **Native 16 kHz mono PCM** (200 ms causally preceding slices; raw stereo logged) | **EchoSight advantage** — protect it by fixing 7.1 fold-down headroom loss (~9.9 dB) and >60 s silence desync. |
| **Action Cadence & Syntax** | 5 Hz → 6 × 33 ms (30 Hz): `<\|action_start\|> X Y Z <\|action_sep\|> K_1 ... <\|action_sep\|> K_6` with **85-key vocab** (`Zero`–`Nine`, literal `;`, no `X1`/`X2`/numpad) | 5 Hz → 6 × 33 ms (30 Hz): `<\|action_start\|> dX dY dZ ; k1 ; ... ; k6 <\|action_end\|>` (already spells `Semicolon`, includes `X1`/`X2`, omits `F11`/`F12` & numpad) | **Keep `;` — zero collision!** Because `win32_input.py:180` spells `Semicolon`, no delimiter migration is needed. Add pure-Python `keys.py` + Lumine 2 alias map (`0`↔`Zero`, `LMB`↔`LB`, etc.) and verify Gemma 4 tokenization in Phase 2. |
| **Mouse Quantization** | Relative `dx`, `dy` quantized to **integer multiples of 5** (§5.1, p.9; no hard clamp stated in PDF) | **Exact unquantized raw integers** (Phase 2 plans log buckets) | **Likely hurt on small datasets!** Support **multiples-of-5** (`round5` + configurable clamp) as default A/B option alongside `raw` and `log_bucket`. |
| **Raw Cursor & Event Logging** | `Lumine2-data` logs 1080p/60 Hz + **relative + absolute cursor** + scan codes + **down/up timestamps**; **99.2% ≥30 min (mean 68.6 min)** | Relative `WM_INPUT` only (**no `cursor_x`/`cursor_y`**) + 33 ms `GetAsyncKeyState` poll (**misses quick taps**); **2.2 min avg session** | **High-value gap!** Log `GetCursorPos`/`GetCursorInfo`, `WM_INPUT` key/button edge timestamps, and target **20–60 min continuous sessions**. |
| **Long-Horizon Memory** | **SASH (Sliding-And-Sawtooth Hybrid):** Lower sash = rolling **120 frames (24 s at 5 Hz)**, reset on thought (or forced at step 119); Upper sash = **15 sparse episodic reasoning episodes** spanning minutes | **4 frames (0.8 s)** (`w-3..w`) in `distillation.py` / `format_dataset.py`; **no episodic memory** and **no sawtooth reset design** | **Biggest architectural gap!** 0.8 s cannot track quests, inventory state, or cover behind walls. Design a Gemma-4-compatible SASH-lite (e.g., 8–24 s recent frames + compact rolling text/thought episode ring with KV prefix reuse). |
| **Thinking / Control Mode** | **Adaptive Thinking:** model dynamically chooses `<\|thought_start\|>...<\|thought_end\|><\|action_start\|>...` OR instant `<\|action_start\|>...` (avg **136 ms/step** on RTX 5090) | Split brain: `GEMINI.md` / `agent_tab` target `enable_thinking: false`, while `distillation.py` emits `<thought>` on ~4% of ticks and `format_dataset.py` mixes them with **no mode token** | **Critical mismatch!** Decide whether Stage 4 targets (a) pure reflex Control (`enable_thinking: false`) vs (b) Gemma-4-native **Adaptive Thinking** (`<\|channel>thought\n...<channel\|>`), never an unconditioned mix. |
| **Idle Filtering & Packing** | **Discards 95% of idle steps** (no keys + negligible motion) and **packs** active trajectories into long context | `distillation.py` caps idle rows at 8% and skips >95% idle chunks; **`format_dataset.py` Control baseline has NO idle filtering at all** | **High-risk omission!** Add configurable idle-step filtering (e.g. keep 5–10%, discard 90–95%) and transition oversampling to Control baseline formatting. |
| **Training Scale & Stages** | **Stage 1 (CPT):** >10,000 h (134 games), **loss ONLY on actions**, aux MTP (`0.1`), **10.9% `LLaVA-OneVision` replay**. **Stage 2 (Reasoning):** 288 h thoughts, **ViT frozen**, Upper Sash masked, first-token supervision. **Multi-game beat single-game** (§7.2: *Wukong* 68% vs 28%, *Forza* 23.3% vs 2.4%) | **5-game 20 h pilot** (*Cyberpunk 2077*, *Palworld*, *Sons of the Forest*, *Schedule 1*, *Dying Light 2*), **no per-game `<key_description>`**, **no general replay**, **post-hoc Gemini thoughts**, LoRA `r=64`/`128` | **5-game pilot is validated by §7.2!** Add per-game `<game_name>`/`<key_description>`/`<goal>` prompts, ~10% general multimodal replay, Stage-2 ViT freeze + strict loss masking, and **optional Mouse5 PTT `mic_thinkaloud.wav`** (silence-padded to session clock; mask `X2` out of `action_token` when PTT is active!). |
| **Evaluation & Known Failures** | Completed *Cyberpunk 2077* (23.7 h, Easy), *Spider-Man 2* (~23 h), *Phantom Liberty* zero-shot; **still fails** via repeated inventory checks & **behavioral loops** (e.g., drowning repeatedly in a river) | Milestone 2 replay verified; Milestone 5 `GemPlay` is still a stub; no benchmark harness yet | **Direct opportunity:** Benchmark EchoSight on **Cyberpunk 2077** (which you already capture!) against open `LumineResearch/Lumine2` weights, and use EchoSight's **recovery drills**, **audio cues**, **stall detection**, and **DAgger takeover** to beat Lumine 2's looping failures! |

### 2.2 What EchoSight Should Borrow Immediately vs Keep Different

**Adopt from Lumine 2 (high ROI, minimal effort):**
1. **Multiples-of-5 mouse quantization** option in `format_dataset.py` (test *before* or *alongside* log-scaled buckets — directly reduces output entropy on small LoRA datasets).
2. **Idle-step discarding (90–95%)** in Control-baseline `format_dataset.py`, not only in `distillation.py`.
3. **Dual cursor logging** (`cursor_x`/`cursor_y` + visibility) + **edge-timestamped `WM_INPUT` keyboard/button events** in raw capture.
4. **SASH-inspired two-timescale context design** for Milestone 4/5 (short rolling window of recent frames/actions + bounded upper ring of reasoning episodes + forced reset cap so context never overflows).
5. **Explicit decision on Adaptive Thinking vs Pure Reflex** — don't accidentally mix them without mode conditioning.
6. **Optional human think-aloud commentary track** (separate mic WAV, never fed into game audio) to produce *genuine causal intent* rather than only post-hoc Gemini guesses.
7. **Baseline benchmark against open `Lumine 2` weights** on *Cyberpunk 2077* so your 12B Gemma + audio research has an objective apples-to-apples yardstick.

**Intentionally keep different (EchoSight's core research value):**
- **Native audio modality** (spatial cues, off-screen threats, impact/footstep timing, spoken dialogue without relying only on subtitles).
- **Decoupled raw-data-first pipeline + desktop Control Hub** (zero re-recording for A/B experiments).
- **Deliberate recovery drills + optical-flow stall flag + DAgger human-takeover logging** (directly targets Lumine 2's documented looping/stuck failures).
- **Consumer dual-AMD + Colab LoRA accessibility** (vs 256× H100 pretraining).

### 2.3 PDF Verification Status & Remaining EchoSight Decisions
Resolved from `2612.02332v1_lumine2_Research.pdf` (full details live on-demand in [docs/reference/lumine2_verified_reference.md](file:///c:/Users/south/Documents/Lumine-12b%20gemma/docs/reference/lumine2_verified_reference.md) — **do not auto-load**):
- **Verified:** `<|action_sep|>` reason (`;` key collision), 85-key vocab, `round5` quantization (no explicit clamp in PDF), Stage 1/2 loss masks + ViT freeze + `10.9%` multimodal replay + aux MTP `0.1`, Appendix E `<game_name>`/`<key_description>` prompt, sampling temps (`1.0 / 0.95 / 0.99`), multi-game §7.2 gains, CS2 §7.3 regression, `Lumine2-data` game overlap (`Cyberpunk 2077` 410 h, `Dying Light 2` 108 h, `Sons Of The Forest` 20 h), zero audio/voice, and Ethics p.35 OS-wide `SendInput` note.
- **Still unspecified in PDF (test empirically in EchoSight):** 30 Hz sub-tick `(dX, dY)` split rule (`dX/6` smooth vs burst), exact `dx`/`dy` clamp bounds, and `Lumine2-data` `.tar` JSON schema (inspect only if building optional `Exp 7` importer).
- **Mouse5 (`X2`) Think-Aloud PTT Spec (Confirmed — Build All-In-One Inside EchoSight):**
  - **Config (`src/echosight/config.py`):** Add `mic_thinkaloud_enabled: bool = False` (default OFF), `mic_device: str = ""` (selectable WASAPI/PortAudio input device name), `mic_mode: str = "ptt"` (`"ptt"` | `"toggle"` | `"disabled"`), `mic_ptt_key: str = "X2"` (Mouse5 default; selectable unused key/button), `mic_preroll_ms: int = 300`, `mic_postroll_ms: int = 250`, `mic_sample_rate: int = 16000`.
  - **Audio Recorder (`src/echosight/capture_audio.py`):** Add continuous silence-padded **`mic_thinkaloud.wav`** (16 kHz mono int16, ~115 MB/hr) opened at session start and anchored to the **exact same `session_start_mono` clock** as `audio_stereo.wav` — **never** concatenate variable-length clips and **never** mix into `audio_stereo.wav`. Write exact `0x0000` digital zeros whenever PTT/toggle is inactive (zero room-noise bleed, exact `sample_idx / 16000.0` timing). Include a **~300 ms pre-roll ring buffer** (9.6 KB) and **~250 ms post-roll tail** so pressing Mouse5 slightly late never clips the first syllable. Note in UI tooltip: keeping the mic stream open lights Windows' taskbar mic indicator while recording even when writing silence.
  - **Event & Tick Logging (`src/echosight/services/recorder_service.py` + `src/echosight/win32_input.py`):**
    - Track `X2` (`0x06`, `RI_MOUSE_BUTTON_5_DOWN`/`UP`) or selected `mic_ptt_key` edge timestamps.
    - Emit companion **`mic_ptt_events.jsonl`** per session (`utterance_id`, `ptt_down_t`, `ptt_up_t`, `audio_start_sample`, `audio_end_sample`, `anchor_window_idx`, `anchor_frame_t`, `pre_roll_ms`, `post_roll_ms`) plus optional `mic_ptt_active: bool` on `ticks.jsonl`.
    - **Mandatory Collision Guard:** `X2` is currently inside `TRACKED_KEYS` (`win32_input.py:112`). Whenever `mic_thinkaloud_enabled=True`, **mask `mic_ptt_key` (e.g., `X2`) out of emitted `action_token` slices** so speaking never teaches the model to press Mouse5. Display a clear in-UI reminder to leave the chosen PTT button unbound in all target games.
  - **Control Hub UI (Unified Inside EchoSight — Tab 1 Recorder & Tab 7 Settings):**
    - In **Tab 7 (`settings_tab.py`)** *(and mirrored compact toggle/selector in **Tab 1 `recorder_tab.py`**)*: enable toggle (**Think-Aloud Mic Commentary**, default OFF), **Microphone Input dropdown** (`dynamic_resizing=False`, enumerating WASAPI/PortAudio input devices — refresh button + off-UI-thread scan), **Mode selector** (`Push-to-Talk` / `Mute Toggle`), **PTT Key picker** (default `Mouse5 / X2`, rejects `F9`/`F10` reserved hotkeys, warns if key overlaps common game binds), **Pre-roll / Post-roll ms** spinboxes/sliders (defaults `300 ms` / `250 ms`), **Mic Level VU / PTT Active indicator** strictly separated from the Game Audio VU meter, and privacy note confirming `mic_thinkaloud.wav` stays local and separate from game audio (excluded from cloud uploads unless explicitly enabled).
  - **Acceptance Criteria:** Record a short session with Mouse5 held twice across a 60 s gap → `mic_thinkaloud.wav` duration matches `audio_stereo.wav` within <50 ms, silent spans contain exact zeros, first syllables are unclipped, `mic_ptt_events.jsonl` aligns accurately to `window_idx`/`frame_rel`, `X2` never appears in `ticks.jsonl` `action_token`s, and `audio_stereo.wav` contains zero mic bleed.

---

## 3. Detailed Engineering Backlog for Gemini Neon

### P0 — Fix Before Next Gemini Batch or Any Gemma 4 Training Run

#### P0-1. Replace `<thought>` with Native Gemma 4 Thinking Delimiters
- **Where:** `src/echosight/distillation.py:1805, 1833`; `src/echosight/format_dataset.py:37, 720`; `echosight_distillation_spec.md:59`.
- **Issue:** Code emits `<thought>...</thought>` and injects `<|think|>` literally into `system`. Gemma 4's native template uses **`<|channel>thought\n...\n<channel|>`** (asymmetric tags) and manages `<|think|>` via `enable_thinking=True|False`.
- **Fix:** Update exported assistant reasoning blocks to `<|channel>thought\n{thought}\n<channel|>{action_token}`, keep `system` free of duplicate `<|think|>` (let the chat template inject it), and update tests/spec.

#### P0-2. Build an Unsloth / Gemma 4 12B SFT Exporter & Enforce Mode Conditioning
- **Where:** `src/echosight/distillation.py:1829-1847`; `src/echosight/format_dataset.py:690-725`.
- **Issues:**
  - `train_gemma4.jsonl` stores an unmaterialized `audio_slice` offset dict pointing to raw 96 kHz stereo WAV (and only segment 0).
  - `format_dataset.py` hybrid mode (`distill_only=False`) mixes thought rows and action-only rows with **zero mode token or system-prompt distinction**, creating erratic thought generation in reflex mode.
  - No `messages`/`conversations` export compatible with `apply_chat_template("gemma-4")`, no sliding-window multi-turn context (stripping prior thoughts from history), no idle-step filtering in Control mode, and no **session-level** train/val split (random splitting leaks consecutive frames).
- **Fix:**
  - Add a dedicated export mode (e.g. `export_gemma4_sft`) that materializes **16 kHz mono WAV slices** using `_SegmentedWavReader`, writes clean `messages` rows (with explicit `enable_thinking` flag per row/split), supports **strict Control-only**, **strict Think-only**, or **Adaptive-with-explicit-mode** formats, supports Lumine-2-style **idle-step filtering** (keep 5–10%), optionally applies **multiples-of-5 mouse quantization**, and emits **session-grouped `train.jsonl` / `val.jsonl`**.
  - **Acceptance Criteria:** Loading exported shards into Gemma 4's tokenizer/chat template round-trips `<|channel>thought\n...<channel|>` cleanly with zero leaked train sessions in `val.jsonl` and zero missing audio/image files.

#### P0-3. Cloud-Upload Path Traversal & Pre-Upload Safety Gate
- **Where:** `src/echosight/distillation.py:755, 1293-1433, 1517, 1359, 1711`.
- **Issues:**
  - Unlike `format_dataset.py:637-638`, `mux_chunk_mp4`, `_downscale_referenced_frames`, `submit_batch` (`mp4_rel`), and `collect_batch` (`out_name`) lack `.resolve().is_relative_to(base_dir.resolve())` checks. A tampered `ticks.jsonl` or manifest could pack arbitrary local files into a Gemini upload.
  - Neither `submit_batch` nor `echosight_pipeline.py` calls `check_game_name_safety(meta["game"])` or `scan_for_protected_activity()` before uploading full-monitor video+audio.
  - No pre-upload `--dry-run` summary (chunk count, resolution tiers, estimated input tokens/cost) and no pre-flight `client.models.get(model)` check before uploading large MP4s.
- **Fix:** Add path containment helper on all reads/writes under `session_dir` and `work_dir`; gate `submit_batch` / CLI on `safety_guard` (with clear error); add `--dry-run` estimator and `client.models.get(model)` pre-flight.

#### P0-4. Fix Crash on `frame_rel == ""` in `_downscale_referenced_frames`
- **Where:** `src/echosight/distillation.py:1516-1529`.
- **Issue:** Null-frame ticks normalized to `frame_rel == ""` produce `src = session_dir / ""` (a directory), crashing `np.fromfile()`. Also JPEGs are written non-atomically (`dst.write_bytes`), so partial files get skipped as `"already exists"` on resume (`:1514`).
- **Fix:** Guard `if not tick.frame_rel: continue` (or substitute prior valid frame), check `src.is_file()` + `is_relative_to`, and write via temp file + `_replace_with_retry`.

#### P0-5. Eliminate Default `video_fps=1.0` Causal Leak & Timestamp Mixing
- **Where:** `src/echosight/distillation.py:38, 1152, 809-833`; `src/echosight/hub/tabs/distill_tab.py:38, 261-269`.
- **Issue:** `DEFAULT_VIDEO_FPS = 1.0` with `mediaProcessing: "STATIC"` samples 1 in 5 frames — the nearest visible frame to a target can sit up to **~0.8 s in the future**, leaking outcomes into `<thought>`. `build_chunk_prompt` (`:1152`) also mixes session-relative `frame_t` with clip-relative `video_time`.
- **Fix:** Change default (or clearly warn in UI + default pilot) to `5.0` using shorter 30–60 s clips (or `startOffset`/`endOffset`) to contain token cost; keep all prompt timestamps strictly clip-relative.

---

### P1 — High-Impact Reliability, Data Fidelity, Config & Packaging Fixes

#### Core Capture, Audio, Timing & Safety
- **P1-1. Permanent audio/tick desync after >60 s silent pause** (`capture_audio.py:223, 514-523, 566-578`; `recorder_service.py:630-633`): Silence padding caps at 60 s, while `expected_sample_index()` stays unclamped, permanently shifting all later windows past real WAV data. Track cumulative skipped frames or emit explicit discontinuity offsets in `meta.json` / `ticks.jsonl`.
- **P1-2. OS stall >200 ms keeps *oldest* audio slice, not trailing causal 200 ms** (`format_dataset.py:277-278, 660-685`): Slice `[a_end - window_frames, a_end]` when `a_end - a_start > window_frames`.
- **P1-3. Frozen game / DXGI access loss undetectable** (`capture_video.py:242-261`; `recorder_service.py:727`): `_last_grab_ok_mono` refreshes even when `is_dup=True` (`last_frame_age_s()` is unused). Access loss leaves the last frame repeating indefinitely after one WARN. Track both `last_grab_age_s()` and `last_frame_age_s()`/`frame_seq` delta, clear stale frame on confirmed stall, and add guarded `dxcam` recreation backoff.
- **P1-4. Hardcoded `device_idx=0` dual-GPU risk** (`capture_video.py:200`): Expose `device_idx` (and optional `dxgi`/`winrt` backend) in `CaptureConfig`, `verify_env.py`, and Setup for the RX 9070 + R9700 topology.
- **P1-5. `meta.json` never checkpointed mid-session** (`recorder_service.py:596, 774-775, 798-805`; `capture_audio.py:367-390`): 96 kHz 8ch rolls over at 3.5 GiB (~38 min). Any crash drops `_part02.wav`+ silently. Atomically checkpoint `meta.json` on rollover and every 30–60 s, plus glob `*_part*.wav` as recovery fallback in `_SegmentedWavReader`.
- **P1-6. CLI safety-guard TOCTOU race** (`recorder.py:64-100`; `replay.py:79-103`; `recorder_service.py:475`; `replay_service.py:125`): `_safety_monitor` calling `stop()` before `start()` clears `_stop_requested` lets recording/replay start with the monitor dead. Pass a persistent `safety_tripped` `Event` checked inside `_run()` (never cleared by `start()`).

#### Packaging, Hub State, Config & Pipeline Hardening
- **P1-7. `scripts/build_exe.py` drifts from `EchoSight.spec` and drops Distill deps** (`scripts/build_exe.py:19-46`): Missing `--hidden-import echosight.distillation`, `--collect-all pydantic`, and `--collect-all google.genai` (all present in local gitignored `EchoSight.spec`). Also delete stale `build/LumineHub/` and add a test keeping `build_exe.py` aligned with optional deps.
- **P1-8. Cross-tab concurrency & telemetry clobbering** (`distill_tab.py:665, 695`; `formatter_tab.py:193, 269`; `recorder_tab.py:700-734`; `replay_tab.py:120-155`; `agent_tab.py`):
  - Distill and Format don't block each other; Recorder/Replay UI buttons don't block on Distill/Format.
  - Both workers' `finally:` unconditionally publish `TelemetrySnapshot(state="IDLE")`, overwriting active `RECORDING` or `SAFETY GUARD` states.
  - `agent_tab.py` has no `update_telemetry` and never resets `gemplay_active_var` on `F10`/safety trip.
  - **Fix:** Central busy-state gate on `HubContext`, conditional `IDLE` publishing, and `agent_tab.update_telemetry()`.
- **P1-9. Missing `store_api_key_in_config` toggle in Settings & lost `distill_model`** (`distill_tab.py:517-528, 776`; `settings_tab.py`): Distill instructs users to *"enable key storage in Settings to persist via DPAPI"*, yet Tab 7 lacks that switch (it only exists in `agent_tab.py` and `setup_wizard.py`). Add the DPAPI-labeled switch to Tab 7 (and optionally inline in Tab 3), and always persist non-secret `distill_model` regardless of key storage opt-in.
- **P1-10. `ConfigStore.load()` wipes entire config on bad `capture_resolution`** (`config.py:457-461, 556-559`): Wrap `parse_resolution` in `try/except ValueError` so only that field resets. Also use `_replace_with_retry` at `config.py:604` and `format_dataset.py:854`. Fix `test_harness.py:1335, 1344` to assert unrelated keys survive.
- **P1-11. Hybrid-mode `is_history_only` bug** (`format_dataset.py:623`): Restricted to `distill_only=True`, so hybrid runs (`distill_only=False`) with `skip_stale_dxgi=True` drop stale history frames referenced by annotated rows. Fix to `bool(ann is None and win_idx in needed_history_frames)` (when annotated rows exist).
- **P1-12. `mux_chunk_mp4` Windows subprocess & residual `M1–M4` fixes** (`distillation.py:712, 820-848, 875-908, 1784-1876`):
  - Add `CREATE_NO_WINDOW` to `subprocess.Popen` (prevents console flashes in frozen `.exe`).
  - Drain `stdout`/`stderr` safely via `communicate()` (avoids pipe deadlock >64 KB).
  - Read actual sample rate from WAV header (not `meta["audio_sample_rate"]`) and probe frame dimensions; move `_SegmentedWavReader` out of `format_dataset.py` so `prepare_session` doesn't import `cv2`.
  - Flush `batch_state.json` after each downloaded job (`M2`), re-queue missing target windows on partial chunk responses (`M1`), allow `collect --cleanup` even when `newly_collected` is empty (`M3`), and make `train_gemma4.jsonl` `audio_ref` segment-aware (`M4`).

---

### P2 — Cost Efficiency, Batching & Control Hub GUI Polish

#### Distillation Cost & Quality
- **P2-1. Fix `MEDIA_RESOLUTION_HIGH` cost collapse** (`distillation.py:680-690`): Currently **1 single click or key** (`B`/`I`/`M`/`J`/`K`/`O`/`P`/`N`) anywhere in a 3-min chunk sends the entire chunk to `HIGH` (~100% of gameplay). Gate `HIGH` on a click/UI density threshold or split chunks by UI mode.
- **P2-2. Multi-session batching + `usageMetadata` tracking**: With 95 sessions averaging ~2.2 min, support queuing multiple sessions into unified Batch JSONLs, and persist `usageMetadata` per job so real token cost is visible.
- **P2-3. Generalize teacher prompt & target ranking** (`distillation.py:69-95, 115-148, 527-583, 634, 1134`): Remove hardcoded `"Palworld Build Mode"` & `"~93–106 ms"` assumptions; add key releases, sustained holds, repeated clicks while held, and audio energy spikes to `compress_chunk_events`; carry `prev_keys` across chunk boundaries; stop ranking clicks by `abs(dx)+abs(dy)` (favors frantic camera shake); add `additionalProperties: false` and `min_length=1` to `RESPONSE_JSON_SCHEMA`.
- **P2-4. H5 residuals & `M5`/`M6`/`M8` cleanup**: Include `meta.json` in `_session_fingerprint`; invalidate legacy `window_bounds=None` uploads; prune stale `chunks/*.mp4` when chunk count shrinks; validate `format_dataset.py` distill matching (`M5`, check `window_idx` existence & `meta["game"]`, log ambiguity loudly); handle `distill_only=True` 0-match cleanup (`M6`); unify tick parsing onto pure-Python `action_format.parse_action_token(..., strict=True)` (`M8`).

#### Control Hub GUI & UX (Verified via Screenshots)
- **P2-5. Tab 1 (`recorder_tab.py`, `tab1_recorder.png`, `tab1_min.png`):** Add `dynamic_resizing=False` on `audio_menu` (`:133-143`, and `distill_tab:199`, `settings_tab:108,250`, `setup_wizard:333`) so SteelSeries Sonar doesn't push `stereo | raw` off-screen; widen `5 Hz Win` column header (clipped in `tab1_recorder.png`); add scrollbars to the 95-row session `Treeview`; add **`Send to Formatter`** button; move JPEG preview decode (debounced) and `shutil.rmtree` off the UI thread.
- **P2-6. Tab 3 (`distill_tab.py`, `tab3_distill.png`):** Fix `fps_seg` contrast (`selected_color=t.tab_selected` instead of washed-out white-on-bright-cyan); label `Max Chunks` as `(pilot cap)` and explain `Video FPS: 1.0 vs 5.0`; add `Show` toggle on Gemini API key input; move `discover_sessions()` and `_refresh_work_status()` off the UI thread; reuse `distillation.check_environment_status()` / `load_work_dir_summary()` instead of duplicating them. Align field labels (`Targets/Chunk`, `Max Idle Mix`).
- **P2-7. Tab 5 (`agent_tab.py`, `tab5_gemplay.png`):** Relabel `Metadata RTT: — ms (target < 250 ms)` → `Endpoint Ping: — ms` (don't grade `/v1/models` HTTP RTT against the 5 Hz Gemma 4 inference target); disable `btn_ping` while in flight; resolve theme inside `_set_ping_ui`.
- **P2-8. Tab 6 (`health_tab.py`, `tab6_health.png`):** Auto-run non-intrusive checks (DPI, EPP, `WDA_EXCLUDEFROMCAPTURE`, disk, toolchain) on launch/tab open; wrap `_worker` in `try/finally` so `btn_run` can't freeze disabled; use `SKIP`/`INFO` badge when `CAPTURE_PROBE_LOCK` is busy instead of `"PASS"`; honor `capture_resolution` instead of hardcoding `2560×1440`.
- **P2-9. Tab 7 (`settings_tab.py`, `tab7_settings.png`):** Call `sync_from_settings()` on Tabs 1/3/4 inside `_save_all()`; debounce-save JPEG Quality slider; expose `monitor_idx` and `store_api_key_in_config`.
- **P2-10. Theme, Overlay, Setup Wizard & `verify_env.py`:**
  - Replace hardcoded hex colors (`app.py:724`, `recorder_tab.py:181-186,389,531-532,605,734`, `replay_tab.py:93`, `agent_tab.py:92`, `settings_tab.py:266`), reuse `t.tab_selected` / `danger_idle_*` / `danger_soft_text`, fix disabled `btn_stop` staying bright pink in `replay_tab.py`, complete `apply_theme` coverage, and align CTk blue accent bleed (`app.py:61`).
  - `overlay.py`: add `"DISTILLING"` dot color (`:186-193`), hide `"F9 Record • F10 Kill"` during `DISTILLING`/`FORMATTING` (`:211-220`), add drag bindings on child labels, use DPI-scaled dimensions instead of fixed `276×86`, and align preset corners with `get_virtual_screen_bounds()`.
  - `setup_wizard.py`: fix `"Skip (Use Defaults)"` writing to missing `self.ping_status` on Steps 1–3 (`:578-583`), rename if it commits edits, remove dead line `:496`, move WASAPI listing off the UI thread.
  - Cancel `recorder_tab._poll_idle_vu` & `settings_tab._opacity_save_after_id` on shutdown; fix `recorder_tab` ignoring `STOPPING`; fix `replay_tab` resetting error status to `"Idle"`; unify `ffmpeg`/toolchain probe between `verify_env.py`, `health_tab.py`, and `distill_tab.py`.

---

### P3 — Milestone 3–5 Architecture, Capture Fidelity & Code Structure

#### Raw Capture Fidelity (Collect Now → Zero Re-Recording for Phase 2 / Lumine 2 Parity)
- **Key/mouse-button edge timestamps** via `WM_INPUT` `RIM_TYPEKEYBOARD` + `RI_MOUSE_*` (fixes 33 ms poll missing quick taps).
- **Cursor position/visibility** (`GetCursorPos`/`GetCursorInfo`) — unlocks menus/UI & Phase 2 foveated dual-crop.
- **Foreground window exe/title** per window — enables automated alt-tab filtering before training & cloud uploads.
- **OS calibration metadata:** `SPI_GETMOUSESPEED`, `SPI_GETWHEELSCROLLLINES`, per-monitor DPI (replace primary-only `GetDpiForSystem()`), HDR status, `dwChannelMask`, `dz_raw`, and per-window `stale_dxgi` / `frame_is_dup` / `audio_dropped_chunks`.
- **Audio fidelity (`capture_audio.py:118-120, 447, 464-466, 508-536`):** Log 7.1→2ch fold-down gain (`3.1213` = **~9.9 dB loss** on SteelSeries Sonar virtual 7.1) and offer peak-safe headroom; set `_start_mono` *before* `start_stream()`; log PortAudio overflow/underflow `status`; avoid chopping real audio on callback-wakeup jitter bursts.
- **Missing keys & `ReplayService` checks:** Add numpad + `F11`/`F12` (`win32_input.py:106-196`); check foreground window focus before `SendInput` replay; fix stall catch-up rapid-fire (`recorder_service.py:654`, `replay_service.py:210-212`); fix `release_all_active_injectors` bypassing `non_blocking`/`lock_timeout` at `win32_input.py:1211`; reuse pre-allocated buffer in `RawMouseListener` (`:936-974`); guard `ScreenCapturer.stop()` against `RuntimeError` (`capture_video.py:294-314`).
- **Safety guard watchlist polish (`safety_guard.py:209-357, 683`):** Add `F1 23`/`F1 25` titles (exes already listed), `beclient.exe`, `easyanticheat_x64.exe`/`_x86.exe`, active-only services `BEDaisy`/`EasyAntiCheat`/`EasyAntiCheat_EOS`, `fivem.exe`/`fivem_gtaprocess.exe`/`robloxplayerbeta.exe` (as appropriate), and `_`/`-` title normalization.

#### Scaling, Milestone 5 (`GemPlay` + DAgger) & Maintainability
- **Replace `rglob("ticks.jsonl")`** (`recorder_service.py:239, 354`; `format_dataset.py:325`) with `os.scandir` skipping `frames/`/`audio/` (avoids walking 100k+ JPEGs on NTFS).
- **Move `shutil.disk_usage` & `stat()` off the 30 Hz thread** (`recorder_service.py:717-750`); treat `free_gb == 0.0` as an error (not silent OK), add critical low-disk auto-stop (<1 GB), and expose `writer.error_count` / `audio_rec.dropped_chunks` / `clock_jump_detected` / `adc_vs_qpc_drift_ms` in `TelemetrySnapshot`.
- **Linux/Colab portability:** Extract pure-Python `keys.py` out of `win32_input.py` so `parse_action_token(strict=True)` doesn't load `user32` or install signal handlers on import (`action_format.py:147`).
- **Milestone 5 building blocks:** On-demand zero-disk DXGI capture, **200 ms rolling WASAPI ring buffer**, explicit `control_source: "human"|"agent"` + `intervention` takeover state (note Win32 `RAWMOUSE.ulExtraInformation` does not reliably preserve `SendInput.dwExtraInfo`), and extended `TelemetrySnapshot` fields (`takeover_active`, `agent_paused`, `tokens_per_sec`, `sendinput_shortfall`, `frame_queue_depth`).
- **Module splits (after P0/P1 stabilize):** `win32_input.py` (1,300 lines → `keys.py`, `win32_window.py`, `raw_input.py`, `injector.py`), `services/recorder_service.py` (856 → `session_store.py` + `recorder_engine.py`), `capture_audio.py` (754), `safety_guard.py` (705).
- **Housekeeping & doc drift:** Remove unused `hub/recorder_service.py` & `hub/replay_service.py` shims and stale `build/LumineHub/`; fix `â€”` mojibake in `pyproject.toml:8`; update `README.md:167` & Setup Wizard disk estimate (`~8 GB/hr` observed at 1080p); update stale `echosight_distillation_spec.md` (`1080p JPEGs`, `fps: 1.0`, `<thought>`).

---

## 4. Required Test Coverage Additions

**P0 (must add alongside P0/P1 fixes):**
1. Real (un-mocked) `mux_chunk_mp4`: leading/middle null frames, `frame_rel` traversal rejection, WAV-header sample rate, `CREATE_NO_WINDOW`, cancel cleanup.
2. `_downscale_referenced_frames` with `frame_rel == ""`.
3. `format_dataset` mid-run exception (not only pre-set cancel) preserving previous `dataset.jsonl`.
4. `ConfigStore.load()` with invalid `capture_resolution` preserving unrelated sibling keys.

**P1:**
5. Multi-segment WAV boundary crossing in both `format_dataset` and `mux_chunk_mp4` (`M4`).
6. Stale work-dir invalidation (`meta.json` & `ticks.jsonl` changes) + >40 h upload expiry (`H5`).
7. Hybrid-mode `history_images` when `w-1` is stale (`M7`).
8. Distill matching edge cases: duplicate folder names, moved raw root, corrupt `train_gemma4.jsonl`, missing `window_idx`, duplicate `window_idx` warning (`M5`/`M8`/`L8`), and `distill_only=True` 0-match cleanup (`M6`).
9. 3-job retry merge + asserting `files_api.deleted` omits in-flight uploads (`M1–M3`).
10. `safety_guard` gate on `submit_batch` + CLI TOCTOU regression test.
11. `scripts/build_exe.py` flag sync check against optional/lazy imports (`distillation`, `pydantic`, `google.genai`).

**P2:**
12. `build_batch_request_line` validated directly against `google.genai.types.Part` & `GenerateContentConfig`.
13. Hub `distill_model` persistence, central busy-gate, and `agent_tab` / `health_tab` / `overlay` unit tests.
14. `RecorderService` loop test verifying `frame_t`, causal trailing audio on >200 ms stall, and >60 s silence-gap offset tracking.

---

## 5. Recommended Execution Order for Gemini Neon

1. **Batch 1 — Unblock & Secure Distillation (Phase 0):**
   - `P0-1` (native `<|channel>thought\n...<channel|>`), `P0-3` (path traversal + safety gate + `--dry-run` + `models.get`), `P0-4` (`frame_rel=""` crash + atomic JPEG), `P0-5` (`fps=5.0` default/shorter chunks + clip-relative prompts), `P1-12` (`CREATE_NO_WINDOW`, `communicate()`, WAV SR, state flush per job, segment-aware `audio_ref`), `P2-1` (`HIGH` threshold), `P2-2` (`usageMetadata` + multi-session batch queue).
   - Run 2-chunk `fps=5.0` pilot, inspect `usageMetadata` and outputs (opportunistically before Dec 31 promo cliff; continue regardless otherwise).
2. **Batch 2 — Capture, Safety, Game Profiles, PTT Mic & Hub Hardening (Phase 1):**
   - `P1-1`..`P1-10` (silence desync, trailing 200 ms stall slice, DXGI recovery + `device_idx`, `meta.json` checkpointing, CLI TOCTOU, `build_exe.py` sync, Hub busy-gate, Settings DPAPI toggle + `distill_model`, `ConfigStore` partial-corruption fix).
   - Add raw logging for `cursor_x`/`cursor_y`, `WM_INPUT` key/button edge timestamps, foreground window, OS calibration metadata, per-game `configs/game_profiles/*.yaml` (`<game_name>`, `<key_description>`, `<goal>`), pure-Python `keys.py` (keeping `;` delimiter since `Semicolon` is spelled out + Lumine 2 alias map), and the unified **Mouse5 (`X2`) Think-Aloud Mic Commentary** stack (`config.py` + `capture_audio.py` continuous silence-padded `mic_thinkaloud.wav` + `mic_ptt_events.jsonl` + `X2` masking + Hub Tab 1/Tab 7 mic selector/PTT/VU controls per §2.3); swap `rglob` → `os.scandir`.
   - Land GUI polish (`P2-5`..`P2-10`) and P0/P1 test additions (§4).
3. **Batch 3 — Milestone 4 Training Readiness (Phase 2):**
   - `P0-2` (Unsloth Gemma 4 SFT exporter, materialized 16 kHz mono WAVs, mode separation, session-level train/val split, 90–95% idle-step discard, **`round5` mouse quantization**, Stage 1/2 loss masks, ~10% general multimodal replay slot, Whisper `mic_thinkaloud.wav` alignment hook), `P1-11` (hybrid `is_history_only`).
   - Run Gemma 4 tokenizer audit on `;` vs `<|action_sep|>`, `round5` integers, and audio/image token budgets before freezing training format.
4. **Batch 4 — 5-Game 20 h Corpus, Optional `Lumine2-data` Warm-Start & Milestone 5 (`GemPlay` + DAgger):**
   - Rolling 200 ms WASAPI ring buffer, zero-disk DXGI capture, SASH-lite KV prefix reuse + stall detector + explicit takeover state, and optional non-menu `Lumine2-data` Stage-1 warm-start (*Cyberpunk 2077* / *Dying Light 2* / *Sons Of The Forest*).
