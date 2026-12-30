# Round 2 (`stateful_v2`) Pinned Backlog

Everything already completed on `2026-12-29` (opt-in sampling, `L1`/`L2` thought toggle, `Max ±dX/dY` up to `600`, `distillation.py` recovery-window priority, `format_dataset.py` mouse buckets + RLE + `--rebalance-v2` + L/R sign sanitizer, `build_teacher_system_instruction` mouse sign rule, Python thought-loop `RSTB` breaker, `local_hopper_root` fix, and synced Colab notebook) is live in the repo.

The items below are **intentionally pinned** for January / Round 2 so `stateful_v1` stays intact for testing today.

---

## Pinned Until `stateful_v2` Schema Freeze (Before January Export)

1. **Compact action delimiters + single-token mouse buckets (biggest free speedup)**
   - Measured on Gemma 4's real `tokenizer.json`:
     - `<|action_start|>` = **`6` tok** + `<|action_end|>` = **`6` tok** (**`12` tok/tick overhead!**).
     - `v1_W` (`<|action_start|> -339 12 0 ; Shift W ; ... <|action_end|>`) = **`41` tok**
     - `v2_W` (`<|action_start|> N7 P3 0 ; 6xShift W <|action_end|>`) = **`26` tok** (`-37%`)
     - **`ACT N7 P3 0 ; 6xShift W END`** = **`14` tok** (`-66%` — saves `~50–60 ms`/tick)
     - **`§ g C 0 ; 6xShift W §`** (or `⟦ ... ⟧`, single-token `a..h`/`A..H` buckets) = **`12` tok** (`-71%`)
   - Requires updating `format_dataset.py`, `agent_service.py`, `game_profiles.py` Zone A, and `echosight_runner.cpp` `stop_str` together right before exporting `stateful_v2.tar`.

2. **Use `--stride-jitter 0.45` on `stateful_v2` export**
   - Already implemented in `format_dataset.py`. Mixes `200 / 400 ms` steps so SWA motion matches live R9700 Hz (`~2.3–3.8 Hz`) rather than `5 Hz`.

3. **Run a fast `2–3 hr` balanced A/B slice (~`30–40 CU`) before a full epoch**
   - Gate on `strict_parse >= 99%`, `dX != 0` rate approaching human `54–73%`, active `LMB`/`RMB`/`F`/`CUR:FREE` clicks, and `draft_acc / draft_tot` before committing another full `14 hr` run.

4. **Record real recovery drills + Portal 2 active shot course (~`30 min`)**
   - Verified `palworld_recovery_01/02` and `portal_2_recovery_01` logged **100% `OK`** (0 arbiter recovery tags).
   - Deliberately walk straight into a wall holding **`W` only** for `2–3 s` (no mouse/interact/menu keys) → back up (`S`) + turn both **left** and **right** + strafe/jump clear.
   - Hold an open menu idle `15 s` (`MENU_STUCK`) → click Close/Back or `Esc`/`Tab`.
   - Record a short `10 min` **Portal 2** active `LMB`/`RMB` portal-shooting drill (currently only `1.0%` `LMB`/`RMB` vs `56.0%` `None`).
   - Keep `4:4:4` chroma ON for new captures (vision-layer unfreeze gate: `>=40–50 hr`, `>=12–15` games).

---

## Pinned Runtime / Quantization Upgrades

5. **Two-phase C++ `thought_max_tokens` capping + light `thought_temp` / repetition penalty**
   - Today Python resets Zone B (`RSTB`) if the exact same `LOOP_WARN`/`RECOVERY_1`/`MENU_STUCK` thought repeats twice.
   - Add proper C++ thought-token cap + optional `thought_temp≈0.3` in `echosight_runner.cpp` so rare chatty thoughts never starve `<|action_end|>`.

6. **Enable `Logits Top-1` default & validate `PRUN` (global-layer visual pruning)**
   - Once mouse buckets remove the need for `temp=0.7`, enable `Logits Top-1` (`-13 ms/tick`) by default.
   - Complete the Zone A / text-fact needle recall check and `flags=0 vs 1` shared-KV check for `PRUN` (`-49 ms` at `14K` ctx per internal 2026-12-28 runner optimization review).

7. **Obtain matching `llama-imatrix.exe` for Phase 4 quantization**
   - Neither `C:\EchoSight\runtime\bin\` nor `.unsloth\llama.cpp\build\bin\Release\` ships `llama-imatrix.exe`.
   - Calibration text is ready at `gemplay_imatrix_calib.txt` (`70/30` held-out `val` / repo prose) — **never calibrate on `rebalance_v2` train copies or overwrite frozen `val_trajectories.jsonl`**.
   - Note: `Q4_K_M` (`q8_0` emb/out) beat `base_QAT_Q4` on speed; **skip `Q4_0` (`64%` MTP collapse) and `Q6_K` (slow R9700 prefill kernel)**.

---

## Pinned Feature / Hygiene Items

8. **Software-cursor fallback for *Cyberpunk 2077* & *Dying Light: The Beast***
   - Both report `cursor_visible == False` on `100%` of UI frames (`45.5%` of UI rows overall), blocking `CUR:FREE` cursor overlay and `inspect_hi_res()`.

9. **Milestone 5 one-key DAgger takeover**
   - Pause `SendInput` mid-failure → record `10–30 s` human fix tagged `dagger_correction` → resume.

10. **Low-priority checks**
    - Confirm why `Palworld` (`22:12`) still showed `47.2%` `AUD:N` (quiet ambient vs WASAPI loopback dropout).
    - Optional retry of `2026-12-27_portal_2_puzzle_01/retry_chunks.txt` (`134` partial local-distill chunks).
    - Batch-prepare chunks UI/CLI ([BATCH_PREPARE_CHUNKS_PLAN.md](BATCH_PREPARE_CHUNKS_PLAN.md)).
    - Re-test/pin `mtp_n_max` (`6` vs `8`/`10`) once `v2` compact tokens & buckets are live.
