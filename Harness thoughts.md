Here is the complete blueprint for the EchoSight harness, covering all the details we just locked in.

### **1\. The 4-Layer Architecture**

**Harness-First Design & Schema Parity:** Harness constraints precede model weights; recording, teacher distillation, and live runtime inference all consume the exact same unified telemetry schema, with all spatial math and filtering handled out-of-band on the CPU so R9700 VRAM stays dedicated to Gemma 4 12B.

> * **Layer 1 — Sensor & Capture Bus (CPU, continuous):** Captures 5 Hz DXGI video, 16 kHz WASAPI causal audio, and 30 Hz inputs into raw ring buffers, collecting passive telemetry without blocking the GPU.  
> * **Layer 2 — Deterministic Arbiter (CPU state machine, \<1 ms/tick):** Owns the clock, T0–T3 threat hysteresis, is\_safe\_pause gating, death/stall/loop overrides, 6-slot Explicit Token header assembly (with uniform UNKNOWN sentinels when hooks are absent), L0–L3 thinking-mode gating via prefilled empty thought channels, and Zone A prompt assembly (selecting which 1–2 memory facts or playbooks enter Zone A).  
> * **Layer 3 — Reflex Execution Loop (R9700, Gemma 4 12B, \~2.8 Hz / \~350 ms):** Consumes the multimodal packet and emits time-extended action chunks plus a 1-token threat signal (T0–T3).  
> * **Layer 4 — Async Sidecar (deferred past V1):** Event-driven for active tools (inspect\_hi\_res, consult\_backup to 26B-A4B) and curating \[MEM\_PROPOSE\] writes so Layer 3 never stalls. Any V1 cold-start briefing or three-tick loop fallback runs as a minimal synchronous stub or is likewise deferred past V1.

### **2\. Telemetry Push**

Collected on Layer 1 with sub-5 ms CPU overhead (\~20–25 tokens):

> * **Spatial Audio Vectors:** L/R pan, ILD, and ITD for immediate off-screen threat awareness.  
> * **Motion Vectors:** Frame-delta and coarse optical flow (cam\_pan/flow) to track camera movement.  
> * **Stall Detectors:** State counters tracking static pixel patches and zero visual change to prevent deadlocks.  
> * **Loop Counter:** Tracks repeated action sequences; hits three identical patterns to trigger an automatic escape.  
> * **Menu-stuck Recovery Flag:** A dedicated menu\_stuck flag that alerts the model it is trapped in an inventory interface.  
> * **UI Health & Resource Deltas:** Normalized 0.0–1.0 scalars via 5-state pixel ROI sampling or UNKNOWN sentinel fallback for instant defensive reactions without HUD OCR overhead.

**Deferred to V2 (Hook-Dependent Channels):**

> * **Relative World-Space Vectors (LOS-Filtered):** Camera-relative azimuth and elevation deltas to the primary threat to eliminate perspective-math ambiguity for range and bullet drop. Enforced by Layer 2 geometry occlusion checks—zeroed out behind cover so the model only receives data on engageable targets and still tracks visually.  
> * **Contextual State Vector:** Current stance (crouch, sprint, ADS) and weapon mode so the model instantly tunes aim-tracking speed and spread compensation without visually decoding character animations.

### **3\. Grounding Strategy**

> * **High-Contrast Cursor:** Paints a bright, distinct cursor crosshair and aim-dot directly on the DXGI buffer without relying on native UI rendering.  
> * **Menu-only Coordinate Grid:** Overlays a labeled reference grid (0.2 / 0.4 / 0.6 / 0.8) onto the frame strictly when cur\_free is active, turning coordinate estimation into a reliable multiple-choice pick.

### **4\. Input Contract & Backup Loop**

> * **Action-Chunk Preemption:** Emits a 1-token T0–T3 threat prefix plus a 6-slice 30 Hz action chunk that plays out over \~300 ms (the \~50 ms gap before the \~350 ms inference cadence is bridged by holding the last input or zeroing input until the next chunk arrives). Hard action-chunk flushes occur on recover\_death, menu\_stuck, loop\_escape, cutscene\_or\_loading, and is\_safe\_pause with strict retry caps and cooldowns.  
> * **Three-Tick Loop Fallback:** If the loop counter hits 3, the harness initiates an emergency loop\_escape (firing Escape or Tab with a cooldown to prevent open/close pause-menu oscillation) and consult\_backup(q) to fire your 26B model (deferred past V1 or using a minimal V1 stub), bypassing the local dead end without degrading loop speed.

### **5\. Cold-Start Briefing Pipeline (V1 Stub)**

Runs as a minimal pre-session stub in V1 until the full Layer 4 async sidecar is enabled:

> * **Game-Tagged Memory Store:** When your window shifts, Layer 4 queries M2 and M3 for facts specific to that executable (e.g., game:cyberpunk).  
> * **Orientation Synthesis:** Before play starts, the system drafts a brief orientation note summarizing your character, current quest, and active loop guardrails.  
> * **Zone A Injection:** This context is injected directly into Zone A alongside your real-time telemetry.

### **6\. Context Compression, Lean V1 Token Registry & L0–L3 Thinking Control**

> * **Explicit Special Tokens over Regex:** Reject delimited strings (e.g., ST:01-WP:02-AM:1) due to parsing/attention-routing fragility. Reuse Gemma 4's built-in \<unused\*\> slots starting at ID 6 (\<unused0\>) out of 6,227 reserved slots (up to ID 262143\) so the vocabulary size never needs resizing for GGUF export.  
> * **Fixed 6-Slot V1 Tick Header (Threat \-\> Control/Recovery \-\> Cursor \-\> Audio \-\> Health \-\> Thinking Mode):**  
  * **Slot 1 (Threat):** T0 (safe), T1 (alert), T2 (active combat), T3 (critical).  
  * **Slot 2 (Control / Recovery — strict priority order):** recover\_death \> menu\_stuck \> loop\_escape \> loop\_warn \> stall \> cutscene\_or\_loading \> ok.  
  * **Slot 3 (Cursor):** cur\_lock (gameplay reticle), cur\_free (enables 0.2–0.8 menu coordinate grid).  
  * **Slot 4 (Audio):** aud\_none (serves double duty for both quiet/centered and dropped/unavailable sentinel states, with option to split into aud\_unknown if silence vs. missing-hook distinction is needed later), aud\_left, aud\_right, aud\_spike.  
  * **Slot 5 (Health — 5-state scale):** hp\_unknown (sentinel), hp\_crit (\<25%), hp\_mid (25%–60%), hp\_high (61%–94%), hp\_full (95%–100%).  
  * **Slot 6 (Thinking Mode):** think\_off (L0), think\_short (L1), think\_deep (L2/L3).  
> * **L0–L3 Thinking Budgets & KV-Cache-Safe Enforcement:** Keep \<\|think\|\> static in the system prompt so the KV cache is never invalidated between ticks. For L0 Reflex (0 thought tokens, 90%+ of gameplay), Layer 2 structurally enforces no-think by prefilling an empty thought channel (\<\|channel\>thought\\n\<channel\|\>) right before decode. For L1 Micro-Thought (\~16–32 tok), L2 Tactical/UI (\~64 tok), and L3 Recovery (\~128+ tok), Layer 2 opens \<\|channel\>thought\\n with hard max-token caps and cooldowns.

| Slot | Token Name | Unused Slot / ID | Semantic Init Phrase |
| :---- | :---- | :---- | :---- |
| Slot 1 | T0 | \<unused0\> (ID 6\) | safe calm exploration |
| Slot 1 | T1 | \<unused1\> (ID 7\) | alert nearby caution |
| Slot 1 | T2 | \<unused2\> (ID 8\) | active combat engaged |
| Slot 1 | T3 | \<unused3\> (ID 9\) | critical danger dying |
| Slot 2 | recover\_death | \<unused4\> (ID 10\) | player died respawn recovery |
| Slot 2 | menu\_stuck | \<unused5\> (ID 11\) | trapped in menu inventory |
| Slot 2 | loop\_escape | \<unused6\> (ID 12\) | repeated loop emergency escape |
| Slot 2 | loop\_warn | \<unused7\> (ID 13\) | repeated action warning |
| Slot 2 | stall | \<unused8\> (ID 14\) | visual stall no change |
| Slot 2 | cutscene\_or\_loading | \<unused9\> (ID 15\) | cutscene or loading screen |
| Slot 2 | ok | \<unused10\> (ID 16\) | normal gameplay control ok |
| Slot 3 | cur\_lock | \<unused11\> (ID 17\) | gameplay reticle locked |
| Slot 3 | cur\_free | \<unused12\> (ID 18\) | free menu cursor grid |
| Slot 4 | aud\_none | \<unused13\> (ID 19\) | audio quiet centered or unavailable |
| Slot 4 | aud\_left | \<unused14\> (ID 20\) | audio threat left pan |
| Slot 4 | aud\_right | \<unused15\> (ID 21\) | audio threat right pan |
| Slot 4 | aud\_spike | \<unused16\> (ID 22\) | loud sudden audio spike |
| Slot 5 | hp\_unknown | \<unused17\> (ID 23\) | health unknown unavailable |
| Slot 5 | hp\_crit | \<unused18\> (ID 24\) | health critical low |
| Slot 5 | hp\_mid | \<unused19\> (ID 25\) | health medium injured |
| Slot 5 | hp\_high | \<unused20\> (ID 26\) | health high mostly healthy |
| Slot 5 | hp\_full | \<unused21\> (ID 27\) | health full maximum |
| Slot 6 | think\_off | \<unused22\> (ID 28\) | reflex no thinking |
| Slot 6 | think\_short | \<unused23\> (ID 29\) | brief micro thought |
| Slot 6 | think\_deep | \<unused24\> (ID 30\) | deep tactical recovery thought |

### **7\. Dataset Uniformity, Training Parity & Cross-Game Fallback**

> * **100% Training Coverage:** Apply explicit state and telemetry tokens universally across the entire training dataset (never a partial split like 30%) to prevent distribution shift and ensure the model grounds states rather than predicting tag presence.  
> * **Neutral Sentinel Fallback:** The Layer 2 Arbiter always runs uniformly at runtime. In games that do not expose a given telemetry hook, it emits a neutral sentinel token using the slot's neutral sentinel (aud\_none or hp\_unknown), allowing the model to ignore the missing channel and fall back cleanly to raw vision without handicap.  
> * **Random Telemetry Dropout (20–30%):** Randomly swap valid Audio and Health tokens to their neutral UNKNOWN sentinels during training so Gemma stays visually sharp and actively exercises the raw-vision fallback path.  
> * **Embedding Initialization & SFT Parity:** Initialize only the active \<unused\*\> rows from the average of their semantic subword embeddings and train just those rows alongside LoRA adapters. Include the exact empty \<\|channel\>thought\\n\<channel\|\> sequence on all L0 SFT examples.

### **8\. Layer 2 Fail-Safe & Reliability Guardrails**

> * **Debouncing & Hysteresis:** Require 2–3 consecutive ticks before flipping noisy triggers (like stall or hp\_crit) so single dropped frames, flashbangs, or brief HUD fades do not cause false alarms.  
> * **Confidence Gating to Neutral Sentinels:** If a sensor reading is stale or out-of-bounds (e.g., a blacked-out HUD ROI during a cutscene), Layer 2 never guesses—it immediately emits the slot's UNKNOWN sentinel.  
> * **Limited Override Authority & Capped Escapes:** Hard overrides (flushing action chunks or firing Escape/Tab) are restricted to unambiguous deadlock/safety states (recover\_death, menu\_stuck, loop\_escape, cutscene\_or\_loading, and is\_safe\_pause) with strict retry caps and cooldowns.  
> * **Isolated Sensor Wrappers:** Each Layer 1 reader runs inside its own exception guard and micro-timeout so a single device or window hiccup falls back to a neutral sentinel without stalling the 200 ms tick.  
> * **Contract Validation & Deterministic Replay Testing:** Validate all 6 token slots and context budget before GPU dispatch, and run offline unit tests against recorded edge-case gameplay (alt-tabbing, loading screens, dark scenes, frantic menus) to verify state transitions deterministically.

### **9\. Next Steps to Lock the Spec**

> * **Finalize Registry ID Mapping & Training Scripts:** Map the finalized 6-slot V1 tokens to Gemma 4 \<unused\*\> IDs (starting at ID 6\) and wire semantic embedding initialization \+ 20–30% dropout into the SFT pipeline.  
> * **Formalize the Layer 2 Arbiter Contract & Replay Suite:** Lock the exact CPU-to-prompt injection layout, prefilled L0 thought channel, and offline deterministic replay tests before fine-tuning begins.

This keeps 12B sovereign while guaranteeing it never wastes time figuring out where or why it is in a loop.