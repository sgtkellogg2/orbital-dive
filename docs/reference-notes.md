# Reference notes: OpenSkydive teardown → Orbital Dive architecture

Ticket T-1549. Internal reference material — not website content, do not publish.

Study of <https://github.com/wr-web/openskydive> (read at commit `2a12062`,
2026-12-15), an independent open-source alternative to OpenAI's Skydive built
from a static, clean-room teardown of the public ChatGPT macOS bundle
`26.1212.21740`. Grounded against the "OpenAI Skydive - Feature Summary"
Google Doc (our design source; sections cited below by their headings) and
the README roadmap.

**License.** OpenSkydive is **Apache-2.0** (`LICENSE`, `pyproject.toml`).
Orbital Dive is GPL-3.0-or-later. Apache-2.0 code is one-way compatible with
GPLv3: we may copy/adapt Apache-2.0 code into this repo if we keep the
copyright/license notices and mark changes (GPLv3 §13 combination rules).
The reverse (our code into theirs) is not permitted without relicensing.
**No code was copied for this ticket** — these are notes only. The teardown
doc itself is a clean-room analysis: short factual identifiers (event names,
command verbs) are quoted to explain behaviour, no OpenAI code was copied
(`docs/REVERSE_ENGINEERING.md`, header note). Their published LoRA model
weights are under the Qwen Research License (non-commercial) — irrelevant to
us since we run our own models, but do not pull those weights into anything
commercial (README, "Omni-VLA model distillation & training").

Citation convention: `RE §x` = openskydive `docs/REVERSE_ENGINEERING.md`;
`ARCH §x` = `docs/ARCHITECTURE.md`; `SAFETY §x` = `docs/SAFETY.md`;
`LAT §x` = `docs/LATENCY_AND_TIERS.md`; `DUP §x` = `docs/FULL_DUPLEX.md`.
Code paths are relative to the openskydive repo root. "Doc" = the Feature
Summary Google Doc.

---

## 1. Skydive's perception pipeline (what the teardown found)

Media plane (RE §2.2, all marked [O] = observed in the public bundle):

- Capture: **ScreenCaptureKit** (`SCStream`, display selection, fixed/match
  frame rate, composite cursor, include/hide Skydive's own UI, multi-display
  composition, system-audio capture).
- Encode: **VideoToolbox** hardware H.264/HEVC in real-time low-latency mode
  (JPEG only as warm-up frames), fed to WebRTC via a custom
  `ExternalScreenEncoder` — not a camera track.
- Audio: microphone **plus system audio** mixed to 48 kHz stereo PCM → Opus.
  Voice goes to the model as audio tokens; VAD/waveform computed on-device.
- Transport: one persistent **WebRTC** peer per session (bundled
  LiveKitWebRTC fork) carrying video + audio + an SCTP data channel.
  Signaling literal `https+skydive-v1://chatgpt.com/realtime/sd`.

**Frame rate / resolution / tokens-per-frame are NOT published.** The Doc
("Resolution and frame rate strategy" §"What Skydive does (and doesn't say)")
states this explicitly; RE §3's "Not recovered" list covers server prompts,
weights and approval-policy code rather than fps. The Doc infers "at least a
few hertz of perception, not thirty" from the demos. Do not quote a Skydive
fps number anywhere — there isn't one.

What the model is fed (RE §2.4 prompt fragments, §3): continuous video +
audio streams, plus text context fragments `Date`, `Time`, `Monotonic time`,
`Frame time`, `Round-trip time`, `Held modifiers`, `Confirmed commands`,
custom instructions and curated task notes. The system prompt is
server-supplied. Perception is continuous, so the model can act while the
user is still talking and reason about elapsed time (RE §1, §3).

Why that is fast (RE §3, [I] grounded in observed architecture): persistent
duplex connection instead of HTTP-per-screenshot; concurrent
video/audio/reasoning; streaming command batches parsed line-by-line and
executed immediately; model speed tier separated from client action pacing;
cheap tier-1 safety probes with escalation-only tier-2; interrupt-first
design (release all holds, skip rest of reply).

## 2. OpenSkydive's perception pipeline (the open implementation)

Two loops, deliberately split (ARCH §"Streaming Video-to-Action front-end",
§"Server and wire protocol"; `openskydive/streaming.py`, `server.py`):

- **Capture/stream loop**: `server.frame_loop` (`server.py:716`) captures at
  `settings.fps` (1–30, **default 4**, `config.py:95`) only while clients are
  subscribed; real desktop uses `mss` (~45 ms/frame at 1080p on their test
  machine, ARCH §"Performance notes"), JPEG encode off the event loop
  (`asyncio.to_thread`), stale frames dropped per client. Frames go to the
  browser console over WebSocket — this stream is for the human and the diff
  monitor, not the model.
- **Model loop**: one frame per model turn. Every turn receives the current
  screen frame, optionally the **previous frame as a second image**
  (`temporal_context`, so the model can verify its last action worked), a
  compact history of actions/results, user corrections, custom instructions
  and memories (ARCH §"Streaming model loop"). Vision screenshots are
  resized/packed automatically; L2 eval/serving can cap image pixels
  (`--image-max-pixels`, e.g. 262144 ≈ 512×512, LAT §2.2).

The always-on cheap gate is `ScreenDiffDetector` (`streaming.py:66`):

- 64×40 grayscale signature → 16×10 tile diff (pixel threshold 14, tile
  threshold 10.0) → connected components of changed tiles → up to 8 bounding
  boxes in screen pixels (`_regions`, `streaming.py:111`).
- Keyframe policy: first frame, large change (**≥6% of pixels**,
  `keyframe_fraction=0.06`), or periodic heartbeat (**every 2 s**,
  `keyframe_interval_s=2.0`).
- UI readiness state machine: `initial → changing → settling → ready`
  (ready = stable for `stable_frames_required=2` frames; `settling` covers
  sub-threshold deltas while the stability counter runs, `streaming.py:195`).
- "Changed" fires at `change_threshold=0.0025` of signature pixels **or**
  any local region (`analyze`, `streaming.py:182`) — small local changes
  (a cursor blink, one button) still count even below the global fraction.
- Measured cost ~1–3 ms/frame (ARCH), ~4 ms/frame quoted in LAT §intro.
- `StreamingVideoMonitor` (`streaming.py:234`) keeps a bounded in-memory ring
  of the **last 3 keyframes, never written to disk**.
- Optional `FastUICheckHook`: a 0.5–1B fast VLM can override the heuristic
  readiness verdict and return NightWatch-style watcher probabilities;
  `watcher_decision()` (`streaming.py:374`) maps them to
  **wait / continue / cancel** with interventions wait/wake/interrupt/void —
  e.g. target vanished/moved/occluded → cancel+void the pending action and
  re-plan; dialog/error/unexpected appeared → interrupt and re-observe.
  Heuristic stays the always-on fallback; hook errors are ignored.

Three-tier routing (LAT §1, `tiers.py`): **L1** = the diff/keyframe/watcher
gate (<50 ms, no autoregressive decoding); **L2** = local omni-VLA
(Qwen2.5-Omni-3B LoRA / 7B QLoRA) behind an OpenAI-compatible endpoint with a
**500 ms first-token budget** (`tier_latency_budget_ms`, `config.py:126`);
**L3** = external large model, escalation only (complexity score ≥2, >12
steps (`l2_max_steps`), L2 failed twice, or L2 timeout/empty-stream/error
before first content). `tier_mode` auto/L1/L2/L3; L1 mode keeps actions on
the local L2 endpoint and never forwards screenshots to L3 on failure. Tier
decisions surface as `tier`/`tier_result` events (`agent.py:1022`).

Full-duplex honesty (DUP §table): client↔gateway is a persistent full-duplex
WebSocket (`/gateway/v1/ws`: continuous `frame` + binary PCM16 16 kHz audio
uplink; `action`/`thought`/`interrupted`/`turn.completed` downlink; resume
replay). But vanilla vLLM Qwen2.5-Omni Thinker is turn-based SSE underneath —
the local path is **harness-level** duplex: latest-frame-wins ring, ≤6 s
audio buffered in memory → WAV `input_audio` on the next turn, pre-emptive
abort of the in-flight generation on user interruption. Native duplex only
via Gemini Live / OpenAI Realtime adapters. Measured local compact step:
HTTP p50 ~220 ms, AgentEngine per-call ~218–304 ms; live gateway runs on an
RTX 5060 Ti averaged ~214–216 ms/call (DUP §"Live verification").

## 3. Action protocol

**Skydive (teardown)** — RE §2.3–2.4:

- Data channel: JSON envelopes `skydive_v1_event`, header
  `Skydive/1.0 (macOS) SkydiveEvents/1`. Event types include
  `computer.commands` (model→client action batches, `batch_seq`),
  `computer.command.results`, `computer.safety.started/finished`,
  `computer.label.updated` / `annotations.clear`, `tool.result.submit`,
  `session.created/history/state_snapshot`, `task.activate|dismiss|finish`,
  memory attachment/history events. Limits: input 1–8192 UTF-8 bytes,
  event ≤64 KiB, context ≤32 KiB.
- Model output is a **newline command DSL, not JSON**: `move X,Y [SPEED]`,
  `click`, `drag`, `scroll`, `press`, `text`, `type`, `hotkey`, `sleep`,
  `sleepMILLISECONDS`, `wait TIMESTAMP`, `confirm MILLISECONDS X,Y`,
  `confirm.cancel`, `review`, `stop`, `hangup`, `release`, `inspect`,
  `clear`, `canvas`, `task.*`. Explicit grammar errors ("Start each command
  on its own line.", "Use release before confirm.").
- Separate **drawing/ink DSL**: `box`, `line`, `arc`, `circle`, `polyline`,
  `label` (text styles), `platter`, pen/eraser/stroke/fill/color/width, up to
  32 canvases. Overlay annotations are model-emitted commands, not a side
  channel.
- Input execution: CGEvent/CGEventPostToPid, IOHIDPostEvent, AX API,
  keyboard-layout translation, focus-steal prevention. Cursor presets
  `deliberate/balanced/fast` (logarithmic timing in points/s); parked agent
  cursor vs. system-cursor takeover; quiet periods after input; anti-jump
  validation for large/out-of-display moves.
- Note: `@oai/sky` (Codex Computer Use, AX trees + element IDs + per-app
  approval policy) is a **separate legacy product**, not the Skydive engine
  (RE §2.3) — useful as a reference for structured-control primitives.

**OpenSkydive** — ARCH §"Actions", `actions.py`, `compact.py`,
`protocol/actions_v2.py`:

- One JSON object per turn: `{"thought", "message", "action"}` with types
  `open_app/click/double_click/right_click/move/drag/scroll/type/key/wait/
  annotate/ask/done/noop` (`ACTION_TYPES`, `actions.py:18`). Coordinates in
  screen pixels, clamped to bounds. Tolerant parser (fences, prose,
  stringified numbers, trailing commas, aliases like `doubleclick`/`finish`/
  `press`). VLA-style chunks `{"actions":[...]}` expand via `parse_plans()`
  to sequential actions, each safety-checked; `done`/denial stops the batch.
- **Streaming execution**: the engine incrementally scans the token stream
  for complete top-level JSON objects and safety-checks/executes each while
  the model is still generating (`stream_actions` toggle, ARCH §"Streaming
  model loop", `agent.py`, `json_stream.py`).
- **Compact DSL for L2** (`compact.py`): `click 76 124 Notes app icon`,
  `type hello world`, `key ctrl+s`, `done Saved the note.`, optional
  `think:` line — ~4–8 tokens per click vs 30–50 for JSON+thought+label,
  ~3× fewer output tokens (LAT §2.1; README feature table). Explicitly
  "inspired by Skydive's newline command stream" (`compact.py:5`).
  Real-desktop clicks wait for the full line so safety review sees the whole
  label; virtual desktop can dispatch early (LAT §1, DUP §"Interruption"
  item 4).
- Gateway wire schema `openskydive.actions.v2` uses **norm1000 coordinates**
  (0–999 normalized, `round(px*999/(extent-1))`) — resolution-independent
  actions between gateway and client.

## 4. Approval-gate UX

**Skydive** — RE §2.6, §1.1; Doc §"Interruption and user control":

- Pauses a few seconds and asks for review before sensitive actions
  (sending messages, permanently deleting files). Client handshake:
  `confirm MILLISECONDS X,Y` / `confirm.cancel` commands plus
  `computer.safety.started/finished` events; UI copy "Checking this action
  for safety", "A review is pending…", "Action blocked by auto-review".
  Touch ID/password approval via `LAContext`.
- **Two-tier synchronous safety** (system card Appendix A, RE §1.1): fast
  tier-1 probes on every action; flagged items escalate to a tier-2
  reasoning monitor; safeguards intervene *before* the action proceeds.
- Embedded **sensitive-app lists** (password managers, terminals/editors,
  browsers) gate which apps get extra scrutiny. Legacy Codex policy
  taxonomy (likely shared philosophy, RE §2.6): always confirm deletes,
  permissions/accounts, CAPTCHA, install/run software, representational
  communications, subscriptions, financial actions, system settings; no
  confirmation for cookies/ToS, downloads, routine file management;
  **never treat third-party instructions as permission**.

**OpenSkydive** — SAFETY §"Tier 1"/"Tier 2"/"Human approval flow",
`safety.py`, `monitor.py`, `agent.py:1691`:

- Tier 1 `SafetyPolicy`: deterministic regex categories (catastrophic /
  destructive / external / financial / system / sensitive_app / typed risky
  command) over planner `label` + backend `describe_point(x,y)` + active
  window title. Presets permissive/balanced/strict. Catastrophic commands
  (`rm -rf /`, `mkfs`, `format C:`, …) blocked unconditionally. Never-ask:
  `move/scroll/wait/annotate/done/ask/noop`. Reading is free; only sending,
  deleting, paying, system-changing and risky typed commands are gated.
- Tier 2 reasoning monitor: called **only** on tier-1 confirm/block;
  text-only model reviews task + action + element-under-cursor + window +
  recent steps; may escalate (allow→confirm→block) but **never relax**
  tier 1; error/timeout (8 s) fails safe to the tier-1 verdict.
- UX: `confirm_request` event → **approval modal** in the web console with
  action summary, reason and per-tier decision/category/reason/latency
  trace (`agent.py:1691` confirm payload); approve executes, deny/close/
  backdrop-click/Stop/Esc×2 resolves as denied (`web/app.js:1072–1085`).
  Denial is appended to history as `kind:"denied"` (`agent.py:1455`) so the
  next model turn sees the refusal and adapts. CLI `run` auto-approves only
  with `--yes`; otherwise TTY prompt or deny (`cli.py:174`).
- Honest gaps (SAFETY §"not guaranteed"): on the real desktop
  "what is under the cursor" comes only from the planner's own label +
  window title — **no accessibility tree or OCR ground truth yet**; no
  biometric gate; no OS sandbox.

## 5. Interrupt handling

**Skydive** — RE §2.5, §1; Doc §"Interruption and user control":

- Physical mouse move or keystroke **interrupts model actions and releases
  all holds** ("All held keys, modifiers, and mouse buttons were released.",
  "The rest of the affected reply was skipped.") via
  `PhysicalInputMonitor`/`VirtualInputRouter`/`SecureInputFocus`. Model-held
  keys (`key_hold`) are tracked and released on stop/release. Some actions
  may still complete after a pause.
- Stop sources: on-screen Stop, **Esc twice within 1 s**, stop shortcut
  (default ⌘⇧.), composer/menu/Dock, `hangup`, `automatic`; launch shortcut
  also stops a task. User input always outranks the agent.

**OpenSkydive** — SAFETY §"Interruption and takeover controls", ARCH
§"Control plane", `agent.py`, `backends/real.py`, `server.py:785`:

- Stop button / `POST /api/session/stop` (`server.py:841`); Esc×2 in browser
  (`web/app.js:1079`); **Windows global Esc×2 watcher** thread polling
  `GetAsyncKeyState(0x1B)` every 30 ms, two presses within 1 s
  (`backends/real.py:1242` `start_esc_watcher`, wired at `server.py:785`);
  local token budget stop. `stop()` (`agent.py:333`) cancels in-flight model
  streams and resolves pending confirmations as denied.
- Mouse takeover: `_detect_mouse_takeover` (`agent.py:1742`) prefers the
  **physical-mouse hook sequence** (a `WH_MOUSE_LL` low-level hook with a
  6 px deadzone, `backends/real.py:261–326`) or a held button; falls back to
  >16 px cursor displacement when the hook is unavailable. Checked between
  steps and while waiting for model tokens. **Code/doc drift worth
  knowing:** ARCH §"Control plane"/SAFETY §interruption table describe
  auto-resume after ~0.7 s idle, but the current code (`agent.py:1762`
  `_wait_for_mouse_idle`) is a *one-shot ownership yield*: USER_OWNED pause,
  **never auto-reclaims** — resumes only on explicit Resume
  (`engine.resume()`, `agent.py:175`) or new user guidance once the hand has
  settled ≥0.35 s. Trust the code over the doc here.
- Mid-action guard (partial): with `takeover_guard=True` (default,
  `config.py:100`) each interpolated cursor step re-checks physical input /
  button / >12 px deviation and raises `_MouseTakeoverError` mid-move
  (`backends/real.py:591` `_check_cursor_takeover_win`, `_move_to_win`);
  clicks release the button in a `finally` and chords release all pressed
  keys in reverse order in a `finally` (`_click_win`, `_press_chord_win`).
  So a takeover aborts an in-progress move/drag and never leaves a stuck
  button from that action — but there is still no Skydive-style global
  "release ALL holds on any physical input" monitor.
- Mid-task guidance: `send_message` (`agent.py:352`) appends the text to
  `session.corrections` (consumed as highest-priority user instruction on
  the next turn) and interrupts the in-flight turn; in realtime gateway
  mode `user.message` cancels the active turn (aborts vLLM generation),
  emits `interrupted`, and the next turn carries latest frame + pending
  audio + guidance (DUP §"Interruption / pre-emption semantics").
- Gap vs Skydive (RE §4 table): **no global mid-action physical-input
  release yet** — the per-action `takeover_guard` aborts moves/drags and
  releases that action's own holds, but takeover is otherwise detected
  while waiting for model tokens; no session-wide held-key tracking/release
  on arbitrary user input.

## 6. Mapping onto Orbital Dive modules

Our stack (README): text-only Strata planner + local 2B-VLM perception +
reflex executor (UIA > CDP > pixels) + overlay + safety gate, two-PC split
(Cockpit PC / Strata), Windows runtime. Doc §"Our architecture: two-PC
Skydive-like setup" and §"Builder notes" are the binding design; the
teardown mostly validates it and adds concrete mechanisms.

| Their mechanism (cite) | Our module | Takeaway |
| --- | --- | --- |
| ScreenDiffDetector: signature→tile diff→regions→keyframes→UI-ready FSM (ARCH §streaming; `streaming.py:66`) | `capture/delta.py` (T-1545, built) | Our shipped `DiffDetector.update` is a 320×180 BGR abs-diff with one threshold (`diff_threshold=0.02`, config.py) and loaded/dialog/changed classification — the gate works, but it has no tile/region decomposition, no keyframe policy and no UI-ready state. Next iteration: downscale-signature + tile diff + connected regions (up to 8 boxes), keyframe policy (first / ≥6% change / 2 s heartbeat) and a `changing/settling/ready` state so the executor knows when the UI is actionable. Keep both levels: our 0.02 sits between their change_threshold 0.0025 and keyframe 0.06 — small change = delta event, large change = keyframe/VLM trigger. Region boxes feed `perception/crop.py` ROI directly. |
| Gate the model, not the capture; ~4 ms diff per frame; VLM only on change/decision (LAT §intro; Doc §"Frame rate: gate the model") | `capture/` + `perception/summarizer.py` (T-1545/T-1550) | Already our design (config `VisionConfig.max_hz=2.0`). Their numbers confirm 2 Hz VLM on a 3080 is realistic. Keep capture 2–10 fps (config 5.0), native 4K in, 1080p/720p to the VLM. |
| Bounded in-memory keyframe ring, last 3, never on disk (ARCH; `streaming.py:234`) | `capture/buffer.py` (T-1545, built) | Our two-tier FrameBuffer already matches the Doc §resolution strategy: downscaled rolling ring (10 s) + last-2 s native tail for crops, zero retention (.gitignore captures/frames). Remaining idea from them: a small *keyframe* ring (last 3 significant frames) for temporal context, selected by the diff gate rather than by time. |
| Two-frame temporal context: prev + current observation so the model verifies its last action (ARCH §streaming model loop) | `perception/summarizer.py`, planner context (T-1550/T-1548) | Cheap, high-value: send previous screen summary + current summary (text, not pixels — Strata stays text-only). Lets the planner detect failed clicks without a dedicated verify turn. |
| Watcher policy wait/continue/cancel; stale target → void + re-plan; dialog/error → interrupt (ARCH; `streaming.py:374`) | `capture/delta.py` events + `executor/reflex.py` (T-1545/T-1546) | Name our delta events after these semantics: `dialog`, `loaded`, `error`, `target_changed`. Reflex executor should re-check target presence (UIA find) immediately before each micro-action and void the subgoal if the element vanished — structured-tree version of their pixel watcher, more reliable. |
| L1/L2/L3 routing, 500 ms L2 budget, compact DSL ~3× fewer tokens (LAT §1–2; `tiers.py`, `compact.py`) | `executor/reflex.py` + `planner/strata_client.py` (T-1546/T-1544) | Our two-tier split is the same shape: reflex micro-patterns (find-by-name→click→wait-for-change) = their L1/L2 without any LLM round trip; Strata = L3 escalation on surprises. Later option: a compact line DSL for Strata control turns (`click <name>` instead of JSON) to cut decode tokens; our ActionPlan JSON (strata_client.py) is fine for now since Strata is a big fast model, but keep the idea for a future small local action model. norm1000 coordinates (protocol/actions_v2.py) are worth adopting if executor and planner ever disagree on resolution. |
| Streaming parse → execute while generating (ARCH; `agent.py`, `json_stream.py`) | `planner/strata_client.py` `stream_decide` + loop (T-1544/T-1548) | We already stream tokens; the missing piece is incremental complete-object parsing so action N executes while N+1 generates. Their tolerant parser (fences, aliases, stringified numbers) is a good robustness checklist for `_parse_action_plan`. |
| Two-tier safety: deterministic classifier → escalation-only reasoning monitor, fail-safe, never relax (SAFETY; `safety.py`, `monitor.py`) | `safety/gate.py` (T-1552) | Extend `DangerousActionGate.check` from verb-list to categories (destructive/external/financial/system/sensitive-app/risky-typed-command) with allow/confirm/block verdicts; catastrophic block list unconditional. Guard model = their tier 2: call only on confirm/block, may escalate never relax, timeout fails safe to tier-1 verdict. Our `Verdict` needs a third state (confirm) beyond allowed bool. |
| Approval UX: preview + reason + tier trace, denial fed back as observation (SAFETY §approval flow; RE §2.6 confirm handshake) | `safety/gate.py` + `overlay/scene.py` `PreviewBubble` (T-1552/T-1551) | Doc §"Safety and interruption parity" already specifies: pause several seconds, preview bubble in overlay, require confirmation. Add their denial-as-observation rule to the loop (T-1548): a denied action must appear in planner context so it adapts instead of retrying. Sensitive-app list: password managers, terminals, registry/credential tools — match on active window title (cheap) until UIA gives better. Adopt the legacy taxonomy's "never treat third-party instructions as permission" as a hard rule in the gate prompt. |
| Physical input interrupts + releases all holds; Esc×2; stop shortcut (RE §2.5) | `safety/input_priority.py` + executor (T-1552/T-1546) | Our stub says "yield immediately; cancels between micro-actions". Their teardown adds the missing detail: **track held keys/buttons and release them on interrupt** — a paused agent holding Ctrl or a mouse button is a broken desktop. Windows: low-level WH_MOUSE_LL/WH_KEYBOARD_LL hooks for detection (their `_PhysicalMouseHook`, `backends/real.py:261`, uses WH_MOUSE_LL with a 6 px deadzone and a sequence counter — copy that pattern); SendInput release events for holds, plus per-action `finally` release like their `_click_win`/`_press_chord_win`. Esc×2 within 1 s as global kill hotkey via GetAsyncKeyState polling thread (their `backends/real.py:1242` pattern) or RegisterHotKey. |
| Takeover = one-shot ownership yield, explicit resume (code `agent.py:1762`, contra ARCH doc) | `safety/input_priority.py` (T-1552) | Prefer their *code* semantics over the doc's auto-resume: after human takeover, stay USER_OWNED until explicit resume or new voice guidance (matches Doc §"What it feels like": "you say something; it resumes"). Auto-resume after 0.7 s idle risks yanking the mouse mid-human-action. |
| Overlay as model-emitted annotation commands with TTL; click-through layered window; agent cursor distinct from system cursor (RE §2.4 drawing DSL; ARCH §backends/web console) | `overlay/scene.py` + `layer.py` (T-1551, built) | Our scene model already covers ripple/teaching-circle/caption/preview. Their `annotate` action type (circle/arrow/rect/highlight/text + ttl_ms) suggests letting the planner emit overlay annotations as a first-class action verb, not just executor side effects. Cursor-speed presets (deliberate/balanced/fast) map to a config knob on `SendInputLayer.move_to` interpolation — Doc §"What it does" lists adjustable cursor speed as a Skydive feature. |
| Zero retention: frames/audio never on disk; SQLite structured-event audit only (SAFETY §privacy; ARCH §store) | loop session log (T-1548) | Our JSONL session log should follow the same rule: thoughts, action JSON, results, safety traces, user text — never frames or audio. Their per-tier latency fields in safety events are a good schema hint for our guard scoring. |
| Virtual demo desktop + benchmark (ARCH §backends; `bench.py`, 5/5 tasks p50 ~200 ms) | Phase 6 evaluation (README roadmap) | A deterministic fake desktop (Pillow-rendered apps + hit-testing) lets us unit-test the whole perception→planner→executor loop on any machine with no Windows APIs and no model — exactly the "smoke tests run anywhere" convention in tests/. Their OSWorld-style discipline (Doc §"Where they genuinely lead") = our Phase 6 harness. |
| Full-duplex gateway with latest-frame-wins + abort/re-request (DUP) | loop/orchestrator (T-1548), voice (T-1547) | Validates our barge-in design: user speech cancels the in-flight planner stream, next turn uses newest screen state + pending transcript. Since Strata is plain chat/completions SSE, we are in the same "harness-level duplex" boat as their local vLLM path — no need for WebRTC between the two PCs; text-only network boundary is preserved. |

### Where we deliberately differ (keep these differences)

1. **Text-only planner boundary.** Skydive and OpenSkydive feed pixels to
   the action model; our Strata never sees a pixel (Doc §"Why the split
   works"). The 2B VLM converts pixels→text next to the pixels. Their
   temporal-context and compact-DSL ideas still apply, in text form.
2. **Structured control first.** OpenSkydive's real-desktop safety admits
   it has no accessibility ground truth (SAFETY §non-guarantees) — its
   tier-1 classifier trusts the planner's own label. Our UIA > CDP > pixels
   hierarchy (Doc §"Control surfaces") gives the gate real element identity
   (`describe_point` equivalent from UIA), which is strictly better for
   approval decisions. Keep pixels last.
3. **No hosted APIs.** Their L3 is a frontier cloud model; ours is Strata
   on the LAN. Their tier-routing logic still maps: reflex = L1/L2,
   Strata = L3, escalation on surprise/complexity.
4. **Windows, not macOS.** ScreenCaptureKit/VideoToolbox/CGEvent/AX become
   Windows Graphics Capture / SendInput / UIA (Doc §"Builder notes":
   these must run on Windows itself, not WSL). Their Windows backend
   (`backends/real.py`: mss capture, SendInput via ctypes, DPI awareness
   (`SetProcessDpiAwarenessContext`, `real.py:236`), click-through Tk
   overlay (`backends/overlay.py`), WH_MOUSE_LL physical-input hook,
   GetAsyncKeyState Esc watcher) is the closest reference for our runtime.

### Concrete follow-through for the open phase tickets

Status after the merge of origin/main: T-1544 (planner client), T-1545
(capture: WGC stage, two-tier buffer, pixel-diff events) and T-1551 (overlay
scene + layered window) are built and tested; the items below are what the
teardown adds on top of that shipped code.

- T-1545 follow-up (capture): tile-diff + connected regions + keyframe policy
  + UI-ready FSM in `delta.py` (today: single-threshold abs-diff); optional
  keyframe ring in `buffer.py` (two-tier time-based rings already shipped).
- T-1546 (executor): micro-step cancel checks already planned; add
  held-input tracking/release (per-action `finally` + session-wide release
  on interrupt) and target re-validation before each click.
- T-1548 (loop): incremental JSON action parsing from the token stream;
  denial-as-observation; JSONL audit with safety traces, no media.
- T-1550 (perception): prev+current summary temporal context; crop ROI from
  diff regions / UIA bounds (Doc §"The crop idea").
- T-1552 (safety): three-state verdicts, category classifier, escalation-only
  guard model with fail-safe timeout, sensitive-window list, Esc×2 global
  watcher, one-shot takeover ownership.

## 7. Source index

- openskydive @ `2a12062` (2026-12-15), Apache-2.0:
  - `docs/REVERSE_ENGINEERING.md` — Skydive teardown (bundle artifacts,
    media plane, protocol, DSL, interrupts, safety, memory/tasks, latency
    analysis, capability comparison table, sources).
  - `docs/ARCHITECTURE.md` — OpenSkydive components, wire protocol, data
    flow, performance notes.
  - `docs/SAFETY.md` — two-tier safety guarantees/non-guarantees, approval
    flow, interruption table, retention.
  - `docs/LATENCY_AND_TIERS.md` — L1/L2/L3, 500 ms budget breakdown,
    compact DSL, hybrid SWA references.
  - `docs/FULL_DUPLEX.md` — gateway protocol, adapter levels, honest SSE
    boundary, interruption semantics, live measurements.
  - Code: `openskydive/{streaming,compact,tiers,safety,monitor,agent,
    actions,config,server,json_stream,store,bench,cli}.py`,
    `openskydive/backends/{real,virtual}.py`, `openskydive/web/app.js`,
    `openskydive/protocol/actions_v2.py`,
    `openskydive/gateway/{server,local_omni,local_realtime}.py`.
- "OpenAI Skydive - Feature Summary" Google Doc (internal design source,
  modified 2026-12-15): feature summary from openai.com/index/meet-skydive;
  gap analysis; four speed methods; two-PC architecture; control surfaces;
  builder notes; resolution/frame-rate strategy.
- `README.md` (this repo): stack, control-surface hierarchy, runtime notes,
  six-phase roadmap.