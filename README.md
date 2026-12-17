# Orbital Dive

A local, free, open-source computer-use agent in the spirit of OpenAI Skydive:
a continuous perception-action loop on top of an LLM planner, built to run on
the two-PC home lab (Cockpit PC + Strata).

The stack in one line: **planner (LLM, text-only) + perception (desktop capture
→ small vision model → text events) + reflex executor (UIA / CDP / SendInput)
+ overlay (visible agent cursor, captions, previews) + safety gate**, all local.

Design source: "OpenAI Skydive - Feature Summary" Google Doc (gap analysis,
two-PC architecture, builder notes, resolution/frame-rate strategy).

## What makes it fast

1. Continuous desktop video feed instead of a screenshot loop.
2. Speech handled as streaming partials, not a full transcription cascade.
3. Two-tier action: a fast reflex executor under a slow LLM planner.
4. An overlay layer so the human always sees what the agent is doing.

## Control surface hierarchy

1. UIA accessibility tree for native Windows apps.
2. DOM + CDP for browsers.
3. Pixels last: vision model + OCR + template matching, then SendInput by coordinate.

## Repository layout

    orbital_dive/
      capture/     desktop capture stage, rolling frame buffer,
                   diff detector / screen-delta event emitter
      perception/  small-VLM screen summarizer, native-resolution crop reader
      executor/    reflex executor: UIA backend, CDP backend, SendInput fallback
      overlay/     transparent always-on-top layer: agent cursor, ripples,
                   teaching circles, action captions, preview bubbles
      planner/     text-only planner client (Strata over the network)
      safety/      dangerous-action gate, user-input priority hook, guard scoring
      loop/        closed loop: perception -> planner -> executor -> re-observe,
                   planner context, budgets, emergency stop, JSONL session log
      voice/       mic capture + VAD, streaming Whisper STT partials,
                   sentence-level Kokoro neural TTS, barge-in / stop-keyword
                   events (engines reused from the max_headroom voice avatar)
      config.py    frame rates, model endpoints, VRAM budget knobs
    tests/         smoke tests that run anywhere (no Windows APIs required)
    scripts/       setup helpers, stage smokes, the desktop runner

## Runtime notes

- UIA, SendInput and Windows Graphics Capture must run on Windows itself,
  NOT inside WSL. WSL is for development and tests only.
- Capture at native 4K, feed the vision model a downscaled frame (1080p or
  720p), and pull native-resolution crops for small text.
- Gate the VLM, not the capture: cheap pixel-diff on every frame, VLM only on
  change or right before a decision.

## Platform plan

Development starts in WSL (scaffolding, planner client, smoke tests). Once the
initial batch of tickets is complete, the repo moves to Windows proper: the
capture, UIA/SendInput execution and overlay work needs native Windows APIs,
so everything after the scaffolding phase is built and run there.

## Roadmap (from the design doc)

- Phase 1: latency polish — streaming STT partials, sentence-level TTS, barge-in.
- Phase 2: perception — Windows Graphics Capture stage, frame buffer,
  screen-delta events into planner context.
- Phase 3: execution — OS-level input layer, visible agent cursor, UIA element
  lookup; keep CDP for browsers.
- Phase 4: overlay — transparent fullscreen layer, annotations, teaching
  circles, action captions.
- Phase 5: control and safety — input-priority hooks, dangerous-action gate,
  guard model.
- Phase 6: evaluation — OSWorld-style task harness, measure, tune speed tiers.

Integrations: Google Workspace, media, tickets and A2A stay as the action
surface; social/messaging apps are out of scope.

## Overlay smoke test (Windows only)

The Phase 4 overlay (`orbital_dive/overlay/layer.py`) is a transparent,
click-through, always-on-top layered window: agent cursor, click ripples,
teaching circles, action captions and dangerous-action preview bubbles.
The scene model (`overlay/scene.py`) is platform-free and unit-tested
anywhere; the window itself needs pywin32 on Windows. To see it live:

    python scripts/smoke_overlay.py

While it runs, click and type through it into another app — input must
pass through and focus must never jump to the overlay.

## Capture smoke test (Windows only)

The Phase 2 capture stage (`orbital_dive/capture/`) wires Windows Graphics
Capture (via `windows-capture`) into a two-tier rolling frame buffer
(native frames for crops, downscaled frames for the VLM) and a cheap
per-frame pixel diff that emits text screen-delta events into the planner
context. The diff runs on every frame; the VLM is only invoked on change
or right before a decision. To see it live:

    python scripts/smoke_capture.py --seconds 10

Move windows or open a dialog while it runs: you should see native 4K
frames arriving at the configured fps and `[screen-delta]` events printed
for the changes. Nothing is written to disk (zero retention).

## Voice smoke test (Windows only)

The Phase 1 voice stage (`orbital_dive/voice/`) wires mic capture + energy
VAD into local streaming Whisper (faster-whisper, CPU int8 by default — no
cloud STT, no torch), emits provisional partial transcripts while you speak
and a final transcript when you stop, speaks planner output sentence-by-
sentence through the **Kokoro neural voice**, and barges in: user speech
while the agent is talking/acting pauses the loop and cancels TTS; a stop
keyword ("stop", "cancel", "never mind") in a final transcript cancels the
current action sequence. All voice events are text (`[voice] ...`) for the
orchestrator (T-1548). The pure decision logic (VAD, barge-in, sentence
splitting, partial clock) is unit-tested anywhere; mic/Whisper/Kokoro need
Windows.

**Engine reuse (no rolled-own STT/TTS).** The STT, TTS and self-echo guard
are the *same engines* the lab's max_headroom voice avatar already runs:
`providers.stt_whisper.WhisperSTT` (local faster-whisper), `kokoro_onnx.Kokoro`
neural TTS, and `core.echo.EchoGuard` (rejects the agent's own voice returning
through the speakers so barge-in only fires on a real user). `voice/backend.py`
locates the max_headroom checkout and loads them; it never synthesizes or
recognizes on its own. Resolution order for the checkout root:
`VoiceConfig.backend_path` → `ORBITAL_VOICE_BACKEND` env →
`C:\Users\sgtke\code\max_headroom`. The heavy engines live in max_headroom's
`agent\.venv`, so **run the voice stage under that interpreter** (it provides
kokoro_onnx, pipecat, faster-whisper and the CUDA DLLs); orbital's own
`requirements.txt` only carries sounddevice + faster-whisper for the mic path.
Kokoro prefers CUDA (onnxruntime-gpu) and falls back to CPU; STT defaults to
CPU int8 so it never starves the planner's VRAM budget.

Silent self-test (no mic, **no audible output** — Kokoro-synthesized speech
through the real VAD+STT path, plus sentence-TTS buffer/duration/energy
checks, barge-in cancel/recovery, and WAV files for offline inspection):

    C:\Users\sgtke\code\max_headroom\agent\.venv\Scripts\python.exe scripts\smoke_voice.py --self-test

Exit code 0 = all checks passed. Synthesized WAVs are written to `--wav-dir`
(default: a temp folder). Nothing is played through the speakers during
development.

## Executor smoke test (Windows only)

The Phase 3 executor (`orbital_dive/executor/`) is the two-tier action
layer under the planner: UIA patterns for native Windows apps, DOM + CDP
for browsers, SendInput coordinates as the pixel fallback — every action
passes the safety gate first, and `dry_run=True` logs intended actions
without executing. To see it live:

    python scripts/smoke_executor.py --launch-chrome

Checks, in order: a dry-run plan (nothing executes, gate still blocks
irreversible verbs), SendInput + UIA against a scratch Notepad window it
opens and closes without saving (cursor move, click, typing verified by
UIA read-back, tree snapshot, reflex type step), and CDP against a
scratch headless Chrome (query, type, click, DOM read-back). Use
`--dry-run` for a no-input pass, or `--cdp-port 9222` to target a browser
you started yourself with `--remote-debugging-port=9222`. Unit tests
(`pytest`) run anywhere with fake backends.

## Perception smoke test (Windows only)

The Phase 2 perception stage (`orbital_dive/perception/`) feeds the small
vision model a downscaled frame (1080p/720p per `config.py`) and produces
compact text screen summaries for the planner context. VLM calls are gated
by the capture delta detector: summarize on change or right before a
decision (`force=True`), never per frame, and never faster than
`VisionConfig.max_hz`. Small text is read from native-resolution crops
(`CropReader`): pytesseract OCR by default (the pixel-path fallback), or
the VLM on the crop alone when a question is asked. To see it live:

    python scripts/smoke_perception.py --seconds 10
    python scripts/smoke_perception.py --ocr-only      # no VLM server needed

Open a window with visible text before running: check 3 OCRs a native
top-center crop and should read real text back. The VLM checks need an
OpenAI-compatible vision endpoint (`--vlm-url`, default from config);
they are skipped when it is unreachable. Nothing is written to disk.

## Safety smoke test (Windows only)

The Phase 5 safety layer (`orbital_dive/safety/`) gates every action by
reversibility before the executor runs it: irreversible verbs (delete,
send, pay, publish, overwrite, install) get a preview bubble with a
countdown and cancel if you touch keyboard/mouse during it; a guard
scorer queues low-confidence steps for explicit human confirmation; any
human input pauses the agent loop (user-input priority); and Ctrl+Alt+K
is a global kill hotkey that stops the loop mid-action. The gate is wired
into `ReflexExecutor.execute()`, which checks the hook between
micro-steps. To see the whole flow live:

    python scripts/smoke_safety.py

The demo simulates agent steps (nothing is injected into your apps).
During the preview countdown, type or move the mouse to cancel; during
the final long action, press Ctrl+Alt+K to kill it. The overlay shows
captions and the preview bubble throughout.

### Kill-hotkey code check (any platform)

The Ctrl+Alt+K kill hotkey can be verified without a physical keypress
(the low-level hook ignores injected/synthetic input by design). The
code-level counterpart of the safety smoke feeds the chord through
`InputPriorityHook.note_input()` — the same entry point the Windows
hook callbacks feed — and runs the same flow, including the real closed
loop for the long action:

    python scripts/smoke_kill_hotkey.py --kill-at preview   # kill mid-countdown
    python scripts/smoke_kill_hotkey.py --kill-at action    # kill mid-action (default)

Both scenarios must print the kill confirmation (`2/4 preview: killed by
hotkey` / `4/4 kill hotkey stopped the loop mid-action (correct!)`) and
exit 0. `tests/test_kill_hotkey.py` asserts this end to end (subprocess
exit codes included) plus the hook/gate/loop kill paths in-process; it
runs anywhere as part of `pytest`.

## Closed loop (the MVP demo)

The closed loop (`orbital_dive/loop/`) wires the stages end to end:
screen-delta events + perception summaries + voice events feed a rolling
text-only **planner context**; the **StrataPlanner** answers with
structured steps; each step passes the **safety gate** inside the
**reflex executor** (UIA > CDP > pixels); the loop **re-observes** to
verify the effect, then plans the next turn. Only text ever reaches the
planner or the log — no pixels, no audio.

Budgets and control (`config.LoopConfig`):

- `steps_per_turn` and `turn_wall_seconds` cap each turn; both are
  checked *between* micro-steps, so a cut never interrupts an action
  mid-flight.
- **Emergency stop** (`EmergencyStop`) is sticky and cancels mid-loop
  from any thread; it is chained into the executor's cancel, the global
  Ctrl+Alt+K kill hotkey and the voice stop keyword. Once fired, the loop
  never acts again until an explicit `reset()`.
- Every stage is appended to a **JSONL session log**
  (`sessions/session-<stamp>-<id>.jsonl`, git-ignored): instruction,
  perception, planner context/plan, each step's result, re-observation,
  budget cuts, cancels and the stop reason — flushed per record so a kill
  mid-turn still leaves a replayable log. `read_session()` /
  `replay_summary()` load it back for debugging.

To see the whole loop live on Windows:

    python scripts/smoke_loop.py                 # scratch headless Chrome
    python scripts/smoke_loop.py --dry-run       # no input at all
    python scripts/smoke_loop.py --planner-url http://192.168.1.212:8080/v1

If the Strata endpoint requires an API key, set `ORBITAL_PLANNER_API_KEY`
in the environment first (see "Planner API key" below) — the smoke reads
it from there and sends it as the auth header on every planner call.

The smoke starts its own scratch headless Chrome (throwaway profile,
terminated afterwards), runs a real type -> click -> verify turn through
CDP with a scripted local mock planner (or the lab Strata via
`--planner-url`), then checks both budgets, a mid-plan emergency stop,
the gate's confirmation queue + reject, and JSONL replay. Exit code 0 =
every check passed. The loop's decision logic (context, budgets, stop,
log, voice intake) is unit-tested anywhere with fakes — no Windows APIs.

## Desktop runner (one command)

`scripts/run_desktop.py` is the desktop entry point: it wires the real
DesktopCapture feed, the small-VLM screen summarizer (delta-gated per
`config.py`), the overlay (agent cursor + click ripples, action captions,
dangerous-action preview bubbles), the safety gate and the closed loop
into one command, with a JSONL session log under `sessions/` (git-ignored).
Windows only — the Cockpit PC, not WSL:

    python scripts/run_desktop.py "open Notepad and type hello"
    python scripts/run_desktop.py "..." --planner-url http://192.168.1.212:8080/v1

The planner API key comes **only** from the `ORBITAL_PLANNER_API_KEY`
environment variable (see "Planner API key" below) — never a CLI flag,
never logged. The runner health-checks the planner endpoint before
starting, then runs one closed-loop turn for the goal (perceive -> plan
-> gate -> execute -> re-observe) and exits; every step lands in the
session log, flushed per record so a kill mid-turn stays replayable.

Stopping: the global **Ctrl+Alt+K** kill hotkey is active the whole time
the runner runs and stops the loop mid-action (between micro-steps);
**Ctrl+C** in the console fires the same clean emergency stop. Either
way the runner tears down capture, overlay and input hooks and exits 0.

### Desktop runner smoke check

The code-level check runs anywhere (WSL included). It drives the exact
`DesktopRunner` wiring with a fake frame source, recording overlay and
recording executor backends — the hook, gate, loop, summarizer and
planner clients are the real ones (scripted in-process transports). The
Ctrl+Alt+K chord is fed through `InputPriorityHook.note_input()`, the
same entry point the Windows hook callbacks feed (the low-level hook
ignores injected input by design, so no physical keypress is needed):

    python scripts/smoke_desktop_runner.py          # any platform
    python scripts/smoke_desktop_runner.py --live   # Windows: real stages

It proves the runner starts, captures frames through the real sink
wiring (buffer + diff + delta events), perceives, executes a plan
through the gate with the agent cursor mirrored onto the overlay, and
stops cleanly on Ctrl+Alt+K and on the Ctrl+C interrupt path — with the
session log recording the stop reason. `--live` swaps in the real
DesktopCapture, OverlayLayer and installed input hook; executor backends
stay recording fakes, so no input is injected into your apps (stay idle:
human input pauses the agent by design). `tests/test_desktop_runner.py`
asserts all of this end to end (subprocess exit codes included) as part
of `pytest`.

## Setup

On Windows (the real runtime):

    powershell -File scripts/setup.ps1

On WSL (development only; Windows-only deps are skipped by platform markers):

    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt

## Planner smoke test

The planner client (`orbital_dive/planner/strata_client.py`) talks to the
Strata LLM over an OpenAI-compatible chat/completions endpoint — text only,
streaming tokens, structured action steps parsed with pydantic, reasoning
off by default for control turns. To smoke it against any local server:

    python scripts/smoke_planner.py --base-url http://192.168.1.212:8080/v1 --model planner

Checks /models reachability, a control turn, token streaming, and structured
action output. Unit tests (`pytest`) run anywhere with no network at all.

### Planner API key (auth against the real Strata endpoint)

The lab Strata endpoint requires an API key (`authentication_error` without
one). Supply it through the environment — **never** commit it, paste it into
files, pass it as a CLI flag or echo it:

    export ORBITAL_PLANNER_API_KEY=...        # bash / WSL
    $env:ORBITAL_PLANNER_API_KEY = "..."      # PowerShell (Cockpit PC)

Resolution order: `ORBITAL_PLANNER_API_KEY` env (applied by
`config.load_settings()`, wins over config) → `PlannerConfig.api_key`
(config value) → none (no auth header, for open local servers). The key is
a pydantic `SecretStr`: it stays out of reprs, dumps and logs, and is sent
only as `Authorization: Bearer <key>` on every planner request — including
the `/models` health check. Both `scripts/smoke_planner.py` and
`scripts/smoke_loop.py --planner-url ...` read the env var automatically;
with a key configured the closed loop authenticates against the real
Strata endpoint:

    python scripts/smoke_planner.py --base-url http://192.168.1.212:8080/v1
    python scripts/smoke_loop.py --planner-url http://192.168.1.212:8080/v1

## License

GPL-3.0-or-later (free, open source).
