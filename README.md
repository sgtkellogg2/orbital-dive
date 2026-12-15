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
      voice/       mic capture + VAD, streaming Whisper STT partials,
                   sentence-level SAPI TTS, barge-in / stop-keyword events
      config.py    frame rates, model endpoints, VRAM budget knobs
    tests/         smoke tests that run anywhere (no Windows APIs required)
    scripts/       setup helpers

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
sentence through Windows SAPI, and barges in: user speech while the agent
is talking/acting pauses the loop and cancels TTS; a stop keyword ("stop",
"cancel", "never mind") in a final transcript cancels the current action
sequence. All voice events are text (`[voice] ...`) for the orchestrator
(T-1548). The pure decision logic (VAD, barge-in, sentence splitting,
partial clock) is unit-tested anywhere; mic/Whisper/SAPI need Windows.

Headless self-test (no mic needed — SAPI-synthesized speech through the
real VAD+STT path, plus TTS cancel/recovery and barge-in checks):

    python scripts/smoke_voice.py --self-test

Live mode (speak into the mic; talk over the greeting to test barge-in,
say "stop" to see the cancel event):

    python scripts/smoke_voice.py --seconds 20

Nothing is written to disk (zero retention).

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

## License

GPL-3.0-or-later (free, open source).
