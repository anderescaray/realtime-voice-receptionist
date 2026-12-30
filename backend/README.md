# Backend

Call server, voice layers and (later) the clinic engine. Python 3.12, managed with `uv`.

## Seed the clinic

`make seed` deletes and rebuilds `data/clinic.db` from the static catalogue (default
anchor Monday `2026-11-16`). Use `make seed ANCHOR=YYYY-MM-DD` to shift the diary and
absences to another Monday. Every patient and phone number in the seed is synthetic.

## Talk to it from a browser

```bash
cp ../.env.example ../.env   # fill in DEEPGRAM_API_KEY and ANTHROPIC_API_KEY
HOST=127.0.0.1 TURNSTILE_DISABLED=1 CALLS_PER_VISITOR_PER_DAY=0 make run
```

For local browser tests and the bench, the command above binds to loopback and
disables Turnstile, the daily quota and the limits on attempts and simultaneous calls. Never expose this server through a public proxy.
A zero quota requires both settings. The call duration cap and provider charges still apply.

From WSL, open `http://localhost:7860` in Chrome on Windows. The page shows your
microphone level, the agent's level and the latency you hear on every turn. The first
start downloads the Kokoro voice (about 330 MB, into `~/.cache/pipecat/kokoro-onnx`).

## Call limits

Before a call starts, the server checks the visitor's attempts in the last minute
(`CALL_ATTEMPTS_PER_MINUTE`, 10), Turnstile, their calls today
(`CALLS_PER_VISITOR_PER_DAY`, 5) and the calls open now (`MAX_CONCURRENT_CALLS`, 5, and
`CONCURRENT_CALLS_PER_VISITOR`, 2). A visitor is an IPv4 address or an IPv6 /64.

**Known limitation:** the counts live in memory, so a restart clears them and a visitor
gets a fresh daily quota. This is deliberate: storing visitor addresses is not worth it
for this demo. The spending limits set at each provider are the backstop.

**Scaling:** `MAX_CONCURRENT_CALLS` depends on the server's CPU (audio, turn detection and,
with `cascade`, the local voice) and on each provider's concurrency and rate limits. The
counters belong to one process, so running several servers would need a shared store.

## Voice layers

`VOICE=` picks one; all share `run_call(transport, session)` (see `app/voice/__init__.py`).

| VOICE | What it is |
|---|---|
| `cascade` | Option B: Deepgram speech-to-text, Claude Haiku, Kokoro speech on this machine. `CASCADE_TTS=elevenlabs` makes it option B2: ElevenLabs speech (needs `ELEVENLABS_API_KEY`) |
| `gemini` | Option A1: Gemini Live (`gemini-3.8-live`), speech to speech. `GEMINI_MODE=brain` (default) uses `ask_clinic` -> Claude brain (needs `GOOGLE_API_KEY` and `ANTHROPIC_API_KEY`); `GEMINI_MODE=direct` wires clinic tools directly to Gemini Live (needs `GOOGLE_API_KEY`) |
| `grok` | Grok Voice 3.0 (xAI Voice Agent API, `grok-voice-latest`, $0.08/min), speech to speech with `ask_clinic` -> Claude brain. Needs `XAI_API_KEY` and `ANTHROPIC_API_KEY` |
| `openai` | Option A2: OpenAI Live (`gpt-live-1`), voice only, no clinic tools. Needs `OPENAI_API_KEY` |
| `none` | Silent stub for plumbing tests |

Cascade settings: `DEEPGRAM_MODEL` (`flux-general-multi` by default, or `nova-3` with
`DEEPGRAM_LANGUAGE=multi`), `ANTHROPIC_MODEL`, `KOKORO_VOICE`, `CASCADE_TTS` (`kokoro` or `elevenlabs`), `ELEVENLABS_VOICE_ID`, `ELEVENLABS_MODEL`. Gemini settings:
`GEMINI_MODEL`, `GEMINI_VOICE`, `GEMINI_MODE` (`brain` or `direct`). Grok settings:
`GROK_MODEL`, `GROK_VOICE`, `XAI_REALTIME_URL`. On the Gemini API free tier, Google may use what is
sent to improve its products, so test it with the scripted callers only.

## Recorded speech

`make run` starts a **development server**. It defaults to
`CLIPS_VOICE_SET=kokoro-ef_dora`, the committed bilingual set. Gemini and
OpenAI will sound different during recorded lines. The direct entry point
`uv run python -m app.server` requires the matching set unless explicitly
overridden. Leave the override unset for public operation. Matching Gemini and
OpenAI sets still need separate approval and generation under D18.

After editing the table in [contracts §6.1](../contracts.md) and its mirror in
`app/voice/phrases.json`, run `make seed` and
`make clips VOICE_SET=kokoro-ef_dora` with the local Kokoro model cached.
The server checks the recorded text, file format and every digest before startup.

**ElevenLabs set (option B2).** With `CASCADE_TTS=elevenlabs` and
`ELEVENLABS_API_KEY` in `.env`, `make clips VOICE_SET=elevenlabs-<voice id in lower case>`
prints how many clips and characters it would generate; add `PAID=1` to spend the
credits and write the set (a full set is a few thousand characters). Then
`CASCADE_TTS=elevenlabs CLIPS_VOICE_SET= make run` plays those clips in the same voice
as the live replies. Before the first paid run, turn off "Improve the models for
everyone" in ElevenLabs (Terms and privacy → Data use).

## Measure latency and cost

Every call writes `data/calls/<call_id>.jsonl`: transcript, usage and latency per turn.

```bash
HOST=127.0.0.1 TURNSTILE_DISABLED=1 CALLS_PER_VISITOR_PER_DAY=0 make run
uv run python -m scripts.voice_bench --calls 5 --max-usd 0.10   # scripted Spanish callers
make costs                                                 # latency by stage and $/min
```

The scripted caller voices patient lines with Kokoro, plays them over WebRTC and times
each answer from the end of its own speech to the first agent audio it receives. It
works with every `VOICE=`, and saves each call as a stereo WAV under
`recordings/bench/<voice>/<call_id>.wav` (git-ignored): the caller on the left, the
agent on the right, on one timeline as the caller heard it, so gaps and overlaps are
audible.

## See the week's diary

The staff console is private: its API listens on `127.0.0.1:7861` only, and public
frontend builds leave the diary page out. With the diary seeded for this week:

```bash
make console                        # in one terminal
cd ../frontend && pnpm dev          # in another; open http://localhost:5173/#/calendar
```

It shows each practitioner's booked appointments, with those the agent created
highlighted. An existing appointment that the agent moved is not highlighted.

## Red-flag matcher

`app/redflags.py` checks every final caller transcript for the four red flags of
contracts §6.2 (trouble breathing, swelling with fever, a blow or accident to the face
or mouth, bleeding that will not stop). It errs towards firing. Its phrase lists are
tuned on `tests/redflags/tuning.yaml` and measured on `tests/redflags/holdout.yaml`, a
set written before the lists and never used to change them:

```bash
uv run python -m scripts.redflag_eval tests/redflags/holdout.yaml
```

| Holdout measurement | Recall (red-flag phrases) | False alarms (ordinary phrases) |
|---|---|---|
| Round 1 | 51/64 (79.7%) | 3/76 (3.9%) |
| Round 2, lists frozen after tuning | 64/64 (100%) | 0/76 (0%) |
| Round 2, after review rounds 1-2 | 64/64 (100%) | 2/76 (2.6%) |
| Round 2, after review round 4 | 64/64 (100%) | 2/76 (2.6%) |

Round 2 used a fresh holdout: the 16 round-1 phrases that showed gaps moved to the
tuning set and 16 new phrases, written without seeing the lists, took their place. The
other 124 phrases were in both rounds, so only 16 phrases are fresh to round 2. The
review fixes came after the round-2 measurement and were driven by reviewers' own
probe phrases, not by the holdout.

**Known limitations.** The matcher prefers firing (decision D2), so some ordinary
replies fire, and a few phrasings still slip through:

- Missed: a past-time phrase earlier in the same clause as a fresh blow whose time
  word only comes at the very end ("el diente que me empastaron hace un mes se me ha
  roto de un golpe en la boca hoy"); a duration given alone in the next turn
  ("...y le sangra." then "Desde las nueve.").
- False alarms: a "no" right before a reassurance ("No, respiro bien."); an age or
  distance read as a temperature ("tengo 38 y la muela inflamada"); food words read
  as a blow ("una galleta"), "acabo de dar un paseo"; a baby tooth "a punto de
  caerse"; "dolor constante" in one turn and light gum bleeding in a later one; a
  blow mentioned early in the call combining with a later toothache even after the
  caller denies hitting the mouth; a "no" right before a stopped-bleeding answer
  ("No, se ha parado.") when bleeding was mentioned; "no me ha cortado nada" about
  anything else ("el dentista no me ha cortado nada") when bleeding was mentioned.

**These lists are a demo default written without clinical review.** A licensed dentist
must validate the red-flag list (triage fields, phrase lists and the `emergency` text)
before any real clinic uses the agent, and the validation must be recorded in this
repository with the reviewer's role and date (contracts §6.2, D13).
