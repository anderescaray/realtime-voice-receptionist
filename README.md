<div align="center">

# Realtime Voice Receptionist

**An AI receptionist that answers a dental clinic's phone, in Spanish.**

It recognises the patient, offers real free slots and books, moves or cancels appointments, all in a live voice call.

<a href="https://github.com/anderescaray/realtime-voice-receptionist/actions/workflows/ci.yml"><img src="docs/badges/ci.svg" alt="CI" height="20"></a>
<img src="docs/badges/status.svg" alt="Status: work in progress" height="20">
<img src="docs/badges/python.svg" alt="Python 3.12" height="20">
<img src="docs/badges/react.svg" alt="React 19" height="20">
<img src="docs/badges/pipecat.svg" alt="Pipecat 1.15" height="20">

[What it does](#what-it-does) · [How it works](#how-it-works) · [Built on a context graph](#built-on-a-context-graph) · [Measured](#measured-not-guessed) · [Quick start](#quick-start)

<br>

<img src="docs/demo.svg" alt="Animated demo: a caller asks for a cleaning, the agent finds the patient, checks the diary, offers Tuesday at 10:30 and books it" width="100%">

</div>

## What it does

- **Books for real.** Finds the patient, offers free slots from the clinic's diary, and books, moves or cancels.
- **Handles urgent pain.** Asks triage questions, looks for the earliest urgent slot, and sends red flags to 112.
- **Answers questions** about prices, hours and location, only from the clinic's own information.
- **Explains itself.** Every call logs its transcript, each tool call and the reason behind the outcome.

## How it works

<img src="docs/readme/architecture.svg" alt="Architecture diagram: caller, voice layer and brain on the model side; tools, session, clinic engine and SQLite on the code side; every call logged for a private console API" width="100%">

A fast voice model holds the conversation. A reasoning model behind it handles clinic requests through tools. Neither can write to the diary directly: **every booking passes checks in code that the model can't skip.**

| Guardrail in code | What it prevents |
|---|---|
| Only slots this call actually looked up can be booked | Invented times |
| Changes are staged, then saved after the caller replies; a "no" blocks the save | Wrong records when someone changes their mind |
| The slot is checked again inside the write transaction | Booking a slot someone else just took |
| One operation key per write, and overlaps refused by the database | Double bookings on retries |
| Red flags are matched on the caller's transcript, as well as by the model | An emergency going unnoticed |

The voice layer is swappable with one variable, `VOICE=`: `gemini` or `openai` (speech to speech), `cascade` (Deepgram → Claude → Kokoro), or `none` for tests. OpenAI is voice only for now; its brain hand-off is next.

## Built on a context graph

I build this with several AI coding agents working in parallel. Their context doesn't live in chat windows that get closed: it lives in **a graph, versioned in this repository** next to the code.

<img src="docs/readme/context-graph.svg" alt="Animated context graph of the project: tasks as nodes, dependencies as edges and notes around each task, replayed in the order they were written" width="100%">

<sub>Real data, not an illustration: generated from the project's board by <a href="docs/readme/build_graph.py"><code>build_graph.py</code></a>. It replays the project note by note.</sub>

**Nodes** are tasks. **Edges** are what each one depends on. Attached to every node is what was learned there: the plan, the decisions, contract changes, measurements and reviews, each signed and dated.

The graph is the agents' shared memory:

1. **Read.** An agent starting a task loads its node, its notes and what it depends on, not the whole history.
2. **Work.** Each agent has its own git worktree. Tasks with unfinished dependencies stay blocked, so parallel work happens in the right order.
3. **Write back.** Findings go on the node they belong to. A change that affects another area is noted there too.
4. **Review.** A fresh agent that didn't write the code reviews it, often a model from another provider. Its verdict stays in the graph.
5. **Decide.** Agents propose and build. Only I approve a task or mark it done.

<img src="docs/readme/kanvas-board.gif" alt="Screen recording of the Kanvas board: selecting a task lights up everything it depends on and unblocks, and opens its description, decisions and reviews" width="100%">

<sub>The same graph in <a href="https://github.com/XMihura/Kanvas">Kanvas</a>, the open-source board I work in. Selecting a task lights up what it depends on and what it unblocks.</sub>

So "why does it work this way?" has an answer months later, for a person or for the next agent. To explore it, clone the repository and run:

```bash
python3 .agents/skills/kanvas/kanvas.py serve
```

## Measured, not guessed

Latency is what the caller hears: from the end of their sentence to the first sound of the answer. Turns where both talk at once are left out of the median, so the overlap rate is always shown beside it.

| Voice only, scripted callers | p50 | p90 | Overlap | Answered / unanswered | Cost per minute |
|---|---:|---:|---:|---:|---:|
| Gemini Live | **1.40&nbsp;s** | 1.53&nbsp;s | 0% | 119 / 1 | $0.048 |
| OpenAI Live | 1.64&nbsp;s | 1.87&nbsp;s | 3% | 114 / 3 | $0.050 |

<sub>Same bench, 23 December 2026. Priced at paid-tier rates.</sub>

**With the brain and tools connected, real browser calls are slower: p50 3.7 s** (24 answered turns, 4% overlap, 2 unanswered). Bookings and moves come out right, but the conversation is not yet natural enough. Bringing that under 2.5 s is the task in progress.

## Where it stands

- **Works today:** booking and moving appointments by voice in the browser, triage and red flags, the clinic engine, the Studio with role cards, the console API, and 30 simulated-caller scenarios with their simulator and checks.
- **In progress:** faster, more natural conversation; limits and abuse protection.
- **Next:** English calls (the brain and the text scenarios already cover it; the voices are set to Spanish), first full evaluation run in CI, call recording, the staff console, public deployment.

## Quick start

You need [uv](https://docs.astral.sh/uv/), plus Deepgram and Anthropic API keys for the default voice.

```bash
cp .env.example .env                # add your API keys
cd backend
make seed ANCHOR=YYYY-MM-DD         # demo clinic; use this week's Monday
make run                            # open http://localhost:7860
```

`make verify` runs the linter and the test suite. More in [`backend/README.md`](backend/README.md).

**Read further:** [the plan](PLAN.md) · [the contracts every agent builds against](contracts.md) · [overlaps and barge-in, investigated](docs/overlap-and-barge-in.md) · [the evaluation scenarios](backend/evals/README.md)

## Stack

Python 3.12 · Pipecat · FastAPI · SQLite · React + Vite · Gemini Live · OpenAI Live · Deepgram · Claude · Kokoro

---

<sub>The demo clinic, its staff and its patients are fictional. Not for real medical use.</sub>
