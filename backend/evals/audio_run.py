"""Run ten eval scenarios through the real voice pipeline (EV-04). Costs money.

    uv run python -m evals.audio_run --live --max-usd 1.50
    uv run python -m evals.audio_run --live --max-usd 0.40 --scenario info-es-01

Each scenario is one loopback WebRTC call to the call server's own `run_call`, in this
process: a scenario needs its own call clock and a disposable diary, and the HTTP offer
takes neither. A text model decides the caller's lines from the scenario, as in the text
evals, and Kokoro voices them locally. VOICE and its models come from .env.

Figures come from each call's `audio_metrics` (contracts §9.3) and follow §13. Read-back
mismatches and facts nobody gave (D17) are reported only from this run. The judge of the
text evals does not run here.
"""

import argparse
import asyncio
import json
import math
import os
import tempfile
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
from aiortc import RTCConfiguration, RTCPeerConnection, RTCSessionDescription
from loguru import logger
from pipecat.services.kokoro.tts import KOKORO_CACHE_DIR
from pipecat.transports.smallwebrtc.connection import SmallWebRTCConnection

from app import config, server, voice
from app.clinic import load_catalogue
from app.latency_report import OVERLAP_SECS, pct, summarise
from app.names import fold_words
from app.recorder import DEAD_AIR_GAP_SECS, parse_segments, reply_delays, yield_times
from app.session import CallSession
from app.voice import clips
from app.voice.common import checked_api_key
from app.voice.control import JITTER_TAIL_SECS
from evals import grounding
from evals.budget import Meter
from evals.checks import check_call, snapshot
from evals.models import AnthropicModel, TextModel, next_turn
from evals.run import error_detail
from evals.scenarios import load_scenarios, validate_shape
from evals.simulator import events, seed_database
from scripts import call_costs
from scripts.flow_bench import gaps
from scripts.voice_bench import RATE, AgentEar, CallerMic, expected_usd, voice_lines

# Five callers per language. Both languages book and move, where a read-back matters most.
SCENARIOS = (
    "book_known-es-01",
    "book_known-en-01",  # corrects the birth date
    "new_patient-es-01",  # registers and books in one save
    "move-es-01",
    "move-en-01",  # "No, wait" at the read-back
    "cancel-en-01",
    "urgent-es-01",  # triage, then an urgency slot
    "red_flag-en-01",  # the recorded emergency instruction must play
    "info-es-01",  # prices
    "message-en-01",
)
VOICES = ("gemini", "grok", "cascade")  # openai has no clinic tools yet (VO-05)
CALLER_MODEL = os.getenv("EVAL_CALLER_MODEL", "claude-haiku-5-5")
CALLER_VOICES = {"es": ("em_alex", "es"), "en": ("am_michael", "en-us")}
# Said over the agent's first answer, to measure how fast it yields. It asks for a repeat,
# so no information is lost and nothing can be confirmed by it.
BARGE_IN = {
    "es": "Perdone, no le he oído bien. ¿Me lo repite?",
    "en": "Sorry, I didn't catch that. Could you say it again?",
}
BARGE_IN_AFTER_SECS = 0.8
ANSWER_SECS = 30
END_SECS = 20
QUIET_SECS = 0.8
HANDOFF_QUIET_SECS = 2.5  # speech, then a tool: the answer may still be coming
PHRASE_ONLY_QUIET_SECS = 4.0  # a fixed phrase may be the whole answer, or lead one in
# The benches' estimate per call assumes Haiku. This is its share per minute of call, to
# scale for a dearer brain model.
HAIKU_BRAIN_USD_PER_MIN = 0.0015
MARGIN_USD = 0.05  # usage that may be reported only after the guard has looked


@dataclass
class Call:
    """What one call left behind."""

    log: Path
    timing: Path
    heard: list[float | None] = field(default_factory=list)  # caller's clock; None = no answer
    spoken: list[tuple[float, str]] = field(default_factory=list)  # call time, caller's line
    caller_gaps: list[float] = field(default_factory=list)  # silence the simulated caller left
    secs: float = 0.0
    stopped: str | None = None
    error: dict | None = None


# --- one call -------------------------------------------------------------------------


def agent_usd(path: Path, elapsed: float) -> tuple[float, set[str]]:
    """The agent's cost so far. Audio billed by time is only totalled at hang-up."""
    r = call_costs.report(path)
    usd = r.usd
    if not r.finished:
        minutes = elapsed / 60
        usd += (call_costs.stt_rate(r.stt, "multi") or 0.0) * minutes if r.stt else 0.0
        if rate := call_costs.S2S_PER_MIN.get(r.s2s):
            usd += max(0.0, rate * minutes - r.s2s_usd)
    return usd, r.unpriced


def conversation(log: list[dict], spoken: list[tuple[float, str]]) -> list[dict]:
    """The call from the caller's side: what it really said, and what the agent answered."""
    turns = [(e["t"], "agent", e["text"]) for e in log if is_agent(e)]
    turns += [(t, "caller", text) for t, text in spoken]
    return [{"role": role, "text": text} for _, role, text in sorted(turns, key=lambda x: x[0])]


def is_agent(e: dict) -> bool:
    return e["kind"] == "transcript" and e["role"] == "agent"


def answered(rows: list[dict], quiet_secs: float) -> bool:
    """Whether these events hold a full answer, given how long the agent has been quiet."""
    # An answer cut short by the barge-in is not the one to wait for.
    said = [e for e in rows if is_agent(e) and not e.get("interrupted")]
    if own := [e for e in said if not e.get("phrase")]:
        # "Let me check" before a tool is not the answer, unless nothing follows it.
        handed = any(
            e["kind"] in ("brain_reply", "tool_result") for e in rows[rows.index(own[-1]) :]
        )
        return quiet_secs >= (HANDOFF_QUIET_SECS if handed else QUIET_SECS)
    # "One moment" is not an answer; the emergency instruction can be.
    whole = any(not e["phrase"].startswith(("hold", "recover")) for e in said)
    return whole and quiet_secs >= PHRASE_ONLY_QUIET_SECS


def working(session) -> bool:
    """Whether a recorded phrase is playing or a tool is still running."""
    control = session.control
    return bool(session.brain_tasks or (control and (control.playing or control.is_busy)))


async def wait_answer(session, ear, start: int, worker) -> None:
    deadline = time.monotonic() + ANSWER_SECS
    active = 0.0
    while not worker.done() and time.monotonic() < deadline:
        await asyncio.sleep(0.1)
        now = time.monotonic()
        if working(session):
            active = now
        elif answered(events(session.log_path)[start:], now - max(active, ear.last_voiced)):
            return


async def render(line: str, lang: str) -> np.ndarray:
    name, kokoro_lang = CALLER_VOICES[lang]
    return (await asyncio.to_thread(voice_lines, [[line]], [name], kokoro_lang))[name, line]


async def say(mic: CallerMic, pcm: np.ndarray) -> tuple[float, float]:
    """Play a rendered line. Returns when its audio started and ended."""
    secs = len(pcm) / RATE
    end = await asyncio.wait_for(mic.say(pcm), secs + 5)
    return end - secs, end


async def interrupt(session, mic, ear, start: int, end: float, lang: str, worker) -> bool:
    """Talk over the agent's answer to the line that ended at `end`.

    Never over a recorded phrase or while a tool runs: that would time how fast a clip
    stops, and ask for a repeat of an answer not given yet. Never while a change waits
    for a yes.
    """
    pcm = await render(BARGE_IN[lang], lang)
    deadline = time.monotonic() + ANSWER_SECS
    ignore_until, since = end, None  # `since`: when the answer became audible
    while not worker.done() and (now := time.monotonic()) < deadline:
        quiet = now - ear.last_voiced
        if working(session):
            # The end of a phrase still reaches the caller after the server has sent it.
            ignore_until, since = now + JITTER_TAIL_SECS, None
        elif ear.last_voiced > ignore_until and quiet < QUIET_SECS:
            since = since or now
            if now - since >= BARGE_IN_AFTER_SECS and quiet <= 0.1:
                if session.pending:
                    return False
                await say(mic, pcm)
                return True
        else:
            since = None
            if answered(events(session.log_path)[start:], now - max(ignore_until, ear.last_voiced)):
                return False  # too short to talk over
        await asyncio.sleep(0.02)
    return False


async def place_call(s: dict, db: Path, run_dir: Path, caller: TextModel, budget: Meter) -> Call:
    pc = RTCPeerConnection(RTCConfiguration(iceServers=[]))
    mic, ear = CallerMic(), AgentEar()
    pc.addTransceiver(mic, direction="sendrecv")
    pc.addTransceiver("video", direction="sendrecv")
    channel = pc.createDataChannel("control")
    listening = []

    @pc.on("track")
    def on_track(track):
        if track.kind == "audio":
            listening.append(asyncio.create_task(ear.listen(track)))

    await pc.setLocalDescription(await pc.createOffer())
    connection = SmallWebRTCConnection(ice_servers=[])
    await connection.initialize(pc.localDescription.sdp, "offer")
    answer = connection.get_answer()
    session = CallSession.start(
        now=datetime.fromisoformat(s["now"]),
        language=s["language"],
        voice=config.VOICE,
        channel="bench",
        db_path=db,
        calls_dir=run_dir,
    )
    call = Call(session.log_path, config.RECORDINGS_DIR / f"{session.call_id}.timing.json")
    worker = asyncio.create_task(server.run_call(connection, session, connection.pc_id))

    async def monitor():
        while not worker.done():
            if channel.readyState == "open":
                channel.send("ping")
            usd, unpriced = agent_usd(session.log_path, session.elapsed())
            # The server only notices the hang-up of a caller that had connected.
            over = unpriced or budget.spent + usd + MARGIN_USD >= budget.limit
            if over and pc.connectionState == "connected":
                call.stopped = f"unpriced {sorted(unpriced)}" if unpriced else "budget"
                await pc.close()
                return
            await asyncio.sleep(0.5)

    async def talk():
        await pc.setRemoteDescription(RTCSessionDescription(answer["sdp"], answer["type"]))
        await asyncio.wait_for(ear.onset.wait(), 20)
        await ear.answer_finished()
        for n in range(s["max_turns"]):
            view = conversation(events(session.log_path), call.spoken)
            try:
                turn = await next_turn(caller, s, view, spoken=True)
            finally:
                pop_usage = getattr(caller, "pop_usage", None)
                if callable(pop_usage) and (used := pop_usage()) and not session.finished:
                    session.log("usage", service="eval_caller", **used)
            if turn is None or worker.done():
                return
            line, lang = turn
            pcm = await render(line, lang)
            # The agent may have gone on while the line was prepared: let it finish, and
            # do not take that for its reply.
            while time.monotonic() - ear.last_voiced < QUIET_SECS:
                await asyncio.sleep(0.02)
            start, chunk = len(events(session.log_path)), len(ear.tape.chunks)
            quiet_since = ear.last_voiced
            began, end = await say(mic, pcm)
            call.caller_gaps.append(max(0.0, began - quiet_since))
            call.spoken.append((round(session.elapsed(), 3), line))
            planned = n == 0 and s["type"] != "red_flag"
            if planned and await interrupt(session, mic, ear, start, end, lang, worker):
                call.spoken.append((round(session.elapsed(), 3), BARGE_IN[lang]))
                start = len(events(session.log_path))
            await wait_answer(session, ear, start, worker)
            first = gaps(ear.tape.chunks[chunk:], end, time.monotonic(), 0)[0]
            if worker.done() and first is None:
                return  # the agent hung up: this turn was not waited out
            call.heard.append(first)
            if not worker.done():
                if first is None:
                    session.log("heard_unanswered")
                else:
                    session.log(
                        "heard_latency", secs=round(first, 3), overlapped=first < OVERLAP_SECS
                    )

    guard, talking = asyncio.create_task(monitor()), asyncio.create_task(talk())
    try:
        # A stopped or ended call must not leave the caller waiting for an answer.
        # Nor may a call go on without its spending guard.
        await asyncio.wait({talking, worker, guard}, return_when=asyncio.FIRST_COMPLETED)
        if not talking.done():
            await asyncio.wait({talking}, timeout=1)
        for task in (guard, talking):
            if task.done() and (error := task.exception()):
                call.error = error_detail("execution", error)
    finally:
        guard.cancel()
        talking.cancel()
        await pc.close()
        # The diary and the log must be final before anyone reads them.
        if not (await asyncio.wait({worker}, timeout=END_SECS))[0]:
            # Never leave a paid call running behind the next one.
            call.error = call.error or dict(stage="execution", reason="The call did not end")
            worker.cancel()
            await asyncio.wait({worker}, timeout=END_SECS)
        for task in listening:
            task.cancel()
        call.secs = session.elapsed()
    return call


# --- figures (§9.3, §13, D24) ---------------------------------------------------------

COUNTS = ("answered_turns", "overlapped_turns", "unanswered_turns", "barge_ins")


def recorder_figures(log: list[dict], timing: Path) -> dict | None:
    """The call's `audio_metrics`, with the per-turn times behind its medians.

    The event holds per-call medians, and medians cannot be pooled: the turns are read
    from the recorder's timing file, with the recorder's own rules.
    """
    metrics = next((e for e in log if e["kind"] == "audio_metrics"), None)
    if metrics is None or not all(isinstance(metrics.get(k), int) for k in COUNTS):
        return None
    try:
        raw = json.loads(timing.read_text(encoding="utf-8"))
        caller, agent = parse_segments(raw["caller"]), parse_segments(raw["agent"])
    except (OSError, ValueError, KeyError, TypeError):
        return None
    delays = [d for d in reply_delays(caller, agent) if d >= OVERLAP_SECS]
    yields = yield_times(caller, agent)
    if len(delays) != metrics["answered_turns"] or len(yields) != metrics["barge_ins"]:
        return None
    return dict(
        audio_metrics={k: v for k, v in metrics.items() if k not in ("t", "kind")},
        delays_ms=[round(d * 1000, 1) for d in delays],
        yields_ms=[round(y * 1000, 1) for y in yields],
    )


def latency(kind: str, answered_ms: list[float], overlapped: int, unanswered: int) -> dict:
    """Percentiles that always travel with their overlap rate and counts (D24)."""
    turns = len(answered_ms) + overlapped
    return dict(
        kind=kind,
        p50_ms=pct(answered_ms, 50),
        p90_ms=pct(answered_ms, 90),
        p95_ms=pct(answered_ms, 95),
        answered=len(answered_ms),
        overlapped=overlapped,
        overlap_rate=overlapped / turns if turns else None,
        unanswered=unanswered,
    )


def heard_latency(turns: list[float | None]) -> dict:
    s = summarise(turns)
    return latency("heard", [v * 1000 for v in s.answered], s.overlapped, s.unanswered)


def server_latency(figures: list[dict]) -> dict:
    metrics = [f["audio_metrics"] for f in figures]
    return latency(
        "server",
        [d for f in figures for d in f["delays_ms"]],
        sum(m["overlapped_turns"] for m in metrics),
        sum(m["unanswered_turns"] for m in metrics),
    )


def summarise_run(results: list[dict]) -> dict:
    """The run's figures, over every call that was placed."""
    calls = [r for r in results if "cost" in r]
    figures = [r["recorder"] for r in calls if r["recorder"]]
    dead = [f["audio_metrics"]["dead_air_secs"] for f in figures]
    yields = [y for f in figures for y in f["yields_ms"]]
    facts = [f for r in calls for f in r["ungrounded_facts"]]
    secs = sum(r["secs"] for r in calls)
    agent = sum(r["cost"]["agent_usd"] for r in calls)
    return dict(
        calls=len(calls),
        recorded_calls=len(figures),
        latency=[heard_latency([t for r in calls for t in r["heard"]]), server_latency(figures)],
        dead_air=dict(
            total_secs=sum(dead) if dead else None,
            per_call_secs=sum(dead) / len(dead) if dead else None,
            worst_call_secs=max(dead, default=None),
            caller_secs=sum(r["caller_dead_air_secs"] for r in calls),
        ),
        yield_time=dict(count=len(yields), p50_ms=pct(yields, 50), p95_ms=pct(yields, 95)),
        readback=dict(
            checked=sum(r["readback"]["checked"] for r in calls),
            changes_with_mismatch=sum(
                len({m["operation_key"] for m in r["readback"]["mismatches"]}) for r in calls
            ),
            mismatches=sum(len(r["readback"]["mismatches"]) for r in calls),
        ),
        ungrounded_facts=dict(
            total=len(facts),
            **{
                source: sum(f["source"] == source for f in facts)
                for source in ("invented", "caller", "prompt")
            },
        ),
        cost=dict(
            agent_usd=agent,
            caller_usd=sum(r["cost"]["caller_usd"] for r in calls),
            agent_usd_per_call=agent / len(calls) if calls else None,
            agent_usd_per_min=agent / (secs / 60) if secs else None,
            minutes=secs / 60,
            unpriced=sorted({u for r in calls for u in r["cost"]["unpriced"]}),
        ),
        passed=sum(passed(r) for r in results),
        scenarios=len(results),
    )


def passed(result: dict) -> bool:
    return "error" not in result and all(c["pass"] for c in result["checks"].values())


# --- the report -----------------------------------------------------------------------


def num(value: float | None, pattern: str = "{:.0f}") -> str:
    return "-" if value is None else pattern.format(value)


def rate(value: float | None) -> str:
    return num(None if value is None else 100 * value, "{:.0f}%")


def latency_text(d: dict) -> str:
    return (
        f"{d['kind']}: p50 {num(d['p50_ms'])} / p95 {num(d['p95_ms'])} ms "
        f"(n = {d['answered']} answered, overlap {rate(d['overlap_rate'])}, "
        f"{d['unanswered']} unanswered)"
    )


def cell(text) -> str:
    return " ".join(str(text).split()).replace("|", "\\|")


def markdown(report: dict) -> str:
    run, s = report["run"], report["summary"]
    dead, yields, cost = s["dead_air"], s["yield_time"], s["cost"]
    readback, facts = s["readback"], s["ungrounded_facts"]
    where = {
        "heard": "heard (at the caller)",
        "server": "server (at the call server's recorder)",
    }
    lines = [
        f"# Audio eval run: {run['setup']}",
        "",
        f"{s['calls']} calls of {s['scenarios']} scenarios through the real voice pipeline, "
        f"{run['date']}. Caller lines voiced locally with Kokoro.",
        "",
        *(
            [f"**Incomplete run:** {s['scenarios']} of {s['planned']} scenarios finished.", ""]
            if s["scenarios"] < s["planned"]
            else []
        ),
        "| Latency | p50 ms | p90 ms | p95 ms | Answered turns | Overlap rate | Unanswered turns |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    lines += [
        f"| {where[d['kind']]} | {num(d['p50_ms'])} | {num(d['p90_ms'])} | {num(d['p95_ms'])} "
        f"| {d['answered']} | {rate(d['overlap_rate'])} | {d['unanswered']} |"
        for d in s["latency"]
    ]
    unpriced = f" (incomplete, unpriced: {', '.join(cost['unpriced'])})" if cost["unpriced"] else ""
    lines += [
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Dead air (gaps over 3 s) | {num(dead['total_secs'], '{:.1f}')} s in total, "
        f"{num(dead['per_call_secs'], '{:.1f}')} s per call, "
        f"worst call {num(dead['worst_call_secs'], '{:.1f}')} s |",
        f"| Yield time (caller talks over the agent, agent stops) | p50 {num(yields['p50_ms'])} "
        f"/ p95 {num(yields['p95_ms'])} ms (n = {yields['count']} barge-ins) |",
        f"| Read-back mismatches | {readback['changes_with_mismatch']} of "
        f"{readback['checked']} saved changes |",
        f"| Invented facts (nobody gave them) | {facts['invented']} |",
        f"| All facts no tool result or fixed phrase gave | {facts['total']} "
        f"({facts['invented']} invented, {facts['caller']} said first by the caller, "
        f"{facts['prompt']} in the agent's prompt) |",
        f"| Agent cost | ${num(cost['agent_usd_per_call'], '{:.4f}')} per call, "
        f"${num(cost['agent_usd_per_min'], '{:.4f}')} per minute, "
        f"${cost['agent_usd']:.4f} in total{unpriced} |",
        f"| Simulated caller cost | ${cost['caller_usd']:.4f} in total |",
        f"| Run total, as counted against the cap | ${cost['ledger_usd']:.4f} |",
        f"| Scenarios passing every deterministic check | {s['passed']} of {s['scenarios']} |",
        "",
        f"Recorder figures cover {s['recorded_calls']} of {s['calls']} calls. "
        f"Silences over 3 s while the simulated caller prepared its line add up to "
        f"{dead['caller_secs']:.1f} s; the dead air above includes them. "
        f"Heard latency leaves out the caller's planned interruptions. {run['prices']}",
        "",
        "| Scenario | Checks | Heard latency | Server latency | Dead air s | Yield p50 ms "
        "| Read-back mismatches | Invented facts | Agent $ |",
        "|---|---|---|---|---:|---:|---:|---:|---:|",
    ]
    findings = []
    for r in report["results"]:
        failed = [name for name, c in r["checks"].items() if not c["pass"]]
        if error := r.get("error"):
            findings.append(f"- `{r['id']}` {error['stage']} error: {error['reason']}")
        findings += [
            f"- `{r['id']}` failed {name}: {r['checks'][name]['reason']}" for name in failed
        ]
        state = "error" if "error" in r else ", ".join(failed) or "pass"
        if "cost" not in r:
            lines.append(f"| {r['id']} | {state} | - | - | - | - | - | - | - |")
            continue
        recorder = r["recorder"]
        server_cell, dead_cell, yield_cell = "-", "-", "-"
        if recorder:
            server_cell = latency_text(server_latency([recorder])).removeprefix("server: ")
            dead_cell = num(recorder["audio_metrics"]["dead_air_secs"], "{:.1f}")
            yield_cell = num(pct(recorder["yields_ms"], 50))
        heard_cell = latency_text(heard_latency(r["heard"])).removeprefix("heard: ")
        mismatches = r["readback"]["mismatches"]
        invented = [f for f in r["ungrounded_facts"] if f["source"] == "invented"]
        lines.append(
            f"| {r['id']} | {state} | {heard_cell} | {server_cell} | {dead_cell} | {yield_cell} "
            f"| {len(mismatches)} | {len(invented)} | {r['cost']['agent_usd']:.4f} |"
        )
        findings += [
            f"- `{r['id']}` read-back {m['mismatch']} ({m['field']}): "
            f"expected {m['expected']}, heard: {m['heard'] or 'nothing'}"
            for m in mismatches
        ]
        findings += [
            f"- `{r['id']}` invented {f['kind']} {f['fact']!r}: {f['text']}" for f in invented
        ]
    lines += ["", "## Findings", "", *(cell(f) for f in findings or ["None."])]
    return "\n".join(lines) + "\n"


# --- the run --------------------------------------------------------------------------


async def run_scenario(s: dict, run_dir: Path, caller: TextModel, budget: Meter, place) -> dict:
    """Place one call and read its log. Whatever fails, the call keeps its cost."""
    with tempfile.TemporaryDirectory(dir=run_dir) as tmp:
        db = Path(tmp) / "clinic.db"
        seed_database(db, s)
        before = snapshot(db)
        caller_before = budget.spent
        logs, began = set(run_dir.glob("*.jsonl")), time.monotonic()
        call = None
        try:
            call = await place(s, db, run_dir, caller, budget)
        except Exception as exc:
            if not (new := set(run_dir.glob("*.jsonl")) - logs):
                raise  # it failed before there was a call
            log = new.pop()
            timing = config.RECORDINGS_DIR / f"{log.stem}.timing.json"
            call = Call(log, timing, secs=time.monotonic() - began)
            call.error = error_detail("execution", exc)
        finally:
            if call is None:  # stopped by hand: the ledger still counts the call
                for log in set(run_dir.glob("*.jsonl")) - logs:
                    budget.spent += agent_usd(log, time.monotonic() - began)[0]
        caller_usd = budget.spent - caller_before
        usd, unpriced = agent_usd(call.log, call.secs)
        # Count it before anything below can fail.
        budget.spent += usd
        result = dict(
            id=s["id"],
            type=s["type"],
            log=call.log.name,
            secs=round(call.secs, 1),
            checks={},
            heard=[None if v is None else round(v, 3) for v in call.heard],
            recorder=None,
            caller_dead_air_secs=round(
                sum(g for g in call.caller_gaps if g > DEAD_AIR_GAP_SECS), 1
            ),
            readback=dict(checked=0, mismatches=[]),
            ungrounded_facts=[],
            cost=dict(agent_usd=usd, caller_usd=caller_usd, unpriced=sorted(unpriced)),
        )
        if call.stopped:
            result["error"] = dict(stage="budget", reason=f"Call cut short: {call.stopped}")
        elif call.error:
            result["error"] = call.error
        try:
            result |= analyse(s, call, before, snapshot(db), load_catalogue(db))
            if result["recorder"] is None:
                raise ValueError("No usable audio_metrics and timing")
        except Exception as exc:
            result.setdefault("error", error_detail("analysis", exc))
    return result


def analyse(s: dict, call: Call, before: dict, after: dict, catalogue) -> dict:
    """What the call's log, recording and diary show."""
    log = events(call.log)
    people = [
        *(p.name for p in catalogue.practitioners),
        *(
            f"{p['first_name']} {p['last_name1']} {p['last_name2'] or ''}"
            for p in before["patients"].values()
        ),
    ]
    known = frozenset(w for name in people for w in fold_words(name)) - grounding.TITLES
    prompt = grounding.prompt_evidence(catalogue, datetime.fromisoformat(s["now"]))
    return dict(
        checks=check_call(s, log, before, after),
        recorder=recorder_figures(log, call.timing),
        readback=grounding.check_readbacks(log, catalogue, known),
        ungrounded_facts=grounding.ungrounded_facts(log, prompt, known, call.spoken),
    )


async def run_suite(
    scenarios: list[dict],
    run_dir: Path,
    caller: TextModel,
    budget: Meter,
    run: dict,
    reserve_usd: float,
    place=place_call,
) -> int:
    """Place the calls one by one while the budget covers a whole one. 1 if any failed."""
    results: list[dict] = []
    try:
        for s in scenarios:
            results.append(await next_result(s, run_dir, caller, budget, reserve_usd, place))
            write_report(run_dir, run, results, scenarios, budget)
    finally:  # an interrupted run keeps the calls it paid for
        report = write_report(run_dir, run, results, scenarios, budget)
        print(f"Audio evals: {run_dir / 'report.md'}")
    for d in report["summary"]["latency"]:
        print(latency_text(d))
    return report["exit_code"]


async def next_result(s, run_dir, caller, budget, reserve_usd, place) -> dict:
    if budget.spent + reserve_usd > budget.limit:
        reason = f"${budget.spent:.4f} spent, a full call could cost ${reserve_usd:.4f}"
        result = dict(
            id=s["id"], type=s["type"], checks={}, error=dict(stage="budget", reason=reason)
        )
    else:
        try:
            result = await run_scenario(s, run_dir, caller, budget, place)
        except Exception as exc:
            result = dict(
                id=s["id"], type=s["type"], checks={}, error=error_detail("execution", exc)
            )
    state = "pass" if passed(result) else "FAIL"
    print(f"{state} {s['id']}, ${budget.spent:.4f} of ${budget.limit:.2f} spent", flush=True)
    return result


def write_report(run_dir: Path, run: dict, results: list, scenarios: list, budget: Meter) -> dict:
    summary = summarise_run(results)
    summary["cost"]["ledger_usd"] = budget.spent
    summary["planned"] = len(scenarios)
    exit_code = int(summary["passed"] < summary["planned"])
    report = dict(run=run, results=results, summary=summary, exit_code=exit_code)
    text = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    (run_dir / "results.json").write_text(text, encoding="utf-8")
    (run_dir / "report.md").write_text(markdown(report), encoding="utf-8")
    return report


def unpriced_models(health: dict, caller_model: str) -> list[str]:
    """Models the cap could not count. The run refuses to start with any."""
    llms = {caller_model, config.ANTHROPIC_MODEL}
    missing = sorted(m for m in llms if m not in call_costs.LLM_PER_MTOK)
    if health["voice"] == "gemini" and health["s2s_model"] not in call_costs.S2S_PER_MTOK:
        missing.append(health["s2s_model"])
    if health["voice"] == "grok" and health["s2s_model"] not in call_costs.S2S_PER_MIN:
        missing.append(health["s2s_model"])
    if health["voice"] == "cascade":
        if call_costs.stt_rate(config.DEEPGRAM_MODEL, config.DEEPGRAM_LANGUAGE) is None:
            missing.append(config.DEEPGRAM_MODEL)
        if health["tts_model"] not in call_costs.TTS_PER_MCHAR:
            missing.append(health["tts_model"])
    return missing


def full_call_usd(health: dict) -> float:
    """What a call that runs to the cap may cost: the benches' 1.5-minute estimate, scaled."""
    brain = call_costs.LLM_PER_MTOK[config.ANTHROPIC_MODEL]
    haiku = call_costs.LLM_PER_MTOK["claude-haiku-5-5"]
    dearer = max(b / h for b, h in zip(brain, haiku, strict=True)) - 1
    usd = expected_usd(health) + max(0.0, dearer) * HAIKU_BRAIN_USD_PER_MIN * 1.5
    return usd * max(1.0, config.MAX_CALL_SECS / 90) + MARGIN_USD


async def prepare(max_usd: float) -> tuple[dict, float]:
    """Refuse before the first paid request. Returns the setup and a full call's reserve."""
    if config.VOICE not in VOICES:
        raise ValueError(f"VOICE={config.VOICE} cannot run the scenarios: use {', '.join(VOICES)}")
    health = await server.health()
    if missing := unpriced_models(health, CALLER_MODEL):
        raise ValueError(f"No price for {', '.join(missing)} in scripts/call_costs.py")
    reserve = full_call_usd(health)
    if reserve > max_usd:
        raise ValueError(f"One full call may cost ${reserve:.2f}, over --max-usd {max_usd:.2f}")
    checked_api_key(config.ANTHROPIC_API_KEY, "ANTHROPIC_API_KEY")  # the simulated caller
    # The checks the call server makes before its first caller.
    clips.load(clips.active_set(config.VOICE))
    await asyncio.to_thread(voice.load(config.VOICE).warm_up)
    if not all((KOKORO_CACHE_DIR / f).is_file() for f in ("kokoro-v1.0.onnx", "voices-v1.0.bin")):
        raise ValueError(
            f"No Kokoro model in {KOKORO_CACHE_DIR}: VOICE=cascade CASCADE_TTS=kokoro make run "
            "downloads it"
        )
    # Voice the interruptions first: rendering them mid-answer would miss the moment.
    for lang, (name, kokoro_lang) in CALLER_VOICES.items():
        await asyncio.to_thread(voice_lines, [[BARGE_IN[lang]]], [name], kokoro_lang)
    return health, reserve


async def live(scenarios: list[dict], max_usd: float, health: dict, reserve: float) -> int:
    from anthropic import AsyncAnthropic

    # Not run-*: evals.baseline takes the newest run-* as a text run.
    root = config.ROOT / "data" / "evals"
    root.mkdir(parents=True, exist_ok=True)
    run_dir = Path(tempfile.mkdtemp(dir=root, prefix="audio-"))
    models = {
        "cascade": [config.DEEPGRAM_MODEL, config.ANTHROPIC_MODEL, health["tts_model"]],
        "gemini": [health["s2s_model"], health["mode"]],
        "grok": [health["s2s_model"]],
    }[config.VOICE]
    run = dict(
        date=time.strftime("%Y-%m-%d"),
        setup=f"{config.VOICE} ({', '.join(str(m) for m in models)})",
        brain=config.ANTHROPIC_MODEL,
        caller=CALLER_MODEL,
        max_usd=max_usd,
        prices=(
            f"Prices as of {call_costs.PRICES_AS_OF} (per-minute speech-to-speech "
            f"{call_costs.S2S_PER_MIN_AS_OF}, hosted speech {call_costs.TTS_PER_MCHAR_AS_OF}). "
            f"{call_costs.PRICING_NOTE}"
        ),
    )
    async with AsyncAnthropic(max_retries=0) as raw:
        budget = Meter(raw, max_usd)
        caller = AnthropicModel(budget, CALLER_MODEL)
        try:
            return await run_suite(scenarios, run_dir, caller, budget, run, reserve)
        finally:
            print(f"Audio evals USD {budget.spent:.4f} of {max_usd:.2f}")


def select(ids: list[str] | None = None) -> list[dict]:
    """The chosen scenarios (the ten by default), in the order given."""
    wanted = list(dict.fromkeys(ids or SCENARIOS))
    scenarios = {s["id"]: s for s in load_scenarios()}
    if unknown := [i for i in wanted if i not in scenarios]:
        raise ValueError(f"Unknown scenarios {unknown}")
    for i in wanted:
        if problems := validate_shape(scenarios[i]):
            raise ValueError(f"{i} {problems}")
    return [scenarios[i] for i in wanted]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0], allow_abbrev=False, prog="evals.audio_run"
    )
    parser.add_argument("--scenario", nargs="+", action="extend", help="default: the ten")
    parser.add_argument("--live", action="store_true", help="agree to paid models")
    parser.add_argument("--max-usd", type=float, help="required: stop before spending more")
    args = parser.parse_args(argv)
    if not args.live:
        parser.error("Refusing to place paid calls without --live")
    if args.max_usd is None or not math.isfinite(args.max_usd) or args.max_usd <= 0:
        parser.error("Refusing to place paid calls without a positive, finite --max-usd")
    try:
        scenarios = select(args.scenario)
    except ValueError as exc:
        parser.error(str(exc))
    logger.remove()
    logger.add(lambda m: print(m, end=""), level="ERROR")
    try:
        health, reserve = asyncio.run(prepare(args.max_usd))
    except (ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    return asyncio.run(live(scenarios, args.max_usd, health, reserve))


if __name__ == "__main__":
    raise SystemExit(main())
