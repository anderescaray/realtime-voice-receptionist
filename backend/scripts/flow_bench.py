"""Spanish booking calls over loopback WebRTC against disposable seeded diaries."""

import argparse
import asyncio
import json
import math
import tempfile
import time
from datetime import date, datetime
from pathlib import Path

import numpy as np
from aiortc import RTCConfiguration, RTCPeerConnection, RTCSessionDescription
from loguru import logger
from pipecat.transports.smallwebrtc.connection import SmallWebRTCConnection

from app import config, server
from app.latency_report import OVERLAP_SECS, summarise
from app.negatives import normalise_words
from app.session import CallSession
from engine.slots import MADRID
from evals import checks
from scripts import call_costs
from scripts.voice_bench import VOICED, AgentEar, CallerMic, save_stereo, voice_lines
from seed.build import DEFAULT_ANCHOR, DEFAULT_SEED, build_db

ROOT = config.ROOT / "data" / "flow"
# The caller can give several details at once, but only accepts after the
# correction and the change of time. These are synthetic patients.
LINES = {
    "hola": "Hola.",
    "audio": "Perdone, ¿me escucha bien? Estoy llamando desde casa.",
    "book": "Hola, me duele una muela y quiero cita para la semana que viene.",
    "clear": "No, nada de eso. Solo me duele la muela.",
    "day": "¿Podría ser el miércoles treinta por la mañana?",
    "patient": "La primera, a las ocho. Soy nueva, me llamo Laura Prado Ruiz.",
    "repeat": (
        "Soy Laura Prado Ruiz, paciente nueva. Nací el veintinueve de agosto "
        "de dos mil cuatro. Quiero darme de alta."
    ),
    "dob": "Nací el veintinueve de agosto de dos mil cuatro.",
    "phone": "Mi teléfono es más cuatro cuatro, dos cero, "
    "siete nueve cuatro seis, cero nueve cero uno.",
    "correct": "Espera, he dicho mal el apellido. Es Pardo Ruiz, no Prado Ruiz.",
    "later": "Pensándolo mejor, ¿puede ser ese miércoles por la tarde, a las cinco?",
    "accept": "Las cinco me van bien. ¿Me la prepara para esa hora?",
    "move": "Quería cambiar mi extracción del martes veinticuatro "
    "a la semana siguiente por la mañana.",
    "preference": "La semana del lunes treinta, por la mañana, con quien tenga hueco.",
    "move_id": "Soy Víctor Flores Ortega y nací el nueve de diciembre "
    "de mil novecientos setenta y uno.",
    "offer": "Me viene bien la primera hora que me ha dicho.",
    "cancel": "Tengo varias citas y quiero cancelar solo el empaste del nueve de diciembre.",
    "cancel_id": "Antonio Cano Ramírez, del diecinueve de septiembre "
    "de mil novecientos sesenta y cinco.",
    "which": "Solo el empaste del nueve de diciembre, a las dos y cuarenta y cinco de la tarde.",
    "yes": "Sí, por favor, confirmo.",
    "bye": "Nada más, muchas gracias. Hasta luego.",
}
DATES = {"book": "2026-12-23", "move": "2026-11-16", "cancel": "2026-11-24", "audio": "2026-12-23"}


def next_line(case, said, reply, staged, saved):
    if case == "audio" and said:
        return None
    if not said:
        return case
    if saved:
        return None if "bye" in said or "hasta luego" in reply.lower() else "bye"
    if case != "book":
        if staged:
            return "yes"
        if (
            case == "move"
            and len(said) > 1
            and "preference" not in said
            and (
                "prefiere" in reply.lower()
                or {"veintitres", "23", "25", "26", "27"}.intersection(normalise_words(reply))
            )
        ):
            return "preference"
        return case + "_id" if len(said) == 1 else ("offer" if case == "move" else "which")
    words = set(normalise_words(reply))
    if words.intersection(
        {
            "hinchazon",
            "fiebre",
            "respirar",
            "golpe",
            "sangrado",
            "trauma",
            "hemorragia",
            "sangra",
            "sangre",
        }
    ):
        return "clear"
    if "day" not in said:
        return "day"
    if staged:
        if "correct" not in said:
            return "correct"
        if "later" not in said:
            return "later"
        return "yes"
    if "patient" not in said:
        return "patient"
    question = set(normalise_words(reply.rsplit("¿", 1)[-1]))
    if "dob" in said and question.intersection({"nombre", "apellidos", "apellido", "nacimiento"}):
        return "correct" if "correct" in said else "repeat"
    if "dob" not in said or question.intersection({"nacimiento", "nacio"}):
        return "dob"
    if "phone" not in said or question.intersection({"telefono", "movil"}):
        return "phone"
    return "accept" if "later" in said else "offer"


def events(session):
    return [json.loads(line) for line in session.log_path.read_text().splitlines()]


def gaps(chunks, end, stop, hold_seconds):
    """Measure gaps from the caller's received PCM, including silence after a hold."""
    voiced = [t for t, pcm in chunks if np.sqrt(np.mean(pcm.astype(float) ** 2)) > VOICED]
    first = voiced[0] if voiced else None
    content = None
    if first is not None:
        content = next((t for t in voiced if t >= first + hold_seconds), None)
    timeline = [end, *(t for t in voiced if t > end)]
    if content is None:
        timeline.append(stop)
    longest = max((b - a for a, b in zip(timeline, timeline[1:], strict=False)), default=0)
    return (
        None if first is None else first - end,
        None if content is None else content - end,
        longest,
    )


async def wait_reply(session, ear, start, worker):
    """Wait for a substantive transcript and quiet playout, even across a progress clip."""
    deadline = time.monotonic() + 30
    while not worker.done() and time.monotonic() < deadline:
        await asyncio.sleep(0.1)
        if time.monotonic() - ear.last_voiced < 0.8:
            continue
        rows = events(session)[start:]
        replies = [e["text"] for e in rows if e.get("role") == "agent" and not e.get("phrase")]
        if replies:
            return replies[-1]
    return ""


def errors_for(case, log, before, after):
    """Check the persisted result, including corrected details, before deleting the DB."""
    if sum(e["kind"] == "outcome" for e in log) != 1:
        yield "Expected exactly one outcome"
    for test in (checks.confirmed, checks.offered, checks.discarded):
        verdict = test(log)
        if not verdict["pass"]:
            yield verdict["reason"]
    for row in log:
        if row["kind"] in {"brain_error", "voice_error", "readback_mismatch"}:
            yield row["kind"]
    if case == "audio":
        phrases = [e["phrase"] for e in log if e["kind"] == "phrase_played"]
        if phrases.count("greeting") != 1:
            yield "Missing or repeated opening"
        if config.MAX_CALL_SECS <= 60 and phrases[-2:] != ["cap_warning", "cap_close"]:
            yield "Missing warning or closing"
        return
    changes = {
        "book": [
            dict(action="register"),
            dict(
                action="book",
                patient="new",
                treatment="urgency",
                after="2026-12-30",
                before="2026-12-31",
            ),
        ],
        "move": [
            dict(
                action="move",
                appointment="a_00000648",
                treatment="extraction",
                after="2026-11-30",
                before="2026-12-05",
                part_of_day="morning",
            )
        ],
        "cancel": [dict(action="cancel", appointment="a_00000852")],
    }
    scenario = {
        "facts": dict(name="Laura Pardo Ruiz", dob="2004-08-29", phone="+442079460901"),
        "expect": dict(changes=changes[case], no_action_reason=None),
    }
    verdict = checks.database(scenario, log, before, after)
    if not verdict["pass"]:
        yield verdict["reason"]
    if case == "book":
        new = after["appointments"].keys() - before["appointments"].keys()
        if (
            len(new) != 1
            or datetime.fromisoformat(after["appointments"][next(iter(new))]["start_utc"])
            .astimezone(MADRID)
            .strftime("%H:%M")
            != "17:00"
        ):
            yield "Expected the corrected time of 17:00"


async def call(case, lines, limit, db):
    anchor = "2026-12-21" if case == "book" else DEFAULT_ANCHOR
    if errors := build_db(db, date.fromisoformat(anchor), DEFAULT_SEED):
        raise ValueError(errors)
    before = checks.snapshot(db)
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
        now=datetime.fromisoformat(DATES[case] + "T12:00:00+01:00"),
        voice=config.VOICE,
        channel="bench",
        db_path=db,
        calls_dir=ROOT,
    )
    worker = asyncio.create_task(server.run_call(connection, session, connection.pc_id))
    said, heard, useful, silence = [], [], [], []

    async def monitor():
        while not worker.done():
            if channel.readyState == "open":
                channel.send("ping")
            cost = call_costs.report(session.log_path)
            if cost.unpriced or cost.usd + 0.08 >= limit:
                print("Stopping before the next usage report can exceed the remaining budget")
                await pc.close()
                return
            await asyncio.sleep(0.5)

    guard = asyncio.create_task(monitor())
    try:
        await pc.setRemoteDescription(RTCSessionDescription(answer["sdp"], answer["type"]))
        await asyncio.wait_for(ear.onset.wait(), 20)
        if case == "audio":
            # A greeting overlap is deliberate. Keep it separate from timed answers.
            await asyncio.sleep(0.8)
            await asyncio.wait_for(mic.say(lines["em_alex", LINES["hola"]]), 5)
        await ear.answer_finished()
        reply = ""
        while len(said) < 18 and not worker.done():
            pending = session.pending
            staged = pending and pending.kind != "register"
            if case == "book" and staged and "later" in said:
                staged = pending.booking and pending.booking.start.hour == 17
            line = next_line(case, said, reply, staged, session.has_saved())
            if line is None or said.count(line) >= (6 if line == "clear" else 3):
                break
            said.append(line)
            start, chunk = len(events(session)), len(ear.tape.chunks)
            end = await asyncio.wait_for(mic.say(lines["em_alex", LINES[line]]), 15)
            reply = await wait_reply(session, ear, start, worker)
            hold = sum(
                e["secs"]
                for e in events(session)[start:]
                if e["kind"] == "phrase_played" and e["phrase"].startswith("hold")
            )
            first, content, longest = gaps(ear.tape.chunks[chunk:], end, time.monotonic(), hold)
            heard.append(first)
            useful.append(content)
            silence.append(longest)
            if not worker.done():
                if first is None:
                    session.log("heard_unanswered")
                else:
                    session.log(
                        "heard_latency", secs=round(first, 3), overlapped=first < OVERLAP_SECS
                    )
            print(case, line, round(first, 2) if first is not None else "-", reply, flush=True)
            if not reply:
                break
        if case == "audio" and config.MAX_CALL_SECS <= 60:
            await asyncio.wait_for(asyncio.shield(worker), config.MAX_CALL_SECS + 20)
    finally:
        guard.cancel()
        await pc.close()
        await asyncio.wait_for(worker, 20)
        for task in listening:
            task.cancel()
        save_stereo(ROOT / f"{session.call_id}.wav", mic.tape, ear.tape)
    log = events(session)
    holds = sum(e["kind"] == "phrase_played" and e["phrase"].startswith("hold") for e in log)
    cost = call_costs.report(session.log_path)
    saved = [e["change"] for e in log if e["kind"] == "saved"]
    print(
        f"{case} {session.call_id} {cost.secs:.1f}s {len(said)} turns, {holds} holds, "
        f"longest silence {max(silence, default=0):.2f}s, saved {saved}, "
        f"${cost.usd:.5f}/call ${cost.usd_per_min:.5f}/min"
    )
    if case == "audio":
        print(
            "Played",
            [(e["phrase"], e.get("interrupted")) for e in log if e["kind"] == "phrase_played"],
        )
    print(summarise(heard).format("heard"))
    print(summarise(useful).format("estimated content"))
    failures = list(errors_for(case, log, before, checks.snapshot(db)))
    if any(v is None for v in useful) or not useful:
        failures.append("Unanswered turn")
    print("Checks", failures or "passed")
    return cost.usd, failures


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-usd", type=float, required=True)
    parser.add_argument("--cases", nargs="+", choices=DATES, default=["book", "move", "cancel"])
    args = parser.parse_args()
    if (
        not math.isfinite(args.max_usd)
        or args.max_usd <= 0
        or config.VOICE not in ("gemini", "grok", "cascade", "openai")
        or (config.VOICE == "openai" and args.cases != ["audio"])
    ):
        parser.error(
            "Choose gemini, grok or cascade (openai for audio only) and a positive finite budget"
        )
    logger.remove()
    logger.add(lambda m: print(m, end=""), level="ERROR")
    lines = voice_lines([list(LINES.values())], ["em_alex"])
    spent = 0
    failed = False
    for case in args.cases:
        if args.max_usd - spent < (0.40 if case == "book" else 0.18):
            print("Insufficient reserve for", case)
            failed = True
            break
        with tempfile.TemporaryDirectory() as tmp:
            usd, failures = await call(case, lines, args.max_usd - spent, Path(tmp) / "clinic.db")
            failed |= bool(failures)
            spent += usd
        print(f"Total ${spent:.5f} at paid rates ({call_costs.PRICES_AS_OF})", flush=True)

    return int(failed)


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
