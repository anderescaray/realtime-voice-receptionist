"""Text-only call plumbing. The JSONL log is the source of conversational history."""

import json
from collections.abc import Callable
from contextlib import closing, nullcontext
from datetime import date, datetime
from pathlib import Path
from typing import Protocol

from app import redflags
from app.phrases import phrase_text
from app.session import CallSession
from engine.store import open_db
from evals.models import TextModel, next_turn
from seed.build import DEFAULT_ANCHOR, DEFAULT_SEED, build_db


class BrainLike(Protocol):
    async def ask(self, request: str, language: str) -> dict: ...


type BrainFactory = Callable[[CallSession], BrainLike]


def default_brain(session: CallSession) -> BrainLike:
    try:
        from app.brain import Brain
    except ModuleNotFoundError as exc:
        if exc.name != "app.brain":
            raise
        raise RuntimeError("Missing app.brain: the brain lands with VO-02") from exc
    return Brain(session)


def seed_database(path: Path, scenario: dict) -> None:
    errors = build_db(path, date.fromisoformat(DEFAULT_ANCHOR), DEFAULT_SEED)
    if errors:
        raise ValueError(errors)
    with closing(open_db(path)) as db:
        db.executemany(
            "INSERT INTO absences(practitioner_id,start_date,end_date,reason) VALUES(?,?,?,'eval')",
            [(o["absent"], str(o["from"]), str(o["to"])) for o in scenario["overrides"]],
        )


class EvalControl:
    def __init__(self, session: CallSession):
        self.session = session
        self.site = session.db.execute("SELECT name,phone FROM site").fetchone()

    def busy(self, reason: str):
        return nullcontext()

    async def play(self, phrase_id: str) -> None:
        lang = self.session.language
        text = phrase_text(phrase_id, lang, self.site)
        self.session.log("phrase_played", phrase=phrase_id, language=lang, voice_set="none", secs=0)
        self.session.log("transcript", role="agent", text=text, language=lang, phrase=phrase_id)


def events(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def transcript(log: list[dict]) -> list[dict]:
    return [{"role": e["role"], "text": e["text"]} for e in log if e["kind"] == "transcript"]


async def simulate(
    scenario: dict,
    db_path: Path,
    run_dir: Path,
    caller: TextModel,
    brain_factory: BrainFactory = default_brain,
) -> Path:
    session = CallSession.start(
        now=datetime.fromisoformat(scenario["now"]),
        language=scenario["language"],
        db_path=db_path,
        calls_dir=run_dir,
        channel="eval",
        voice="none",
    )
    try:
        session.control = EvalControl(session)
        brain = brain_factory(session)
        tracker = redflags.RedFlagTracker()
        await session.control.play("greeting")
        for _ in range(scenario["max_turns"]):
            try:
                turn = await next_turn(caller, scenario, transcript(events(session.log_path)))
            finally:
                pop_usage = getattr(caller, "pop_usage", None)
                if callable(pop_usage) and (caller_usage := pop_usage()) is not None:
                    session.log("usage", service="eval_caller", **caller_usage)
            if turn is None:
                session.log("caller_hung_up")
                break
            line, lang = turn
            session.log("transcript", role="caller", text=line, language=lang)
            session.set_language(lang)
            if flags := tracker.feed(line):
                await session.emergency(trigger="matcher", reason=flags[0], red_flags=flags)
            reply = await brain.ask(line, lang)
            if reply["say"]:
                session.log("transcript", role="agent", text=reply["say"], language=lang)
    finally:
        session.finish()
    return session.log_path
