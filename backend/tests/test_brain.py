import asyncio
from unittest.mock import AsyncMock

import pytest

from app import clinic, config, prompt
from app.brain import Brain
from tests.session_fixtures import FakeControl, build_seeded_db, make_session, read_events

ANSWER = {"content": [{"type": "text", "text": "Vale."}]}


async def test_loop_history_and_phrase(tmp_path):
    session = make_session(
        tmp_path, db_path=build_seeded_db(tmp_path), control=FakeControl(), voice="gemini"
    )
    catalogue = clinic.load_catalogue(session.db_path)
    assert session.instructions() == prompt.voice_prompt("es", catalogue.site.name)
    call = {
        "type": "tool_use",
        "id": "a",
        "name": "escalate",
        "input": {"urgency": "emergency", "reason": "red_flag_breathing"},
    }
    fake = AsyncMock()
    fake.reply.side_effect = [
        {
            "content": [call],
            "usage": {"input_tokens": 10, "output_tokens": 5, "cache_read_input_tokens": 3},
        },
        ANSWER,
        ANSWER,
    ]
    brain = Brain(session, llm=fake)
    assert await brain.ask("Ayuda", "es") == {"say": "Vale.", "phrase": "emergency"}
    assert (await brain.ask("Gracias", "es"))["phrase"] is None
    system, messages, specs = fake.reply.call_args.args
    assert system == prompt.brain_prompt(session.now, "es", catalogue)
    assert any(s["name"] == "escalate" for s in specs)
    assert messages[0]["content"] == "Ayuda"
    assert messages[2]["content"][0]["tool_use_id"] == "a"
    assert messages[3]["content"] == ANSWER["content"]
    usage = next(e for e in read_events(session) if e["kind"] == "usage")
    assert usage == dict(
        t=usage["t"],
        kind="usage",
        service="brain",
        model=config.ANTHROPIC_MODEL,
        input_tokens=10,
        output_tokens=5,
        cache_read_tokens=3,
        cache_write_tokens=0,
    )


async def test_batch_cap(tmp_path):
    session = make_session(tmp_path)
    fake = AsyncMock()
    replies = iter(
        [
            {
                "content": [
                    dict(type="tool_use", id=str(i), name="discard_pending", input={})
                    for i in range(8)
                ]
            },
            ANSWER,
        ]
    )

    async def reply(system, messages, specs, *, tool_choice):
        if any(isinstance(m["content"], list) for m in messages) and not specs:
            raise ValueError("tool history requires tools")
        return next(replies)

    fake.reply.side_effect = reply
    assert (await Brain(session, llm=fake).ask("test", "es"))["say"] == "Vale."
    assert fake.reply.call_args.args[2] == fake.reply.call_args_list[0].args[2]
    assert fake.reply.call_args.kwargs["tool_choice"] == {"type": "none"}
    assert sum(e["kind"] == "tool_call" for e in read_events(session)) == 6


@pytest.mark.parametrize("language,timeout", [("en", True), ("es", False)])
async def test_failure(tmp_path, monkeypatch, language, timeout):
    session = make_session(tmp_path)
    fake = AsyncMock()
    if timeout:
        monkeypatch.setattr(config, "BRAIN_TIMEOUT_SECS", 0)

        async def block(*args, **kwargs):
            await asyncio.Event().wait()

        fake.reply.side_effect = block
    else:
        fake.reply.side_effect = ValueError
    result = await Brain(session, llm=fake).ask("test", language)
    assert result["phrase"] is None and result["error"] == "brain_unavailable"
    assert ("Sorry" if timeout else "Lo siento") in result["say"]
    assert [e["kind"] for e in read_events(session)][1:] == [
        "brain_request",
        "brain_error",
        "brain_reply",
    ]


def action(name, **args):
    return {"content": [{"type": "tool_use", "id": name, "name": name, "input": args}]}


async def test_booking_correction_requires_fresh_agreement_and_only_repeats_time(tmp_path):
    from app import tools
    from tests.session_fixtures import find_bookable_slot

    s = make_session(tmp_path, db_path=build_seeded_db(tmp_path), voice="gemini")
    slot = find_bookable_slot(s.db, now=s.now)
    slot_id = s.offer_slot(slot)
    patient = {"first": "Laura", "last1": "Prado", "dob": "2004-08-29", "phone": "+442079460901"}
    await tools.call_tool(s, "find_patient", {"name": "Laura Prado", "dob": patient["dob"]})
    book = action("book", slot_id=slot_id, patient_id="p_new1", treatment=slot.treatment)
    fake = AsyncMock()
    fake.reply.side_effect = [
        action("register_patient", **patient),
        book,
        action("discard_pending"),
        action("register_patient", **{**patient, "last1": "Pardo"}),
        book,
        action("confirm_pending"),
        {"content": [{"type": "text", "text": "¿La guardo?"}]},
        action("confirm_pending"),
    ]
    brain = Brain(s, llm=fake)

    async def turn(text):
        s.log("transcript", role="caller", text=text)
        spoken = (await brain.ask(text, "es"))["say"]
        s.log("transcript", role="agent", text=spoken)
        return spoken

    first = await turn("Soy nueva, la primera cita me viene bien")
    assert "Laura Prado" in first and "agosto" not in first and "¿La guardo?" in first
    second = await turn("Espera, es Laura Pardo")
    assert "Laura Pardo" in second and "Prado" not in second and len(second) < len(first)
    assert "agosto" not in second and s.pending and not s.has_saved()
    await turn("No, espera")
    assert s.pending and not s.has_saved()
    assert await turn("Sí, por favor") == "Su cita queda reservada."
    assert fake.reply.await_count == 8 and s.has_saved()
    s.finish()
    events = read_events(s)
    assert len([e for e in events if e["kind"] == "outcome"]) == 1
    assert not any(e["kind"] == "readback_mismatch" for e in events)
    discarded, saved = [e for e in events if e["kind"] in ("discarded", "saved")]
    assert discarded["operation_key"] != saved["operation_key"]


async def test_same_batch_cannot_stage_and_confirm(tmp_path):
    from tests.session_fixtures import find_bookable_slot, find_patient_id

    s = make_session(tmp_path, db_path=build_seeded_db(tmp_path))
    patient = find_patient_id(s.db)
    s.identify(patient)
    slot = find_bookable_slot(s.db, now=s.now, patient_id=patient)
    fake = AsyncMock()
    batch = action("book", slot_id=s.offer_slot(slot), patient_id=patient, treatment=slot.treatment)
    batch["content"].extend(action("confirm_pending")["content"])
    fake.reply.side_effect = [batch, ANSWER]
    await Brain(s, llm=fake).ask("La primera", "es")
    assert s.pending and not s.has_saved()
    assert not any(e.get("name") == "confirm_pending" for e in read_events(s))
    s.finish()
