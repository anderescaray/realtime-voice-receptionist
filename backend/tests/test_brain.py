import asyncio
import json
from datetime import UTC, datetime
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


def action(name, /, **args):
    return {"content": [{"type": "tool_use", "id": name, "name": name, "input": args}]}


@pytest.mark.parametrize(("explicit", "batched"), [(True, True), (True, False), (False, False)])
async def test_booking_correction_requires_fresh_agreement_and_only_repeats_time(
    tmp_path, explicit, batched
):
    from app import tools
    from tests.session_fixtures import find_bookable_slot

    s = make_session(tmp_path, db_path=build_seeded_db(tmp_path), voice="gemini")
    slot = find_bookable_slot(s.db, now=s.now)
    slot_id = s.offer_slot(slot)
    patient = {"first": "Laura", "last1": "Prado", "dob": "2004-08-29", "phone": "+442079460901"}
    await tools.call_tool(s, "find_patient", {"name": "Laura Prado", "dob": patient["dob"]})
    book = action("book", slot_id=slot_id, patient_id="p_new1", treatment=slot.treatment)
    correction = [action("register_patient", **{**patient, "last1": "Pardo"}), book]
    if batched:
        correction = [{"content": correction[0]["content"] + book["content"]}]
    fake = AsyncMock()
    fake.reply.side_effect = [
        action("register_patient", **patient),
        book,
        *([] if explicit else [action("discard_pending")]),
        *correction,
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
    second = await turn(
        "He dicho mal el apellido. Es Laura Pardo." if explicit else "Espera, es Laura Pardo"
    )
    assert "Laura Pardo" in second and "Prado" not in second and len(second) < len(first)
    assert "agosto" not in second and s.pending and not s.has_saved()
    await turn("No, espera")
    assert s.pending and not s.has_saved()
    assert await turn("Sí, por favor") == "Su cita queda reservada."
    assert fake.reply.await_count == 8 - int(explicit) - int(batched) and s.has_saved()
    patient = s.db.execute(
        "SELECT last_name1 FROM patients WHERE created_by_call=?", (s.call_id,)
    ).fetchone()
    assert patient[0] == "Pardo"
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


@pytest.mark.parametrize("switch", [True, False])
async def test_cancel_refusal_reasks_once_then_requires_new_yes(tmp_path, switch):
    from app import tools
    from tests.session_fixtures import find_future_appointment

    s = make_session(tmp_path, db_path=build_seeded_db(tmp_path), language="en")
    visit = find_future_appointment(s.db, now=s.now)
    s.identify(visit["patient_id"])
    await tools.call_tool(s, "list_appointments", {"patient_id": visit["patient_id"]})
    fake = AsyncMock()
    fake.reply.side_effect = [
        action("cancel", appointment_id=visit["appointment_id"]),
        action("confirm_pending"),
        action("confirm_pending"),
    ]
    brain = Brain(s, llm=fake)
    first = await brain.ask("Please cancel it.", "en")
    s.log("transcript", role="agent", text=first["say"])
    assert "cancel" in first["say"] and not s.has_saved()
    text = "Yes, cancel that one"
    if switch:
        s.set_language("es")
        text = "Sí, cancele esa. ¿Podemos hablar en inglés, please?"
    s.log("transcript", role="caller", text=text)
    again = await brain.ask(text, s.language)
    s.set_language("en")
    assert "yes or no" in again["say"] and not s.has_saved()
    s.log("transcript", role="caller", text="Yes, please")
    await brain.ask("Yes, please", "en")
    assert s.has_saved()
    s.finish()


async def test_a_goodbye_before_the_outcome_tool_survives_an_empty_final(tmp_path):
    s = make_session(tmp_path)
    fake = AsyncMock()
    final = action("record_no_action", reason="info_only")
    final["content"].insert(0, {"type": "text", "text": "Hasta luego."})
    fake.reply.side_effect = [final, {"content": []}]
    result = await Brain(s, llm=fake).ask("Gracias, adiós.", "es")
    assert result["say"] == "Hasta luego." and s.can_say_goodbye()
    s.finish()
    assert not any(e["kind"] == "brain_error" for e in read_events(s))


async def test_empty_retry_is_speech_only(tmp_path):
    fake = AsyncMock()
    fake.reply.side_effect = [{"content": []}, ANSWER]
    result = await Brain(make_session(tmp_path), llm=fake).ask("Hola", "es")
    assert result["say"] == "Vale."
    assert fake.reply.call_args.kwargs["tool_choice"] == {"type": "none"}


def test_suggested_time_must_be_a_returned_start_not_the_end():
    from app.confirmation import checked_offer

    slots = [
        {
            "practitioner_name": "Elena Torres",
            "start": {
                "iso": "2026-11-18T08:00:00+01:00",
                "spoken": "miércoles 18 de noviembre a las ocho de la mañana",
            },
            "end": {"iso": "2026-11-18T08:30:00+01:00"},
        }
    ]
    wrong = "Tengo cita el miércoles a las ocho y media de la mañana. ¿Le va bien?"
    fixed = checked_offer(wrong, slots, "es")
    assert "a las ocho de la mañana" in fixed and "media" not in fixed
    assert checked_offer(fixed, slots, "es") == fixed
    negative = "No tengo cita a las ocho y media. ¿Le sirve por la tarde?"
    assert checked_offer(negative, slots, "es") == negative
    assert checked_offer(wrong, [], "es") == wrong


async def test_brain_shows_only_starts_to_the_model_but_logs_full_slots(tmp_path):
    import json

    from tests.session_fixtures import find_bookable_slot

    s = make_session(tmp_path, db_path=build_seeded_db(tmp_path), language="en")
    slot = find_bookable_slot(s.db, now=s.now)
    fake = AsyncMock()
    fake.reply.side_effect = [
        action("search_availability", treatment=slot.treatment),
        {"content": [{"type": "text", "text": "Which day would you prefer?"}]},
    ]
    brain = Brain(s, llm=fake)
    await brain.ask("I need an appointment", "en")
    assert "English" in brain.history[0]["content"]
    presented = json.loads(brain.history[2]["content"][0]["content"])["slots"]
    actual = next(e["result"]["slots"] for e in read_events(s) if e["kind"] == "tool_result")
    assert actual and all("end" in slot for slot in actual)
    assert all("end" not in slot for slot in presented)
    assert [a["start"] for a in actual] == [b["start"] for b in presented]
    s.finish()


def test_two_alternatives_cannot_pair_a_valid_start_with_the_other_practitioner():
    from app.confirmation import checked_offer

    slots = [
        {
            "practitioner_name": f"Dr. {name}",
            "start": {
                "iso": f"2026-11-17T{time}:00+01:00",
                "spoken": f"martes 17 de noviembre a las {time}",
            },
        }
        for name, time in [
            ("Andrés Peña Salazar", "14:45"),
            ("Andrés Peña Salazar", "16:00"),
            ("Lucía Ferrer Castillo", "16:15"),
        ]
    ]
    offer = "El martes a las tres menos cuarto con Andrés Peña o a las cuatro con Lucía Ferrer."
    assert "14:45" in checked_offer(offer, slots, "es")
    valid = offer.replace("cuatro con", "cuatro y cuarto con")
    assert checked_offer(valid, slots, "es") == valid


async def test_callback_keeps_area_code_even_if_model_loses_it(tmp_path):
    s = make_session(tmp_path, db_path=build_seeded_db(tmp_path), language="en")
    text = "My phone number is plus 4 4, 2 0, 7 9, 4 6, 0 0 1 0. Please call about the invoice."
    s.log("transcript", role="caller", text=text)
    fake = AsyncMock()
    fake.reply.side_effect = [
        action("take_message", name="Emily Taylor", phone="+447946001 0", text="Invoice"),
        ANSWER,
    ]
    await Brain(s, llm=fake).ask(text, "en")
    rows = s.db.execute("SELECT phone FROM messages WHERE call_id=?", (s.call_id,)).fetchall()
    assert [r[0] for r in rows] == ["+442079460010"]
    s.finish()


def test_explicit_contact_only_accepts_a_single_labelled_number():
    from app.brain import _explicit_contact

    assert _explicit_contact("Mi teléfono es más 34 611 234 567.") == "+34611234567"
    assert _explicit_contact("The clinic is +44 20 7946 0010.") is None
    assert _explicit_contact("My phone is +44 20 7946 0010 or +44 20 7946 0011") is None
    assert _explicit_contact("My phone is +44 20 7946 0010. Call after 2") is None


def test_move_overview_dates_are_allowed_but_old_time_cannot_replace_the_new_start():
    from datetime import datetime

    from app.confirmation import checked_offer

    slots = [
        {
            "practitioner_name": "Elena Torres",
            "start": {
                "iso": "2026-11-30T09:00:00+01:00",
                "spoken": "lunes 30 de noviembre a las nueve de la mañana",
            },
        }
    ]
    existing = (datetime.fromisoformat("2026-11-24T11:00:00+01:00"),)
    offer = "Para cambiar la del martes 24 de noviembre, ¿le va el lunes 30 a las nueve?"
    assert checked_offer(offer, slots, "es", existing) == offer
    wrong = offer.replace("nueve", "once")
    assert "nueve" in checked_offer(wrong, slots, "es", existing)


def test_move_overview_keeps_unrelated_treatment_details_private():
    from app.confirmation import move_dates

    visits = [
        {"start": {"iso": f"2026-11-{day}T08:00:00+01:00"}, "treatment": treatment}
        for day, treatment in [(18, "checkup"), (24, "extraction"), (25, "filling")]
    ]
    offer = "Para cambiar la extracción del martes 24 de noviembre, ¿le va el lunes a las nueve?"
    slots = [{"treatment": "extraction"}]
    spoken = move_dates(offer, visits, slots, "es")
    assert spoken.count("24") == 1 and "18 de noviembre y el 25 de noviembre" in spoken
    assert "checkup" not in spoken and "filling" not in spoken
    assert move_dates(spoken, visits, slots, "es") == spoken
    assert move_dates(offer, visits[:1], slots, "es") == offer
    visits[0]["treatment"] = "extraction"
    assert move_dates(offer, visits, slots, "es") == offer


def booked(tmp_path):
    from tests.session_fixtures import find_bookable_slot, find_patient_id

    s = make_session(tmp_path, db_path=build_seeded_db(tmp_path), voice="gemini")
    patient = find_patient_id(s.db)
    s.identify(patient)
    slot = find_bookable_slot(s.db, now=s.now, patient_id=patient)
    slot_id = s.offer_slot(slot)
    return s, action("book", slot_id=slot_id, patient_id=patient, treatment=slot.treatment)


async def test_a_readback_lost_to_barge_in_cannot_be_confirmed(tmp_path):
    from types import SimpleNamespace

    from app.voice import common

    s, book = booked(tmp_path)
    gate, started = asyncio.Event(), asyncio.Event()
    replies = iter(
        [
            book,
            # An unrelated answer is not a read-back either.
            {"content": [{"type": "text", "text": "Estamos en la calle Mayor."}]},
            action("confirm_pending"),
            action("confirm_pending"),
        ]
    )

    async def reply(*args, **kwargs):
        started.set()
        await gate.wait()
        return next(replies)

    fake = AsyncMock()
    fake.reply.side_effect = reply
    tool = common.ask_clinic_tool(s, Brain(s, llm=fake))

    def ask(text):
        s.log("transcript", role="caller", text=text)
        args = {"request": text, "language": "es"}
        return tool.handler(SimpleNamespace(arguments=args, result_callback=AsyncMock()))

    # The caller says "vale" to the progress line while the booking is staged.
    first = asyncio.create_task(ask("La primera"))
    await started.wait()
    first.cancel()
    await asyncio.gather(first, return_exceptions=True)
    gate.set()
    await asyncio.gather(*s.brain_tasks)
    assert s.pending
    await ask("Perdone, ¿dónde están?")
    s.control.on_reply()
    assert "before hearing your last reply" in str(fake.reply.call_args.args[1])
    await ask("Vale, perfecto")
    s.control.on_reply()
    assert s.pending and not s.has_saved()
    readback = [e["say"] for e in read_events(s) if e["kind"] == "brain_reply"][-1]
    from app.confirmation import was_read

    assert was_read(s.pending, readback) and "¿La guardo?" in readback
    await ask("Sí, guárdela")
    assert s.has_saved()
    s.finish()


async def test_a_question_next_to_the_yes_is_answered(tmp_path):
    s, book = booked(tmp_path)
    fake = AsyncMock()
    answer = "Reservada. Estamos en la calle Mayor."
    fake.reply.side_effect = [
        book,
        action("confirm_pending"),
        {"content": [{"type": "text", "text": answer}]},
    ]
    brain = Brain(s, llm=fake)
    await brain.ask("La primera", "es")
    text = "Sí, por favor. ¿Y dónde están?"
    s.log("transcript", role="caller", text=text)
    assert (await brain.ask(text, "es"))["say"] == answer
    assert s.has_saved()
    s.finish()


async def test_two_searches_can_each_supply_an_alternative(tmp_path):
    from datetime import timedelta

    s = make_session(tmp_path, db_path=build_seeded_db(tmp_path))
    days = [(s.now + timedelta(days=n)).date().isoformat() for n in (1, 9)]
    searches = [
        action("search_availability", treatment="checkup", after=d)["content"][0] for d in days
    ]
    fake = AsyncMock()

    async def reply(system, messages, specs, *, tool_choice):
        if len(messages) == 1:
            return {"content": [{**c, "id": str(i)} for i, c in enumerate(searches)]}
        found = [json.loads(r["content"])["slots"][0] for r in messages[-1]["content"]]
        spoken = [f["start"]["spoken"] for f in found]
        assert spoken[0] != spoken[1]
        fake.said = f"Tengo el {spoken[0]} o el {spoken[1]}."
        return {"content": [{"type": "text", "text": fake.said}]}

    fake.reply.side_effect = reply
    assert (await Brain(s, llm=fake).ask("¿Qué hay?", "es"))["say"] == fake.said


def test_a_date_given_as_context_does_not_replace_a_valid_offer():
    from app.confirmation import checked_offer

    slot = {
        "start": {"iso": "2026-12-30T10:00:00+01:00", "spoken": "miércoles 30 a las diez"},
        "practitioner_name": "Dra. Marta Ferrer",
    }
    good = "Desde el lunes veintiocho, lo primero es el miércoles treinta a las diez."
    assert checked_offer(good, [slot], "es") == good
    good = "Desde el lunes veintiocho, tengo a las diez el miércoles treinta."
    assert checked_offer(good, [slot], "es") == good
    for wrong in (
        "Desde el lunes veintiocho, lo primero es el martes veintinueve a las diez.",
        "A partir del lunes veintiocho, a las diez.",
        "Tengo el martes veintinueve y el miércoles treinta a las diez.",
        "El miércoles treinta a las diez, en noviembre.",
    ):
        assert checked_offer(wrong, [slot], "es") != wrong


async def test_a_late_question_next_to_the_yes_is_answered(tmp_path):
    s, book = booked(tmp_path)
    fake = AsyncMock()
    answer = {"content": [{"type": "text", "text": "Reservada. En la calle Mayor."}]}
    fake.reply.side_effect = [book, action("confirm_pending"), answer]
    brain = Brain(s, llm=fake)
    await brain.ask("La primera", "es")
    save = asyncio.create_task(brain.ask("Sí", "es"))
    await asyncio.sleep(0.05)
    s.log("transcript", role="caller", text="Sí, por favor. ¿Y dónde están?")
    assert "Mayor" in (await save)["say"] and s.has_saved()
    s.finish()


@pytest.mark.parametrize("name", ["Julio", "Domingo", "Laura"])
@pytest.mark.parametrize("alone", [True, False])
async def test_a_registration_is_read_back_and_a_yes_never_loops(tmp_path, name, alone):
    from app import tools
    from tests.session_fixtures import find_bookable_slot

    s = make_session(tmp_path, db_path=build_seeded_db(tmp_path), voice="gemini")
    slot = find_bookable_slot(s.db, now=s.now)
    patient = {"first": name, "last1": "Abril", "dob": "2004-08-29", "phone": "+442079460901"}
    await tools.call_tool(s, "find_patient", {"name": f"{name} Abril", "dob": patient["dob"]})
    book = action("book", slot_id=s.offer_slot(slot), patient_id="p_new1", treatment=slot.treatment)
    fake = AsyncMock()
    fake.reply.side_effect = [
        action("register_patient", **patient),
        ANSWER if alone else book,
        *[action("confirm_pending")] * 2,
    ]
    brain = Brain(s, llm=fake)
    say = (await brain.ask("Soy nueva", "es"))["say"]
    s.log("transcript", role="caller", text="Sí")
    if alone:
        say = (await brain.ask("Sí", "es"))["say"]
        assert not s.has_saved()
        s.log("transcript", role="caller", text="Sí")
    assert name in say
    await brain.ask("Sí", "es")
    assert s.has_saved()
    s.finish()


async def test_confirming_after_a_discard_in_one_request_is_harmless(tmp_path):
    s, book = booked(tmp_path)
    batch = [book, action("discard_pending"), action("confirm_pending")]
    fake = AsyncMock()
    fake.reply.side_effect = [
        {"content": [b for a in batch for b in a["content"]]},
        ANSWER,
    ]
    assert (await Brain(s, llm=fake).ask("La primera", "es"))["say"] == "Vale."
    assert not s.has_saved()
    s.finish()


@pytest.mark.parametrize("switched", [False, True])
async def test_move_overview_survives_a_turn_but_not_another_patient(tmp_path, switched):
    from app.spoken import MADRID, spoken_date

    s = make_session(tmp_path, db_path=build_seeded_db(tmp_path))
    patient = s.db.execute(
        "SELECT patient_id FROM appointments WHERE status='booked' AND start_utc > ? "
        "GROUP BY patient_id HAVING count(*) = 2 AND count(DISTINCT treatment_id) = 2 "
        "AND count(DISTINCT date(start_utc)) = 2 LIMIT 1",
        (s.now.astimezone(UTC).isoformat(),),
    ).fetchone()[0]
    s.identify(patient)
    rows = s.db.execute(
        "SELECT treatment_id, start_utc FROM appointments WHERE status='booked' AND patient_id=? "
        "AND start_utc > ? ORDER BY start_utc",
        (patient, s.now.astimezone(UTC).isoformat()),
    ).fetchall()
    other = datetime.fromisoformat(rows[1][1]).astimezone(MADRID)
    fake = AsyncMock()

    async def reply(system, messages, specs, *, tool_choice):
        n = fake.reply.await_count
        if n == 1:
            return action("list_appointments", patient_id=patient)
        if n == 2:
            return {"content": [{"type": "text", "text": "¿Qué semana le va bien?"}]}
        if n == 3:
            return action("search_availability", treatment=rows[0][0])
        slot = json.loads(messages[-1]["content"][0]["content"])["slots"][0]
        say = f"Tengo el {slot['start']['spoken']}. ¿Le viene bien?"
        return {"content": [{"type": "text", "text": say}]}

    fake.reply.side_effect = reply
    brain = Brain(s, llm=fake)
    await brain.ask("Quiero cambiar una cita", "es")
    if switched:
        s.identified = "p_new1"
    say = (await brain.ask("La semana siguiente", "es"))["say"]
    assert ("cita" in say) == (not switched)
    assert switched or spoken_date(other, "es").split(" ", 1)[1] in say
