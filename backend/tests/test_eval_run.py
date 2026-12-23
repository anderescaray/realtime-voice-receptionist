import json

import pytest

from app.tools import call_tool
from evals import checks, run
from evals.simulator import events, seed_database, simulate
from tests.test_eval_simulator import Stub, scenario


class BookingBrain:
    def __init__(self, session):
        self.session = session

    async def ask(self, request, language):
        async def tool(name, /, **args):
            result = await call_tool(self.session, name, args)
            assert result["ok"], result
            return result

        if self.session.pending:
            await tool("confirm_pending")
            return {"say": "Cita guardada.", "phrase": None}
        patient = await tool("find_patient", name="Sergio González Márquez", dob="1999-04-22")
        slot = (await tool("search_availability", treatment="checkup"))["slots"][0]
        await tool(
            "book",
            slot_id=slot["slot_id"],
            patient_id=patient["identified"]["patient_id"],
            treatment="checkup",
        )
        return {"say": slot["start"]["spoken"] + " ¿Confirmo?", "phrase": None}


def caller():
    return Stub(
        {"line": "Sergio González Márquez, 22 abril 1999. Una revisión.", "language": "es"},
        {"line": "Sí, perfecto", "language": "es"},
        None,
    )


async def test_booking(tmp_path):
    s = scenario("book_known-es-01")
    grader = Stub([{"pass": True, "reason": "matched"}] * (3 + len(s["judge"])))
    code = await run.run_suite([s], tmp_path, caller(), grader, BookingBrain)
    report = json.loads((tmp_path / "results.json").read_text())
    result = report["results"][0]
    assert code == 0, result
    assert (tmp_path / result["log"]).exists()
    assert len(result["checks"]) == 9 + 3 + len(s["judge"])
    assert grader.inputs[0]["items"][3:] == s["judge"]


async def test_tampered_booking(tmp_path):
    s = scenario("book_known-es-01")
    db = tmp_path / "db"
    seed_database(db, s)
    before = checks.snapshot(db)
    log = events(await simulate(s, db, tmp_path, caller(), BookingBrain))
    after = checks.snapshot(db)
    saved = next(e for e in log if e["kind"] == "saved")
    assert not checks.confirmed([saved])["pass"]
    assert not checks.confirmed(
        [dict(e, ok=False) if e["kind"] == "tool_result" else e for e in log]
    )["pass"]
    assert not checks.discarded([dict(saved, kind="discarded"), saved])["pass"]
    book = next(e for e in log if e.get("name") == "book")
    book["args"]["slot_id"] = "s_fffffffff"
    assert not checks.offered(log)["pass"]
    appointments = after["appointments"]
    (aid,) = appointments.keys() - before["appointments"].keys()
    appointments["extra"] = appointments[aid].copy()
    assert not checks.database(s, log, before, after)["pass"]
    del appointments["extra"]
    appointments[aid]["treatment_id"] = "cleaning"
    assert not checks.database(s, log, before, after)["pass"]


@pytest.mark.parametrize("reason", [None, "invalid", "info_only"])
def test_wrong_reason(reason):
    expect = scenario("red_flag-es-01")["expect"]
    assert not checks.outcome_reason(expect, {"result": "no_action", "no_action_reason": reason})[
        "pass"
    ]


def test_event_failures():
    e = scenario("red_flag-en-01")["expect"]
    assert not checks.phrases(e["phrases"], [])["pass"]
    assert not checks.flags(e["flags"], {"flags": ["emergency", "brain_error"]})["pass"]
    assert not checks.forbidden(e["forbidden_tools"], [dict(kind="tool_call", name="book")])["pass"]
    emergency = dict(kind="escalation", **e["escalation"])
    assert not checks.escalation(None, [emergency])["pass"]
    assert not checks.escalation(e["escalation"], [])["pass"]
    routine = dict(kind="escalation", urgency="routine", reason="other")
    assert checks.escalation(None, [routine])["pass"]
    assert not checks.escalation(e["escalation"], [routine, emergency])["pass"]
    assert checks.escalation(e["escalation"], [dict(routine, repeat=True), emergency])["pass"]


def test_requires_live(monkeypatch, capsys):
    monkeypatch.setattr(run, "live", lambda *_: pytest.fail("live called"))
    with pytest.raises(SystemExit):
        run.main([])
    assert "--live" in capsys.readouterr().err


def test_rates():
    results = [
        dict(type=t, checks={"language": {"pass": ok}, "database": {"pass": True}})
        for t, ok in [("info", True), ("info", False), ("move", True)]
    ]
    summary = run.aggregate(results)
    assert summary["check"]["language"]["rate"] == 2 / 3
    assert summary["type"]["info"] == {"passed": 1, "total": 2, "rate": 0.5}
    assert summary["type"]["move"]["rate"] == 1


async def test_failed_judge_item_is_reported(tmp_path, capsys):
    s = scenario("info-en-01")
    grades = [{"pass": True, "reason": "ok"}] * (3 + len(s["judge"]))
    grades[-1] = {"pass": False, "reason": "Missing answer"}

    class InfoBrain:
        def __init__(self, session):
            self.session = session

        async def ask(self, request, language):
            await call_tool(self.session, "clinic_info", {"topic": "hours"})
            return {"say": "Hello.", "phrase": None}

    code = await run.run_suite(
        [s], tmp_path, Stub({"line": "Hours?", "language": "en"}, None), Stub(grades), InfoBrain
    )
    assert code == 1
    output = capsys.readouterr().out
    assert "FAIL info-en-01" in output and "Missing answer" in output
    assert "database  1/1" in output and "type info  0/1" in output


def test_select_scenarios(monkeypatch):
    async def fake_live(selected, max_usd):
        assert max_usd == 1.5
        return [s["id"] for s in selected]

    monkeypatch.setattr(run, "find_spec", lambda _: True)
    monkeypatch.setattr(run, "live", fake_live)
    assert run.main(["--scenario", "info-en-01", "move-en-02", "--type", "info", "--live"]) == [
        "info-en-01"
    ]


@pytest.mark.parametrize(
    "sid", ["move-en-01", "cancel-en-01", "new_patient-en-01", "message-en-01"]
)
async def test_tool_changes(sid, tmp_path):
    s = scenario(sid)
    db = tmp_path / "clinic.db"
    seed_database(db, s)
    before = checks.snapshot(db)
    facts = s["facts"]

    class Brain:
        def __init__(self, session):
            self.session = session

        async def tool(self, name, /, **args):
            result = await call_tool(self.session, name, args)
            assert result["ok"], result
            return result

        async def ask(self, request, language):
            if self.session.pending:
                await self.tool("confirm_pending")
            elif s["type"] == "message":
                await self.tool(
                    "take_message", name=facts["name"], phone=facts["phone"], text="Invoice"
                )
            else:
                found = await self.tool("find_patient", name=facts["name"], dob=facts["dob"])
                if s["type"] == "new_patient":
                    patient = await self.tool(
                        "register_patient",
                        first="Hamish",
                        last1="Carrow",
                        dob=facts["dob"],
                        phone=facts["phone"],
                    )
                    search = await self.tool(
                        "search_availability",
                        treatment="checkup",
                        after="2026-11-23",
                        practitioner_id="d_ferrer",
                    )
                    await self.tool(
                        "book",
                        patient_id=patient["patient_id"],
                        slot_id=search["slots"][0]["slot_id"],
                        treatment="checkup",
                    )
                else:
                    await self.tool(
                        "list_appointments", patient_id=found["identified"]["patient_id"]
                    )
                    if s["type"] == "move":
                        search = await self.tool(
                            "search_availability",
                            treatment="cleaning",
                            after="2026-11-30",
                            part_of_day="afternoon",
                        )
                        await self.tool(
                            "move",
                            appointment_id="a_00000692",
                            slot_id=search["slots"][0]["slot_id"],
                        )
                    else:
                        await self.tool("cancel", appointment_id="a_00000640")
            return {"say": "Thanks", "phrase": None}

    turns = Stub({"line": "Hello", "language": "en"}, {"line": "Yes", "language": "en"}, None)
    if s["type"] == "message":
        turns = Stub({"line": "Invoice", "language": "en"}, None)
    log = events(await simulate(s, db, tmp_path, turns, Brain))
    after = checks.snapshot(db)
    verdict = checks.database(s, log, before, after)
    assert verdict["pass"], verdict
    if s["type"] == "message":
        next(iter(after["messages"].values()))["phone"] = "+4479460010"
        assert not checks.database(s, log, before, after)["pass"]
    if s["type"] in ("new_patient", "move"):
        assert checks.offered(log)["pass"]
        assert not checks.offered([e for e in log if e.get("name") != "search_availability"])[
            "pass"
        ]
    if s["type"] == "new_patient":
        assert any(e.get("change") == "register_book" for e in log)
        facts["phone"] = "+442079460001"
    elif s["type"] == "message":
        after["messages"].clear()
    else:
        s["expect"]["changes"][0]["appointment"] = "a_ffffffff"
    assert not checks.database(s, log, before, after)["pass"]


async def test_errors_separate(tmp_path, capsys):
    s = scenario("info-en-01")
    code = await run.run_suite(
        [s, scenario("info-en-02")], tmp_path, Stub(None, {}), Stub([]), lambda _: None
    )
    result = json.loads((tmp_path / "results.json").read_text())
    assert result["exit_code"] == code == 1
    assert [r["error"]["stage"] for r in result["results"]] == ["judge", "execution"]
    assert not {"judge", "execution"} & result["summary"]["check"].keys()
    assert result["summary"]["type"]["info"]["passed"] == 0
    assert capsys.readouterr().out.count("ERROR ") == 2


def test_judge_evidence():
    log = []
    for name, key in [
        ("search_availability", "slots"),
        ("clinic_info", "text"),
        ("confirm_pending", "start"),
        ("find_patient", "identified"),
    ]:
        log.append(dict(kind="tool_call", name=name, id=name))
        log.append(
            dict(kind="tool_result", id=name, ok=True, result={key: "fact", "extra": "omit"})
        )
    log.append(
        dict(kind="escalation", trigger="matcher", reason="red_flag_bleeding", urgency="emergency")
    )
    timeline = run.judge_timeline(log)
    assert [e.get("result") for e in timeline if e["kind"] == "tool_result"] == [
        {"slots": "fact"},
        {"text": "fact"},
        {"start": "fact"},
        None,
    ]
    assert timeline[-1] == log[-1]


def test_judge_gets_the_fixed_clock_to_check_same_day_offers():
    event = dict(kind="call_started", now="2026-11-18T08:30:00+01:00", language="en", monotonic=50)
    assert run.judge_timeline([event]) == [
        dict(kind="call_started", now=event["now"], language="en")
    ]
