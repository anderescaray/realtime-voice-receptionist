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
    async def fake_live(selected):
        return [s["id"] for s in selected]

    monkeypatch.setattr(run, "find_spec", lambda _: True)
    monkeypatch.setattr(run, "live", fake_live)
    assert run.main(["--scenario", "info-en-01", "move-en-02", "--type", "info", "--live"]) == [
        "info-en-01"
    ]
