import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import numpy as np
import pytest

from app import config
from evals.budget import BudgetExceeded, Meter
from scripts import flow_bench
from scripts.call_costs import report
from scripts.flow_bench import gaps, next_line


def test_progress_does_not_hide_second_silence():
    chunks = [(t, np.array([500])) for t in (2, 2.2, 2.5, 6, 6.1)]
    assert gaps(chunks, 1, 7, 1) == (1, 5, 3.5)
    assert gaps([], 1, 9, 0) == (None, None, 8)
    assert gaps(chunks[:2], 1, 9, 1) == (1, None, 6.8)


def test_script_requires_correction_and_time_change():
    said = ["book", "clear", "day", "patient", "dob", "phone"]
    for expected in ["correct", "later", "yes"]:
        assert next_line("book", said, "", True, False) == expected
        said.append(expected)
    assert next_line("book", said, "", None, True) == "bye"


def test_brain_usage_counts_towards_voice_limit(tmp_path):
    path = tmp_path / "call.jsonl"
    path.write_text(
        json.dumps(
            dict(
                kind="usage",
                service="brain",
                model="claude-haiku-5-5",
                input_tokens=100,
                output_tokens=20,
                cache_read_tokens=1000,
            )
        )
    )
    assert report(path).usd == pytest.approx(0.00003)


async def test_eval_budget_accounts_for_cached_usage_and_denies_overspend():
    raw = AsyncMock()
    raw.messages.create.return_value.usage = SimpleNamespace(
        input_tokens=100,
        output_tokens=20,
        cache_read_input_tokens=1000,
        cache_creation_input_tokens=0,
    )
    meter = Meter(raw, 0.02)
    await meter.create(model="claude-haiku-5-5", max_tokens=10)
    assert meter.spent == pytest.approx(0.00003)
    with pytest.raises(BudgetExceeded):
        await meter.create(model="claude-sonnet-5-5", max_tokens=2048)
    raw.messages.create.assert_awaited_once()


def test_scenario_checks_reject_wrong_surname_and_stale_time():
    from scripts.flow_bench import errors_for

    before = {"patients": {}, "appointments": {}}
    patient = dict(
        first_name="Laura",
        last_name1="Pardo",
        last_name2="Ruiz",
        dob="2004-08-29",
        phone="+442079460901",
    )
    appointment = dict(
        status="booked",
        start_utc="2026-12-30T16:00:00Z",
        patient_id="p",
        treatment_id="urgency",
        practitioner_id="d",
    )
    after = {
        "patients": {"p": patient},
        "appointments": {"visit": appointment},
        "changes": {1: {"action": "register"}, 2: {"action": "book"}},
        "messages": {},
    }
    start = dict(iso="2026-12-30T17:00:00+01:00")
    slot = dict(slot_id="s", practitioner_id="d", treatment="urgency", start=start, end=start)
    log = [
        dict(kind="tool_call", name="search_availability", id="q"),
        dict(kind="tool_result", id="q", ok=True, result={"slots": [slot]}),
        dict(kind="tool_call", name="book", id="b", args={"slot_id": "s"}),
        dict(kind="staged", change="register_book", operation_key="k", details={"booking": slot}),
        dict(kind="tool_call", name="confirm_pending", id="y"),
        dict(kind="saved", change="register_book", change_ids=[1, 2], operation_key="k"),
        dict(kind="tool_result", id="y", ok=True, result={"operation_key": "k"}),
        dict(kind="outcome"),
    ]
    assert not list(errors_for("book", log, before, after))
    patient["last_name1"] = "Prado"
    assert "Registration" in next(errors_for("book", log, before, after))
    patient["last_name1"] = "Pardo"
    appointment["start_utc"] = "2026-12-30T07:00:00Z"
    assert "17:00" in next(errors_for("book", log, before, after))


async def test_a_bench_call_runs_through_the_server(tmp_path, monkeypatch):
    """Offline: a real local connection to the silent voice, so the caller hangs up."""

    class Ear(flow_bench.AgentEar):
        def __init__(self):
            super().__init__()
            self.onset.set()  # the silent voice never speaks

    monkeypatch.setattr(config, "VOICE", "none")
    monkeypatch.setattr(flow_bench, "ROOT", tmp_path)
    monkeypatch.setattr(flow_bench, "AgentEar", Ear)
    monkeypatch.setattr(flow_bench, "wait_reply", AsyncMock(return_value=""))
    blip = np.full(960, 500, np.int16)
    lines = {("em_alex", text): blip for text in flow_bench.LINES.values()}
    usd, failures = await flow_bench.call("audio", lines, 1.0, tmp_path / "clinic.db")
    assert usd == 0
    assert "voice_error" not in failures and "Expected exactly one outcome" not in failures
    (log,) = tmp_path.glob("*.jsonl")
    kinds = [json.loads(line)["kind"] for line in log.read_text().splitlines()]
    assert kinds[0] == "call_started" and kinds[-2:] == ["outcome", "call_ended"]
