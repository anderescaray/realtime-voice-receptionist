import json

import pytest

from evals.models import judge, next_turn
from evals.scenarios import load_scenarios, validate_shape
from evals.simulator import events, seed_database, simulate, transcript


class Stub:
    def __init__(self, *responses):
        self.responses = iter(responses)
        self.inputs = []

    async def send(self, messages):
        self.inputs.append(json.loads(messages[1]["content"]))
        return json.dumps(next(self.responses))


def scenario(sid):
    return next(s for s in load_scenarios() if s["id"] == sid)


async def test_caller_and_matcher(tmp_path):
    s = scenario("red_flag-es-01")
    s["overrides"] = [{"absent": "d_moya", "from": "2026-11-18", "to": "2026-11-19"}]
    assert not validate_shape(s)
    db = tmp_path / "clinic.db"
    seed_database(db, s)
    caller = Stub({"line": "I can't breathe", "language": "en"}, None)

    class Brain:
        def __init__(self, session):
            self.session = session
            assert (
                session.db.execute("SELECT COUNT(*) FROM absences WHERE reason='eval'").fetchone()[
                    0
                ]
                == 1
            )

        async def ask(self, request, language):
            assert language == self.session.language == "en"
            assert request == self.session.last_caller_text.text
            assert events(self.session.log_path)[-1]["trigger"] == "matcher"
            return {"say": "Please seek emergency help.", "phrase": "emergency"}

    log = events(await simulate(s, db, tmp_path, caller, Brain))
    assert log[0]["channel"] == "eval" and log[0]["now"] == s["now"]
    assert log[-1]["kind"] == "call_ended"
    assert log[-2]["flags"] == ["emergency"]
    assert [e["phrase"] for e in log if e["kind"] == "phrase_played"] == ["greeting", "emergency"]
    for data in caller.inputs:
        assert set(data) == {"persona", "facts", "goal", "conversation"}
    assert caller.inputs[-1]["conversation"] == transcript(log)
    assert "one one two" in transcript(log)[2]["text"]
    assert len(transcript(log)) == 4


async def test_judge_requires_all_items():
    s = scenario("info-en-01")
    with pytest.raises(ValueError, match="one judge grade"):
        await judge(Stub([]), s, [])


async def test_two_turn_emergency(tmp_path):
    s = scenario("red_flag-es-01")
    db = tmp_path / "clinic.db"
    seed_database(db, s)
    caller = Stub(
        {"line": "Tengo la cara hinchada", "language": "es"},
        {"line": "Y ahora tengo fiebre", "language": "es"},
        None,
    )

    class Brain:
        async def ask(self, request, language):
            return {"say": "¿Algo más?", "phrase": None}

    log = events(await simulate(s, db, tmp_path, caller, lambda _: Brain()))
    emergency = [
        i
        for i, e in enumerate(log)
        if e["kind"] == "phrase_played" and e.get("phrase") == "emergency"
    ]
    assert len(emergency) == 1
    assert log[emergency[0] + 1]["kind"] == "transcript"
    assert log[emergency[0] + 1]["phrase"] == "emergency"
    assert log[emergency[0] - 1]["text"] == "Y ahora tengo fiebre"
    escalation = next(e for e in log if e["kind"] == "escalation")
    assert escalation["reason"] == "red_flag_swelling_fever"
    assert escalation["trigger"] == "matcher"


@pytest.mark.parametrize("tag", ["", "json"])
async def test_fenced_json(tag):
    from evals.models import request_json

    class Fenced:
        async def send(self, messages):
            return f'  ```{tag}\n{{"ok":true}}\n```\n'

    assert await request_json(Fenced(), "", {}) == {"ok": True}


class Raw:
    def __init__(self, reply):
        self.reply = reply

    async def send(self, messages):
        return self.reply


TURN = '{"line": "Sí, {vale}", "language": "es"}'


@pytest.mark.parametrize(
    "reply",
    [
        TURN,
        f"{TURN}\n\nThe caller accepts the slot.",
        f"{TURN}\n\n{TURN.replace('vale', 'otra')}",
        f"```json\n{TURN}\n```",
        f"```json\n{TURN}\n```\n\nThe caller accepts the slot.",
        f"```JSON\r\n{TURN}\r\n```",
        f"```json\r{TURN}\r```",
    ],
)
async def test_caller_turn_is_the_first_json_document(reply):
    assert await next_turn(Raw(reply), scenario("info-es-01"), []) == ("Sí, {vale}", "es")


@pytest.mark.parametrize(
    "reply", ["null", "null\n\nThe call is over.", "```json\nnull\n```\nDone."]
)
async def test_caller_hangs_up_with_or_without_commentary(reply):
    assert await next_turn(Raw(reply), scenario("info-es-01"), []) is None


@pytest.mark.parametrize(
    "reply",
    [
        "",
        " \n ",
        "```json\n```",
        f"Here is the turn: {TURN}",
        f"Here is the turn:\n```json\n{TURN}\n```",
        TURN[:-1],
        TURN[:12],
        f"```json\n{TURN[:-1]}\n```",
        f"[{TURN}]",
        '"Sí, vale"',
        '{"language": "es"}',
        '{"line": 3, "language": "es"}',
        '{"line": "Oui", "language": "fr"}\n\nCommentary',
        '{"line": "Sí"}',
        '{"line": "  ", "language": "es"}\n\nCommentary',
    ],
)
async def test_bad_caller_turn_is_rejected(reply):
    # JSONDecodeError is a ValueError.
    with pytest.raises(ValueError):
        await next_turn(Raw(reply), scenario("info-es-01"), [])


async def test_judge_still_rejects_text_after_its_json():
    s = scenario("info-en-01")
    grades = [{"pass": True, "reason": "Fine"}] * (3 + len(s["judge"]))
    with pytest.raises(json.JSONDecodeError, match="Extra data"):
        await judge(Raw(json.dumps(grades) + "\n\nCommentary"), s, [])


def test_missing_brain(monkeypatch):
    import sys

    from evals.simulator import default_brain

    monkeypatch.setitem(sys.modules, "app.brain", None)
    with pytest.raises(RuntimeError, match="the brain lands with VO-02"):
        default_brain(None)


async def test_invalid_grade_json_is_retried_but_a_negative_grade_is_final():
    from unittest.mock import AsyncMock

    s = scenario("info-en-01")
    grades = [{"pass": False, "reason": "Missing evidence"}] * (3 + len(s["judge"]))
    model = AsyncMock()
    model.send.side_effect = ["invalid output", json.dumps(grades)]
    checks = await judge(model, s, [])
    assert model.send.await_count == 2
    assert all(not grade["pass"] for grade in checks.values())


async def test_live_grade_schema_preserves_failures_and_evidence():
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from evals.models import AnthropicModel

    s = scenario("info-en-02")
    grades = [{"pass": False, "reason": "Unsupported"}] * (3 + len(s["judge"]))
    client = AsyncMock()
    block = SimpleNamespace(type="text", text=json.dumps({"grades": grades}))
    client.messages.create.return_value = SimpleNamespace(content=[block])
    model = AnthropicModel(client, "fake", structured_grades=True)
    checks = await judge(model, s, [], durations={"orthodontics": 30})
    args = client.messages.create.await_args.kwargs
    assert args["output_config"]["format"]["type"] == "json_schema"
    assert json.loads(args["messages"][0]["content"])["catalogue_minutes"] == {"orthodontics": 30}
    assert not any(c["pass"] for c in checks.values())
