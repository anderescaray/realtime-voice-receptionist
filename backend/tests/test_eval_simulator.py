import json

import pytest

from evals.models import judge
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
