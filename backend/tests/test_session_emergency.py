"""Tests for CallSession emergencies (contracts §6.2, D21), escalations and triage."""

from __future__ import annotations

from pathlib import Path

from tests.session_fixtures import FakeControl, make_session, read_events


async def test_matcher_then_triage_plays_twice_and_third_never_replays(tmp_path: Path) -> None:
    control = FakeControl()
    session = make_session(tmp_path, control=control)
    try:
        p1 = await session.emergency(
            trigger="matcher",
            reason="red_flag_breathing",
            red_flags=["red_flag_breathing"],
        )
        p2 = await session.emergency(
            trigger="triage",
            reason="red_flag_breathing",
            red_flags=["red_flag_breathing", "red_flag_bleeding"],
        )
        p3 = await session.emergency(
            trigger="escalate",
            reason="red_flag_bleeding",
        )
        assert (p1, p2, p3) == (True, True, False)
        assert control.played == ["emergency", "emergency"]
    finally:
        session.finish()

    events = read_events(session)
    escalations = [e for e in events if e["kind"] == "escalation"]
    assert len(escalations) == 3
    assert "repeat" not in escalations[0]
    assert escalations[0]["red_flags"] == ["red_flag_breathing"]
    assert escalations[1]["repeat"] is True
    assert escalations[1]["red_flags"] == ["red_flag_breathing", "red_flag_bleeding"]
    assert escalations[2]["repeat"] is True
    assert "red_flags" not in escalations[2]

    outcome = [e for e in events if e["kind"] == "outcome"][0]
    assert "emergency" in outcome["flags"]
    assert outcome["escalations"] == [
        {"reason": "red_flag_breathing", "urgency": "emergency", "trigger": "matcher"},
        {"reason": "red_flag_breathing", "urgency": "emergency", "trigger": "triage"},
        {"reason": "red_flag_bleeding", "urgency": "emergency", "trigger": "escalate"},
    ]


async def test_triage_then_matcher_and_escalate_plays_once(tmp_path: Path) -> None:
    control = FakeControl()
    session = make_session(tmp_path, control=control)
    try:
        p1 = await session.emergency(
            trigger="triage",
            reason="red_flag_trauma",
            red_flags=["red_flag_trauma"],
        )
        p2 = await session.emergency(
            trigger="matcher",
            reason="red_flag_trauma",
            red_flags=["red_flag_trauma"],
        )
        p3 = await session.emergency(
            trigger="escalate",
            reason="red_flag_trauma",
        )
        assert (p1, p2, p3) == (True, False, False)
        assert control.played == ["emergency"]
    finally:
        session.finish()

    escalations = [e for e in read_events(session) if e["kind"] == "escalation"]
    assert ["repeat" in e for e in escalations] == [False, True, True]


async def test_matcher_twice_plays_once_and_later_escalate_plays_second(tmp_path: Path) -> None:
    control = FakeControl()
    session = make_session(tmp_path, control=control)
    try:
        p1 = await session.emergency(
            trigger="matcher",
            reason="red_flag_swelling_fever",
            red_flags=["red_flag_swelling_fever"],
        )
        p2 = await session.emergency(
            trigger="matcher",
            reason="red_flag_swelling_fever",
            red_flags=["red_flag_swelling_fever"],
        )
        assert (p1, p2) == (True, False)
        assert control.played == ["emergency"]

        # Because the sole playback so far came from the matcher, a later escalate plays once more.
        p3 = await session.emergency(
            trigger="escalate",
            reason="red_flag_swelling_fever",
        )
        p4 = await session.emergency(
            trigger="triage",
            reason="red_flag_swelling_fever",
            red_flags=["red_flag_swelling_fever"],
        )
        assert (p3, p4) == (True, False)
        assert control.played == ["emergency", "emergency"]
    finally:
        session.finish()


async def test_emergency_with_control_none_keeps_same_bookkeeping(tmp_path: Path) -> None:
    session = make_session(tmp_path, control=None)
    try:
        assert await session.emergency(trigger="matcher", reason="red_flag_bleeding") is True
        assert await session.emergency(trigger="matcher", reason="red_flag_bleeding") is False
        assert await session.emergency(trigger="triage", reason="red_flag_bleeding") is True
        assert await session.emergency(trigger="escalate", reason="red_flag_bleeding") is False
    finally:
        session.finish()

    events = read_events(session)
    escalations = [e for e in events if e["kind"] == "escalation"]
    assert len(escalations) == 4
    assert [e.get("repeat", False) for e in escalations] == [False, True, True, True]
    outcome = [e for e in events if e["kind"] == "outcome"][0]
    assert outcome["flags"] == ["emergency"]


async def test_raising_play_logs_voice_error_and_carries_on(tmp_path: Path) -> None:
    control = FakeControl(play_error=RuntimeError("audio device failed"))
    session = make_session(tmp_path, control=control)
    try:
        played = await session.emergency(
            trigger="triage",
            reason="red_flag_breathing",
            red_flags=["red_flag_breathing"],
        )
        assert played is False
        assert control.played == []
    finally:
        session.finish()

    events = read_events(session)
    voice_errors = [e for e in events if e["kind"] == "voice_error"]
    assert len(voice_errors) == 1
    assert "audio device failed" in voice_errors[0]["error"]
    escalations = [e for e in events if e["kind"] == "escalation"]
    assert len(escalations) == 1
    assert escalations[0]["reason"] == "red_flag_breathing"
    outcome = [e for e in events if e["kind"] == "outcome"][0]
    assert "emergency" in outcome["flags"]


def test_non_emergency_escalation_and_record_triage_order(tmp_path: Path) -> None:
    control = FakeControl()
    session = make_session(tmp_path, control=control)
    try:
        session.escalation(reason="wants_human", urgency="routine")
        assert control.played == []

        # Swelling alone or fever alone is not a red flag.
        assert (
            session.record_triage(
                {
                    "pain": True,
                    "swelling": True,
                    "fever": False,
                    "breathing_difficulty": False,
                    "trauma": False,
                    "heavy_bleeding": False,
                }
            )
            == []
        )
        assert session.triage == {
            "pain": True,
            "swelling": True,
            "fever": False,
            "breathing_difficulty": False,
            "trauma": False,
            "heavy_bleeding": False,
        }

        # All four red flags together come back in the exact contract §6.2 order.
        flags = session.record_triage(
            {
                "pain": True,
                "swelling": True,
                "fever": True,
                "breathing_difficulty": True,
                "trauma": True,
                "heavy_bleeding": True,
            }
        )
        assert flags == [
            "red_flag_breathing",
            "red_flag_swelling_fever",
            "red_flag_trauma",
            "red_flag_bleeding",
        ]
    finally:
        session.finish()

    events = read_events(session)
    triage_events = [e for e in events if e["kind"] == "triage"]
    assert len(triage_events) == 2
    assert triage_events[0]["red_flags"] == []
    assert triage_events[1]["red_flags"] == [
        "red_flag_breathing",
        "red_flag_swelling_fever",
        "red_flag_trauma",
        "red_flag_bleeding",
    ]
    assert all(field in triage_events[1] for field in ("pain", "swelling", "fever"))

    outcome = [e for e in events if e["kind"] == "outcome"][0]
    assert outcome["flags"] == []
    assert outcome["escalations"] == [
        {"reason": "wants_human", "urgency": "routine", "trigger": "escalate"}
    ]
    assert outcome["no_action_reason"] == "out_of_scope"


async def test_failed_playback_does_not_use_up_the_budget(tmp_path: Path) -> None:
    control = FakeControl(play_error=RuntimeError("clip missing"))
    session = make_session(tmp_path, control=control)
    try:
        assert await session.emergency(trigger="triage", reason="red_flag_breathing") is False
        control._play_error = None  # the transport recovers
        assert await session.emergency(trigger="escalate", reason="red_flag_breathing") is True
        assert control.played == ["emergency"]
    finally:
        session.finish()

    outcome = [e for e in read_events(session) if e["kind"] == "outcome"][0]
    # A failed clip does not end the call, so it is not a technical failure (§5.7 rule 1).
    assert outcome["no_action_reason"] == "emergency_referred"
