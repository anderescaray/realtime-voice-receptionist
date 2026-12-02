"""Tests for CallSession.finish(), outcome events, derived reasons and flags (§5.7, §8)."""

from __future__ import annotations

from pathlib import Path

from app.session import OUTCOME_FLAGS, PROVISIONAL_PATIENT_ID
from app.spoken import spoken_datetime
from engine.store import Booking, NewPatient, open_db
from tests.session_fixtures import (
    anchor_now,
    build_seeded_db,
    find_bookable_slot,
    find_patient_id,
    make_session,
    read_events,
)


def _outcome(session) -> dict:
    events = read_events(session)
    outcomes = [e for e in events if e["kind"] == "outcome"]
    assert len(outcomes) == 1
    return outcomes[0]


def test_derived_technical_failure_variants(tmp_path: Path) -> None:
    for idx, (kind, payload) in enumerate(
        [
            (
                "provider_error",
                {"provider": "deepgram", "category": "unavailable", "detail": "503"},
            ),
            ("voice_unresponsive", {"guard_firings": 4}),
            ("voice_error", {"error": "boom"}),
            ("voice_unavailable", {"voice": "openai"}),
        ]
    ):
        session = make_session(tmp_path, call_id=f"tech_{idx}")
        session.log(kind, **payload)
        session.finish()
        out = _outcome(session)
        assert out["result"] == "no_action"
        assert out["no_action_reason"] == "technical_failure"
        assert out["derived"] is True


async def test_derived_emergency_referred(tmp_path: Path) -> None:
    session = make_session(tmp_path, call_id="emer_01")
    await session.emergency(trigger="matcher", reason="red_flag_breathing")
    session.finish()
    out = _outcome(session)
    assert out["no_action_reason"] == "emergency_referred"
    assert out["derived"] is True
    assert out["flags"] == ["emergency"]


def test_derived_message_taken_and_urgent_flag(tmp_path: Path) -> None:
    session = make_session(tmp_path, call_id="msg_01")
    session.note_message("m_01020304", urgent=True)
    session.finish()
    out = _outcome(session)
    assert out["no_action_reason"] == "message_taken"
    assert out["derived"] is True
    assert out["flags"] == ["urgent_callback"]

    session_routine = make_session(tmp_path, call_id="msg_02")
    session_routine.note_message("m_05060708", urgent=False)
    session_routine.finish()
    out_r = _outcome(session_routine)
    assert out_r["no_action_reason"] == "message_taken"
    assert out_r["flags"] == []


def test_derived_caller_hung_up_discards_pending_without_saving(tmp_path: Path) -> None:
    db_path = build_seeded_db(tmp_path)
    now = anchor_now()
    session = make_session(tmp_path, db_path=db_path, now=now, call_id="hang_01")
    pid = find_patient_id(session.db)
    session.identify(pid)
    slot = find_bookable_slot(session.db, now=now, treatment="checkup", patient_id=pid)
    before_appts = session.db.execute("SELECT COUNT(*) FROM appointments").fetchone()[0]
    before_changes = session.db.execute("SELECT COUNT(*) FROM changes").fetchone()[0]

    session.stage_booking(
        Booking(
            patient_id=pid,
            practitioner_id=slot.practitioner_id,
            treatment=slot.treatment,
            start=slot.start,
            end=slot.end,
        )
    )
    session.finish()

    events = read_events(session)
    kinds = [e["kind"] for e in events]
    assert kinds[-3:] == ["discarded", "outcome", "call_ended"]
    discarded = [e for e in events if e["kind"] == "discarded"][0]
    assert discarded["by"] == "finish"
    out = _outcome(session)
    assert out["result"] == "no_action"
    assert out["no_action_reason"] == "caller_hung_up"
    assert out["derived"] is True

    check_conn = open_db(db_path)
    try:
        assert check_conn.execute("SELECT COUNT(*) FROM appointments").fetchone()[0] == before_appts
        assert check_conn.execute("SELECT COUNT(*) FROM changes").fetchone()[0] == before_changes
    finally:
        check_conn.close()


async def test_derived_caller_declined(tmp_path: Path) -> None:
    db_path = build_seeded_db(tmp_path)
    now = anchor_now()
    session = make_session(tmp_path, db_path=db_path, now=now, call_id="decl_01")
    pid = find_patient_id(session.db)
    session.identify(pid)
    slot = find_bookable_slot(session.db, now=now, treatment="checkup", patient_id=pid)
    session.stage_booking(
        Booking(
            patient_id=pid,
            practitioner_id=slot.practitioner_id,
            treatment=slot.treatment,
            start=slot.start,
            end=slot.end,
        )
    )
    session.log("transcript", role="caller", text="no")
    await session.confirm()
    session.log("transcript", role="caller", text="no, cancela")
    res = await session.confirm()
    assert res["discarded"] is True

    session.finish()
    out = _outcome(session)
    assert out["no_action_reason"] == "caller_declined"
    assert out["derived"] is True


def test_derived_not_identified_search_empty_info_only_and_out_of_scope(tmp_path: Path) -> None:
    # not_identified: find_patient noted and nobody identified.
    s_not_id = make_session(tmp_path, call_id="nid_01")
    s_not_id.note("find_patient")
    s_not_id.finish()
    assert _outcome(s_not_id)["no_action_reason"] == "not_identified"

    # If someone WAS identified, find_patient alone does not produce not_identified.
    s_id = make_session(tmp_path, call_id="nid_02")
    s_id.note("find_patient")
    s_id.identify("p_test_01")
    s_id.finish()
    assert _outcome(s_id)["no_action_reason"] == "out_of_scope"

    # no_suitable_slot
    s_empty = make_session(tmp_path, call_id="empty_01")
    s_empty.note("search_empty")
    s_empty.finish()
    assert _outcome(s_empty)["no_action_reason"] == "no_suitable_slot"

    # info_only
    s_info = make_session(tmp_path, call_id="info_01")
    s_info.note("clinic_info")
    s_info.finish()
    assert _outcome(s_info)["no_action_reason"] == "info_only"

    # out_of_scope
    s_oos = make_session(tmp_path, call_id="oos_01")
    s_oos.finish()
    out_oos = _outcome(s_oos)
    assert out_oos["no_action_reason"] == "out_of_scope"
    assert out_oos["derived"] is True


async def test_derived_reason_priority_order(tmp_path: Path) -> None:
    db_path = build_seeded_db(tmp_path)
    now = anchor_now()

    # 1 > 2: technical_failure beats emergency_referred.
    s12 = make_session(tmp_path, call_id="p_1_2")
    await s12.emergency(trigger="triage", reason="red_flag_breathing")
    s12.log("provider_error", provider="anthropic", category="unavailable", detail="500")
    s12.finish()
    assert _outcome(s12)["no_action_reason"] == "technical_failure"

    # 2 > 3: emergency_referred beats message_taken.
    s23 = make_session(tmp_path, call_id="p_2_3")
    s23.note_message("m_01", urgent=True)
    await s23.emergency(trigger="matcher", reason="red_flag_bleeding")
    s23.finish()
    assert _outcome(s23)["no_action_reason"] == "emergency_referred"

    # 3 > 4: message_taken beats caller_hung_up.
    s34 = make_session(tmp_path, db_path=db_path, now=now, call_id="p_3_4")
    pid = find_patient_id(s34.db)
    slot = find_bookable_slot(s34.db, now=now, treatment="checkup", patient_id=pid)
    s34.stage_booking(
        Booking(
            patient_id=pid,
            practitioner_id=slot.practitioner_id,
            treatment=slot.treatment,
            start=slot.start,
            end=slot.end,
        )
    )
    s34.note_message("m_02", urgent=False)
    s34.finish()
    assert _outcome(s34)["no_action_reason"] == "message_taken"

    # 4 > 5: caller_hung_up beats caller_declined.
    s45 = make_session(tmp_path, db_path=db_path, now=now, call_id="p_4_5")
    s45.stage_booking(
        Booking(
            patient_id=pid,
            practitioner_id=slot.practitioner_id,
            treatment=slot.treatment,
            start=slot.start,
            end=slot.end,
        )
    )
    s45.log("transcript", role="caller", text="no")
    await s45.confirm()
    s45.log("transcript", role="caller", text="no")
    await s45.confirm()
    s45.stage_booking(
        Booking(
            patient_id=pid,
            practitioner_id=slot.practitioner_id,
            treatment=slot.treatment,
            start=slot.start,
            end=slot.end,
        )
    )
    s45.finish()
    assert _outcome(s45)["no_action_reason"] == "caller_hung_up"

    # 5 > 6: caller_declined beats not_identified.
    s56 = make_session(tmp_path, db_path=db_path, now=now, call_id="p_5_6")
    s56.note("find_patient")
    s56.stage_register(
        NewPatient(
            first="Pablo",
            last1="Cortés",
            last2=None,
            dob="1985-02-10",
            phone="+442079460844",
        )
    )
    s56.log("transcript", role="caller", text="no")
    await s56.confirm()
    s56.log("transcript", role="caller", text="no")
    await s56.confirm()
    s56.finish()
    assert _outcome(s56)["no_action_reason"] == "caller_declined"

    # 6 > 7: not_identified beats no_suitable_slot.
    s67 = make_session(tmp_path, call_id="p_6_7")
    s67.note("search_empty")
    s67.note("find_patient")
    s67.finish()
    assert _outcome(s67)["no_action_reason"] == "not_identified"

    # 7 > 8: no_suitable_slot beats info_only.
    s78 = make_session(tmp_path, call_id="p_7_8")
    s78.note("clinic_info")
    s78.note("search_empty")
    s78.finish()
    assert _outcome(s78)["no_action_reason"] == "no_suitable_slot"


def test_recorded_reason_wins_with_derived_false_and_finish_is_once(tmp_path: Path) -> None:
    session = make_session(tmp_path, call_id="rec_01")
    session.note("clinic_info")
    session.log("provider_error", provider="deepgram", category="quota", detail="429 quota")
    session.record_no_action("info_only")
    session.record_no_action("no_suitable_slot")  # last one wins

    session.finish()
    session.finish()

    events = read_events(session)
    assert [e["kind"] for e in events].count("outcome") == 1
    assert [e["kind"] for e in events].count("call_ended") == 1
    assert [e["kind"] for e in events][-2:] == ["outcome", "call_ended"]

    out = _outcome(session)
    assert out["result"] == "no_action"
    assert out["no_action_reason"] == "no_suitable_slot"
    assert out["derived"] is False
    assert out["flags"] == ["provider_quota"]


def test_brain_error_and_non_quota_provider_error_flags(tmp_path: Path) -> None:
    s1 = make_session(tmp_path, call_id="flg_01")
    s1.log("brain_reply", say="Vale", phrase=None, secs=0.4)
    s1.log("provider_error", provider="deepgram", category="unavailable", detail="timeout")
    s1.finish()
    assert _outcome(s1)["flags"] == []

    s2 = make_session(tmp_path, call_id="flg_02")
    s2.log("brain_error", error="timeout")
    s2.finish()
    assert _outcome(s2)["flags"] == ["brain_error"]


async def test_changed_outcome_flattens_change_ids_and_sorts_flags(tmp_path: Path) -> None:
    db_path = build_seeded_db(tmp_path)
    now = anchor_now()
    session = make_session(tmp_path, db_path=db_path, now=now, call_id="chg_01")
    assert session.has_saved() is False

    # Save 1: register_book (2 change ids).
    session.stage_register(
        NewPatient(
            first="Nora",
            last1="Sánchez",
            last2=None,
            dob="1990-06-15",
            phone="+442079460855",
        )
    )
    slot1 = find_bookable_slot(session.db, now=now, treatment="checkup")
    session.stage_booking(
        Booking(
            patient_id=PROVISIONAL_PATIENT_ID,
            practitioner_id=slot1.practitioner_id,
            treatment=slot1.treatment,
            start=slot1.start,
            end=slot1.end,
        )
    )
    session.log(
        "transcript",
        role="agent",
        text=f"Cita el {spoken_datetime(slot1.start, 'es')}.",
    )
    session.log("transcript", role="caller", text="sí")
    r1 = await session.confirm()
    assert r1["ok"] is True
    assert session.has_saved() is True

    # Save 2: second booking for the newly registered real patient id (1 more change id),
    # with no agent read-back so readback_mismatch flag also triggers.
    real_pid = r1["patient_id"]
    slot2 = find_bookable_slot(session.db, now=now, treatment="cleaning", patient_id=real_pid)
    session.stage_booking(
        Booking(
            patient_id=real_pid,
            practitioner_id=slot2.practitioner_id,
            treatment=slot2.treatment,
            start=slot2.start,
            end=slot2.end,
        )
    )
    session.log("transcript", role="caller", text="sí")
    r2 = await session.confirm()
    assert r2["ok"] is True

    # Trigger several flags in unsorted order and verify sorting + closed vocabulary.
    session.log("provider_error", provider="google", category="quota", detail="429 quota")
    session.log("provider_error", provider="google", category="auth", detail="401")
    session.log("voice_unresponsive", guard_firings=4)
    session.log("call_cap_reached", secs=300)
    session.log("brain_reply", say="Lo siento", phrase=None, secs=12.0, error="brain_unavailable")
    session.note_message("m_urgent_01", urgent=True)
    await session.emergency(trigger="escalate", reason="red_flag_trauma")

    session.finish()
    session.finish()

    out = _outcome(session)
    assert out["result"] == "changed"
    assert "no_action_reason" not in out
    assert out["derived"] is False
    assert len(out["changes"]) == 3
    assert out["changes"] == sorted(out["changes"])
    assert out["flags"] == sorted(out["flags"])
    assert set(out["flags"]).issubset(OUTCOME_FLAGS)
    assert out["flags"] == [
        "brain_error",
        "call_cap",
        "emergency",
        "provider_quota",
        "readback_mismatch",
        "urgent_callback",
        "voice_unresponsive",
    ]
