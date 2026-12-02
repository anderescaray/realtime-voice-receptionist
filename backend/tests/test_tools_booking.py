"""Tests for diary tools: search, book, move, cancel, confirm_pending, discard_pending."""

from __future__ import annotations

import re
from datetime import datetime, timedelta
from pathlib import Path

from app.spoken import iso, spoken_datetime
from engine.slots import MADRID, Slot, search_slots
from engine.store import open_db
from tests.tools_fixtures import (
    TRIAGE_NO_FLAGS,
    anchor_now,
    build_seeded_db,
    find_bookable_slot,
    find_free_practitioner,
    find_patient_id,
    find_patient_with_future_appointment,
    find_practitioner_for,
    find_practitioner_without,
    find_two_patient_ids,
    find_working_urgency_now,
    insert_appointment,
    insert_patient,
    invoke,
    make_session,
    read_events,
)

_SLOT_ID_RE = re.compile(r"^s_[0-9a-f]{8}$")


async def test_search_availability_happy_path_and_refusals(tmp_path: Path) -> None:
    db_path = build_seeded_db(tmp_path)
    now = anchor_now()
    session = make_session(tmp_path, db_path=db_path, now=now, language="es")
    try:
        res = await invoke(session, "search_availability", {"treatment": "cleaning"})
        assert res["ok"] is True
        assert 1 <= len(res["slots"]) <= 5
        assert isinstance(res["blocked"], list)
        assert res["window_start"] == (now.date() + timedelta(days=1)).isoformat()
        assert (
            res["window_end"]
            == (now.date() + timedelta(days=session.settings.horizon_days)).isoformat()
        )

        for slot in res["slots"]:
            assert _SLOT_ID_RE.fullmatch(slot["slot_id"])
            assert slot["slot_id"] in session.slots_offered
            assert slot["treatment"] == "cleaning"
            assert isinstance(slot["practitioner_name"], str) and slot["practitioner_name"]
            assert slot["same_day"] is False
            assert set(slot["start"]) == {"iso", "spoken"}
            assert set(slot["end"]) == {"iso", "spoken"}

        # unknown_treatment (both bogus string and empty string).
        for bad_t in ("whitening", ""):
            r_t = await invoke(session, "search_availability", {"treatment": bad_t})
            assert r_t["ok"] is False
            assert r_t["error"] == "unknown_treatment"

        # unknown_practitioner.
        r_p = await invoke(
            session,
            "search_availability",
            {"treatment": "checkup", "practitioner_id": "d_nonexistent"},
        )
        assert r_p["ok"] is False
        assert r_p["error"] == "unknown_practitioner"

        # treatment_mismatch (practitioner who does not perform extraction).
        no_extract = find_practitioner_without(session.db, "extraction")
        r_mm = await invoke(
            session,
            "search_availability",
            {"treatment": "extraction", "practitioner_id": no_extract},
        )
        assert r_mm["ok"] is False
        assert r_mm["error"] == "treatment_mismatch"

        # bad_range cases.
        today_s = now.date().isoformat()
        tomorrow_s = (now.date() + timedelta(days=1)).isoformat()
        day3_s = (now.date() + timedelta(days=3)).isoformat()
        yesterday_s = (now.date() - timedelta(days=1)).isoformat()

        for bad_args in (
            {"treatment": "checkup", "after": "not-a-date"},
            {"treatment": "checkup", "before": "2026-02-30"},
            {"treatment": "checkup", "after": day3_s, "before": tomorrow_s},
            {"treatment": "checkup", "before": today_s},  # before tomorrow's window start
            {"treatment": "checkup", "part_of_day": "evening"},
            {"treatment": "urgency", "before": yesterday_s},
        ):
            r_br = await invoke(session, "search_availability", bad_args)
            assert r_br["ok"] is False
            assert r_br["error"] == "bad_range", f"expected bad_range for {bad_args}, got {r_br}"

        # triage_required for urgency without record_triage.
        r_tr = await invoke(session, "search_availability", {"treatment": "urgency"})
        assert r_tr["ok"] is False
        assert r_tr["error"] == "triage_required"

        # Empty search (after past horizon) notes search_empty -> no_suitable_slot outcome.
        far_future = (now.date() + timedelta(days=session.settings.horizon_days + 5)).isoformat()
        r_empty = await invoke(
            session, "search_availability", {"treatment": "checkup", "after": far_future}
        )
        assert r_empty["ok"] is True
        assert r_empty["slots"] == []
        assert r_empty["blocked"]
    finally:
        session.finish()

    outcome = [e for e in read_events(session) if e["kind"] == "outcome"][0]
    assert outcome["no_action_reason"] == "no_suitable_slot"
    assert outcome["derived"] is True


async def test_book_slot_not_offered_and_cross_session_slot_refused(tmp_path: Path) -> None:
    db_path = build_seeded_db(tmp_path)
    now = anchor_now()
    s1 = make_session(tmp_path, db_path=db_path, now=now, call_id="call_a000001")
    s2 = make_session(tmp_path, db_path=db_path, now=now, call_id="call_b000002")
    try:
        pid1, pid2 = find_two_patient_ids(s1.db)

        # not_identified and wrong_patient.
        r_ni = await invoke(
            s1, "book", {"slot_id": "s_deadbeef", "patient_id": pid1, "treatment": "checkup"}
        )
        assert r_ni["ok"] is False and r_ni["error"] == "not_identified"

        s1.identify(pid1)
        r_wp = await invoke(
            s1, "book", {"slot_id": "s_deadbeef", "patient_id": pid2, "treatment": "checkup"}
        )
        assert r_wp["ok"] is False and r_wp["error"] == "wrong_patient"

        # Made-up slot_id -> slot_not_offered.
        r_fake = await invoke(
            s1, "book", {"slot_id": "s_deadbeef", "patient_id": pid1, "treatment": "checkup"}
        )
        assert r_fake["ok"] is False and r_fake["error"] == "slot_not_offered"

        # Slot offered in s2 must be refused in s1.
        s2_search = await invoke(s2, "search_availability", {"treatment": "checkup"})
        assert s2_search["ok"] is True and s2_search["slots"]
        s2_slot_id = s2_search["slots"][0]["slot_id"]

        r_cross = await invoke(
            s1, "book", {"slot_id": s2_slot_id, "patient_id": pid1, "treatment": "checkup"}
        )
        assert r_cross["ok"] is False and r_cross["error"] == "slot_not_offered"

        # treatment_mismatch on a real slot offered in s1.
        s1_search = await invoke(s1, "search_availability", {"treatment": "checkup"})
        s1_slot_id = s1_search["slots"][0]["slot_id"]
        r_mm = await invoke(
            s1, "book", {"slot_id": s1_slot_id, "patient_id": pid1, "treatment": "cleaning"}
        )
        assert r_mm["ok"] is False and r_mm["error"] == "treatment_mismatch"
    finally:
        s1.finish()
        s2.finish()


async def test_book_same_day_refused_for_non_urgency(tmp_path: Path) -> None:
    db_path = build_seeded_db(tmp_path)
    now = anchor_now(hour=9, minute=0)
    session = make_session(tmp_path, db_path=db_path, now=now)
    try:
        pid = find_patient_id(session.db)
        session.identify(pid)
        prac = find_practitioner_for(session.db, "checkup")
        same_day_start = now + timedelta(hours=3)
        same_day_slot = Slot(
            practitioner_id=prac,
            treatment="checkup",
            start=same_day_start,
            end=same_day_start + timedelta(minutes=30),
            same_day=True,
        )
        sid = session.offer_slot(same_day_slot)

        res = await invoke(
            session, "book", {"slot_id": sid, "patient_id": pid, "treatment": "checkup"}
        )
        assert res["ok"] is False
        assert res["error"] == "same_day"
    finally:
        session.finish()


async def test_book_urgency_same_day_lead_time_and_flag(tmp_path: Path) -> None:
    db_path = build_seeded_db(tmp_path)
    probe = open_db(db_path)
    try:
        call_now, prac = find_working_urgency_now(probe)
    finally:
        probe.close()

    session = make_session(tmp_path, db_path=db_path, now=call_now, language="es")
    try:
        pid = "tp_urg_1"
        insert_patient(
            session.db,
            patient_id=pid,
            first_name="Alicia",
            last_name1="Roldán",
            dob="1987-06-11",
            phone="+442079460961",
        )
        session.identify(pid)

        # Directly offering an urgency slot without triage -> triage_required.
        today = call_now.date()
        too_soon_start = call_now + timedelta(minutes=60)
        too_soon_sid = session.offer_slot(
            Slot(
                practitioner_id=prac,
                treatment="urgency",
                start=too_soon_start,
                end=too_soon_start + timedelta(minutes=30),
                same_day=True,
            )
        )
        r_tr = await invoke(
            session, "book", {"slot_id": too_soon_sid, "patient_id": pid, "treatment": "urgency"}
        )
        assert r_tr["ok"] is False and r_tr["error"] == "triage_required"

        # Record clean triage -> now < 120 min fails with too_soon.
        tr_ok = await invoke(session, "record_triage", TRIAGE_NO_FLAGS)
        assert tr_ok["ok"] is True and tr_ok["red_flags"] == []

        r_soon = await invoke(
            session, "book", {"slot_id": too_soon_sid, "patient_id": pid, "treatment": "urgency"}
        )
        assert r_soon["ok"] is False and r_soon["error"] == "too_soon"

        # Search same-day urgency slots (all are ≥ 120 min ahead) and book one.
        search = await invoke(
            session,
            "search_availability",
            {
                "treatment": "urgency",
                "practitioner_id": prac,
                "after": today.isoformat(),
                "before": today.isoformat(),
            },
        )
        assert search["ok"] is True and search["slots"]
        slot = search["slots"][0]
        assert slot["same_day"] is True

        booked = await invoke(
            session,
            "book",
            {"slot_id": slot["slot_id"], "patient_id": pid, "treatment": "urgency"},
        )
        assert booked["ok"] is True
        assert booked["change"] == "book"

        session.log(
            "transcript", role="agent", text=f"Cita de urgencia el {slot['start']['spoken']}."
        )
        session.log("transcript", role="caller", text="sí, por favor")
        saved = await invoke(session, "confirm_pending", {})
        assert saved["ok"] is True
        appt_id = saved["appointment_id"]

        row = session.db.execute(
            "SELECT same_day_urgent FROM appointments WHERE appointment_id = ?", (appt_id,)
        ).fetchone()
        assert row is not None and int(row["same_day_urgent"]) == 1
    finally:
        session.finish()

    outcome = [e for e in read_events(session) if e["kind"] == "outcome"][0]
    assert outcome["result"] == "changed"
    assert "same_day_urgent" in outcome["flags"]


async def test_book_pending_exists_slot_taken_and_patient_overlap(tmp_path: Path) -> None:
    db_path = build_seeded_db(tmp_path)
    now = anchor_now()
    session = make_session(tmp_path, db_path=db_path, now=now)
    try:
        pid1, pid2 = "tp_race_1", "tp_race_2"
        insert_patient(
            session.db,
            patient_id=pid1,
            first_name="Celia",
            last_name1="Vidal",
            dob="1983-05-05",
            phone="+442079460962",
        )
        insert_patient(
            session.db,
            patient_id=pid2,
            first_name="Raúl",
            last_name1="Mora",
            dob="1984-07-07",
            phone="+442079460963",
        )
        session.identify(pid1)

        search = await invoke(session, "search_availability", {"treatment": "checkup"})
        assert search["ok"] is True and len(search["slots"]) >= 2
        s_a, s_b = search["slots"][0], search["slots"][1]

        # Stage first booking, then second book -> pending_exists.
        r1 = await invoke(
            session, "book", {"slot_id": s_a["slot_id"], "patient_id": pid1, "treatment": "checkup"}
        )
        assert r1["ok"] is True
        r_pend = await invoke(
            session, "book", {"slot_id": s_b["slot_id"], "patient_id": pid1, "treatment": "checkup"}
        )
        assert r_pend["ok"] is False and r_pend["error"] == "pending_exists"

        # Discard so we can test live slot_taken and patient_overlap.
        disc = await invoke(session, "discard_pending", {})
        assert disc == {"ok": True, "discarded": "book"}

        # A second connection books s_a for pid2 after the offer -> slot_taken.
        offered_a = session.slots_offered[s_a["slot_id"]]
        conn2 = open_db(db_path)
        try:
            insert_appointment(
                conn2,
                appointment_id="a_race_taken",
                patient_id=pid2,
                practitioner_id=offered_a.practitioner_id,
                treatment_id=offered_a.treatment,
                start=offered_a.start,
                end=offered_a.end,
            )
        finally:
            conn2.close()

        r_taken = await invoke(
            session, "book", {"slot_id": s_a["slot_id"], "patient_id": pid1, "treatment": "checkup"}
        )
        assert r_taken["ok"] is False and r_taken["error"] == "slot_taken"

        # Insert an overlapping appointment for pid1 with another practitioner -> patient_overlap.
        offered_b = session.slots_offered[s_b["slot_id"]]
        conn3 = open_db(db_path)
        try:
            other_prac = find_free_practitioner(
                conn3,
                start=offered_b.start,
                end=offered_b.end,
                exclude=offered_b.practitioner_id,
            )
            insert_appointment(
                conn3,
                appointment_id="a_race_overlap",
                patient_id=pid1,
                practitioner_id=other_prac,
                treatment_id="checkup",
                start=offered_b.start,
                end=offered_b.end,
            )
        finally:
            conn3.close()

        r_ov = await invoke(
            session, "book", {"slot_id": s_b["slot_id"], "patient_id": pid1, "treatment": "checkup"}
        )
        assert r_ov["ok"] is False and r_ov["error"] == "patient_overlap"
    finally:
        session.finish()


async def test_book_full_flow_and_no_caller_reply_and_discard(tmp_path: Path) -> None:
    db_path = build_seeded_db(tmp_path)
    now = anchor_now()
    session = make_session(tmp_path, db_path=db_path, now=now, language="es")
    try:
        pid = find_patient_id(session.db)
        session.identify(pid)

        # discard_pending with nothing staged -> nothing_pending.
        r_empty_disc = await invoke(session, "discard_pending", {})
        assert r_empty_disc["ok"] is False and r_empty_disc["error"] == "nothing_pending"

        search = await invoke(session, "search_availability", {"treatment": "checkup"})
        slot = search["slots"][0]

        staged = await invoke(
            session,
            "book",
            {"slot_id": slot["slot_id"], "patient_id": pid, "treatment": "checkup"},
        )
        assert staged["ok"] is True

        # confirm_pending with no caller reply -> no_caller_reply (stays pending).
        r_no_rep = await invoke(session, "confirm_pending", {})
        assert r_no_rep["ok"] is False and r_no_rep["error"] == "no_caller_reply"
        assert session.pending is not None

        # Discard, then confirm -> nothing_pending.
        disc = await invoke(session, "discard_pending", {})
        assert disc == {"ok": True, "discarded": "book"}
        r_nothing = await invoke(session, "confirm_pending", {})
        assert r_nothing["ok"] is False and r_nothing["error"] == "nothing_pending"

        # Re-stage, read back, caller says "sí", confirm -> saved!
        staged2 = await invoke(
            session,
            "book",
            {"slot_id": slot["slot_id"], "patient_id": pid, "treatment": "checkup"},
        )
        assert staged2["ok"] is True
        session.log("transcript", role="agent", text=f"Reserva el {slot['start']['spoken']}.")
        session.log("transcript", role="caller", text="sí")

        confirmed = await invoke(session, "confirm_pending", {})
        assert confirmed["ok"] is True
        assert confirmed["change"] == "book"
        assert confirmed["already_saved"] is False
        appt_id = confirmed["appointment_id"]

        row = session.db.execute(
            "SELECT * FROM appointments WHERE appointment_id = ?", (appt_id,)
        ).fetchone()
        assert row is not None
        assert row["patient_id"] == pid
        assert row["status"] == "booked"

        saved_events = [e for e in read_events(session) if e["kind"] == "saved"]
        assert len(saved_events) == 1
        assert saved_events[0]["change"] == "book"
    finally:
        session.finish()


async def test_d19_caller_said_no_through_tools(tmp_path: Path) -> None:
    db_path = build_seeded_db(tmp_path)
    now = anchor_now()

    # Case 1: "no" -> refused, same turn -> refused, "no, mejor no" -> discarded: true.
    s1 = make_session(tmp_path, db_path=db_path, now=now, call_id="d19_case_001")
    try:
        pid = find_patient_id(s1.db)
        s1.identify(pid)
        before_appts = s1.db.execute("SELECT COUNT(*) FROM appointments").fetchone()[0]
        before_changes = s1.db.execute("SELECT COUNT(*) FROM changes").fetchone()[0]

        search = await invoke(s1, "search_availability", {"treatment": "checkup"})
        slot = search["slots"][0]
        staged = await invoke(
            s1, "book", {"slot_id": slot["slot_id"], "patient_id": pid, "treatment": "checkup"}
        )
        assert staged["ok"] is True

        # First "no" -> refused, still pending.
        s1.log("transcript", role="caller", text="no")
        r1 = await invoke(s1, "confirm_pending", {})
        assert r1["ok"] is False
        assert r1["error"] == "caller_said_no"
        assert "discarded" not in r1
        assert s1.pending is not None

        # Second call on the SAME turn -> refused, still pending (does not count as 2nd refusal).
        r_same = await invoke(s1, "confirm_pending", {})
        assert r_same["ok"] is False
        assert r_same["error"] == "caller_said_no"
        assert "discarded" not in r_same
        assert s1.pending is not None

        # New caller turn "no, mejor no" -> discarded: true, nothing saved.
        s1.log("transcript", role="caller", text="no, mejor no")
        r2 = await invoke(s1, "confirm_pending", {})
        assert r2["ok"] is False
        assert r2["error"] == "caller_said_no"
        assert r2.get("discarded") is True
        assert s1.pending is None

        # Later confirm_pending -> nothing_pending.
        r3 = await invoke(s1, "confirm_pending", {})
        assert r3["ok"] is False and r3["error"] == "nothing_pending"

        assert s1.db.execute("SELECT COUNT(*) FROM appointments").fetchone()[0] == before_appts
        assert s1.db.execute("SELECT COUNT(*) FROM changes").fetchone()[0] == before_changes
        discarded = [e for e in read_events(s1) if e["kind"] == "discarded"]
        assert len(discarded) == 1 and discarded[0]["by"] == "said_no"
    finally:
        s1.finish()

    # Case 2: "no", then "sí" -> saved!
    s2 = make_session(tmp_path, db_path=db_path, now=now, call_id="d19_case_002")
    try:
        pid = find_patient_id(s2.db)
        s2.identify(pid)
        search = await invoke(s2, "search_availability", {"treatment": "checkup"})
        slot = search["slots"][0]
        await invoke(
            s2, "book", {"slot_id": slot["slot_id"], "patient_id": pid, "treatment": "checkup"}
        )

        s2.log("transcript", role="caller", text="no")
        r_no = await invoke(s2, "confirm_pending", {})
        assert r_no["ok"] is False and r_no["error"] == "caller_said_no"
        assert s2.pending is not None

        s2.log("transcript", role="agent", text=f"¿Guardo el {slot['start']['spoken']}, sí o no?")
        s2.log("transcript", role="caller", text="sí")
        r_yes = await invoke(s2, "confirm_pending", {})
        assert r_yes["ok"] is True
        assert r_yes["change"] == "book"
    finally:
        s2.finish()


async def test_move_and_cancel_happy_paths(tmp_path: Path) -> None:
    db_path = build_seeded_db(tmp_path)
    now = anchor_now()

    # Happy path 1: move.
    s_move = make_session(tmp_path, db_path=db_path, now=now, call_id="move_ok_001")
    try:
        patient, appt = find_patient_with_future_appointment(s_move.db, now=now)
        pid = str(patient["patient_id"])
        aid = str(appt["appointment_id"])
        treatment = str(appt["treatment_id"])

        s_move.identify(pid)
        listed = await invoke(s_move, "list_appointments", {"patient_id": pid})
        assert listed["ok"] is True

        # If treatment is urgency, record triage first so search_availability works.
        if treatment == "urgency":
            await invoke(s_move, "record_triage", TRIAGE_NO_FLAGS)

        search = await invoke(s_move, "search_availability", {"treatment": treatment})
        assert search["ok"] is True and search["slots"]
        new_slot = search["slots"][0]

        staged = await invoke(
            s_move, "move", {"appointment_id": aid, "slot_id": new_slot["slot_id"]}
        )
        assert staged["ok"] is True
        assert staged["change"] == "move"
        assert "from_start" in staged["summary"]
        assert staged["summary"]["start"] == new_slot["start"]
        assert staged["summary"]["from_start"] == {
            "iso": iso(s_move.appointments_seen[aid].start),
            "spoken": spoken_datetime(s_move.appointments_seen[aid].start, "es"),
        }

        s_move.log("transcript", role="agent", text=f"La movemos al {new_slot['start']['spoken']}.")
        s_move.log("transcript", role="caller", text="sí, vale")
        saved = await invoke(s_move, "confirm_pending", {})
        assert saved["ok"] is True and saved["change"] == "move"

        updated = s_move.db.execute(
            "SELECT practitioner_id, start_utc, status FROM appointments WHERE appointment_id = ?",
            (aid,),
        ).fetchone()
        assert updated is not None
        assert updated["status"] == "booked"
        assert updated["practitioner_id"] == new_slot["practitioner_id"]
    finally:
        s_move.finish()

    # Happy path 2: cancel.
    s_cancel = make_session(tmp_path, db_path=db_path, now=now, call_id="cancel_ok_01")
    try:
        patient, appt = find_patient_with_future_appointment(s_cancel.db, now=now)
        pid = str(patient["patient_id"])
        aid = str(appt["appointment_id"])

        s_cancel.identify(pid)
        await invoke(s_cancel, "list_appointments", {"patient_id": pid})
        staged = await invoke(s_cancel, "cancel", {"appointment_id": aid})
        assert staged["ok"] is True
        assert staged["change"] == "cancel"
        assert staged["summary"]["appointment_id"] == aid
        assert set(staged["summary"]["start"]) == {"iso", "spoken"}

        s_cancel.log(
            "transcript",
            role="agent",
            text=f"Cancelamos la cita del {staged['summary']['start']['spoken']}.",
        )
        s_cancel.log("transcript", role="caller", text="sí")
        saved = await invoke(s_cancel, "confirm_pending", {})
        assert saved["ok"] is True and saved["change"] == "cancel"

        updated = s_cancel.db.execute(
            "SELECT status FROM appointments WHERE appointment_id = ?", (aid,)
        ).fetchone()
        assert updated is not None and updated["status"] == "cancelled"
    finally:
        s_cancel.finish()


async def test_move_and_cancel_refusals(tmp_path: Path) -> None:
    db_path = build_seeded_db(tmp_path)
    now = anchor_now(hour=10, minute=0)
    session = make_session(tmp_path, db_path=db_path, now=now)
    try:
        patient, appt = find_patient_with_future_appointment(session.db, now=now)
        pid1 = str(patient["patient_id"])
        aid = str(appt["appointment_id"])
        other_row = session.db.execute(
            "SELECT patient_id FROM patients WHERE patient_id <> ? ORDER BY patient_id LIMIT 1",
            (pid1,),
        ).fetchone()
        assert other_row is not None
        pid2 = str(other_row["patient_id"])

        # 1. not_identified for both move and cancel.
        assert (await invoke(session, "cancel", {"appointment_id": aid}))[
            "error"
        ] == "not_identified"
        assert (await invoke(session, "move", {"appointment_id": aid, "slot_id": "s_00000001"}))[
            "error"
        ] == "not_identified"

        # 2. appointment_not_seen before list_appointments.
        session.identify(pid1)
        assert (await invoke(session, "cancel", {"appointment_id": aid}))[
            "error"
        ] == "appointment_not_seen"
        assert (await invoke(session, "move", {"appointment_id": aid, "slot_id": "s_00000001"}))[
            "error"
        ] == "appointment_not_seen"

        # List pid1's appointments so `aid` is in appointments_seen.
        await invoke(session, "list_appointments", {"patient_id": pid1})

        # 3. wrong_patient when identified switches to pid2.
        session.identify(pid2)
        assert (await invoke(session, "cancel", {"appointment_id": aid}))[
            "error"
        ] == "wrong_patient"
        assert (await invoke(session, "move", {"appointment_id": aid, "slot_id": "s_00000001"}))[
            "error"
        ] == "wrong_patient"

        # 4. appointment_started: insert an in-progress appointment (started 10 min ago, ends in 20)
        # for a synthetic patient so it cannot collide with seeded appointments.
        started_pid = "tp_started_1"
        insert_patient(
            session.db,
            patient_id=started_pid,
            first_name="Hugo",
            last_name1="Lozano",
            dob="1990-04-04",
            phone="+442079460964",
        )
        session.identify(started_pid)
        started_start = now - timedelta(minutes=10)
        started_end = now + timedelta(minutes=20)
        prac = find_free_practitioner(session.db, start=started_start, end=started_end)
        started_aid = "a_inprogress"
        insert_appointment(
            session.db,
            appointment_id=started_aid,
            patient_id=started_pid,
            practitioner_id=prac,
            treatment_id="checkup",
            start=started_start,
            end=started_end,
        )
        listed_with_started = await invoke(
            session, "list_appointments", {"patient_id": started_pid}
        )
        assert any(a["appointment_id"] == started_aid for a in listed_with_started["appointments"])

        slot = find_bookable_slot(session.db, now=now, treatment="checkup", patient_id=started_pid)
        checkup_sid = session.offer_slot(slot)

        assert (await invoke(session, "cancel", {"appointment_id": started_aid}))[
            "error"
        ] == "appointment_started"
        assert (
            await invoke(session, "move", {"appointment_id": started_aid, "slot_id": checkup_sid})
        )["error"] == "appointment_started"

        # Switch back to pid1 for move-specific refusals on the future appointment `aid`.
        session.identify(pid1)

        # 5. move-specific refusals on the future appointment `aid`.
        assert (await invoke(session, "move", {"appointment_id": aid, "slot_id": "s_unknown9"}))[
            "error"
        ] == "slot_not_offered"

        other_treatment = "cleaning" if str(appt["treatment_id"]) != "cleaning" else "checkup"
        wrong_t_slot = find_bookable_slot(
            session.db, now=now, treatment=other_treatment, patient_id=pid1
        )
        wrong_t_sid = session.offer_slot(wrong_t_slot)
        assert (await invoke(session, "move", {"appointment_id": aid, "slot_id": wrong_t_sid}))[
            "error"
        ] == "treatment_mismatch"

        # same_day refusal on move for a non-urgency appointment.
        appt_treatment = str(appt["treatment_id"])
        if appt_treatment != "urgency":
            sd_start = datetime(now.year, now.month, now.day, 15, 0, tzinfo=MADRID)
            sd_sid = session.offer_slot(
                Slot(
                    practitioner_id=find_practitioner_for(session.db, appt_treatment),
                    treatment=appt_treatment,
                    start=sd_start,
                    end=sd_start + timedelta(minutes=30),
                    same_day=True,
                )
            )
            assert (await invoke(session, "move", {"appointment_id": aid, "slot_id": sd_sid}))[
                "error"
            ] == "same_day"

        # pending_exists on cancel/move while another change is pending.
        good_slots = search_slots(
            session.db,
            now=now,
            treatment=appt_treatment,
            patient_id=pid1,
            exclude_appointment_id=aid,
        ).slots
        assert good_slots
        good_sid = session.offer_slot(good_slots[0])

        assert (await invoke(session, "cancel", {"appointment_id": aid}))["ok"] is True
        assert (await invoke(session, "cancel", {"appointment_id": aid}))[
            "error"
        ] == "pending_exists"
        assert (await invoke(session, "move", {"appointment_id": aid, "slot_id": good_sid}))[
            "error"
        ] == "pending_exists"
    finally:
        session.finish()
