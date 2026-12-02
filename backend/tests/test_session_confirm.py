"""Tests for CallSession.confirm(): reply wait, negatives (D19), races, retry and read-back."""

from __future__ import annotations

import asyncio
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path

from app.session import PROVISIONAL_PATIENT_ID, CallSession
from app.spoken import iso, spoken_datetime
from engine.slots import MADRID, Slot, check_slot, search_slots
from engine.store import (
    Booking,
    Cancel,
    Move,
    NewPatient,
    PendingChange,
    open_db,
    save,
)
from tests.session_fixtures import (
    FAST_SETTINGS,
    FakeControl,
    anchor_now,
    build_seeded_db,
    find_bookable_slot,
    find_future_appointment,
    find_patient_id,
    find_two_patient_ids,
    make_session,
    read_events,
)


def _counts(conn: sqlite3.Connection) -> tuple[int, int, int]:
    patients = conn.execute("SELECT COUNT(*) FROM patients").fetchone()[0]
    appointments = conn.execute("SELECT COUNT(*) FROM appointments").fetchone()[0]
    changes = conn.execute("SELECT COUNT(*) FROM changes").fetchone()[0]
    return int(patients), int(appointments), int(changes)


def _find_same_day_urgency_slot(conn: sqlite3.Connection) -> tuple[datetime, Slot]:
    for day_offset in range(5):
        now = anchor_now(days=day_offset, hour=9, minute=0)
        found = search_slots(
            conn,
            now=now,
            treatment="urgency",
            before=now.date(),
        )
        same_day = [s for s in found.slots if s.same_day]
        if same_day:
            return now, same_day[0]
    raise AssertionError("no same-day urgency slot found in anchor week")


async def test_d19_two_refusals_discard_and_yes_after_one_saves(tmp_path: Path) -> None:
    db_path = build_seeded_db(tmp_path)
    now = anchor_now()
    session = make_session(tmp_path, db_path=db_path, now=now)
    try:
        pid = find_patient_id(session.db)
        session.identify(pid)
        slot = find_bookable_slot(session.db, now=now, treatment="checkup", patient_id=pid)
        before = _counts(session.db)

        # Case 1 (contracts §5.9): "no" -> refused, still pending; repeat on same turn ->
        # still pending; "no, mejor no" -> refused with discarded: true, nothing saved.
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
        r1 = await session.confirm()
        assert r1["ok"] is False
        assert r1["error"] == "caller_said_no"
        assert "discarded" not in r1
        assert "yes-or-no" in r1["message"]
        assert session.pending is not None

        # Second confirm on the same caller turn counts as the same refusal (not a second one).
        r2 = await session.confirm()
        assert r2["ok"] is False
        assert r2["error"] == "caller_said_no"
        assert "discarded" not in r2
        assert session.pending is not None

        # A newer caller turn with a negative triggers the second refusal and discards.
        session.log("transcript", role="caller", text="no, mejor no")
        r3 = await session.confirm()
        assert r3["ok"] is False
        assert r3["error"] == "caller_said_no"
        assert r3["discarded"] is True
        assert "not saved" in r3["message"]
        assert session.pending is None
        assert _counts(session.db) == before

        discarded = [e for e in read_events(session) if e["kind"] == "discarded"]
        assert len(discarded) == 1
        assert discarded[0]["by"] == "said_no"

        r4 = await session.confirm()
        assert r4["ok"] is False
        assert r4["error"] == "nothing_pending"

        # Case 2: "no", then "sí" -> saved.
        session.stage_booking(
            Booking(
                patient_id=pid,
                practitioner_id=slot.practitioner_id,
                treatment=slot.treatment,
                start=slot.start,
                end=slot.end,
            )
        )
        session.log(
            "transcript",
            role="agent",
            text=f"Le reservo el {spoken_datetime(slot.start, 'es')}. ¿Confirmamos?",
        )
        session.log("transcript", role="caller", text="no")
        first_no = await session.confirm()
        assert first_no["ok"] is False
        assert first_no["error"] == "caller_said_no"
        assert session.pending is not None

        session.log("transcript", role="caller", text="sí")
        saved = await session.confirm()
        assert saved["ok"] is True
        assert saved["change"] == "book"
        assert saved["patient_id"] == pid
        assert saved["appointment_id"]
        assert saved["already_saved"] is False
        assert session.pending is None
    finally:
        session.finish()


async def test_no_caller_reply_before_stage_echo_only_and_late_arrival_in_busy(
    tmp_path: Path,
) -> None:
    db_path = build_seeded_db(tmp_path)
    now = anchor_now()
    control = FakeControl()
    session = make_session(tmp_path, db_path=db_path, now=now, control=control)
    try:
        pid = find_patient_id(session.db)
        session.identify(pid)
        slot = find_bookable_slot(session.db, now=now, treatment="checkup", patient_id=pid)

        # A caller turn logged BEFORE staging must not count as a reply.
        session.log("transcript", role="caller", text="sí, claro")
        session.stage_booking(
            Booking(
                patient_id=pid,
                practitioner_id=slot.practitioner_id,
                treatment=slot.treatment,
                start=slot.start,
                end=slot.end,
            )
        )
        res_none = await session.confirm()
        assert res_none["ok"] is False
        assert res_none["error"] == "no_caller_reply"
        assert control.busy_reasons == ["confirm_wait"]
        assert control.active_busy == []

        # An echo transcript after staging must not count either.
        session.log(
            "transcript",
            role="caller",
            text="Le confirmo la cita del martes a las diez",
            echo=True,
        )
        res_echo = await session.confirm()
        assert res_echo["ok"] is False
        assert res_echo["error"] == "no_caller_reply"
        assert control.busy_reasons == ["confirm_wait", "confirm_wait"]

        # A real caller turn arriving ~0.02 s into the wait wakes confirm() inside busy once.
        control.busy_reasons.clear()
        session.log(
            "transcript",
            role="agent",
            text=f"Queda para el {spoken_datetime(slot.start, 'es')}.",
        )

        async def send_delayed_yes() -> None:
            await asyncio.sleep(0.02)
            session.log("transcript", role="caller", text="sí, perfecto")

        sender = asyncio.create_task(send_delayed_yes())
        try:
            res_ok = await session.confirm()
        finally:
            await sender

        assert res_ok["ok"] is True
        assert res_ok["change"] == "book"
        assert control.busy_reasons == ["confirm_wait"]
        assert control.active_busy == []
    finally:
        session.finish()


async def test_slot_taken_race_discards_with_by_race(tmp_path: Path) -> None:
    db_path = build_seeded_db(tmp_path)
    now = anchor_now()
    session = make_session(tmp_path, db_path=db_path, now=now)
    other_conn = open_db(db_path)
    try:
        p1, p2 = find_two_patient_ids(session.db)
        session.identify(p1)
        slot = find_bookable_slot(session.db, now=now, treatment="checkup", patient_id=p1)
        session.stage_booking(
            Booking(
                patient_id=p1,
                practitioner_id=slot.practitioner_id,
                treatment=slot.treatment,
                start=slot.start,
                end=slot.end,
            )
        )
        session.log("transcript", role="caller", text="sí")

        # Another call books the exact same slot before confirm() runs.
        save(
            other_conn,
            PendingChange(
                operation_key="other_call:1",
                call_id="other_call",
                kind="book",
                booking=Booking(
                    patient_id=p2,
                    practitioner_id=slot.practitioner_id,
                    treatment=slot.treatment,
                    start=slot.start,
                    end=slot.end,
                ),
            ),
            now=now,
            saved_utc=now,
        )

        res = await session.confirm()
        assert res["ok"] is False
        assert res["error"] == "slot_taken"
        assert session.pending is None
        discarded = [e for e in read_events(session) if e["kind"] == "discarded"]
        assert len(discarded) == 1
        assert discarded[0]["by"] == "race"
    finally:
        other_conn.close()
        session.finish()


async def test_appointment_not_seen_and_already_registered_races_discard(tmp_path: Path) -> None:
    db_path = build_seeded_db(tmp_path)
    now = anchor_now()
    session = make_session(tmp_path, db_path=db_path, now=now)
    other_conn = open_db(db_path)
    try:
        # 1. appointment_not_seen race on cancel.
        appt = find_future_appointment(session.db, now=now, min_days_ahead=1)
        session.remember_appointment(appt)
        seen = session.appointments_seen[str(appt["appointment_id"])]
        session.identify(seen.patient_id)
        session.stage_cancel(
            Cancel(
                appointment_id=str(appt["appointment_id"]),
                patient_id=seen.patient_id,
                seen_practitioner_id=seen.practitioner_id,
                seen_start=seen.start,
                seen_end=seen.end,
            )
        )
        other_conn.execute(
            "UPDATE appointments SET status = 'cancelled' WHERE appointment_id = ?",
            (str(appt["appointment_id"]),),
        )
        session.log("transcript", role="caller", text="sí")
        r_cancel = await session.confirm()
        assert r_cancel["ok"] is False
        assert r_cancel["error"] == "appointment_not_seen"
        assert session.pending is None

        # 2. already_registered race reverts provisional p_new1 identification.
        new_p = NewPatient(
            first="Clara",
            last1="Molina",
            last2=None,
            dob="1992-03-14",
            phone="+442079460811",
        )
        session.stage_register(new_p)
        assert session.identified == PROVISIONAL_PATIENT_ID
        save(
            other_conn,
            PendingChange(
                operation_key="other_reg:1",
                call_id="other_reg",
                kind="register",
                new_patient=new_p,
                provisional_patient_id=PROVISIONAL_PATIENT_ID,
            ),
            now=now,
            saved_utc=now,
        )
        session.log("transcript", role="caller", text="sí")
        r_reg = await session.confirm()
        assert r_reg["ok"] is False
        assert r_reg["error"] == "already_registered"
        assert session.pending is None
        assert session.identified is None
        discarded = [e for e in read_events(session) if e["kind"] == "discarded"]
        assert [d["by"] for d in discarded] == ["race", "race"]
    finally:
        other_conn.close()
        session.finish()


async def test_store_unavailable_keeps_pending_and_retry_saves(tmp_path: Path) -> None:
    db_path = build_seeded_db(tmp_path)
    now = anchor_now()
    session = make_session(tmp_path, db_path=db_path, now=now)
    holder = open_db(db_path)
    try:
        session.db.execute("PRAGMA busy_timeout=30")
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
        session.log(
            "transcript",
            role="agent",
            text=f"Le reservo el {spoken_datetime(slot.start, 'es')}.",
        )
        session.log("transcript", role="caller", text="sí")

        holder.execute("BEGIN IMMEDIATE")
        try:
            r_busy = await session.confirm()
        finally:
            holder.execute("ROLLBACK")

        assert r_busy["ok"] is False
        assert r_busy["error"] == "store_unavailable"
        assert session.pending is not None
        assert [e for e in read_events(session) if e["kind"] == "discarded"] == []

        # Retrying after the lock releases saves the pending change.
        r_retry = await session.confirm()
        assert r_retry["ok"] is True
        assert r_retry["change"] == "book"
        assert session.pending is None
    finally:
        holder.close()
        session.finish()


async def test_register_then_book_saves_two_changes_and_identifies_real_id(
    tmp_path: Path,
) -> None:
    db_path = build_seeded_db(tmp_path)
    now = anchor_now()
    session = make_session(tmp_path, db_path=db_path, now=now)
    try:
        patient = NewPatient(
            first="Mateo",
            last1="Salas",
            last2="Vidal",
            dob="1987-09-21",
            phone="+442079460822",
        )
        reg = session.stage_register(patient)
        slot = find_bookable_slot(session.db, now=now, treatment="cleaning")
        combo = session.stage_booking(
            Booking(
                patient_id=PROVISIONAL_PATIENT_ID,
                practitioner_id=slot.practitioner_id,
                treatment=slot.treatment,
                start=slot.start,
                end=slot.end,
            )
        )
        assert combo.kind == "register_book"
        assert combo.operation_key == reg.operation_key

        session.log(
            "transcript",
            role="agent",
            text=f"Queda registrado con cita el {spoken_datetime(slot.start, 'es')}.",
        )
        session.log("transcript", role="caller", text="sí, perfecto")

        res = await session.confirm()
        assert res["ok"] is True
        assert res["change"] == "register_book"
        assert res["operation_key"] == combo.operation_key
        assert res["already_saved"] is False
        assert res["patient_id"] != PROVISIONAL_PATIENT_ID
        assert res["appointment_id"]
        assert res["start"] == {
            "iso": iso(slot.start),
            "spoken": spoken_datetime(slot.start, "es"),
        }

        assert session.identified == res["patient_id"]
        assert res["patient_id"] in session.patients_seen
        assert PROVISIONAL_PATIENT_ID not in session.patients_seen
        assert session.pending is None

        saved_events = [e for e in read_events(session) if e["kind"] == "saved"]
        assert len(saved_events) == 1
        assert saved_events[0]["change"] == "register_book"
        assert len(saved_events[0]["change_ids"]) == 2
        assert saved_events[0]["change_ids"][0] < saved_events[0]["change_ids"][1]
        assert saved_events[0]["already_saved"] is False

        # Second confirm in the same session has nothing pending.
        again = await session.confirm()
        assert again["ok"] is False
        assert again["error"] == "nothing_pending"
    finally:
        session.finish()


async def test_idempotent_retry_across_restart_and_register_only_skips_readback(
    tmp_path: Path,
) -> None:
    db_path = build_seeded_db(tmp_path)
    now = anchor_now()
    patient = NewPatient(
        first="Lucía",
        last1="Prieto",
        last2=None,
        dob="1994-11-03",
        phone="+442079460833",
    )

    s1 = make_session(tmp_path, db_path=db_path, now=now, call_id="c_restart_01")
    try:
        s1.stage_register(patient)
        s1.log("transcript", role="caller", text="sí")
        r1 = await s1.confirm()
        assert r1["ok"] is True
        assert r1["change"] == "register"
        assert r1["already_saved"] is False
        assert "appointment_id" not in r1
        assert "start" not in r1
        assert s1.identified == r1["patient_id"]
        # register-only never triggers read-back check.
        assert [e for e in read_events(s1) if e["kind"] == "readback_mismatch"] == []
    finally:
        s1.finish()

    # Simulated restart with the same call_id and operation_key returns already_saved=True.
    s2 = CallSession.start(
        call_id="c_restart_01",
        now=now,
        calls_dir=tmp_path / "calls2",
        db_path=db_path,
        settings=FAST_SETTINGS,
    )
    try:
        s2.stage_register(patient)
        s2.log("transcript", role="caller", text="sí")
        r2 = await s2.confirm()
        assert r2["ok"] is True
        assert r2["already_saved"] is True
        assert r2["patient_id"] == r1["patient_id"]
    finally:
        s2.finish()


async def test_readback_matching_wrong_missing_and_move_without_blocking_save(
    tmp_path: Path,
) -> None:
    db_path = build_seeded_db(tmp_path)
    now = anchor_now()

    # 1. Matching agent transcript -> no readback_mismatch.
    s_ok = make_session(tmp_path, db_path=db_path, now=now, call_id="rb_ok")
    try:
        pid = find_patient_id(s_ok.db)
        s_ok.identify(pid)
        slot = find_bookable_slot(s_ok.db, now=now, treatment="checkup", patient_id=pid)
        s_ok.stage_booking(
            Booking(
                patient_id=pid,
                practitioner_id=slot.practitioner_id,
                treatment=slot.treatment,
                start=slot.start,
                end=slot.end,
            )
        )
        s_ok.log(
            "transcript",
            role="agent",
            text=f"Le confirmo el {spoken_datetime(slot.start, 'es')}, ¿le va bien?",
        )
        s_ok.log("transcript", role="caller", text="sí")
        res = await s_ok.confirm()
        assert res["ok"] is True
        assert [e for e in read_events(s_ok) if e["kind"] == "readback_mismatch"] == []
    finally:
        s_ok.finish()
    outcome_ok = [e for e in read_events(s_ok) if e["kind"] == "outcome"][0]
    assert "readback_mismatch" not in outcome_ok["flags"]

    # 2. Wrong time in agent transcript -> logs readback_mismatch kind="wrong" + flag, still saves.
    s_wrong = make_session(tmp_path, db_path=db_path, now=now, call_id="rb_wrong")
    try:
        pid = find_patient_id(s_wrong.db)
        s_wrong.identify(pid)
        slot = find_bookable_slot(s_wrong.db, now=now, treatment="checkup", patient_id=pid)
        wrong_time = slot.start + timedelta(hours=2)
        s_wrong.stage_booking(
            Booking(
                patient_id=pid,
                practitioner_id=slot.practitioner_id,
                treatment=slot.treatment,
                start=slot.start,
                end=slot.end,
            )
        )
        s_wrong.log(
            "transcript",
            role="agent",
            text=f"Queda para el {spoken_datetime(wrong_time, 'es')}.",
        )
        s_wrong.log("transcript", role="caller", text="sí")
        res = await s_wrong.confirm()
        assert res["ok"] is True
        mismatches = [e for e in read_events(s_wrong) if e["kind"] == "readback_mismatch"]
        assert len(mismatches) == 1
        assert mismatches[0]["mismatch"] == "wrong"
        assert mismatches[0]["change"] == "book"
        assert mismatches[0]["operation_key"] == res["operation_key"]
        assert mismatches[0]["expected"] == {
            "iso": iso(slot.start),
            "spoken": spoken_datetime(slot.start, "es"),
        }
        assert mismatches[0]["heard"]
    finally:
        s_wrong.finish()
    outcome_wrong = [e for e in read_events(s_wrong) if e["kind"] == "outcome"][0]
    assert "readback_mismatch" in outcome_wrong["flags"]

    # 3. No agent transcript after staging (even with one before staging) -> kind="missing".
    s_miss = make_session(tmp_path, db_path=db_path, now=now, call_id="rb_miss")
    try:
        pid = find_patient_id(s_miss.db)
        s_miss.identify(pid)
        slot = find_bookable_slot(s_miss.db, now=now, treatment="checkup", patient_id=pid)
        # Logged BEFORE staging: must not count for read-back.
        s_miss.log("transcript", role="agent", text=f"Tenemos {spoken_datetime(slot.start, 'es')}.")
        s_miss.stage_booking(
            Booking(
                patient_id=pid,
                practitioner_id=slot.practitioner_id,
                treatment=slot.treatment,
                start=slot.start,
                end=slot.end,
            )
        )
        s_miss.log("transcript", role="caller", text="sí")
        res = await s_miss.confirm()
        assert res["ok"] is True
        mismatches = [e for e in read_events(s_miss) if e["kind"] == "readback_mismatch"]
        assert len(mismatches) == 1
        assert mismatches[0]["mismatch"] == "missing"
        assert mismatches[0]["heard"] == ""
    finally:
        s_miss.finish()

    # 4. Move that names both old and new start logs nothing.
    s_move = make_session(tmp_path, db_path=db_path, now=now, call_id="rb_move")
    try:
        appt = find_future_appointment(s_move.db, now=now, min_days_ahead=1)
        s_move.remember_appointment(appt)
        seen = s_move.appointments_seen[str(appt["appointment_id"])]
        s_move.identify(seen.patient_id)
        target = find_bookable_slot(
            s_move.db,
            now=now,
            treatment=seen.treatment,
            patient_id=seen.patient_id,
            exclude_appointment_id=str(appt["appointment_id"]),
        )
        s_move.stage_move(
            Move(
                appointment_id=str(appt["appointment_id"]),
                patient_id=seen.patient_id,
                seen_practitioner_id=seen.practitioner_id,
                seen_start=seen.start,
                seen_end=seen.end,
                practitioner_id=target.practitioner_id,
                start=target.start,
                end=target.end,
            )
        )
        s_move.log(
            "transcript",
            role="agent",
            text=(
                f"Cambio su cita del {spoken_datetime(seen.start, 'es')} "
                f"al {spoken_datetime(target.start, 'es')}."
            ),
        )
        s_move.log("transcript", role="caller", text="sí")
        res = await s_move.confirm()
        assert res["ok"] is True
        assert res["change"] == "move"
        assert [e for e in read_events(s_move) if e["kind"] == "readback_mismatch"] == []
    finally:
        s_move.finish()

    # 5. Cancel that names the cancelled appointment's time logs nothing.
    s_cancel = make_session(tmp_path, db_path=db_path, now=now, call_id="rb_cancel")
    try:
        appt = find_future_appointment(s_cancel.db, now=now, min_days_ahead=1)
        s_cancel.remember_appointment(appt)
        seen = s_cancel.appointments_seen[str(appt["appointment_id"])]
        s_cancel.identify(seen.patient_id)
        s_cancel.stage_cancel(
            Cancel(
                appointment_id=str(appt["appointment_id"]),
                patient_id=seen.patient_id,
                seen_practitioner_id=seen.practitioner_id,
                seen_start=seen.start,
                seen_end=seen.end,
            )
        )
        s_cancel.log(
            "transcript",
            role="agent",
            text=f"Cancelo su cita del {spoken_datetime(seen.start, 'es')}, ¿confirma?",
        )
        s_cancel.log("transcript", role="caller", text="sí")
        res = await s_cancel.confirm()
        assert res["ok"] is True
        assert res["change"] == "cancel"
        assert res["start"]["iso"] == iso(seen.start)
        assert [e for e in read_events(s_cancel) if e["kind"] == "readback_mismatch"] == []
    finally:
        s_cancel.finish()


async def test_register_book_extension_resets_staging_moment_and_patient_overlap_race(
    tmp_path: Path,
) -> None:
    db_path = build_seeded_db(tmp_path)
    now = anchor_now()
    session = make_session(tmp_path, db_path=db_path, now=now)
    other_conn = open_db(db_path)
    try:
        # 1. A caller turn logged after stage_register but before stage_booking does not count
        #    as a reply to the extended register_book.
        session.stage_register(
            NewPatient(
                first="Sofía",
                last1="Ramos",
                last2=None,
                dob="1995-07-19",
                phone="+442079460866",
            )
        )
        session.log("transcript", role="caller", text="sí, mis datos son correctos")
        slot = find_bookable_slot(session.db, now=now, treatment="checkup")
        session.stage_booking(
            Booking(
                patient_id=PROVISIONAL_PATIENT_ID,
                practitioner_id=slot.practitioner_id,
                treatment=slot.treatment,
                start=slot.start,
                end=slot.end,
            )
        )
        res_wait = await session.confirm()
        assert res_wait["ok"] is False
        assert res_wait["error"] == "no_caller_reply"
        session.discard(by="tool")

        # 2. patient_overlap race discards with by="race".
        pid = find_patient_id(session.db)
        session.identify(pid)
        practitioners = [
            str(r["practitioner_id"])
            for r in session.db.execute(
                "SELECT practitioner_id FROM practitioner_treatments "
                "WHERE treatment_id = 'checkup' ORDER BY practitioner_id"
            ).fetchall()
        ]
        assert len(practitioners) >= 2
        candidates = search_slots(
            session.db,
            now=now,
            treatment="checkup",
            practitioner_id=practitioners[0],
            patient_id=pid,
            limit=50,
        ).slots
        p_slot = next(
            s
            for s in candidates
            if check_slot(
                session.db,
                now=now,
                practitioner_id=practitioners[1],
                treatment="checkup",
                start=s.start,
            )
            is None
        )
        session.stage_booking(
            Booking(
                patient_id=pid,
                practitioner_id=p_slot.practitioner_id,
                treatment=p_slot.treatment,
                start=p_slot.start,
                end=p_slot.end,
            )
        )
        # Book the same patient at the same time with a different practitioner on another conn.
        save(
            other_conn,
            PendingChange(
                operation_key="other_overlap:1",
                call_id="other_overlap",
                kind="book",
                booking=Booking(
                    patient_id=pid,
                    practitioner_id=practitioners[1],
                    treatment="checkup",
                    start=p_slot.start,
                    end=p_slot.end,
                ),
            ),
            now=now,
            saved_utc=now,
        )
        session.log("transcript", role="caller", text="sí")
        r_overlap = await session.confirm()
        assert r_overlap["ok"] is False
        assert r_overlap["error"] == "patient_overlap"
        assert session.pending is None
        discarded = [e for e in read_events(session) if e["kind"] == "discarded"]
        assert discarded[-1]["by"] == "race"
    finally:
        other_conn.close()
        session.finish()


async def test_same_day_urgent_sets_outcome_flag(tmp_path: Path) -> None:
    db_path = build_seeded_db(tmp_path)
    conn = open_db(db_path)
    try:
        now, slot = _find_same_day_urgency_slot(conn)
        pid = find_patient_id(conn)
    finally:
        conn.close()

    session = make_session(tmp_path, db_path=db_path, now=now)
    try:
        session.identify(pid)
        session.stage_booking(
            Booking(
                patient_id=pid,
                practitioner_id=slot.practitioner_id,
                treatment="urgency",
                start=slot.start,
                end=slot.end,
            )
        )
        session.log(
            "transcript",
            role="agent",
            text=f"Le apunto urgencia hoy {spoken_datetime(slot.start, 'es')}.",
        )
        session.log("transcript", role="caller", text="sí")
        res = await session.confirm()
        assert res["ok"] is True
        assert slot.start.astimezone(MADRID).date() == now.date()
    finally:
        session.finish()

    outcome = [e for e in read_events(session) if e["kind"] == "outcome"][0]
    assert outcome["result"] == "changed"
    assert "same_day_urgent" in outcome["flags"]


def _stage_book(session: CallSession, pid: str, slot: Slot) -> None:
    session.stage_booking(
        Booking(
            patient_id=pid,
            practitioner_id=slot.practitioner_id,
            treatment=slot.treatment,
            start=slot.start,
            end=slot.end,
        )
    )


async def test_no_arriving_during_the_wait_is_refused(tmp_path: Path) -> None:
    db_path = build_seeded_db(tmp_path)
    now = anchor_now()
    # A long wait costs nothing here: the late transcript wakes the waiter at once.
    settings = replace(FAST_SETTINGS, confirm_wait_secs=5.0)
    session = make_session(tmp_path, db_path=db_path, now=now, settings=settings)
    try:
        pid = find_patient_id(session.db)
        session.identify(pid)
        _stage_book(session, pid, find_bookable_slot(session.db, now=now, patient_id=pid))

        async def late_no() -> None:
            await asyncio.sleep(0.01)
            session.log("transcript", role="caller", text="no, espere")

        task = asyncio.create_task(late_no())
        result = await session.confirm()
        await task
        assert result["error"] == "caller_said_no"
        assert session.pending is not None
    finally:
        session.finish()


async def test_a_yes_between_two_noes_breaks_the_run(tmp_path: Path) -> None:
    db_path = build_seeded_db(tmp_path)
    now = anchor_now()
    session = make_session(tmp_path, db_path=db_path, now=now)
    try:
        pid = find_patient_id(session.db)
        session.identify(pid)
        _stage_book(session, pid, find_bookable_slot(session.db, now=now, patient_id=pid))
        session.log("transcript", role="caller", text="no")
        assert (await session.confirm())["error"] == "caller_said_no"
        session.log("transcript", role="caller", text="sí")
        # The store is unavailable for this attempt (a writer holds the lock).
        blocker = open_db(db_path, busy_timeout_ms=10)
        session.db.execute("PRAGMA busy_timeout=10")
        blocker.execute("BEGIN IMMEDIATE")
        try:
            assert (await session.confirm())["error"] == "store_unavailable"
        finally:
            blocker.execute("ROLLBACK")
            blocker.close()
        session.log("transcript", role="caller", text="espera")
        refused = await session.confirm()
        assert refused["error"] == "caller_said_no"
        assert "discarded" not in refused
        assert session.pending is not None
    finally:
        session.finish()


async def test_register_extended_to_register_book_during_the_wait(tmp_path: Path) -> None:
    db_path = build_seeded_db(tmp_path)
    now = anchor_now()
    slot_box: list[Slot] = []

    class ExtendingControl(FakeControl):
        """Extends the staged registration to a booking as soon as the wait starts."""

        @contextmanager
        def busy(self, reason: str) -> Iterator[None]:
            with super().busy(reason):
                if reason == "confirm_wait":
                    _stage_book(session, PROVISIONAL_PATIENT_ID, slot_box[0])
                yield

    session = make_session(tmp_path, db_path=db_path, now=now, control=ExtendingControl())
    try:
        session.stage_register(
            NewPatient(
                first="Ondina",
                last1="Zubiri",
                last2=None,
                dob="1980-02-03",
                phone="+442079460901",
            )
        )
        slot_box.append(find_bookable_slot(session.db, now=now))
        result = await session.confirm()
        # The change is still pending (now register_book) and needs a reply of its own.
        assert result["error"] == "no_caller_reply"
        assert session.pending is not None and session.pending.kind == "register_book"
    finally:
        session.finish()


async def test_reading_back_the_end_time_is_not_wrong(tmp_path: Path) -> None:
    db_path = build_seeded_db(tmp_path)
    now = anchor_now()
    session = make_session(tmp_path, db_path=db_path, now=now)
    try:
        pid = find_patient_id(session.db)
        session.identify(pid)
        slot = find_bookable_slot(session.db, now=now, patient_id=pid)
        _stage_book(session, pid, slot)
        session.log(
            "transcript",
            role="agent",
            text=f"El {spoken_datetime(slot.start, 'es')} hasta las "
            f"{slot.end.astimezone(MADRID):%H:%M}. ¿Lo confirmo?",
        )
        session.log("transcript", role="caller", text="sí")
        assert (await session.confirm())["ok"] is True
    finally:
        session.finish()
    assert not [e for e in read_events(session) if e["kind"] == "readback_mismatch"]
