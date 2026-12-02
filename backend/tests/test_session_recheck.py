"""The slot re-check inside the save transaction (§5.3 "Re-check on save").

A slot that was bookable when the change was staged can stop being bookable before the
caller says yes: the call clock moves on, or the diary changes under the call. These tests
move the call clock (never the wall clock) or edit the diary between staging and confirming.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from app.session import CallSession
from engine.slots import MADRID, Slot, search_slots
from engine.store import Booking, Cancel, Move, NewPatient, PendingChange, open_db, save
from tests.session_fixtures import (
    anchor_now,
    build_seeded_db,
    find_bookable_slot,
    find_future_appointment,
    find_patient_id,
    make_session,
    read_events,
)


def _counts(conn: sqlite3.Connection) -> tuple[int, int, int]:
    patients = conn.execute("SELECT COUNT(*) FROM patients").fetchone()[0]
    appointments = conn.execute("SELECT COUNT(*) FROM appointments").fetchone()[0]
    changes = conn.execute("SELECT COUNT(*) FROM changes").fetchone()[0]
    return int(patients), int(appointments), int(changes)


def _advance_clock_to(session: CallSession, moment: datetime) -> None:
    """Move the session's call clock so that `current_utc()` reads about `moment`."""
    behind = (moment - session.current_utc()).total_seconds()
    session.started_monotonic -= behind
    assert abs((session.current_utc() - moment).total_seconds()) < 1


def _stage_book(session: CallSession, pid: str, slot: Slot) -> None:
    session.identify(pid)
    session.stage_booking(
        Booking(
            patient_id=pid,
            practitioner_id=slot.practitioner_id,
            treatment=slot.treatment,
            start=slot.start,
            end=slot.end,
        )
    )
    session.log("transcript", role="caller", text="sí, perfecto")


def _assert_refused_and_discarded(
    session: CallSession, res: dict[str, object], code: str, before: tuple[int, int, int]
) -> None:
    assert res["ok"] is False
    assert res["error"] == code
    assert isinstance(res["message"], str) and "discarded" in res["message"]
    assert session.pending is None
    assert _counts(session.db) == before
    discarded = [e for e in read_events(session) if e["kind"] == "discarded"]
    assert [e["by"] for e in discarded] == ["race"]
    assert not [e for e in read_events(session) if e["kind"] == "saved"]


def _same_day_urgency(conn: sqlite3.Connection) -> tuple[datetime, Slot]:
    for day_offset in range(5):
        now = anchor_now(days=day_offset, hour=9, minute=0)
        found = search_slots(conn, now=now, treatment="urgency", before=now.date())
        same_day = [s for s in found.slots if s.same_day]
        if same_day:
            return now, same_day[0]
    raise AssertionError("no same-day urgency slot found in the anchor week")


async def test_slot_that_has_passed_by_confirm_time_is_refused(tmp_path: Path) -> None:
    db_path = build_seeded_db(tmp_path)
    now = anchor_now()
    session = make_session(tmp_path, db_path=db_path, now=now)
    try:
        pid = find_patient_id(session.db)
        slot = find_bookable_slot(session.db, now=now, patient_id=pid)
        _stage_book(session, pid, slot)
        before = _counts(session.db)

        # Later the same day, a passed non-urgency slot is refused as same-day.
        _advance_clock_to(session, slot.start + timedelta(minutes=1))
        res = await session.confirm()
        _assert_refused_and_discarded(session, res, "same_day", before)
    finally:
        session.finish()


async def test_slot_on_a_day_that_has_gone_by_is_refused_as_taken(tmp_path: Path) -> None:
    db_path = build_seeded_db(tmp_path)
    now = anchor_now()
    session = make_session(tmp_path, db_path=db_path, now=now)
    try:
        pid = find_patient_id(session.db)
        slot = find_bookable_slot(session.db, now=now, patient_id=pid)
        _stage_book(session, pid, slot)
        before = _counts(session.db)

        _advance_clock_to(session, slot.start + timedelta(days=1))
        res = await session.confirm()
        _assert_refused_and_discarded(session, res, "slot_taken", before)
    finally:
        session.finish()


async def test_slot_that_became_same_day_is_refused_for_a_non_urgency_treatment(
    tmp_path: Path,
) -> None:
    db_path = build_seeded_db(tmp_path)
    now = anchor_now(hour=23, minute=50)
    session = make_session(tmp_path, db_path=db_path, now=now)
    try:
        pid = find_patient_id(session.db)
        slot = find_bookable_slot(session.db, now=now, patient_id=pid)
        assert slot.start.astimezone(MADRID).date() == now.date() + timedelta(days=1)
        _stage_book(session, pid, slot)
        before = _counts(session.db)

        # The call runs past midnight: the slot is now today, and still in the future.
        after_midnight = datetime.combine(
            now.date() + timedelta(days=1), datetime.min.time(), MADRID
        ) + timedelta(minutes=5)
        assert after_midnight < slot.start
        _advance_clock_to(session, after_midnight)
        res = await session.confirm()
        _assert_refused_and_discarded(session, res, "same_day", before)
    finally:
        session.finish()


async def test_urgency_slot_inside_the_lead_time_by_confirm_time_is_too_soon(
    tmp_path: Path,
) -> None:
    db_path = build_seeded_db(tmp_path)
    conn = open_db(db_path)
    try:
        now, slot = _same_day_urgency(conn)
        pid = find_patient_id(conn)
    finally:
        conn.close()

    session = make_session(tmp_path, db_path=db_path, now=now)
    try:
        lead = timedelta(minutes=session.settings.urgency_lead_minutes)
        assert slot.start >= now + lead
        _stage_book(session, pid, slot)
        before = _counts(session.db)

        _advance_clock_to(session, slot.start - lead + timedelta(minutes=1))
        res = await session.confirm()
        _assert_refused_and_discarded(session, res, "too_soon", before)
    finally:
        session.finish()


async def test_clock_moving_but_slot_still_bookable_saves(tmp_path: Path) -> None:
    db_path = build_seeded_db(tmp_path)
    now = anchor_now()
    session = make_session(tmp_path, db_path=db_path, now=now)
    try:
        pid = find_patient_id(session.db)
        slot = find_bookable_slot(session.db, now=now, patient_id=pid)
        _stage_book(session, pid, slot)

        patients, appointments, changes = _counts(session.db)

        _advance_clock_to(session, now + timedelta(minutes=20))
        res = await session.confirm()
        assert res["ok"] is True
        assert _counts(session.db) == (patients, appointments + 1, changes + 1)
        assert len([e for e in read_events(session) if e["kind"] == "saved"]) == 1
    finally:
        session.finish()


async def test_closure_added_after_staging_is_refused(tmp_path: Path) -> None:
    db_path = build_seeded_db(tmp_path)
    now = anchor_now()
    session = make_session(tmp_path, db_path=db_path, now=now)
    other = open_db(db_path)
    try:
        pid = find_patient_id(session.db)
        slot = find_bookable_slot(session.db, now=now, patient_id=pid)
        _stage_book(session, pid, slot)

        day = slot.start.astimezone(MADRID).date().isoformat()
        other.execute("INSERT INTO closures (date, name) VALUES (?, ?)", (day, "Cierre"))
        before = _counts(session.db)
        res = await session.confirm()
        _assert_refused_and_discarded(session, res, "slot_taken", before)
    finally:
        other.close()
        session.finish()


async def test_absence_added_after_staging_is_refused(tmp_path: Path) -> None:
    db_path = build_seeded_db(tmp_path)
    now = anchor_now()
    session = make_session(tmp_path, db_path=db_path, now=now)
    other = open_db(db_path)
    try:
        pid = find_patient_id(session.db)
        slot = find_bookable_slot(session.db, now=now, patient_id=pid)
        _stage_book(session, pid, slot)

        day = slot.start.astimezone(MADRID).date().isoformat()
        other.execute(
            "INSERT INTO absences (practitioner_id, start_date, end_date, reason)"
            " VALUES (?, ?, ?, ?)",
            (slot.practitioner_id, day, day, "Baja"),
        )
        before = _counts(session.db)
        res = await session.confirm()
        _assert_refused_and_discarded(session, res, "slot_taken", before)
    finally:
        other.close()
        session.finish()


async def test_register_book_whose_slot_passed_writes_no_patient(tmp_path: Path) -> None:
    db_path = build_seeded_db(tmp_path)
    now = anchor_now()
    session = make_session(tmp_path, db_path=db_path, now=now)
    try:
        slot = find_bookable_slot(session.db, now=now)
        provisional = session.stage_register(
            NewPatient(
                first="Itziar",
                last1="Zubiaurre",
                last2=None,
                dob="1991-04-12",
                phone="600111222",
            )
        ).provisional_patient_id
        assert provisional is not None
        session.stage_booking(
            Booking(
                patient_id=provisional,
                practitioner_id=slot.practitioner_id,
                treatment=slot.treatment,
                start=slot.start,
                end=slot.end,
            )
        )
        assert session.pending is not None and session.pending.kind == "register_book"
        session.log("transcript", role="caller", text="sí")
        before = _counts(session.db)

        _advance_clock_to(session, slot.start + timedelta(minutes=5))
        res = await session.confirm()
        _assert_refused_and_discarded(session, res, "same_day", before)
    finally:
        session.finish()


async def test_move_whose_new_slot_passed_leaves_the_appointment_as_it_was(
    tmp_path: Path,
) -> None:
    db_path = build_seeded_db(tmp_path)
    now = anchor_now()
    session = make_session(tmp_path, db_path=db_path, now=now)
    try:
        appt = find_future_appointment(session.db, now=now, min_days_ahead=5)
        pid = str(appt["patient_id"])
        slot = find_bookable_slot(
            session.db,
            now=now,
            treatment=str(appt["treatment_id"]),
            before=now.date() + timedelta(days=2),
            patient_id=pid,
            exclude_appointment_id=str(appt["appointment_id"]),
        )
        assert slot.start < datetime.fromisoformat(str(appt["start_utc"]))
        session.identify(pid)
        session.stage_move(
            Move(
                appointment_id=str(appt["appointment_id"]),
                patient_id=pid,
                seen_practitioner_id=str(appt["practitioner_id"]),
                seen_start=datetime.fromisoformat(str(appt["start_utc"])),
                seen_end=datetime.fromisoformat(str(appt["end_utc"])),
                practitioner_id=slot.practitioner_id,
                start=slot.start,
                end=slot.end,
            )
        )
        session.log("transcript", role="caller", text="vale, sí")
        before = _counts(session.db)

        _advance_clock_to(session, slot.start + timedelta(minutes=1))
        res = await session.confirm()
        _assert_refused_and_discarded(session, res, "same_day", before)
        row = session.db.execute(
            "SELECT start_utc, practitioner_id FROM appointments WHERE appointment_id = ?",
            (appt["appointment_id"],),
        ).fetchone()
        assert (row["start_utc"], row["practitioner_id"]) == (
            appt["start_utc"],
            appt["practitioner_id"],
        )
    finally:
        session.finish()


def _stage_move_of_future_appointment(
    session: CallSession, now: datetime
) -> tuple[sqlite3.Row, Slot]:
    appt = find_future_appointment(session.db, now=now, min_days_ahead=5)
    pid = str(appt["patient_id"])
    slot = find_bookable_slot(
        session.db,
        now=now,
        treatment=str(appt["treatment_id"]),
        before=now.date() + timedelta(days=2),
        patient_id=pid,
        exclude_appointment_id=str(appt["appointment_id"]),
    )
    assert slot.start < datetime.fromisoformat(str(appt["start_utc"]))
    session.identify(pid)
    session.stage_move(
        Move(
            appointment_id=str(appt["appointment_id"]),
            patient_id=pid,
            seen_practitioner_id=str(appt["practitioner_id"]),
            seen_start=datetime.fromisoformat(str(appt["start_utc"])),
            seen_end=datetime.fromisoformat(str(appt["end_utc"])),
            practitioner_id=slot.practitioner_id,
            start=slot.start,
            end=slot.end,
        )
    )
    session.log("transcript", role="caller", text="sí")
    return appt, slot


async def test_move_still_bookable_after_the_clock_moves_saves(tmp_path: Path) -> None:
    db_path = build_seeded_db(tmp_path)
    now = anchor_now()
    session = make_session(tmp_path, db_path=db_path, now=now)
    try:
        appt, slot = _stage_move_of_future_appointment(session, now)
        _advance_clock_to(session, now + timedelta(minutes=20))
        res = await session.confirm()
        assert res["ok"] is True
        row = session.db.execute(
            "SELECT start_utc, practitioner_id FROM appointments WHERE appointment_id = ?",
            (appt["appointment_id"],),
        ).fetchone()
        assert datetime.fromisoformat(str(row["start_utc"])) == slot.start
        assert row["practitioner_id"] == slot.practitioner_id
    finally:
        session.finish()


async def test_move_whose_appointment_started_by_confirm_time_is_refused(
    tmp_path: Path,
) -> None:
    db_path = build_seeded_db(tmp_path)
    now = anchor_now()
    session = make_session(tmp_path, db_path=db_path, now=now)
    try:
        appt, _ = _stage_move_of_future_appointment(session, now)
        before = _counts(session.db)
        started = datetime.fromisoformat(str(appt["start_utc"])) + timedelta(minutes=1)
        _advance_clock_to(session, started)
        res = await session.confirm()
        _assert_refused_and_discarded(session, res, "appointment_started", before)
        row = session.db.execute(
            "SELECT start_utc FROM appointments WHERE appointment_id = ?",
            (appt["appointment_id"],),
        ).fetchone()
        assert row["start_utc"] == appt["start_utc"]
    finally:
        session.finish()


async def test_cancel_whose_appointment_started_by_confirm_time_is_refused(
    tmp_path: Path,
) -> None:
    db_path = build_seeded_db(tmp_path)
    now = anchor_now()
    session = make_session(tmp_path, db_path=db_path, now=now)
    try:
        appt = find_future_appointment(session.db, now=now, min_days_ahead=1)
        pid = str(appt["patient_id"])
        session.identify(pid)
        seen_start = datetime.fromisoformat(str(appt["start_utc"]))
        session.stage_cancel(
            Cancel(
                appointment_id=str(appt["appointment_id"]),
                patient_id=pid,
                seen_practitioner_id=str(appt["practitioner_id"]),
                seen_start=seen_start,
                seen_end=datetime.fromisoformat(str(appt["end_utc"])),
            )
        )
        session.log("transcript", role="caller", text="sí, anúlela")
        before = _counts(session.db)

        _advance_clock_to(session, seen_start)
        res = await session.confirm()
        _assert_refused_and_discarded(session, res, "appointment_started", before)
        status = session.db.execute(
            "SELECT status FROM appointments WHERE appointment_id = ?",
            (appt["appointment_id"],),
        ).fetchone()[0]
        assert status == "booked"
    finally:
        session.finish()


async def test_practitioner_dropping_the_treatment_is_refused(tmp_path: Path) -> None:
    db_path = build_seeded_db(tmp_path)
    now = anchor_now()
    session = make_session(tmp_path, db_path=db_path, now=now)
    other = open_db(db_path)
    try:
        pid = find_patient_id(session.db)
        slot = find_bookable_slot(session.db, now=now, patient_id=pid)
        _stage_book(session, pid, slot)
        other.execute(
            "DELETE FROM practitioner_treatments WHERE practitioner_id = ? AND treatment_id = ?",
            (slot.practitioner_id, slot.treatment),
        )
        before = _counts(session.db)
        res = await session.confirm()
        _assert_refused_and_discarded(session, res, "treatment_mismatch", before)
    finally:
        other.close()
        session.finish()


async def test_same_day_urgency_slot_that_has_passed_is_too_soon(tmp_path: Path) -> None:
    db_path = build_seeded_db(tmp_path)
    conn = open_db(db_path)
    try:
        now, slot = _same_day_urgency(conn)
        pid = find_patient_id(conn)
    finally:
        conn.close()

    session = make_session(tmp_path, db_path=db_path, now=now)
    try:
        _stage_book(session, pid, slot)
        before = _counts(session.db)
        _advance_clock_to(session, slot.start + timedelta(minutes=1))
        res = await session.confirm()
        _assert_refused_and_discarded(session, res, "too_soon", before)
    finally:
        session.finish()


async def test_urgency_slot_that_became_same_day_is_flagged_on_save(tmp_path: Path) -> None:
    """The save judges `same_day_urgent` by the call clock at confirmation, as the re-check."""
    db_path = build_seeded_db(tmp_path)
    now = anchor_now(hour=23, minute=50)
    session = make_session(tmp_path, db_path=db_path, now=now)
    try:
        pid = find_patient_id(session.db)
        tomorrow = now.date() + timedelta(days=1)
        found = search_slots(
            session.db,
            now=now,
            treatment="urgency",
            after=tomorrow,
            before=tomorrow,
            patient_id=pid,
        )
        assert found.slots, "expected an urgency slot tomorrow"
        slot = found.slots[0]
        _stage_book(session, pid, slot)

        after_midnight = datetime.combine(tomorrow, datetime.min.time(), MADRID) + timedelta(
            minutes=5
        )
        assert slot.start - after_midnight >= timedelta(
            minutes=session.settings.urgency_lead_minutes
        )
        _advance_clock_to(session, after_midnight)
        res = await session.confirm()
        assert res["ok"] is True
    finally:
        session.finish()

    outcome = [e for e in read_events(session) if e["kind"] == "outcome"][0]
    assert "same_day_urgent" in outcome["flags"]


class _Refused(Exception):
    pass


def test_store_save_rolls_back_when_recheck_raises_and_skips_it_on_retry(
    tmp_path: Path,
) -> None:
    db_path = build_seeded_db(tmp_path)
    now = anchor_now()
    conn = open_db(db_path)
    try:
        pid = find_patient_id(conn)
        slot = find_bookable_slot(conn, now=now, patient_id=pid)
        change = PendingChange(
            operation_key="recheck_call:1",
            call_id="recheck_call",
            kind="book",
            booking=Booking(
                patient_id=pid,
                practitioner_id=slot.practitioner_id,
                treatment=slot.treatment,
                start=slot.start,
                end=slot.end,
            ),
        )
        before = _counts(conn)

        def refuse(_: sqlite3.Connection) -> None:
            raise _Refused

        with pytest.raises(_Refused):
            save(conn, change, now=now, saved_utc=now, recheck=refuse)
        assert not conn.in_transaction
        assert _counts(conn) == before

        calls: list[bool] = []

        def ok(inner: sqlite3.Connection) -> None:
            assert inner.in_transaction
            calls.append(True)

        first = save(conn, change, now=now, saved_utc=now, recheck=ok)
        assert first.already_saved is False and calls == [True]
        # A retry of the saved change returns the first result before any re-check.
        again = save(conn, change, now=now, saved_utc=now, recheck=refuse)
        assert again.already_saved is True
    finally:
        conn.close()
