"""Tests for CallSession startup, clocks, language, transcripts, state, staging and store reads."""

from __future__ import annotations

import re
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pytest

from app import config, prompt
from app.session import (
    PROVISIONAL_PATIENT_ID,
    CallerTurn,
    CallSession,
    OfferedSlot,
    SeenAppointment,
    SessionSettings,
)
from app.spoken import iso, spoken_datetime
from engine.slots import MADRID, Slot
from engine.store import (
    Booking,
    Cancel,
    Move,
    NewPatient,
    StoreError,
    all_patients,
    booked_appointments,
    get_appointment,
    get_patient,
    open_db,
    patient_exists,
    utc_text,
)
from seed.build import DEFAULT_ANCHOR
from seed.timeutil import parse_local_date
from tests.session_fixtures import (
    anchor_now,
    build_seeded_db,
    find_bookable_slot,
    find_future_appointment,
    find_patient_id,
    find_two_patient_ids,
    make_session,
    read_events,
)

_SLOT_ID_RE = re.compile(r"^s_[0-9a-f]{8}$")


def test_start_converts_utc_to_madrid_and_flips_date_in_winter(tmp_path: Path) -> None:
    anchor = parse_local_date(DEFAULT_ANCHOR)
    utc_late = datetime(anchor.year, anchor.month, anchor.day, 23, 30, tzinfo=UTC)
    session = CallSession.start(
        call_id="c_flip",
        now=utc_late,
        calls_dir=tmp_path / "calls",
        language="en",
        voice="cascade",
        channel="eval",
    )
    try:
        assert session.now.tzinfo == MADRID
        assert session.now.date() == anchor + timedelta(days=1)
        assert (session.now.hour, session.now.minute) == (0, 30)
        assert session.language == "en"
        assert "AI assistant" in session.greeting and "recorded" in session.greeting
        assert session.instructions().endswith(prompt.SPOKEN_REPLY_RULES)

        events = read_events(session)
        assert len(events) == 1
        started = events[0]
        assert started["kind"] == "call_started"
        assert started["schema"] == 1
        assert started["now"] == session.now.isoformat()
        assert started["language"] == "en"
        assert started["voice"] == "cascade"
        assert started["channel"] == "eval"
        assert isinstance(started["monotonic"], float)
    finally:
        session.finish()


def test_start_refuses_naive_now_and_defaults_unknown_language(tmp_path: Path) -> None:
    anchor = parse_local_date(DEFAULT_ANCHOR)
    naive = datetime(anchor.year, anchor.month, anchor.day, 10, 0)
    with pytest.raises(ValueError, match="timezone-aware"):
        CallSession.start(now=naive, calls_dir=tmp_path / "calls")

    session = CallSession.start(
        now=anchor_now(),
        calls_dir=tmp_path / "calls",
        language="fr",
    )
    try:
        assert session.language == "es"
        assert read_events(session)[0]["language"] == "es"
    finally:
        session.finish()


def test_start_without_now_uses_madrid_and_config_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(config, "BOOKING_HORIZON_DAYS", 21)
    monkeypatch.setattr(config, "URGENCY_MIN_LEAD_MINUTES", 90)
    monkeypatch.setattr(config, "CONFIRM_TRANSCRIPT_WAIT_SECS", 0.25)
    monkeypatch.setattr(config, "FIND_PATIENT_MAX_DOB_FAILURES", 4)

    session = CallSession.start(calls_dir=tmp_path / "calls")
    try:
        assert session.now.tzinfo == MADRID
        assert session.now.utcoffset() is not None
        assert session.settings == SessionSettings(
            horizon_days=21,
            urgency_lead_minutes=90,
            confirm_wait_secs=0.25,
            max_dob_failures=4,
        )
    finally:
        session.finish()


def test_set_language_ignores_unknown_and_logs_only_on_change(tmp_path: Path) -> None:
    session = make_session(tmp_path, language="es")
    try:
        session.set_language("es")
        session.set_language("de")
        session.set_language("")
        assert session.language == "es"
        assert [e for e in read_events(session) if e["kind"] == "language_changed"] == []

        session.set_language("en")
        assert session.language == "en"
        session.set_language("en")
        session.set_language("es")
        assert session.language == "es"

        changes = [e for e in read_events(session) if e["kind"] == "language_changed"]
        assert [c["language"] for c in changes] == ["en", "es"]
    finally:
        session.finish()


def test_caller_transcripts_update_last_caller_text_but_echo_does_not(tmp_path: Path) -> None:
    session = make_session(tmp_path)
    try:
        assert session.last_caller_text is None

        session.log("transcript", role="agent", text="Hola, ¿en qué puedo ayudarle?")
        assert session.last_caller_text is None

        session.log("transcript", role="caller", text="Hola, quiero una cita")
        first = session.last_caller_text
        assert isinstance(first, CallerTurn)
        assert first.n == 1
        assert first.text == "Hola, quiero una cita"
        assert isinstance(first.t, float)

        # Echo transcript must be ignored for last_caller_text and turn numbering.
        session.log("transcript", role="caller", text="en qué puedo ayudarle", echo=True)
        assert session.last_caller_text == first

        # Explicit echo=False is a normal caller turn.
        session.log("transcript", role="caller", text="Para mañana", echo=False)
        second = session.last_caller_text
        assert second is not None
        assert second.n == 2
        assert second.text == "Para mañana"
    finally:
        session.finish()


def test_offer_slot_mints_stable_call_scoped_ids(tmp_path: Path) -> None:
    db_path = build_seeded_db(tmp_path)
    now = anchor_now()
    session = make_session(tmp_path, db_path=db_path, now=now)
    try:
        slot = find_bookable_slot(session.db, now=now, treatment="checkup")
        sid1 = session.offer_slot(slot)
        assert _SLOT_ID_RE.fullmatch(sid1)
        assert sid1 in session.slots_offered
        assert session.slots_offered[sid1] == OfferedSlot(
            practitioner_id=slot.practitioner_id,
            treatment=slot.treatment,
            start=slot.start,
            end=slot.end,
            same_day=slot.same_day,
        )

        # Offering the exact same practitioner+start+treatment returns the existing id,
        # even if the Slot carries UTC datetimes representing the same instants.
        same_utc = Slot(
            practitioner_id=slot.practitioner_id,
            treatment=slot.treatment,
            start=slot.start.astimezone(UTC),
            end=slot.end.astimezone(UTC),
            same_day=slot.same_day,
        )
        assert session.offer_slot(same_utc) == sid1

        # A different start time mints a fresh id.
        later = Slot(
            practitioner_id=slot.practitioner_id,
            treatment=slot.treatment,
            start=slot.start + timedelta(minutes=30),
            end=slot.end + timedelta(minutes=30),
            same_day=slot.same_day,
        )
        sid2 = session.offer_slot(later)
        assert _SLOT_ID_RE.fullmatch(sid2)
        assert sid2 != sid1
        assert len(session.slots_offered) == 2
    finally:
        session.finish()


def test_identify_refuses_switch_while_pending(tmp_path: Path) -> None:
    db_path = build_seeded_db(tmp_path)
    now = anchor_now()
    session = make_session(tmp_path, db_path=db_path, now=now)
    try:
        p1, p2 = find_two_patient_ids(session.db)
        assert session.identify(p1) is True
        assert session.identified == p1
        assert p1 in session.patients_seen

        # Switching is allowed when nothing is pending.
        assert session.identify(p2) is True
        assert session.identified == p2
        assert {p1, p2}.issubset(session.patients_seen)

        # Stage a booking for p2, then try to switch to p1: must refuse.
        slot = find_bookable_slot(session.db, now=now, treatment="checkup", patient_id=p2)
        session.stage_booking(
            Booking(
                patient_id=p2,
                practitioner_id=slot.practitioner_id,
                treatment=slot.treatment,
                start=slot.start,
                end=slot.end,
            )
        )
        assert session.identify(p1) is False
        assert session.identified == p2

        # Re-identifying the same patient while pending is still fine.
        assert session.identify(p2) is True

        # A brand-new patient id must neither become identified nor enter patients_seen.
        assert session.identify("p_other_9999") is False
        assert "p_other_9999" not in session.patients_seen

        # After discarding, switching works again.
        session.discard(by="tool")
        assert session.identify(p1) is True
        assert session.identified == p1
    finally:
        session.finish()


def test_staging_logs_dual_times_and_discard_reverts_provisional_id(tmp_path: Path) -> None:
    db_path = build_seeded_db(tmp_path)
    now = anchor_now()
    session = make_session(tmp_path, db_path=db_path, now=now, language="en")
    try:
        with pytest.raises(StoreError) as empty_exc:
            session.discard(by="tool")
        assert empty_exc.value.code == "nothing_pending"

        patient = NewPatient(
            first="Elena",
            last1="Navarro",
            last2=None,
            dob="1991-04-12",
            phone="+442079460801",
            language="en",
        )
        reg = session.stage_register(patient)
        assert reg.kind == "register"
        assert session.identified == PROVISIONAL_PATIENT_ID
        assert PROVISIONAL_PATIENT_ID in session.patients_seen

        # A second unrelated staging raises pending_exists.
        with pytest.raises(StoreError) as dup_exc:
            session.stage_register(patient)
        assert dup_exc.value.code == "pending_exists"

        slot = find_bookable_slot(session.db, now=now, treatment="checkup")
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

        staged_events = [e for e in read_events(session) if e["kind"] == "staged"]
        assert [e["change"] for e in staged_events] == ["register", "register_book"]
        assert staged_events[0]["operation_key"] == staged_events[1]["operation_key"]
        combo_booking = staged_events[1]["details"]["booking"]
        assert combo_booking["start"] == {
            "iso": iso(slot.start),
            "spoken": spoken_datetime(slot.start, "en"),
        }
        assert combo_booking["end"] == {
            "iso": iso(slot.end),
            "spoken": spoken_datetime(slot.end, "en"),
        }
        assert staged_events[1]["details"]["patient"]["first_name"] == "Elena"

        # Discarding a staged registration reverts provisional identification back to None.
        dropped = session.discard(by="tool")
        assert dropped.kind == "register_book"
        assert session.pending is None
        assert session.identified is None
        assert PROVISIONAL_PATIENT_ID not in session.patients_seen
    finally:
        session.finish()


def test_remember_appointment_and_move_cancel_staging_details(tmp_path: Path) -> None:
    db_path = build_seeded_db(tmp_path)
    now = anchor_now()
    session = make_session(tmp_path, db_path=db_path, now=now)
    try:
        appt = find_future_appointment(session.db, now=now, min_days_ahead=1)
        rows = booked_appointments(session.db, str(appt["patient_id"]), now=now)
        matching = [r for r in rows if r["appointment_id"] == appt["appointment_id"]]
        assert matching
        row = matching[0]
        assert row["practitioner_name"]

        session.remember_appointment(row)
        seen = session.appointments_seen[str(row["appointment_id"])]
        assert isinstance(seen, SeenAppointment)
        assert seen.patient_id == str(row["patient_id"])
        assert seen.practitioner_id == str(row["practitioner_id"])
        assert seen.treatment == str(row["treatment_id"])
        assert seen.start.tzinfo == MADRID
        assert seen.end.tzinfo == MADRID

        slot = find_bookable_slot(
            session.db,
            now=now,
            treatment=seen.treatment,
            patient_id=seen.patient_id,
            exclude_appointment_id=str(row["appointment_id"]),
        )
        session.stage_move(
            Move(
                appointment_id=str(row["appointment_id"]),
                patient_id=seen.patient_id,
                seen_practitioner_id=seen.practitioner_id,
                seen_start=seen.start,
                seen_end=seen.end,
                practitioner_id=slot.practitioner_id,
                start=slot.start,
                end=slot.end,
            )
        )
        session.discard(by="tool")

        session.stage_cancel(
            Cancel(
                appointment_id=str(row["appointment_id"]),
                patient_id=seen.patient_id,
                seen_practitioner_id=seen.practitioner_id,
                seen_start=seen.start,
                seen_end=seen.end,
            )
        )
        staged = [e for e in read_events(session) if e["kind"] == "staged"]
        assert [e["change"] for e in staged] == ["move", "cancel"]
        assert staged[0]["details"]["treatment"] == seen.treatment
        assert staged[0]["details"]["from_start"]["iso"] == iso(seen.start)
        assert staged[0]["details"]["start"]["iso"] == iso(slot.start)
        assert staged[1]["details"]["treatment"] == seen.treatment
        assert staged[1]["details"]["start"]["spoken"] == spoken_datetime(seen.start, "es")
    finally:
        session.finish()


def test_store_read_helpers(tmp_path: Path) -> None:
    db_path = build_seeded_db(tmp_path)
    conn = open_db(db_path)
    try:
        patients = all_patients(conn)
        assert len(patients) > 0
        assert set(patients[0].keys()) == {
            "patient_id",
            "first_name",
            "last_name1",
            "last_name2",
            "dob",
        }

        pid = find_patient_id(conn)
        full = get_patient(conn, pid)
        assert full is not None
        assert full["patient_id"] == pid
        assert get_patient(conn, "p_does_not_exist") is None

        existing = NewPatient(
            first=str(full["first_name"]),
            last1=str(full["last_name1"]),
            last2=full["last_name2"],
            dob=str(full["dob"]),
            phone="+442079460899",
        )
        assert patient_exists(conn, existing) is True

        novel = NewPatient(
            first="Unica",
            last1="Prueba",
            last2="Inexistente",
            dob="1977-07-07",
            phone="+442079460898",
        )
        assert patient_exists(conn, novel) is False

        now = anchor_now()
        appt = find_future_appointment(conn, now=now, min_days_ahead=1)
        fetched = get_appointment(conn, str(appt["appointment_id"]))
        assert fetched is not None
        assert fetched["appointment_id"] == appt["appointment_id"]
        assert fetched["practitioner_name"] == appt["practitioner_name"]
        assert get_appointment(conn, "a_does_not_exist") is None

        # Insert one past booked appointment and one future cancelled appointment for this patient
        # to prove booked_appointments filters both out and sorts earliest-first.
        past_start = now - timedelta(hours=2)
        past_end = now - timedelta(hours=1)
        future_cancel_start = now + timedelta(days=40)
        future_cancel_end = future_cancel_start + timedelta(minutes=30)
        conn.execute(
            """
            INSERT INTO appointments (
                appointment_id, patient_id, practitioner_id, treatment_id,
                start_utc, end_utc, status, same_day_urgent
            ) VALUES (?, ?, ?, ?, ?, ?, 'booked', 0)
            """,
            (
                "a_past_01",
                str(appt["patient_id"]),
                str(appt["practitioner_id"]),
                str(appt["treatment_id"]),
                utc_text(past_start),
                utc_text(past_end),
            ),
        )
        conn.execute(
            """
            INSERT INTO appointments (
                appointment_id, patient_id, practitioner_id, treatment_id,
                start_utc, end_utc, status, same_day_urgent
            ) VALUES (?, ?, ?, ?, ?, ?, 'cancelled', 0)
            """,
            (
                "a_canc_01",
                str(appt["patient_id"]),
                str(appt["practitioner_id"]),
                str(appt["treatment_id"]),
                utc_text(future_cancel_start),
                utc_text(future_cancel_end),
            ),
        )

        upcoming = booked_appointments(conn, str(appt["patient_id"]), now=now)
        ids = [str(r["appointment_id"]) for r in upcoming]
        assert str(appt["appointment_id"]) in ids
        assert "a_past_01" not in ids
        assert "a_canc_01" not in ids
        starts = [str(r["start_utc"]) for r in upcoming]
        assert starts == sorted(starts)
        assert all(str(r["practitioner_name"]) for r in upcoming)

        # Naive `now` is refused.
        anchor = parse_local_date(DEFAULT_ANCHOR)
        with pytest.raises(StoreError) as exc:
            booked_appointments(conn, str(appt["patient_id"]), now=datetime(anchor.year, 1, 1, 9))
        assert exc.value.code == "bad_change"
    finally:
        conn.close()


def test_today_is_session_now_date_in_madrid(tmp_path: Path) -> None:
    # Sanity check: date flips cleanly on DST-agnostic winter instant.
    winter_utc = datetime(2026, 11, 16, 23, 30, tzinfo=UTC)
    session = CallSession.start(now=winter_utc, calls_dir=tmp_path / "calls")
    try:
        assert session.now.date() == date(2026, 11, 17)
    finally:
        session.finish()
