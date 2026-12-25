"""Tests for identity tools: `find_patient`, `register_patient`, `list_appointments`."""

from __future__ import annotations

import json
from datetime import timedelta
from pathlib import Path

import pytest

from app.session import PROVISIONAL_PATIENT_ID
from app.spoken import iso, spoken_datetime
from app.tools import normalize_phone
from engine.store import open_db
from tests.tools_fixtures import (
    anchor_now,
    assert_unseeded_name,
    build_seeded_db,
    find_patient_with_future_appointment,
    find_two_distinct_unique_patients,
    find_unique_patient,
    insert_patient,
    invoke,
    make_session,
    read_events,
)


async def test_find_patient_identifies_unique_seeded_patient(tmp_path: Path) -> None:
    db_path = build_seeded_db(tmp_path)
    session = make_session(tmp_path, db_path=db_path, now=anchor_now())
    try:
        patient = find_unique_patient(session.db)
        spoken = f"{patient['first_name']} {patient['last_name1']}"
        res = await invoke(session, "find_patient", {"name": spoken, "dob": str(patient["dob"])})
        assert res == {
            "ok": True,
            "identified": {
                "patient_id": str(patient["patient_id"]),
                "first_name": str(patient["first_name"]),
                "last_name1": str(patient["last_name1"]),
            },
        }
        assert session.identified == str(patient["patient_id"])
        assert str(patient["patient_id"]) in session.patients_seen
        assert session.dob_failures == 0
    finally:
        session.finish()


async def test_find_patient_no_match_does_not_count_dob_failure(tmp_path: Path) -> None:
    db_path = build_seeded_db(tmp_path)
    session = make_session(tmp_path, db_path=db_path, now=anchor_now())
    try:
        assert_unseeded_name(session.db, "Zoraya Quintero")
        res = await invoke(
            session,
            "find_patient",
            {"name": "Zoraya Quintero", "dob": "1984-06-15"},
        )
        assert res == {
            "ok": True,
            "identified": None,
            "name_matches": 0,
            "hint": "check_details",
        }
        assert session.identified is None
        assert session.dob_failures == 0
    finally:
        session.finish()


async def test_find_patient_dob_failures_and_too_many_dob_attempts(tmp_path: Path) -> None:
    db_path = build_seeded_db(tmp_path)
    session = make_session(tmp_path, db_path=db_path, now=anchor_now())
    try:
        insert_patient(
            session.db,
            patient_id="tp_dob_1",
            first_name="Paloma",
            last_name1="Esteban",
            dob="1988-03-22",
            phone="+442079460911",
        )
        for attempt in range(1, 4):
            res = await invoke(
                session,
                "find_patient",
                {"name": "Paloma Esteban", "dob": f"1988-03-0{attempt}"},
            )
            assert res == {
                "ok": True,
                "identified": None,
                "name_matches": 1,
                "hint": "check_details",
            }
            assert session.dob_failures == attempt
            assert session.identified is None

        # Fourth attempt is refused even with the right date of birth.
        blocked = await invoke(
            session,
            "find_patient",
            {"name": "Paloma Esteban", "dob": "1988-03-22"},
        )
        assert blocked["ok"] is False
        assert blocked["error"] == "too_many_dob_attempts"
        assert "message" in blocked["message"].lower()
        assert session.identified is None
    finally:
        session.finish()


async def test_find_patient_namesakes_same_dob_narrow_by_second_surname(tmp_path: Path) -> None:
    db_path = build_seeded_db(tmp_path)
    session = make_session(tmp_path, db_path=db_path, now=anchor_now())
    try:
        insert_patient(
            session.db,
            patient_id="tp_same_1",
            first_name="Beatriz",
            last_name1="Salazar",
            last_name2="Ortega",
            dob="1982-09-14",
            phone="+442079460921",
        )
        insert_patient(
            session.db,
            patient_id="tp_same_2",
            first_name="Beatriz",
            last_name1="Salazar",
            last_name2="Cano",
            dob="1982-09-14",
            phone="+442079460922",
        )

        # Without second surname -> ask_second_surname, does not increment dob_failures.
        ambig = await invoke(
            session,
            "find_patient",
            {"name": "Beatriz Salazar", "dob": "1982-09-14"},
        )
        assert ambig == {
            "ok": True,
            "identified": None,
            "name_matches": 2,
            "hint": "ask_second_surname",
        }
        assert session.dob_failures == 0
        assert session.identified is None

        # With second surname -> uniquely identified.
        narrowed = await invoke(
            session,
            "find_patient",
            {"name": "Beatriz Salazar Cano", "dob": "1982-09-14"},
        )
        assert narrowed == {
            "ok": True,
            "identified": {
                "patient_id": "tp_same_2",
                "first_name": "Beatriz",
                "last_name1": "Salazar",
            },
        }
        assert session.identified == "tp_same_2"
    finally:
        session.finish()


async def test_find_patient_name_matches_capped_at_four(tmp_path: Path) -> None:
    db_path = build_seeded_db(tmp_path)
    session = make_session(tmp_path, db_path=db_path, now=anchor_now())
    try:
        for i in range(5):
            insert_patient(
                session.db,
                patient_id=f"tp_cap_{i}",
                first_name="Óscar",
                last_name1="Benítez",
                dob=f"198{i}-01-10",
                phone=f"+44207946093{i}",
            )
        res = await invoke(
            session,
            "find_patient",
            {"name": "Oscar Benitez", "dob": "1999-12-31"},
        )
        assert res == {
            "ok": True,
            "identified": None,
            "name_matches": 4,
            "hint": "check_details",
        }
        assert session.dob_failures == 1
    finally:
        session.finish()


@pytest.mark.parametrize(
    ("stored_first", "stored_last1", "spoken"),
    [
        ("Giménez", "Vázquez", "Jimenez Basques"),
        ("Hernández", "Llorente", "Ernandes Yorente"),
        ("Ximena", "de la Fuente", "Jimena Fuente"),
        ("Isabel", "Carrasco", "Ysabel Carasco"),
    ],
)
async def test_find_patient_spelling_variants_identify(
    tmp_path: Path, stored_first: str, stored_last1: str, spoken: str
) -> None:
    db_path = build_seeded_db(tmp_path)
    session = make_session(tmp_path, db_path=db_path, now=anchor_now())
    try:
        insert_patient(
            session.db,
            patient_id="tp_var_1",
            first_name=stored_first,
            last_name1=stored_last1,
            dob="1991-05-19",
            phone="+442079460940",
        )
        res = await invoke(session, "find_patient", {"name": spoken, "dob": "1991-05-19"})
        assert res["ok"] is True
        assert res["identified"] == {
            "patient_id": "tp_var_1",
            "first_name": stored_first,
            "last_name1": stored_last1,
        }
    finally:
        session.finish()


async def test_find_patient_bad_dob_variants(tmp_path: Path) -> None:
    db_path = build_seeded_db(tmp_path)
    now = anchor_now()
    session = make_session(tmp_path, db_path=db_path, now=now)
    try:
        future_dob = (now.date() + timedelta(days=1)).isoformat()
        for bad in ("1990/05/10", "1990-02-30", "1990-13-01", "not-a-date", "", "   ", future_dob):
            res = await invoke(session, "find_patient", {"name": "Ana Ruiz", "dob": bad})
            assert res["ok"] is False
            assert res["error"] == "bad_dob"
        assert session.dob_failures == 0
    finally:
        session.finish()


async def test_find_patient_privacy_no_other_patient_data_leaked(tmp_path: Path) -> None:
    db_path = build_seeded_db(tmp_path)
    session = make_session(tmp_path, db_path=db_path, now=anchor_now())
    try:
        # Pair 1: same first name + first surname, different DOBs.
        p_a = {
            "patient_id": "tp_priv_a",
            "first_name": "Nerea",
            "last_name1": "Calvo",
            "last_name2": "Aguilar",
            "dob": "1986-04-03",
            "phone": "+442079460951",
        }
        p_b = {
            "patient_id": "tp_priv_b",
            "first_name": "Nerea",
            "last_name1": "Calvo",
            "last_name2": "Paredes",
            "dob": "1993-11-27",
            "phone": "+442079460952",
        }
        # Pair 2: same first name + first surname + same DOB, different second surnames.
        p_c = {
            "patient_id": "tp_priv_c",
            "first_name": "Germán",
            "last_name1": "Ibáñez",
            "last_name2": "Méndez",
            "dob": "1979-08-08",
            "phone": "+442079460953",
        }
        p_d = {
            "patient_id": "tp_priv_d",
            "first_name": "Germán",
            "last_name1": "Ibáñez",
            "last_name2": "Soria",
            "dob": "1979-08-08",
            "phone": "+442079460954",
        }
        for row in (p_a, p_b, p_c, p_d):
            insert_patient(session.db, **row)

        # Wrong DOB for pair 1: neither patient's private strings may appear.
        miss = await invoke(session, "find_patient", {"name": "Nerea Calvo", "dob": "1970-01-01"})
        miss_blob = json.dumps(miss, ensure_ascii=False)
        for p in (p_a, p_b):
            for field in ("patient_id", "first_name", "last_name1", "last_name2", "dob", "phone"):
                assert p[field] not in miss_blob

        # Identifying p_a must never leak p_b's id, last_name2, dob or phone (nor p_a's dob/phone).
        hit_a = await invoke(session, "find_patient", {"name": "Nerea Calvo", "dob": p_a["dob"]})
        hit_a_blob = json.dumps(hit_a, ensure_ascii=False)
        for secret in (
            p_b["patient_id"],
            p_b["last_name2"],
            p_b["dob"],
            p_b["phone"],
            p_a["last_name2"],
            p_a["dob"],
            p_a["phone"],
        ):
            assert secret not in hit_a_blob

        # Ambiguous pair 2 (same DOB): neither patient's data may appear.
        ambig = await invoke(session, "find_patient", {"name": "Germán Ibáñez", "dob": p_c["dob"]})
        ambig_blob = json.dumps(ambig, ensure_ascii=False)
        for p in (p_c, p_d):
            for field in ("patient_id", "first_name", "last_name1", "last_name2", "dob", "phone"):
                assert p[field] not in ambig_blob

        # Narrowed to p_c: must never leak p_d's id, last_name2, dob, phone (nor p_c's dob/phone).
        hit_c = await invoke(
            session, "find_patient", {"name": "Germán Ibáñez Méndez", "dob": p_c["dob"]}
        )
        hit_c_blob = json.dumps(hit_c, ensure_ascii=False)
        for secret in (
            p_d["patient_id"],
            p_d["last_name2"],
            p_d["dob"],
            p_d["phone"],
            p_c["last_name2"],
            p_c["dob"],
            p_c["phone"],
        ):
            assert secret not in hit_c_blob
    finally:
        session.finish()


async def test_find_patient_acting_for_unchanged_while_pending(tmp_path: Path) -> None:
    db_path = build_seeded_db(tmp_path)
    now = anchor_now()
    session = make_session(tmp_path, db_path=db_path, now=now)
    try:
        p1, p2 = find_two_distinct_unique_patients(session.db)
        r1 = await invoke(
            session,
            "find_patient",
            {"name": f"{p1['first_name']} {p1['last_name1']}", "dob": str(p1["dob"])},
        )
        assert r1["ok"] is True
        p1_id = str(p1["patient_id"])
        assert session.identified == p1_id

        # Stage a booking for p1.
        search = await invoke(session, "search_availability", {"treatment": "checkup"})
        assert search["ok"] is True and search["slots"]
        staged = await invoke(
            session,
            "book",
            {
                "slot_id": search["slots"][0]["slot_id"],
                "patient_id": p1_id,
                "treatment": "checkup",
            },
        )
        assert staged["ok"] is True

        # Looking up p2 returns p2's data but keeps acting_for as p1.
        r2 = await invoke(
            session,
            "find_patient",
            {"name": f"{p2['first_name']} {p2['last_name1']}", "dob": str(p2["dob"])},
        )
        assert r2["ok"] is True
        assert r2["identified"]["patient_id"] == str(p2["patient_id"])
        assert r2["acting_for_unchanged"] is True
        assert isinstance(r2["message"], str) and r2["message"]
        assert session.identified == p1_id

        # After discarding, looking up p2 switches session.identified to p2.
        await invoke(session, "discard_pending", {})
        r3 = await invoke(
            session,
            "find_patient",
            {"name": f"{p2['first_name']} {p2['last_name1']}", "dob": str(p2["dob"])},
        )
        assert r3["ok"] is True
        assert "acting_for_unchanged" not in r3
        assert session.identified == str(p2["patient_id"])
    finally:
        session.finish()


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("612 345 678", "+34612345678"),
        ("910-123-456", "+34910123456"),
        ("+34 612 34 56 78", "+34612345678"),
        ("+44 20 7946 0123", "+442079460123"),
        ("0044 (20) 7946.0123", "+442079460123"),
        ("0034 712-345-678", "+34712345678"),
        ("12345", None),
        ("512345678", None),
        ("abcdefghi", None),
        ("+34 abc 45678", None),
        ("", None),
        ("   ", None),
        ("+1234567", None),
        ("+1234567890123456", None),
        ("44 20 7946 0039", "+442079460039"),
        ("34612345678", "+34612345678"),
        ("61234567890", None),
        ("2079460039", None),
    ],
)
def test_normalize_phone_cases(raw: str, expected: str | None) -> None:
    assert normalize_phone(raw) == expected


async def test_register_patient_refusals(tmp_path: Path) -> None:
    db_path = build_seeded_db(tmp_path)
    now = anchor_now()
    session = make_session(tmp_path, db_path=db_path, now=now)
    try:
        # 1. lookup_first before any find_patient.
        r_lookup = await invoke(
            session,
            "register_patient",
            {
                "first": "Clara",
                "last1": "Domínguez",
                "dob": "1994-02-18",
                "phone": "612 345 678",
            },
        )
        assert r_lookup["ok"] is False
        assert r_lookup["error"] == "lookup_first"

        # 2. bad_dob and bad_phone.
        assert_unseeded_name(session.db, "Clara Domínguez")
        await invoke(session, "find_patient", {"name": "Clara Domínguez", "dob": "1994-02-18"})

        future_dob = (now.date() + timedelta(days=2)).isoformat()
        for bad_dob in ("1994-02-30", "bad", "", future_dob):
            r_dob = await invoke(
                session,
                "register_patient",
                {
                    "first": "Clara",
                    "last1": "Domínguez",
                    "dob": bad_dob,
                    "phone": "612 345 678",
                },
            )
            assert r_dob["ok"] is False
            assert r_dob["error"] == "bad_dob"

        for bad_phone in ("12345", "letters", "", "   ", "512345678"):
            r_phone = await invoke(
                session,
                "register_patient",
                {
                    "first": "Clara",
                    "last1": "Domínguez",
                    "dob": "1994-02-18",
                    "phone": bad_phone,
                },
            )
            assert r_phone["ok"] is False
            assert r_phone["error"] == "bad_phone"

        # 3. already_registered for an exact existing match.
        existing = find_unique_patient(session.db)
        reg_args: dict[str, str] = {
            "first": str(existing["first_name"]),
            "last1": str(existing["last_name1"]),
            "dob": str(existing["dob"]),
            "phone": "+44 20 7946 0123",
        }
        if existing["last_name2"] is not None:
            reg_args["last2"] = str(existing["last_name2"])
        r_dup = await invoke(session, "register_patient", reg_args)
        assert r_dup["ok"] is False
        assert r_dup["error"] == "already_registered"
    finally:
        session.finish()


async def test_register_patient_book_extends_and_confirm_saves_both(tmp_path: Path) -> None:
    db_path = build_seeded_db(tmp_path)
    now = anchor_now()
    session = make_session(tmp_path, db_path=db_path, now=now, language="es")
    try:
        # Must look up first.
        assert_unseeded_name(session.db, "Marcos Gallardo")
        miss = await invoke(
            session, "find_patient", {"name": "Marcos Gallardo", "dob": "1990-10-05"}
        )
        assert miss["ok"] is True and miss["identified"] is None

        # Stage registration with a Spanish mobile formatted with spaces.
        reg = await invoke(
            session,
            "register_patient",
            {
                "first": "Marcos",
                "last1": "Gallardo",
                "last2": "Pinto",
                "dob": "1990-10-05",
                "phone": "612 345 678",
            },
        )
        assert reg["ok"] is True
        assert reg["patient_id"] == PROVISIONAL_PATIENT_ID
        assert reg["change"] == "register"
        assert reg["operation_key"] == f"{session.call_id}:1"
        assert "next" in reg
        assert session.identified == PROVISIONAL_PATIENT_ID

        # A second register_patient while pending refuses with pending_exists.
        dup_stage = await invoke(
            session,
            "register_patient",
            {
                "first": "Otro",
                "last1": "Paciente",
                "dob": "1991-01-01",
                "phone": "0044 20 7946 0123",
            },
        )
        assert dup_stage["ok"] is False
        assert dup_stage["error"] == "pending_exists"

        # list_appointments for provisional p_new1 returns empty list.
        appts = await invoke(session, "list_appointments", {"patient_id": PROVISIONAL_PATIENT_ID})
        assert appts == {"ok": True, "appointments": []}

        # Search availability and extend pending registration into register_book.
        search = await invoke(session, "search_availability", {"treatment": "checkup"})
        assert search["ok"] is True and search["slots"]
        slot = search["slots"][0]

        booked = await invoke(
            session,
            "book",
            {
                "slot_id": slot["slot_id"],
                "patient_id": PROVISIONAL_PATIENT_ID,
                "treatment": "checkup",
            },
        )
        assert booked["ok"] is True
        assert booked["change"] == "register_book"
        assert booked["operation_key"] == reg["operation_key"]
        assert booked["summary"]["treatment"] == "checkup"
        assert booked["summary"]["practitioner_name"] == slot["practitioner_name"]
        assert booked["summary"]["start"] == slot["start"]

        # Read back and confirm after caller "sí".
        session.log(
            "transcript",
            role="agent",
            text=f"Le confirmo la cita el {slot['start']['spoken']}.",
        )
        session.log("transcript", role="caller", text="sí")

        confirmed = await invoke(session, "confirm_pending", {})
        assert confirmed["ok"] is True
        assert confirmed["change"] == "register_book"
        assert confirmed["already_saved"] is False
        real_pid = confirmed["patient_id"]
        appt_id = confirmed["appointment_id"]
        assert real_pid != PROVISIONAL_PATIENT_ID
        assert session.identified == real_pid

        # Verify database rows and two change_ids.
        saved_events = [e for e in read_events(session) if e["kind"] == "saved"]
        assert len(saved_events) == 1
        assert len(saved_events[0]["change_ids"]) == 2

        check = open_db(db_path)
        try:
            p_row = check.execute(
                "SELECT * FROM patients WHERE patient_id = ?", (real_pid,)
            ).fetchone()
            assert p_row is not None
            assert p_row["first_name"] == "Marcos"
            assert p_row["last_name1"] == "Gallardo"
            assert p_row["last_name2"] == "Pinto"
            assert p_row["phone"] == "+34612345678"

            a_row = check.execute(
                "SELECT * FROM appointments WHERE appointment_id = ?", (appt_id,)
            ).fetchone()
            assert a_row is not None
            assert a_row["patient_id"] == real_pid
            assert a_row["status"] == "booked"

            ch_rows = check.execute(
                "SELECT action FROM changes WHERE call_id = ? ORDER BY change_id",
                (session.call_id,),
            ).fetchall()
            assert [str(r["action"]) for r in ch_rows] == ["register", "book"]
        finally:
            check.close()
    finally:
        session.finish()


async def test_list_appointments_auth_and_dual_times(tmp_path: Path) -> None:
    db_path = build_seeded_db(tmp_path)
    now = anchor_now()
    session = make_session(tmp_path, db_path=db_path, now=now, language="es")
    try:
        patient, appt = find_patient_with_future_appointment(session.db, now=now)
        pid = str(patient["patient_id"])

        # 1. Before identification -> not_identified.
        unauth = await invoke(session, "list_appointments", {"patient_id": pid})
        assert unauth["ok"] is False
        assert unauth["error"] == "not_identified"

        # 2. Identify the patient.
        session.identify(pid)

        # 3. Asking for a different patient -> wrong_patient.
        wrong = await invoke(session, "list_appointments", {"patient_id": "tp_someone_else"})
        assert wrong["ok"] is False
        assert wrong["error"] == "wrong_patient"

        # 4. Listing own appointments returns ISO + spoken times and remembers them.
        listed = await invoke(session, "list_appointments", {"patient_id": pid})
        assert listed["ok"] is True
        ids = [item["appointment_id"] for item in listed["appointments"]]
        assert str(appt["appointment_id"]) in ids

        target = next(
            item
            for item in listed["appointments"]
            if item["appointment_id"] == appt["appointment_id"]
        )
        assert target["treatment"] == str(appt["treatment_id"])
        assert target["practitioner_id"] == str(appt["practitioner_id"])
        assert target["practitioner_name"] == str(appt["practitioner_name"])

        seen = session.appointments_seen[str(appt["appointment_id"])]
        assert target["start"] == {
            "iso": iso(seen.start),
            "spoken": spoken_datetime(seen.start, "es"),
        }
        assert target["end"] == {
            "iso": iso(seen.end),
            "spoken": spoken_datetime(seen.end, "es"),
        }
    finally:
        session.finish()
