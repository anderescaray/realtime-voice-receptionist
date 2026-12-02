"""Shared helpers for clinic tool tests (`test_tools_*.py`).

Reuses `tests.session_fixtures` and discovers rows via SQL or inserts synthetic
rows with invented IDs and names so tests never hardcode seeded IDs or names.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta
from typing import Any

from app.names import name_matches
from app.session import CallSession
from app.tools import ERROR_CODES, call_tool
from engine.slots import MADRID, search_slots
from engine.store import all_patients, utc_text
from seed.build import DEFAULT_ANCHOR
from seed.timeutil import parse_local_date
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

__all__ = [
    "FAST_SETTINGS",
    "FakeControl",
    "SEEN_ERROR_CODES",
    "assert_unseeded_name",
    "TRIAGE_NO_FLAGS",
    "anchor_now",
    "build_seeded_db",
    "find_bookable_slot",
    "find_free_practitioner",
    "find_future_appointment",
    "find_patient_id",
    "find_patient_with_future_appointment",
    "find_practitioner_for",
    "find_practitioner_without",
    "find_two_distinct_unique_patients",
    "find_two_patient_ids",
    "find_unique_patient",
    "find_working_urgency_now",
    "insert_appointment",
    "insert_patient",
    "invoke",
    "make_session",
    "read_events",
]

SEEN_ERROR_CODES: set[str] = set()

TRIAGE_NO_FLAGS: dict[str, bool] = {
    "pain": True,
    "swelling": False,
    "fever": False,
    "breathing_difficulty": False,
    "trauma": False,
    "heavy_bleeding": False,
}


async def invoke(
    session: CallSession,
    name: str,
    args: dict[str, Any] | str | None = None,
    *,
    tool_call_id: str | None = None,
) -> dict[str, Any]:
    """Call `call_tool` and verify every refusal code belongs to `ERROR_CODES`."""
    result = await call_tool(session, name, args, tool_call_id=tool_call_id)
    assert isinstance(result, dict)
    assert isinstance(result.get("ok"), bool)
    if not result["ok"]:
        code = result.get("error")
        assert isinstance(code, str)
        assert code in ERROR_CODES, f"refusal code {code!r} not in ERROR_CODES"
        assert isinstance(result.get("message"), str) and result["message"].strip()
        SEEN_ERROR_CODES.add(code)
    return result


def find_unique_patient(conn: sqlite3.Connection) -> sqlite3.Row:
    """Return a seeded patient whose folded `(first_name, last_name1)` is unique in `patients`."""
    rows = all_patients(conn)
    for row in rows:
        spoken = f"{row['first_name']} {row['last_name1']}"
        matches = [
            other
            for other in rows
            if name_matches(spoken, str(other["first_name"]), str(other["last_name1"]))
        ]
        if len(matches) == 1:
            return row
    raise AssertionError("expected at least one uniquely named patient in seeded DB")


def find_two_distinct_unique_patients(conn: sqlite3.Connection) -> tuple[sqlite3.Row, sqlite3.Row]:
    """Return two distinct seeded patients each with a unique folded name."""
    rows = all_patients(conn)
    found: list[sqlite3.Row] = []
    for row in rows:
        spoken = f"{row['first_name']} {row['last_name1']}"
        matches = [
            other
            for other in rows
            if name_matches(spoken, str(other["first_name"]), str(other["last_name1"]))
        ]
        if len(matches) == 1:
            found.append(row)
            if len(found) == 2:
                return found[0], found[1]
    raise AssertionError("expected at least two uniquely named patients in seeded DB")


def find_patient_with_future_appointment(
    conn: sqlite3.Connection,
    *,
    now: datetime,
    min_days_ahead: int = 1,
) -> tuple[sqlite3.Row, sqlite3.Row]:
    """Return `(patient_row, appointment_row)` for a future booked appointment."""
    appt = find_future_appointment(conn, now=now, min_days_ahead=min_days_ahead)
    patient = conn.execute(
        "SELECT * FROM patients WHERE patient_id = ?",
        (str(appt["patient_id"]),),
    ).fetchone()
    assert patient is not None
    return patient, appt


def find_practitioner_for(conn: sqlite3.Connection, treatment: str) -> str:
    """Return one practitioner id who performs `treatment`."""
    row = conn.execute(
        """
        SELECT practitioner_id FROM practitioner_treatments
        WHERE treatment_id = ?
        ORDER BY practitioner_id
        LIMIT 1
        """,
        (treatment,),
    ).fetchone()
    assert row is not None, f"no practitioner performs {treatment!r}"
    return str(row["practitioner_id"])


def find_practitioner_without(conn: sqlite3.Connection, treatment: str) -> str:
    """Return one practitioner id who does NOT perform `treatment`."""
    row = conn.execute(
        """
        SELECT p.practitioner_id
        FROM practitioners p
        WHERE p.practitioner_id NOT IN (
            SELECT practitioner_id FROM practitioner_treatments WHERE treatment_id = ?
        )
        ORDER BY p.practitioner_id
        LIMIT 1
        """,
        (treatment,),
    ).fetchone()
    assert row is not None, f"every practitioner performs {treatment!r}"
    return str(row["practitioner_id"])


def find_free_practitioner(
    conn: sqlite3.Connection,
    *,
    start: datetime,
    end: datetime,
    exclude: str | None = None,
) -> str:
    """Return a practitioner with no booked appointment overlapping `[start, end)`.

    If every seeded practitioner is busy during that span, inserts a synthetic test
    practitioner so tests never collide with seeded diary rows.
    """
    row = conn.execute(
        """
        SELECT p.practitioner_id
        FROM practitioners p
        WHERE (? IS NULL OR p.practitioner_id <> ?)
          AND p.practitioner_id NOT IN (
              SELECT a.practitioner_id
              FROM appointments a
              WHERE a.status = 'booked'
                AND a.start_utc < ?
                AND a.end_utc > ?
          )
        ORDER BY p.practitioner_id
        LIMIT 1
        """,
        (exclude, exclude, utc_text(end), utc_text(start)),
    ).fetchone()
    if row is not None:
        return str(row["practitioner_id"])

    synth_id = "d_test_free"
    conn.execute(
        """
        INSERT OR IGNORE INTO practitioners (practitioner_id, name, role, languages)
        VALUES (?, 'Dr. Test Libre', 'dentist', 'es,en')
        """,
        (synth_id,),
    )
    return synth_id


def find_working_urgency_now(conn: sqlite3.Connection) -> tuple[datetime, str]:
    """Find a weekday morning clock near `DEFAULT_ANCHOR` that has same-day urgency slots.

    Returns `(call_now, practitioner_id)` where `call_now` is at 09:00 Madrid and
    `search_slots(..., treatment="urgency", before=call_now.date())` finds at least one
    same-day slot (≥ 120 min ahead) for `practitioner_id`.
    """
    anchor = parse_local_date(DEFAULT_ANCHOR)
    for offset in range(14):
        day = anchor + timedelta(days=offset)
        if day.weekday() >= 5:
            continue
        candidate_now = datetime(day.year, day.month, day.day, 9, 0, tzinfo=MADRID)
        found = search_slots(
            conn,
            now=candidate_now,
            treatment="urgency",
            after=day,
            before=day,
        )
        if found.slots:
            return candidate_now, found.slots[0].practitioner_id
    raise AssertionError("expected a working weekday near DEFAULT_ANCHOR with urgency slots")


def assert_unseeded_name(conn: sqlite3.Connection, spoken: str) -> None:
    """Fail fast if a name the tests invent matches a patient the seed generated.

    Tests assert exact match counts, so an invented name must not match any seeded
    patient (rows not inserted by the tests, whose ids start with `tp_`).
    """
    clash = [
        str(row["patient_id"])
        for row in all_patients(conn)
        if not str(row["patient_id"]).startswith("tp_")
        and name_matches(spoken, str(row["first_name"]), str(row["last_name1"]))
    ]
    assert not clash, f"seeded patients {clash} match the test name {spoken!r}; pick another"


def insert_patient(
    conn: sqlite3.Connection,
    *,
    patient_id: str,
    first_name: str,
    last_name1: str,
    last_name2: str | None = None,
    dob: str,
    phone: str = "+442079460900",
    language: str = "es",
) -> None:
    """Insert a synthetic test patient directly into `patients`.

    Tests assert exact match counts, so the invented name must not match any patient
    the seed generated (rows not inserted by the tests, whose ids start with `tp_`).
    """
    assert_unseeded_name(conn, " ".join(p for p in (first_name, last_name1, last_name2) if p))
    conn.execute(
        """
        INSERT INTO patients (
            patient_id, first_name, last_name1, last_name2, dob, phone, language
        ) VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (patient_id, first_name, last_name1, last_name2, dob, phone, language),
    )


def insert_appointment(
    conn: sqlite3.Connection,
    *,
    appointment_id: str,
    patient_id: str,
    practitioner_id: str,
    treatment_id: str,
    start: datetime,
    end: datetime,
    status: str = "booked",
    same_day_urgent: int = 0,
) -> None:
    """Insert a synthetic test appointment directly into `appointments`."""
    conn.execute(
        """
        INSERT INTO appointments (
            appointment_id, patient_id, practitioner_id, treatment_id,
            start_utc, end_utc, status, same_day_urgent
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            appointment_id,
            patient_id,
            practitioner_id,
            treatment_id,
            utc_text(start),
            utc_text(end),
            status,
            same_day_urgent,
        ),
    )
