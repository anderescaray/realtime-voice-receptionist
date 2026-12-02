"""Shared fixtures and helpers for `CallSession` tests.

All database fixtures build a fresh seeded database in `tmp_path` and discover rows
via SQL or `search_slots`, never hardcoding seeded IDs or names.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

from app.session import CallControlLike, CallSession, SessionSettings
from engine.slots import MADRID, Slot, search_slots
from engine.store import utc_text
from seed.build import DEFAULT_ANCHOR, DEFAULT_SEED, build_db
from seed.timeutil import parse_local_date

FAST_SETTINGS = SessionSettings(
    horizon_days=28,
    urgency_lead_minutes=120,
    confirm_wait_secs=0.05,
    max_dob_failures=3,
)


def anchor_now(*, days: int = 0, hour: int = 9, minute: int = 30) -> datetime:
    """An aware Madrid call clock relative to `DEFAULT_ANCHOR` (always a Monday)."""
    day = parse_local_date(DEFAULT_ANCHOR) + timedelta(days=days)
    return datetime(day.year, day.month, day.day, hour, minute, tzinfo=MADRID)


def build_seeded_db(tmp_path: Path, name: str = "clinic.db") -> Path:
    """Build a fresh seeded clinic SQLite database under `tmp_path` and return its path."""
    db_path = tmp_path / name
    build_db(db_path, parse_local_date(DEFAULT_ANCHOR), DEFAULT_SEED)
    return db_path


def find_patient_id(conn: sqlite3.Connection) -> str:
    """Return one existing patient id from the database."""
    row = conn.execute("SELECT patient_id FROM patients ORDER BY patient_id LIMIT 1").fetchone()
    assert row is not None
    return str(row["patient_id"])


def find_two_patient_ids(conn: sqlite3.Connection) -> tuple[str, str]:
    """Return two distinct existing patient ids from the database."""
    rows = conn.execute("SELECT patient_id FROM patients ORDER BY patient_id LIMIT 2").fetchall()
    assert len(rows) == 2
    return str(rows[0]["patient_id"]), str(rows[1]["patient_id"])


def find_future_appointment(
    conn: sqlite3.Connection,
    *,
    now: datetime,
    min_days_ahead: int = 1,
) -> sqlite3.Row:
    """Return a booked appointment starting at least `min_days_ahead` days after `now`."""
    cutoff = utc_text(now + timedelta(days=min_days_ahead))
    row = conn.execute(
        """
        SELECT a.*, pr.name AS practitioner_name
        FROM appointments a
        JOIN practitioners pr ON pr.practitioner_id = a.practitioner_id
        WHERE a.status = 'booked'
          AND a.start_utc > ?
        ORDER BY a.start_utc, a.appointment_id
        LIMIT 1
        """,
        (cutoff,),
    ).fetchone()
    assert row is not None
    return row


def find_bookable_slot(
    conn: sqlite3.Connection,
    *,
    now: datetime,
    treatment: str = "checkup",
    practitioner_id: str | None = None,
    after: date | None = None,
    before: date | None = None,
    patient_id: str | None = None,
    exclude_appointment_id: str | None = None,
) -> Slot:
    """Return the earliest bookable slot for `treatment` from `search_slots`."""
    found = search_slots(
        conn,
        now=now,
        treatment=treatment,
        practitioner_id=practitioner_id,
        after=after,
        before=before,
        patient_id=patient_id,
        exclude_appointment_id=exclude_appointment_id,
    )
    assert found.slots, f"expected at least one bookable slot for {treatment!r}"
    return found.slots[0]


def read_events(session: CallSession) -> list[dict[str, Any]]:
    """Parse every JSONL event written to `session.log_path`."""
    if not session.log_path.exists():
        return []
    return [
        json.loads(line)
        for line in session.log_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


class FakeControl:
    """In-memory test double for `CallControl` (contracts §3.4)."""

    def __init__(self, *, play_error: Exception | None = None) -> None:
        self.played: list[str] = []
        self.busy_reasons: list[str] = []
        self.active_busy: list[str] = []
        self._play_error = play_error

    async def play(self, phrase_id: str) -> None:
        if self._play_error is not None:
            raise self._play_error
        self.played.append(phrase_id)

    @contextmanager
    def busy(self, reason: str) -> Iterator[None]:
        self.busy_reasons.append(reason)
        self.active_busy.append(reason)
        try:
            yield
        finally:
            self.active_busy.pop()


def make_session(
    tmp_path: Path,
    *,
    db_path: Path | None = None,
    now: datetime | None = None,
    language: str = "es",
    control: CallControlLike | None = None,
    settings: SessionSettings | None = None,
    call_id: str | None = None,
    **info: Any,
) -> CallSession:
    """Create a `CallSession` writing logs under `tmp_path/calls` with fast test settings."""
    return CallSession.start(
        call_id=call_id,
        now=now if now is not None else anchor_now(),
        calls_dir=tmp_path / "calls",
        db_path=db_path,
        language=language,
        control=control,
        settings=settings if settings is not None else FAST_SETTINGS,
        **info,
    )
