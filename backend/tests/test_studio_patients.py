"""Tests for the four reserved Studio patients and contract seed IDs across anchors."""

from __future__ import annotations

import re
import shutil
import sqlite3
import unicodedata
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pytest

from seed import catalogue, diary, people
from seed.build import DEFAULT_ANCHOR, DEFAULT_SEED, build_db
from seed.studio import STUDIO_PATIENTS
from seed.timeutil import (
    local_datetime,
    parse_local_date,
    parse_utc_text,
    to_utc_text,
    utc_text_to_local,
)
from seed.validate import validate

ANCHORS: tuple[str, ...] = (
    "2026-11-16",  # default
    "2026-12-21",  # spans Christmas, New Year and Epiphany closures
    "2027-03-22",  # spans March DST spring-forward change (2027-03-28)
    "2027-06-07",  # mid-year Monday
    "2027-08-09",  # August Monday spanning Assumption closure (2027-08-15)
    "2027-10-25",  # spans October DST fall-back change (2027-10-31)
    "2027-12-13",  # late-2027 Monday
)

# EU clock changes fall on a Sunday, when nobody works: these anchors check the UTC
# offset of the weeks after a change, not the transition day itself.
DST_ANCHORS: tuple[str, ...] = ("2027-03-22", "2027-10-25")

_PATIENT_ID_RE = re.compile(r"^p_\d{4}$")
_PRACTITIONER_ID_RE = re.compile(r"^d_[a-z0-9_-]+$")
_APPOINTMENT_ID_RE = re.compile(r"^a_[0-9a-f]{8}$")

_TS_OBJECT_RE = re.compile(
    r"export\s+const\s+STUDIO_PATIENTS\s*=\s*\{(?P<body>.*?)\}\s*as\s+const\s*;",
    re.DOTALL,
)
_TS_ENTRY_RE = re.compile(
    r"^\s*(?P<id>p_\d{4})\s*:\s*\{\s*"
    r'firstName:\s*"(?P<first_name>[^"]+)"\s*,\s*'
    r'lastName1:\s*"(?P<last_name1>[^"]+)"\s*,\s*'
    r'lastName2:\s*"(?P<last_name2>[^"]+)"\s*,\s*'
    r'dob:\s*"(?P<dob>\d{4}-\d{2}-\d{2})"\s*,?\s*'
    r"\}\s*,?\s*$"
)


def _norm(text: str | None) -> str:
    if not text:
        return ""
    decomposed = unicodedata.normalize("NFD", text.strip().casefold())
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")


def _identity(row: sqlite3.Row | dict[str, Any]) -> tuple[str, str, str, str]:
    return (
        _norm(row["first_name"]),
        _norm(row["last_name1"]),
        _norm(row["last_name2"]),
        str(row["dob"]).strip(),
    )


@pytest.fixture(scope="module")
def anchor_dbs(tmp_path_factory: pytest.TempPathFactory) -> dict[str, tuple[Path, list[str]]]:
    base = tmp_path_factory.mktemp("studio_anchors")
    built: dict[str, tuple[Path, list[str]]] = {}
    for anchor_str in ANCHORS:
        db_path = base / f"clinic-{anchor_str}.db"
        errors = build_db(db_path, parse_local_date(anchor_str), DEFAULT_SEED)
        built[anchor_str] = (db_path, errors)
    return built


@pytest.mark.parametrize("anchor_str", ANCHORS)
def test_reserved_patients_across_anchors(
    anchor_str: str,
    anchor_dbs: dict[str, tuple[Path, list[str]]],
) -> None:
    db_path, errors = anchor_dbs[anchor_str]
    assert errors == []

    anchor = parse_local_date(anchor_str)
    min_date = anchor + timedelta(days=7)
    diary_end = anchor + timedelta(days=27)

    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        patients = {r["patient_id"]: r for r in conn.execute("SELECT * FROM patients")}
        reserved_identities: dict[tuple[str, str, str, str], str] = {}

        for pid, spec in STUDIO_PATIENTS.items():
            assert pid in patients, f"missing reserved patient {pid} for anchor {anchor_str}"
            row = patients[pid]
            for field in ("first_name", "last_name1", "last_name2", "dob", "language"):
                assert row[field] == spec[field]
            reserved_identities[_identity(spec)] = pid

        for pid, row in patients.items():
            owner = reserved_identities.get(_identity(row))
            if owner is not None:
                assert pid == owner, f"patient {pid} collides with reserved {owner}"

        for pid in STUDIO_PATIENTS:
            rows = conn.execute(
                "SELECT appointment_id, start_utc, end_utc FROM appointments "
                "WHERE patient_id = ? AND status = 'booked'",
                (pid,),
            ).fetchall()
            qualifying = [
                r
                for r in rows
                if min_date <= utc_text_to_local(r["start_utc"]).date() <= diary_end
                and utc_text_to_local(r["end_utc"]).date() <= diary_end
            ]
            assert qualifying, (
                f"{pid} has no booked appointment on or after {min_date} for anchor {anchor_str}"
            )
    finally:
        conn.close()


def test_default_anchor_diary_unchanged(
    anchor_dbs: dict[str, tuple[Path, list[str]]],
) -> None:
    db_path, errors = anchor_dbs[DEFAULT_ANCHOR]
    assert errors == []

    min_date = parse_local_date(DEFAULT_ANCHOR) + timedelta(days=7)
    expected_qualifying = {
        "p_0097": ["a_00000868"],
        "p_0181": ["a_00000742"],
        "p_0042": ["a_00000850"],
        "p_0157": ["a_00000651"],
    }

    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        total_appts = conn.execute("SELECT COUNT(*) FROM appointments").fetchone()[0]
        assert total_appts == 882

        for r in conn.execute("SELECT patient_id FROM patients"):
            assert _PATIENT_ID_RE.fullmatch(r["patient_id"])
        for r in conn.execute("SELECT practitioner_id FROM practitioners"):
            assert _PRACTITIONER_ID_RE.fullmatch(r["practitioner_id"])
        for r in conn.execute("SELECT appointment_id FROM appointments"):
            assert _APPOINTMENT_ID_RE.fullmatch(r["appointment_id"])

        for pid, expected_ids in expected_qualifying.items():
            rows = conn.execute(
                "SELECT appointment_id, start_utc FROM appointments "
                "WHERE patient_id = ? AND status = 'booked' ORDER BY appointment_id",
                (pid,),
            ).fetchall()
            actual_ids = [
                r["appointment_id"]
                for r in rows
                if utc_text_to_local(r["start_utc"]).date() >= min_date
            ]
            assert actual_ids == expected_ids
    finally:
        conn.close()


def test_top_up_adds_missing_appointment_on_real_anchors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    patients, _ = people.generate_patients(DEFAULT_SEED)
    patient_ids = [p["patient_id"] for p in patients]

    real_ensure = diary.ensure_reserved_appointments
    recorded: dict[str, list[dict[str, Any]]] = {}

    def spy_ensure(
        appointments: list[dict[str, Any]],
        anchor: date,
        *,
        fully_booked_day: date | None = None,
    ) -> list[dict[str, Any]]:
        added = real_ensure(appointments, anchor, fully_booked_day=fully_booked_day)
        recorded[anchor.isoformat()] = added
        return added

    monkeypatch.setattr(diary, "ensure_reserved_appointments", spy_ensure)

    # Default anchor needs no top-up.
    diary.generate_appointments(parse_local_date(DEFAULT_ANCHOR), DEFAULT_SEED, patient_ids)
    assert recorded[DEFAULT_ANCHOR] == []

    # Spring DST anchor (2027-03-22) triggers top-up for p_0157.
    diary.generate_appointments(parse_local_date("2027-03-22"), DEFAULT_SEED, patient_ids)
    spring_added = recorded["2027-03-22"]
    assert spring_added
    assert "p_0157" in {row["patient_id"] for row in spring_added}
    for row in spring_added:
        assert row["status"] == "booked"
        assert row["treatment_id"] == "checkup"
        assert row["same_day_urgent"] == 0
        assert utc_text_to_local(row["start_utc"]).date() >= date(2027, 3, 29)

    # Late-2027 anchor (2027-12-13) triggers top-up for both p_0097 and p_0042.
    diary.generate_appointments(parse_local_date("2027-12-13"), DEFAULT_SEED, patient_ids)
    dec_added = recorded["2027-12-13"]
    assert {"p_0097", "p_0042"}.issubset({row["patient_id"] for row in dec_added})


def test_top_up_deterministic_order_and_skips_fully_booked_fixture() -> None:
    anchor = parse_local_date("2027-03-22")
    min_day = anchor + timedelta(days=7)  # 2027-03-29 (Monday)

    # Empty diary with fully_booked_day placed on min_day for d_iglesias:
    # first fitting slot must be on min_day, practitioner d_ferrer (first by id), at 14:00 checkup.
    appts_a: list[dict[str, Any]] = []
    appts_b: list[dict[str, Any]] = []
    added_a = diary.ensure_reserved_appointments(appts_a, anchor, fully_booked_day=min_day)
    added_b = diary.ensure_reserved_appointments(appts_b, anchor, fully_booked_day=min_day)
    assert added_a == added_b
    assert [row["patient_id"] for row in added_a] == sorted(STUDIO_PATIENTS)
    assert added_a[0]["practitioner_id"] == "d_ferrer"
    assert added_a[0]["treatment_id"] == "checkup"
    assert utc_text_to_local(added_a[0]["start_utc"]).date() == min_day
    assert utc_text_to_local(added_a[0]["start_utc"]).strftime("%H:%M") == "14:00"
    assert all(
        not (
            row["practitioner_id"] == diary.FULLY_BOOKED_PRACTITIONER
            and utc_text_to_local(row["start_utc"]).date() == min_day
        )
        for row in added_a
    )


def test_top_up_raises_when_no_slot_fits() -> None:
    anchor = parse_local_date("2027-03-22")
    min_day = anchor + timedelta(days=7)
    diary_end = anchor + timedelta(days=27)

    # Fill every practitioner's working hours across [anchor + 7, anchor + 27] with another patient.
    hours: dict[str, dict[int, list[tuple[str, str]]]] = {}
    for pid, wd, start_local, end_local in catalogue.WORKING_HOURS:
        hours.setdefault(pid, {}).setdefault(wd, []).append((start_local, end_local))

    blocked_appts: list[dict[str, Any]] = []
    day = min_day
    while day <= diary_end:
        if day.isoformat() not in catalogue.CLOSURE_DATES:
            for pid, by_wd in hours.items():
                for seg_start, seg_end in by_wd.get(day.weekday(), []):
                    blocked_appts.append(
                        {
                            "patient_id": "p_0001",
                            "practitioner_id": pid,
                            "treatment_id": "checkup",
                            "start_utc": to_utc_text(local_datetime(day, seg_start)),
                            "end_utc": to_utc_text(local_datetime(day, seg_end)),
                            "status": "booked",
                            "same_day_urgent": 0,
                            "created_by_call": None,
                        }
                    )
        day += timedelta(days=1)

    with pytest.raises(RuntimeError, match="cannot place guaranteed appointment"):
        diary.ensure_reserved_appointments(blocked_appts, anchor)


@pytest.mark.parametrize("anchor_str", DST_ANCHORS)
def test_dst_anchors_qualifying_appointments_in_working_hours(
    anchor_str: str,
    anchor_dbs: dict[str, tuple[Path, list[str]]],
) -> None:
    db_path, errors = anchor_dbs[anchor_str]
    assert errors == []

    anchor = parse_local_date(anchor_str)
    min_date = anchor + timedelta(days=7)

    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        hours: dict[tuple[str, int], list[tuple[str, str]]] = {}
        for r in conn.execute(
            "SELECT practitioner_id, weekday, start_local, end_local FROM working_hours"
        ):
            hours.setdefault((r["practitioner_id"], r["weekday"]), []).append(
                (r["start_local"], r["end_local"])
            )
        tmins = {
            r["treatment_id"]: int(r["minutes"])
            for r in conn.execute("SELECT treatment_id, minutes FROM treatments")
        }
        closures = {r["date"] for r in conn.execute("SELECT date FROM closures")}
        absences: dict[str, list[tuple[date, date]]] = {}
        for r in conn.execute("SELECT practitioner_id, start_date, end_date FROM absences"):
            absences.setdefault(r["practitioner_id"], []).append(
                (parse_local_date(r["start_date"]), parse_local_date(r["end_date"]))
            )

        for pid in STUDIO_PATIENTS:
            rows = conn.execute(
                "SELECT practitioner_id, treatment_id, start_utc, end_utc "
                "FROM appointments WHERE patient_id = ? AND status = 'booked'",
                (pid,),
            ).fetchall()
            qualifying = [r for r in rows if utc_text_to_local(r["start_utc"]).date() >= min_date]
            assert qualifying
            for appt in qualifying:
                loc_start = utc_text_to_local(appt["start_utc"])
                loc_end = utc_text_to_local(appt["end_utc"])
                assert loc_start.date() == loc_end.date()
                assert loc_start.minute % 15 == 0 and loc_start.second == 0
                assert loc_start.date().isoformat() not in closures
                assert not any(
                    s <= loc_start.date() <= e for s, e in absences.get(appt["practitioner_id"], [])
                )

                elapsed_mins = int(
                    (
                        parse_utc_text(appt["end_utc"]) - parse_utc_text(appt["start_utc"])
                    ).total_seconds()
                    // 60
                )
                assert elapsed_mins == tmins[appt["treatment_id"]]

                start_hhmm = loc_start.strftime("%H:%M")
                end_hhmm = loc_end.strftime("%H:%M")
                segs = hours.get((appt["practitioner_id"], loc_start.weekday()), [])
                assert any(
                    seg_start <= start_hhmm and end_hhmm <= seg_end for seg_start, seg_end in segs
                ), (
                    f"{pid} on {anchor_str}: {start_hhmm}-{end_hhmm} outside {segs} "
                    f"for {appt['practitioner_id']}"
                )
    finally:
        conn.close()


def test_reserved_patients_preserved_for_different_seed(tmp_path: Path) -> None:
    db_path = tmp_path / "alt-seed.db"
    errors = build_db(db_path, parse_local_date(DEFAULT_ANCHOR), DEFAULT_SEED + 7)
    assert errors == []


def test_validate_reports_reserved_patient_violations(
    anchor_dbs: dict[str, tuple[Path, list[str]]],
    tmp_path: Path,
) -> None:
    base_db, errors = anchor_dbs[DEFAULT_ANCHOR]
    assert errors == []

    # 1. Altered detail on a reserved patient.
    bad_detail = tmp_path / "bad_detail.db"
    shutil.copy(base_db, bad_detail)
    with sqlite3.connect(bad_detail) as conn:
        conn.execute("UPDATE patients SET dob = '1980-01-01' WHERE patient_id = 'p_0097'")
        conn.commit()
    errs = validate(bad_detail)
    assert any("p_0097" in e and "dob" in e for e in errs)

    # 2. Missing reserved patient.
    missing = tmp_path / "missing.db"
    shutil.copy(base_db, missing)
    with sqlite3.connect(missing) as conn:
        conn.execute("DELETE FROM appointments WHERE patient_id = 'p_0042'")
        conn.execute("DELETE FROM patients WHERE patient_id = 'p_0042'")
        conn.commit()
    errs = validate(missing)
    assert any("p_0042" in e and "missing" in e for e in errs)

    # 3. Duplicate identity (ignoring case and accents) on another patient.
    duplicate = tmp_path / "duplicate.db"
    shutil.copy(base_db, duplicate)
    with sqlite3.connect(duplicate) as conn:
        conn.execute(
            "UPDATE patients SET first_name = 'miguel', last_name1 = 'nunez', "
            "last_name2 = 'perez', dob = '1977-05-06' WHERE patient_id = 'p_0001'"
        )
        conn.commit()
    errs = validate(duplicate)
    assert any("p_0001" in e and "p_0097" in e for e in errs)

    # 4. Missing qualifying booked appointment (>= anchor + 7).
    no_qualifying = tmp_path / "no_qualifying.db"
    shutil.copy(base_db, no_qualifying)
    with sqlite3.connect(no_qualifying) as conn:
        conn.execute("UPDATE appointments SET status = 'cancelled' WHERE patient_id = 'p_0181'")
        conn.commit()
    errs = validate(no_qualifying)
    assert any("p_0181" in e and "no booked appointment" in e for e in errs)


def test_frontend_studio_patients_matches_seed() -> None:
    repo_root = Path(__file__).resolve().parent.parent.parent
    ts_path = repo_root / "frontend" / "src" / "studio" / "patients.ts"
    text = ts_path.read_text(encoding="utf-8")

    obj_match = _TS_OBJECT_RE.search(text)
    assert obj_match is not None, "STUDIO_PATIENTS not found in frontend/src/studio/patients.ts"

    body_lines = [
        line
        for line in obj_match.group("body").splitlines()
        if line.strip() and not line.strip().startswith("//")
    ]
    parsed: dict[str, dict[str, str]] = {}
    for line in body_lines:
        m = _TS_ENTRY_RE.match(line)
        assert m is not None, f"unrecognized STUDIO_PATIENTS line: {line!r}"
        pid = m.group("id")
        assert pid not in parsed, f"duplicate key in STUDIO_PATIENTS: {pid}"
        parsed[pid] = {
            "first_name": m.group("first_name"),
            "last_name1": m.group("last_name1"),
            "last_name2": m.group("last_name2"),
            "dob": m.group("dob"),
        }

    expected = {
        pid: {
            "first_name": spec["first_name"],
            "last_name1": spec["last_name1"],
            "last_name2": spec["last_name2"],
            "dob": spec["dob"],
        }
        for pid, spec in STUDIO_PATIENTS.items()
    }
    assert parsed == expected
