"""Restore the demo diary nightly at 04:00 Europe/Madrid (timer managed by OP-02)."""

import argparse
from contextlib import closing
from datetime import UTC, date, datetime
from pathlib import Path

from app import config
from engine.store import open_db, reset_diary
from seed.diary import generate_appointments
from seed.people import generate_patients


def regenerate(anchor: date, seed: int):
    patients, _ = generate_patients(seed)
    rows, _ = generate_appointments(anchor, seed, [p["patient_id"] for p in patients])
    return {row["appointment_id"]: row for row in rows}


def reset(path: Path) -> tuple[int, list[str]]:
    if not path.is_file():
        raise ValueError("Database missing, no seed_anchor")
    with closing(open_db(path)) as conn:
        return reset_diary(conn, regenerate, now=datetime.now(UTC))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=config.CLINIC_DB)
    try:
        restored, cancelled = reset(parser.parse_args().db)
    except ValueError as exc:
        parser.error(str(exc))
    print(f"Seeded appointments restored: {restored}")
    print(f"Overlapping call appointments cancelled: {len(cancelled)}")
    for appointment_id in cancelled:
        print(f"Cancelled {appointment_id} due to overlap with a restored seed booking")


if __name__ == "__main__":
    main()
