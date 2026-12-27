import json
from contextlib import closing
from datetime import date

import pytest

from engine.store import StoreError, open_db
from scripts.reset_demo import reset
from seed.build import build_db


def snapshot(conn):
    return {
        table: [tuple(row) for row in conn.execute(f"SELECT * FROM {table} ORDER BY 1")]
        for table in ("patients", "appointments", "messages", "review_links", "changes")
    }


@pytest.mark.parametrize("conflict", ["patient_id", "practitioner_id"])
def test_restore(tmp_path, conflict):
    path = tmp_path / "demo.db"
    build_db(path, date(2026, 11, 23), 123)
    with closing(open_db(path)) as db:
        first, second = db.execute(
            "SELECT * FROM appointments WHERE status='booked' LIMIT 2"
        ).fetchall()
        db.execute("INSERT INTO patients VALUES ('new','A','B',NULL,'1990-01-01','+340','es','c')")
        db.execute("INSERT INTO messages VALUES ('m','c','A','+340','msg',0,'time')")
        db.execute("INSERT INTO changes VALUES (1,'c:1','c','book','{}','time')")
        db.execute("INSERT INTO review_links VALUES ('hash','c','time')")
        other = db.execute(
            "SELECT practitioner_id FROM practitioners WHERE practitioner_id!=?",
            (first["practitioner_id"],),
        ).fetchone()[0]
        db.execute(
            """INSERT INTO appointments VALUES ('keep','new',?,?,
                   '2040-01-01T10:00:00Z','2040-01-01T11:00:00Z','booked',0,'c')""",
            (other, first["treatment_id"]),
        )
        before = snapshot(db)
        db.execute(
            """UPDATE appointments SET practitioner_id=?,start_utc='2041-01-01T10:00:00Z',
                     end_utc='2041-01-01T11:00:00Z' WHERE appointment_id=?""",
            (other, first["appointment_id"]),
        )
        db.execute(
            "UPDATE appointments SET status='cancelled' WHERE appointment_id=?",
            (second["appointment_id"],),
        )
        db.execute(
            """INSERT INTO appointments VALUES ('overlap',?,?,?,?,?,'booked',0,'c')""",
            (
                first["patient_id"] if conflict == "patient_id" else "new",
                first["practitioner_id"] if conflict == "practitioner_id" else other,
                first["treatment_id"],
                first["start_utc"],
                first["end_utc"],
            ),
        )
        assert reset(path) == (2, ["overlap"])
        after = snapshot(db)
        overlap = after["appointments"].pop()
        change = dict(db.execute("SELECT * FROM changes WHERE change_id=2").fetchone())
        after["changes"].pop()
        assert (change["call_id"], change["action"]) == ("c", "demo_reset")
        details = json.loads(change["details"])
        rows = [details[key]["appointment"] for key in ("before", "after")]
        assert [r["appointment_id"] for r in rows] == ["overlap"] * 2
        assert [r["status"] for r in rows] == ["booked", "cancelled"]
        assert overlap[0] == "overlap" and overlap[6] == "cancelled" and overlap[-1] == "c"
        assert after == before
        restored = snapshot(db)
        assert reset(path) == (0, [])
        assert snapshot(db) == restored
        db.execute("DELETE FROM meta WHERE key='seed_anchor'")
        with pytest.raises(ValueError, match="seed_anchor"):
            reset(path)
        assert snapshot(db) == restored


def test_swapped_deleted_and_wrong_treatment(tmp_path):
    path = tmp_path / "demo.db"
    build_db(path, date(2026, 11, 23), 123)
    with closing(open_db(path)) as db:
        before = snapshot(db)
        first, second, deleted, wrong = db.execute(
            """SELECT * FROM appointments WHERE status='booked'
               ORDER BY practitioner_id, start_utc LIMIT 4"""
        ).fetchall()
        db.execute(
            "UPDATE appointments SET status='cancelled' WHERE appointment_id=?",
            (first["appointment_id"],),
        )
        for target, slot in ((second, first), (first, second)):
            db.execute(
                """UPDATE appointments SET start_utc=?,end_utc=?,status='booked'
                          WHERE appointment_id=?""",
                (slot["start_utc"], slot["end_utc"], target["appointment_id"]),
            )
        db.execute("DELETE FROM appointments WHERE appointment_id=?", (deleted["appointment_id"],))
        db.execute(
            """UPDATE appointments SET treatment_id=(
                       SELECT treatment_id FROM treatments WHERE treatment_id!=? LIMIT 1)
                       WHERE appointment_id=?""",
            (wrong["treatment_id"], wrong["appointment_id"]),
        )
        assert reset(path) == (4, [])
        assert snapshot(db) == before
        assert reset(path) == (0, [])


def test_bad_anchor_rolls_back(tmp_path):
    path = tmp_path / "demo.db"
    build_db(path, date(2026, 11, 23), 123)
    with closing(open_db(path)) as db:
        db.execute("UPDATE appointments SET status='cancelled'")
        db.execute("UPDATE meta SET value='2026-11-24' WHERE key='seed_anchor'")
        before = snapshot(db)
        with pytest.raises(ValueError, match="seed_anchor"):
            reset(path)
        assert snapshot(db) == before


def test_insert_failure_rolls_back_restores_and_cancellations(tmp_path):
    path = tmp_path / "demo.db"
    build_db(path, date(2026, 11, 23), 123)
    with closing(open_db(path)) as db:
        changed, collision = db.execute(
            "SELECT appointment_id FROM appointments WHERE status='booked' LIMIT 2"
        ).fetchall()
        db.execute("UPDATE appointments SET status='cancelled' WHERE appointment_id=?", changed)
        db.execute(
            """INSERT INTO appointments SELECT 'overlap',patient_id,practitioner_id,
                      treatment_id,start_utc,end_utc,'booked',0,'c' FROM appointments
                      WHERE appointment_id=?""",
            changed,
        )
        db.execute("UPDATE appointments SET created_by_call='c' WHERE appointment_id=?", collision)
        before = snapshot(db)
        with pytest.raises(StoreError, match="bad_change"):
            reset(path)
        assert snapshot(db) == before
