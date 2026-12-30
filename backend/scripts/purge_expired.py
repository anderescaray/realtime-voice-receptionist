"""Run hourly via python -m scripts.purge_expired and at server startup."""

import json
import sqlite3
from contextlib import closing
from datetime import UTC, datetime

from loguru import logger

from app import config
from app.call_log import CALL_ID_RE
from app.reviews import digest
from engine.store import StoreError, expired_calls, open_db, purge_call, utc_text


def purge():
    if not config.CLINIC_DB.is_file():
        return
    failures = 0
    now = datetime.now(UTC)
    with closing(open_db(config.CLINIC_DB)) as db:
        for cid in expired_calls(db, now=now):
            if not CALL_ID_RE.fullmatch(cid):
                continue
            try:
                purge_one(db, cid, now)
            except (OSError, sqlite3.Error, StoreError):
                failures += 1
    if failures:
        logger.error("Expired call purge or audit failed for {} calls", failures)
    return failures


def purge_one(db, cid, now):
    # Keep the expiry row available for retry until every unlink succeeds.
    for directory, suffix in (
        (config.CALLS_DIR, ".jsonl"),
        (config.RECORDINGS_DIR, ".wav"),
        (config.RECORDINGS_DIR, ".timing.json"),
    ):
        (directory / f"{cid}{suffix}").unlink(missing_ok=True)
    try:
        counts = purge_call(db, cid, now=now)
    except StoreError:
        if db.execute("SELECT 1 FROM review_links WHERE call_id=?", (cid,)).fetchone():
            raise
        return  # concurrent purge
    with (config.CLINIC_DB.parent / "purge.log").open("a", encoding="utf8") as log:
        # Do not retain the raw call identifier in the audit trail.
        print(
            json.dumps(dict(call_sha256=digest(cid), time=utc_text(now), counts=counts)),
            file=log,
        )


if __name__ == "__main__":
    raise SystemExit(bool(purge()))
