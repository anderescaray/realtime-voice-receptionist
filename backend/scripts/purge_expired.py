"""Run hourly via python -m scripts.purge_expired and at server startup."""

import json
from contextlib import closing
from datetime import UTC, datetime

from app import config
from app.call_log import CALL_ID_RE
from app.reviews import digest
from engine.store import StoreError, expired_calls, open_db, purge_call, utc_text


def purge():
    if not config.CLINIC_DB.is_file():
        return
    now = datetime.now(UTC)
    with closing(open_db(config.CLINIC_DB)) as db:
        for cid in expired_calls(db, now=now):
            if not CALL_ID_RE.fullmatch(cid):
                continue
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
                continue  # concurrent purge
            with (config.CLINIC_DB.parent / "purge.log").open("a", encoding="utf8") as log:
                # Do not retain the raw call identifier in the audit trail.
                print(
                    json.dumps(dict(call_sha256=digest(cid), time=utc_text(now), counts=counts)),
                    file=log,
                )


if __name__ == "__main__":
    purge()
