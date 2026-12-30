"""Single-call capabilities. Never serialize a session or raw log event."""

import hashlib
import os
import re
import secrets
from contextlib import asynccontextmanager, closing
from datetime import UTC, datetime, timedelta

import anyio
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse

from app import config
from app.call_log import CALL_ID_RE, parse_jsonl
from engine.store import add_review_link, open_db, utc_text

router = APIRouter()
PRIVATE = {
    "Cache-Control": "private, no-store",
    "Referrer-Policy": "no-referrer",
    "X-Robots-Tag": "noindex",
}
DIST = config.ROOT / "frontend" / "dist"


def digest(token):
    return hashlib.sha256(token.encode()).hexdigest()


def reserve(session):
    """Make expiry durable before logging any public call, even if finish fails."""
    if not session.db_path.is_file():
        raise FileNotFoundError("Seed the clinic database before taking public calls")
    if not CALL_ID_RE.fullmatch(session.call_id):
        raise ValueError("Invalid public call identifier")
    # Random placeholder has no corresponding bearer token.
    with closing(open_db(session.db_path)) as db:
        add_review_link(
            db,
            call_id=session.call_id,
            token_sha256=secrets.token_hex(32),
            expires_utc=datetime.now(UTC) + timedelta(days=config.REVIEW_LINK_DAYS),
        )


def issue(session):
    token = secrets.token_urlsafe(32)
    expires = datetime.now(UTC) + timedelta(days=config.REVIEW_LINK_DAYS)
    updated = session.db.execute(
        "UPDATE review_links SET token_sha256=?, expires_utc=? WHERE call_id=?",
        (digest(token), utc_text(expires), session.call_id),
    )
    if not updated.rowcount:
        raise RuntimeError("Missing review expiry reservation")
    session.log("review_link_created", expires_at=utc_text(expires))
    return token


def resolve(token):
    if re.fullmatch(r"[a-zA-Z0-9_-]{43}", token) and config.CLINIC_DB.is_file():
        with closing(open_db(config.CLINIC_DB)) as db:
            row = db.execute(
                "SELECT call_id FROM review_links WHERE token_sha256=? AND expires_utc>?",
                (digest(token), utc_text(datetime.now(UTC))),
            ).fetchone()
            if row and CALL_ID_RE.fullmatch(row[0]):
                return row[0]
    raise HTTPException(404, headers=PRIVATE)


# Project only safe scheduling fields. Drop free text, identifiers, arbitrary
# provider arguments and nested patient records, even on failed lookups.
FIELDS = set(
    [
        "treatment",
        "day",
        "date",
        "part_of_day",
        "window_start",
        "window_end",
        "same_day",
        "urgent",
        "change",
        "topic",
        "reason",
        "discarded",
    ]
)


def project(value):
    if not isinstance(value, dict):
        return {}
    out = {k: v for k, v in value.items() if k in FIELDS and type(v) in (str, int, bool)}
    for k in ("start", "end"):
        stamp = value.get(k)
        if isinstance(stamp, dict) and isinstance(stamp.get("iso"), str):
            out[k] = stamp["iso"]
    return out


def timeline(events):
    steps = []
    pending = {}
    for e in events:
        kind = e["kind"]
        step = {"kind": kind, "t": e["t"]}
        if kind == "transcript":
            steps.append(step | {k: e[k] for k in ("role", "text", "speech", "echo") if k in e})
        elif kind == "tool_call" and isinstance(e.get("id"), str):
            name = e.get("name")
            if not isinstance(name, str) or not re.fullmatch("[a-z_]{1,48}", name):
                continue
            args = {} if name == "find_patient" else project(e.get("args"))
            pending[e["id"]] = step | dict(id=str(len(steps)), name=name, args=args)
            steps.append(pending[e["id"]])
        elif kind == "tool_result" and isinstance(e.get("id"), str):
            call = pending.pop(e["id"], None)
            if not call:
                continue
            result = e.get("result")
            result = result if isinstance(result, dict) else {}
            if call["name"] == "find_patient":
                count = result.get("name_matches")
                safe = (
                    {"identified": True}
                    if result.get("identified")
                    else {"name_matches": count if type(count) is int else 0}
                )
            else:
                safe = project(result) | {"ok": e.get("ok") is True}
                for key in ("slots", "appointments"):
                    if isinstance(result.get(key), list):
                        safe[key] = [project(item) for item in result[key]]
                if "summary" in result:
                    safe["summary"] = project(result["summary"])
            steps.append(step | dict(id=call["id"], result=safe))
    return steps


def recording(cid):
    path = config.RECORDINGS_DIR / f"{cid}.wav"
    return path if path.is_file() and not path.is_symlink() else None


@router.get("/r/{token}")
def review(token: str, request: Request):
    if request.query_params:
        raise HTTPException(404, headers=PRIVATE)
    cid = resolve(token)
    path = config.CALLS_DIR / f"{cid}.jsonl"
    if path.is_symlink() or not path.is_file():
        raise HTTPException(404, headers=PRIVATE)
    if "text/html" in request.headers.get("accept", "") and (DIST / "index.html").is_file():
        return FileResponse(DIST / "index.html", headers=PRIVATE)
    try:
        events, _ = parse_jsonl(path)
    except OSError:
        raise HTTPException(404, headers=PRIVATE) from None
    return JSONResponse(
        {"events": timeline(events), "audio": bool(recording(cid))}, headers=PRIVATE
    )


class RecordingResponse(FileResponse):
    """Pin the recording before sending headers, retaining Starlette range support."""

    @asynccontextmanager
    async def _open_file(self):
        yield self.stream

    async def __call__(self, scope, receive, send):
        try:
            self.stream = await anyio.open_file(self.path, "rb")
        except FileNotFoundError:
            raise HTTPException(404, headers=PRIVATE) from None
        async with self.stream:
            self.stat_result = os.fstat(self.stream.fileno())
            self.set_stat_headers(self.stat_result)
            # pathsend would reopen a path which the purge may have unlinked.
            extensions = dict(scope.get("extensions", {}))
            extensions.pop("http.response.pathsend", None)
            await super().__call__(scope | {"extensions": extensions}, receive, send)


@router.get("/r/{token}/audio")
def audio(token: str, request: Request):
    if request.query_params:
        raise HTTPException(404, headers=PRIVATE)
    path = recording(resolve(token))
    if not path:
        raise HTTPException(404, headers=PRIVATE)
    return RecordingResponse(path, media_type="audio/wav", headers=PRIVATE)
