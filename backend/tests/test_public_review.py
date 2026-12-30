import asyncio
import secrets
import sqlite3
from contextlib import closing
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import httpx
import pytest

from app import admission, config, reviews, server
from app.reviews import digest
from app.session import CallSession
from engine.store import open_db
from scripts.purge_expired import purge
from tests.session_fixtures import build_seeded_db


@pytest.fixture
def clinic(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CLINIC_DB", build_seeded_db(tmp_path))
    monkeypatch.setattr(config, "CALLS_DIR", tmp_path / "calls")
    monkeypatch.setattr(config, "RECORDINGS_DIR", tmp_path / "recordings")
    config.RECORDINGS_DIR.mkdir()
    return tmp_path


def finished(channel, text):
    s = CallSession.start(channel=channel)
    s.log("transcript", text=text, role="caller", echo=True)
    s.log("tool_call", id="secret", name="find_patient", args={"name": "secret"})
    s.log(
        "tool_result",
        id="secret",
        ok=True,
        result={"identified": None, "name_matches": 2, "hint": "secret"},
    )
    s.log("tool_call", id="other", name="book", args={"phone": "secret", "treatment": "exam"})
    s.log("tool_result", id="other", ok=True, result={"summary": {"patient_id": "secret"}})
    s.log("voice_error", error="secret")
    for suffix in (".wav", ".timing.json"):
        (config.RECORDINGS_DIR / f"{s.call_id}{suffix}").write_text(text)
    s.finish()
    s.finish()
    return s


def client():
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=server.app), base_url="http://test")


async def test_only_one_call(clinic):
    a = finished("browser", "first")
    b = finished("phone", "second")
    assert len(a.review_token) == 43 and a.review_token != b.review_token
    assert a.review_token not in a.log_path.read_text()
    assert a.log_path.read_text().count("review_link_created") == 1
    with closing(open_db(config.CLINIC_DB)) as db:
        assert db.execute(
            "SELECT token_sha256 FROM review_links WHERE call_id=?", (a.call_id,)
        ).fetchone()[0] == digest(a.review_token)
    async with client() as c:
        url = f"/r/{a.review_token}"
        response = await c.get(url)
        assert response.status_code == 200 and "no-store" in response.headers["cache-control"]
        assert "first" in response.text
        assert all(x not in response.text for x in ("second", a.call_id, "secret", "voice_error"))
        assert response.json()["events"][2]["result"] == {"name_matches": 2}
        assert (await c.get(url + "/audio")).content == b"first"
        assert (await c.get(f"/r/{b.review_token}/audio")).content == b"second"
        for path in (
            "/api/calls",
            "/api/overview",
            "/r",
            "/r/bad",
            "/r/" + secrets.token_urlsafe(32),
            f"/r/{b.review_token}/{a.call_id}",
            f"/r/{b.review_token}?call_id={a.call_id}",
            f"/r/{b.review_token}/audio?call_id={a.call_id}",
            f"/api/calls/{a.call_id}",
        ):
            assert (await c.get(path)).status_code == 404


async def test_expiry_erases_files_and_rows(clinic):
    s = finished("browser", "expired")
    cid = s.call_id
    keep = [finished(channel, "keep") for channel in ("bench", "eval", "browser")]
    assert not keep[0].review_token and not keep[1].review_token
    with closing(open_db(config.CLINIC_DB)) as db:
        db.execute(
            "UPDATE review_links SET expires_utc='2000-01-01T00:00:00Z' WHERE call_id=?", (cid,)
        )
        db.execute("INSERT INTO messages VALUES('m',?,'a','b','c',0,'d')", (cid,))
        db.execute("INSERT INTO changes VALUES(NULL,'k',?,'book','{}','d')", (cid,))
        db.execute(
            "UPDATE patients SET created_by_call=? WHERE patient_id"
            "= (SELECT patient_id FROM appointments LIMIT 1)",
            (cid,),
        )
        db.execute(
            "UPDATE appointments SET created_by_call=? WHERE rowid"
            "= (SELECT rowid FROM appointments LIMIT 1)",
            (cid,),
        )
    async with client() as c:
        for tail in ("", "/audio"):
            assert (await c.get(f"/r/{s.review_token}{tail}")).status_code == 404
    purge()
    purge()
    assert not list(clinic.rglob(f"*{cid}*"))
    assert all(call.log_path.exists() for call in keep)
    assert cid not in (clinic / "purge.log").read_text()
    with closing(open_db(config.CLINIC_DB)) as db:
        assert cid not in "\n".join(db.iterdump())
        assert not db.execute("PRAGMA foreign_key_check").fetchall()


async def test_pickup_once(monkeypatch):
    monkeypatch.setattr(server, "ready", {"receipt": "token"})
    async with client() as c:
        for value, status in [("wrong", 404), ("receipt", 200), ("receipt", 404)]:
            response = await c.post("/api/review-link", json={"receipt": value})
            assert response.status_code == status
            if status == 200:
                assert response.json() == {"path": "/r/token"}


def test_reserve_before_logging_and_finish_failure(clinic, monkeypatch):
    with pytest.raises(FileNotFoundError):
        CallSession.start(channel="browser", db_path=clinic / "missing.db")
    assert not list(config.CALLS_DIR.glob("*.jsonl"))
    s = CallSession.start(channel="browser")
    monkeypatch.setattr(reviews, "issue", Mock(side_effect=sqlite3.OperationalError("locked")))
    with pytest.raises(sqlite3.OperationalError):
        s.finish()
    assert "call_ended" in s.log_path.read_text() and s.review_token is None
    with closing(open_db(config.CLINIC_DB)) as db:
        assert (
            db.execute(
                "UPDATE review_links SET expires_utc='2000' WHERE call_id=?", (s.call_id,)
            ).rowcount
            == 1
        )
    purge()
    assert not s.log_path.exists()


def test_purge_retries_failed_file_and_continues(clinic, monkeypatch):
    a, b = sorted([finished("browser", "a"), finished("browser", "b")], key=lambda s: s.call_id)
    with closing(open_db(config.CLINIC_DB)) as db:
        db.execute("UPDATE review_links SET expires_utc='2000'")
    unlink = Path.unlink

    def fail(path, **kwargs):
        if path.name == a.call_id + ".wav":
            raise PermissionError
        unlink(path, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "unlink", fail)
        assert purge() == 1
    assert not list(clinic.rglob(f"*{b.call_id}*"))
    assert purge() == 0
    assert not list(clinic.rglob(f"*{a.call_id}*"))


async def test_audio_deleted_between_lookup_and_stream(clinic, monkeypatch):
    s = finished("browser", "data")
    original = reviews.recording

    def remove(cid):
        path = original(cid)
        path.unlink()
        return path

    monkeypatch.setattr(reviews, "recording", remove)
    async with client() as c:
        assert (await c.get(f"/r/{s.review_token}/audio")).status_code == 404


async def test_offer_through_pickup(clinic, monkeypatch):
    async def accept(request, connected):
        await connected(Mock(pc_id="peer"))
        return {"pc_id": "peer"}

    monkeypatch.setattr(server.webrtc, "handle_web_request", accept)
    monkeypatch.setattr(config, "TURNSTILE_DISABLED", True)
    monkeypatch.setattr(config, "VOICE", "none")
    monkeypatch.setattr(server, "SmallWebRTCTransport", Mock())
    monkeypatch.setattr(server, "hang_up", AsyncMock())
    monkeypatch.setattr(server.voice, "run_call", AsyncMock())
    monkeypatch.setattr(server, "limit", admission.DailyLimit())
    monkeypatch.setattr(server, "attempts", admission.AttemptLimit())
    monkeypatch.setattr(server, "TASKS", set())
    async with client() as c:
        offer = await c.post("/api/offer", json={"type": "offer", "sdp": "demo"})
        receipt = offer.json()["receipt"]
        await asyncio.gather(*server.TASKS)
        link = await c.post("/api/review-link", json={"receipt": receipt})
        assert (await c.get(link.json()["path"])).status_code == 200
        assert (await c.post("/api/review-link", json={"receipt": receipt})).status_code == 404
