import asyncio
import sqlite3
from contextlib import closing
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from fastapi import HTTPException

from app import admission, config, server
from app.session import CallSession
from engine.store import MADRID

NOW = datetime(2026, 6, 1, 21, 59, tzinfo=UTC)


@pytest.fixture
def verifier(monkeypatch, tmp_path):
    fake = AsyncMock(return_value=False)
    monkeypatch.setattr(admission, "siteverify", fake)
    monkeypatch.setattr(config, "TURNSTILE_SECRET_KEY", "fake")
    monkeypatch.setattr(config, "TURNSTILE_DISABLED", False)
    monkeypatch.setattr(config, "TRUSTED_PROXIES", {"127.0.0.1", "::1"})
    monkeypatch.setattr(config, "CALLS_PER_VISITOR_PER_DAY", 1)
    monkeypatch.setattr(config, "CALLS_DIR", tmp_path)
    monkeypatch.setattr(config, "CLINIC_DB", tmp_path / "clinic.db")
    with closing(sqlite3.connect(config.CLINIC_DB)) as db:
        db.executescript((config.ROOT / "backend/engine/schema.sql").read_text())
    monkeypatch.setattr(server, "limit", admission.DailyLimit(lambda: NOW))
    monkeypatch.setattr(server, "attempts", admission.AttemptLimit())
    monkeypatch.setattr(config, "CALL_ATTEMPTS_PER_MINUTE", 10)
    monkeypatch.setattr(server, "run_call", AsyncMock())

    async def negotiate(body, callback):
        assert "turnstile_token" not in body.request_data
        await callback(Mock(pc_id="peer", disconnect=AsyncMock()))
        return {"pc_id": "peer"}

    monkeypatch.setattr(server.webrtc, "handle_web_request", AsyncMock(side_effect=negotiate))
    monkeypatch.setattr(server, "ACTIVE", {})
    monkeypatch.setattr(server, "VISITORS", {})
    monkeypatch.setattr(config, "MAX_CONCURRENT_CALLS", 5)
    monkeypatch.setattr(config, "CONCURRENT_CALLS_PER_VISITOR", 2)
    return fake


async def post(token=None, peer="127.0.0.1", *, data=None):
    transport = httpx.ASGITransport(app=server.app, client=(peer, 123))
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        return await client.post(
            "/api/offer",
            json={
                "sdp": "fake",
                "type": "offer",
                "request_data": data
                if data is not None
                else {"language": "en", "turnstile_token": token},
            },
            headers={"X-Forwarded-For": "192.0.2.9, 192.0.2.1"},
        )


async def test_refusals(verifier, monkeypatch):
    assert (await post()).status_code == 403
    verifier.assert_not_called()
    assert (await post("invalid")).status_code == 403
    verifier.assert_awaited_once_with("invalid", "192.0.2.1")
    verifier.side_effect = httpx.ReadTimeout("timeout")
    assert (await post("timeout")).status_code == 403
    monkeypatch.setattr(config, "TURNSTILE_SECRET_KEY", "")
    verifier.reset_mock()
    assert (await post("token")).status_code == 403
    verifier.assert_not_called()
    server.webrtc.handle_web_request.assert_not_called()
    server.run_call.assert_not_called()


async def test_admit_and_limit(verifier):
    verifier.side_effect = [True, False, True, True]
    assert (await post("valid")).status_code == 200
    assert server.ACTIVE["peer"].now == NOW.astimezone(MADRID)
    assert (await post("valid")).status_code == 403
    denied = await post("fresh", "::1")
    assert denied.status_code == 429 and denied.json()["detail"] == "daily_limit"
    server.run_call.assert_called_once()
    assert (await post("another", "192.0.2.3")).status_code == 200
    verifier.assert_awaited_with("another", "192.0.2.3")


@pytest.mark.parametrize("extra", [{"pc_id": "peer"}, {"restart_pc": True}, {"pc_id": None}])
async def test_renegotiation_is_refused_and_counts_as_an_attempt(verifier, monkeypatch, extra):
    monkeypatch.setattr(config, "CALL_ATTEMPTS_PER_MINUTE", 2)
    transport = httpx.ASGITransport(app=server.app, client=("192.0.2.1", 123))
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        body = {"sdp": "fake", "type": "offer", **extra}
        codes = [(await client.post("/api/offer", json=body)).status_code for _ in range(3)]
    assert codes == [400, 400, 429]
    verifier.assert_not_called()
    server.webrtc.handle_web_request.assert_not_called()


async def test_local(verifier, monkeypatch):
    monkeypatch.setattr(config, "TURNSTILE_DISABLED", True)
    monkeypatch.setattr(config, "TURNSTILE_SECRET_KEY", "")
    monkeypatch.setattr(config, "VOICE", "none")
    warning = Mock()
    monkeypatch.setattr(server.logger, "warning", warning)
    async with server.lifespan(server.app):
        warning.assert_called_once()
        assert (await server.health())["turnstile"] == "off"
        assert (await server.health())["daily_limit"] == "on"
        assert (await post()).status_code == 200
        verifier.assert_not_called()


def test_bound_and_midnight(monkeypatch):
    monkeypatch.setattr(config, "CALLS_PER_VISITOR_PER_DAY", 2)
    now = NOW
    limit = admission.DailyLimit(lambda: now, capacity=2)
    for ip in ("a", "b", "a"):
        limit.check(ip)
        limit.charge(ip)
    for ip in ("c", "a"):
        with pytest.raises(HTTPException) as exc:
            limit.check(ip)
        assert exc.value.status_code == 429
    assert len(limit.counts) == 2
    now += timedelta(minutes=1)
    limit.check("a")
    limit.charge("a")
    assert limit.counts == {"a": 1}


async def test_public_config(verifier, monkeypatch):
    monkeypatch.setattr(config, "TURNSTILE_SITE_KEY", "public")
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=server.app), base_url="http://test"
    ) as client:
        for disabled in (True, False):
            monkeypatch.setattr(config, "TURNSTILE_DISABLED", disabled)
            response = await client.get("/api/call-config")
            assert response.json() == {"disabled": disabled, "siteKey": "public"}


@pytest.mark.parametrize(
    "data", [[], "bad", {"language": []}, {"language": {}}, {"language": "fr"}]
)
async def test_language_fallback(verifier, monkeypatch, data):
    monkeypatch.setattr(config, "TURNSTILE_DISABLED", True)
    assert (await post(data=data)).status_code == 200
    assert server.ACTIVE["peer"].language == "es"


async def test_session_failure_keeps_quota(verifier, monkeypatch):
    verifier.return_value = True
    with monkeypatch.context() as patch:
        patch.setattr(CallSession, "start", Mock(side_effect=OSError("disk full")))
        with pytest.raises(OSError, match="disk full"):
            await post("first")
    assert server.limit.counts == {}
    assert (await post("second")).status_code == 200
    assert server.ACTIVE["peer"].language == "en"


async def test_ipv6_prefix(verifier):
    verifier.return_value = True
    assert (await post("one", "2001:db8::1")).status_code == 200
    verifier.assert_awaited_with("one", "2001:db8::1")
    assert (await post("two", "2001:db8::abcd")).status_code == 429
    assert (await post("three", "2001:db8:0:1::1")).status_code == 200


async def test_zero_limit_requires_local_mode(verifier, monkeypatch):
    monkeypatch.setattr(config, "CALLS_PER_VISITOR_PER_DAY", 0)
    monkeypatch.setattr(config, "VOICE", "none")
    with pytest.raises(
        RuntimeError, match="CALLS_PER_VISITOR_PER_DAY=0 requires TURNSTILE_DISABLED=1"
    ):
        async with server.lifespan(server.app):
            pytest.fail("unlimited public server started")


async def test_unlimited_local_calls(verifier, monkeypatch):
    monkeypatch.setattr(config, "CALLS_PER_VISITOR_PER_DAY", 0)
    monkeypatch.setattr(config, "TURNSTILE_DISABLED", True)
    monkeypatch.setattr(config, "VOICE", "none")
    warning = Mock()
    monkeypatch.setattr(server.logger, "warning", warning)
    async with server.lifespan(server.app):
        warning.assert_any_call("Daily call limit disabled for local development")
        assert (await server.health())["daily_limit"] == "off"
        connect_as(monkeypatch, *map(str, range(30)))
        for _ in range(30):
            assert (await post()).status_code == 200
        assert server.limit.counts == {}
        assert server.run_call.call_count == 30
        verifier.assert_not_called()


def connect_as(monkeypatch, *ids):
    """Give each negotiated call its own connection."""
    peers = [Mock(pc_id=i, disconnect=AsyncMock()) for i in ids]
    waiting = iter(peers)

    async def negotiate(body, callback):
        peer = next(waiting)
        await callback(peer)
        return {"pc_id": peer.pc_id}

    monkeypatch.setattr(server.webrtc, "handle_web_request", AsyncMock(side_effect=negotiate))
    return peers


async def test_concurrent_calls_per_visitor(verifier, monkeypatch):
    verifier.return_value = True
    monkeypatch.setattr(config, "CALLS_PER_VISITOR_PER_DAY", 5)
    connect_as(monkeypatch, "a", "b", "c", "d")
    assert (await post("1")).status_code == 200
    assert (await post("2")).status_code == 200
    denied = await post("3")
    assert denied.status_code == 429 and denied.json()["detail"] == "too_many_calls"
    assert server.run_call.call_count == 2
    assert server.limit.counts == {"192.0.2.1": 2}, "a refused call costs no quota"
    assert (await post("4", "192.0.2.3")).status_code == 200
    server.VISITORS.pop("a")  # that call ended
    assert (await post("5")).status_code == 200


async def test_concurrent_calls_on_the_server(verifier, monkeypatch):
    verifier.return_value = True
    monkeypatch.setattr(config, "MAX_CONCURRENT_CALLS", 2)
    connect_as(monkeypatch, "a", "b")
    assert (await post("1", "192.0.2.3")).status_code == 200
    assert (await post("2", "192.0.2.4")).status_code == 200
    denied = await post("3", "192.0.2.5")
    assert denied.status_code == 429 and denied.json()["detail"] == "too_many_calls"


async def test_simultaneous_offers_cannot_slip_past_the_limit(verifier, monkeypatch):
    """All of them pass the first check, before any has negotiated."""
    verifier.return_value = True
    monkeypatch.setattr(config, "CALLS_PER_VISITOR_PER_DAY", 5)
    peers = [Mock(pc_id=str(i), disconnect=AsyncMock()) for i in range(4)]
    waiting = iter(peers)
    together = asyncio.Barrier(4)

    async def negotiate(body, callback):
        peer = next(waiting)
        await together.wait()
        await callback(peer)
        return {"pc_id": peer.pc_id}

    monkeypatch.setattr(server.webrtc, "handle_web_request", AsyncMock(side_effect=negotiate))
    codes = [r.status_code for r in await asyncio.gather(*(post(str(i)) for i in range(4)))]
    assert sorted(codes) == [200, 200, 429, 429]
    assert server.run_call.call_count == 2
    assert sum(p.disconnect.await_count for p in peers) == 2


@pytest.mark.parametrize("setting", ["MAX_CONCURRENT_CALLS", "CONCURRENT_CALLS_PER_VISITOR"])
async def test_concurrent_limits_cannot_be_zero(verifier, monkeypatch, setting):
    monkeypatch.setattr(config, setting, 0)
    monkeypatch.setattr(config, "VOICE", "none")
    with pytest.raises(RuntimeError, match="at least 1"):
        async with server.lifespan(server.app):
            pytest.fail("server started without room for a call")


async def test_attempts_are_limited_before_turnstile(verifier, monkeypatch):
    monkeypatch.setattr(config, "CALL_ATTEMPTS_PER_MINUTE", 2)
    now = 0.0
    monkeypatch.setattr(server, "attempts", admission.AttemptLimit(lambda: now))
    for _ in range(2):  # refused by Turnstile, and counted all the same
        assert (await post("bad")).status_code == 403
    verifier.reset_mock()
    verifier.return_value = True
    denied = await post("good")
    assert denied.status_code == 429 and denied.json()["detail"] == "too_many_attempts"
    verifier.assert_not_called()
    assert server.limit.counts == {}
    assert (await post("good", "192.0.2.3")).status_code == 200
    now = 61.0
    assert (await post("good")).status_code == 200
    assert server.limit.counts == {"192.0.2.3": 1, "192.0.2.1": 1}


def test_attempt_window_counts_refusals_and_is_bounded(monkeypatch):
    monkeypatch.setattr(config, "CALL_ATTEMPTS_PER_MINUTE", 2)
    now = 0.0
    limit = admission.AttemptLimit(lambda: now, capacity=2)

    def refused(visitor):
        try:
            limit.attempt(visitor)
        except HTTPException as error:
            assert (error.status_code, error.detail) == (429, "too_many_attempts")
            return True
        return False

    assert [refused("a") for _ in range(3)] == [False, False, True]
    now = 59.0
    assert refused("a")
    now = 61.0
    assert not refused("a")  # only the attempt at 59 s is still recent
    assert refused("a")
    assert not refused("b")
    assert refused("c") and len(limit.recent) == 2  # table full
    assert len(limit.recent["a"]) == 2
    now = 121.0
    assert not refused("c") and list(limit.recent) == ["c"]


async def test_attempt_limit_cannot_be_zero(verifier, monkeypatch):
    monkeypatch.setattr(config, "CALL_ATTEMPTS_PER_MINUTE", 0)
    monkeypatch.setattr(config, "VOICE", "none")
    with pytest.raises(RuntimeError, match="CALL_ATTEMPTS_PER_MINUTE"):
        async with server.lifespan(server.app):
            pytest.fail("server started without room for an attempt")


@pytest.mark.parametrize(
    "peer,trusted",
    [
        ("::ffff:127.0.0.1", "127.0.0.1"),
        ("127.0.0.1", "::ffff:127.0.0.1"),
        ("::ffff:127.0.0.1", "::ffff:127.0.0.1"),
    ],
)
async def test_visitors_behind_a_mapped_proxy_do_not_share_quota(
    verifier, monkeypatch, peer, trusted
):
    monkeypatch.setattr(config, "TURNSTILE_DISABLED", True)
    monkeypatch.setattr(config, "TRUSTED_PROXIES", {"", "localhost", trusted})
    connect_as(monkeypatch, "a", "b")
    transport = httpx.ASGITransport(app=server.app, client=(peer, 123))
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:

        async def call(visitor):
            body = {"sdp": "fake", "type": "offer"}
            headers = {"X-Forwarded-For": visitor}
            return (await client.post("/api/offer", json=body, headers=headers)).status_code

        assert await call("192.0.2.1") == 200
        assert await call("192.0.2.2") == 200
        assert await call("::ffff:192.0.2.1") == 429  # the first visitor again
    assert server.limit.counts == {"192.0.2.1": 1, "192.0.2.2": 1}


async def test_mapped_visitor_is_its_ipv4_address(verifier):
    verifier.return_value = True
    assert (await post("one", "::ffff:192.0.2.3")).status_code == 200
    verifier.assert_awaited_with("one", "192.0.2.3")
    assert (await post("two", "192.0.2.3")).status_code == 429
