import asyncio
import json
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
    monkeypatch.setattr(server, "limit", admission.DailyLimit(lambda: NOW))
    monkeypatch.setattr(server, "run_call", AsyncMock())

    async def negotiate(body, callback):
        assert "turnstile_token" not in body.request_data
        await callback(Mock(pc_id="peer", disconnect=AsyncMock()))
        return {"pc_id": "peer"}

    monkeypatch.setattr(server.webrtc, "handle_web_request", AsyncMock(side_effect=negotiate))
    monkeypatch.setattr(server, "ACTIVE", {})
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


@pytest.mark.parametrize("logged", [True, False])
async def test_cap(tmp_path, monkeypatch, logged):
    session = CallSession.start(now=NOW.astimezone(MADRID), calls_dir=tmp_path)
    finish = Mock(wraps=session.finish)
    monkeypatch.setattr(session, "finish", finish)
    cancelled = asyncio.Event()

    async def stuck(transport, session):
        if logged:
            session.log("call_cap_reached", secs=0.01)
        try:
            await asyncio.Future()
        finally:
            await asyncio.sleep(0)
            session.log("caller_hung_up")
            cancelled.set()

    monkeypatch.setattr(server.voice, "run_call", stuck)
    monkeypatch.setattr(server, "SmallWebRTCTransport", Mock())
    monkeypatch.setattr(config, "MAX_CALL_SECS", 0.01)
    monkeypatch.setattr(server, "CAP_GRACE", 0.01)
    peer = Mock(disconnect=AsyncMock())
    await asyncio.wait_for(server.run_call(peer, session), 1)
    await asyncio.wait_for(cancelled.wait(), 1)
    peer.disconnect.assert_awaited_once()
    finish.assert_called_once()
    events = [json.loads(line)["kind"] for line in session.log_path.read_text().splitlines()]
    assert events.count("call_cap_reached") == 1
    assert events[-3:] == ["caller_hung_up", "outcome", "call_ended"]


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
        for _ in range(30):
            assert (await post()).status_code == 200
        assert server.limit.counts == {}
        assert server.run_call.call_count == 30
        verifier.assert_not_called()


@pytest.mark.parametrize("draining", [True, False])
async def test_cap_lets_brain_finish(tmp_path, monkeypatch, draining):
    """The cap can fire while the layer runs or while it already drains the brain."""
    session = CallSession.start(now=NOW.astimezone(MADRID), calls_dir=tmp_path)

    async def brain():
        await asyncio.sleep(0.1)
        session.log("brain_reply")

    async def layer(transport, session):
        task = asyncio.create_task(brain())
        session.brain_tasks.add(task)
        task.add_done_callback(session.brain_tasks.discard)
        try:
            if not draining:
                await asyncio.Future()
        finally:
            await asyncio.gather(*session.brain_tasks, return_exceptions=True)

    monkeypatch.setattr(server.voice, "run_call", layer)
    monkeypatch.setattr(server, "SmallWebRTCTransport", Mock())
    monkeypatch.setattr(server, "CLEANUP_SECS", 0.02)
    monkeypatch.setattr(config, "MAX_CALL_SECS", 0.01)
    monkeypatch.setattr(server, "CAP_GRACE", 0.01)
    await asyncio.wait_for(server.run_call(Mock(disconnect=AsyncMock()), session), 1)
    await asyncio.sleep(0.15)  # a late write would land here
    events = [json.loads(line)["kind"] for line in session.log_path.read_text().splitlines()]
    assert events[-3:] == ["brain_reply", "outcome", "call_ended"]
    assert not session.brain_tasks
