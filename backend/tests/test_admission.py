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
        await callback(Mock(pc_id="peer"))
        return {"pc_id": "peer"}

    monkeypatch.setattr(server.webrtc, "handle_web_request", AsyncMock(side_effect=negotiate))
    monkeypatch.setattr(server, "ACTIVE", {})
    return fake


async def post(token=None, peer="127.0.0.1"):
    transport = httpx.ASGITransport(app=server.app, client=(peer, 123))
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        return await client.post(
            "/api/offer",
            json={
                "sdp": "fake",
                "type": "offer",
                "request_data": {"language": "en", "turnstile_token": token},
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
        assert (await post()).status_code == 200
        verifier.assert_not_called()


def test_bound_and_midnight(monkeypatch):
    monkeypatch.setattr(config, "CALLS_PER_VISITOR_PER_DAY", 2)
    now = NOW
    limit = admission.DailyLimit(lambda: now, capacity=2)
    for ip in ("a", "b", "a"):
        limit.check(ip, admit=True)
    for ip in ("c", "a"):
        with pytest.raises(HTTPException) as exc:
            limit.check(ip, admit=True)
        assert exc.value.status_code == 429
    assert len(limit.counts) == 2
    now += timedelta(minutes=1)
    limit.check("a", admit=True)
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
