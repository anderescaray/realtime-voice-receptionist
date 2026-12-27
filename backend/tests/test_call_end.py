"""How the server ends a call: the cap backstop, hanging up and the last write."""

import asyncio
import contextlib
import sqlite3
import time
from unittest.mock import AsyncMock, Mock

import pytest
from aiortc import RTCConfiguration, RTCPeerConnection, RTCSessionDescription

from app import config, server, tools
from app.voice import clips, control
from app.voice.control import CallControl, longest_close
from app.voice.transcripts import Transcripts
from tests.session_fixtures import build_seeded_db, make_session, read_events


@pytest.fixture
def quick(monkeypatch):
    """Every wait in a fraction of a second, with a cap that has just been reached."""
    clip = clips.Clip("Adiós.", bytes(48 * 50))  # 50 ms
    recorded = {(p, "es"): clip for p in ("cap_close", "technical_close")}
    monkeypatch.setattr(clips, "load", lambda voice_set: recorded)
    monkeypatch.setattr(config, "CLIPS_VOICE_SET", "test")
    monkeypatch.setattr(config, "BRAIN_TIMEOUT_SECS", 0.1)
    monkeypatch.setattr(config, "MAX_CALL_SECS", 0.01)
    monkeypatch.setattr(control, "DRAIN_SPEECH_SECS", 0.1)
    monkeypatch.setattr(server, "CLEANUP_SECS", 0.1)
    monkeypatch.setattr(server, "SmallWebRTCTransport", Mock())
    monkeypatch.setattr(server, "ACTIVE", {})
    monkeypatch.setattr(server, "VISITORS", {})


@pytest.fixture
def peer():
    return Mock(pc_id="peer", disconnect=AsyncMock())


def kinds(session):
    return [e["kind"] for e in read_events(session)]


async def test_the_backstop_waits_for_the_longest_polite_close(quick, peer, tmp_path, monkeypatch):
    """The model never stops talking and the closing line never reports its end."""
    call = CallControl()
    session = make_session(tmp_path, voice="gemini", control=call)

    async def layer(transport, session):
        call.bind(session, AsyncMock(), Mock(), AsyncMock(), Transcripts(session))
        call.bot = True
        await call.watch()
        peer.disconnect.assert_not_awaited()

    monkeypatch.setattr(server.voice, "run_call", layer)
    await asyncio.wait_for(server.run_call(peer, session), 5)
    assert call.output.queue_frame.await_count == 2  # the closing line and its end marker
    assert kinds(session)[1:] == ["call_cap_reached", "agent_hung_up", "outcome", "call_ended"]
    assert read_events(session)[-2]["flags"] == ["call_cap"]


async def test_longest_close_covers_end(quick, tmp_path):
    call = CallControl()
    session = make_session(tmp_path, voice="gemini", control=call)
    call.bind(session, AsyncMock(), Mock(), AsyncMock(), Transcripts(session))
    call.bot = True
    start = time.monotonic()
    await call.end("cap_close")
    took = time.monotonic() - start
    # Each wait polls every 50 ms, which the server's cleanup margin covers.
    assert took - 0.15 < longest_close("gemini") <= took


def test_longest_close_with_the_real_settings(monkeypatch):
    monkeypatch.setattr(config, "CLIPS_VOICE_SET", "kokoro-ef_dora")
    recorded = clips.load("kokoro-ef_dora")
    drains = config.BRAIN_TIMEOUT_SECS + 2 * control.DRAIN_SPEECH_SECS
    for language in ("es", "en"):
        assert longest_close("openai") > drains + recorded["technical_close", language].seconds
    assert longest_close("none") == 0


@pytest.mark.parametrize("voice", ["cascade", "gemini", "openai", "none"])
@pytest.mark.parametrize("logged", [True, False])
async def test_a_stuck_layer_is_cut(quick, peer, tmp_path, monkeypatch, voice, logged):
    call = CallControl()
    session = make_session(tmp_path, voice=voice, control=call)

    async def stuck(transport, session):
        if logged:
            session.log("call_cap_reached", secs=0.01)
        try:
            await asyncio.Future()
        finally:
            await asyncio.sleep(0)
            # What the shared plumbing does when the connection closes.
            if not call.ended:
                session.log("caller_hung_up")
            session.log("usage", service="s2s")

    monkeypatch.setattr(server.voice, "run_call", stuck)
    await asyncio.wait_for(server.run_call(peer, session), 2)
    peer.disconnect.assert_awaited_once()
    assert kinds(session)[1:] == ["call_cap_reached", "usage", "outcome", "call_ended"]


@pytest.mark.parametrize("draining", [True, False])
async def test_a_hand_off_still_saving_at_the_cap(quick, peer, tmp_path, monkeypatch, draining):
    """The backstop can act while the layer runs or while it already drains the brain."""
    monkeypatch.setattr(config, "BRAIN_TIMEOUT_SECS", 0.5)
    session = make_session(tmp_path, voice="gemini")

    async def brain():
        while not peer.disconnect.await_count:
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.2)  # longer than the cleanup allowance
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
    await asyncio.wait_for(server.run_call(peer, session), 5)
    assert kinds(session)[1:] == ["call_cap_reached", "brain_reply", "outcome", "call_ended"]
    assert not session.brain_tasks


async def test_a_voice_that_fails_at_the_start_hangs_up(quick, peer, tmp_path, monkeypatch):
    monkeypatch.setattr(server.voice, "run_call", AsyncMock(side_effect=RuntimeError("no key")))
    session = make_session(tmp_path, voice="gemini")
    server.ACTIVE["peer"], server.VISITORS["peer"] = session, "192.0.2.1"
    await asyncio.wait_for(server.run_call(peer, session), 1)
    peer.disconnect.assert_awaited_once()
    assert kinds(session)[1:] == ["voice_error", "outcome", "call_ended"]
    assert not server.ACTIVE and not server.VISITORS


async def test_hanging_up_waits_for_a_browser_still_connecting(quick, tmp_path, monkeypatch):
    """A real local connection: the voice fails before the browser has the answer."""
    monkeypatch.setattr(server.voice, "run_call", AsyncMock(side_effect=RuntimeError("no key")))
    monkeypatch.setattr(config, "CALLS_DIR", tmp_path)
    monkeypatch.setattr(config, "VOICE", "none")
    monkeypatch.setattr(config, "TURNSTILE_DISABLED", True)
    monkeypatch.setattr(server, "limit", server.admission.DailyLimit())
    monkeypatch.setattr(server, "attempts", server.admission.AttemptLimit())
    browser = RTCPeerConnection(RTCConfiguration(iceServers=[]))  # offline
    browser.addTransceiver("audio")
    browser.createDataChannel("control")
    states = []
    closed = asyncio.Event()

    @browser.on("connectionstatechange")
    def changed():
        states.append(browser.connectionState)
        if browser.connectionState == "closed":
            closed.set()

    try:
        await browser.setLocalDescription(await browser.createOffer())
        request = Mock(client=Mock(host="192.0.2.1"))
        body = {"sdp": browser.localDescription.sdp, "type": "offer"}
        answer = await server.offer(body, request)
        while server.ACTIVE:
            await asyncio.sleep(0.01)
        await browser.setRemoteDescription(RTCSessionDescription(answer["sdp"], answer["type"]))
        await asyncio.wait_for(closed.wait(), 10)
        assert "connected" in states
    finally:
        await browser.close()


@pytest.mark.parametrize("fault", ["slow", "broken"])
async def test_trouble_hanging_up_is_not_a_voice_failure(quick, peer, tmp_path, monkeypatch, fault):
    closed = asyncio.Event()

    async def disconnect():
        if fault == "broken":
            raise ConnectionError("gone")
        await asyncio.sleep(0.3)  # longer than the cleanup allowance
        closed.set()

    async def stuck(transport, session):
        await asyncio.Future()

    peer.disconnect = AsyncMock(side_effect=disconnect)
    monkeypatch.setattr(server.voice, "run_call", stuck)
    session = make_session(tmp_path, voice="none")
    await asyncio.wait_for(server.run_call(peer, session), 1)
    assert kinds(session)[1:] == ["call_cap_reached", "outcome", "call_ended"]
    assert read_events(session)[-2]["no_action_reason"] != "technical_failure"
    if fault == "slow":
        # The close goes on, or the browser would stay connected.
        await asyncio.wait_for(closed.wait(), 1)


async def test_a_layer_that_will_not_stop_cannot_write_after_the_end(
    quick, peer, tmp_path, monkeypatch
):
    release, late = asyncio.Event(), asyncio.Event()
    db_path = build_seeded_db(tmp_path)
    session = make_session(tmp_path, voice="none", db_path=db_path)
    results = []

    async def stubborn(transport, session):
        try:
            await asyncio.Future()
        finally:
            await release.wait()
            session.log("transcript", role="agent", text="late")
            message = {"name": "Test Caller", "phone": "+34600000000", "text": "late"}
            results.append(await tools.call_tool(session, "take_message", message))
            late.set()

    monkeypatch.setattr(server.voice, "run_call", stubborn)
    await asyncio.wait_for(server.run_call(peer, session), 1)
    before = kinds(session)
    release.set()
    await asyncio.wait_for(late.wait(), 1)
    assert before[-2:] == ["outcome", "call_ended"]
    assert kinds(session) == before
    assert results[0]["error"] == "store_unavailable"
    with contextlib.closing(sqlite3.connect(db_path)) as db:
        assert db.execute("SELECT count(*) FROM messages").fetchone() == (0,)
