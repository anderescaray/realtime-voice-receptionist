"""Call server: browser calls over WebRTC, one session and one voice pipeline per call.

    cd backend && uv run python -m app.server     # then open http://localhost:7860

Routes:
    GET  /            the test call page (app/static/call.html)
    GET  /static/...  its scripts
    POST /api/offer   WebRTC offer -> answer; starts the call
    POST /api/heard   the page's own measure of response latency, logged with the call
    GET  /health
"""

import asyncio
import logging
import secrets
import time
from collections.abc import Coroutine
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from loguru import logger
from pipecat.transports.base_transport import TransportParams
from pipecat.transports.smallwebrtc.connection import SmallWebRTCConnection
from pipecat.transports.smallwebrtc.request_handler import (
    SmallWebRTCRequest,
    SmallWebRTCRequestHandler,
)
from pipecat.transports.smallwebrtc.transport import SmallWebRTCTransport
from pydantic import BaseModel

from app import admission, config, reviews, steady_clock, voice
from app.session import CallSession
from app.voice.control import longest_close
from scripts.purge_expired import purge

STATIC = Path(__file__).parent / "static"

# Audio pacing and turn timing must not follow a wall clock that steps.
steady_clock.install()

CLEANUP_SECS = 2.0
CONNECT_SECS = 10.0  # for a browser that has the answer to finish connecting
limit = admission.DailyLimit()
attempts = admission.AttemptLimit()
ACTIVE: dict[str, CallSession] = {}  # by WebRTC peer-connection id
VISITORS: dict[str, str] = {}  # quota key of each active call, by the same id
TASKS: set[asyncio.Task] = set()


@asynccontextmanager
async def lifespan(app: FastAPI):
    voice.load(config.VOICE)
    await asyncio.to_thread(purge)
    if config.CALLS_PER_VISITOR_PER_DAY < 0:
        raise RuntimeError("CALLS_PER_VISITOR_PER_DAY cannot be negative")
    if config.CALLS_PER_VISITOR_PER_DAY == 0:
        if not config.TURNSTILE_DISABLED:
            raise RuntimeError("CALLS_PER_VISITOR_PER_DAY=0 requires TURNSTILE_DISABLED=1")
        logger.warning("Daily call limit disabled for local development")
    if config.CALL_ATTEMPTS_PER_MINUTE < 1:
        raise RuntimeError("CALL_ATTEMPTS_PER_MINUTE must be at least 1")
    if min(config.MAX_CONCURRENT_CALLS, config.CONCURRENT_CALLS_PER_VISITOR) < 1:
        raise RuntimeError("Concurrent call limits must be at least 1")
    if config.TURNSTILE_DISABLED:
        logger.warning("Turnstile disabled for local development")
    if config.VOICE != "none":
        from app.voice import clips

        clips.load(clips.active_set(config.VOICE))
    if config.VOICE == "cascade":
        from app.voice import cascade

        if config.CASCADE_TTS == "kokoro":
            logger.info("loading the local Kokoro voice (first run downloads ~330 MB)")
        await asyncio.to_thread(cascade.warm_up)
    elif config.VOICE == "gemini":
        from app.voice import gemini

        await asyncio.to_thread(gemini.warm_up)
    elif config.VOICE == "grok":
        from app.voice import grok

        await asyncio.to_thread(grok.warm_up)
    logger.info(f"ready: VOICE={config.VOICE} on http://localhost:{config.PORT}")
    yield
    await webrtc.close()


app = FastAPI(lifespan=lifespan, redirect_slashes=False)
app.include_router(reviews.router)
if (reviews.DIST / "assets").is_dir():
    app.mount("/assets", StaticFiles(directory=reviews.DIST / "assets"))

# Uvicorn's access log normally includes the full path, including bearer secrets.
logging.getLogger("uvicorn.access").addFilter(lambda record: "/r/" not in record.getMessage())

# The offer carries an independent, single-use pickup secret. Never use a peer
# ID or call ID for this. A local hang-up may precede server-side finalization.
ready: dict[str, str] = {}


@app.post("/api/review-link")
async def pickup(body: dict):
    receipt = body.get("receipt")
    token = ready.pop(receipt, None) if isinstance(receipt, str) else None
    if not token:
        raise HTTPException(404, headers=reviews.PRIVATE)
    return reviews.JSONResponse({"path": f"/r/{token}"}, headers=reviews.PRIVATE)


app.mount("/static", StaticFiles(directory=STATIC), name="static")
webrtc = SmallWebRTCRequestHandler()


async def close_error(closing: Coroutine) -> BaseException | None:
    """Give a close its time and return what went wrong, if anything."""
    # Never cancel it: aiortc could then never finish closing that connection.
    task = asyncio.create_task(closing)
    TASKS.add(task)
    task.add_done_callback(TASKS.discard)
    await asyncio.wait({task}, timeout=CLEANUP_SECS)
    return task.exception() if task.done() else TimeoutError(f"over {CLEANUP_SECS}s")


async def close_connection(connection: SmallWebRTCConnection) -> None:
    # disconnect() first sends a goodbye message. If that fails, it closes nothing.
    if error := await close_error(connection.disconnect()):
        logger.warning("Disconnecting failed, closing the peer directly: {!r}", error)
        if error := await close_error(connection.pc.close()):
            logger.error("The peer connection may still be open: {!r}", error)


async def disconnect(connection: SmallWebRTCConnection) -> None:
    # A browser that has not connected yet would not notice the close, and would
    # go on showing that it is connecting.
    deadline = time.monotonic() + CONNECT_SECS
    while connection.pc.connectionState in ("new", "connecting") and time.monotonic() < deadline:
        await asyncio.sleep(0.05)
    await close_connection(connection)


async def hang_up(connection: SmallWebRTCConnection, session: CallSession) -> None:
    """Close the browser's side. A slow or failed close is not a voice failure."""
    if session.control:
        # The voice layer must not log this as the caller hanging up.
        session.control.ended = True
    # A slow close goes on in the background. The call does not wait for it.
    closing = asyncio.create_task(disconnect(connection))
    TASKS.add(closing)
    closing.add_done_callback(TASKS.discard)
    await asyncio.wait({closing}, timeout=CLEANUP_SECS)
    if not closing.done():
        logger.warning("Hanging up is taking over {}s for {}", CLEANUP_SECS, session.call_id)
    elif not closing.cancelled() and (error := closing.exception()):
        logger.warning("Hanging up failed for {}: {!r}", session.call_id, error)


async def run_call(connection: SmallWebRTCConnection, session: CallSession, pc_id: str) -> None:
    """Run one call. `pc_id` is the id it was registered with: the connection's can change."""
    hung_up = False
    try:
        # The voice layer closes the call politely at the cap. This is the backstop.
        limit_secs = config.MAX_CALL_SECS + longest_close(session.voice) + CLEANUP_SECS
        transport = SmallWebRTCTransport(
            connection, TransportParams(audio_in_enabled=True, audio_out_enabled=True)
        )
        layer = asyncio.create_task(voice.run_call(transport, session))
        try:
            done, _ = await asyncio.wait({layer}, timeout=max(0, limit_secs - session.elapsed()))
            if done:
                await layer
            else:
                if not session.brain_tasks:
                    layer.cancel()
                session.log("call_cap_reached", secs=config.MAX_CALL_SECS)
                hung_up = True
                await hang_up(connection, session)
        finally:
            if not layer.done():
                if session.brain_tasks:
                    # A hand-off may be saving a change. Cancelling the layer could cut it,
                    # and finishing first would let it write after the outcome.
                    await asyncio.wait(set(session.brain_tasks), timeout=config.BRAIN_TIMEOUT_SECS)
                if not layer.cancelling():
                    layer.cancel()
                await asyncio.wait({layer}, timeout=CLEANUP_SECS)
            if not layer.done():
                logger.warning("Voice cleanup exceeded {}s for {}", CLEANUP_SECS, session.call_id)
                TASKS.add(layer)
                layer.add_done_callback(TASKS.discard)
            elif layer.cancelling() and not layer.cancelled() and (error := layer.exception()):
                logger.warning("Voice cleanup failed for {}: {!r}", session.call_id, error)
    except Exception as e:
        logger.exception(f"call {session.call_id}: voice layer failed")
        session.log("voice_error", error=repr(e))
    finally:
        try:
            if not hung_up:
                await hang_up(connection, session)
        finally:
            ACTIVE.pop(pc_id, None)
            VISITORS.pop(pc_id, None)
            session.finish()
            if session.receipt and session.review_token:
                ready[session.receipt] = session.review_token
                session.review_token = None
                asyncio.get_running_loop().call_later(120, ready.pop, session.receipt, None)
            logger.info(f"call {session.call_id} ended after {session.elapsed():.1f}s")


@app.get("/")
async def index():
    return FileResponse(STATIC / "call.html")


@app.get("/health")
async def health():
    if config.VOICE == "cascade":
        tts = config.CASCADE_TTS
        tts_model = voice.load("cascade").tts_price_model()
    else:
        tts, tts_model = None, None
    mode = voice.load("gemini").gemini_mode() if config.VOICE == "gemini" else None
    s2s_model = {
        "gemini": config.GEMINI_MODEL,
        "grok": config.GROK_MODEL,
        "openai": config.OPENAI_LIVE_MODEL,
    }.get(config.VOICE)
    return {
        "ok": True,
        "voice": config.VOICE,
        "mode": mode,
        "s2s_model": s2s_model,
        "tts": tts,
        "tts_model": tts_model,
        "active_calls": len(ACTIVE),
        "daily_limit": "off" if admission.unlimited() else "on",
        "turnstile": "off" if config.TURNSTILE_DISABLED else "on",
    }


@app.get("/api/call-config")
async def call_config():
    return {"disabled": config.TURNSTILE_DISABLED, "siteKey": config.TURNSTILE_SITE_KEY}


@app.post("/api/offer")
async def offer(body: dict, request: Request):
    ip = admission.visitor_ip(request)
    visitor = admission.quota_key(ip)
    attempts.attempt(visitor)  # first, so every refusal below counts
    # Pages never renegotiate, and a restart would give a running call a new id.
    if "pc_id" in body or "restart_pc" in body:
        raise HTTPException(400, "renegotiation_not_supported")
    data = body.get("request_data")
    data = data if isinstance(data, dict) else {}
    language = data.get("language")
    if not isinstance(language, str) or language not in ("es", "en"):
        language = "es"
    body["request_data"] = {"language": language}
    await admission.check_token(data.pop("turnstile_token", None), ip)
    limit.check(visitor)
    admission.check_concurrent(visitor, VISITORS.values())
    connection = None

    async def connected(peer: SmallWebRTCConnection) -> None:
        nonlocal connection
        connection = peer

    answer = await webrtc.handle_web_request(SmallWebRTCRequest.from_dict(body), connected)
    if connection is not None:
        # Negotiation yields. Recheck atomically before starting a new pipeline.
        try:
            now = limit.check(visitor)
            admission.check_concurrent(visitor, VISITORS.values())
            session = CallSession.start(
                now=now, language=language, voice=config.VOICE, channel="browser"
            )
        except Exception:
            await close_connection(connection)
            raise
        limit.charge(visitor)
        pc_id = connection.pc_id
        ACTIVE[pc_id] = session
        VISITORS[pc_id] = visitor
        logger.info(f"call {session.call_id} started (pc {pc_id})")
        task = asyncio.create_task(run_call(connection, session, pc_id))
        TASKS.add(task)
        task.add_done_callback(TASKS.discard)

    if answer and (session := ACTIVE.get(answer["pc_id"])):
        answer["call_id"] = session.call_id
        session.receipt = secrets.token_urlsafe(32)
        answer["receipt"] = session.receipt
    return answer


class Heard(BaseModel):
    pc_id: str
    kind: Literal["turn", "overlap", "unanswered"] = "turn"
    secs: float | None = None


@app.post("/api/heard")
async def heard(body: Heard):
    session = ACTIVE.get(body.pc_id)
    if not session:
        raise HTTPException(404, "no active call")
    if body.kind == "unanswered":
        session.log("heard_unanswered")
    elif body.kind == "overlap":
        if body.secs is None:
            raise HTTPException(422, "secs required for overlap")
        session.log("heard_latency", secs=round(body.secs, 3), overlapped=True)
    else:
        if body.secs is None:
            raise HTTPException(422, "secs required for turn")
        session.log("heard_latency", secs=round(body.secs, 3))
    return {"ok": True}


if __name__ == "__main__":
    uvicorn.run(app, host=config.HOST, port=config.PORT, proxy_headers=False)
