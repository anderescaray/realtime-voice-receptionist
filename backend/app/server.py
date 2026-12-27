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

from app import admission, config, steady_clock, voice
from app.session import CallSession

STATIC = Path(__file__).parent / "static"

# Audio pacing and turn timing must not follow a wall clock that steps.
steady_clock.install()

CAP_GRACE = 3.0
CLEANUP_SECS = 2.0
limit = admission.DailyLimit()
ACTIVE: dict[str, CallSession] = {}  # by WebRTC peer-connection id
TASKS: set[asyncio.Task] = set()


@asynccontextmanager
async def lifespan(app: FastAPI):
    voice.load(config.VOICE)
    if config.CALLS_PER_VISITOR_PER_DAY < 0:
        raise RuntimeError("CALLS_PER_VISITOR_PER_DAY cannot be negative")
    if config.CALLS_PER_VISITOR_PER_DAY == 0:
        if not config.TURNSTILE_DISABLED:
            raise RuntimeError("CALLS_PER_VISITOR_PER_DAY=0 requires TURNSTILE_DISABLED=1")
        logger.warning("Daily call limit disabled for local development")
    if config.TURNSTILE_DISABLED:
        logger.warning("Turnstile disabled for local development")
    if config.VOICE != "none":
        from app.voice import clips

        clips.load(clips.active_set(config.VOICE))
    if config.VOICE == "cascade":
        from app.voice import cascade

        logger.info("loading the local Kokoro voice (first run downloads ~330 MB)")
        await asyncio.to_thread(cascade.warm_up)
    logger.info(f"ready: VOICE={config.VOICE} on http://localhost:{config.PORT}")
    yield
    await webrtc.close()


app = FastAPI(lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC), name="static")
webrtc = SmallWebRTCRequestHandler()


async def run_call(connection: SmallWebRTCConnection, session: CallSession) -> None:
    try:
        transport = SmallWebRTCTransport(
            connection, TransportParams(audio_in_enabled=True, audio_out_enabled=True)
        )
        layer = asyncio.create_task(voice.run_call(transport, session))
        try:
            remaining = config.MAX_CALL_SECS + CAP_GRACE - session.elapsed()
            done, _ = await asyncio.wait({layer}, timeout=max(0, remaining))
            if done:
                await layer
            else:
                if not session.brain_tasks:
                    layer.cancel()
                session.log("call_cap_reached", secs=config.MAX_CALL_SECS)
                async with asyncio.timeout(CLEANUP_SECS):
                    await connection.disconnect()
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
        ACTIVE.pop(connection.pc_id, None)
        session.finish()
        logger.info(f"call {session.call_id} ended after {session.elapsed():.1f}s")


@app.get("/")
async def index():
    return FileResponse(STATIC / "call.html")


@app.get("/health")
async def health():
    return {
        "ok": True,
        "voice": config.VOICE,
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
    data = body.get("request_data")
    data = data if isinstance(data, dict) else {}
    language = data.get("language")
    if not isinstance(language, str) or language not in ("es", "en"):
        language = "es"
    body["request_data"] = {"language": language}
    await admission.check_token(data.pop("turnstile_token", None), ip)
    visitor = admission.quota_key(ip)
    limit.check(visitor)
    connection = None

    async def connected(peer: SmallWebRTCConnection) -> None:
        nonlocal connection
        connection = peer

    answer = await webrtc.handle_web_request(SmallWebRTCRequest.from_dict(body), connected)
    if connection is not None:
        # Negotiation yields. Recheck atomically before starting a new pipeline.
        try:
            now = limit.check(visitor)
            session = CallSession.start(
                now=now, language=language, voice=config.VOICE, channel="browser"
            )
        except Exception:
            await connection.disconnect()
            raise
        limit.charge(visitor)
        ACTIVE[connection.pc_id] = session
        logger.info(f"call {session.call_id} started (pc {connection.pc_id})")
        task = asyncio.create_task(run_call(connection, session))
        TASKS.add(task)
        task.add_done_callback(TASKS.discard)

    if answer and (session := ACTIVE.get(answer["pc_id"])):
        answer["call_id"] = session.call_id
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
