"""VOICE=grok: Grok Voice 3.0 (xAI Voice Agent API, wire-compatible with Realtime API).

    caller audio (16 kHz) -> Grok Realtime (hears, thinks, speaks) -> caller (24 kHz)

One full-duplex model runs the turn over a WebSocket (`wss://api.x.ai/v1/realtime`):
xAI's server-side VAD detects turn boundaries, while `ExternalUserTurnStrategies`
with `enable_interruptions=True` resolves Grok's speech events into pipeline
interruptions so buffered `TTSAudioRawFrame` output is flushed and `response.cancel`
is sent on barge-in. A local Silero VAD runs alongside only to anchor latency and
local speech segments.

Clinic questions and actions go through `ask_clinic` to the shared Claude brain, preserving
the exact same clinical rules, hygiene, and recording plumbing as every other voice layer.

Costs: billed per minute of live audio ($0.08/min in `scripts/call_costs.py`). Cumulative
`live_seconds` are logged as service `"s2s"` on completed responses and disconnect, with the
call's own duration as the floor in `scripts/call_costs.py`.
"""

from urllib.parse import urlparse

from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.xai.realtime import events
from pipecat.services.xai.realtime.llm import GrokRealtimeLLMService
from pipecat.transports.base_transport import BaseTransport

from app import config
from app.brain import Brain
from app.session import CallSession
from app.voice.clips import active_set
from app.voice.common import (
    S2S_IN_RATE,
    S2S_OUT_RATE,
    ask_clinic_tool,
    checked_api_key,
    run_s2s_pipeline,
    s2s_user_aggregator_params,
)

# Caller audio at 16 kHz for local VAD; Grok streams PCM16 at 16 kHz in / 24 kHz out.
IN_RATE, OUT_RATE = S2S_IN_RATE, S2S_OUT_RATE


def checked_endpoint(url: str) -> str:
    """Validate XAI_REALTIME_URL as a clean WebSocket URL without echoing credentials."""
    if not url or not url.isascii() or not url.isprintable() or any(c.isspace() for c in url):
        raise ValueError("XAI_REALTIME_URL must be a valid wss:// or ws:// WebSocket URL")
    parsed = urlparse(url)
    if (
        parsed.scheme not in ("wss", "ws")
        or not parsed.hostname
        or parsed.username
        or parsed.password
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError(
            "XAI_REALTIME_URL must be a wss:// or ws:// URL with a host and no "
            "query string, fragment, or embedded credentials"
        )
    return url


def warm_up() -> None:
    """Validate xAI credentials, endpoint, and Anthropic key at startup without leaking secrets."""
    checked_api_key(config.XAI_API_KEY, "XAI_API_KEY")
    checked_endpoint(config.XAI_REALTIME_URL)
    checked_api_key(config.ANTHROPIC_API_KEY, "ANTHROPIC_API_KEY")


class LoggedGrokRealtimeLLMService(GrokRealtimeLLMService):
    """GrokRealtimeLLMService that suppresses auto-greeting and logs cumulative live seconds."""

    def __init__(self, *, session: CallSession, **kwargs):
        super().__init__(**kwargs)
        self._session = session

    def _log_live_seconds(self) -> None:
        model = self._settings.model or config.GROK_MODEL
        self._session.log(
            "usage",
            service="s2s",
            model=model,
            live_seconds=round(max(0.0, self._session.elapsed()), 1),
        )

    async def _handle_context(self, context: LLMContext, direction: FrameDirection):
        """Attach the initial empty context without triggering an unsolicited greeting."""
        if not self._context and not context.get_messages():
            self._context = context
            self._llm_needs_conversation_setup = False
            await self._process_completed_function_calls(send_new_results=False)
            if self._api_session_ready:
                await self._send_session_update()
            return
        await super()._handle_context(context, direction)

    async def _handle_evt_response_done(self, evt):
        await super()._handle_evt_response_done(evt)
        self._log_live_seconds()

    async def _disconnect(self):
        if self._websocket is not None:
            self._log_live_seconds()
        await super()._disconnect()


def make_context(session: CallSession) -> LLMContext:
    """Start listening without asking the model for another greeting."""
    return LLMContext()


def make_user_aggregator_params():
    """GrokRealtimeLLMService buffers TTSAudioRawFrame and requires pipeline interruptions."""
    return s2s_user_aggregator_params(enable_interruptions=True)


def make_llm(session: CallSession) -> GrokRealtimeLLMService:
    api_key = checked_api_key(config.XAI_API_KEY, "XAI_API_KEY", exc_type=RuntimeError)
    base_url = checked_endpoint(config.XAI_REALTIME_URL)
    instructions = session.instructions()
    return LoggedGrokRealtimeLLMService(
        session=session,
        api_key=api_key,
        base_url=base_url,
        settings=GrokRealtimeLLMService.Settings(
            model=config.GROK_MODEL,
            system_instruction=instructions,
            session_properties=events.SessionProperties(
                voice=config.GROK_VOICE,
                instructions=instructions,
                tools=[ask_clinic_tool(session, Brain(session))],
                turn_detection=events.TurnDetection(type="server_vad", silence_duration_ms=360),
                audio=events.AudioConfiguration(
                    input=events.AudioInput(
                        format=events.PCMAudioFormat(rate=IN_RATE),
                        transcription=events.InputAudioTranscription(model="grok-transcribe"),
                    ),
                    output=events.AudioOutput(format=events.PCMAudioFormat(rate=OUT_RATE)),
                ),
            ),
        ),
    )


async def run_call(transport: BaseTransport, session: CallSession) -> None:
    session.log(
        "voice_config",
        voice="grok",
        voice_set=active_set(session.voice),
        clips_override=config.CLIPS_VOICE_SET or None,
        s2s=config.GROK_MODEL,
        s2s_voice=config.GROK_VOICE,
    )
    llm = make_llm(session)
    await run_s2s_pipeline(
        transport,
        session,
        llm,
        context=make_context(session),
        user_params=make_user_aggregator_params(),
        model=config.GROK_MODEL,
        in_rate=IN_RATE,
        out_rate=OUT_RATE,
    )
