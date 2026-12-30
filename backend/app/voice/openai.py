"""VOICE=openai: option A2, OpenAI Live API (`gpt-live-1`) as a speech-to-speech model.

    caller audio (16 kHz) -> OpenAI Live (hears, thinks, speaks) -> caller (24 kHz)

One full-duplex model runs the turn over a WebSocket: it decides when the caller has
finished and handles barge-in itself. The user aggregator therefore runs with
`ExternalUserTurnStrategies(enable_interruptions=False)`, so Pipecat never broadcasts
interruptions on top of the model. The model streams its output at real-time pace,
so there is no backlog to flush when it stops. A local Silero VAD runs alongside only
to mark when the caller stopped, for the shared latency observer; it cannot interrupt
the model. The pipeline takes caller audio at 16 kHz, the rate Silero needs, and the
service resamples it to the API's 24 kHz.

The shared output plays the greeting. Agent transcripts are
not marked `interrupted` when the caller talks over the model, because no interruption
passes through the pipeline; only a turn still open at hang-up is.

Voice only for now: `delegation=None`, so there are no tools and no brain hand-off yet
(any delegation request from the model is declined).

Costs: usage arrives as cumulative live audio seconds (`session.usage.updated` and
`session.closed`), logged as service `"s2s"` (`live_seconds`) and priced per minute in
`scripts/call_costs.py` from the largest value seen per call. Sessions open with
`store=False` so OpenAI does not retain the call.
"""

from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMUserAggregatorParams
from pipecat.services.openai.live import events
from pipecat.services.openai.live.llm import OpenAILiveLLMService
from pipecat.transports.base_transport import BaseTransport

from app import config
from app.session import CallSession
from app.voice.clips import active_set
from app.voice.common import (
    S2S_IN_RATE,
    S2S_OUT_RATE,
    run_s2s_pipeline,
    s2s_user_aggregator_params,
)

# Caller audio at 16 kHz for the local VAD (the service resamples it to 24 kHz);
# the model speaks PCM16 at 24 kHz.
IN_RATE, OUT_RATE = S2S_IN_RATE, S2S_OUT_RATE


class LoggedOpenAILiveLLMService(OpenAILiveLLMService):
    """OpenAILiveLLMService that writes cumulative live audio seconds to the call log."""

    def __init__(self, *, session: CallSession, **kwargs):
        super().__init__(**kwargs)
        self._session = session

    async def _report_usage(self, usage: events.Usage) -> None:
        await super()._report_usage(usage)
        if usage.seconds is None:
            return
        self._session.log(
            "usage",
            service="s2s",
            model=self._session_model,
            live_seconds=round(usage.seconds, 1),
        )


def make_context(session: CallSession) -> LLMContext:
    """Start listening without asking the model for another greeting."""
    return LLMContext()


def make_user_aggregator_params() -> LLMUserAggregatorParams:
    """User aggregator params: model owns turns/barge-in; local VAD only anchors latency."""
    return s2s_user_aggregator_params()


def make_llm(session: CallSession) -> OpenAILiveLLMService:
    if not config.OPENAI_API_KEY:
        raise RuntimeError("VOICE=openai needs OPENAI_API_KEY in .env")
    return LoggedOpenAILiveLLMService(
        session=session,
        api_key=config.OPENAI_API_KEY,
        settings=OpenAILiveLLMService.Settings(
            model=config.OPENAI_LIVE_MODEL,
            voice=config.OPENAI_VOICE,
            store=False,
            system_instruction=session.instructions(),
        ),
        delegation=None,
    )


async def run_call(transport: BaseTransport, session: CallSession) -> None:
    session.log(
        "voice_config",
        voice="openai",
        voice_set=active_set(session.voice),
        clips_override=config.CLIPS_VOICE_SET or None,
        s2s=config.OPENAI_LIVE_MODEL,
        s2s_voice=config.OPENAI_VOICE,
    )
    llm = make_llm(session)
    await run_s2s_pipeline(
        transport,
        session,
        llm,
        context=make_context(session),
        user_params=make_user_aggregator_params(),
        model=config.OPENAI_LIVE_MODEL,
        in_rate=IN_RATE,
        out_rate=OUT_RATE,
    )
