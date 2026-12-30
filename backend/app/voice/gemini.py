"""VOICE=gemini: option A1, Gemini Live as a speech-to-speech model.

    caller audio -> Gemini Live (hears, thinks, speaks) -> caller

One model does the whole turn over a WebSocket: Google's server-side VAD decides when
the caller has finished, and the model answers in its own voice. A local Silero VAD
runs alongside it only to mark the caller's turns, so latency is measured the same
way as in the cascade; Gemini's own turn-taking is untouched.

GEMINI_MODE picks how clinic tools run:
- `brain` (default, bake-off candidate a): Gemini gets one tool, `ask_clinic`, and hands
  clinic questions and actions to the separate Claude brain.
- `direct` (bake-off candidate b): Gemini calls `clinic_tools(session)` directly with
  the full receptionist prompt (`cascade_prompt`), removing the brain hop while keeping
  every identification, staging, confirmation, triage and emergency rule enforced in code.

Costs: usage arrives as tokens split by modality (audio and text, in and out), logged
as service "s2s". On the Gemini API free tier the call is not billed, and Google may
use what is sent to improve its products: scripted callers only, never patient data.
"""

from pipecat.adapters.llm.services.gemini_live_adapter import GeminiLiveLLMAdapter
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.services.google.gemini_live.llm import GeminiLiveLLMService, GeminiVADParams
from pipecat.transcriptions.language import Language
from pipecat.transports.base_transport import BaseTransport

from app import config
from app.brain import Brain
from app.session import CallSession
from app.voice.clips import active_set
from app.voice.common import (
    S2S_IN_RATE,
    S2S_OUT_RATE,
    UsageLogger,
    ask_clinic_tool,
    checked_api_key,
    clinic_tools,
    control_for,
    run_pipeline,
)
from app.voice.playout import ModelPlayout

# Gemini Live takes 16 kHz audio in and speaks at 24 kHz.
IN_RATE, OUT_RATE = S2S_IN_RATE, S2S_OUT_RATE
GEMINI_MODES = ("brain", "direct")


class ClinicGeminiLiveAdapter(GeminiLiveLLMAdapter):
    """Omit empty `parameters` on zero-argument tools (e.g. confirm_pending, discard_pending).

    Gemini Developer API's OpenAPI 3.0 schema validator rejects `type: OBJECT` when
    `properties` is empty (`1007 Invalid argument: parameters.properties: should be non-empty`).
    """

    def to_provider_tools_format(self, tools_schema):
        converted = super().to_provider_tools_format(tools_schema)
        for entry in converted:
            declarations = entry.get("function_declarations") if isinstance(entry, dict) else None
            if not isinstance(declarations, list):
                continue
            for decl in declarations:
                params = decl.get("parameters") if isinstance(decl, dict) else None
                if isinstance(params, dict) and not params.get("properties"):
                    decl.pop("parameters", None)
        return converted


class ClinicGeminiLiveLLMService(GeminiLiveLLMService):
    adapter_class = ClinicGeminiLiveAdapter


def gemini_mode() -> str:
    mode = config.GEMINI_MODE
    if mode not in GEMINI_MODES:
        raise ValueError(f"GEMINI_MODE must be one of {', '.join(GEMINI_MODES)}, not {mode!r}")
    return mode


def warm_up() -> None:
    """Validate Gemini mode and API keys at server startup without leaking secrets."""
    mode = gemini_mode()
    checked_api_key(config.GOOGLE_API_KEY, "GOOGLE_API_KEY")
    if mode == "brain":
        checked_api_key(config.ANTHROPIC_API_KEY, "ANTHROPIC_API_KEY")


def make_tools(session: CallSession):
    if gemini_mode() == "direct":
        return clinic_tools(session)
    return [ask_clinic_tool(session, Brain(session))]


def make_llm(session: CallSession) -> GeminiLiveLLMService:
    gemini_mode()
    api_key = checked_api_key(config.GOOGLE_API_KEY, "GOOGLE_API_KEY", exc_type=RuntimeError)
    return ClinicGeminiLiveLLMService(
        api_key=api_key,
        inference_on_context_initialization=False,
        tools=make_tools(session),
        settings=GeminiLiveLLMService.Settings(
            model=f"models/{config.GEMINI_MODEL}",
            voice=config.GEMINI_VOICE,
            language=Language.ES,
            vad=GeminiVADParams(silence_duration_ms=360),
            system_instruction=session.instructions(),
        ),
    )


async def run_call(transport: BaseTransport, session: CallSession) -> None:
    mode = gemini_mode()
    session.log(
        "voice_config",
        voice="gemini",
        mode=mode,
        voice_set=active_set(session.voice),
        clips_override=config.CLIPS_VOICE_SET or None,
        s2s=config.GEMINI_MODEL,
        s2s_voice=config.GEMINI_VOICE,
    )
    llm = make_llm(session)
    context = LLMContext()
    aggregators = LLMContextAggregatorPair(
        context, user_params=LLMUserAggregatorParams(vad_analyzer=SileroVADAnalyzer())
    )
    pipeline = Pipeline(
        [
            transport.input(),
            aggregators.user(),
            llm,
            ModelPlayout(control_for(session)),
            transport.output(),
            aggregators.assistant(),
        ]
    )

    await run_pipeline(
        transport,
        session,
        pipeline,
        aggregators,
        usage=UsageLogger(session, service="s2s", model=config.GEMINI_MODEL),
        params=PipelineParams(audio_in_sample_rate=IN_RATE, audio_out_sample_rate=OUT_RATE),
    )
