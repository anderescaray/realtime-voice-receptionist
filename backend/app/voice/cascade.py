"""VOICE=cascade: option B. Deepgram transcribes, Claude answers, a TTS voice speaks.

    caller audio -> VAD -> Deepgram STT -> Claude (Haiku) -> TTS -> caller

CASCADE_TTS picks the voice: "kokoro" runs locally for free (option B), "elevenlabs"
streams from ElevenLabs over a WebSocket (option B2).

Every turn logs `latency`: seconds from when the caller actually stopped talking
(the VAD's stop time minus its silence window) to the first agent audio leaving
the server, with a per-stage breakdown. Every model response logs `usage`
(app/voice/common.py).
"""

import functools

import pipecat.services.kokoro.tts as kokoro_tts
from pipecat.adapters.llm.services.anthropic_adapter import AnthropicLLMAdapter
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.pipeline.pipeline import Pipeline
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.services.anthropic.llm import AnthropicLLMService
from pipecat.services.deepgram.flux.stt import DeepgramFluxSTTService
from pipecat.services.deepgram.stt import DeepgramSTTService
from pipecat.services.elevenlabs.tts import ElevenLabsTTSService
from pipecat.services.kokoro.tts import KokoroTTSService
from pipecat.transcriptions.language import Language
from pipecat.transports.base_transport import BaseTransport

from app import config
from app.session import CallSession
from app.voice.clipgen.elevenlabs import checked_key
from app.voice.clips import active_set
from app.voice.common import ClinicFunction, UsageLogger, clinic_tools, control_for, run_pipeline
from app.voice.playout import ModelPlayout

# kokoro-onnx loads a ~300 MB model per instance; share one across calls so a call
# does not wait for it. Inference on a shared instance is safe (one ONNX session).
kokoro_tts.Kokoro = functools.cache(kokoro_tts.Kokoro)


class ClinicAdapter(AnthropicLLMAdapter):
    def to_provider_tools_format(self, tools_schema):
        converted = super().to_provider_tools_format(tools_schema)
        for schema, tool in zip(tools_schema.standard_tools, converted, strict=True):
            if isinstance(schema, ClinicFunction):
                tool["input_schema"] = schema.parameters
        return converted


class ClinicLLM(AnthropicLLMService):
    adapter_class = ClinicAdapter


def make_stt():
    model = config.DEEPGRAM_MODEL
    if model.startswith("flux"):
        return DeepgramFluxSTTService(
            api_key=config.DEEPGRAM_API_KEY,
            settings=DeepgramFluxSTTService.Settings(
                model=model, language_hints=[Language.ES, Language.EN]
            ),
        )
    return DeepgramSTTService(
        api_key=config.DEEPGRAM_API_KEY,
        settings=DeepgramSTTService.Settings(
            model=model, language=config.DEEPGRAM_LANGUAGE, smart_format=True
        ),
    )


TTS_ENGINES = ("kokoro", "elevenlabs")


def tts_engine() -> str:
    engine = config.CASCADE_TTS
    if engine not in TTS_ENGINES:
        raise ValueError(f"CASCADE_TTS must be one of {', '.join(TTS_ENGINES)}, not {engine!r}")
    return engine


def tts_label() -> str:
    """The voice as logged in voice_config, e.g. "elevenlabs:eleven_flash_v2_5:<voice id>"."""
    if tts_engine() == "elevenlabs":
        return f"elevenlabs:{config.ELEVENLABS_MODEL}:{config.ELEVENLABS_VOICE_ID}"
    return f"kokoro:{config.KOKORO_VOICE}"


def tts_price_model() -> str:
    """The row scripts/call_costs.py prices synthesised characters with."""
    if tts_engine() == "elevenlabs":
        return f"elevenlabs-{config.ELEVENLABS_MODEL}"
    return "kokoro-local"


def make_tts():
    if tts_engine() == "elevenlabs":
        # No language: the model reads Spanish and English replies in the same voice.
        return ElevenLabsTTSService(
            api_key=checked_key(config.ELEVENLABS_API_KEY),
            settings=ElevenLabsTTSService.Settings(
                voice=config.ELEVENLABS_VOICE_ID, model=config.ELEVENLABS_MODEL
            ),
        )
    return KokoroTTSService(
        settings=KokoroTTSService.Settings(voice=config.KOKORO_VOICE, language=Language.ES)
    )


def warm_up() -> None:
    """Check the voice before the first call (blocking).

    Kokoro: load the local model. ElevenLabs: refuse to start without a usable key,
    so a missing key stops the server instead of failing the first caller.
    """
    if tts_engine() == "kokoro":
        make_tts()
    else:
        checked_key(config.ELEVENLABS_API_KEY)


async def run_call(transport: BaseTransport, session: CallSession) -> None:
    session.log(
        "voice_config",
        voice="cascade",
        voice_set=active_set(session.voice),
        clips_override=config.CLIPS_VOICE_SET or None,
        stt=config.DEEPGRAM_MODEL,
        stt_language="multi"
        if config.DEEPGRAM_MODEL.startswith("flux")
        else config.DEEPGRAM_LANGUAGE,
        llm=config.ANTHROPIC_MODEL,
        tts=tts_label(),
    )
    stt = make_stt()
    llm = ClinicLLM(
        api_key=config.ANTHROPIC_API_KEY,
        settings=AnthropicLLMService.Settings(
            model=config.ANTHROPIC_MODEL,
            system_instruction=session.instructions(),
            max_tokens=300,
            system_prompt_cache_ttl="5m",
        ),
    )
    tts = make_tts()

    context = LLMContext(tools=clinic_tools(session))
    aggregators = LLMContextAggregatorPair(
        context, user_params=LLMUserAggregatorParams(vad_analyzer=SileroVADAnalyzer())
    )

    pipeline = Pipeline(
        [
            transport.input(),
            stt,
            aggregators.user(),
            llm,
            tts,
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
        usage=UsageLogger(
            session, service="llm", model=config.ANTHROPIC_MODEL, tts_model=tts_price_model()
        ),
    )
