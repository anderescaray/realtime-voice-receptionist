"""Plumbing shared by every voice layer, including the fixed opening."""

import asyncio
import json
import re
from dataclasses import replace
from typing import Any

from loguru import logger
from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.frames.frames import (
    ErrorCategory,
    ErrorFrame,
    LLMRunFrame,
    MetricsFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.metrics.metrics import LLMUsageMetricsData, TTSUsageMetricsData
from pipecat.observers.base_observer import BaseObserver, FramePushed
from pipecat.observers.user_bot_latency_observer import UserBotLatencyObserver
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.services.llm_service import FunctionCallParams
from pipecat.transports.base_input import BaseInputTransport
from pipecat.transports.base_output import BaseOutputTransport
from pipecat.transports.base_transport import BaseTransport
from pipecat.turns.user_turn_strategies import ExternalUserTurnStrategies
from pipecat.workers.runner import WorkerRunner

from app import config, tools
from app.brain import Brain, unavailable
from app.recorder import CallRecorder
from app.session import CallSession
from app.voice.control import CallControl
from app.voice.playout import ModelPlayout
from app.voice.transcripts import Transcripts

PROVIDER_ERROR_CATEGORIES: tuple[str, ...] = ("quota", "auth", "unavailable", "other")
S2S_IN_RATE, S2S_OUT_RATE = 16_000, 24_000

_QUOTA_TERMS = re.compile(
    r"\b(quota|credits?|billing|balance|insufficient_quota|quota_exceeded|payment\s+required)\b",
    re.I,
)
_HTTP_STATUS_RE = re.compile(
    r"\b(?:http[/\s]*|error\s+code[:=\s]+|status(?:_code)?[:=\s]+|code[:=\s]+)"
    r"(401|402|403|429|5\d\d)\b",
    re.I,
)
_GRPC_QUOTA_RE = re.compile(r"\bRESOURCE_EXHAUSTED\b")
_GRPC_AUTH_RE = re.compile(r"\b(?:UNAUTHENTICATED|PERMISSION_DENIED)\b")
_GRPC_UNAVAILABLE_RE = re.compile(r"\b(?:UNAVAILABLE|DEADLINE_EXCEEDED)\b")
_WS_AUTH_RE = re.compile(r"\b(?:invalid_api_key|authentication_error|unauthenticated)\b", re.I)
_SECRET_QUERY_RE = re.compile(
    r"([?&](?:key|api_key|apikey|token|access_token)=)[^&\s'\"]+",
    re.I,
)
_SECRET_BEARER_RE = re.compile(r"\b(Bearer\s+)[A-Za-z0-9._~+/=-]{6,}", re.I)
_SECRET_TOKEN_RE = re.compile(
    r"\b(?:sk-[A-Za-z0-9_-]{8,}|AIza[A-Za-z0-9_-]{10,}|xai-[A-Za-z0-9_-]{8,})"
)
_NET_CLASS_NAMES = (
    "Timeout",
    "Connection",
    "ConnectError",
    "NetworkError",
    "ClientConnectorError",
    "ServerDisconnectedError",
    "ConnectionClosed",
    "WebSocketException",
)


def _redact_secrets(text: str) -> str:
    text = _SECRET_QUERY_RE.sub(r"\1[REDACTED]", text)
    text = _SECRET_BEARER_RE.sub(r"\1[REDACTED]", text)
    text = _SECRET_TOKEN_RE.sub("[REDACTED]", text)
    return text


def _extract_status_code(exc: Any) -> int | None:
    """Best-effort HTTP status code from provider SDK / HTTP / WebSocket exceptions."""
    for attr in ("status_code", "status", "code"):
        value = getattr(exc, attr, None)
        if callable(value):
            try:
                value = value()
            except Exception:
                value = None
        if isinstance(value, int) and not isinstance(value, bool) and 100 <= value <= 599:
            return value
    response = getattr(exc, "response", None)
    if response is not None:
        for attr in ("status_code", "status"):
            value = getattr(response, attr, None)
            if isinstance(value, int) and not isinstance(value, bool) and 100 <= value <= 599:
                return value
    return None


def _extract_grpc_status(exc: Any) -> str | None:
    """Best-effort gRPC status name from google-genai / grpcio exceptions."""
    code_attr = getattr(exc, "code", None)
    if callable(code_attr):
        try:
            code_val = code_attr()
            name = getattr(code_val, "name", None)
            if isinstance(name, str):
                return name
        except Exception:
            pass
    for attr in ("status", "grpc_status_code"):
        value = getattr(exc, attr, None)
        if isinstance(value, str) and value.isupper():
            return value
        name = getattr(value, "name", None)
        if isinstance(name, str):
            return name
    return None


def _error_text(exc: Any) -> str:
    """Flatten exception message, details, body and ErrorFrame text for inspection."""
    parts: list[str] = []
    if isinstance(exc, ErrorFrame):
        if exc.error:
            parts.append(str(exc.error))
        if exc.exception is not None:
            parts.append(_error_text(exc.exception))
        return " ".join(parts)
    if isinstance(exc, str):
        return exc
    parts.append(str(exc))
    for attr in ("message", "detail", "details", "body", "reason"):
        value = getattr(exc, attr, None)
        if callable(value):
            try:
                value = value()
            except Exception:
                value = None
        if value is not None:
            parts.append(str(value))
    response = getattr(exc, "response", None)
    if response is not None:
        try:
            resp_text = getattr(response, "text", None)
        except Exception:
            resp_text = None
        if isinstance(resp_text, str) and resp_text:
            parts.append(resp_text)
    return " ".join(p for p in parts if p)


def _is_network_exception(exc: Any) -> bool:
    if isinstance(exc, (TimeoutError, asyncio.TimeoutError, ConnectionError)):
        return True
    for cls in type(exc).__mro__:
        if any(token in cls.__name__ for token in _NET_CLASS_NAMES):
            return True
    return False


def classify_provider_error(exc: Any) -> str:
    """Classify a provider failure into `quota`, `auth`, `unavailable`, or `other` (§7.5)."""
    category_hint: ErrorCategory | None = None
    target = exc
    if isinstance(exc, ErrorFrame):
        category_hint = exc.category
        if exc.exception is not None:
            target = exc.exception

    text = _error_text(exc)
    status = _extract_status_code(target)
    if status is None and (match := _HTTP_STATUS_RE.search(text)):
        status = int(match.group(1))

    grpc_status = _extract_grpc_status(target)
    if grpc_status is None:
        if _GRPC_QUOTA_RE.search(text):
            grpc_status = "RESOURCE_EXHAUSTED"
        elif (m := _GRPC_AUTH_RE.search(text)) or (m := _GRPC_UNAVAILABLE_RE.search(text)):
            grpc_status = m.group(0)

    has_quota_text = bool(_QUOTA_TERMS.search(text))

    # 1. Quota: HTTP 402, or HTTP 429 / gRPC RESOURCE_EXHAUSTED / RATE_LIMIT mentioning
    #    quota/credit/billing/balance, or explicit Pipecat ErrorCategory.QUOTA.
    if category_hint == ErrorCategory.QUOTA or status == 402:
        return "quota"
    if (
        status == 429
        or grpc_status == "RESOURCE_EXHAUSTED"
        or category_hint == ErrorCategory.RATE_LIMIT
    ) and has_quota_text:
        return "quota"

    # 2. Auth: HTTP 401/403, gRPC UNAUTHENTICATED/PERMISSION_DENIED, or Pipecat auth categories.
    if (
        status in (401, 403)
        or grpc_status in ("UNAUTHENTICATED", "PERMISSION_DENIED")
        or category_hint in (ErrorCategory.AUTHENTICATION, ErrorCategory.AUTHORIZATION)
    ):
        return "auth"

    # 3. Unavailable: HTTP 5xx, other HTTP 429 / RESOURCE_EXHAUSTED, gRPC UNAVAILABLE /
    #    DEADLINE_EXCEEDED, timeouts, refused/dropped connections, or transient categories.
    if (
        (status is not None and 500 <= status <= 599)
        or status == 429
        or grpc_status in ("RESOURCE_EXHAUSTED", "UNAVAILABLE", "DEADLINE_EXCEEDED")
        or category_hint
        in (ErrorCategory.RATE_LIMIT, ErrorCategory.CONNECTIVITY, ErrorCategory.SERVER)
    ):
        return "unavailable"

    # WebSocket / live API JSON errors with no HTTP status code.
    if status is None:
        if has_quota_text:
            return "quota"
        if _WS_AUTH_RE.search(text):
            return "auth"
        if _is_network_exception(target):
            return "unavailable"

    return "other"


def provider_name(source: Any, fallback: str = "unknown") -> str:
    """Infer a short provider label (deepgram, anthropic, elevenlabs, gemini, openai, xai, ...)."""
    if source is not None:
        hint = f"{type(source).__module__}.{type(source).__name__}".lower()
        for name in (
            "deepgram",
            "anthropic",
            "elevenlabs",
            "kokoro",
            "gemini",
            "openai",
            "google",
            "xai",
            "grok",
        ):
            if name in hint:
                if name == "google":
                    return "gemini"
                if name == "grok":
                    return "xai"
                return name
    return fallback


def checked_api_key(key: str, env_name: str, *, exc_type: type[Exception] = ValueError) -> str:
    """Return `key`, or raise `exc_type` naming only `env_name` (never echoing the secret)."""
    if not key:
        raise exc_type(f"{env_name} is not set in .env")
    if not key.isascii() or not key.isprintable() or any(c.isspace() for c in key):
        raise exc_type(
            f"{env_name} contains spaces, line breaks or other characters a key "
            "cannot have; copy it again into .env"
        )
    return key


def s2s_user_aggregator_params(*, enable_interruptions: bool = False) -> LLMUserAggregatorParams:
    """Shared aggregator params for full-duplex realtime S2S models (OpenAI Live, Grok Voice)."""
    return LLMUserAggregatorParams(
        vad_analyzer=SileroVADAnalyzer(),
        user_turn_strategies=ExternalUserTurnStrategies(enable_interruptions=enable_interruptions),
    )


async def run_s2s_pipeline(
    transport: BaseTransport,
    session: CallSession,
    llm: Any,
    *,
    context: LLMContext,
    user_params: LLMUserAggregatorParams,
    model: str,
    in_rate: int = S2S_IN_RATE,
    out_rate: int = S2S_OUT_RATE,
) -> None:
    """Run a standard speech-to-speech pipeline through the shared plumbing."""
    aggregators = LLMContextAggregatorPair(context, user_params=user_params)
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
        usage=UsageLogger(session, service="s2s", model=model),
        params=PipelineParams(audio_in_sample_rate=in_rate, audio_out_sample_rate=out_rate),
    )


async def handle_provider_error(
    session: CallSession,
    control: CallControl,
    *,
    provider: str,
    exc: Any,
    detail: str | None = None,
    play_close: bool = True,
) -> str:
    """Log `provider_error` and end the call politely with `technical_close` (§7.5)."""
    category = classify_provider_error(exc)
    if control.closing:
        return category
    raw_detail = str(detail) if detail is not None else (_error_text(exc) or repr(exc))
    session.log(
        "provider_error",
        provider=provider,
        category=category,
        detail=_redact_secrets(raw_detail)[:500],
    )
    if play_close:
        await control.end("technical_close", immediate=True)
    else:
        control.closing = True
        control.hygiene.mark_closing()
        if control.worker is not None:
            await control.worker.cancel()
    return category


def control_for(session: CallSession):
    if session.control is None:
        session.control = CallControl()
    return session.control


def ask_clinic_tool(session: CallSession, brain: Brain) -> FunctionSchema:
    control = control_for(session)

    async def handle(params: FunctionCallParams):
        if control.closing:
            await params.result_callback({"say": "", "phrase": "cap_close"})
            return
        language = session.language
        task = None
        busy_start = session.elapsed()
        timed_out = False
        try:
            args = params.arguments
            language = args["language"]
            session.set_language(language)
            with control.busy("brain"):
                request = args["request"]
                turn = control.turn
                original = request
                if obs := control.transcripts:
                    prior, current = obs.take_local_turns()
                    if prior or (current and current != request):
                        details = {"current_request": current or request}
                        if prior:
                            details["earlier_caller_details_never_consent"] = prior
                        if current and current != request:
                            details["voice_summary"] = request
                        request = json.dumps(details, ensure_ascii=False)
                        original = current or original
                task = asyncio.create_task(brain.ask(request, language))
                session.brain_tasks.add(task)
                task.add_done_callback(session.brain_tasks.discard)
                # Undelivered until its first sound plays. If the caller speaks
                # first, the work goes on but its reply is lost.
                brain.undelivered.add(task)
                try:
                    async with asyncio.timeout(config.BUSY_MAX_SECS):
                        done, _ = await asyncio.wait({task}, timeout=control.delay(original))
                        if not done and not task.done():
                            try:
                                await control.hold(original, turn)
                            except Exception:
                                logger.exception("progress line failed")
                        result = await asyncio.shield(task)
                except TimeoutError as exc:
                    timed_out = True
                    if not task.done():
                        task.cancel()
                        await asyncio.gather(task, return_exceptions=True)
                    session.log(
                        "busy_timeout",
                        what="brain",
                        secs=round(max(0.0, session.elapsed() - busy_start), 3),
                    )
                    result = unavailable(session, language, exc)
        except Exception as exc:
            result = unavailable(session, language, exc)

        err = None
        if not timed_out and result.get("error") == "brain_unavailable":
            error_for = getattr(brain, "error_for", None)
            candidate = (
                error_for(task)
                if callable(error_for) and not asyncio.iscoroutinefunction(error_for)
                else getattr(brain, "last_error", None)
            )
            if isinstance(candidate, BaseException):
                err = candidate
        if err is not None and classify_provider_error(err) in ("quota", "auth"):
            await handle_provider_error(session, control, provider="anthropic", exc=err)
            await params.result_callback({"say": "", "phrase": "technical_close"})
            return

        control.expecting_reply()
        if task and not timed_out and control.turn == turn and not control.caller:
            control.on_reply = lambda: brain.undelivered.discard(task)
        await params.result_callback(result)

    return FunctionSchema(
        name="ask_clinic",
        description=(
            "Ask the clinic system about patients, appointments, availability, "
            "prices, hours, location, insurance, urgent pain, or to make a change. "
            "Always use it before stating any clinic fact."
        ),
        properties={
            "request": {
                "type": "string",
                "description": (
                    "What the caller wants, with every detail they gave, in their words"
                ),
            },
            "language": {"type": "string", "enum": ["es", "en"]},
        },
        required=["request", "language"],
        handler=handle,
    )


class ClinicFunction(FunctionSchema):
    """Keep the original schema, including constraints Pipecat does not model."""

    def __init__(self, spec, handler):
        self.parameters = spec["parameters"]
        super().__init__(
            name=spec["name"],
            description=spec["description"],
            properties=self.parameters["properties"],
            required=self.parameters["required"],
            handler=handler,
        )

    def to_default_dict(self):
        return dict(name=self.name, description=self.description, parameters=self.parameters)


def clinic_tools(session: CallSession) -> list[FunctionSchema]:
    control = control_for(session)

    async def handle(params: FunctionCallParams):
        if control.closing:
            await params.result_callback({"error": "call_ending"})
            return
        busy_start = session.elapsed()
        with control.busy(params.function_name):
            try:
                async with asyncio.timeout(config.BUSY_MAX_SECS):
                    result = await tools.call_tool(
                        session,
                        params.function_name,
                        dict(params.arguments),
                        tool_call_id=params.tool_call_id,
                    )
            except TimeoutError:
                session.log(
                    "busy_timeout",
                    what=params.function_name,
                    secs=round(max(0.0, session.elapsed() - busy_start), 3),
                )
                result = {
                    "ok": False,
                    "error": "store_unavailable",
                    "message": "The clinic system took too long to respond. Please try again.",
                }
        control.expecting_reply()
        await params.result_callback(result)

    return [ClinicFunction(spec, handle) for spec in tools.tools_for_session(session)]


class UsageLogger(BaseObserver):
    """Logs each model's usage metrics once, as `usage` events in the call log.

    `service` names the bucket scripts/call_costs.py prices them in: "llm" for the
    cascade's text model, "s2s" for a speech-to-speech model (tokens split by modality).
    `tts_model` names the price row for synthesised characters (cascade only).
    """

    def __init__(
        self, session: CallSession, *, service: str, model: str, tts_model: str = "kokoro-local"
    ):
        super().__init__()
        self._session = session
        self._service = service
        self._model = model
        self._tts_model = tts_model

    async def on_push_frame(self, data: FramePushed):
        if not data.first_push or not isinstance(data.frame, MetricsFrame):
            return
        for item in data.frame.data:
            if isinstance(item, LLMUsageMetricsData):
                u = item.value
                audio = {
                    "input_audio_tokens": u.input_audio_tokens,
                    "output_audio_tokens": u.output_audio_tokens,
                }
                self._session.log(
                    "usage",
                    service=self._service,
                    model=self._model,
                    input_tokens=u.prompt_tokens,
                    output_tokens=u.completion_tokens,
                    cache_read_tokens=u.cache_read_input_tokens or 0,
                    cache_write_tokens=u.cache_creation_input_tokens or 0,
                    **{k: v for k, v in audio.items() if v is not None},
                )
            elif isinstance(item, TTSUsageMetricsData):
                self._session.log(
                    "usage", service="tts", model=self._tts_model, characters=item.value
                )


class CallLatency(UserBotLatencyObserver):
    """Use one monotonic origin for VAD and every Pipecat stage.

    Pipecat's VAD frame factory captures time.time at import. A delayed copy
    of a frame farther down the pipeline must not move the anchor either.
    """

    def __init__(self, elapsed):
        super().__init__(time_source=elapsed)
        self.elapsed = elapsed

    async def on_push_frame(self, data: FramePushed):
        if not data.first_push:
            return
        if isinstance(data.frame, VADUserStoppedSpeakingFrame):
            data = replace(data, frame=replace(data.frame, timestamp=self.elapsed()))
        await super().on_push_frame(data)


def latency_observer(session: CallSession) -> UserBotLatencyObserver:
    """Logs the greeting's latency, each turn's latency and its per-stage breakdown."""
    latency = CallLatency(session.elapsed)

    @latency.event_handler("on_first_bot_speech_latency")
    async def on_greeting(observer, secs: float):
        session.log("greeting_latency", secs=round(secs, 3))

    @latency.event_handler("on_latency_measured")
    async def on_turn(observer, secs: float):
        session.log("latency", secs=round(secs, 3))

    @latency.event_handler("on_latency_breakdown")
    async def on_breakdown(observer, breakdown):
        session.log(
            "latency_breakdown",
            measured_from=breakdown.measured_from,
            total_secs=round(breakdown.total_secs, 3),
            stages=[
                {"key": c.key, "label": c.label, "secs": round(c.duration_secs, 3)}
                for c in breakdown.contributions
            ],
        )

    return latency


async def run_pipeline(
    transport: BaseTransport,
    session: CallSession,
    pipeline: Pipeline,
    aggregators: LLMContextAggregatorPair,
    *,
    usage: UsageLogger,
    params: PipelineParams | None = None,
) -> None:
    control = control_for(session)
    params = params or PipelineParams()
    params.enable_metrics = True
    params.enable_usage_metrics = True
    transcripts = Transcripts(session)
    transcripts.on_caller = control.caller_said
    transcripts.on_missing = control.transcript_missing
    recorder = CallRecorder(
        session,
        input_transport=transport.input(),
        output_transport=transport.output(),
    )
    worker = PipelineWorker(
        pipeline,
        params=params,
        observers=[latency_observer(session), usage, transcripts, control, recorder],
        enable_rtvi=False,
    )

    control.bind(session, transport.output(), aggregators.user().context, worker, transcripts)
    greeted = False
    pipeline_running = False

    async def on_pipeline_error(worker, frame: ErrorFrame):
        if isinstance(frame.processor, (BaseInputTransport, BaseOutputTransport)):
            return
        await handle_provider_error(
            session,
            control,
            provider=provider_name(frame.processor, fallback=session.voice),
            exc=frame,
            detail=frame.error,
            play_close=greeted and pipeline_running,
        )

    add_handler = getattr(worker, "add_event_handler", None)
    if callable(add_handler) and not asyncio.iscoroutinefunction(add_handler):
        add_handler("on_pipeline_error", on_pipeline_error)

    @aggregators.assistant().event_handler("on_assistant_turn_stopped")
    async def on_agent_said(aggregator, message):
        transcripts.agent_said(message)
        control.agent_said(message)

    @transport.event_handler("on_client_connected")
    async def on_client_connected(transport, client):
        nonlocal greeted
        if greeted:
            return
        greeted = True
        if session.voice != "cascade":
            # Initialise the live connection with an empty history.
            await worker.queue_frame(LLMRunFrame())
        await control.play("greeting")

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(transport, client):
        control.closing = True
        control.hygiene.mark_closing()
        if not control.ended:
            session.log("caller_hung_up")
        await worker.cancel()

    cap = asyncio.create_task(control.watch())
    try:
        runner = WorkerRunner(handle_sigint=False)
        await runner.add_workers(worker)
        pipeline_running = True
        try:
            await runner.run()
        finally:
            pipeline_running = False
    except Exception as exc:
        if greeted and not control.closing:
            await handle_provider_error(
                session,
                control,
                provider=provider_name(exc, fallback=session.voice),
                exc=exc,
                play_close=False,
            )
        else:
            raise
    finally:
        cap.cancel()
        await asyncio.gather(cap, return_exceptions=True)
        await control.close()
        try:
            await transcripts.close()
        finally:
            # The server finishes the session and closes its database on return.
            await asyncio.gather(*session.brain_tasks, return_exceptions=True)
            if greeted or recorder.has_audio:
                try:
                    await recorder.save_async()
                except Exception:
                    logger.exception(f"call {session.call_id}: failed to save recording")
