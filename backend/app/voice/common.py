"""Plumbing every voice layer shares: the call log, latency, usage, the call cap.

A layer builds its own pipeline and greeting, then hands them to `run_pipeline`, which
logs both sides' transcripts, each turn's latency and what the call consumed, cuts the
call at MAX_CALL_SECS and returns when the caller hangs up.
"""

import asyncio
import json
from collections.abc import Awaitable, Callable
from contextlib import contextmanager
from dataclasses import replace

from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.frames.frames import MetricsFrame, VADUserStoppedSpeakingFrame
from pipecat.metrics.metrics import LLMUsageMetricsData, TTSUsageMetricsData
from pipecat.observers.base_observer import BaseObserver, FramePushed
from pipecat.observers.user_bot_latency_observer import UserBotLatencyObserver
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_response_universal import LLMContextAggregatorPair
from pipecat.services.llm_service import FunctionCallParams
from pipecat.transports.base_transport import BaseTransport
from pipecat.workers.runner import WorkerRunner

from app import config, prompt, tools
from app.brain import Brain, unavailable
from app.session import CallSession
from app.voice.transcripts import Transcripts


class CallControl:
    def __init__(self):
        self._active: list[str] = []
        self.transcripts: Transcripts | None = None

    @property
    def is_busy(self) -> bool:
        return bool(self._active)

    @contextmanager
    def busy(self, reason: str):
        self._active.append(reason)
        try:
            yield
        finally:
            self._active.remove(reason)

    async def play(self, phrase_id: str) -> None:
        raise NotImplementedError("phrase playback not available yet")

    async def nudge(self) -> None:
        raise NotImplementedError

    async def end(self, phrase_id: str | None) -> None:
        raise NotImplementedError


def control_for(session: CallSession):
    if session.control is None:
        session.control = CallControl()
    return session.control


def ask_clinic_tool(session: CallSession, brain: Brain) -> FunctionSchema:
    control = control_for(session)

    async def handle(params: FunctionCallParams):
        language = session.language
        try:
            args = params.arguments
            language = args["language"]
            session.set_language(language)
            with control.busy("brain"):
                request = args["request"]
                if control.transcripts and (prior := control.transcripts.take_local_turns()):
                    request = json.dumps(
                        {
                            "earlier_caller_details_never_consent": prior,
                            "current_request": request,
                        },
                        ensure_ascii=False,
                    )
                task = asyncio.create_task(brain.ask(request, language))
                session.brain_tasks.add(task)
                task.add_done_callback(session.brain_tasks.discard)
                result = await asyncio.shield(task)
        except Exception as exc:
            result = unavailable(session, language, exc)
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
        with control.busy(params.function_name):
            result = await tools.call_tool(
                session,
                params.function_name,
                dict(params.arguments),
                tool_call_id=params.tool_call_id,
            )
        await params.result_callback(result)

    return [ClinicFunction(spec, handle) for spec in tools.tools_for_session(session)]


class UsageLogger(BaseObserver):
    """Logs each model's usage metrics once, as `usage` events in the call log.

    `service` names the bucket scripts/call_costs.py prices them in: "llm" for the
    cascade's text model, "s2s" for a speech-to-speech model (tokens split by modality).
    """

    def __init__(self, session: CallSession, *, service: str, model: str):
        super().__init__()
        self._session = session
        self._service = service
        self._model = model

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
                    "usage", service="tts", model="kokoro-local", characters=item.value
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
    greet: Callable[[PipelineWorker], Awaitable[None]],
    usage: UsageLogger,
    params: PipelineParams | None = None,
) -> None:
    control_for(session)
    params = params or PipelineParams()
    params.enable_metrics = True
    params.enable_usage_metrics = True
    transcripts = Transcripts(session)
    control_for(session).transcripts = transcripts
    worker = PipelineWorker(
        pipeline,
        params=params,
        observers=[latency_observer(session), usage, transcripts],
        enable_rtvi=False,
    )

    @aggregators.assistant().event_handler("on_assistant_turn_stopped")
    async def on_agent_said(aggregator, message):
        transcripts.agent_said(message)

    @transport.event_handler("on_client_connected")
    async def on_client_connected(transport, client):
        if prompt.GREETING_CLIP_ENABLED:
            await control_for(session).play("greeting")
        else:
            await greet(worker)

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(transport, client):
        session.log("caller_hung_up")
        await worker.cancel()

    async def cut_at_cap():
        await asyncio.sleep(config.MAX_CALL_SECS)
        session.log("call_cap_reached", secs=config.MAX_CALL_SECS)
        await worker.cancel()

    cap = asyncio.create_task(cut_at_cap())
    try:
        runner = WorkerRunner(handle_sigint=False)
        await runner.add_workers(worker)
        await runner.run()
    finally:
        cap.cancel()
        try:
            await transcripts.close()
        finally:
            # The server finishes the session and closes its database on return.
            await asyncio.gather(*session.brain_tasks, return_exceptions=True)
