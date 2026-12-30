"""Plumbing shared by every voice layer, including the fixed opening."""

import asyncio
import json
from dataclasses import replace

from loguru import logger
from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.frames.frames import LLMRunFrame, MetricsFrame, VADUserStoppedSpeakingFrame
from pipecat.metrics.metrics import LLMUsageMetricsData, TTSUsageMetricsData
from pipecat.observers.base_observer import BaseObserver, FramePushed
from pipecat.observers.user_bot_latency_observer import UserBotLatencyObserver
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_response_universal import LLMContextAggregatorPair
from pipecat.services.llm_service import FunctionCallParams
from pipecat.transports.base_transport import BaseTransport
from pipecat.workers.runner import WorkerRunner

from app import tools
from app.brain import Brain, unavailable
from app.recorder import CallRecorder
from app.session import CallSession
from app.voice.control import CallControl
from app.voice.transcripts import Transcripts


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
                done, _ = await asyncio.wait({task}, timeout=control.delay(original))
                if not done and not task.done():
                    try:
                        await control.hold(original, turn)
                    except Exception:
                        logger.exception("progress line failed")
                result = await asyncio.shield(task)
        except Exception as exc:
            result = unavailable(session, language, exc)
        control.expecting_reply()
        if task and control.turn == turn and not control.caller:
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
        with control.busy(params.function_name):
            result = await tools.call_tool(
                session,
                params.function_name,
                dict(params.arguments),
                tool_call_id=params.tool_call_id,
            )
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
        if not control.ended:
            session.log("caller_hung_up")
        await worker.cancel()

    cap = asyncio.create_task(control.watch())
    try:
        runner = WorkerRunner(handle_sigint=False)
        await runner.add_workers(worker)
        await runner.run()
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
