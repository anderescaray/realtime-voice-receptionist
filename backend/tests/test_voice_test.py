"""Plumbing for the voice test: session log, voice-layer switch, cost report."""

import json
from datetime import UTC, datetime

import pytest

from app import voice
from app.session import CallSession
from engine.slots import MADRID
from scripts import call_costs


def events(session: CallSession) -> list[dict]:
    return [json.loads(line) for line in session.log_path.read_text().splitlines()]


def test_session_logs_start_and_finishes_once(tmp_path):
    now = datetime(2026, 11, 5, 9, 30, tzinfo=UTC)
    session = CallSession.start(call_id="c1", now=now, calls_dir=tmp_path)
    session.log("transcript", role="caller", text="Hola")
    session.finish()
    session.finish()
    kinds = [e["kind"] for e in events(session)]
    assert kinds == ["call_started", "transcript", "outcome", "call_ended"]
    assert events(session)[0]["now"] == now.astimezone(MADRID).isoformat()


def test_unknown_voice_is_refused():
    with pytest.raises(ValueError, match="unknown VOICE"):
        voice.load("telepathy")


def test_openai_needs_its_key(tmp_path, monkeypatch):
    from app import config
    from app.voice import openai

    monkeypatch.setattr(config, "OPENAI_API_KEY", "")
    with pytest.raises(RuntimeError, match="VOICE=openai needs OPENAI_API_KEY in .env"):
        openai.make_llm(CallSession.start(calls_dir=tmp_path))


def test_openai_make_llm_configures_service_without_connecting(tmp_path, monkeypatch):
    from pipecat.services.openai.live.llm import OpenAILiveLLMService

    from app import config
    from app.voice import openai

    monkeypatch.setattr(config, "OPENAI_API_KEY", "sk-test-dummy")
    monkeypatch.setattr(config, "OPENAI_LIVE_MODEL", "gpt-live-1")
    monkeypatch.setattr(config, "OPENAI_VOICE", "cedar")

    session = CallSession.start(calls_dir=tmp_path, voice="openai")
    llm = openai.make_llm(session)

    assert isinstance(llm, OpenAILiveLLMService)
    assert llm.api_key == "sk-test-dummy"
    assert llm.base_url == "wss://api.openai.com/v1/live/sessions"
    assert llm._settings.model == "gpt-live-1"
    assert llm._settings.voice == "cedar"
    assert llm._settings.store is False
    assert llm._settings.system_instruction == session.instructions()
    assert "ask_clinic" not in session.instructions()
    assert "audio test line" in session.instructions()
    assert llm._delegation is None
    assert llm._websocket is None
    assert llm._receive_task is None


async def test_openai_greeting_is_trailing_developer_message(tmp_path):
    from pipecat.adapters.llm.services.open_ai_live_adapter import OpenAILiveLLMAdapter
    from pipecat.services.openai.live.llm import _trailing_developer_text

    from app.voice import openai

    session = CallSession.start(calls_dir=tmp_path, voice="openai")
    context = openai.make_context(session)
    messages = context.get_messages()

    assert messages
    assert messages[-1]["role"] == "developer"
    assert session.greeting in messages[-1]["content"]

    params = await OpenAILiveLLMAdapter().get_llm_invocation_params(
        context, system_instruction=session.instructions()
    )
    opening = _trailing_developer_text(params["input"])
    assert opening is not None and session.greeting in opening
    assert params["instructions"] == session.instructions()


async def test_openai_session_start_carries_instructions_and_opens_with_greeting(
    tmp_path, monkeypatch
):
    from pipecat.services.openai.live import events as live_events

    from app import config
    from app.voice import openai

    monkeypatch.setattr(config, "OPENAI_API_KEY", "test-key")
    session = CallSession.start(calls_dir=tmp_path, voice="openai")
    llm = openai.make_llm(session)
    sent: list = []

    async def capture(event):
        sent.append(event)

    monkeypatch.setattr(llm, "send_client_event", capture)
    llm._context = openai.make_context(session)
    await llm._send_session_config()

    assert len(sent) == 1 and isinstance(sent[0], live_events.SessionStartEvent)
    start = sent[0].session
    assert start.model == "gpt-live-1"
    assert start.instructions == session.instructions()
    assert start.store is False
    assert start.audio is not None and start.audio.output.voice == config.OPENAI_VOICE
    assert isinstance(start.delegation, live_events.ClientDelegationConfig)
    # The greeting cue is held back for the opening, not sent as prior history.
    assert start.input is None
    assert llm._opening_instruction is not None
    assert session.greeting in llm._opening_instruction


async def test_openai_usage_override_logs_live_seconds_and_skips_none(tmp_path, monkeypatch):
    from pipecat.services.openai.live import events as live_events

    from app import config
    from app.voice import openai

    monkeypatch.setattr(config, "OPENAI_API_KEY", "sk-test-dummy")
    monkeypatch.setattr(config, "OPENAI_LIVE_MODEL", "gpt-live-1")

    session = CallSession.start(calls_dir=tmp_path, voice="openai")
    llm = openai.make_llm(session)

    await llm._report_usage(live_events.Usage(seconds=42.36))
    await llm._report_usage(live_events.Usage(seconds=None))

    usage_events = [e for e in events(session) if e["kind"] == "usage"]
    assert len(usage_events) == 1
    assert usage_events[0]["service"] == "s2s"
    assert usage_events[0]["model"] == "gpt-live-1"
    assert usage_events[0]["live_seconds"] == 42.4


async def test_openai_user_aggregator_disables_interruptions_and_runs_vad_at_16k():
    from pipecat.audio.vad.vad_analyzer import VADState
    from pipecat.turns.user_turn_strategies import ExternalUserTurnStrategies

    from app.voice import openai

    params = openai.make_user_aggregator_params()
    assert isinstance(params.user_turn_strategies, ExternalUserTurnStrategies)
    assert params.user_turn_strategies.enable_interruptions is False
    assert params.vad_analyzer is not None

    vad = params.vad_analyzer
    try:
        assert openai.IN_RATE == 16_000
        vad.set_sample_rate(openai.IN_RATE)
        # 40 ms of 16 kHz mono PCM16 silence analyzes cleanly.
        silence = bytes(openai.IN_RATE * 2 * 40 // 1000)
        assert await vad.analyze_audio(silence) == VADState.QUIET
    finally:
        await vad.cleanup()


async def test_openai_pipeline_logs_latency_without_broadcasting_interruptions(tmp_path):
    from pipecat.frames.frames import (
        BotStartedSpeakingFrame,
        EndFrame,
        Frame,
        InterruptionFrame,
        ProposedUserStartedSpeakingFrame,
        ProposedUserStoppedSpeakingFrame,
        TranscriptionFrame,
        UserStartedSpeakingFrame,
        UserStoppedSpeakingFrame,
        VADUserStartedSpeakingFrame,
        VADUserStoppedSpeakingFrame,
    )
    from pipecat.pipeline.pipeline import Pipeline
    from pipecat.pipeline.worker import PipelineParams, PipelineWorker
    from pipecat.processors.aggregators.llm_response_universal import LLMContextAggregatorPair
    from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
    from pipecat.workers.runner import WorkerRunner

    from app.voice import common, openai

    seen: list[Frame] = []

    class Capture(FrameProcessor):
        async def process_frame(self, frame: Frame, direction: FrameDirection):
            await super().process_frame(frame, direction)
            seen.append(frame)
            await self.push_frame(frame, direction)

    session = CallSession.start(calls_dir=tmp_path, voice="openai")
    aggregators = LLMContextAggregatorPair(
        openai.make_context(session), user_params=openai.make_user_aggregator_params()
    )
    worker = PipelineWorker(
        Pipeline([aggregators.user(), Capture()]),
        params=PipelineParams(
            audio_in_sample_rate=openai.IN_RATE,
            audio_out_sample_rate=openai.OUT_RATE,
            enable_metrics=True,
        ),
        observers=[common.latency_observer(session)],
        enable_rtvi=False,
    )

    @worker.event_handler("on_pipeline_started")
    async def on_started(w, frame):
        await w.queue_frames(
            [
                VADUserStartedSpeakingFrame(start_secs=0.2),
                ProposedUserStartedSpeakingFrame(),
                VADUserStoppedSpeakingFrame(stop_secs=0.2),
                TranscriptionFrame("Hola", "", "2026-12-02T20:00:00Z"),
                ProposedUserStoppedSpeakingFrame(),
                BotStartedSpeakingFrame(),
                EndFrame(),
            ]
        )

    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(worker)
    await runner.run()

    assert any(isinstance(f, UserStartedSpeakingFrame) for f in seen)
    assert any(isinstance(f, UserStoppedSpeakingFrame) for f in seen)
    assert not any(isinstance(f, InterruptionFrame) for f in seen)
    latency_events = [e for e in events(session) if e["kind"] == "latency"]
    assert len(latency_events) == 1 and latency_events[0]["secs"] >= 0.0


def test_cost_report_prices_openai_live_seconds_by_largest_value(tmp_path):
    path = tmp_path / "openai-live.jsonl"
    lines = [
        {
            "t": 0,
            "kind": "voice_config",
            "voice": "openai",
            "s2s": "gpt-live-1",
            "s2s_voice": "marin",
        },
        {"t": 10, "kind": "usage", "service": "s2s", "model": "gpt-live-1", "live_seconds": 10.0},
        {"t": 40, "kind": "usage", "service": "s2s", "model": "gpt-live-1", "live_seconds": 40.0},
        {"t": 90, "kind": "usage", "service": "s2s", "model": "gpt-live-1", "live_seconds": 90.0},
        {"t": 90, "kind": "call_ended", "duration_secs": 90.0},
    ]
    path.write_text("\n".join(json.dumps(x) for x in lines))
    r = call_costs.report(path)
    assert r.label == "openai:gpt-live-1"
    assert r.s2s_usd == pytest.approx(0.075)
    assert r.usd == pytest.approx(0.075)
    assert r.stt_usd == 0 and not r.unpriced


def test_cost_report_handles_out_of_order_unknown_and_missing_live_usage(tmp_path):
    # Out-of-order and repeated reports still price from the largest cumulative value.
    unordered = tmp_path / "openai-unordered.jsonl"
    unordered.write_text(
        "\n".join(
            json.dumps(x)
            for x in [
                {"t": 0, "kind": "voice_config", "voice": "openai", "s2s": "gpt-live-1"},
                {
                    "t": 50,
                    "kind": "usage",
                    "service": "s2s",
                    "model": "gpt-live-1",
                    "live_seconds": 90.0,
                },
                {
                    "t": 60,
                    "kind": "usage",
                    "service": "s2s",
                    "model": "gpt-live-1",
                    "live_seconds": 40.0,
                },
                {
                    "t": 90,
                    "kind": "usage",
                    "service": "s2s",
                    "model": "gpt-live-1",
                    "live_seconds": 90.0,
                },
                {"t": 90, "kind": "call_ended", "duration_secs": 90.0},
            ]
        )
    )
    assert call_costs.report(unordered).s2s_usd == pytest.approx(0.075)

    # Unknown live model is flagged as unpriced.
    unknown = tmp_path / "openai-unknown.jsonl"
    unknown.write_text(
        "\n".join(
            json.dumps(x)
            for x in [
                {"t": 0, "kind": "voice_config", "voice": "openai", "s2s": "gpt-live-9"},
                {
                    "t": 30,
                    "kind": "usage",
                    "service": "s2s",
                    "model": "gpt-live-9",
                    "live_seconds": 30.0,
                },
                {"t": 30, "kind": "call_ended", "duration_secs": 30.0},
            ]
        )
    )
    r_unknown = call_costs.report(unknown)
    assert r_unknown.unpriced == {"gpt-live-9"}
    assert r_unknown.s2s_usd == 0.0

    # A call that ends before any usage report is billed for its own length.
    short = tmp_path / "openai-short.jsonl"
    short.write_text(
        "\n".join(
            json.dumps(x)
            for x in [
                {"t": 0, "kind": "voice_config", "voice": "openai", "s2s": "gpt-live-1"},
                {"t": 1, "kind": "call_ended", "duration_secs": 1.0},
            ]
        )
    )
    r_short = call_costs.report(short)
    assert r_short.s2s_usd == pytest.approx(0.05 / 60) and not r_short.unpriced

    # The last cumulative report lost at hang-up: the call's length is the floor.
    lost = tmp_path / "openai-lost-report.jsonl"
    lost.write_text(
        "\n".join(
            json.dumps(x)
            for x in [
                {"t": 0, "kind": "voice_config", "voice": "openai", "s2s": "gpt-live-1"},
                {
                    "t": 60,
                    "kind": "usage",
                    "service": "s2s",
                    "model": "gpt-live-1",
                    "live_seconds": 60.0,
                },
                {"t": 84, "kind": "call_ended", "duration_secs": 84.0},
            ]
        )
    )
    assert call_costs.report(lost).s2s_usd == pytest.approx(84 / 60 * 0.05)


def test_voice_bench_expected_usd_for_openai():
    from scripts import voice_bench

    assert voice_bench.EXPECTED_USD_PER_CALL["openai"] == pytest.approx(0.075)


def test_cost_report_prices_stt_by_minute_and_llm_by_token(tmp_path):
    path = tmp_path / "c2.jsonl"
    lines = [
        {"t": 0, "kind": "voice_config", "voice": "cascade", "stt": "flux-general-multi"},
        {"t": 2, "kind": "greeting_latency", "secs": 0.9},
        {
            "t": 5,
            "kind": "usage",
            "service": "llm",
            "model": "claude-haiku-5-5",
            "input_tokens": 1_000_000,
            "output_tokens": 100_000,
        },
        {"t": 5, "kind": "usage", "service": "tts", "model": "kokoro-local", "characters": 80},
        {"t": 6, "kind": "latency", "secs": 0.7},
        {"t": 9, "kind": "latency", "secs": 0.9},
        {"t": 120, "kind": "call_ended", "duration_secs": 120.0},
    ]
    path.write_text("\n".join(json.dumps(x) for x in lines))
    r = call_costs.report(path)
    assert r.stt_usd == pytest.approx(2 * 0.0078)
    assert r.llm_usd == pytest.approx(0.10 + 0.05)
    assert r.tts_usd == 0
    assert r.usd_per_min == pytest.approx((2 * 0.0078 + 0.15) / 2)
    assert r.latencies == [0.7, 0.9]
    assert not r.unpriced


def test_cost_report_flags_unknown_prices(tmp_path):
    path = tmp_path / "c3.jsonl"
    lines = [
        {"t": 0, "kind": "voice_config", "voice": "cascade", "stt": "nova-9"},
        {"t": 60, "kind": "call_ended", "duration_secs": 60.0},
    ]
    path.write_text("\n".join(json.dumps(x) for x in lines))
    assert call_costs.report(path).unpriced == {"nova-9"}


def test_heard_latency_is_paired_with_its_turn_breakdown(tmp_path):
    path = tmp_path / "c4.jsonl"
    stages = [
        {"key": "endpointing_wait", "secs": 0.2},
        {"key": "llm_inference", "secs": 0.5},
        {"key": "speech_synthesis", "secs": 0.4},
    ]
    lines = [
        {"t": 0, "kind": "voice_config", "voice": "cascade", "stt": "flux-general-multi"},
        {"t": 9.0, "kind": "latency_breakdown", "measured_from": "user_silence", "stages": stages},
        {"t": 9.1, "kind": "heard_latency", "secs": 1.5},
        # A breakdown without the model in it (a misplaced turn) is not used.
        {
            "t": 19.0,
            "kind": "latency_breakdown",
            "measured_from": "user_silence",
            "stages": [{"key": "endpointing_wait", "secs": 0.2}],
        },
        {"t": 19.1, "kind": "heard_latency", "secs": 2.0},
        {"t": 30, "kind": "call_ended", "duration_secs": 30.0},
    ]
    path.write_text("\n".join(json.dumps(x) for x in lines))
    turns = call_costs.report(path).turns
    assert [t.heard for t in turns] == [1.5, 2.0]
    assert turns[0].stages == {
        "endpointing_wait": 0.2,
        "llm_inference": 0.5,
        "speech_synthesis": 0.4,
    }
    assert turns[0].outside_server == pytest.approx(0.4)
    assert turns[1].stages == {} and turns[1].outside_server is None


def test_gemini_needs_its_key(tmp_path, monkeypatch):
    from app import config
    from app.voice import gemini

    monkeypatch.setattr(config, "GOOGLE_API_KEY", "")
    with pytest.raises(RuntimeError, match="GOOGLE_API_KEY"):
        gemini.make_llm(CallSession.start(calls_dir=tmp_path))


def test_cost_report_prices_speech_to_speech_by_modality(tmp_path):
    path = tmp_path / "c5.jsonl"
    usage = {
        "t": 5,
        "kind": "usage",
        "service": "s2s",
        "model": "gemini-3.8-live",
        "input_tokens": 1_200_000,  # 1M of it audio, 200k text
        "output_tokens": 300_000,  # 200k of it audio, 100k text
        "cache_read_tokens": 500_000,  # inside input_tokens already: not added again
        "input_audio_tokens": 1_000_000,
        "output_audio_tokens": 200_000,
    }
    lines = [
        {"t": 0, "kind": "voice_config", "voice": "gemini", "s2s": "gemini-3.8-live"},
        usage,
        {"t": 60, "kind": "call_ended", "duration_secs": 60.0},
    ]
    path.write_text("\n".join(json.dumps(x) for x in lines))
    r = call_costs.report(path)
    assert r.label == "gemini:gemini-3.8-live"
    assert r.s2s_usd == pytest.approx(0.2 * 0.75 + 1 * 3.00 + 0.1 * 4.50 + 0.2 * 12.00)
    assert r.stt_usd == 0 and not r.unpriced
    assert (r.audio_in_tokens, r.audio_out_tokens) == (1_000_000, 200_000)


def test_steady_clock_follows_the_monotonic_clock_only(monkeypatch):
    import time

    from app import steady_clock

    steady = steady_clock.steady_time_module(anchor=1000.0)
    monkeypatch.setattr(time, "time", lambda: 9e9)  # the wall clock steps far ahead
    assert 1000.0 <= steady.time() < 1001.0
    assert steady.monotonic is time.monotonic and steady.sleep is time.sleep


def test_steady_clock_reaches_every_pipecat_module_it_names():
    import importlib
    import time

    from app import steady_clock

    steady_clock.install()
    for name in steady_clock.MODULES:
        assert importlib.import_module(name).time is not time, name
