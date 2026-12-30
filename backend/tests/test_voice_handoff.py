import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    FunctionCallsStartedFrame,
    LLMContextUserTurnFrame,
    TranscriptionFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection

from app import config, tools
from app.voice import common, gemini
from app.voice.echo import is_echo
from app.voice.transcripts import Transcripts
from scripts.transcript_timing import read_calls, report
from tests.session_fixtures import make_session, read_events


@pytest.fixture(autouse=True)
def _default_gemini_mode(monkeypatch):
    monkeypatch.setattr(config, "GEMINI_MODE", "brain")


async def test_gemini(monkeypatch, tmp_path):
    session = make_session(tmp_path, voice="gemini")
    result = {"say": "Hello", "phrase": None}

    async def ask(request, language):
        assert request == "hours" and session.language == language == "en"
        assert session.control.is_busy
        return result

    monkeypatch.setattr(config, "GOOGLE_API_KEY", "fake")
    monkeypatch.setattr(gemini, "Brain", lambda s: SimpleNamespace(ask=ask, undelivered=set()))
    monkeypatch.setattr(config, "GEMINI_MODEL", "gemini-3.8-live")
    service = gemini.make_llm(session)
    service._sync_registered_tool_handlers(None)
    (tool,) = service._tools_from_init.standard_tools
    registered = service._functions["ask_clinic"]
    assert registered.cancel_on_interruption
    declarations = service.get_llm_adapter().from_standard_tools(service._tools_from_init)
    service._tag_tool_behaviors(declarations)
    (declaration,) = declarations[0]["function_declarations"]
    assert declaration["name"] == "ask_clinic" and declaration["behavior"] == "BLOCKING"
    assert tool.name == "ask_clinic"
    assert tool.required == ["request", "language"]
    callback = AsyncMock()
    await registered.handler(
        SimpleNamespace(arguments={"request": "hours", "language": "en"}, result_callback=callback)
    )
    callback.assert_awaited_once_with(result)
    assert not session.control.is_busy
    with pytest.raises(RuntimeError, match="not connected"):
        await session.control.play("emergency")


async def test_cascade(monkeypatch, tmp_path):
    session = make_session(tmp_path, voice="cascade")
    schemas = common.clinic_tools(session)
    assert [s.name for s in schemas] == [s["name"] for s in tools.tools_for_session(session)]
    from pipecat.processors.aggregators.llm_context import LLMContext

    from app.voice.cascade import ClinicLLM

    converted = ClinicLLM.adapter_class().from_standard_tools(LLMContext(tools=schemas).tools)
    assert converted == [
        dict(name=s["name"], description=s["description"], input_schema=s["parameters"])
        for s in tools.tools_for_session(session)
    ]
    real = tools.call_tool

    async def check(s, name, args, *, tool_call_id):
        assert s.control.is_busy
        with s.control.busy("nested"):
            assert s.control.is_busy
        assert s.control.is_busy
        return await real(s, name, args, tool_call_id=tool_call_id)

    monkeypatch.setattr(tools, "call_tool", check)
    callback = AsyncMock()
    tool = next(t for t in schemas if t.name == "discard_pending")
    await tool.handler(
        SimpleNamespace(
            function_name=tool.name,
            tool_call_id="provider-id",
            arguments={},
            result_callback=callback,
        )
    )
    assert [e["id"] for e in read_events(session) if "id" in e] == ["provider-id"] * 2
    assert callback.await_args.args[0]["error"] == "nothing_pending"
    assert not session.control.is_busy


@pytest.mark.parametrize(
    "text,start,expected",
    [
        ("Su cita es el miércoles", 2, True),
        ("Su cita es el miércoles", 4.6, False),
        ("Su cita es el miércoles", 4.5, False),
        ("No, espera", 2, False),
        ("Su cita es el miércoles", None, False),
        ("su CIta es el miercoles!", 4.49, True),
        ("otra cita es el miércoles", 3, True),
        ("otra cosa es el miércoles", 3, False),
        ("miércoles el es cita su", 3, False),
        ("cita cita cita", 3, False),
    ],
)
def test_echo(text, start, expected):
    assert (
        is_echo(text, start, 5, [(1, 4)], [(1, "No, espera. Su cita"), (3, "es el miércoles")])
        is expected
    )


def test_window():
    assert not is_echo("one two three", 10, 11, [(9, None)], [(2, "one two three")])


def observer(session):
    transcripts = Transcripts(session)

    async def send(t, frame, direction=FrameDirection.DOWNSTREAM):
        session.elapsed = lambda: t
        await transcripts.on_push_frame(
            SimpleNamespace(frame=frame, first_push=True, direction=direction)
        )

    return transcripts, send


async def test_matcher_even_on_echo(tmp_path):
    s = make_session(tmp_path, voice="cascade", control=common.CallControl())
    obs, send = observer(s)
    text = "I can't breathe and the bleeding won't stop"
    await send(1, BotStartedSpeakingFrame())
    obs.agent_said(SimpleNamespace(content=text, interrupted=False))
    await send(2, VADUserStartedSpeakingFrame(start_secs=0.2))
    await send(3, BotStoppedSpeakingFrame())
    await send(4, VADUserStoppedSpeakingFrame(stop_secs=0.4))
    await send(5, TranscriptionFrame(text, "", "", language="en"))
    assert s.language == "en"
    assert s.last_caller_text is None
    transcript = next(e for e in read_events(s) if e.get("role") == "caller")
    assert transcript["echo"] and transcript["speech"] == [1.8, 3.6]
    event = read_events(s)[-1]
    assert event["trigger"] == "matcher"
    assert event["reason"] == "red_flag_breathing"
    assert event["red_flags"] == ["red_flag_breathing", "red_flag_bleeding"]
    await send(6, TranscriptionFrame("Hola", "", "", language="fr"))
    assert s.language == "en"
    await send(7, TranscriptionFrame("Hola", "", "", language="es"))
    assert s.language == "es"
    await obs.close()


async def test_missing(tmp_path):
    session = make_session(tmp_path, voice="cascade")
    obs, send = observer(session)
    await send(1, VADUserStartedSpeakingFrame())
    await send(1.9, VADUserStoppedSpeakingFrame())
    obs.missing(obs.turn)
    assert len(read_events(session)) == 1
    await send(2, VADUserStartedSpeakingFrame())
    await send(3.2, VADUserStoppedSpeakingFrame(stop_secs=0.2))
    turn = obs.turn
    await send(4, VADUserStartedSpeakingFrame())
    session.elapsed = lambda: 5
    obs.missing(turn)
    assert read_events(session)[-1] == dict(
        kind="transcript_missing", t=5, speech=[2, 3], waited_secs=2
    )
    assert session.last_caller_text is None
    await send(6, VADUserStoppedSpeakingFrame())
    await send(7, TranscriptionFrame("hello", "", ""))
    assert obs.turn.timer.cancelled()
    await obs.close()
    assert not obs.open_segments


def ask_frame(call_id="ask"):
    return FunctionCallsStartedFrame(
        [SimpleNamespace(function_name="ask_clinic", tool_call_id=call_id)]
    )


async def test_timing(tmp_path):
    s = make_session(tmp_path, voice="gemini")
    obs, send = observer(s)
    for i, (ask, final) in enumerate([(2, 3), (7, 6), (10, 13), (15, None)]):
        await send(1 + 4 * i, VADUserStartedSpeakingFrame())
        frames = [(ask, ask_frame(str(i)), FrameDirection.DOWNSTREAM)]
        if final:
            frames.extend(
                [
                    (
                        final - 0.6,
                        TranscriptionFrame("hello", "", "", language="en"),
                        FrameDirection.UPSTREAM,
                    ),
                    (final, VADUserStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM),
                ]
            )
        for args in sorted(frames, key=lambda item: item[0]):
            await send(*args)
    await obs.close()
    assert s.language == "es"
    assert read_calls(s.log_path.parent) == {
        "gemini": dict(
            total=4, unmatched=1, late=2, late_pct=200 / 3, p50_secs=2, p90_secs=2.8, max_secs=3
        )
    }
    assert report([])["max_secs"] is None


@pytest.mark.parametrize("failure", ["cancel", "timeout", "error"])
async def test_interrupted_brain_retains_completed_tools(tmp_path, failure):
    import asyncio

    from app.brain import Brain

    session = make_session(tmp_path, voice="gemini")
    waiting = asyncio.Event()
    release = asyncio.Event()
    fake = AsyncMock()

    async def reply(system, messages, specs, *, tool_choice):
        if len(messages) == 1:
            return {
                "content": [dict(type="tool_use", id="provider", name="discard_pending", input={})]
            }
        if len(messages) == 3:
            waiting.set()
            if failure == "cancel":
                await release.wait()
                return {"content": [dict(type="text", text="Finished")]}
            if failure == "timeout":
                raise TimeoutError
            raise ValueError
        return {"content": [dict(type="text", text="OK")]}

    fake.reply.side_effect = reply
    brain = Brain(session, llm=fake)
    tool = common.ask_clinic_tool(session, brain)
    callback = AsyncMock()
    task = asyncio.create_task(
        tool.handler(
            SimpleNamespace(
                arguments=dict(request="discard", language="en"), result_callback=callback
            )
        )
    )
    if failure == "cancel":
        await waiting.wait()
        assert session.control.is_busy
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        callback.assert_not_awaited()
        release.set()
    else:
        await task
        assert callback.await_args.args[0]["error"] == "brain_unavailable"
    assert not session.control.is_busy
    assert [e["id"] for e in read_events(session) if "id" in e] == ["provider"] * 2
    assert (await brain.ask("again", "en"))["say"] == "OK"
    history = fake.reply.call_args.args[1]
    assert history[2]["content"][0]["tool_use_id"] == "provider"
    assert "nothing_pending" in history[2]["content"][0]["content"]
    assert history[3]["role"] == "assistant"
    if failure == "cancel":
        assert history[3]["content"] == [{"type": "text", "text": "Finished"}]
        assert [e["say"] for e in read_events(session) if e["kind"] == "brain_reply"] == [
            "Finished",
            "OK",
        ]
    else:
        assert "interrupted" in history[3]["content"]


async def test_split_red_flag(tmp_path):
    session = make_session(tmp_path, voice="cascade", control=common.CallControl())
    obs, send = observer(session)
    await send(1, TranscriptionFrame("tengo la cara hinchada", "", ""))
    await send(2, TranscriptionFrame("y fiebre", "", ""))
    assert read_events(session)[-1]["red_flags"] == ["red_flag_swelling_fever"]
    await obs.close()


@pytest.mark.parametrize(
    "voice,direction",
    [("cascade", FrameDirection.DOWNSTREAM), ("openai", FrameDirection.UPSTREAM)],
)
async def test_late_final_matches_oldest_open_segment(tmp_path, voice, direction):
    session = make_session(tmp_path, voice=voice)
    obs, send = observer(session)
    await send(1, BotStartedSpeakingFrame())
    obs.agent_said(SimpleNamespace(content="lunes por la tarde", interrupted=False))
    await send(2, VADUserStartedSpeakingFrame())
    await send(3, VADUserStoppedSpeakingFrame())
    old = obs.turn
    await send(3.1, BotStoppedSpeakingFrame())
    await send(4, VADUserStartedSpeakingFrame())
    await send(4.5, TranscriptionFrame("lunes por la tarde", "", ""), direction)
    assert old.timer.cancelled()
    assert read_events(session)[-1]["speech"] == [2, 3]
    assert read_events(session)[-1]["echo"]
    await send(5, VADUserStoppedSpeakingFrame())
    session.elapsed = lambda: 7
    obs.missing(obs.turn)
    assert read_events(session)[-1]["speech"] == [4, 5]
    assert read_events(session)[-1]["kind"] == "transcript_missing"
    await obs.close()


async def test_gemini_fragmented_negative(tmp_path):
    from app.negatives import is_clear_negative

    s = make_session(tmp_path, voice="gemini")
    obs, send = observer(s)
    await send(1, VADUserStartedSpeakingFrame())
    await send(2.2, TranscriptionFrame("No.", "", ""), FrameDirection.UPSTREAM)
    await send(2.4, VADUserStoppedSpeakingFrame(stop_secs=0.3))
    first_timer = obs.turn.settle
    await send(2.5, TranscriptionFrame("Mejor el jueves.", "", ""), FrameDirection.UPSTREAM)
    assert s.last_caller_text is None and obs.turn.settle is not first_timer
    await send(2.6, ask_frame())
    assert s.last_caller_text.text == "No. Mejor el jueves."
    assert is_clear_negative(s.last_caller_text.text)
    timing = next(e for e in read_events(s) if e["kind"] == "ask_clinic_timing")
    assert s.last_caller_text.t <= timing["ask_t"]
    await send(3, LLMContextUserTurnFrame(text="ignored", timestamp=""))
    await obs.close()
    finals = [e for e in read_events(s) if e["kind"] == "transcript"]
    assert len(finals) == 1 and finals[0]["speech"] == [1, 2.1]
    assert read_events(s)[-1]["delay_secs"] == 0


async def test_gemini_settle_after_ask(tmp_path, monkeypatch):
    s = make_session(tmp_path, voice="gemini")
    obs, send = observer(s)
    await send(1, VADUserStartedSpeakingFrame())
    await send(2, VADUserStoppedSpeakingFrame())
    await send(2.1, ask_frame())
    await send(2.2, TranscriptionFrame("Tengo", "", ""), FrameDirection.UPSTREAM)
    await send(
        2.3, TranscriptionFrame("la cara hinchada y fiebre.", "", ""), FrameDirection.UPSTREAM
    )
    assert obs.turn.timer.cancelled() and s.last_caller_text is None

    # Advance only the settle task's clock, without waiting in real time.
    async def advance(delay):
        assert delay == pytest.approx(0.5)
        s.elapsed = lambda: 2.8

    monkeypatch.setattr("app.voice.transcripts.asyncio", SimpleNamespace(sleep=advance))
    await obs.turn.settle
    assert s.last_caller_text.t < 2.1 + config.CONFIRM_TRANSCRIPT_WAIT_SECS
    assert s.last_caller_text.text == "Tengo la cara hinchada y fiebre."
    events = read_events(s)
    assert events[-1]["red_flags"] == ["red_flag_swelling_fever"]
    assert next(e for e in events if e["kind"] == "ask_clinic_timing")["delay_secs"] == 0.7
    await obs.close()


@pytest.mark.parametrize("expire", [False, True])
async def test_timing_unmatched_at_next_segment(tmp_path, expire):
    s = make_session(tmp_path, voice="gemini")
    obs, send = observer(s)
    await send(1, VADUserStartedSpeakingFrame())
    await send(2, VADUserStoppedSpeakingFrame())
    await send(2.1, ask_frame())
    if expire:
        s.elapsed = lambda: 4
        obs.missing(obs.turn)
    assert not any(e["kind"] == "ask_clinic_timing" for e in read_events(s))
    await send(5, VADUserStartedSpeakingFrame())
    assert read_events(s)[-1]["delay_secs"] is None
    await obs.close()
    assert len([e for e in read_events(s) if e["kind"] == "ask_clinic_timing"]) == 1


async def test_cascade_multiple_finals_share_segment(tmp_path):
    s = make_session(tmp_path, voice="cascade")
    obs, send = observer(s)
    await send(1, BotStartedSpeakingFrame())
    obs.agent_said(SimpleNamespace(content="lunes por la tarde", interrupted=False))
    await send(2, VADUserStartedSpeakingFrame())
    await send(2.1, TranscriptionFrame("Sí", "", ""))
    await send(2.5, TranscriptionFrame("lunes por la tarde", "", ""))
    assert read_events(s)[-1]["echo"]
    await send(3, VADUserStoppedSpeakingFrame())
    await send(3.2, TranscriptionFrame("lunes por la tarde", "", ""))
    assert read_events(s)[-1]["speech"] == [2, 3]
    assert read_events(s)[-1]["echo"]
    assert s.last_caller_text.text == "Sí"
    await obs.close()


async def test_gemini_negative_after_cough(tmp_path):
    session = make_session(tmp_path, voice="gemini")
    obs, send = observer(session)
    await send(1, VADUserStartedSpeakingFrame())
    await send(1.3, VADUserStoppedSpeakingFrame())
    cough = obs.turn
    await send(1.8, VADUserStartedSpeakingFrame())
    await send(2.2, TranscriptionFrame("No.", "", ""), FrameDirection.UPSTREAM)
    await send(2.6, VADUserStoppedSpeakingFrame())
    await send(2.7, ask_frame())
    assert session.last_caller_text.text == "No."
    assert obs.open_segments == [cough]
    obs.missing(cough)
    await obs.close()
    transcript, timing = read_events(session)[1:]
    assert transcript["speech"] == [1.8, 2.6]
    assert timing["delay_secs"] == 0


async def test_hangup_drains_shielded_brain_before_finish(tmp_path, monkeypatch):
    import asyncio

    from app.brain import Brain

    session = make_session(tmp_path, voice="gemini")
    started = asyncio.Event()
    release = asyncio.Event()

    async def reply(*args, **kwargs):
        started.set()
        await release.wait()
        return {"content": [{"type": "text", "text": "Done"}]}

    tool = common.ask_clinic_tool(session, Brain(session, llm=SimpleNamespace(reply=reply)))
    handlers = {}
    transport = Mock()
    transport.event_handler.side_effect = lambda name: lambda fn: handlers.setdefault(name, fn)
    runner = AsyncMock()
    worker = AsyncMock()

    async def run():
        handler = asyncio.create_task(
            tool.handler(
                SimpleNamespace(
                    arguments={"request": "hours", "language": "es"}, result_callback=AsyncMock()
                )
            )
        )
        await started.wait()
        worker.cancel.side_effect = handler.cancel
        await handlers["on_client_disconnected"](transport, None)
        with pytest.raises(asyncio.CancelledError):
            await handler
        # The reply can only arrive after the runner returns to pipeline cleanup.
        asyncio.get_running_loop().call_soon(release.set)

    runner.run.side_effect = run
    monkeypatch.setattr(common, "WorkerRunner", Mock(return_value=runner))
    monkeypatch.setattr(common, "PipelineWorker", Mock(return_value=worker))
    await common.run_pipeline(transport, session, Mock(), Mock(), usage=Mock())
    assert read_events(session)[-1]["kind"] == "brain_reply"
    session.finish()
    await asyncio.sleep(0)
    assert not session.brain_tasks
    assert [e["kind"] for e in read_events(session)] == [
        "call_started",
        "brain_request",
        "caller_hung_up",
        "brain_reply",
        "outcome",
        "call_ended",
    ]


async def test_short_gemini_answer_without_vad_does_not_reuse_speech(tmp_path):
    s = make_session(tmp_path, voice="gemini")
    obs, send = observer(s)
    await send(8, VADUserStartedSpeakingFrame())
    await send(16.9, VADUserStoppedSpeakingFrame())
    await send(18, TranscriptionFrame("Me duele", "", ""), FrameDirection.UPSTREAM)
    await send(18.1, ask_frame("a"))
    await send(20, BotStartedSpeakingFrame())
    await send(31, BotStoppedSpeakingFrame())
    await send(33, ask_frame("b"))
    await send(33.1, TranscriptionFrame("No.", "", ""), FrameDirection.UPSTREAM)
    await obs.close()
    finals = [e for e in read_events(s) if e["kind"] == "transcript"]
    assert finals[0]["speech"] == [8, 16.9]
    assert "speech" not in finals[1] and s.last_caller_text.text == "No."
    assert read_events(s)[-1]["delay_secs"] == 0.1


async def test_gemini_pause_within_sentence_restarts_missing_deadline(tmp_path):
    s = make_session(tmp_path, voice="gemini")
    obs, send = observer(s)
    await send(37.6, VADUserStartedSpeakingFrame())
    await send(41.5, VADUserStoppedSpeakingFrame())
    timer = obs.turn.timer
    await send(43.2, VADUserStartedSpeakingFrame())
    assert timer.cancelled()
    await send(47.4, VADUserStoppedSpeakingFrame())
    await send(48.1, VADUserStartedSpeakingFrame())
    await send(50.1, VADUserStoppedSpeakingFrame())
    await send(51.2, TranscriptionFrame("No, tampoco.", "", ""), FrameDirection.UPSTREAM)
    await send(51.3, ask_frame())
    await obs.close()
    assert not any(e["kind"] == "transcript_missing" for e in read_events(s))
    assert read_events(s)[1]["speech"] == [37.6, 50.1]


async def test_latency_uses_call_clock_even_on_a_wall_clock_step(tmp_path):
    from pipecat.observers.base_observer import FramePushed

    now = 85.4
    s = make_session(tmp_path)
    s.elapsed = lambda: now
    obs = common.latency_observer(s)

    def event(frame, first=True):
        return FramePushed(Mock(), Mock(), frame, FrameDirection.DOWNSTREAM, 0, first)

    stop = VADUserStoppedSpeakingFrame(timestamp=66.6, stop_secs=0.2)
    await obs.on_push_frame(event(stop))
    now = 87
    await obs.on_push_frame(event(stop, False))
    now = 89.2
    await obs.on_push_frame(event(BotStartedSpeakingFrame()))
    await asyncio.sleep(0)
    assert stop.timestamp == 66.6
    assert [e["secs"] for e in read_events(s) if e["kind"] == "latency"] == [4]
    assert read_events(s)[-1]["total_secs"] == 4


async def test_local_turn_preserves_new_patient_context_once(tmp_path):
    import json

    s = make_session(tmp_path, voice="gemini")
    obs, send = observer(s)
    brain = AsyncMock()
    tool = common.ask_clinic_tool(s, brain)
    s.control.transcripts = obs
    await send(1, VADUserStartedSpeakingFrame())
    await send(2, TranscriptionFrame("Soy nueva.", "", ""), FrameDirection.UPSTREAM)
    await send(3, VADUserStoppedSpeakingFrame())
    await send(4, BotStartedSpeakingFrame())
    await send(5, BotStoppedSpeakingFrame())
    await send(6, VADUserStartedSpeakingFrame())
    await send(7, TranscriptionFrame("No.", "", ""), FrameDirection.UPSTREAM)
    await send(8, VADUserStoppedSpeakingFrame())
    await send(9, ask_frame())
    params = SimpleNamespace(
        arguments={"language": "es", "request": "No."}, result_callback=AsyncMock()
    )
    await tool.handler(params)
    assert json.loads(brain.ask.call_args.args[0]) == {
        "earlier_caller_details_never_consent": ["Soy nueva."],
        "current_request": "No.",
    }
    assert obs.take_local_turns() == ([], "") and s.last_caller_text.text == "No."
    await obs.close()


async def test_current_words_take_priority_over_an_incomplete_summary(tmp_path):
    import json

    s = make_session(tmp_path, voice="gemini")
    obs, send = observer(s)
    brain = AsyncMock()
    tool = common.ask_clinic_tool(s, brain)
    s.control.transcripts = obs
    await send(1, VADUserStartedSpeakingFrame())
    await send(2, TranscriptionFrame("Soy nueva. Laura Prado.", "", ""), FrameDirection.UPSTREAM)
    await send(3, VADUserStoppedSpeakingFrame())
    await send(4, ask_frame())
    await tool.handler(
        SimpleNamespace(
            arguments={"language": "es", "request": "Laura Prado"}, result_callback=AsyncMock()
        )
    )
    assert json.loads(brain.ask.call_args.args[0]) == {
        "current_request": "Soy nueva. Laura Prado.",
        "voice_summary": "Laura Prado",
    }
    await obs.close()


async def test_a_pause_does_not_lose_the_first_half_of_a_reply(tmp_path):
    import json

    s = make_session(tmp_path, voice="gemini")
    obs, send = observer(s)
    brain = AsyncMock()
    tool = common.ask_clinic_tool(s, brain)
    s.control.transcripts = obs
    for t, text in [(1, "Soy Laura Prado."), (4, "Nací el tres de mayo.")]:
        await send(t, VADUserStartedSpeakingFrame())
        await send(t + 1, TranscriptionFrame(text, "", ""), FrameDirection.UPSTREAM)
        await send(t + 2, VADUserStoppedSpeakingFrame())
    await send(7, ask_frame())
    await tool.handler(
        SimpleNamespace(
            arguments={"language": "es", "request": "Laura"}, result_callback=AsyncMock()
        )
    )
    assert json.loads(brain.ask.call_args.args[0]) == {
        "current_request": "Soy Laura Prado. Nací el tres de mayo.",
        "voice_summary": "Laura",
    }
    await obs.close()


async def test_an_answered_yes_split_by_a_noise_never_becomes_current_consent(tmp_path):
    s = make_session(tmp_path, voice="gemini")
    obs, send = observer(s)
    await send(1, VADUserStartedSpeakingFrame())
    await send(1.3, TranscriptionFrame("Sí.", "", ""), FrameDirection.UPSTREAM)
    await send(1.5, VADUserStoppedSpeakingFrame())
    await send(2.5, VADUserStartedSpeakingFrame())
    await send(2.7, VADUserStoppedSpeakingFrame())
    await send(3, BotStartedSpeakingFrame())
    await send(5, BotStoppedSpeakingFrame())
    await send(6, VADUserStartedSpeakingFrame())
    await send(7, TranscriptionFrame("¿Y la dirección?", "", ""), FrameDirection.UPSTREAM)
    await send(8, VADUserStoppedSpeakingFrame())
    await send(9, ask_frame())
    assert obs.take_local_turns() == (["Sí."], "¿Y la dirección?")
    await obs.close()


async def test_a_settled_reply_without_vad_reaches_the_brain(tmp_path):
    s = make_session(tmp_path, voice="gemini")
    obs, send = observer(s)
    await send(1, TranscriptionFrame("Nueva.", "", ""), FrameDirection.UPSTREAM)
    await obs.emit_fragments(obs.turn)
    await send(2, ask_frame())
    assert obs.take_local_turns() == ([], "Nueva.")
    await obs.close()
