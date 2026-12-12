from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    FunctionCallsStartedFrame,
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


async def test_gemini(monkeypatch, tmp_path):
    session = make_session(tmp_path, voice="gemini")
    result = {"say": "Hello", "phrase": None}

    async def ask(request, language):
        assert request == "hours" and session.language == language == "en"
        assert session.control.is_busy
        return result

    monkeypatch.setattr(config, "GOOGLE_API_KEY", "fake")
    monkeypatch.setattr(gemini, "Brain", lambda s: SimpleNamespace(ask=ask))
    service = Mock()
    monkeypatch.setattr(gemini, "GeminiLiveLLMService", service)
    gemini.make_llm(session)
    (tool,) = service.call_args.kwargs["tools"]
    assert tool.name == "ask_clinic"
    assert tool.required == ["request", "language"]
    callback = AsyncMock()
    await tool.handler(
        SimpleNamespace(arguments={"request": "hours", "language": "en"}, result_callback=callback)
    )
    callback.assert_awaited_once_with(result)
    assert not session.control.is_busy
    with pytest.raises(NotImplementedError, match="phrase playback not available yet"):
        await session.control.play("emergency")


async def test_cascade(monkeypatch, tmp_path):
    session = make_session(tmp_path, voice="cascade")
    schemas = common.clinic_tools(session)
    assert [s.name for s in schemas] == [s["name"] for s in tools.tools_for_session(session)]
    real = tools.call_tool

    async def check(s, name, args):
        assert s.control.is_busy
        with s.control.busy("nested"):
            assert s.control.is_busy
        assert s.control.is_busy
        return await real(s, name, args)

    monkeypatch.setattr(tools, "call_tool", check)
    callback = AsyncMock()
    tool = next(t for t in schemas if t.name == "discard_pending")
    await tool.handler(
        SimpleNamespace(function_name=tool.name, arguments={}, result_callback=callback)
    )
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
    obs.close()


async def test_missing(tmp_path):
    session = make_session(tmp_path)
    obs, send = observer(session)
    await send(1, VADUserStartedSpeakingFrame())
    await send(1.9, VADUserStoppedSpeakingFrame())
    assert not obs.timers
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
    obs.close()
    assert all(t.cancelled() for t in obs.timers)


async def test_timing(tmp_path):
    s = make_session(tmp_path, voice="gemini")
    obs, send = observer(s)
    for i, (ask, final) in enumerate([(2, 3), (7, 6), (10, 13), (15, None)]):
        await send(1 + 4 * i, VADUserStartedSpeakingFrame())
        call = SimpleNamespace(function_name="ask_clinic", tool_call_id=str(i))
        frames = [(ask, FunctionCallsStartedFrame([call]), FrameDirection.DOWNSTREAM)]
        if final:
            frames.append(
                (final, TranscriptionFrame("hello", "", "", language="en"), FrameDirection.UPSTREAM)
            )
        for args in sorted(frames):
            await send(*args)
    obs.close()
    assert s.language == "es"
    assert read_calls(s.log_path.parent) == {
        "gemini": dict(
            total=4, unmatched=1, late=2, late_pct=200 / 3, p50_secs=2, p90_secs=2.8, max_secs=3
        )
    }
    assert report([])["max_secs"] is None
