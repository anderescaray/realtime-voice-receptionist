import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    InterruptionFrame,
    TTSAudioRawFrame,
    TTSStoppedFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection

from app import config
from app.phrases import PHRASES, phrase_text
from app.voice import clips, common
from app.voice.control import CallControl, hold_delay
from app.voice.transcripts import Transcripts
from tests.session_fixtures import make_session, read_events


def frame_event(frame):
    return SimpleNamespace(frame=frame, first_push=True, direction=FrameDirection.DOWNSTREAM)


@pytest.fixture
def call(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CLIPS_VOICE_SET", "kokoro-ef_dora")
    c = CallControl()
    s = make_session(tmp_path, voice="gemini", control=c)
    now = Mock(return_value=4.0)
    monkeypatch.setattr(s, "elapsed", now)
    c.bind(s, AsyncMock(), Mock(), AsyncMock(), Transcripts(s))
    return c


async def deliver(c, frame):
    await c.on_push_frame(frame_event(frame))


async def drain(c):
    marker = c.output.queue_frame.await_args_list[-1].args[0]
    assert isinstance(marker, TTSStoppedFrame) and not marker.interruptible
    await deliver(c, marker)


def test_all_sets_match_the_contract_and_rendered_site():
    table = (Path(__file__).parents[2] / "contracts.md").read_text()
    sets = list(clips.DIRECTORY.glob("*/manifest.json"))
    assert sets
    for manifest in sets:
        audio = clips.load(manifest.parent.name)
        assert len(audio) == len(PHRASES) * 2
        for key, texts in PHRASES.items():
            assert f"| {texts['es']} | {texts['en']} |" in table
            for lang in ("es", "en"):
                clip = audio[key, lang]
                assert clip.text == phrase_text(key, lang)
                assert clip.seconds > 0.4
                assert len(clip.audio) % 960 == 0


def test_rejects_mismatched_set(tmp_path, monkeypatch):
    monkeypatch.setattr(clips, "DIRECTORY", tmp_path)
    (tmp_path / "wrong").mkdir()
    (tmp_path / "wrong" / "manifest.json").write_text(json.dumps({"voice_set": "other"}))
    with pytest.raises(ValueError, match="Wrong voice set"):
        clips.load("wrong")
    with pytest.raises(ValueError, match="No clips"):
        clips.load("missing")


async def test_progress_is_contextual_once_per_turn_and_never_consecutive(call):
    c = call
    assert c.choose_hold("Me duele la muela. ¿Hay cita?") != "hold_diary"
    assert c.choose_hold("I have a fever") != "hold_diary"
    phrases = []
    for text in ["¿Tiene cita el lunes?", "¿El martes?", "¿Y el miércoles?", "¿El jueves?"]:
        await deliver(c, VADUserStartedSpeakingFrame())
        await deliver(c, VADUserStoppedSpeakingFrame())
        await c.hold(text, c.turn)
        await drain(c)
        await c.hold(text, c.turn)
        assert not c.playing
        phrases.append(c.recent_holds[-1])
    assert phrases[0] == "hold_diary"
    assert len(set(phrases[:3])) == 3
    assert len([e for e in read_events(c.session) if e["kind"] == "phrase_played"]) == 4
    assert 0 < hold_delay("¿Qué horas hay?", 1.1) < hold_delay("¿Qué horas hay?", 0)
    assert hold_delay("Sí", 1.1) > hold_delay("¿Qué horas hay?", 1.1)


async def test_fast_brain_never_plays_a_hold_and_a_slow_one_keeps_running(call, monkeypatch):
    c = call
    brain = AsyncMock()
    reply = {"say": "Hola", "phrase": None}
    brain.ask.return_value = reply
    tool = common.ask_clinic_tool(c.session, brain)
    args = SimpleNamespace(
        arguments={"request": "¿Hay cita?", "language": "es"}, result_callback=AsyncMock()
    )
    await tool.handler(args)
    c.output.queue_frame.assert_not_awaited()
    monkeypatch.setattr(config, "HOLD_PHRASE_SECS", 0.001)
    gate = asyncio.Event()
    queued = asyncio.Event()

    async def lookup(*args):
        await gate.wait()
        return reply

    async def enqueue(frame):
        if isinstance(frame, TTSStoppedFrame):
            queued.set()

    c.output.queue_frame.side_effect = enqueue
    brain.ask.side_effect = lookup
    task = asyncio.create_task(tool.handler(args))
    await asyncio.wait_for(queued.wait(), 1)
    assert not task.done() and c.is_busy
    gate.set()
    await task
    await drain(c)
    assert not c.is_busy and args.result_callback.await_count == 2


async def test_new_speech_disarms_stale_wait_and_interrupts_only_optional_clips(call):
    c = call
    await deliver(c, VADUserStartedSpeakingFrame())
    await deliver(c, VADUserStoppedSpeakingFrame())
    await c.hold("cita", 0)
    assert not c.playing
    await c.hold("cita", 1)
    marker = c.output.queue_frame.await_args.args[0]
    await deliver(c, VADUserStartedSpeakingFrame())
    interruption = c.output.queue_frame.await_args.args[0]
    assert isinstance(interruption, InterruptionFrame)
    await deliver(c, interruption)
    await deliver(c, marker)
    assert read_events(c.session)[-2]["interrupted"] is True


@pytest.mark.parametrize("phrase", ["greeting", "emergency", "technical_close"])
async def test_protected_clip_survives_hola_and_flushes_a_context_note(call, phrase):
    c = call
    await c.play(phrase)
    audio = c.output.queue_frame.await_args_list[0].args[0]
    assert isinstance(audio, TTSAudioRawFrame) and not audio.interruptible
    await deliver(c, VADUserStartedSpeakingFrame())
    await deliver(c, InterruptionFrame())
    assert c.output.queue_frame.await_count == 2
    await drain(c)
    event = read_events(c.session)[-1]
    assert event["phrase"] == phrase and not event["interrupted"]
    assert event["text"] in c.context.add_message.call_args.args[0]["content"]


async def test_warn_once_drain_receipt_then_cap_close_even_when_interrupted(call, monkeypatch):
    c = call
    now = c.session.elapsed
    monkeypatch.setattr(config, "MAX_CALL_SECS", 300)
    now.return_value = 269
    await c.tick()
    assert not c.warned
    now.return_value = 270
    with c.busy("tool"):
        await c.tick()
        assert not c.warned
    await c.tick()
    assert c.warned
    await drain(c)
    await c.tick()
    assert not c.playing
    await deliver(c, BotStartedSpeakingFrame())
    now.return_value = 300
    ending = asyncio.create_task(c.tick())
    await asyncio.sleep(0)
    assert c.closing and not c.playing
    brain = AsyncMock()
    await common.ask_clinic_tool(c.session, brain).handler(
        SimpleNamespace(result_callback=AsyncMock())
    )
    brain.ask.assert_not_called()
    await deliver(c, BotStoppedSpeakingFrame())
    async with asyncio.timeout(1):
        while not c.playing:
            await asyncio.sleep(0.01)
    assert not c.ended
    await deliver(c, InterruptionFrame())
    await drain(c)
    await asyncio.wait_for(ending, 1)
    c.worker.cancel.assert_awaited_once()
    c.session.finish()
    c.session.finish()
    log = read_events(c.session)
    assert [r["phrase"] for r in log if r["kind"] == "phrase_played"] == [
        "cap_warning",
        "cap_close",
    ]
    assert next(e for e in log if e["kind"] == "phrase_played" and e["phrase"] == "cap_close")[
        "interrupted"
    ]
    for key in ["agent_hung_up", "call_cap_reached", "outcome"]:
        assert sum(r["kind"] == key for r in log) == 1


async def test_goodbye_requires_resolution_and_can_reopen(call):
    c = call
    goodbye = SimpleNamespace(content="Gracias. Hasta luego.", interrupted=False)
    c.agent_said(goodbye)
    assert c.goodbye_at is None
    c.session.record_no_action("info_only")
    c.agent_said(goodbye)
    assert c.goodbye_at == 4 + config.HANGUP_GRACE_SECS
    c.caller_said("Adiós.")
    assert c.goodbye_at
    c.caller_said("Espere, otra pregunta.")
    assert c.goodbye_at is None
    c.agent_said(goodbye)
    c.session.elapsed.return_value = c.goodbye_at
    await c.tick()
    assert c.ended


@pytest.mark.parametrize(
    "text,spoken",
    [
        ("¡Hola!", False),
        ("Hello", False),
        ("Hola, buenas tardes.", False),
        ("Hola, me duele.", True),
        ("Quiero cita", True),
    ],
)
async def test_live_reply_waits_for_disclosure_and_only_hello_is_suppressed(call, text, spoken):
    from app.voice.playout import ModelPlayout, OpeningDone

    gate = ModelPlayout(call)
    gate.push_frame = AsyncMock()
    direction = FrameDirection.DOWNSTREAM
    call.caller_said(text)
    frame = TTSAudioRawFrame(audio=bytes(960), sample_rate=24000, num_channels=1)
    await gate.process_frame(frame, direction)
    gate.push_frame.assert_not_awaited()
    await gate.process_frame(OpeningDone(), direction)
    assert bool(gate.push_frame.await_count) == spoken
    await deliver(call, VADUserStartedSpeakingFrame())
    await gate.process_frame(frame, direction)
    assert gate.push_frame.await_count == int(spoken) + 1


def test_realtime_silent_padding_does_not_build_a_second_queue(call):
    from pipecat.frames.frames import SpeechOutputAudioRawFrame

    from app.voice.playout import ModelPlayout

    def packet(audio):
        return SpeechOutputAudioRawFrame(audio=audio, sample_rate=24000, num_channels=1)

    gate = ModelPlayout(call)
    silence = packet(bytes(960))
    assert gate.padding(silence)
    assert not gate.padding(packet(b"\x00\x10" * 480))
    assert not gate.padding(silence)
    for _ in range(32):
        gate.padding(silence)
    assert gate.padding(silence)


async def test_more_speech_under_way_is_not_just_a_hello(call):
    from app.voice.playout import ModelPlayout, OpeningDone

    gate = ModelPlayout(call)
    gate.push_frame = AsyncMock()
    call.caller_said("Hola.")
    await deliver(call, VADUserStartedSpeakingFrame())
    await gate.process_frame(OpeningDone(), FrameDirection.DOWNSTREAM)
    frame = TTSAudioRawFrame(audio=bytes(960), sample_rate=24000, num_channels=1)
    await gate.process_frame(frame, FrameDirection.DOWNSTREAM)
    gate.push_frame.assert_awaited_once()


async def test_stuck_audio_cannot_keep_a_call_open_past_the_cap(call, monkeypatch):
    from app.voice import control

    monkeypatch.setattr(config, "BRAIN_TIMEOUT_SECS", 0)
    monkeypatch.setattr(control, "DRAIN_SPEECH_SECS", 0.1)
    # No stop event for the model's speech, and no end marker for an old clip.
    await deliver(call, BotStartedSpeakingFrame())
    await call.play("hold")
    (old,) = call.playing
    call.session.elapsed.return_value = config.MAX_CALL_SECS
    ending = asyncio.create_task(call.tick())
    await asyncio.sleep(0.25)
    assert old not in call.playing and len(call.playing) == 1 and not call.ended
    await drain(call)
    await asyncio.wait_for(ending, 1)
    call.worker.cancel.assert_awaited_once()
    assert call.ended


async def test_a_failed_recording_neither_stops_the_timer_nor_the_hangup(call, monkeypatch):
    call.output.queue_frame.side_effect = RuntimeError("no output")
    call.session.elapsed.return_value = config.MAX_CALL_SECS - 20
    watch = asyncio.create_task(call.watch())
    await asyncio.sleep(0.02)
    assert call.warned and not watch.done()
    assert not call.playing
    call.session.elapsed.return_value = config.MAX_CALL_SECS
    await asyncio.wait_for(watch, 2)
    call.worker.cancel.assert_awaited_once()


async def test_no_half_minute_warning_when_only_seconds_are_left(call):
    call.session.elapsed.return_value = config.MAX_CALL_SECS - 5
    await call.tick()
    assert not call.warned and not call.playing


async def test_after_the_hello_reply_ends_the_next_answer_is_heard(call):
    from pipecat.frames.frames import LLMFullResponseEndFrame

    from app.voice.playout import ModelPlayout, OpeningDone

    gate = ModelPlayout(call)
    gate.push_frame = AsyncMock()
    call.caller_said("Hola.")
    down = FrameDirection.DOWNSTREAM
    frame = TTSAudioRawFrame(audio=bytes(960), sample_rate=24000, num_channels=1)
    await gate.process_frame(OpeningDone(), down)
    await gate.process_frame(frame, down)
    await gate.process_frame(LLMFullResponseEndFrame(), down)
    gate.push_frame.assert_not_awaited()
    await gate.process_frame(frame, down)
    gate.push_frame.assert_awaited_once()


async def test_a_reply_counts_as_heard_only_when_its_sound_leaves(call):
    from app.voice.control import ReplyStarted
    from app.voice.playout import ModelPlayout

    gate = ModelPlayout(call)
    gate.opening = False
    gate.push_frame = AsyncMock()
    frame = TTSAudioRawFrame(audio=b"\x00\x10" * 480, sample_rate=24000, num_channels=1)

    async def speak():
        heard = Mock()
        call.on_reply = heard
        for _ in range(3):
            await gate.process_frame(frame, FrameDirection.DOWNSTREAM)
        queued = [c.args[0] for c in call.output.queue_frame.await_args_list]
        (marker,) = [f for f in queued if isinstance(f, ReplyStarted) and f.on_reply is heard]
        assert marker.interruptible and not heard.called
        return heard, marker

    # Behind a hold clip or not, speech first means it was never heard.
    await call.hold("cita", 0)
    heard, marker = await speak()
    await deliver(call, VADUserStartedSpeakingFrame())
    await deliver(call, marker)
    heard.assert_not_called()
    heard, marker = await speak()
    await deliver(call, marker)
    heard.assert_called_once()
    await deliver(call, VADUserStartedSpeakingFrame())
    heard.assert_called_once()


async def test_a_cancelled_clip_leaves_nothing_playing(call):
    call.output.queue_frame.side_effect = asyncio.CancelledError
    with pytest.raises(asyncio.CancelledError):
        await call.play("hold")
    assert not call.playing and not call.transcripts.agent


async def test_a_reply_held_by_the_greeting_is_marked_and_interruption_unmarks(call):
    from app.voice.control import ReplyStarted
    from app.voice.playout import ModelPlayout, OpeningDone

    gate = ModelPlayout(call)
    gate.push_frame = AsyncMock()
    call.on_reply = Mock()
    frame = TTSAudioRawFrame(audio=b"\x00\x10" * 480, sample_rate=24000, num_channels=1)
    await gate.process_frame(frame, FrameDirection.DOWNSTREAM)
    call.output.queue_frame.assert_not_awaited()
    await gate.process_frame(OpeningDone(), FrameDirection.DOWNSTREAM)
    assert isinstance(call.output.queue_frame.await_args.args[0], ReplyStarted)
    await deliver(call, InterruptionFrame())
    assert call.on_reply is None
