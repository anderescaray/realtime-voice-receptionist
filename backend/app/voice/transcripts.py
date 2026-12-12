"""Shared final transcripts, local speech segments and hand-off timing."""

import asyncio
from dataclasses import dataclass, field

from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    FunctionCallsStartedFrame,
    TranscriptionFrame,
    TTSTextFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.observers.base_observer import BaseObserver, FramePushed
from pipecat.processors.frame_processor import FrameDirection

from app import config, redflags
from app.session import CallSession
from app.voice.echo import is_echo


@dataclass
class Turn:
    start: float | None = None
    end: float | None = None
    final: float | None = None
    pending: list[tuple[str, float]] = field(default_factory=list)
    timer: asyncio.TimerHandle | None = None

    @property
    def speech(self):
        if self.start is not None and self.end is not None:
            return [self.start, self.end]
        return None


class Transcripts(BaseObserver):
    def __init__(self, session: CallSession):
        super().__init__()
        self.session = session
        self.timers: list[asyncio.TimerHandle] = []
        self.turn = Turn()
        self.audio: list[tuple[float, float | None]] = []
        self.agent: list[tuple[float, str]] = []
        self.streaming: list[tuple[float, str]] = []

    async def on_push_frame(self, data: FramePushed):
        if not data.first_push:
            return
        frame = data.frame
        now = round(self.session.elapsed(), 3)
        # Speech-to-speech finals travel upstream, STT finals downstream.
        # Timing markers are broadcast both ways. Count just one copy.
        if isinstance(frame, TranscriptionFrame):
            if frame.text.strip():
                await self.caller(frame.text, frame.language, now)
        elif data.direction != FrameDirection.DOWNSTREAM:
            return
        elif isinstance(frame, VADUserStartedSpeakingFrame):
            self.flush_requests()
            self.turn = Turn(start=max(0, round(now - frame.start_secs, 3)))
        elif isinstance(frame, VADUserStoppedSpeakingFrame):
            self.stop(round(now - frame.stop_secs, 3), now)
        elif isinstance(frame, BotStartedSpeakingFrame):
            self.audio.append((now, None))
        elif isinstance(frame, BotStoppedSpeakingFrame) and self.audio:
            self.audio[-1] = (self.audio[-1][0], now)
        elif isinstance(frame, TTSTextFrame):
            # Compare against ongoing speech even before the assistant turn closes.
            prefix = "" if frame.includes_inter_frame_spaces else " "
            self.streaming.append((now, prefix + frame.text))
        elif isinstance(frame, FunctionCallsStartedFrame):
            for call in frame.function_calls:
                if call.function_name == "ask_clinic":
                    self.turn.pending.append((call.tool_call_id, now))
                    if self.turn.final is not None:
                        self.flush_requests()
                        if self.turn.start is None:
                            self.turn = Turn()

    def agent_said(self, message):
        self.streaming.clear()
        if message.content:
            self.agent.append((round(self.session.elapsed(), 3), message.content))
            self.session.log(
                "transcript", role="agent", text=message.content, interrupted=message.interrupted
            )

    def stop(self, end, now):
        turn = self.turn
        if turn.start is None or turn.end is not None:
            return
        turn.end = max(turn.start, end)
        if (
            turn.final is None
            and round(end - turn.start, 3) >= config.TRANSCRIPT_MISSING_MIN_SPEECH_SECS
        ):
            wait = max(0, end + config.TRANSCRIPT_MISSING_SECS - now)
            turn.timer = asyncio.get_running_loop().call_later(wait, self.missing, turn)
            self.timers.append(turn.timer)

    def missing(self, turn):
        if turn.final is None:
            self.session.log(
                "transcript_missing",
                speech=turn.speech,
                waited_secs=round(self.session.elapsed() - turn.end, 3),
            )

    async def caller(self, text, language, now):
        turn = self.turn
        turn.final = now
        if turn.timer:
            turn.timer.cancel()
        fields = {}
        if turn.speech:
            fields["speech"] = turn.speech
        if language in ("es", "en"):
            fields["language"] = language
            if self.session.voice == "cascade":
                self.session.set_language(language)
        live = "".join(chunk for t, chunk in self.streaming if now - t <= config.ECHO_WINDOW_SECS)
        if is_echo(text, turn.start, now, self.audio, [*self.agent, (now, live)]):
            fields["echo"] = True
        self.session.log("transcript", role="caller", text=text, **fields)
        if turn.pending:
            self.flush_requests()
            if turn.start is None:
                self.turn = Turn()
        if flags := redflags.match(text):
            await self.session.emergency(trigger="matcher", reason=flags[0], red_flags=flags)

    def flush_requests(self):
        for call_id, t in self.turn.pending:
            final = self.turn.final
            self.session.log(
                "ask_clinic_timing",
                id=call_id,
                ask_t=t,
                delay_secs=None if final is None else round(final - t, 3),
            )
        self.turn.pending.clear()

    def close(self):
        for timer in self.timers:
            timer.cancel()
        self.flush_requests()
