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


@dataclass(eq=False)
class Turn:
    start: float | None = None
    end: float | None = None
    final: float | None = None
    answered: bool = False
    words: str = ""
    delegated: bool = False
    pauses: float = 0
    pending: list[tuple[str, float]] = field(default_factory=list)
    timer: asyncio.TimerHandle | None = None
    fragments: list[str] = field(default_factory=list)
    last_fragment: float = 0
    settle: asyncio.Task | None = None

    @property
    def speech(self):
        if self.start is not None and self.end is not None:
            return [self.start, self.end]
        return None


class Transcripts(BaseObserver):
    def __init__(self, session: CallSession):
        super().__init__()
        self.session = session
        self.on_caller = None
        self.on_missing = None
        self.open_segments: list[Turn] = []
        self.tracker = redflags.RedFlagTracker()
        self._local: list[tuple[Turn, str]] = []
        self.asked: Turn | None = None
        self.turn = Turn()
        self.audio: list[tuple[float, float | None]] = []
        self.agent: list[tuple[float, str]] = []
        self.streaming: list[tuple[float, str]] = []

    async def on_push_frame(self, data: FramePushed):
        if not data.first_push:
            return
        frame = data.frame
        now = round(self.session.elapsed(), 3)
        # A short reply can reach the provider without tripping local VAD.
        # Never borrow speech or a final from before the last answer.
        if (
            self.turn.answered
            and self.turn.final is not None
            and isinstance(frame, (TranscriptionFrame, FunctionCallsStartedFrame))
        ):
            self.flush_requests(self.turn)
            self.turn = Turn()
        if isinstance(frame, TranscriptionFrame):
            if not frame.text.strip():
                return
            # OpenAI and cascade finals can lag behind a newer speech segment.
            # Gemini streams fragments of the current turn even when an earlier
            # VAD segment (for example a cough) never produced text.
            if self.session.voice != "gemini":
                turn = self.open_segments[0] if self.open_segments else self.turn
                await self.caller(turn, frame.text, frame.language, now)
            elif data.direction == FrameDirection.UPSTREAM:
                turn = self.turn
                turn.fragments.append(frame.text.strip())
                turn.last_fragment = now
                if turn.timer:
                    turn.timer.cancel()
                if turn.end is not None or turn.start is None:
                    await self.schedule_final(turn, now)
        elif data.direction != FrameDirection.DOWNSTREAM:
            return
        elif isinstance(frame, VADUserStartedSpeakingFrame):
            start = max(0, round(now - frame.start_secs, 3))
            if self.continues_sentence(start):
                self.turn.timer.cancel()
                self.turn.pauses += max(0, start - self.turn.end)
                self.turn.end = None
                return
            await self.emit_fragments(self.turn)
            self.flush_requests(self.turn)
            self.turn = Turn(start=start)
            self.open_segments.append(self.turn)
        elif isinstance(frame, VADUserStoppedSpeakingFrame):
            await self.stop(round(now - frame.stop_secs, 3), now)
        elif isinstance(frame, BotStartedSpeakingFrame):
            self.audio.append((now, None))
            self.turn.answered = True
            for turn, _ in self._local:
                turn.answered = True
        elif isinstance(frame, BotStoppedSpeakingFrame) and self.audio:
            self.audio[-1] = (self.audio[-1][0], now)
        elif isinstance(frame, TTSTextFrame):
            # Compare against ongoing speech even before the assistant turn closes.
            prefix = "" if frame.includes_inter_frame_spaces else " "
            self.streaming.append((now, prefix + frame.text))
        elif isinstance(frame, FunctionCallsStartedFrame):
            for call in frame.function_calls:
                if call.function_name == "ask_clinic":
                    self.turn.delegated = True
                    self.asked = self.turn
                    if self.turn.end is not None or self.turn.start is None:
                        await self.emit_fragments(self.turn)
                    self.turn.pending.append((call.tool_call_id, now))
                    if self.turn.final is not None:
                        self.flush_requests(self.turn)
                        if self.turn.start is None:
                            self.turn = Turn()
                elif self.session.voice == "gemini" and self.turn.fragments:
                    # Gemini direct-tools mode: flush any buffered caller fragments before
                    # confirm_pending runs, even if local Silero VAD has not closed the turn yet.
                    await self.emit_fragments(self.turn)

    def take_local_turns(self) -> tuple[list[str], str]:
        """Completed voice-only exchanges, then the caller's current reply.

        A pause can split one reply into several speech segments. Those the agent
        has not answered belong to the current reply, not to an earlier exchange.
        """
        local = [(turn, text) for turn, text in self._local if not turn.delegated]
        self._local.clear()
        prior = [text for turn, text in local if turn.answered]
        current = [text for turn, text in local if not turn.answered]
        if self.asked and self.asked.words:
            current.append(self.asked.words)
            # A second request without new speech must not replay an old yes.
            self.asked.words = ""
        return prior, " ".join(current)

    def continues_sentence(self, start: float) -> bool:
        # Gemini can deliver one final covering several Silero speech bursts.
        # Keep the original overlap anchor and restart the missing deadline at
        # the next silence. Short noises keep their own expiry.
        turn = self.turn
        return (
            self.session.voice == "gemini"
            and not turn.answered
            and not turn.pending
            and turn.final is None
            and not turn.fragments
            and turn in self.open_segments
            and turn.timer is not None
            and turn.end is not None
            and turn.end - turn.start >= config.TRANSCRIPT_MISSING_MIN_SPEECH_SECS
            and start - turn.end < config.TRANSCRIPT_MISSING_SECS
        )

    def agent_said(self, message):
        self.streaming.clear()
        if message.content:
            self.agent.append((round(self.session.elapsed(), 3), message.content))
            self.session.log(
                "transcript", role="agent", text=message.content, interrupted=message.interrupted
            )

    async def schedule_final(self, turn: Turn, now: float) -> None:
        """Wait only for the remaining quiet time after the last Gemini fragment."""
        if turn.settle:
            turn.settle.cancel()
        delay = turn.last_fragment + config.GEMINI_TRANSCRIPT_SETTLE_SECS - now
        if delay <= 0:
            await self.emit_fragments(turn)
        else:
            turn.settle = asyncio.create_task(self.settle_after(turn, delay))

    async def settle_after(self, turn: Turn, delay: float) -> None:
        await asyncio.sleep(delay)
        turn.settle = None
        await self.emit_fragments(turn)

    async def emit_fragments(self, turn: Turn) -> None:
        if turn.settle:
            turn.settle.cancel()
            turn.settle = None
        if turn.fragments:
            text = " ".join(turn.fragments)
            turn.fragments.clear()
            await self.caller(turn, text, None, round(self.session.elapsed(), 3))

    async def stop(self, end, now):
        turn = self.turn
        if turn.start is None or turn.end is not None:
            return
        turn.end = max(turn.start, end)
        if turn.fragments:
            await self.schedule_final(turn, now)
        elif turn.final is None:
            # Even a short segment must expire so it cannot claim a later turn.
            wait = max(0, end + config.TRANSCRIPT_MISSING_SECS - now)
            turn.timer = asyncio.get_running_loop().call_later(wait, self.missing, turn)

    def missing(self, turn):
        if turn not in self.open_segments:
            return
        if turn.timer:
            turn.timer.cancel()
        self.open_segments.remove(turn)
        if (
            round(turn.end - turn.start - turn.pauses, 3)
            >= config.TRANSCRIPT_MISSING_MIN_SPEECH_SECS
        ):
            self.session.log(
                "transcript_missing",
                speech=turn.speech,
                waited_secs=round(self.session.elapsed() - turn.end, 3),
            )
            if self.on_missing and not turn.answered:
                self.on_missing(turn.end)

    async def caller(self, turn, text, language, now):
        if turn in self.open_segments:
            self.open_segments.remove(turn)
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
        if not fields.get("echo"):
            turn.words = text
            if self.on_caller:
                self.on_caller(text)
        if (
            (
                self.session.voice == "grok"
                or (self.session.voice == "gemini" and config.GEMINI_MODE == "brain")
            )
            and not fields.get("echo")
            and not turn.delegated
        ):
            self._local.append((turn, text))
        if turn.pending:
            self.flush_requests(turn)
            if turn.start is None:
                self.turn = Turn()
        if flags := self.tracker.feed(text):
            await self.session.emergency(trigger="matcher", reason=flags[0], red_flags=flags)

    def flush_requests(self, turn):
        for call_id, t in turn.pending:
            final = turn.final
            self.session.log(
                "ask_clinic_timing",
                id=call_id,
                ask_t=t,
                delay_secs=None if final is None else round(final - t, 3),
            )
        turn.pending.clear()

    async def close(self):
        for turn in self.open_segments.copy():
            if turn.timer:
                turn.timer.cancel()
            await self.emit_fragments(turn)
        self.open_segments.clear()
        await self.emit_fragments(self.turn)
        self.flush_requests(self.turn)
