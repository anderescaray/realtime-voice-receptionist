"""One output queue for recorded and model speech, with call-local timers."""

import asyncio
import re
import time
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass

from loguru import logger
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    DataFrame,
    InterruptionFrame,
    LLMRunFrame,
    TranscriptionFrame,
    TTSAudioRawFrame,
    TTSStoppedFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.observers.base_observer import BaseObserver, FramePushed
from pipecat.processors.frame_processor import FrameDirection

from app import config
from app.voice import clips
from app.voice.hygiene import (
    Action,
    CallHygiene,
    EndCall,
    LogEvent,
    Nudge,
    PlayPhrase,
)
from app.voice.transcripts import Transcripts

DIARY = re.compile(
    r"\b(huecos?|citas?|agenda|disponibilidad|mañana|tarde|horas?|lunes|martes|miércoles|"
    r"jueves|viernes|appointment|available|availability|slot|reschedule|afternoon|morning)\b",
    re.I,
)
SYMPTOMS = re.compile(
    r"\b(duele|dolor|hinchazón|sangrado|fiebre|respirar|pain|hurts|fever|bleeding|swelling)\b", re.I
)
LOOKUP = re.compile(
    r"\b(nací|nacimiento|teléfono|apellido|cambiar|cancelar|born|phone|surname|cancel)\b|\d{4}",
    re.I,
)
GOODBYE = re.compile(
    r"\b(adiós|adios|hasta (luego|pronto)|buen día|que le vaya bien|bye|goodbye|"
    r"have a (nice|good) day|take care)\b[\s!.…]*$",
    re.I,
)

DRAIN_SPEECH_SECS = 15
# Lets the WebRTC receiver play what is left in its jitter buffer.
JITTER_TAIL_SECS = 0.3
# Below this, "half a minute left" would be wrong. The closing line is enough.
WARNING_MIN_SECS = 12


def longest_close(voice: str) -> float:
    """The most time `CallControl.end` can take, whichever closing line it plays.

    The server's backstop waits this long after the cap, so keep it in step with `end`.
    """
    if voice == "none":
        return 0  # the stub neither speaks nor closes calls
    recorded = clips.load(clips.active_set(voice)).items()
    closing_line = max(clip.seconds for (phrase, _), clip in recorded if phrase.endswith("_close"))
    drain = config.BRAIN_TIMEOUT_SECS + DRAIN_SPEECH_SECS
    return drain + closing_line + DRAIN_SPEECH_SECS + JITTER_TAIL_SECS


def hold_delay(request: str, silence: float) -> float:
    # Wait for evidence the lookup isn't a quick answer. Include the time
    # already spent endpointing and making the tool call in the caller's wait.
    lookup = LOOKUP.search(request) or (DIARY.search(request) and not SYMPTOMS.search(request))
    minimum = 0.65 if lookup else 1.23
    return min(config.HOLD_PHRASE_SECS, max(minimum, 1.50 - silence))


@dataclass
class ReplyStarted(DataFrame):
    """Travels in the audio queue just ahead of a hand-off's reply, so it comes out
    when the caller starts to hear it and is dropped with it on barge-in."""

    on_reply: Callable[[], None]


@dataclass
class Playback:
    phrase: str
    language: str
    clip: clips.Clip
    started: float
    interrupted: bool = False


class CallControl(BaseObserver):
    def __init__(self):
        super().__init__()
        self._active: list[str] = []
        self.transcripts: Transcripts | None = None
        self.session = None
        self.output = None
        self.context = None
        self.worker = None
        self.playout = None
        self.ending_audio = False
        self.playing: dict[int, Playback] = {}
        self.recent_holds = []
        self.turn = 0
        self.held_turn = -1
        self.caller = self.bot = self.closing = self.ended = False
        self.silence_since = None
        self.expect_reply_until = 0.0
        self.goodbye_at = None
        self.warned = False
        self.cascade_wait = None
        self.hygiene = CallHygiene(supports_nudge=False)
        self.on_reply = None  # called once the last hand-off's reply is heard

    @property
    def supports_nudge(self) -> bool:
        return self.hygiene.supports_nudge

    @supports_nudge.setter
    def supports_nudge(self, value: bool) -> None:
        self.hygiene.supports_nudge = bool(value)

    def bind(self, session, output, context, worker, transcripts):
        self.session, self.output, self.context = session, output, context
        self.worker, self.transcripts = worker, transcripts
        self.voice_set = clips.active_set(session.voice)
        self.hygiene = CallHygiene(supports_nudge=session.voice == "cascade")

    def _emit_logs(self, actions: list[Action]) -> None:
        if self.session is None:
            return
        for action in actions:
            if isinstance(action, LogEvent):
                self.session.log(action.kind, **action.fields)

    async def _run_actions(self, actions: list[Action]) -> None:
        for action in actions:
            if isinstance(action, LogEvent):
                if self.session is not None:
                    self.session.log(action.kind, **action.fields)
            elif isinstance(action, PlayPhrase):
                await self.play(action.phrase_id)
            elif isinstance(action, Nudge):
                await self.nudge()
            elif isinstance(action, EndCall):
                await self.end(action.phrase_id, immediate=action.immediate)

    @property
    def is_busy(self) -> bool:
        return bool(self._active)

    @contextmanager
    def busy(self, reason: str):
        self._active.append(reason)
        if self.session is not None:
            self.hygiene.on_busy_started(self.session.elapsed())
        try:
            yield
        finally:
            self._active.remove(reason)
            if self.session is not None:
                self.hygiene.on_busy_ended(
                    self.session.elapsed(), goodbye_pending=self.goodbye_at is not None
                )

    def choose_hold(self, request: str) -> str:
        # Keep the diary line for schedule enquiries. Rotate even if two
        # successive searches both qualify.
        choices = ["hold_short", "hold_check", "hold"]
        if DIARY.search(request) and not SYMPTOMS.search(request):
            choices.insert(0, "hold_diary")
        return next(key for key in choices if key not in self.recent_holds)

    def delay(self, request: str) -> float:
        if self.session is None or self.silence_since is None:
            return config.HOLD_PHRASE_SECS
        return hold_delay(request, self.session.elapsed() - self.silence_since)

    async def hold(self, request, turn):
        if (
            self.session is None
            or turn != self.turn
            or self.held_turn == turn
            or self.caller
            or self.bot
            or self.playing
            or self.closing
        ):
            return
        self.held_turn = turn
        phrase = self.choose_hold(request)
        self.recent_holds = [*self.recent_holds[-1:], phrase]
        await self.play(phrase)

    async def cascade_hold(self, request, turn):
        if self.playout and self.playout.opening:
            return
        await asyncio.sleep(max(0.1, self.delay(request) + 0.45))
        await self.hold(request, turn)

    async def play(self, phrase_id: str) -> None:
        if self.session is None:
            raise RuntimeError("Audio output is not connected")
        language = self.session.language
        clip = clips.load(self.voice_set)[phrase_id, language]
        audio = TTSAudioRawFrame(audio=clip.audio, sample_rate=24000, num_channels=1)
        audio.interruptible = phrase_id not in clips.PROTECTED
        # Pipecat splits this into paced chunks, keeping interruptibility.
        # The trailing marker survives a queue reset even if all audio is dropped.
        marker = TTSStoppedFrame()
        marker.interruptible = False
        now = self.session.elapsed()
        self.playing[marker.id] = Playback(phrase_id, language, clip, now)
        try:
            await self.output.queue_frame(audio)
            await self.output.queue_frame(marker)
        except BaseException:
            self.playing.pop(marker.id, None)
            raise
        self._emit_logs(
            self.hygiene.on_agent_audio_started(now, is_phrase=True, phrase_id=phrase_id)
        )
        self.transcripts.agent.append((now, clip.text))

    def played(self, playback):
        now = self.session.elapsed()
        seconds = playback.clip.seconds
        if playback.interrupted:
            seconds = min(seconds, max(0, now - playback.started))
        fields = dict(
            phrase=playback.phrase, language=playback.language, interrupted=playback.interrupted
        )
        self.session.log(
            "phrase_played", voice_set=self.voice_set, secs=round(seconds, 3), **fields
        )
        self.session.log("transcript", role="agent", text=playback.clip.text, **fields)
        state = "Interrupted recording" if playback.interrupted else "Already played"
        self.context.add_message(
            {"role": "system", "content": f"{state}. Do not repeat. {playback.clip.text}"}
        )

    def agent_said(self, message):
        if (
            message.content
            and not message.interrupted
            and GOODBYE.search(message.content)
            and self.session.can_say_goodbye()
        ):
            self.goodbye_at = self.session.elapsed() + config.HANGUP_GRACE_SECS
            self.hygiene.idle_deadline = None

    def caller_said(self, text: str, *, echo: bool = False):
        if echo:
            return
        if self.playout:
            self.playout.caller_said(text)
        if not GOODBYE.search(text):
            self.goodbye_at = None
        if self.session is not None:
            self._emit_logs(self.hygiene.on_caller_transcript(self.session.elapsed(), echo=False))

    def transcript_missing(self, speech_end: float) -> None:
        if self.session is not None:
            self._emit_logs(
                self.hygiene.on_transcript_missing(self.session.elapsed(), speech_end=speech_end)
            )

    def on_model_audio(self) -> None:
        if self.session is not None and not self.closing:
            self._emit_logs(self.hygiene.on_model_audio_produced(self.session.elapsed()))

    async def on_push_frame(self, data: FramePushed):
        if not data.first_push:
            return
        frame = data.frame
        if isinstance(frame, TTSStoppedFrame) and frame.id in self.playing:
            playback = self.playing.pop(frame.id)
            self.played(playback)
            if playback.phrase == "greeting" and self.playout:
                await self.playout.release()
            if not self.playing and not self.bot:
                self.hygiene.on_agent_audio_ended(
                    self.session.elapsed(), goodbye_pending=self.goodbye_at is not None
                )
        elif isinstance(frame, ReplyStarted):
            if self.on_reply is frame.on_reply:
                self.on_reply()
                self.on_reply = None
                self.expect_reply_until = 0
        elif isinstance(frame, BotStartedSpeakingFrame):
            self.bot = True
            if not self.playing:
                self.expect_reply_until = 0
                self._emit_logs(
                    self.hygiene.on_agent_audio_started(self.session.elapsed(), is_phrase=False)
                )
            if self.cascade_wait:
                self.cascade_wait.cancel()
        elif isinstance(frame, BotStoppedSpeakingFrame):
            self.bot = False
            if not self.playing:
                self.hygiene.on_agent_audio_ended(
                    self.session.elapsed(), goodbye_pending=self.goodbye_at is not None
                )
        elif data.direction != FrameDirection.DOWNSTREAM:
            return
        elif isinstance(frame, VADUserStartedSpeakingFrame):
            self.caller = True
            if self.playout:
                self.playout.just_hello = False
            self.turn += 1
            self.on_reply = None
            self.silence_since = None
            self.expect_reply_until = 0
            now = self.session.elapsed()
            onset = max(0.0, round(now - frame.start_secs, 3))
            self.hygiene.on_caller_speech_started(now, speech_start=onset)
            if any(p.phrase not in clips.PROTECTED for p in self.playing.values()):
                await self.output.queue_frame(InterruptionFrame())
        elif isinstance(frame, VADUserStoppedSpeakingFrame):
            self.caller = False
            self.silence_since = self.session.elapsed() - frame.stop_secs
            if not self.closing:
                self.expect_reply_until = self.silence_since + 2.5
        elif isinstance(frame, InterruptionFrame):
            self.on_reply = None
            for p in self.playing.values():
                if p.phrase not in clips.PROTECTED:
                    p.interrupted = True
        elif isinstance(frame, TranscriptionFrame) and self.session.voice == "cascade":
            if self.cascade_wait:
                self.cascade_wait.cancel()
            self.cascade_wait = asyncio.create_task(self.cascade_hold(frame.text, self.turn))

    def expecting_reply(self):
        if self.session and not self.ended:
            self.expect_reply_until = self.session.elapsed() + 3.0

    @property
    def draining(self):
        return bool(
            self.playing
            or self.bot
            or self.is_busy
            or self.session.brain_tasks
            or self.session.elapsed() < self.expect_reply_until
        )

    async def end(self, phrase_id: str | None, *, immediate: bool = False) -> None:
        if self.closing:
            return
        self.closing = True
        self.hygiene.mark_closing()
        try:
            if immediate:
                # Provider failure or unresponsive voice: let any in-flight save finish,
                # then play `technical_close` without waiting on a silent model.
                if self.session is not None and self.session.brain_tasks:
                    await self.settle(
                        lambda: bool(self.session.brain_tasks), config.BRAIN_TIMEOUT_SECS
                    )
            else:
                # One full brain request plus its spoken reply. A stuck audio event or a
                # model that never stops talking must not keep a paid call open.
                await self.settle(
                    lambda: self.draining, config.BRAIN_TIMEOUT_SECS + DRAIN_SPEECH_SECS
                )
            self.playing.clear()  # only entries whose end marker never came
            self.ending_audio = True
            if phrase_id and self.output is not None:
                await self.play(phrase_id)
                queued = sum(p.clip.seconds for p in self.playing.values())
                await self.settle(lambda: self.playing, queued + DRAIN_SPEECH_SECS)
            await asyncio.sleep(JITTER_TAIL_SECS)
        except Exception:
            logger.exception("closing audio failed")
        self.ended = True
        if self.session is not None:
            self.session.log("agent_hung_up", phrase=phrase_id)
        if self.worker is not None:
            await self.worker.cancel()

    async def settle(self, busy, limit):
        deadline = time.monotonic() + limit
        while busy():
            if time.monotonic() >= deadline:
                logger.warning(f"call {self.session.call_id}: audio still open after {limit:.0f}s")
                return
            await asyncio.sleep(0.05)

    async def tick(self):
        now = self.session.elapsed()
        remaining = config.MAX_CALL_SECS - now
        if self.closing:
            return
        if remaining <= 0:
            self.session.log("call_cap_reached", secs=config.MAX_CALL_SECS)
            await self.end("cap_close")
            return
        if not self.draining and not self.caller:
            if self.goodbye_at is not None:
                if now >= self.goodbye_at:
                    await self.end(None)
                    return
            elif (
                WARNING_MIN_SECS < remaining <= 30
                and not self.warned
                and self.hygiene.guard_state == "idle"
            ):
                self.warned = True
                await self.play("cap_warning")
                return
        actions = self.hygiene.tick(now, goodbye_pending=self.goodbye_at is not None)
        if actions:
            await self._run_actions(actions)

    async def watch(self):
        while not self.closing:
            try:
                await self.tick()
            except Exception:
                # The call cap depends on this loop.
                logger.exception("call timer failed")
            await asyncio.sleep(0.05)

    async def nudge(self) -> None:
        if self.supports_nudge and self.worker is not None:
            await self.worker.queue_frame(LLMRunFrame())

    async def close(self):
        if self.cascade_wait:
            self.cascade_wait.cancel()
            await asyncio.gather(self.cascade_wait, return_exceptions=True)
