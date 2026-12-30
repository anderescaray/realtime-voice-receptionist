"""Keep a live provider's reply to an overlapping hello out of the disclosure."""

from dataclasses import dataclass

from pipecat.audio.utils import is_silence
from pipecat.frames.frames import (
    DataFrame,
    InterruptionFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    OutputAudioRawFrame,
    SpeechOutputAudioRawFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
    TTSTextFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from app.negatives import normalise_words
from app.voice.control import ReplyStarted

SPEECH = (
    OutputAudioRawFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
    TTSTextFrame,
    LLMTextFrame,
    LLMFullResponseStartFrame,
    LLMFullResponseEndFrame,
)
GREETINGS = {
    *("hola", "buenos", "buenas", "dias", "tardes", "noches"),
    *("hello", "hi", "hey", "good", "morning", "afternoon", "evening"),
}


@dataclass
class OpeningDone(DataFrame):
    """Serialise release with any incoming model frames."""


class ModelPlayout(FrameProcessor):
    def __init__(self, control):
        super().__init__()
        self.control = control
        control.playout = self
        self.opening = True
        self.words = []
        self.pending = []
        self.just_hello = False
        self.silent_seconds = 1.0
        self.marked = None

    def caller_said(self, text):
        if self.opening:
            self.words.extend(normalise_words(text))
        else:
            self.just_hello = False

    async def release(self):
        marker = OpeningDone()
        marker.interruptible = False
        await self.queue_frame(marker)

    def padding(self, frame):
        # OpenAI Live streams silence at wall-clock speed. Queueing it behind
        # a seven-second recording would delay every subsequent reply by 7 s.
        if not isinstance(frame, SpeechOutputAudioRawFrame):
            return False
        if not is_silence(frame.audio):
            self.silent_seconds = 0.0
            return False
        self.silent_seconds += len(frame.audio) / (frame.sample_rate * frame.num_channels * 2)
        # Keep natural pauses and enough tail for Pipecat's speech-stop detector.
        return self.silent_seconds > 0.6

    async def mark_reply(self, frame):
        on_reply = self.control.on_reply
        if on_reply and on_reply is not self.marked and isinstance(frame, OutputAudioRawFrame):
            self.marked = on_reply
            # Queued on the output itself, so the observer sees it leave there.
            await self.control.output.queue_frame(ReplyStarted(on_reply))

    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)
        if isinstance(frame, InterruptionFrame):
            self.pending.clear()
        if isinstance(frame, OpeningDone):
            self.opening = False
            # Speech still under way or untranscribed is not just a hello.
            heard = self.control.transcripts
            waiting = self.control.caller or heard.open_segments or heard.turn.fragments
            self.just_hello = bool(self.words) and GREETINGS.issuperset(self.words) and not waiting
            if self.just_hello:
                # Once the reply to the hello is over, the next one is a real answer.
                ended = any(isinstance(f, LLMFullResponseEndFrame) for f in self.pending)
                self.just_hello = not ended
            else:
                for queued in self.pending:
                    await self.mark_reply(queued)
                    if isinstance(queued, OutputAudioRawFrame) and not is_silence(queued.audio):
                        self.control.on_model_audio()
                    await self.push_frame(queued)
            self.pending.clear()
            return
        if direction == FrameDirection.DOWNSTREAM and isinstance(frame, SPEECH):
            if self.padding(frame) or self.just_hello or self.control.ending_audio:
                if isinstance(frame, LLMFullResponseEndFrame):
                    self.just_hello = False
                return
            if self.opening:
                self.pending.append(frame)
                return
            await self.mark_reply(frame)
            if isinstance(frame, OutputAudioRawFrame) and not is_silence(frame.audio):
                self.control.on_model_audio()
        await self.push_frame(frame, direction)
