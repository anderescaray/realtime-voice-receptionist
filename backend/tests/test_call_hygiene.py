"""Call hygiene tests: silence guard, dead air, busy timeout and provider errors (VO-03)."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from pipecat.frames.frames import (
    ErrorCategory,
    ErrorFrame,
    InterruptionFrame,
    LLMRunFrame,
    TTSAudioRawFrame,
    TTSStoppedFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMContextAggregatorPair
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.transports.base_input import BaseInputTransport
from pipecat.transports.base_output import BaseOutputTransport
from pipecat.transports.base_transport import TransportParams

from app import config, tools
from app.brain import Brain
from app.voice import clips, common, control
from app.voice.control import CallControl
from app.voice.hygiene import (
    CallHygiene,
    EndCall,
    HygieneSettings,
    LogEvent,
    Nudge,
    PlayPhrase,
)
from app.voice.transcripts import Transcripts
from tests.session_fixtures import make_session, read_events


def frame_event(frame, direction=FrameDirection.DOWNSTREAM):
    return SimpleNamespace(frame=frame, first_push=True, direction=direction)


# --- Pure state-machine unit tests (no audio, no sleeps) --------------------


def test_response_guard_arms_disarms_and_ignores_be_quiet():
    h = CallHygiene(supports_nudge=True, settings=HygieneSettings(response_timeout_secs=5.0))
    # Caller tells the agent to be quiet: guard still arms (§7.2).
    assert h.on_caller_transcript(10.0) == []
    assert h.guard_state == "armed" and h.guard_deadline == 15.0
    assert h.tick(14.9) == []

    # Model audio starts before deadline -> disarms cleanly.
    assert h.on_agent_audio_started(14.95, is_phrase=False) == []
    assert h.guard_state == "idle"
    assert h.tick(25.0) == []


def test_response_guard_recovers_and_resets_consecutive_but_not_total():
    h = CallHygiene(
        supports_nudge=True,
        settings=HygieneSettings(response_timeout_secs=5.0, guard_max_per_call=4),
    )

    # Turn 1: fires once, fails once, retries once, then recovers -> 2 total firings, 0 consecutive.
    h.on_caller_transcript(0.0)
    actions = h.tick(5.0)
    assert actions == [
        LogEvent("silence_guard_fired", {"turn": 1, "waited_secs": 5.0, "attempt": 1}),
        PlayPhrase("recover"),
        Nudge(),
    ]
    # The recover clip itself must NOT count as model recovery.
    assert h.on_agent_audio_started(5.1, is_phrase=True, phrase_id="recover") == []
    assert h.on_agent_audio_ended(6.0) == []
    assert h.guard_state == "recovering" and h.idle_deadline is None

    # First failed recovery -> retry once.
    actions = h.tick(10.0)
    assert actions == [
        LogEvent("silence_guard_fired", {"turn": 1, "waited_secs": 5.0, "attempt": 2}),
        PlayPhrase("recover"),
        Nudge(),
    ]
    assert h.consecutive_failures == 1 and h.guard_firings == 2

    # Model audio starts -> recovery succeeds, resets consecutive_failures only.
    assert h.on_agent_audio_started(11.25, is_phrase=False) == [
        LogEvent("silence_guard_recovered", {"turn": 1, "extra_secs": 1.25})
    ]
    assert h.consecutive_failures == 0 and h.guard_firings == 2
    h.on_agent_audio_ended(13.0)

    # Turn 2: fires (#3) and recovers.
    h.on_caller_transcript(14.0)
    assert h.tick(19.0)[0] == LogEvent(
        "silence_guard_fired", {"turn": 2, "waited_secs": 5.0, "attempt": 1}
    )
    assert h.on_agent_audio_started(20.0, is_phrase=False) == [
        LogEvent("silence_guard_recovered", {"turn": 2, "extra_secs": 1.0})
    ]
    assert h.consecutive_failures == 0 and h.guard_firings == 3
    h.on_agent_audio_ended(21.0)

    # Turn 3: 4th firing reaches GUARD_MAX_PER_CALL -> voice_unresponsive + technical_close.
    h.on_caller_transcript(22.0)
    assert h.tick(27.0) == [
        LogEvent("silence_guard_fired", {"turn": 3, "waited_secs": 5.0, "attempt": 1}),
        LogEvent("voice_unresponsive", {"guard_firings": 4}),
        EndCall("technical_close", immediate=True),
    ]
    assert h.closing


def test_response_guard_second_failed_recovery_ends_call():
    h = CallHygiene(supports_nudge=True, settings=HygieneSettings(response_timeout_secs=5.0))
    h.on_caller_transcript(1.0)
    assert len(h.tick(6.0)) == 3  # fired, recover, nudge
    assert len(h.tick(11.0)) == 3  # first failed recovery -> retry once
    assert h.tick(16.0) == [
        LogEvent("voice_unresponsive", {"guard_firings": 2}),
        EndCall("technical_close", immediate=True),
    ]
    assert h.closing


def test_response_guard_without_nudge_counts_each_firing_as_failed_recovery():
    h = CallHygiene(supports_nudge=False, settings=HygieneSettings(response_timeout_secs=5.0))
    h.on_caller_transcript(0.0)
    # First firing: plays recover without Nudge, counts as failed recovery #1.
    assert h.tick(5.0) == [
        LogEvent("silence_guard_fired", {"turn": 1, "waited_secs": 5.0, "attempt": 1}),
        PlayPhrase("recover"),
    ]
    assert h.consecutive_failures == 1
    # Still silent 5 s later: second firing in a row -> unresponsive + technical_close.
    assert h.tick(10.0) == [
        LogEvent("silence_guard_fired", {"turn": 1, "waited_secs": 5.0, "attempt": 2}),
        LogEvent("voice_unresponsive", {"guard_firings": 2}),
        EndCall("technical_close", immediate=True),
    ]


def test_response_guard_without_nudge_two_consecutive_turns_end_call():
    h = CallHygiene(supports_nudge=False, settings=HygieneSettings(response_timeout_secs=5.0))
    h.on_caller_transcript(0.0)
    assert h.tick(5.0) == [
        LogEvent("silence_guard_fired", {"turn": 1, "waited_secs": 5.0, "attempt": 1}),
        PlayPhrase("recover"),
    ]
    # Caller speaks again before model answers: turn 1 skipped, turn 2 arms.
    assert h.on_caller_transcript(7.0) == [LogEvent("turn_skipped", {"turn": 1})]
    # Turn 2 also times out -> second failure in a row ends call.
    assert h.tick(12.0) == [
        LogEvent("silence_guard_fired", {"turn": 2, "waited_secs": 5.0, "attempt": 1}),
        LogEvent("voice_unresponsive", {"guard_firings": 2}),
        EndCall("technical_close", immediate=True),
    ]


def test_busy_holds_guard_and_rearms_with_fresh_deadline():
    h = CallHygiene(supports_nudge=True, settings=HygieneSettings(response_timeout_secs=5.0))
    h.on_caller_transcript(0.0)
    h.on_busy_started(2.0)
    # Never fires while busy, even long past original deadline.
    assert h.tick(20.0) == []
    h.on_busy_ended(20.0)
    # Fresh 5 s deadline from busy exit (25.0).
    assert h.tick(24.9) == []
    assert h.tick(25.0)[0] == LogEvent(
        "silence_guard_fired", {"turn": 1, "waited_secs": 5.0, "attempt": 1}
    )


def test_echo_and_possible_echo_arm_disarm_and_reset_nothing():
    h = CallHygiene(
        supports_nudge=True,
        settings=HygieneSettings(
            response_timeout_secs=5.0, idle_prompt_secs=10.0, echo_tail_secs=0.5
        ),
    )
    h.on_agent_audio_started(0.0, is_phrase=False)
    h.on_agent_audio_ended(4.0)
    # Dead-air deadline is 14.0.
    assert h.idle_deadline == 14.0

    # Caller speech starting within ECHO_TAIL_SECS (4.3 < 4.5) could be echo: resets nothing.
    assert h.on_caller_speech_started(4.4, speech_start=4.3) == []
    # Echo transcript arrives: arms nothing, resets nothing.
    assert h.on_caller_transcript(5.0, echo=True) == []
    assert h.guard_state == "idle"
    assert h.idle_deadline == 14.0

    # Dead air fires on schedule at 14.0.
    assert h.tick(14.0) == [
        LogEvent("dead_air_prompt", {"count": 1}),
        PlayPhrase("still_there"),
    ]


def test_transcript_missing_arms_only_silence_guard_and_keeps_idle_count():
    h = CallHygiene(
        supports_nudge=True,
        settings=HygieneSettings(response_timeout_secs=5.0, idle_prompt_secs=10.0),
    )
    h.on_agent_audio_started(0.0, is_phrase=False)
    h.on_agent_audio_ended(2.0)
    # First dead-air prompt fires at 12.0.
    assert h.tick(12.0) == [
        LogEvent("dead_air_prompt", {"count": 1}),
        PlayPhrase("still_there"),
    ]
    h.on_agent_audio_started(12.0, is_phrase=True, phrase_id="still_there")
    h.on_agent_audio_ended(13.0)
    assert h.idle_prompts == 1

    # Unintelligible speech ended at 15.0 -> transcript_missing logged at 17.0.
    # Deadline is 15.0 + 5.0 = 20.0, and idle_prompts MUST remain 1 (§5.11).
    assert h.on_transcript_missing(17.0, speech_end=15.0) == []
    assert h.idle_prompts == 1
    assert h.guard_state == "armed" and h.guard_deadline == 20.0
    assert h.tick(19.9) == []
    assert h.tick(20.0)[0] == LogEvent(
        "silence_guard_fired", {"turn": 1, "waited_secs": 5.0, "attempt": 1}
    )


def test_dead_air_prompts_reset_only_on_non_echo_transcript_not_loudness():
    h = CallHygiene(
        supports_nudge=True,
        settings=HygieneSettings(idle_prompt_secs=10.0, idle_prompt_max=2),
    )
    h.on_agent_audio_started(0.0, is_phrase=True, phrase_id="greeting")
    h.on_agent_audio_ended(4.0)

    # Line noise / VAD speech onset without a transcript does NOT reset dead air.
    h.on_caller_speech_started(9.0, speech_start=8.9)
    assert h.tick(14.0) == [
        LogEvent("dead_air_prompt", {"count": 1}),
        PlayPhrase("still_there"),
    ]
    h.on_agent_audio_started(14.0, is_phrase=True, phrase_id="still_there")
    h.on_agent_audio_ended(15.0)

    # Second prompt at 25.0.
    assert h.tick(25.0) == [
        LogEvent("dead_air_prompt", {"count": 2}),
        PlayPhrase("still_there"),
    ]
    h.on_agent_audio_started(25.0, is_phrase=True, phrase_id="still_there")
    h.on_agent_audio_ended(26.0)

    # Busy holds dead air past 36.0, then resumes with fresh 10 s after busy ends.
    h.on_busy_started(30.0)
    assert h.tick(50.0) == []
    h.on_busy_ended(50.0)
    assert h.tick(59.9) == []

    # After the last prompt and another IDLE_PROMPT_SECS -> idle_close.
    assert h.tick(60.0) == [EndCall("idle_close", immediate=False)]


def test_dead_air_resets_on_non_echo_caller_transcript():
    h = CallHygiene(
        supports_nudge=True,
        settings=HygieneSettings(idle_prompt_secs=10.0, idle_prompt_max=2),
    )
    h.on_agent_audio_started(0.0, is_phrase=False)
    h.on_agent_audio_ended(2.0)
    assert h.tick(12.0)[0] == LogEvent("dead_air_prompt", {"count": 1})
    h.on_agent_audio_started(12.0, is_phrase=True, phrase_id="still_there")
    h.on_agent_audio_ended(13.0)
    assert h.idle_prompts == 1

    # Non-echo caller transcript resets count to 0.
    h.on_caller_transcript(15.0, echo=False)
    assert h.idle_prompts == 0
    h.on_agent_audio_started(16.0, is_phrase=False)
    h.on_agent_audio_ended(18.0)
    assert h.tick(28.0) == [
        LogEvent("dead_air_prompt", {"count": 1}),
        PlayPhrase("still_there"),
    ]


# --- CallControl + Transcripts + common.py integration tests ----------------


@pytest.fixture
def control_env(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CLIPS_VOICE_SET", "kokoro-ef_dora")
    monkeypatch.setattr(config, "RESPONSE_TIMEOUT_SECS", 5.0)
    monkeypatch.setattr(config, "GUARD_MAX_PER_CALL", 4)
    monkeypatch.setattr(config, "IDLE_PROMPT_SECS", 10.0)
    monkeypatch.setattr(config, "IDLE_PROMPT_MAX", 2)
    monkeypatch.setattr(control, "JITTER_TAIL_SECS", 0.0)
    monkeypatch.setattr(control, "DRAIN_SPEECH_SECS", 0.05)

    def build(voice: str = "cascade", language: str = "es"):
        c = CallControl()
        s = make_session(tmp_path, voice=voice, language=language, control=c)
        clock = Mock(return_value=0.0)
        monkeypatch.setattr(s, "elapsed", clock)
        transcripts = Transcripts(s)
        transcripts.on_caller = c.caller_said
        transcripts.on_missing = c.transcript_missing
        output = AsyncMock()
        worker = AsyncMock()
        c.bind(s, output, Mock(), worker, transcripts)
        return c, s, clock, transcripts

    return build


async def drain_clip(c: CallControl):
    marker = c.output.queue_frame.await_args_list[-1].args[0]
    assert isinstance(marker, TTSStoppedFrame)
    await c.on_push_frame(frame_event(marker))


async def test_control_silence_guard_recovery_and_unresponsive_outcome(control_env):
    c, s, clock, _ = control_env(voice="cascade")
    clock.return_value = 1.0
    c.caller_said("Cállate")  # §7.2: "be quiet" cannot disable the guard.

    # Guard fires at t=6.0 -> plays recover + nudges cascade with LLMRunFrame.
    clock.return_value = 6.0
    await c.tick()
    assert c.worker.queue_frame.await_count == 1
    assert isinstance(c.worker.queue_frame.await_args.args[0], LLMRunFrame)
    await drain_clip(c)

    # First failed recovery at t=11.0 -> retries once.
    clock.return_value = 11.0
    await c.tick()
    assert c.worker.queue_frame.await_count == 2
    await drain_clip(c)

    # Second failed recovery at t=16.0 -> voice_unresponsive + technical_close.
    clock.return_value = 16.0
    ending = asyncio.create_task(c.tick())
    async with asyncio.timeout(1):
        while not c.playing:
            await asyncio.sleep(0.01)
    await drain_clip(c)
    await asyncio.wait_for(ending, 1)

    s.finish()
    events = read_events(s)
    kinds = [e["kind"] for e in events]
    assert kinds.count("silence_guard_fired") == 2
    assert "voice_unresponsive" in kinds
    assert any(e["kind"] == "phrase_played" and e["phrase"] == "technical_close" for e in events)
    outcome = next(e for e in events if e["kind"] == "outcome")
    assert outcome["result"] == "no_action"
    assert outcome["no_action_reason"] == "technical_failure"
    assert "voice_unresponsive" in outcome["flags"]


@pytest.mark.parametrize("language", ["es", "en"])
async def test_control_dead_air_bilingual_ends_with_idle_close(control_env, language):
    c, s, clock, _ = control_env(voice="cascade", language=language)
    clock.return_value = 0.5
    await c.play("greeting")
    await drain_clip(c)

    # Prompt 1 at 10.5.
    clock.return_value = 10.5
    await c.tick()
    await drain_clip(c)

    # Prompt 2 at 20.5.
    clock.return_value = 20.5
    await c.tick()
    await drain_clip(c)

    # Idle close at 30.5.
    clock.return_value = 30.5
    ending = asyncio.create_task(c.tick())
    async with asyncio.timeout(1):
        while not c.playing:
            await asyncio.sleep(0.01)
    await drain_clip(c)
    await asyncio.wait_for(ending, 1)

    events = read_events(s)
    phrases = [(e["phrase"], e["language"]) for e in events if e["kind"] == "phrase_played"]
    assert phrases == [
        ("greeting", language),
        ("still_there", language),
        ("still_there", language),
        ("idle_close", language),
    ]
    assert [e["count"] for e in events if e["kind"] == "dead_air_prompt"] == [1, 2]
    assert any(e["kind"] == "agent_hung_up" and e["phrase"] == "idle_close" for e in events)


async def test_transcript_missing_wires_into_control_guard_only(control_env):
    c, s, clock, transcripts = control_env(voice="cascade")
    clock.return_value = 1.0
    await c.play("greeting")
    await drain_clip(c)

    # First dead-air prompt at 11.0.
    clock.return_value = 11.0
    await c.tick()
    await drain_clip(c)
    assert c.hygiene.idle_prompts == 1

    # Caller speaks 1.5s from 13.0 to 14.5, then no transcript arrives by 16.5.
    clock.return_value = 13.0
    await transcripts.on_push_frame(frame_event(VADUserStartedSpeakingFrame()))
    clock.return_value = 14.5
    await transcripts.on_push_frame(frame_event(VADUserStoppedSpeakingFrame()))
    turn = transcripts.turn
    clock.return_value = 16.5
    transcripts.missing(turn)

    # Guard deadline is 14.5 + 5.0 = 19.5; last_caller_text stays None; idle_prompts stays 1.
    assert s.last_caller_text is None
    assert c.hygiene.idle_prompts == 1
    assert c.hygiene.guard_deadline == 19.5
    clock.return_value = 19.5
    await c.tick()
    assert any(e["kind"] == "silence_guard_fired" for e in read_events(s))


async def test_busy_max_secs_cancels_stuck_tool_and_brain(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "BUSY_MAX_SECS", 0.05)
    monkeypatch.setattr(config, "HOLD_PHRASE_SECS", 10.0)
    monkeypatch.setattr(config, "CLIPS_VOICE_SET", "kokoro-ef_dora")

    # 1. Hung clinic tool -> cancelled, logs busy_timeout, returns store_unavailable.
    c1 = CallControl()
    s1 = make_session(tmp_path, voice="cascade", control=c1)
    c1.bind(s1, AsyncMock(), Mock(), AsyncMock(), Transcripts(s1))

    async def hang_tool(*args, **kwargs):
        await asyncio.Event().wait()

    monkeypatch.setattr(tools, "call_tool", hang_tool)
    tool = next(t for t in common.clinic_tools(s1) if t.name == "clinic_info")
    cb1 = AsyncMock()
    await tool.handler(
        SimpleNamespace(
            function_name="clinic_info",
            tool_call_id="tc_1",
            arguments={"topic": "hours"},
            result_callback=cb1,
        )
    )
    assert not c1.is_busy
    assert cb1.await_args.args[0]["error"] == "store_unavailable"
    bt1 = next(e for e in read_events(s1) if e["kind"] == "busy_timeout")
    assert bt1["what"] == "clinic_info"

    # 2. Hung brain -> cancelled, logs busy_timeout, returns brain_unavailable.
    c2 = CallControl()
    s2 = make_session(tmp_path, voice="gemini", control=c2)
    c2.bind(s2, AsyncMock(), Mock(), AsyncMock(), Transcripts(s2))
    cancelled = asyncio.Event()

    async def hang_brain(request, language):
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.set()
            raise

    fake_brain = SimpleNamespace(ask=hang_brain, undelivered=set(), last_error=None)
    ask = common.ask_clinic_tool(s2, fake_brain)
    cb2 = AsyncMock()
    await ask.handler(
        SimpleNamespace(
            arguments={"request": "hours", "language": "es"},
            result_callback=cb2,
        )
    )
    assert cancelled.is_set()
    assert not c2.is_busy
    assert cb2.await_args.args[0]["error"] == "brain_unavailable"
    bt2 = next(e for e in read_events(s2) if e["kind"] == "busy_timeout")
    assert bt2["what"] == "brain"


# --- Provider error classification per provider (§7.5) ----------------------


class FakeHTTPStatusError(Exception):
    def __init__(self, status_code: int, message: str, body: dict | None = None):
        super().__init__(message)
        self.status_code = status_code
        self.body = body


class FakeGoogleAPIError(Exception):
    def __init__(self, code: int, status: str, message: str):
        super().__init__(message)
        self.code = code
        self.status = status
        self.message = message


class FakeGRPCError(Exception):
    def __init__(self, status_name: str, details: str):
        super().__init__(f"{status_name}: {details}")
        self._code = SimpleNamespace(name=status_name)
        self._details = details

    def code(self):
        return self._code

    def details(self):
        return self._details


class FakeWSClosedError(Exception):
    """Matches WebSocket ConnectionClosed-style errors."""


FakeWSClosedError.__name__ = "ConnectionClosedError"


@pytest.mark.parametrize(
    ("provider", "exc", "expected"),
    [
        # Deepgram recorded payloads
        ("deepgram", FakeHTTPStatusError(402, "Payment Required: insufficient funds"), "quota"),
        ("deepgram", FakeHTTPStatusError(401, "Invalid credentials"), "auth"),
        ("deepgram", FakeHTTPStatusError(403, "Forbidden"), "auth"),
        ("deepgram", FakeHTTPStatusError(429, "Too Many Requests"), "unavailable"),
        ("deepgram", FakeHTTPStatusError(503, "Service Unavailable"), "unavailable"),
        ("deepgram", FakeWSClosedError("received 1006 (abnormal closure)"), "unavailable"),
        # Anthropic recorded payloads
        (
            "anthropic",
            FakeHTTPStatusError(429, "Rate limit exceeded: credit balance exhausted"),
            "quota",
        ),
        ("anthropic", FakeHTTPStatusError(402, "Billing limit reached"), "quota"),
        (
            "anthropic",
            FakeHTTPStatusError(
                429, "Number of request tokens has exceeded your per-minute rate limit"
            ),
            "unavailable",
        ),
        ("anthropic", FakeHTTPStatusError(401, "invalid x-api-key"), "auth"),
        ("anthropic", FakeHTTPStatusError(529, "Overloaded"), "unavailable"),
        ("anthropic", TimeoutError("request timed out"), "unavailable"),
        ("anthropic", FakeHTTPStatusError(400, "invalid_request_error: bad schema"), "other"),
        # ElevenLabs recorded payloads
        (
            "elevenlabs",
            FakeHTTPStatusError(
                402,
                "Payment Required",
                {
                    "detail": {
                        "status": "quota_exceeded",
                        "message": "This request exceeds your quota",
                    }
                },
            ),
            "quota",
        ),
        (
            "elevenlabs",
            FakeHTTPStatusError(
                429, "Too Many Requests: quota_exceeded for your subscription credits"
            ),
            "quota",
        ),
        (
            "elevenlabs",
            RuntimeError('{"error": "quota_exceeded", "message": "Out of credits"}'),
            "quota",
        ),
        ("elevenlabs", FakeHTTPStatusError(401, "Invalid API key"), "auth"),
        ("elevenlabs", FakeHTTPStatusError(500, "Internal Server Error"), "unavailable"),
        # Google Gemini Live / gRPC recorded payloads (free-tier 429 = quota when mentioning quota)
        (
            "gemini",
            FakeGoogleAPIError(
                429,
                "RESOURCE_EXHAUSTED",
                "You exceeded your current quota, please check your plan and billing details.",
            ),
            "quota",
        ),
        (
            "gemini",
            FakeGRPCError("RESOURCE_EXHAUSTED", "Quota exceeded for quota metric 'requests'"),
            "quota",
        ),
        (
            "gemini",
            FakeGRPCError("RESOURCE_EXHAUSTED", "Too many concurrent requests, try again later"),
            "unavailable",
        ),
        ("gemini", FakeGRPCError("UNAUTHENTICATED", "API key not valid"), "auth"),
        ("gemini", FakeGRPCError("PERMISSION_DENIED", "Caller does not have permission"), "auth"),
        (
            "gemini",
            FakeGRPCError("UNAVAILABLE", "The service is currently unavailable"),
            "unavailable",
        ),
        ("gemini", FakeGRPCError("DEADLINE_EXCEEDED", "Deadline exceeded"), "unavailable"),
        # OpenAI Live API recorded payloads
        (
            "openai",
            FakeHTTPStatusError(
                429,
                "You exceeded your current quota, please check your plan and billing details.",
                {"error": {"code": "insufficient_quota"}},
            ),
            "quota",
        ),
        (
            "openai",
            FakeHTTPStatusError(429, "Rate limit reached for gpt-live-1 on requests per min"),
            "unavailable",
        ),
        ("openai", FakeHTTPStatusError(401, "Incorrect API key provided"), "auth"),
        ("openai", FakeHTTPStatusError(502, "Bad Gateway"), "unavailable"),
        ("openai", ConnectionRefusedError("Connection refused"), "unavailable"),
        (
            "openai",
            RuntimeError('{"type":"error","error":{"code":"insufficient_quota"}}'),
            "quota",
        ),
        # Pipecat ErrorFrame categories
        (
            "pipecat",
            ErrorFrame(error="Out of credits", category=ErrorCategory.QUOTA),
            "quota",
        ),
        (
            "pipecat",
            ErrorFrame(error="Bad key", category=ErrorCategory.AUTHENTICATION),
            "auth",
        ),
        (
            "pipecat",
            ErrorFrame(error="Rate limited", category=ErrorCategory.RATE_LIMIT),
            "unavailable",
        ),
        ("other", ValueError("unexpected local bug"), "other"),
    ],
)
def test_classify_provider_error_per_provider(provider, exc, expected):
    assert common.classify_provider_error(exc) == expected, provider


async def test_quota_error_plays_protected_technical_close_and_flags_outcome(control_env):
    c, s, clock, _ = control_env(voice="cascade", language="es")
    clock.return_value = 3.0
    exc = FakeHTTPStatusError(402, "Payment required: out of credits")
    ending = asyncio.create_task(common.handle_provider_error(s, c, provider="elevenlabs", exc=exc))
    async with asyncio.timeout(1):
        while not c.playing:
            await asyncio.sleep(0.01)

    # technical_close is protected from barge-in (§3.4, D22).
    audio = c.output.queue_frame.await_args_list[0].args[0]
    assert isinstance(audio, TTSAudioRawFrame) and not audio.interruptible
    await c.on_push_frame(frame_event(VADUserStartedSpeakingFrame()))
    await c.on_push_frame(frame_event(InterruptionFrame()))
    await drain_clip(c)
    cat = await asyncio.wait_for(ending, 1)
    assert cat == "quota"

    s.finish()
    events = read_events(s)
    pe = next(e for e in events if e["kind"] == "provider_error")
    assert pe["provider"] == "elevenlabs" and pe["category"] == "quota"
    played = next(e for e in events if e["kind"] == "phrase_played")
    assert played["phrase"] == "technical_close" and not played["interrupted"]
    assert "uno uno dos" in next(
        e["text"]
        for e in events
        if e["kind"] == "transcript" and e.get("phrase") == "technical_close"
    )
    outcome = next(e for e in events if e["kind"] == "outcome")
    assert outcome["no_action_reason"] == "technical_failure"
    assert "provider_quota" in outcome["flags"]


async def test_non_quota_provider_error_does_not_set_provider_quota_flag(control_env):
    c, s, clock, _ = control_env(voice="gemini", language="en")
    clock.return_value = 2.0
    exc = FakeGRPCError("UNAUTHENTICATED", "API key not valid")
    ending = asyncio.create_task(common.handle_provider_error(s, c, provider="gemini", exc=exc))
    async with asyncio.timeout(1):
        while not c.playing:
            await asyncio.sleep(0.01)
    await drain_clip(c)
    cat = await asyncio.wait_for(ending, 1)
    assert cat == "auth"
    s.finish()
    outcome = next(e for e in read_events(s) if e["kind"] == "outcome")
    assert outcome["no_action_reason"] == "technical_failure"
    assert "provider_quota" not in outcome["flags"]


async def test_brain_quota_error_triggers_technical_close_and_quota_flag(control_env):
    c, s, clock, _ = control_env(voice="gemini", language="es")
    clock.return_value = 2.0
    fake_llm = AsyncMock()
    fake_llm.reply.side_effect = FakeHTTPStatusError(402, "Credit balance exhausted")
    brain = Brain(s, llm=fake_llm)
    ask = common.ask_clinic_tool(s, brain)
    cb = AsyncMock()

    task = asyncio.create_task(
        ask.handler(
            SimpleNamespace(arguments={"request": "horario", "language": "es"}, result_callback=cb)
        )
    )
    async with asyncio.timeout(1):
        while not c.playing:
            await asyncio.sleep(0.01)
    await drain_clip(c)
    await asyncio.wait_for(task, 1)

    s.finish()
    events = read_events(s)
    pe = next(e for e in events if e["kind"] == "provider_error")
    assert pe["provider"] == "anthropic" and pe["category"] == "quota"
    outcome = next(e for e in events if e["kind"] == "outcome")
    assert "provider_quota" in outcome["flags"]
    assert outcome["no_action_reason"] == "technical_failure"


async def test_pipeline_fatal_error_frame_plays_technical_close_without_deadlock(
    tmp_path, monkeypatch
):
    """Verify real PipelineWorker + on_pipeline_error plays technical_close cleanly."""
    monkeypatch.setattr(config, "CLIPS_VOICE_SET", "kokoro-ef_dora")
    monkeypatch.setattr(config, "RECORDINGS_DIR", tmp_path / "recordings")
    monkeypatch.setattr(control, "JITTER_TAIL_SECS", 0.0)
    monkeypatch.setattr(control, "DRAIN_SPEECH_SECS", 0.1)

    clip = clips.Clip("Problema técnico.", bytes(48 * 20))
    monkeypatch.setattr(
        clips,
        "load",
        lambda vs: {
            ("greeting", "es"): clip,
            ("technical_close", "es"): clip,
        },
    )

    class FailingProvider(FrameProcessor):
        async def process_frame(self, frame, direction):
            await super().process_frame(frame, direction)
            await self.push_frame(frame, direction)

        async def trigger_quota_error(self):
            await self.push_error(
                "Quota exceeded",
                exception=FakeHTTPStatusError(402, "Quota exceeded"),
                force_treat_as_permanent=True,
            )

    class DummyOutput(BaseOutputTransport):
        def __init__(self):
            super().__init__(TransportParams(audio_out_enabled=True, audio_out_sample_rate=24000))
            self.written: list[bytes] = []

        async def start(self, frame):
            await super().start(frame)
            await self.set_transport_ready(frame)

        async def write_audio_frame(self, frame):
            self.written.append(frame.audio)
            return True

    class DummyInput(BaseInputTransport):
        def __init__(self):
            super().__init__(TransportParams(audio_in_enabled=True))

        async def start(self, frame):
            await super().start(frame)
            await self.set_transport_ready(frame)

    class DummyTransport:
        def __init__(self):
            self._in = DummyInput()
            self._out = DummyOutput()
            self._handlers = {}

        def input(self):
            return self._in

        def output(self):
            return self._out

        def event_handler(self, name):
            def deco(fn):
                self._handlers[name] = fn
                return fn

            return deco

        async def fire(self, name, *args):
            if fn := self._handlers.get(name):
                await fn(self, *args)

    transport = DummyTransport()
    provider = FailingProvider()
    s = make_session(tmp_path, voice="cascade")
    aggregators = LLMContextAggregatorPair(LLMContext())
    pipeline = Pipeline([transport.input(), provider, transport.output(), aggregators.assistant()])

    async def drive():
        await asyncio.sleep(0.05)
        await transport.fire("on_client_connected", None)
        await asyncio.sleep(0.1)
        await provider.trigger_quota_error()

    driver = asyncio.create_task(drive())
    await asyncio.wait_for(
        common.run_pipeline(
            transport,
            s,
            pipeline,
            aggregators,
            usage=common.UsageLogger(s, service="llm", model="claude-haiku-5-5"),
        ),
        timeout=5.0,
    )
    await driver
    s.finish()

    events = read_events(s)
    pe = next(e for e in events if e["kind"] == "provider_error")
    assert pe["category"] == "quota"
    assert any(e["kind"] == "phrase_played" and e["phrase"] == "technical_close" for e in events)
    assert any(e["kind"] == "agent_hung_up" and e["phrase"] == "technical_close" for e in events)
    outcome = next(e for e in events if e["kind"] == "outcome")
    assert "provider_quota" in outcome["flags"]
    assert outcome["no_action_reason"] == "technical_failure"
    assert len(transport.output().written) >= 2  # greeting + technical_close audio sent


# --- Round 1 review regression tests ----------------------------------------


def test_non_answering_hold_clip_and_busy_exit_preserve_silence_guard():
    # 1. Cascade hold without busy(): guard pauses while hold plays, re-arms when hold ends.
    h = CallHygiene(supports_nudge=True, settings=HygieneSettings(response_timeout_secs=5.0))
    h.on_caller_transcript(1.0)
    assert h.on_agent_audio_started(2.2, is_phrase=True, phrase_id="hold_short") == []
    assert h.tick(8.0) == []  # hold still playing
    assert h.on_agent_audio_ended(3.5) == []
    # Re-armed with fresh 5.0 s deadline at 8.5.
    assert h.guard_state == "armed" and h.guard_deadline == 8.5
    assert h.tick(8.4) == []
    assert h.tick(8.5)[0] == LogEvent(
        "silence_guard_fired", {"turn": 1, "waited_secs": 5.0, "attempt": 1}
    )

    # 2. Brain finishes busy() while hold_diary is still playing -> guard re-arms when hold ends.
    h2 = CallHygiene(supports_nudge=True, settings=HygieneSettings(response_timeout_secs=5.0))
    h2.on_caller_transcript(0.0)
    h2.on_busy_started(0.5)
    h2.on_agent_audio_started(1.5, is_phrase=True, phrase_id="hold_diary")
    h2.on_busy_ended(2.0)  # hold_diary still playing!
    assert h2.guard_deadline is None
    h2.on_agent_audio_ended(3.0)
    assert h2.guard_state == "armed" and h2.guard_deadline == 8.0
    assert h2.tick(8.0)[0] == LogEvent(
        "silence_guard_fired", {"turn": 1, "waited_secs": 5.0, "attempt": 1}
    )

    # 3. Lagging caller transcript during hold inside busy() still arms after both end.
    h3 = CallHygiene(supports_nudge=True, settings=HygieneSettings(response_timeout_secs=5.0))
    h3.on_busy_started(0.5)
    h3.on_agent_audio_started(1.0, is_phrase=True, phrase_id="hold")
    h3.on_caller_transcript(1.2)
    h3.on_agent_audio_ended(2.0)
    assert h3.guard_deadline is None  # still busy
    h3.on_busy_ended(2.5)
    assert h3.guard_state == "armed" and h3.guard_deadline == 7.5


def test_transcript_missing_after_agent_answered_or_newer_turn_does_not_arm():
    h = CallHygiene(supports_nudge=False, settings=HygieneSettings(response_timeout_secs=5.0))
    # Agent already answered at t=3.5..4.5 for caller speech that ended at t=3.0.
    h.on_agent_audio_started(3.5, is_phrase=False)
    h.on_agent_audio_ended(4.5)
    # 2 s timer fires at t=5.0 with speech_end=3.0 -> must NOT arm or fire guard!
    assert h.on_transcript_missing(5.0, speech_end=3.0) == []
    assert h.guard_state == "idle"
    assert h.tick(9.0) == []

    # A stale segment (speech_end=6.0) arriving after a newer turn at t=7.0 -> ignored!
    h.on_caller_transcript(7.0)
    assert h.on_transcript_missing(8.0, speech_end=6.0) == []
    assert h.turn == 1 and h.guard_deadline == 12.0


def test_model_audio_produced_interrupted_before_output_does_not_stick_agent_speaking():
    h = CallHygiene(supports_nudge=True, settings=HygieneSettings(response_timeout_secs=5.0))
    h.on_caller_transcript(1.0)
    assert h.tick(6.0)[0] == LogEvent(
        "silence_guard_fired", {"turn": 1, "waited_secs": 5.0, "attempt": 1}
    )
    # ModelPlayout pushes model audio -> recovers guard without sticking agent_speaking=True.
    assert h.on_model_audio_produced(7.0) == [
        LogEvent("silence_guard_recovered", {"turn": 1, "extra_secs": 1.0})
    ]
    assert not h.agent_speaking
    # Caller barges in right away (audio dropped before BotStartedSpeakingFrame) ->
    # guard still arms!
    h.on_caller_transcript(8.0)
    assert h.guard_state == "armed" and h.guard_deadline == 13.0


def test_lagging_transcript_during_answering_speech_does_not_trigger_false_skip():
    h = CallHygiene(supports_nudge=True, settings=HygieneSettings(response_timeout_secs=5.0))
    h.on_agent_audio_started(2.0, is_phrase=False)
    assert h.on_caller_transcript(2.5) == []
    assert h.turn_answered is True
    h.on_agent_audio_ended(4.0)
    # Next turn must NOT emit a spurious turn_skipped for turn 1.
    assert h.on_caller_transcript(5.0) == []


def test_classify_provider_error_additional_payloads_and_secret_redaction(control_env):
    # ErrorCategory.RATE_LIMIT + quota text -> quota.
    assert (
        common.classify_provider_error(
            ErrorFrame(
                error="You exceeded your current quota",
                category=ErrorCategory.RATE_LIMIT,
            )
        )
        == "quota"
    )
    # Text-only Error code: 429 / 503 -> unavailable.
    assert common.classify_provider_error(RuntimeError("Error code: 429 - Rate limit reached")) == (
        "unavailable"
    )
    assert common.classify_provider_error(
        RuntimeError("Error code: 503 - Service Unavailable")
    ) == ("unavailable")

    # httpx-style exception keeping quota body in response.text.
    class FakeHTTPXError(Exception):
        def __init__(self):
            super().__init__("Client error '429 Too Many Requests'")
            self.response = SimpleNamespace(status_code=429, text='{"error":"credit balance low"}')

    assert common.classify_provider_error(FakeHTTPXError()) == "quota"

    # Secret redaction removes query keys, Bearer tokens, and sk-/AIza keys.
    redacted = common._redact_secrets(
        "wss://api.example.com?key=AIzaSySecret1234567890&api_key=abc123 "
        "Authorization: Bearer tok_secret_value sk-ant-api03-secretvalue123"
    )
    assert "AIzaSySecret" not in redacted
    assert "abc123" not in redacted
    assert "tok_secret_value" not in redacted
    assert "sk-ant-api03-secretvalue123" not in redacted


async def test_disconnect_suppresses_teardown_provider_error_and_startup_error_does_not_hang(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(config, "CLIPS_VOICE_SET", "kokoro-ef_dora")
    monkeypatch.setattr(config, "RECORDINGS_DIR", tmp_path / "recordings")
    monkeypatch.setattr(control, "JITTER_TAIL_SECS", 0.0)
    monkeypatch.setattr(control, "DRAIN_SPEECH_SECS", 5.0)  # would fail timeout if settle ran!

    # 1. Disconnect marks control.closing so teardown ErrorFrame is ignored.
    s1 = make_session(tmp_path, voice="cascade")
    c1 = common.control_for(s1)
    handlers = {}
    transport = Mock()
    transport.event_handler.side_effect = lambda name: lambda fn: handlers.setdefault(name, fn)
    worker = Mock()
    worker.cancel = AsyncMock()
    worker_handlers = {}
    worker.add_event_handler.side_effect = lambda name, fn: worker_handlers.setdefault(name, fn)
    runner = AsyncMock()

    async def run_disconnect():
        await handlers["on_client_disconnected"](transport, None)
        assert c1.closing is True
        await worker_handlers["on_pipeline_error"](
            worker, ErrorFrame(error="Error closing websocket", category=ErrorCategory.CONNECTIVITY)
        )

    runner.run.side_effect = run_disconnect
    monkeypatch.setattr(common, "WorkerRunner", Mock(return_value=runner))
    monkeypatch.setattr(common, "PipelineWorker", Mock(return_value=worker))
    await asyncio.wait_for(
        common.run_pipeline(transport, s1, Mock(), Mock(), usage=Mock()), timeout=1.0
    )
    s1.finish()
    events1 = read_events(s1)
    assert not any(e["kind"] == "provider_error" for e in events1)
    assert any(e["kind"] == "caller_hung_up" for e in events1)

    # 2. Startup error before greeted logs provider_error and exits immediately (no settle hang).
    s2 = make_session(tmp_path, voice="gemini")
    worker2 = Mock()
    worker2.cancel = AsyncMock()
    worker2_handlers = {}
    worker2.add_event_handler.side_effect = lambda name, fn: worker2_handlers.setdefault(name, fn)
    runner2 = AsyncMock()

    async def run_startup_fail():
        await worker2_handlers["on_pipeline_error"](
            worker2,
            ErrorFrame(
                error="Quota exceeded at start",
                exception=FakeHTTPStatusError(402, "Quota exceeded"),
                category=ErrorCategory.QUOTA,
            ),
        )

    runner2.run.side_effect = run_startup_fail
    monkeypatch.setattr(common, "WorkerRunner", Mock(return_value=runner2))
    monkeypatch.setattr(common, "PipelineWorker", Mock(return_value=worker2))
    await asyncio.wait_for(
        common.run_pipeline(transport, s2, Mock(), Mock(), usage=Mock()), timeout=1.0
    )
    s2.finish()
    events2 = read_events(s2)
    assert any(e["kind"] == "provider_error" and e["category"] == "quota" for e in events2)
    outcome2 = next(e for e in events2 if e["kind"] == "outcome")
    assert "provider_quota" in outcome2["flags"]
    assert outcome2["no_action_reason"] == "technical_failure"


async def test_pending_change_discarded_on_voice_unresponsive_and_echo_keeps_goodbye(control_env):
    from engine.store import NewPatient

    c, s, clock, _ = control_env(voice="cascade")
    s.stage_register(
        NewPatient(
            first="Ana",
            last1="Pérez",
            last2=None,
            dob="1990-01-01",
            phone="+442079460123",
            language="es",
        )
    )
    assert s.pending is not None
    clock.return_value = 1.0
    c.caller_said("Hola")
    clock.return_value = 6.0
    await c.tick()
    await drain_clip(c)
    clock.return_value = 11.0
    await c.tick()
    await drain_clip(c)
    clock.return_value = 16.0
    ending = asyncio.create_task(c.tick())
    async with asyncio.timeout(1):
        while not c.playing:
            await asyncio.sleep(0.01)
    await drain_clip(c)
    await asyncio.wait_for(ending, 1)
    s.finish()

    events = read_events(s)
    assert any(e["kind"] == "discarded" and e["by"] == "finish" for e in events)
    outcome = next(e for e in events if e["kind"] == "outcome")
    assert outcome["no_action_reason"] == "technical_failure"
    assert "voice_unresponsive" in outcome["flags"]

    # Echo during goodbye grace window must not cancel hang-up (§7.5, §7.7).
    c2, s2, clock2, _ = control_env(voice="cascade")
    s2.record_no_action("info_only")
    clock2.return_value = 5.0
    c2.agent_said(SimpleNamespace(content="Gracias, hasta luego.", interrupted=False))
    assert c2.goodbye_at == 5.0 + config.HANGUP_GRACE_SECS
    c2.caller_said("Espere un momento", echo=True)
    assert c2.goodbye_at == 5.0 + config.HANGUP_GRACE_SECS
