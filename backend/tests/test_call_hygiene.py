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
