"""Stereo recorder, timing JSON and post-call audio metrics tests (VO-04)."""

from __future__ import annotations

import asyncio
import json
import wave
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from fastapi.testclient import TestClient
from pipecat.frames.frames import (
    BotStoppedSpeakingFrame,
    InputAudioRawFrame,
    OutputAudioRawFrame,
    TTSStoppedFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMContextAggregatorPair
from pipecat.processors.frame_processor import FrameDirection
from pipecat.transports.base_input import BaseInputTransport
from pipecat.transports.base_output import BaseOutputTransport
from pipecat.transports.base_transport import TransportParams

from app import config, console_api
from app.recorder import (
    CALLER_LOOKAHEAD_SECS,
    RECORDING_RATE,
    CallRecorder,
    compute_audio_metrics,
    detect_speech_segments,
    lay_out_timeline,
    to_mono_24k,
    write_stereo_wav,
)
from app.voice import clips, common, control
from tests.session_fixtures import build_seeded_db, make_session, read_events


def sine_pcm(secs: float, *, rate: int = RECORDING_RATE, amp: int = 4000, freq: float = 440.0):
    n = round(secs * rate)
    t = np.arange(n, dtype=np.float64) / rate
    return (amp * np.sin(2 * np.pi * freq * t)).astype("<i2")


def test_to_mono_24k_resamples_and_downmixes():
    # 16 kHz mono -> 24 kHz mono (length scales by 1.5x).
    mono_16k = sine_pcm(0.1, rate=16_000)
    out = to_mono_24k(mono_16k.tobytes(), sample_rate=16_000, num_channels=1)
    assert out.dtype == np.int16
    assert len(out) == 2400

    # 48 kHz stereo -> 24 kHz mono (left=2000, right=4000 -> mean=3000).
    stereo_48k = np.column_stack([np.full(960, 2000, dtype="<i2"), np.full(960, 4000, dtype="<i2")])
    out_st = to_mono_24k(stereo_48k.tobytes(), sample_rate=48_000, num_channels=2)
    assert len(out_st) == 480
    assert np.all(out_st == 3000)

    # Empty or odd-byte buffers never raise.
    assert len(to_mono_24k(b"", 24_000, 1)) == 0
    assert len(to_mono_24k(b"\x01", 24_000, 1)) == 0


def test_lay_out_timeline_anchors_sample_zero_at_call_start():
    # Audio starts at t=2.0 s -> first 2.0 s must be silence (sample 0 = call_started).
    chunk = np.full(480, 1500, dtype=np.int16)  # 20 ms at 24 kHz
    out = lay_out_timeline([(2.0, chunk)], rate=RECORDING_RATE, duration_secs=3.0)
    assert len(out) == 3 * RECORDING_RATE
    assert np.all(out[: 2 * RECORDING_RATE] == 0)
    assert np.all(out[2 * RECORDING_RATE : 2 * RECORDING_RATE + 480] == 1500)
    assert np.all(out[2 * RECORDING_RATE + 480 :] == 0)


def test_lay_out_timeline_smooths_jitter_without_overwriting():
    a = np.full(480, 100, dtype=np.int16)
    b = np.full(480, 200, dtype=np.int16)
    # Second 20ms chunk arrives 5ms early due to jitter (at 1.015 instead of 1.020).
    out = lay_out_timeline([(1.0, a), (1.015, b)], rate=RECORDING_RATE)
    start = RECORDING_RATE
    assert np.all(out[start : start + 480] == 100)
    assert np.all(out[start + 480 : start + 960] == 200)


def test_write_stereo_wav_places_caller_left_and_agent_right(tmp_path):
    left = lay_out_timeline([(0.5, np.full(4800, 3000, dtype=np.int16))], duration_secs=2.0)
    right = lay_out_timeline([(0.6, np.full(4800, -3000, dtype=np.int16))], duration_secs=2.0)
    wav_path = tmp_path / "aabbccddeeff.wav"
    secs = write_stereo_wav(wav_path, left, right, rate=RECORDING_RATE)
    assert secs == 2.0
    assert not list(tmp_path.glob("*.tmp"))

    with wave.open(str(wav_path), "rb") as wav:
        assert wav.getparams()[:3] == (2, 2, RECORDING_RATE)
        frames = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2").reshape(-1, 2)
    assert frames[round(0.55 * RECORDING_RATE), 0] == 3000
    assert frames[round(0.55 * RECORDING_RATE), 1] == 0
    # Overlap region (0.65 s): both channels non-zero.
    assert frames[round(0.65 * RECORDING_RATE), 0] == 3000
    assert frames[round(0.65 * RECORDING_RATE), 1] == -3000
    # Agent-only region (0.75 s).
    assert frames[round(0.75 * RECORDING_RATE), 0] == 0
    assert frames[round(0.75 * RECORDING_RATE), 1] == -3000


def test_detect_speech_segments_merges_short_pauses_and_drops_clicks():
    # Speech [1.0, 1.5] + 0.15s pause + [1.65, 2.0] -> merged into [1.0, 2.0].
    # Isolated 20ms click at 4.0 -> dropped.
    # Second utterance [5.0, 6.0] -> separate segment.
    pcm = lay_out_timeline(
        [
            (1.0, sine_pcm(0.5)),
            (1.65, sine_pcm(0.35)),
            (4.0, sine_pcm(0.02)),
            (5.0, sine_pcm(1.0)),
        ],
        duration_secs=7.0,
    )
    segs = detect_speech_segments(pcm)
    assert segs == [[1.0, 2.0], [5.0, 6.0]]


def test_compute_audio_metrics_latency_overlap_barge_in_dead_air_and_unanswered():
    timing = {
        "rate": RECORDING_RATE,
        "caller": [
            [4.0, 5.0],  # Turn 1: answered at 6.0 -> latency 1000 ms
            [8.0, 9.0],  # Turn 2: agent starts at 9.10 (< 150ms) -> overlapped!
            [11.0, 12.0],  # Turn 3: caller barges in over agent [9.1, 11.4] -> yield 400 ms;
            #                        then agent answers at 13.5 -> latency 1500 ms
            [
                20.0,
                21.0,
            ],  # Turn 4: unanswered (silence guard + skipped both happen -> counted once!)
            [26.0, 27.0],  # Turn 5: answered at 28.0 -> latency 1000 ms
        ],
        "agent": [
            [0.6, 3.0],  # Greeting
            [6.0, 7.5],
            [9.1, 11.4],
            [13.5, 15.0],  # Gap [15.0, 20.0] = 5.0 s dead air (> 3 s)!
            [28.0, 29.0],  # Gap [21.0, 26.0] = 5.0 s dead air (> 3 s)!
        ],
        "underruns": [6.4, 14.1],
    }
    events = [
        {"t": 0.0, "kind": "call_started", "schema": 1},
        {"t": 0.55, "kind": "greeting_latency", "secs": 0.55},
        {"t": 5.0, "kind": "transcript", "role": "caller", "text": "echo", "echo": True},
        {"t": 18.0, "kind": "transcript_missing", "speech": [15.5, 16.5], "waited_secs": 2.0},
        # Turn 4 had two guard firings AND a turn_skipped -> still 1 unanswered turn (§9.3, CO-01)!
        {"t": 25.0, "kind": "silence_guard_fired", "turn": 4, "waited_secs": 5.0, "attempt": 1},
        {"t": 25.5, "kind": "silence_guard_fired", "turn": 4, "waited_secs": 5.0, "attempt": 2},
        {"t": 26.0, "kind": "turn_skipped", "turn": 4},
        # Turn 2 also had a guard firing (separate turn) -> total unanswered_turns = 2!
        {"t": 10.0, "kind": "silence_guard_fired", "turn": 2, "waited_secs": 5.0, "attempt": 1},
        {"t": 30.0, "kind": "call_ended", "duration_secs": 30.0},
    ]

    m = compute_audio_metrics(timing, events, duration_secs=30.0)
    assert m["greeting_secs"] == 0.55
    assert m["turns"] == 5
    assert m["answered_turns"] == 3
    assert m["overlapped_turns"] == 1
    assert m["overlap_rate"] == pytest.approx(0.25)
    assert m["unanswered_turns"] == 2  # turn 4 (deduplicated) + turn 2
    assert m["guard_firings"] == 3
    assert m["skipped_turns"] == 1
    assert m["latency_p50_ms"] == pytest.approx(1000.0)
    assert m["latency_p90_ms"] == pytest.approx(1400.0)
    assert m["barge_ins"] == 1
    assert m["yield_p50_ms"] == pytest.approx(400.0)
    assert m["dead_air_secs"] == pytest.approx(10.0)  # [15,20] + [21,26]
    assert m["underruns"] == 2
    assert m["echo_transcripts"] == 1
    assert m["transcripts_missing"] == 1


def test_compute_audio_metrics_empty_call():
    timing = {"rate": RECORDING_RATE, "caller": [], "agent": [], "underruns": []}
    m = compute_audio_metrics(timing, [], duration_secs=1.0)
    assert m["greeting_secs"] is None
    assert m["turns"] == 0
    assert m["answered_turns"] == 0
    assert m["overlapped_turns"] == 0
    assert m["overlap_rate"] is None
    assert m["unanswered_turns"] == 0
    assert m["latency_p50_ms"] is None
    assert m["latency_p90_ms"] is None
    assert m["yield_p50_ms"] is None
    assert m["dead_air_secs"] == 0.0


async def test_recorder_observer_taps_only_transport_and_detects_underruns(tmp_path, monkeypatch):
    s = make_session(tmp_path, voice="gemini")
    clock = Mock(return_value=0.0)
    monkeypatch.setattr(s, "elapsed", clock)

    in_src = object()
    out_src = object()
    other_src = object()
    rec = CallRecorder(
        s, input_transport=in_src, output_transport=out_src, recordings_dir=tmp_path / "rec"
    )

    def push(frame, source, direction=FrameDirection.DOWNSTREAM):
        return SimpleNamespace(frame=frame, source=source, direction=direction, first_push=True)

    # Agent greeting at t=0.4..0.6 (two 100ms chunks back-to-back -> no underrun).
    clock.return_value = 0.4
    await rec.on_push_frame(
        push(OutputAudioRawFrame(sine_pcm(0.1).tobytes(), RECORDING_RATE, 1), out_src)
    )
    clock.return_value = 0.5
    await rec.on_push_frame(
        push(OutputAudioRawFrame(sine_pcm(0.1).tobytes(), RECORDING_RATE, 1), out_src)
    )
    # Non-transport OutputAudioRawFrame (e.g. from TTS before transport.output) is ignored.
    clock.return_value = 0.55
    await rec.on_push_frame(
        push(OutputAudioRawFrame(sine_pcm(0.1).tobytes(), RECORDING_RATE, 1), other_src)
    )
    await rec.on_push_frame(push(TTSStoppedFrame(), out_src))

    # Caller speaks at t=1.0..1.5 at 16 kHz (Gemini input rate).
    clock.return_value = 1.0
    await rec.on_push_frame(
        push(InputAudioRawFrame(sine_pcm(0.5, rate=16_000).tobytes(), 16_000, 1), in_src)
    )

    # Agent replies at t=2.2 with a 250 ms mid-utterance underrun gap -> 1 underrun logged!
    clock.return_value = 2.2
    await rec.on_push_frame(
        push(OutputAudioRawFrame(sine_pcm(0.1).tobytes(), RECORDING_RATE, 1), out_src)
    )
    clock.return_value = 2.55  # prev ended at 2.30 -> 0.25 s gap > 0.10 s
    await rec.on_push_frame(
        push(OutputAudioRawFrame(sine_pcm(0.1).tobytes(), RECORDING_RATE, 1), out_src)
    )
    await rec.on_push_frame(push(BotStoppedSpeakingFrame(), out_src))

    clock.return_value = 3.5
    result = rec.save()
    assert result is not None
    # Idempotent: second save is a no-op.
    assert rec.save() is None

    wav_path, timing_path, metrics = result
    assert wav_path.is_file() and timing_path.is_file()
    timing = json.loads(timing_path.read_text(encoding="utf-8"))
    assert timing["rate"] == RECORDING_RATE
    assert timing["underruns"] == [2.3]
    assert len(timing["caller"]) == 1
    assert len(timing["agent"]) == 2
    assert metrics["underruns"] == 1
    assert metrics["greeting_secs"] == pytest.approx(0.4, abs=0.05)
    assert metrics["answered_turns"] == 1
    assert metrics["latency_p50_ms"] == pytest.approx(700.0, abs=50.0)

    s.finish()
    events = read_events(s)
    kinds = [e["kind"] for e in events]
    assert kinds.index("recording_saved") < kinds.index("audio_metrics") < kinds.index("outcome")
    assert events[-1]["kind"] == "call_ended"


async def test_run_pipeline_records_stereo_wav_and_console_api_reads_it(tmp_path, monkeypatch):
    """End-to-end offline pipeline test: WAV, timing.json, audio_metrics and console API."""
    calls_dir = tmp_path / "calls"
    rec_dir = tmp_path / "recordings"
    db_path = build_seeded_db(tmp_path)
    monkeypatch.setattr(config, "RECORDINGS_DIR", rec_dir)
    monkeypatch.setattr(config, "CLIPS_VOICE_SET", "kokoro-ef_dora")
    monkeypatch.setattr(control, "JITTER_TAIL_SECS", 0.0)
    monkeypatch.setattr(control, "DRAIN_SPEECH_SECS", 0.1)

    greeting_pcm = sine_pcm(0.12, rate=RECORDING_RATE, amp=5000).tobytes()
    monkeypatch.setattr(
        clips,
        "load",
        lambda vs: {("greeting", "es"): clips.Clip("Hola clínica.", greeting_pcm)},
    )

    class DummyInput(BaseInputTransport):
        def __init__(self):
            super().__init__(TransportParams(audio_in_enabled=True, audio_in_passthrough=True))

        async def start(self, frame):
            await super().start(frame)
            await self.set_transport_ready(frame)

    class DummyOutput(BaseOutputTransport):
        def __init__(self):
            super().__init__(
                TransportParams(audio_out_enabled=True, audio_out_sample_rate=RECORDING_RATE)
            )

        async def start(self, frame):
            await super().start(frame)
            await self.set_transport_ready(frame)

        async def write_audio_frame(self, frame):
            return True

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
    s = make_session(calls_dir, call_id="a1b2c3d4e5f6", voice="cascade", db_path=db_path)
    aggregators = LLMContextAggregatorPair(LLMContext())
    pipeline = Pipeline([transport.input(), transport.output(), aggregators.assistant()])

    async def drive():
        await asyncio.sleep(0.05)
        await transport.fire("on_client_connected", None)
        await asyncio.sleep(0.18)
        # Feed 16 kHz caller audio into transport.input().
        await transport.input().push_audio_frame(
            InputAudioRawFrame(sine_pcm(0.12, rate=16_000, amp=5000).tobytes(), 16_000, 1)
        )
        await asyncio.sleep(0.1)
        s.record_no_action("info_only")
        await transport.fire("on_client_disconnected", None)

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

    wav_path = rec_dir / "a1b2c3d4e5f6.wav"
    timing_path = rec_dir / "a1b2c3d4e5f6.timing.json"
    assert wav_path.is_file() and timing_path.is_file()

    with wave.open(str(wav_path), "rb") as wav:
        assert wav.getparams()[:3] == (2, 2, RECORDING_RATE)
        frames = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2").reshape(-1, 2)
    assert np.max(np.abs(frames[:, 0])) > 1000  # caller audio on left channel
    assert np.max(np.abs(frames[:, 1])) > 1000  # agent greeting on right channel

    # Verify console API reads the VO-04 artifacts seamlessly.
    client = TestClient(
        console_api.create_app(s.log_path.parent, rec_dir, db_path, allow_testserver=True)
    )
    detail = client.get("/api/calls/a1b2c3d4e5f6")
    assert detail.status_code == 200
    body = detail.json()
    assert body["summary"]["audio"]["available"] is True
    assert body["audio_metrics"] is not None
    assert body["audio_metrics"]["unanswered_turns"] == 0
    assert body["latency"]["unanswered"] == 0
    assert "unanswered unknown" not in body["latency"]["text"]
    assert body["timing"]["rate"] == RECORDING_RATE

    audio_resp = client.get("/api/calls/a1b2c3d4e5f6/audio")
    assert audio_resp.status_code == 200 and audio_resp.headers["content-type"] == "audio/wav"
    timing_resp = client.get("/api/calls/a1b2c3d4e5f6/timing")
    assert timing_resp.status_code == 200 and timing_resp.json()["rate"] == RECORDING_RATE


# --- Round 1 review regression tests ----------------------------------------


def test_paced_greeting_clip_with_speech_pauses_produces_zero_underruns(tmp_path):
    """Natural > 100 ms pauses inside continuously paced speech are NOT underruns."""
    s = make_session(tmp_path, voice="cascade")
    rec = CallRecorder(s, recordings_dir=tmp_path / "rec")

    # Feed the real committed Spanish greeting clip in paced 40 ms chunks.
    clip = clips.load("kokoro-ef_dora")["greeting", "es"]
    chunk_bytes = 2 * round(0.04 * RECORDING_RATE)
    t = 0.2
    for offset in range(0, len(clip.audio), chunk_bytes):
        rec.record_agent(t, clip.audio[offset : offset + chunk_bytes], RECORDING_RATE, 1)
        t += 0.04
    assert rec.underruns == []

    # Synthetic in-stream 250 ms silent pause delivered continuously -> still 0 underruns.
    rec2 = CallRecorder(s, recordings_dir=tmp_path / "rec2")
    silence_40ms = bytes(chunk_bytes)
    voiced_40ms = sine_pcm(0.04).tobytes()
    t = 0.0
    for chunk in [voiced_40ms, *[silence_40ms] * 7, voiced_40ms]:
        rec2.record_agent(t, chunk, RECORDING_RATE, 1)
        t += 0.04
    assert rec2.underruns == []

    # Actual 200 ms delivery stall -> 1 underrun.
    rec3 = CallRecorder(s, recordings_dir=tmp_path / "rec3")
    rec3.record_agent(1.0, voiced_40ms, RECORDING_RATE, 1)
    rec3.record_agent(1.24, voiced_40ms, RECORDING_RATE, 1)  # ended 1.04, 200ms stall
    assert rec3.underruns == [1.04]


async def test_utterance_stop_resets_only_on_downstream_output_transport_regardless_of_first_push(
    tmp_path, monkeypatch
):
    from pipecat.frames.frames import InterruptionFrame

    s = make_session(tmp_path, voice="openai")
    clock = Mock(return_value=0.0)
    monkeypatch.setattr(s, "elapsed", clock)
    out_src = object()
    upstream_tts = object()
    rec = CallRecorder(s, output_transport=out_src, recordings_dir=tmp_path / "rec")

    def push(frame, source, *, first_push: bool, direction=FrameDirection.DOWNSTREAM):
        return SimpleNamespace(
            frame=frame, source=source, first_push=first_push, direction=direction
        )

    # Utterance 1 starts at t=1.0.
    clock.return_value = 1.0
    await rec.on_push_frame(
        push(
            OutputAudioRawFrame(sine_pcm(0.04).tobytes(), RECORDING_RATE, 1),
            out_src,
            first_push=True,
        )
    )
    # Upstream TTSStoppedFrame (first_push=True, source != out_src) must NOT reset tracking.
    await rec.on_push_frame(push(TTSStoppedFrame(), upstream_tts, first_push=True))
    # InterruptionFrame during a protected clip must NOT reset tracking.
    await rec.on_push_frame(push(InterruptionFrame(), out_src, first_push=True))
    # Delivery stall at 1.24 IS still detected!
    clock.return_value = 1.24
    await rec.on_push_frame(
        push(
            OutputAudioRawFrame(sine_pcm(0.04).tobytes(), RECORDING_RATE, 1),
            out_src,
            first_push=True,
        )
    )
    assert rec.underruns == [1.04]

    # Downstream TTSStoppedFrame from output transport with first_push=False DOES reset tracking.
    await rec.on_push_frame(push(TTSStoppedFrame(), out_src, first_push=False))
    # Normal inter-turn gap to t=4.0 must NOT be flagged as an underrun.
    clock.return_value = 4.0
    await rec.on_push_frame(
        push(
            OutputAudioRawFrame(sine_pcm(0.04).tobytes(), RECORDING_RATE, 1),
            out_src,
            first_push=True,
        )
    )
    assert rec.underruns == [1.04]


def test_lay_out_timeline_never_overwrites_on_long_burst():
    chunks = [(1.0, np.full(480, i + 1, dtype=np.int16)) for i in range(10)]
    out = lay_out_timeline(chunks, rate=RECORDING_RATE)
    base = RECORDING_RATE
    for i in range(10):
        assert np.all(out[base + i * 480 : base + (i + 1) * 480] == i + 1)


def test_compute_audio_metrics_defensive_inputs():
    timing = {
        "rate": RECORDING_RATE,
        "caller": [[1.0, 5.0], [2.0, 3.0]],  # nested intervals
        "agent": [[0.5, 4.0], [1.0, 2.0]],
        "underruns": None,
    }
    events = [
        {"t": 5.5, "kind": "silence_guard_fired", "turn": True},  # bool ignored as turn_id
        {"t": 6.0, "kind": "turn_skipped", "turn": {"bad": 1}},  # unhashable handled safely
    ]
    m = compute_audio_metrics(timing, events, duration_secs=6.0)
    assert m["underruns"] == 0
    assert m["unanswered_turns"] == 2


async def test_voice_none_writes_no_recording_and_connected_empty_call_records_cleanly(
    tmp_path, monkeypatch
):
    from app.voice import none as voice_none

    rec_dir = tmp_path / "recordings"
    monkeypatch.setattr(config, "RECORDINGS_DIR", rec_dir)
    monkeypatch.setattr(config, "CLIPS_VOICE_SET", "kokoro-ef_dora")
    monkeypatch.setattr(control, "JITTER_TAIL_SECS", 0.0)
    monkeypatch.setattr(control, "DRAIN_SPEECH_SECS", 0.1)

    # 1. VOICE=none is exempt from recording (§3.2).
    class MinimalTransport:
        def __init__(self):
            self._in = BaseInputTransport(TransportParams(audio_in_enabled=True))
            self._out = BaseOutputTransport(TransportParams(audio_out_enabled=True))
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

    s_none = make_session(tmp_path, call_id="111122223333", voice="none")
    t_none = MinimalTransport()

    async def disconnect_none():
        await asyncio.sleep(0.05)
        await t_none.fire("on_client_disconnected", None)

    d = asyncio.create_task(disconnect_none())
    await asyncio.wait_for(voice_none.run_call(t_none, s_none), timeout=5.0)
    await d
    s_none.finish()
    assert not (rec_dir / "111122223333.wav").exists()
    assert not any(e["kind"] in ("recording_saved", "audio_metrics") for e in read_events(s_none))

    # 2. Connected call with zero captured audio still saves a clean empty WAV + metrics.
    s_empty = make_session(tmp_path, call_id="444455556666", voice="cascade")
    rec_empty = CallRecorder(s_empty, recordings_dir=rec_dir)
    saved = rec_empty.save()
    assert saved is not None
    wav_path, timing_path, metrics = saved
    assert wav_path.is_file() and timing_path.is_file()
    assert metrics["turns"] == 0 and metrics["unanswered_turns"] == 0


# --- Caller chunk placement (contracts §9.1) ---------------------------------

CHUNK = 480  # 20 ms at 24 kHz
SPEECH_LEVEL = 3000
ROOM_LEVEL = 20  # quiet but never zero, so every zero in the output is inserted silence


def caller_call(levels: list[int], *, drift: float = 0.0, jitter: float = 0.008, start=0.5):
    """`(arrival, pcm)` for a microphone that never pauses, seen by a clock `drift` too fast.

    Every chunk holds different noise, so a lost, repeated or swapped chunk changes the audio.
    """
    rng = np.random.default_rng(7)
    chunks = []
    for k, level in enumerate(levels):
        size = rng.integers(level // 2, level * 3 // 2, CHUNK)
        pcm = (size * rng.choice([-1, 1], CHUNK)).astype(np.int16)
        chunks.append((start + k * 0.02 * (1 + drift) + rng.uniform(0, jitter), pcm))
    assert len({pcm.tobytes() for _, pcm in chunks}) == len(chunks)
    return chunks


def held_up(chunks, *batches: tuple[int, int, float]):
    """Deliver chunks `[first, last)` of each batch together, at the given time."""
    out = list(chunks)
    for first, last, at in batches:
        out[first:last] = [(at, pcm) for _, pcm in chunks[first:last]]
    assert [at for at, _ in out] == sorted(at for at, _ in out)
    return out


def speech_and_pauses(turns: int = 8) -> list[int]:
    return ([ROOM_LEVEL] * 30 + [SPEECH_LEVEL] * 75) * turns  # 0.6 s pause, 1.5 s speech


def record_left(tmp_path, monkeypatch, chunks) -> np.ndarray:
    s = make_session(tmp_path)
    rec = CallRecorder(s, recordings_dir=tmp_path / "rec")
    for at, pcm in chunks:
        rec.record_caller(at, pcm.tobytes(), RECORDING_RATE)
    monkeypatch.setattr(s, "elapsed", lambda: chunks[-1][0])
    wav_path, _, _ = rec.save()
    with wave.open(str(wav_path), "rb") as wav:
        return np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")[::2]


def chunk_starts(left: np.ndarray, chunks) -> np.ndarray:
    """Start of every chunk in seconds, after checking that all audio is there, in order."""
    kept = np.flatnonzero(left)
    assert np.array_equal(left[kept], np.concatenate([pcm for _, pcm in chunks]))
    return kept[::CHUNK] / RECORDING_RATE


def silence_before(starts: np.ndarray) -> np.ndarray:
    """Seconds of silence inserted before each chunk but the first."""
    return np.diff(starts) - CHUNK / RECORDING_RATE


@pytest.mark.parametrize("drift", [0.0, 0.01, 0.10])
def test_caller_speech_has_no_gaps_and_stays_on_the_clock(tmp_path, monkeypatch, drift):
    levels = speech_and_pauses()
    chunks = caller_call(levels, drift=drift)
    starts = chunk_starts(record_left(tmp_path, monkeypatch, chunks), chunks)

    speech = np.array(levels) == SPEECH_LEVEL
    inside_speech = speech[1:] & speech[:-1]
    assert np.count_nonzero(silence_before(starts)[inside_speech] > 1e-6) == 0

    offsets = starts - np.array([at for at, _ in chunks])
    assert np.abs(offsets).max() <= 0.25 + 1e-3
    onsets = np.flatnonzero(speech[1:] & ~speech[:-1]) + 1
    assert len(onsets) == 8
    assert np.abs(offsets[onsets]).max() <= 0.05


def test_caller_offset_stays_bounded_when_speech_never_pauses(tmp_path, monkeypatch):
    chunks = caller_call([SPEECH_LEVEL] * 500, drift=0.10)  # 10 s, 1 s of drift
    starts = chunk_starts(record_left(tmp_path, monkeypatch, chunks), chunks)
    offsets = starts - np.array([at for at, _ in chunks])
    assert np.abs(offsets).max() <= 0.25 + 1e-3
    # Rare, large corrections instead of one per chunk.
    assert np.count_nonzero(silence_before(starts) > 1e-6) <= 4


def test_caller_dropout_stays_as_silence_at_its_true_position(tmp_path, monkeypatch):
    chunks = caller_call([SPEECH_LEVEL] * 200)
    del chunks[100:150]  # one second that never arrives
    starts = chunk_starts(record_left(tmp_path, monkeypatch, chunks), chunks)
    gaps = silence_before(starts)
    assert np.flatnonzero(gaps > 1e-6).tolist() == [99]
    assert gaps[99] == pytest.approx(1.0, abs=0.02)
    assert starts[100] == pytest.approx(chunks[100][0], abs=0.02)


# Chunk k is spoken at k * 0.02 s; each batch is (first chunk, last chunk, arrival).
STALLS = {
    "short": [(50, 58, 1.16)],
    "one second": [(50, 100, 2.0)],
    "1.8 s": [(50, 140, 2.8)],
    "split burst": [(50, 60, 2.0), (60, 115, 2.3)],
    "three in a row": [(50, 100, 2.0), (100, 150, 3.0), (150, 200, 4.0)],
}


@pytest.mark.parametrize("batches", STALLS.values(), ids=STALLS.keys())
def test_caller_audio_held_up_and_delivered_late_goes_where_it_was_spoken(
    tmp_path, monkeypatch, batches
):
    on_time = caller_call([SPEECH_LEVEL] * 300, jitter=0.0, start=0.0)
    chunks = held_up(on_time, *batches)
    starts = chunk_starts(record_left(tmp_path, monkeypatch, chunks), chunks)
    assert silence_before(starts).max() <= 1e-6
    assert np.abs(starts - np.array([at for at, _ in on_time])).max() <= 0.001


def test_first_caller_chunk_is_not_pulled_to_the_call_start(tmp_path, monkeypatch):
    chunks = caller_call([SPEECH_LEVEL] * 20, jitter=0.0, start=0.2)
    left = record_left(tmp_path, monkeypatch, chunks)
    starts = chunk_starts(left, chunks)
    assert starts[0] == pytest.approx(0.2, abs=0.001)
    assert starts[-1] + 0.02 == pytest.approx(0.6, abs=0.001)


def test_five_minute_call_with_small_drift_has_no_silence_inside_speech(tmp_path, monkeypatch):
    levels = speech_and_pauses(143)[:15_000]
    chunks = caller_call(levels, drift=0.001)
    starts = chunk_starts(record_left(tmp_path, monkeypatch, chunks), chunks)
    speech = np.array(levels) == SPEECH_LEVEL
    assert silence_before(starts)[speech[1:] & speech[:-1]].max() <= 1e-6
    assert np.abs(starts - np.array([at for at, _ in chunks])).max() <= 0.05


def test_caller_burst_at_call_start_loses_nothing(tmp_path, monkeypatch):
    chunks = [(0.0, pcm) for _, pcm in caller_call([SPEECH_LEVEL] * 10)]
    starts = chunk_starts(record_left(tmp_path, monkeypatch, chunks), chunks)
    assert starts[0] == 0.0
    assert silence_before(starts).max() <= 1e-6


def test_caller_audio_is_kept_whole_when_our_clock_runs_slow(tmp_path, monkeypatch):
    """More audio than clock time: nothing is dropped, so the channel runs late by the drift."""
    levels = speech_and_pauses()
    chunks = caller_call(levels, drift=-0.01)
    starts = chunk_starts(record_left(tmp_path, monkeypatch, chunks), chunks)
    assert silence_before(starts).max() <= 1e-6
    # The first chunk starts early by the drift within the lookahead, which offsets the rest.
    late_secs = 0.01 * (len(levels) * 0.02 - CALLER_LOOKAHEAD_SECS)
    assert starts[-1] - chunks[-1][0] == pytest.approx(late_secs, abs=0.01)


def test_agent_delivery_gap_stays_visible_and_counts_as_underrun(tmp_path, monkeypatch):
    s = make_session(tmp_path)
    rec = CallRecorder(s, recordings_dir=tmp_path / "rec")
    voiced = np.full(CHUNK, SPEECH_LEVEL, dtype=np.int16)
    for at in (1.0, 1.02, 1.24, 1.26):  # 200 ms stall, below the caller's hard limit
        rec.record_agent(at, voiced.tobytes(), RECORDING_RATE)
    monkeypatch.setattr(s, "elapsed", lambda: 1.5)
    wav_path, _, metrics = rec.save()
    with wave.open(str(wav_path), "rb") as wav:
        right = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")[1::2]
    gap = right[round(1.04 * RECORDING_RATE) : round(1.24 * RECORDING_RATE)]
    assert not gap.any()
    assert right[round(1.24 * RECORDING_RATE)] == SPEECH_LEVEL
    assert rec.underruns == [1.04]
    assert metrics["underruns"] == 1
