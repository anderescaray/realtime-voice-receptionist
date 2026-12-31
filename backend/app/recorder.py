"""Stereo call recorder (24 kHz PCM16 WAV), timing JSON and audio metrics (contracts §9)."""

from __future__ import annotations

import asyncio
import json
import math
import os
import tempfile
import wave
from pathlib import Path
from typing import Any

import numpy as np
from pipecat.frames.frames import (
    BotStoppedSpeakingFrame,
    InputAudioRawFrame,
    OutputAudioRawFrame,
    TTSStoppedFrame,
)
from pipecat.observers.base_observer import BaseObserver, FramePushed
from pipecat.processors.frame_processor import FrameDirection
from pipecat.transports.base_input import BaseInputTransport
from pipecat.transports.base_output import BaseOutputTransport

from app import config
from app.latency_report import OVERLAP_SECS, pct
from app.session import CallSession

RECORDING_RATE = 24_000
VOICED_RMS = 300.0
FRAME_MS = 20
MIN_SPEECH_SECS = 0.04
MERGE_GAP_SECS = 0.30
UNDERRUN_GAP_SECS = 0.10
DEAD_AIR_GAP_SECS = 3.0

# Caller chunk placement (contracts §9.1).
# Lag repaid in front of a quiet chunk: one 20 ms chunk, so ordinary jitter moves nothing and
# the next speech onset still lands well within 50 ms of its true time.
CALLER_SOFT_LAG_SECS = 0.02
# Lag repaid even in front of speech: well above network and event-loop jitter, so more than
# this is a real interruption. It is also the most a chunk may sit ahead of its spoken time.
CALLER_HARD_LAG_SECS = 0.25
# How far ahead to look for held-up audio, which may be released in several batches. Long enough
# to see a split burst whole, short enough that a clock 0.1% slow shifts a chunk by only 2 ms.
CALLER_LOOKAHEAD_SECS = 2.0


def to_mono_24k(audio: bytes, sample_rate: int, num_channels: int = 1) -> np.ndarray:
    """Convert raw PCM16 little-endian audio of any rate/channels to mono 24 kHz int16."""
    if not audio or sample_rate <= 0 or num_channels <= 0:
        return np.zeros(0, dtype=np.int16)
    usable = len(audio) - (len(audio) % (2 * num_channels))
    if usable <= 0:
        return np.zeros(0, dtype=np.int16)
    pcm = np.frombuffer(audio[:usable], dtype="<i2")
    if num_channels > 1:
        pcm = pcm.reshape(-1, num_channels).mean(axis=1).astype(np.int16)
    if sample_rate == RECORDING_RATE or not len(pcm):
        return pcm.copy()
    target_len = max(1, round(len(pcm) * RECORDING_RATE / sample_rate))
    positions = np.arange(target_len, dtype=np.float64) * (sample_rate / RECORDING_RATE)
    # Clamp positions so interpolation never extrapolates past the last sample.
    positions = np.minimum(positions, len(pcm) - 1)
    resampled = np.interp(positions, np.arange(len(pcm), dtype=np.float64), pcm.astype(np.float64))
    return np.clip(np.rint(resampled), -32768, 32767).astype(np.int16)


def lay_out_timeline(
    chunks: list[tuple[float, np.ndarray]],
    *,
    rate: int = RECORDING_RATE,
    duration_secs: float = 0.0,
) -> np.ndarray:
    """Place mono int16 chunks on a timeline anchored at sample 0 = t 0.0 (`call_started`).

    A chunk arriving early (jitter or burst) follows the previous chunk instead of
    overwriting it; silence gaps between chunks are preserved at their true timing.
    """
    placed: list[tuple[int, np.ndarray]] = []
    end = 0
    for at, pcm in chunks:
        if not len(pcm):
            continue
        start = max(round(at * rate), 0)
        if start < end:
            start = end
        placed.append((start, pcm))
        end = start + len(pcm)
    min_samples = max(0, round(max(duration_secs, 0.0) * rate))
    total = max(end, min_samples)
    out = np.zeros(total, dtype=np.int16)
    for start, pcm in placed:
        out[start : start + len(pcm)] = pcm
    return out


def _rms(pcm: np.ndarray) -> float:
    return float(np.sqrt(np.mean(pcm.astype(np.float64) ** 2)))


def place_caller_chunks(
    chunks: list[tuple[float, np.ndarray]], *, rate: int = RECORDING_RATE
) -> list[tuple[float, np.ndarray]]:
    """Re-time caller chunks so a continuous microphone stream stays continuous.

    Arrival times carry jitter and the drift between the microphone's clock and ours, so placing
    each chunk at its arrival cuts tiny gaps into speech. Chunks go back to back instead, and
    the lag this builds up becomes silence only before a quiet chunk, where it cannot be heard,
    or once it exceeds the hard limit: the stream stopped, or drift met no pause for that long.
    """
    chunks = [(at, pcm) for at, pcm in chunks if len(pcm)]
    if not chunks:
        return []
    arrivals = np.array([at for at, _ in chunks]) * rate
    lengths = np.array([len(pcm) for _, pcm in chunks])
    queued = np.cumsum(lengths) - lengths  # samples ahead of each chunk
    origins = arrivals - queued  # where the stream would have to start for each to be on time
    window_ends = np.searchsorted(arrivals, arrivals + CALLER_LOOKAHEAD_SECS * rate, side="right")

    placed: list[tuple[float, np.ndarray]] = []
    end = 0
    for i, (_, pcm) in enumerate(chunks):
        # A chunk was spoken before the ones behind it, so its spoken time is early enough for
        # all of them to fit before they arrive. For audio on time that is its own arrival.
        spoken = max(0, round(float(np.min(origins[i : window_ends[i]])) + int(queued[i])))
        lag = spoken - end
        quiet = _rms(pcm) < VOICED_RMS
        limit = CALLER_SOFT_LAG_SECS if quiet else CALLER_HARD_LAG_SECS
        # The first chunk has nothing to follow, so it always starts at its spoken time.
        start = spoken if i == 0 or lag > limit * rate else end
        placed.append((start / rate, pcm))
        end = start + len(pcm)
    return placed


def detect_speech_segments(
    pcm: np.ndarray,
    *,
    rate: int = RECORDING_RATE,
    rms_threshold: float = VOICED_RMS,
    frame_ms: int = FRAME_MS,
    merge_gap_secs: float = MERGE_GAP_SECS,
    min_speech_secs: float = MIN_SPEECH_SECS,
) -> list[list[float]]:
    """Extract `[start, end]` voiced segments in seconds from mono int16 audio."""
    if not len(pcm) or rate <= 0:
        return []
    frame_len = max(1, round(rate * frame_ms / 1000))
    n_full = len(pcm) // frame_len
    rem = len(pcm) % frame_len
    n_frames = n_full + (1 if rem else 0)
    voiced = np.zeros(n_frames, dtype=bool)
    if n_full:
        blocks = pcm[: n_full * frame_len].reshape(n_full, frame_len).astype(np.float64)
        rms_full = np.sqrt(np.mean(blocks * blocks, axis=1))
        voiced[:n_full] = rms_full >= rms_threshold
    if rem:
        tail = pcm[n_full * frame_len :].astype(np.float64)
        voiced[n_full] = float(np.sqrt(np.mean(tail * tail))) >= rms_threshold

    raw: list[list[float]] = []
    in_seg = False
    seg_start = 0
    for idx, is_v in enumerate(voiced):
        if is_v and not in_seg:
            seg_start = idx
            in_seg = True
        elif not is_v and in_seg:
            raw.append([seg_start * frame_len / rate, min(len(pcm), idx * frame_len) / rate])
            in_seg = False
    if in_seg:
        raw.append([seg_start * frame_len / rate, len(pcm) / rate])

    if not raw:
        return []

    merged: list[list[float]] = [raw[0]]
    for start, end in raw[1:]:
        if start - merged[-1][1] <= merge_gap_secs:
            merged[-1][1] = end
        else:
            merged.append([start, end])

    return [[round(s, 3), round(e, 3)] for s, e in merged if (e - s) >= min_speech_secs]


def write_stereo_wav(
    path: Path, left: np.ndarray, right: np.ndarray, *, rate: int = RECORDING_RATE
) -> float:
    """Write a 2-channel 16-bit PCM WAV atomically (left=caller, right=agent)."""
    n = max(len(left), len(right))
    stereo = np.zeros((n, 2), dtype="<i2")
    if len(left):
        stereo[: len(left), 0] = left
    if len(right):
        stereo[: len(right), 1] = right

    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.stem}.", suffix=".wav.tmp")
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        with wave.open(str(tmp_path), "wb") as wav:
            wav.setnchannels(2)
            wav.setsampwidth(2)
            wav.setframerate(rate)
            wav.writeframes(stereo.tobytes())
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return round(n / rate, 3)


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.stem}.", suffix=".json.tmp")
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        tmp_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _finite_nonneg(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    f = float(value)
    return f if math.isfinite(f) and f >= 0.0 else None


def parse_segments(raw: Any) -> list[tuple[float, float]]:
    if not isinstance(raw, list):
        return []
    out: list[tuple[float, float]] = []
    for seg in raw:
        if not isinstance(seg, (list, tuple)) or len(seg) != 2:
            continue
        start = _finite_nonneg(seg[0])
        end = _finite_nonneg(seg[1])
        if start is not None and end is not None and end > start:
            out.append((start, end))
    out.sort()
    return out


def _merge_intervals(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    if not intervals:
        return []
    ordered = sorted(intervals)
    merged = [ordered[0]]
    for start, end in ordered[1:]:
        prev_s, prev_e = merged[-1]
        if start <= prev_e:
            merged[-1] = (prev_s, max(prev_e, end))
        else:
            merged.append((start, end))
    return merged


def _compute_dead_air(
    caller: list[tuple[float, float]],
    agent: list[tuple[float, float]],
    total_secs: float,
) -> float:
    """Sum all silence gaps strictly over 3.0 s with nobody speaking (§9.3)."""
    if total_secs <= DEAD_AIR_GAP_SECS:
        return 0.0
    speech = [
        (max(0.0, s), min(total_secs, e))
        for s, e in (*caller, *agent)
        if e > 0.0 and s < total_secs and e > s
    ]
    merged = _merge_intervals(speech)
    if not merged:
        return round(total_secs, 3)

    dead_air = 0.0
    cursor = 0.0
    for start, end in merged:
        gap = start - cursor
        if gap > DEAD_AIR_GAP_SECS:
            dead_air += gap
        cursor = max(cursor, end)
    tail = total_secs - cursor
    if tail > DEAD_AIR_GAP_SECS:
        dead_air += tail
    return round(dead_air, 3)


def reply_delays(
    caller: list[tuple[float, float]], agent: list[tuple[float, float]]
) -> list[float]:
    """Seconds from each caller turn's end to the agent's reply; under OVERLAP_SECS = overlapped.

    Caller turns with no agent speech starting before the next one are left out (§9.3, §13).
    """
    delays: list[float] = []
    for idx, (c_start, c_end) in enumerate(caller):
        next_c_start = caller[idx + 1][0] if idx + 1 < len(caller) else float("inf")
        reply_start = next((a_start for a_start, _ in agent if a_start > c_start), None)
        if reply_start is not None and reply_start < next_c_start:
            delays.append(reply_start - c_end)
    return delays


def yield_times(caller: list[tuple[float, float]], agent: list[tuple[float, float]]) -> list[float]:
    """Seconds the agent kept talking after each caller turn that started over it (§9.3)."""
    out: list[float] = []
    for c_start, _c_end in caller:
        a_end = next((e for s, e in agent if s <= c_start < e), None)
        if a_end is not None:
            out.append(a_end - c_start)
    return out


def compute_audio_metrics(
    timing: dict[str, Any],
    events: list[dict[str, Any]],
    *,
    duration_secs: float | None = None,
) -> dict[str, Any]:
    """Compute the post-call `audio_metrics` event payload (contracts §9.3, §13)."""
    caller = parse_segments(timing.get("caller"))
    agent = parse_segments(timing.get("agent"))

    # Greeting latency: prefer logged `greeting_latency`, else first agent speech onset.
    greeting_secs: float | None = None
    for ev in events:
        if ev.get("kind") == "greeting_latency":
            val = _finite_nonneg(ev.get("secs"))
            if val is not None:
                greeting_secs = round(val, 3)
                break
    if greeting_secs is None and agent:
        greeting_secs = round(agent[0][0], 3)

    # Response latency and overlap on caller speech turns (§9.3, §13).
    delays = reply_delays(caller, agent)
    answered_latencies_ms = [d * 1000.0 for d in delays if d >= OVERLAP_SECS]
    overlapped_turns = len(delays) - len(answered_latencies_ms)

    answered_turns = len(answered_latencies_ms)
    denom = answered_turns + overlapped_turns
    overlap_rate = round(overlapped_turns / denom, 4) if denom > 0 else None
    latency_p50_ms = round(pct(answered_latencies_ms, 50), 1) if answered_latencies_ms else None
    latency_p90_ms = round(pct(answered_latencies_ms, 90), 1) if answered_latencies_ms else None

    # Barge-ins and yield time (caller starts over ongoing agent speech -> agent stops).
    yields_ms = [y * 1000.0 for y in yield_times(caller, agent)]
    barge_ins = len(yields_ms)
    yield_p50_ms = round(pct(yields_ms, 50), 1) if yields_ms else None

    # Event-derived counts, including deduplicated `unanswered_turns` (§9.3, CO-01).
    guard_firings = 0
    skipped_turns = 0
    echo_transcripts = 0
    transcripts_missing = 0
    unanswered_ids: set[Any] = set()
    anon_counter = 0

    for ev in events:
        kind = ev.get("kind")
        if kind == "silence_guard_fired":
            guard_firings += 1
            turn_id = ev.get("turn")
            if isinstance(turn_id, (int, str)) and not isinstance(turn_id, bool):
                unanswered_ids.add(turn_id)
            else:
                anon_counter += 1
                unanswered_ids.add(("anon_guard", anon_counter))
        elif kind == "turn_skipped":
            skipped_turns += 1
            turn_id = ev.get("turn")
            if isinstance(turn_id, (int, str)) and not isinstance(turn_id, bool):
                unanswered_ids.add(turn_id)
            else:
                anon_counter += 1
                unanswered_ids.add(("anon_skip", anon_counter))
        elif kind == "transcript" and ev.get("role") == "caller" and ev.get("echo") is True:
            echo_transcripts += 1
        elif kind == "transcript_missing":
            transcripts_missing += 1

    # Determine call timeline length for dead-air computation.
    candidates = [0.0]
    dur_val = _finite_nonneg(duration_secs)
    if dur_val is not None:
        candidates.append(dur_val)
    if caller:
        candidates.append(max(e for _, e in caller))
    if agent:
        candidates.append(max(e for _, e in agent))
    for ev in events:
        if ev.get("kind") == "call_ended":
            dur = _finite_nonneg(ev.get("duration_secs"))
            if dur is not None:
                candidates.append(dur)
        t_val = _finite_nonneg(ev.get("t"))
        if t_val is not None:
            candidates.append(t_val)
    total_secs = max(candidates)

    underruns_raw = timing.get("underruns")
    underrun_count = len(underruns_raw) if isinstance(underruns_raw, list) else 0

    return {
        "greeting_secs": greeting_secs,
        "turns": len(caller),
        "answered_turns": answered_turns,
        "overlapped_turns": overlapped_turns,
        "overlap_rate": overlap_rate,
        "unanswered_turns": len(unanswered_ids),
        "latency_p50_ms": latency_p50_ms,
        "latency_p90_ms": latency_p90_ms,
        "skipped_turns": skipped_turns,
        "guard_firings": guard_firings,
        "dead_air_secs": _compute_dead_air(caller, agent, total_secs),
        "barge_ins": barge_ins,
        "yield_p50_ms": yield_p50_ms,
        "underruns": underrun_count,
        "echo_transcripts": echo_transcripts,
        "transcripts_missing": transcripts_missing,
    }


def _read_log_events(log_path: Path) -> list[dict[str, Any]]:
    if not log_path.is_file():
        return []
    events: list[dict[str, Any]] = []
    for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except ValueError:
            continue
        if isinstance(obj, dict):
            events.append(obj)
    return events


class CallRecorder(BaseObserver):
    """Transport-level stereo recorder shared across every voice layer (contracts §9.1)."""

    def __init__(
        self,
        session: CallSession,
        *,
        input_transport: Any = None,
        output_transport: Any = None,
        recordings_dir: Path | None = None,
    ) -> None:
        super().__init__()
        self.session = session
        self._input_transport = input_transport
        self._output_transport = output_transport
        self._recordings_dir = (
            Path(recordings_dir) if recordings_dir is not None else config.RECORDINGS_DIR
        )
        self.caller_chunks: list[tuple[float, np.ndarray]] = []
        self.agent_chunks: list[tuple[float, np.ndarray]] = []
        self.underruns: list[float] = []
        self._agent_delivery_end: float | None = None
        self._saved: bool = False

    @property
    def has_audio(self) -> bool:
        return bool(self.caller_chunks or self.agent_chunks)

    def _is_input_source(self, source: Any) -> bool:
        if self._input_transport is not None:
            return source is self._input_transport
        return isinstance(source, BaseInputTransport)

    def _is_output_source(self, source: Any) -> bool:
        if self._output_transport is not None:
            return source is self._output_transport
        return isinstance(source, BaseOutputTransport)

    def record_caller(
        self, at: float, audio: bytes, sample_rate: int, num_channels: int = 1
    ) -> None:
        if self._saved:
            return
        pcm = to_mono_24k(audio, sample_rate, num_channels)
        if len(pcm):
            self.caller_chunks.append((at, pcm))

    def record_agent(
        self, at: float, audio: bytes, sample_rate: int, num_channels: int = 1
    ) -> None:
        """Record an outgoing agent chunk and flag transport delivery gaps (> 100 ms)."""
        if self._saved:
            return
        pcm = to_mono_24k(audio, sample_rate, num_channels)
        if not len(pcm):
            return
        self.agent_chunks.append((at, pcm))
        chunk_end = at + len(pcm) / RECORDING_RATE
        if self._agent_delivery_end is not None:
            if at - self._agent_delivery_end > UNDERRUN_GAP_SECS:
                self.underruns.append(round(self._agent_delivery_end, 3))
            self._agent_delivery_end = max(self._agent_delivery_end, chunk_end)
        else:
            # Start delivery tracking once voiced audio starts leaving the transport.
            if _rms(pcm) >= VOICED_RMS:
                self._agent_delivery_end = chunk_end

    async def on_push_frame(self, data: FramePushed) -> None:
        if self._saved or data.direction != FrameDirection.DOWNSTREAM:
            return
        frame = data.frame
        if isinstance(frame, (BotStoppedSpeakingFrame, TTSStoppedFrame)):
            if self._is_output_source(data.source):
                self._agent_delivery_end = None
            return
        if isinstance(frame, InputAudioRawFrame) and self._is_input_source(data.source):
            self.record_caller(
                self.session.elapsed(), frame.audio, frame.sample_rate, frame.num_channels
            )
        elif isinstance(frame, OutputAudioRawFrame) and self._is_output_source(data.source):
            self.record_agent(
                self.session.elapsed(), frame.audio, frame.sample_rate, frame.num_channels
            )

    def _write_artifacts(
        self,
        duration_secs: float,
        caller_chunks: list[tuple[float, np.ndarray]],
        agent_chunks: list[tuple[float, np.ndarray]],
        underruns: list[float],
    ) -> tuple[Path, Path, float, dict[str, Any]]:
        left = lay_out_timeline(
            place_caller_chunks(caller_chunks), rate=RECORDING_RATE, duration_secs=duration_secs
        )
        # The agent is paced by our own output on this clock and catches up after a late chunk,
        # so its lateness never adds up, and a gap here is a delivery gap worth seeing.
        right = lay_out_timeline(agent_chunks, rate=RECORDING_RATE, duration_secs=duration_secs)
        wav_path = self._recordings_dir / f"{self.session.call_id}.wav"
        timing_path = self._recordings_dir / f"{self.session.call_id}.timing.json"

        wav_secs = write_stereo_wav(wav_path, left, right, rate=RECORDING_RATE)
        timing: dict[str, Any] = {
            "rate": RECORDING_RATE,
            "caller": detect_speech_segments(left, rate=RECORDING_RATE),
            "agent": detect_speech_segments(right, rate=RECORDING_RATE),
            "underruns": sorted(underruns),
        }
        _write_json_atomic(timing_path, timing)
        return wav_path, timing_path, wav_secs, timing

    def _log_path_value(self, wav_path: Path) -> str:
        try:
            return wav_path.resolve().relative_to(config.ROOT.resolve()).as_posix()
        except ValueError:
            return wav_path.as_posix()

    def _log_results(
        self, wav_path: Path, wav_secs: float, timing: dict[str, Any]
    ) -> dict[str, Any]:
        self.session.log(
            "recording_saved",
            path=self._log_path_value(wav_path),
            secs=wav_secs,
            rate=RECORDING_RATE,
        )
        events = _read_log_events(self.session.log_path)
        metrics = compute_audio_metrics(timing, events, duration_secs=wav_secs)
        self.session.log("audio_metrics", **metrics)
        return metrics

    def save(self) -> tuple[Path, Path, dict[str, Any]] | None:
        """Write WAV + timing.json and log `recording_saved` and `audio_metrics` once."""
        if self._saved:
            return None
        self._saved = True
        duration_secs = round(max(0.0, self.session.elapsed()), 3)
        wav_path, timing_path, wav_secs, timing = self._write_artifacts(
            duration_secs,
            list(self.caller_chunks),
            list(self.agent_chunks),
            list(self.underruns),
        )
        metrics = self._log_results(wav_path, wav_secs, timing)
        return wav_path, timing_path, metrics

    async def save_async(self) -> tuple[Path, Path, dict[str, Any]] | None:
        """Offload WAV/JSON writes to a worker thread, then log on the event loop."""
        if self._saved:
            return None
        self._saved = True
        duration_secs = round(max(0.0, self.session.elapsed()), 3)
        caller_snap = list(self.caller_chunks)
        agent_snap = list(self.agent_chunks)
        underrun_snap = list(self.underruns)
        wav_path, timing_path, wav_secs, timing = await asyncio.to_thread(
            self._write_artifacts, duration_secs, caller_snap, agent_snap, underrun_snap
        )
        metrics = self._log_results(wav_path, wav_secs, timing)
        return wav_path, timing_path, metrics
