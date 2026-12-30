"""Option B2: the cascade speaking through ElevenLabs. Offline: no request leaves the test."""

import io
import json
import subprocess
import urllib.error
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import numpy as np
import pytest
from pipecat.frames.frames import MetricsFrame
from pipecat.metrics.metrics import TTSUsageMetricsData
from pipecat.services.elevenlabs.tts import ElevenLabsTTSService
from pipecat.services.kokoro.tts import KokoroTTSService

from app import config, server, voice
from app.voice import cascade, clips
from app.voice.clipgen import elevenlabs
from app.voice.common import UsageLogger
from scripts import call_costs, voice_bench
from scripts import clips as clips_script
from tests.session_fixtures import build_seeded_db, make_session, read_events


@pytest.fixture
def b2(monkeypatch):
    monkeypatch.setattr(config, "CASCADE_TTS", "elevenlabs")
    monkeypatch.setattr(config, "ELEVENLABS_API_KEY", "test-key")
    monkeypatch.setattr(config, "ELEVENLABS_VOICE_ID", "AbCdEf123")
    monkeypatch.setattr(config, "ELEVENLABS_MODEL", "eleven_flash_v2_5")
    monkeypatch.setattr(config, "CLIPS_VOICE_SET", "")


def test_make_tts_elevenlabs(b2):
    tts = cascade.make_tts()
    assert isinstance(tts, ElevenLabsTTSService)
    assert tts._settings.voice == "AbCdEf123"
    assert tts._settings.model == "eleven_flash_v2_5"
    # Unset, so Spanish and English replies are both read in their own language.
    assert not tts._settings.language
    assert "language_code=" not in tts._build_websocket_url()


async def test_elevenlabs_barge_in_closes_the_audio_context(b2):
    tts = cascade.make_tts()
    tts._close_context = AsyncMock()
    tts._reset_alignment_state = Mock()
    await tts.on_audio_context_interrupted("ctx-1")
    tts._close_context.assert_awaited_once_with("ctx-1")
    tts._reset_alignment_state.assert_called_once_with("ctx-1")


async def test_usage_logger_records_elevenlabs_characters(b2, tmp_path):
    session = make_session(tmp_path, voice="cascade")
    logger = UsageLogger(
        session, service="llm", model=config.ANTHROPIC_MODEL, tts_model=cascade.tts_price_model()
    )
    frame = MetricsFrame(
        data=[TTSUsageMetricsData(processor="elevenlabs", model="eleven_flash_v2_5", value=128)]
    )
    await logger.on_push_frame(SimpleNamespace(first_push=True, frame=frame))
    await logger.on_push_frame(SimpleNamespace(first_push=False, frame=frame))
    usage = [e for e in read_events(session) if e["kind"] == "usage"]
    assert len(usage) == 1
    assert usage[0]["service"] == "tts"
    assert usage[0]["model"] == "elevenlabs-eleven_flash_v2_5"
    assert usage[0]["characters"] == 128


def test_make_tts_kokoro_is_still_the_default(monkeypatch):
    monkeypatch.setattr(config, "CASCADE_TTS", "kokoro")
    monkeypatch.setattr(cascade, "KokoroTTSService", Mock(spec=KokoroTTSService))
    cascade.make_tts()
    cascade.KokoroTTSService.assert_called_once()
    assert cascade.tts_label() == f"kokoro:{config.KOKORO_VOICE}"
    assert cascade.tts_price_model() == "kokoro-local"


def test_make_tts_elevenlabs_needs_a_key(b2, monkeypatch):
    monkeypatch.setattr(config, "ELEVENLABS_API_KEY", "")
    with pytest.raises(ValueError, match="ELEVENLABS_API_KEY"):
        cascade.make_tts()


@pytest.mark.parametrize("key", ["", "sk_secret\n", " sk_secret", "sk_se cret", "sk_secret\t"])
def test_server_refuses_to_start_without_a_usable_key(b2, monkeypatch, key):
    monkeypatch.setattr(config, "ELEVENLABS_API_KEY", key)
    with pytest.raises(ValueError, match="ELEVENLABS_API_KEY") as exc:
        cascade.warm_up()
    assert "secret" not in str(exc.value)


async def test_server_start_checks_the_elevenlabs_key(b2, monkeypatch):
    monkeypatch.setattr(config, "VOICE", "cascade")
    monkeypatch.setattr(config, "ELEVENLABS_API_KEY", "")
    monkeypatch.setattr(config, "TURNSTILE_DISABLED", True)
    monkeypatch.setattr(config, "CALLS_PER_VISITOR_PER_DAY", 0)
    monkeypatch.setattr(config, "MAX_CONCURRENT_CALLS", 5)
    monkeypatch.setattr(config, "CONCURRENT_CALLS_PER_VISITOR", 2)
    monkeypatch.setattr(config, "CALL_ATTEMPTS_PER_MINUTE", 10)
    monkeypatch.setattr(clips, "load", Mock())
    with pytest.raises(ValueError, match="ELEVENLABS_API_KEY"):
        async with server.lifespan(server.app):
            pytest.fail("started without a key")


async def test_health_names_the_cascade_voice(b2, monkeypatch):
    monkeypatch.setattr(config, "VOICE", "cascade")
    h = await server.health()
    assert h["tts"] == "elevenlabs"
    assert h["tts_model"] == "elevenlabs-eleven_flash_v2_5"
    monkeypatch.setattr(config, "VOICE", "gemini")
    h = await server.health()
    assert h["tts"] is None
    assert h["tts_model"] is None


def test_unknown_tts_is_refused_at_warm_up(monkeypatch):
    monkeypatch.setattr(config, "CASCADE_TTS", "espeak")
    with pytest.raises(ValueError, match="kokoro, elevenlabs"):
        cascade.warm_up()


def test_warm_up_loads_nothing_for_elevenlabs(b2, monkeypatch):
    make = Mock()
    monkeypatch.setattr(cascade, "make_tts", make)
    cascade.warm_up()
    make.assert_not_called()


def test_clips_come_from_the_same_voice(b2):
    assert clips.active_set("cascade") == "elevenlabs-abcdef123"
    assert cascade.tts_label() == "elevenlabs:eleven_flash_v2_5:AbCdEf123"
    assert cascade.tts_price_model() == "elevenlabs-eleven_flash_v2_5"


async def test_voice_config_names_the_elevenlabs_voice(b2, monkeypatch, tmp_path):
    module = voice.load("cascade")
    # Stop at the first provider constructor, before any connection is opened.
    monkeypatch.setattr(module, "make_stt", Mock(side_effect=RuntimeError("offline")))
    session = make_session(tmp_path, voice="cascade")
    with pytest.raises(RuntimeError, match="offline"):
        await voice.run_call(Mock(), session)
    event = read_events(session)[-1]
    assert event["kind"] == "voice_config"
    assert event["voice_set"] == "elevenlabs-abcdef123"
    assert event["tts"] == "elevenlabs:eleven_flash_v2_5:AbCdEf123"


def test_cost_report_prices_elevenlabs_characters(tmp_path):
    path = tmp_path / "b2.jsonl"
    lines = [
        {"t": 0, "kind": "voice_config", "voice": "cascade", "stt": "flux-general-multi"},
        {
            "t": 5,
            "kind": "usage",
            "service": "tts",
            "model": "elevenlabs-eleven_flash_v2_5",
            "characters": 25_000,
        },
        {"t": 60, "kind": "call_ended", "duration_secs": 60.0},
    ]
    path.write_text("\n".join(json.dumps(x) for x in lines))
    r = call_costs.report(path)
    assert r.tts_usd == pytest.approx(25_000 * 40.0 / 1e6)
    assert not r.unpriced


def write_log(path, tts=None, usage=None):
    config_event = {"t": 0, "kind": "voice_config", "voice": "cascade", "stt": "flux-general-multi"}
    if tts:
        config_event["tts"] = tts
    lines = [config_event]
    if usage:
        lines.append(usage)
    lines.append({"t": 60, "kind": "call_ended", "duration_secs": 60.0})
    path.write_text("\n".join(json.dumps(x) for x in lines))
    return path


def test_cost_report_keeps_kokoro_and_elevenlabs_calls_apart(tmp_path, capsys):
    old = call_costs.report(write_log(tmp_path / "old.jsonl"))
    kokoro = call_costs.report(write_log(tmp_path / "k.jsonl", "kokoro:ef_dora"))
    b2 = call_costs.report(
        write_log(tmp_path / "e.jsonl", "elevenlabs:eleven_flash_v2_5:AbCdEf123")
    )
    # Logs from before B2 have no tts field: they spoke with Kokoro.
    assert old.label == kokoro.label == "cascade:flux-general-multi+kokoro"
    assert b2.label == "cascade:flux-general-multi+elevenlabs"
    table = "\n".join(call_costs.group_table([old, kokoro, b2]))
    assert "+kokoro" in table and "+elevenlabs" in table
    assert "incomplete total" not in table

    unpriced_path = write_log(
        tmp_path / "u.jsonl",
        "elevenlabs:eleven_v4_turbo:AbCdEf123",
        {
            "t": 5,
            "kind": "usage",
            "service": "tts",
            "model": "elevenlabs-eleven_v4_turbo",
            "characters": 500,
        },
    )
    unpriced_table = "\n".join(call_costs.group_table([call_costs.report(unpriced_path)]))
    assert " *" in unpriced_table
    assert "incomplete total (unpriced:" in unpriced_table
    assert "elevenlabs-eleven_v4_turbo" in unpriced_table

    call_costs.main([str(unpriced_path)])
    assert f"hosted TTS: {call_costs.TTS_PER_MCHAR_AS_OF}" in capsys.readouterr().out


def test_bench_cap_counts_hosted_speech(b2, monkeypatch):
    kokoro = voice_bench.expected_usd(
        {"voice": "cascade", "tts": "kokoro", "tts_model": "kokoro-local"}
    )
    b2_usd = voice_bench.expected_usd(
        {"voice": "cascade", "tts": "elevenlabs", "tts_model": "elevenlabs-eleven_flash_v2_5"}
    )
    assert kokoro == voice_bench.EXPECTED_USD_PER_CALL["cascade"]
    assert b2_usd == pytest.approx(kokoro + voice_bench.EXPECTED_TTS_CHARS_PER_CALL * 40.0 / 1e6)
    # Older server reporting only tts without tts_model falls back to config dynamically.
    assert voice_bench.expected_usd({"voice": "cascade", "tts": "elevenlabs"}) == pytest.approx(
        b2_usd
    )
    # A server older than this change reports no tts.
    assert voice_bench.expected_usd({"voice": "gemini"}) == 0.05
    # An unpriced hosted TTS model fails clearly instead of crashing with KeyError.
    monkeypatch.setattr(config, "ELEVENLABS_MODEL", "eleven_v4_turbo")
    with pytest.raises(
        ValueError, match="No TTS price configured for 'elevenlabs-eleven_v4_turbo'"
    ):
        voice_bench.expected_usd(
            {"voice": "cascade", "tts": "elevenlabs", "tts_model": "elevenlabs-eleven_v4_turbo"}
        )


def pcm(seconds=0.5, rate=24000):
    t = np.arange(int(seconds * rate)) / rate
    tone = 0.3 * np.sin(2 * np.pi * 220 * t)
    silence = np.zeros(rate // 5)
    return (np.concatenate([silence, tone, silence]) * 32767).astype("<i2").tobytes()


def test_to_wav_makes_a_clip_the_player_accepts():
    data = elevenlabs.to_wav(pcm())
    with wave.open(io.BytesIO(data), "rb") as wav:
        assert wav.getparams()[:3] == (1, 2, 24000)
        frames = wav.getnframes()
    # Leading silence trimmed to 40 ms; tone kept intact; whole 20 ms frames.
    assert frames % 480 == 0
    assert frames >= int(0.5 * 24000)
    assert frames < 0.2 * 24000 + 0.5 * 24000 + 4080 + 480


def test_to_wav_refuses_silence():
    with pytest.raises(ValueError, match="silence"):
        elevenlabs.to_wav(bytes(9600))


@pytest.mark.parametrize("lang,text", [("es", "Hola"), ("en", "Hello")])
def test_request_asks_for_24k_pcm_with_the_language(monkeypatch, lang, text):
    seen = {}

    class Response(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    def urlopen(req, timeout):
        seen.update(url=req.full_url, body=json.loads(req.data), key=req.headers["Xi-api-key"])
        return Response(b"\x00\x01")

    monkeypatch.setattr(elevenlabs.urllib.request, "urlopen", urlopen)
    assert elevenlabs.request(text, lang, "AbCdEf123", "eleven_flash_v2_5", "k") == b"\x00\x01"
    assert seen["url"].endswith("/AbCdEf123?output_format=pcm_24000")
    assert seen["body"] == {"text": text, "model_id": "eleven_flash_v2_5", "language_code": lang}
    assert seen["key"] == "k"


@pytest.mark.parametrize(
    "error",
    [
        urllib.error.HTTPError("https://x", 401, "Unauthorized", {"xi-api-key": "sk_secret"}, None),
        urllib.error.URLError("no route"),
    ],
)
def test_request_errors_never_carry_the_key(monkeypatch, error):
    def urlopen(req, timeout):
        raise error

    monkeypatch.setattr(elevenlabs.urllib.request, "urlopen", urlopen)
    with pytest.raises(RuntimeError) as exc:
        elevenlabs.request("Hola", "es", "AbCdEf123", "eleven_flash_v2_5", "sk_secret")
    assert "sk_secret" not in str(exc.value)
    assert exc.value.__cause__ is None and exc.value.__suppress_context__


def test_request_refuses_a_malformed_key_without_showing_it(monkeypatch):
    monkeypatch.setattr(elevenlabs.urllib.request, "urlopen", Mock())
    with pytest.raises(ValueError) as exc:
        elevenlabs.request("Hola", "es", "AbCdEf123", "eleven_flash_v2_5", "sk_secret\n")
    assert "sk_secret" not in str(exc.value)
    elevenlabs.urllib.request.urlopen.assert_not_called()


def test_generator_refuses_without_explicit_permission(b2, monkeypatch):
    request = Mock()
    monkeypatch.setattr(elevenlabs, "request", request)
    with pytest.raises(PermissionError, match="--paid"):
        elevenlabs.render("Hola", "es", "AbCdEf123")
    request.assert_not_called()


@pytest.mark.parametrize(
    "paid,expected",
    [("", False), ("0", False), ("false", False), ("yes", False), ("1 0", False), ("1", True)],
)
def test_make_clips_spends_only_with_paid_1(paid, expected):
    out = subprocess.run(
        ["make", "-n", "-s", "clips", "VOICE_SET=elevenlabs-x", f"PAID={paid}"],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert ("--paid" in out) is expected


@pytest.fixture
def clip_dir(b2, monkeypatch, tmp_path):
    monkeypatch.setattr(config, "CLINIC_DB", build_seeded_db(tmp_path))
    monkeypatch.setattr(clips, "DIRECTORY", tmp_path / "clips")
    clips.load.cache_clear()
    yield tmp_path / "clips" / "elevenlabs-abcdef123"
    clips.load.cache_clear()


def test_clips_script_without_spend_only_estimates(clip_dir, monkeypatch, capsys):
    render = Mock()
    monkeypatch.setattr(elevenlabs, "render", render)
    clips_script.main(["--voice-set", "elevenlabs-abcdef123"])
    render.assert_not_called()
    assert not clip_dir.exists()
    assert "Re-run with --paid" in capsys.readouterr().out


def fake_requests(monkeypatch, fail_after=None):
    calls = []

    def request(text, lang, voice_id, model, api_key):
        if fail_after is not None and len(calls) >= fail_after:
            raise RuntimeError("ElevenLabs refused the request: HTTP 500 Server Error")
        calls.append((text, lang, voice_id, model, api_key))
        return pcm()

    monkeypatch.setattr(elevenlabs, "request", request)
    return calls


def total_clips():
    return sum(len(texts) for texts in clips.PHRASES.values())


def test_clips_script_builds_a_loadable_elevenlabs_set(clip_dir, monkeypatch):
    calls = fake_requests(monkeypatch)
    clips_script.main(["--voice-set", "elevenlabs-abcdef123", "--paid"])
    assert len(calls) == total_clips()
    assert {c[2:] for c in calls} == {("AbCdEf123", "eleven_flash_v2_5", "test-key")}
    manifest = json.loads((clip_dir / "manifest.json").read_text())
    assert manifest["generator"] == "elevenlabs"
    assert manifest["voice"] == "AbCdEf123"
    assert len(clips.load("elevenlabs-abcdef123")) == total_clips()
    assert not clip_dir.with_name(clip_dir.name + ".partial").exists()


def test_a_rebuild_with_nothing_changed_pays_for_nothing(clip_dir, monkeypatch):
    fake_requests(monkeypatch)
    clips_script.main(["--voice-set", "elevenlabs-abcdef123", "--paid"])
    again = fake_requests(monkeypatch)
    clips_script.main(["--voice-set", "elevenlabs-abcdef123", "--paid"])
    assert again == []
    assert len(clips.load("elevenlabs-abcdef123")) == total_clips()


def test_case_differing_voice_ids_are_rejected_at_load_and_rebuilt(clip_dir, monkeypatch):
    fake_requests(monkeypatch)
    clips_script.main(["--voice-set", "elevenlabs-abcdef123", "--paid"])
    # Switch to a different voice whose ID differs only in case.
    monkeypatch.setattr(config, "ELEVENLABS_VOICE_ID", "abcdef123")
    clips.load.cache_clear()
    with pytest.raises(ValueError, match="AbCdEf123"):
        clips.load("elevenlabs-abcdef123")
    rebuilt = fake_requests(monkeypatch)
    clips_script.main(["--voice-set", "elevenlabs-abcdef123", "--paid"])
    assert len(rebuilt) == total_clips()
    assert len(clips.load("elevenlabs-abcdef123")) == total_clips()


def test_a_failed_rebuild_keeps_the_set_and_its_renders(clip_dir, monkeypatch, capsys):
    fake_requests(monkeypatch)
    clips_script.main(["--voice-set", "elevenlabs-abcdef123", "--paid"])
    before = {p.name: p.read_bytes() for p in clip_dir.iterdir()}
    # A new model forces a full re-render.
    monkeypatch.setattr(config, "ELEVENLABS_MODEL", "eleven_v4_turbo")
    fake_requests(monkeypatch, fail_after=3)
    with pytest.raises(RuntimeError, match="HTTP 500"):
        clips_script.main(["--voice-set", "elevenlabs-abcdef123", "--paid"])
    # The working set is untouched and still loads.
    assert {p.name: p.read_bytes() for p in clip_dir.iterdir()} == before
    clips.load.cache_clear()
    assert len(clips.load("elevenlabs-abcdef123")) == total_clips()
    # A stale file in .partial is pruned on success, and a second failure keeps earlier renders.
    partial = clip_dir.with_name(clip_dir.name + ".partial")
    (partial / "obsolete.es.wav").write_bytes(b"old")
    fake_requests(monkeypatch, fail_after=1)
    with pytest.raises(RuntimeError, match="HTTP 500"):
        clips_script.main(["--voice-set", "elevenlabs-abcdef123", "--paid"])
    # All four paid clips (3 from run 1 + 1 from run 2) are preserved in partial/manifest.json.
    capsys.readouterr()
    clips_script.main(["--voice-set", "elevenlabs-abcdef123"])
    assert f"Would generate {total_clips() - 4} of {total_clips()}" in capsys.readouterr().out
    retry = fake_requests(monkeypatch)
    clips_script.main(["--voice-set", "elevenlabs-abcdef123", "--paid"])
    assert len(retry) == total_clips() - 4
    assert not (clip_dir / "obsolete.es.wav").exists()
    assert json.loads((clip_dir / "manifest.json").read_text())["model"] == "eleven_v4_turbo"


def test_failed_validation_rolls_back_the_previous_set(clip_dir, monkeypatch):
    fake_requests(monkeypatch)
    clips_script.main(["--voice-set", "elevenlabs-abcdef123", "--paid"])
    before = {p.name: p.read_bytes() for p in clip_dir.iterdir()}
    monkeypatch.setattr(config, "ELEVENLABS_MODEL", "eleven_v4_turbo")
    fake_requests(monkeypatch)
    real_load = clips.load
    boom = Mock(side_effect=ValueError("corrupt wav"))
    boom.cache_clear = Mock()
    monkeypatch.setattr(clips, "load", boom)
    with pytest.raises(ValueError, match="corrupt wav"):
        clips_script.main(["--voice-set", "elevenlabs-abcdef123", "--paid"])
    # The old good set was restored and the bad candidate moved back to .partial.
    assert {p.name: p.read_bytes() for p in clip_dir.iterdir()} == before
    assert clip_dir.with_name(clip_dir.name + ".partial").is_dir()
    monkeypatch.setattr(clips, "load", real_load)
    clips.load.cache_clear()
    assert len(clips.load("elevenlabs-abcdef123")) == total_clips()


def test_clips_script_refuses_a_set_for_another_voice(clip_dir):
    with pytest.raises(SystemExit):
        clips_script.main(["--voice-set", "elevenlabs-someoneelse", "--paid"])


def test_clips_script_refuses_to_spend_without_a_key(clip_dir, monkeypatch):
    monkeypatch.setattr(config, "ELEVENLABS_API_KEY", "")
    with pytest.raises(SystemExit):
        clips_script.main(["--voice-set", "elevenlabs-abcdef123", "--paid"])
