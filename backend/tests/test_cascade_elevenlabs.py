"""Option B2: the cascade speaking through ElevenLabs. Offline: no request leaves the test."""

import io
import json
import wave
from unittest.mock import Mock

import numpy as np
import pytest
from pipecat.services.elevenlabs.tts import ElevenLabsTTSService
from pipecat.services.kokoro.tts import KokoroTTSService

from app import config, voice
from app.voice import cascade, clips
from app.voice.clipgen import elevenlabs
from scripts import call_costs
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
    # Leading silence trimmed to 40 ms; whole 20 ms frames.
    assert frames % 480 == 0
    assert frames < 0.2 * 24000 + 0.5 * 24000 + 4080 + 480


def test_to_wav_refuses_silence():
    with pytest.raises(ValueError, match="silence"):
        elevenlabs.to_wav(bytes(9600))


def test_request_asks_for_24k_pcm_with_the_language(monkeypatch):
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
    assert elevenlabs.request("Hola", "es", "AbCdEf123", "eleven_flash_v2_5", "k") == b"\x00\x01"
    assert seen["url"].endswith("/AbCdEf123?output_format=pcm_24000")
    assert seen["body"] == {"text": "Hola", "model_id": "eleven_flash_v2_5", "language_code": "es"}
    assert seen["key"] == "k"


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


def test_clips_script_builds_a_loadable_elevenlabs_set(clip_dir, monkeypatch):
    calls = []

    def request(text, lang, voice_id, model, api_key):
        calls.append((lang, voice_id, model, api_key))
        return pcm()

    monkeypatch.setattr(elevenlabs, "request", request)
    clips_script.main(["--voice-set", "elevenlabs-abcdef123", "--paid"])
    expected = sum(len(texts) for texts in clips.PHRASES.values())
    assert len(calls) == expected
    assert {c[1:] for c in calls} == {("AbCdEf123", "eleven_flash_v2_5", "test-key")}
    manifest = json.loads((clip_dir / "manifest.json").read_text())
    assert manifest["generator"] == "elevenlabs"
    assert manifest["voice"] == "AbCdEf123"
    assert len(clips.load("elevenlabs-abcdef123")) == expected


def test_clips_script_refuses_a_set_for_another_voice(clip_dir):
    with pytest.raises(SystemExit):
        clips_script.main(["--voice-set", "elevenlabs-someoneelse", "--paid"])


def test_clips_script_refuses_to_spend_without_a_key(clip_dir, monkeypatch):
    monkeypatch.setattr(config, "ELEVENLABS_API_KEY", "")
    with pytest.raises(SystemExit):
        clips_script.main(["--voice-set", "elevenlabs-abcdef123", "--paid"])
