from types import SimpleNamespace
from unittest.mock import ANY, AsyncMock, Mock

import pytest

from app import admission, config, server, voice
from app.voice import none
from tests.session_fixtures import make_session, read_events


@pytest.mark.parametrize(
    "data,expected",
    [
        ({"language": "en"}, "en"),
        ({"language": "es"}, "es"),
        ({"language": ["en"]}, "es"),
        ({"language": "fr"}, "es"),
        ("en", "es"),
        (None, "es"),
    ],
)
async def test_offer_language(monkeypatch, tmp_path, data, expected):
    async def accept(request, start):
        await start(SimpleNamespace(pc_id="peer"))
        return {"pc_id": "peer"}

    session = make_session(tmp_path)
    start = Mock(return_value=session)
    monkeypatch.setattr(server.CallSession, "start", start)
    monkeypatch.setattr(server.webrtc, "handle_web_request", accept)
    monkeypatch.setattr(server, "run_call", AsyncMock())
    monkeypatch.setattr(server, "ACTIVE", {})
    monkeypatch.setattr(server, "VISITORS", {})
    monkeypatch.setattr(server, "limit", admission.DailyLimit())
    monkeypatch.setattr(server, "attempts", admission.AttemptLimit())
    monkeypatch.setattr(config, "TURNSTILE_DISABLED", True)
    request = Mock(client=SimpleNamespace(host="192.0.2.1"))
    body = {"sdp": "fake", "type": "offer"}
    if data is not None:
        body["request_data"] = data
    assert (await server.offer(body, request))["call_id"] == session.call_id
    start.assert_called_once_with(now=ANY, voice=config.VOICE, channel="browser", language=expected)


async def test_startup(monkeypatch):
    monkeypatch.setattr(config, "VOICE", "bad")
    with pytest.raises(ValueError, match=", ".join(voice.LAYERS)):
        async with server.lifespan(server.app):
            pytest.fail("unknown voice accepted")


async def test_none(monkeypatch, tmp_path):
    session = make_session(tmp_path, voice="none")
    handlers = {}
    transport = Mock()

    def register(name):
        def save(fn):
            handlers[name] = fn
            return fn

        return save

    transport.event_handler = register
    worker = AsyncMock()
    runner = AsyncMock()

    async def run():
        await handlers["on_client_disconnected"](transport, None)

    runner.run.side_effect = run
    monkeypatch.setattr(none, "Pipeline", Mock())
    monkeypatch.setattr(none, "PipelineWorker", Mock(return_value=worker))
    monkeypatch.setattr(none, "WorkerRunner", Mock(return_value=runner))
    monkeypatch.setattr(config, "VOICE", "none")
    await voice.run_call(transport, session)
    worker.cancel.assert_awaited_once()
    assert [e["kind"] for e in read_events(session)] == ["call_started", "caller_hung_up"]


@pytest.mark.parametrize(
    "layer,setting,factory,prefix",
    [
        ("openai", "OPENAI_VOICE", "make_llm", "openai"),
        ("gemini", "GEMINI_VOICE", "make_llm", "gemini"),
        ("grok", "GROK_VOICE", "make_llm", "grok"),
        ("cascade", "KOKORO_VOICE", "make_stt", "kokoro"),
    ],
)
async def test_voice_config(monkeypatch, tmp_path, layer, setting, factory, prefix):
    module = voice.load(layer)
    monkeypatch.setattr(config, "CASCADE_TTS", "kokoro")
    monkeypatch.setattr(config, "GEMINI_MODE", "brain")
    monkeypatch.setattr(config, "CLIPS_VOICE_SET", "")
    monkeypatch.setattr(config, setting, "TestVoice")
    # Stop at the first provider constructor, before any model or audio is loaded.
    monkeypatch.setattr(module, factory, Mock(side_effect=RuntimeError("offline")))
    session = make_session(tmp_path, voice=layer)
    with pytest.raises(RuntimeError, match="offline"):
        await voice.run_call(Mock(), session)
    event = read_events(session)[-1]
    assert event["kind"] == "voice_config"
    assert event["voice_set"] == f"{prefix}-testvoice"
