"""VO-12 bake-off candidates (b) Gemini Live direct tools and (c) Grok Voice 3.0.

100% offline: no network request or live provider call leaves the test process,
and every test isolates `app.config` from any developer `.env` file.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from pipecat.frames.frames import (
    FunctionCallsStartedFrame,
    TranscriptionFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.xai.realtime.llm import GrokRealtimeLLMService
from pipecat.turns.user_turn_strategies import ExternalUserTurnStrategies

from app import config, prompt, server, steady_clock, tools, voice
from app.voice import clips, common, gemini, grok
from app.voice.transcripts import Transcripts
from scripts import call_costs, voice_bench
from tests.session_fixtures import build_seeded_db, make_session, read_events


@pytest.fixture
def isolated_env(monkeypatch):
    """Isolate config from any local `.env` values."""
    monkeypatch.setattr(config, "VOICE", "cascade")
    monkeypatch.setattr(config, "CASCADE_TTS", "kokoro")
    monkeypatch.setattr(config, "GEMINI_MODE", "brain")
    monkeypatch.setattr(config, "GEMINI_MODEL", "gemini-3.8-live")
    monkeypatch.setattr(config, "GEMINI_VOICE", "Kore")
    monkeypatch.setattr(config, "GOOGLE_API_KEY", "AIzaTestFakeKey12345")
    monkeypatch.setattr(config, "ANTHROPIC_API_KEY", "sk-ant-test-key-12345")
    monkeypatch.setattr(config, "XAI_API_KEY", "xai-test-key-12345")
    monkeypatch.setattr(config, "GROK_MODEL", "grok-voice-latest")
    monkeypatch.setattr(config, "GROK_VOICE", "eve")
    monkeypatch.setattr(config, "XAI_REALTIME_URL", "wss://api.x.ai/v1/realtime")
    monkeypatch.setattr(config, "CLIPS_VOICE_SET", "")
    monkeypatch.setattr(config, "TURNSTILE_DISABLED", True)
    monkeypatch.setattr(config, "CALLS_PER_VISITOR_PER_DAY", 0)
    monkeypatch.setattr(config, "MAX_CONCURRENT_CALLS", 5)
    monkeypatch.setattr(config, "CONCURRENT_CALLS_PER_VISITOR", 2)
    monkeypatch.setattr(config, "CALL_ATTEMPTS_PER_MINUTE", 10)


# --- Candidate (b): Gemini Live with direct clinic tools --------------------


async def test_gemini_direct_wires_all_clinic_tools_without_ask_clinic(
    isolated_env, monkeypatch, tmp_path
):
    monkeypatch.setattr(config, "GEMINI_MODE", "direct")
    db = build_seeded_db(tmp_path)
    session = make_session(tmp_path, db_path=db, voice="gemini")

    # Direct mode uses the full receptionist prompt + spoken-reply rules, not voice_prompt.
    instructions = session.instructions()
    assert "# 9. SPOKEN REPLIES" in instructions
    assert "# 1. ROLE" in instructions
    assert "# YOUR ONE TOOL: ask_clinic" not in instructions

    service = gemini.make_llm(session)
    service._sync_registered_tool_handlers(None)
    expected_names = [spec["name"] for spec in tools.tools_for_session(session)]
    registered_names = [t.name for t in service._tools_from_init.standard_tools]
    assert registered_names == expected_names
    assert "ask_clinic" not in registered_names
    assert "ask_clinic" not in service._functions

    declarations = service.get_llm_adapter().from_standard_tools(service._tools_from_init)
    service._tag_tool_behaviors(declarations)
    decls = declarations[0]["function_declarations"]
    assert [d["name"] for d in decls] == expected_names
    assert all(d["behavior"] == "BLOCKING" for d in decls)

    # Verify code-enforced rules stay active through the registered direct handlers:
    # searching urgency without record_triage must refuse with triage_required.
    callback = AsyncMock()
    await service._functions["search_availability"].handler(
        SimpleNamespace(
            function_name="search_availability",
            tool_call_id="gem-tc-1",
            arguments={"treatment": "urgency"},
            result_callback=callback,
        )
    )
    res = callback.await_args.args[0]
    assert res["ok"] is False and res["error"] == "triage_required"
    assert not session.control.is_busy

    # Verify emergency red flag through record_triage triggers code-level escalation.
    session.control = SimpleNamespace(play=AsyncMock(), busy=session.control.busy)
    cb_triage = AsyncMock()
    await service._functions["record_triage"].handler(
        SimpleNamespace(
            function_name="record_triage",
            tool_call_id="gem-tc-2",
            arguments={
                "pain": True,
                "swelling": False,
                "fever": False,
                "breathing_difficulty": True,
                "trauma": False,
                "heavy_bleeding": False,
            },
            result_callback=cb_triage,
        )
    )
    triage_res = cb_triage.await_args.args[0]
    assert triage_res["ok"] is True
    assert triage_res["emergency_phrase_played"] is True
    assert triage_res["red_flags"] == ["red_flag_breathing"]
    session.control.play.assert_awaited_once_with("emergency")


async def test_gemini_direct_flushes_transcript_fragments_on_direct_tool_call(
    isolated_env, monkeypatch, tmp_path
):
    monkeypatch.setattr(config, "GEMINI_MODE", "direct")
    session = make_session(tmp_path, voice="gemini")
    obs = Transcripts(session)

    async def send(t, frame, direction=FrameDirection.DOWNSTREAM):
        session.elapsed = lambda: t
        await obs.on_push_frame(SimpleNamespace(frame=frame, first_push=True, direction=direction))

    await send(1.0, VADUserStartedSpeakingFrame())
    await send(1.5, TranscriptionFrame("Sí, por favor.", "", ""), FrameDirection.UPSTREAM)
    await send(1.8, VADUserStoppedSpeakingFrame(stop_secs=0.2))
    assert session.last_caller_text is None  # still settling

    await send(
        1.9,
        FunctionCallsStartedFrame(
            [SimpleNamespace(function_name="confirm_pending", tool_call_id="tc-1")]
        ),
    )
    assert session.last_caller_text is not None
    assert session.last_caller_text.text == "Sí, por favor."
    # Direct clinic tools must NOT emit ask_clinic_timing events.
    assert not any(e["kind"] == "ask_clinic_timing" for e in read_events(session))
    await obs.close()


def test_gemini_mode_validation_and_key_checks_never_leak_secrets(isolated_env, monkeypatch):
    monkeypatch.setattr(config, "GEMINI_MODE", "direct")
    monkeypatch.setattr(config, "ANTHROPIC_API_KEY", "")
    # Direct mode does not require ANTHROPIC_API_KEY.
    gemini.warm_up()

    monkeypatch.setattr(config, "GEMINI_MODE", "brain")
    with pytest.raises(ValueError, match="ANTHROPIC_API_KEY"):
        gemini.warm_up()

    monkeypatch.setattr(config, "GEMINI_MODE", "telepathy")
    with pytest.raises(ValueError, match="brain, direct"):
        gemini.warm_up()

    monkeypatch.setattr(config, "GEMINI_MODE", "direct")
    for bad_key in ("", "AIzaSecret\n", " AIzaSecret", "AIza Se cret", "AIzaSecret\t"):
        monkeypatch.setattr(config, "GOOGLE_API_KEY", bad_key)
        with pytest.raises(ValueError, match="GOOGLE_API_KEY") as exc:
            gemini.warm_up()
        assert "AIzaSecret" not in str(exc.value)


async def test_gemini_voice_config_and_health_report_mode(isolated_env, monkeypatch, tmp_path):
    monkeypatch.setattr(config, "VOICE", "gemini")
    monkeypatch.setattr(config, "GEMINI_MODE", "direct")
    h = await server.health()
    assert h["voice"] == "gemini"
    assert h["mode"] == "direct"
    assert h["s2s_model"] == "gemini-3.8-live"

    monkeypatch.setattr(gemini, "make_llm", Mock(side_effect=RuntimeError("offline")))
    session = make_session(tmp_path, voice="gemini")
    with pytest.raises(RuntimeError, match="offline"):
        await voice.run_call(Mock(), session)
    event = read_events(session)[-1]
    assert event["kind"] == "voice_config"
    assert event["voice"] == "gemini"
    assert event["mode"] == "direct"
    assert event["voice_set"] == "gemini-kore"


async def test_server_lifespan_checks_gemini_warm_up(isolated_env, monkeypatch):
    monkeypatch.setattr(config, "VOICE", "gemini")
    monkeypatch.setattr(config, "GEMINI_MODE", "invalid")
    monkeypatch.setattr(clips, "load", Mock())
    with pytest.raises(ValueError, match="GEMINI_MODE"):
        async with server.lifespan(server.app):
            pytest.fail("started with invalid GEMINI_MODE")


# --- Candidate (c): Grok Voice 3.0 (xAI) ------------------------------------


def test_grok_layer_registered_clips_and_steady_clock(isolated_env, monkeypatch):
    assert "grok" in voice.LAYERS
    assert voice.load("grok") is grok
    monkeypatch.setattr(config, "GROK_VOICE", "Ara")
    assert clips.active_set("grok") == "grok-ara"
    assert "pipecat.services.xai.realtime.llm" in steady_clock.MODULES


@pytest.mark.parametrize("key", ["", "xai-secret\n", " xai-secret", "xai-se cret", "xai-secret\t"])
def test_grok_warm_up_rejects_bad_keys_without_leaking(isolated_env, monkeypatch, key):
    monkeypatch.setattr(config, "XAI_API_KEY", key)
    with pytest.raises(ValueError, match="XAI_API_KEY") as exc:
        grok.warm_up()
    assert "secret" not in str(exc.value)


@pytest.mark.parametrize(
    "url",
    [
        "",
        "https://api.x.ai/v1/realtime",
        "wss://user:secretpass@api.x.ai/v1/realtime",
        "wss://api.x.ai/v1/realtime\n",
        "wss://",
    ],
)
def test_grok_warm_up_rejects_bad_endpoint_without_leaking(isolated_env, monkeypatch, url):
    monkeypatch.setattr(config, "XAI_REALTIME_URL", url)
    with pytest.raises(ValueError, match="XAI_REALTIME_URL") as exc:
        grok.warm_up()
    assert "secretpass" not in str(exc.value)


async def test_server_lifespan_checks_grok_key(isolated_env, monkeypatch):
    monkeypatch.setattr(config, "VOICE", "grok")
    monkeypatch.setattr(config, "XAI_API_KEY", "")
    monkeypatch.setattr(clips, "load", Mock())
    with pytest.raises(ValueError, match="XAI_API_KEY"):
        async with server.lifespan(server.app):
            pytest.fail("started without XAI_API_KEY")


async def test_grok_make_llm_configures_service_and_suppresses_auto_greeting(
    isolated_env, monkeypatch, tmp_path
):
    monkeypatch.setattr(config, "GROK_MODEL", "grok-voice-3")
    monkeypatch.setattr(config, "GROK_VOICE", "rex")
    monkeypatch.setattr(config, "XAI_REALTIME_URL", "wss://api.x.ai/v1/realtime")

    session = make_session(tmp_path, voice="grok")
    assert session.instructions() == prompt.voice_prompt("es", "the dental clinic")
    llm = grok.make_llm(session)

    assert isinstance(llm, GrokRealtimeLLMService)
    assert llm.api_key == "xai-test-key-12345"
    assert llm.base_url == "wss://api.x.ai/v1/realtime"
    assert llm._settings.model == "grok-voice-3"
    sp = llm._settings.session_properties
    assert sp.voice == "rex"
    assert sp.instructions == session.instructions()
    assert sp.turn_detection.type == "server_vad"
    assert sp.audio.input.format.rate == 16_000
    assert sp.audio.input.transcription.model == "grok-transcribe"
    assert sp.audio.output.format.rate == 24_000
    assert [t.name for t in sp.tools.standard_tools] == ["ask_clinic"]
    assert llm._websocket is None

    # Initial empty LLMContext (sent by common.run_pipeline on connect) must NOT call
    # _create_response(), so Grok never talks over the recorded greeting clip.
    llm._create_response = AsyncMock()
    llm._send_session_update = AsyncMock()
    llm._api_session_ready = True
    await llm._handle_context(grok.make_context(session), FrameDirection.DOWNSTREAM)
    llm._create_response.assert_not_awaited()
    llm._send_session_update.assert_awaited_once()
    assert llm._context is not None

    # Aggregator params reuse the shared S2S full-duplex configuration.
    params = grok.make_user_aggregator_params()
    assert isinstance(params.user_turn_strategies, ExternalUserTurnStrategies)
    assert params.user_turn_strategies.enable_interruptions is False
    assert params.vad_analyzer is not None


async def test_grok_logs_cumulative_live_seconds_and_redacts_secrets(
    isolated_env, monkeypatch, tmp_path
):
    session = make_session(tmp_path, voice="grok")
    llm = grok.make_llm(session)

    assert common.provider_name(llm) == "xai"
    assert "xai-mysecretkey999" not in common._redact_secrets("auth failed: xai-mysecretkey999")

    session.elapsed = lambda: 42.34
    llm._log_live_seconds()
    usage = [e for e in read_events(session) if e["kind"] == "usage"]
    assert len(usage) == 1
    assert usage[0]["service"] == "s2s"
    assert usage[0]["model"] == "grok-voice-latest"
    assert usage[0]["live_seconds"] == 42.3


async def test_grok_voice_config_and_health(isolated_env, monkeypatch, tmp_path):
    monkeypatch.setattr(config, "VOICE", "grok")
    monkeypatch.setattr(config, "GROK_MODEL", "grok-voice-latest")
    monkeypatch.setattr(config, "GROK_VOICE", "Sal")
    h = await server.health()
    assert h["voice"] == "grok"
    assert h["mode"] is None
    assert h["s2s_model"] == "grok-voice-latest"
    assert h["tts"] is None

    monkeypatch.setattr(grok, "make_llm", Mock(side_effect=RuntimeError("offline")))
    session = make_session(tmp_path, voice="grok")
    with pytest.raises(RuntimeError, match="offline"):
        await voice.run_call(Mock(), session)
    event = read_events(session)[-1]
    assert event["kind"] == "voice_config"
    assert event["voice"] == "grok"
    assert event["s2s"] == "grok-voice-latest"
    assert event["s2s_voice"] == "Sal"
    assert event["voice_set"] == "grok-sal"


async def test_grok_preserves_local_turns_for_brain_handoff(isolated_env, tmp_path):
    session = make_session(tmp_path, voice="grok")
    obs = Transcripts(session)
    brain = SimpleNamespace(
        ask=AsyncMock(return_value={"say": "Perfecto", "phrase": None}),
        undelivered=set(),
    )
    tool = common.ask_clinic_tool(session, brain)
    session.control.transcripts = obs

    async def send(t, frame, direction=FrameDirection.DOWNSTREAM):
        session.elapsed = lambda: t
        await obs.on_push_frame(SimpleNamespace(frame=frame, first_push=True, direction=direction))

    await send(1, VADUserStartedSpeakingFrame())
    await send(2, VADUserStoppedSpeakingFrame())
    await send(2.1, TranscriptionFrame("Soy nueva.", "", ""), FrameDirection.UPSTREAM)
    await send(3, VADUserStartedSpeakingFrame())
    await send(4, VADUserStoppedSpeakingFrame())
    await send(4.1, TranscriptionFrame("Laura Prado.", "", ""), FrameDirection.UPSTREAM)
    await send(
        4.2,
        FunctionCallsStartedFrame(
            [SimpleNamespace(function_name="ask_clinic", tool_call_id="gx-1")]
        ),
    )
    await tool.handler(
        SimpleNamespace(
            arguments={"language": "es", "request": "Laura Prado"},
            result_callback=AsyncMock(),
        )
    )
    assert json.loads(brain.ask.call_args.args[0]) == {
        "current_request": "Soy nueva. Laura Prado.",
        "voice_summary": "Laura Prado",
    }
    await obs.close()


# --- Pricing in call_costs.py and --max-usd in voice_bench.py ---------------


def _write_log(path, rows):
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def test_call_costs_prices_grok_and_separates_all_bakeoff_groups(tmp_path, capsys):
    assert call_costs.S2S_PER_MIN["grok-voice-latest"] == pytest.approx(0.08)
    assert call_costs.S2S_PER_MIN["grok-voice-3"] == pytest.approx(0.08)

    # (a) Gemini + brain
    a_log = _write_log(
        tmp_path / "a.jsonl",
        [
            {
                "t": 0,
                "kind": "voice_config",
                "voice": "gemini",
                "mode": "brain",
                "s2s": "gemini-3.8-live",
            },
            {"t": 60, "kind": "call_ended", "duration_secs": 60.0},
        ],
    )
    # (b) Gemini direct tools
    b_log = _write_log(
        tmp_path / "b.jsonl",
        [
            {
                "t": 0,
                "kind": "voice_config",
                "voice": "gemini",
                "mode": "direct",
                "s2s": "gemini-3.8-live",
            },
            {"t": 60, "kind": "call_ended", "duration_secs": 60.0},
        ],
    )
    # (c) Grok Voice 3.0 ($0.08/min): includes both live_seconds and non-billed token usage
    c_log = _write_log(
        tmp_path / "c.jsonl",
        [
            {"t": 0, "kind": "voice_config", "voice": "grok", "s2s": "grok-voice-latest"},
            {
                "t": 30,
                "kind": "usage",
                "service": "s2s",
                "model": "grok-voice-latest",
                "input_tokens": 500,
                "output_tokens": 200,
            },
            {
                "t": 45,
                "kind": "usage",
                "service": "s2s",
                "model": "grok-voice-latest",
                "live_seconds": 45.0,
            },
            {
                "t": 90,
                "kind": "usage",
                "service": "s2s",
                "model": "grok-voice-latest",
                "live_seconds": 90.0,
            },
            {"t": 90, "kind": "call_ended", "duration_secs": 90.0},
        ],
    )
    # (d) Cascade B2 ElevenLabs
    d_log = _write_log(
        tmp_path / "d.jsonl",
        [
            {
                "t": 0,
                "kind": "voice_config",
                "voice": "cascade",
                "stt": "flux-general-multi",
                "tts": "elevenlabs:eleven_flash_v2_5:voice1",
            },
            {"t": 60, "kind": "call_ended", "duration_secs": 60.0},
        ],
    )

    ra, rb, rc, rd = (call_costs.report(p) for p in (a_log, b_log, c_log, d_log))
    assert ra.label == "gemini:gemini-3.8-live"
    assert rb.label == "gemini:gemini-3.8-live+direct"
    assert rc.label == "grok:grok-voice-latest"
    assert rd.label == "cascade:flux-general-multi+elevenlabs"

    # Grok: 90s = 1.5 min * $0.08/min = $0.12, and token event must NOT flag unpriced.
    assert rc.s2s_usd == pytest.approx(0.12)
    assert rc.unpriced == set()
    assert rc.input_tokens == 500 and rc.output_tokens == 200

    # All four bake-off candidates appear as separate columns in group_table.
    table = "\n".join(call_costs.group_table([ra, rb, rc, rd]))
    for col in (ra.label, rb.label, rc.label, rd.label):
        assert col in table
    assert "incomplete total" not in table

    call_costs.main([str(c_log)])
    out = capsys.readouterr().out
    assert call_costs.S2S_PER_MIN_AS_OF in out
    assert "grok-voice-latest=$0.0800" in out


def test_voice_bench_max_usd_estimates_grok_and_gemini_modes(isolated_env):
    assert voice_bench.expected_usd({"voice": "grok", "s2s_model": "grok-voice-latest"}) == (
        pytest.approx(0.12)
    )
    assert voice_bench.expected_usd({"voice": "grok", "s2s_model": "grok-voice-3"}) == (
        pytest.approx(0.12)
    )
    # Fallback when server doesn't send s2s_model
    assert voice_bench.expected_usd({"voice": "grok"}) == pytest.approx(0.12)
    assert voice_bench.expected_usd({"voice": "gemini", "mode": "direct"}) == pytest.approx(0.05)
    assert voice_bench.expected_usd({"voice": "gemini", "mode": "brain"}) == pytest.approx(0.05)

    with pytest.raises(ValueError, match="No per-minute S2S price configured for 'grok-voice-99'"):
        voice_bench.expected_usd({"voice": "grok", "s2s_model": "grok-voice-99"})
