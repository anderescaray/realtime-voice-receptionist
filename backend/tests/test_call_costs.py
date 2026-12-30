"""Offline tests for OP-03 cost per call (agent, eval caller, assumed prices, VO-04 logs)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app import config
from evals.models import AnthropicModel
from evals.scenarios import load_scenarios
from evals.simulator import events, seed_database, simulate
from scripts import call_costs


def write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def test_agent_and_eval_caller_costs_are_reported_separately(tmp_path, capsys):
    # Two eval calls with brain usage (Haiku) and eval caller usage (Sonnet), including a 0s call.
    write_jsonl(
        tmp_path / "eval00000001.jsonl",
        [
            {"t": 0.0, "kind": "call_started", "schema": 1, "channel": "eval", "voice": "none"},
            {
                "t": 0.1,
                "kind": "usage",
                "service": "brain",
                "model": "claude-haiku-5-5",
                "input_tokens": 100_000,
                "output_tokens": 10_000,
                "cache_read_tokens": 50_000,
                "cache_write_tokens": 20_000,
            },
            {
                "t": 0.2,
                "kind": "usage",
                "service": "eval_caller",
                "model": "claude-sonnet-5-5",
                "input_tokens": 10_000,
                "output_tokens": 1_000,
                "cache_read_tokens": 0,
                "cache_write_tokens": 0,
            },
            {"t": 0.3, "kind": "call_ended", "duration_secs": 0.0},
        ],
    )
    write_jsonl(
        tmp_path / "eval00000002.jsonl",
        [
            {"t": 0.0, "kind": "call_started", "schema": 1, "channel": "eval", "voice": "none"},
            {
                "t": 0.1,
                "kind": "usage",
                "service": "brain",
                "model": "claude-haiku-5-5",
                "input_tokens": 200_000,
                "output_tokens": 20_000,
            },
            {
                "t": 0.2,
                "kind": "usage",
                "service": "eval_caller",
                "model": "claude-haiku-5-5",
                "input_tokens": 50_000,
                "output_tokens": 5_000,
            },
            {"t": 1.0, "kind": "call_ended", "duration_secs": 1.0},
        ],
    )
    # Non-JSONL file in the same directory (e.g. results.json) must be ignored.
    (tmp_path / "results.json").write_text('{"results": []}', encoding="utf-8")

    # Directory argument scans *.jsonl and handles 0.0s finished calls cleanly.
    call_costs.main([str(tmp_path)])
    out = capsys.readouterr().out
    assert "eval00000001" in out
    assert "eval00000002" in out
    assert "**agent $/call**" in out
    assert "**eval caller $/call**" in out
    assert "**total $/call (agent + eval)**" in out
    assert "Assumed prices" in out
    assert "claude-haiku-5-5" in out
    assert "claude-sonnet-5-5" in out
    assert call_costs.PRICES_AS_OF in out

    # Exact math check via --json mode.
    call_costs.main(["--json", str(tmp_path)])
    payload = json.loads(capsys.readouterr().out)
    assert payload["calls_count"] == 2
    # Call 1 agent: (100k*0.10 + 10k*0.50 + 50k*0.01 + 20k*0.125) / 1e6 = 0.0180
    # Call 2 agent: (200k*0.10 + 20k*0.50) / 1e6 = 0.0300 -> avg = 0.0240
    assert payload["agent_usd_total"] == pytest.approx(0.048)
    assert payload["agent_usd_per_call"] == pytest.approx(0.024)
    # Call 1 eval_caller (Sonnet): (10k*2.0 + 1k*10.0) / 1e6 = 0.0300
    # Call 2 eval_caller (Haiku): (50k*0.10 + 5k*0.50) / 1e6 = 0.0075
    # Total = 0.0375, avg = 0.01875
    assert payload["eval_caller_usd_total"] == pytest.approx(0.0375)
    assert payload["eval_caller_usd_per_call"] == pytest.approx(0.01875)
    assert payload["assumed_prices"]["llm_per_mtok"]["claude-haiku-5-5"] == [0.1, 0.5, 0.01, 0.125]


def test_explicit_stt_usage_prevents_double_counting(tmp_path):
    path = write_jsonl(
        tmp_path / "stt000000001.jsonl",
        [
            {"t": 0.0, "kind": "voice_config", "voice": "cascade", "stt": "flux-general-multi"},
            {
                "t": 30.0,
                "kind": "usage",
                "service": "stt",
                "model": "flux-general-multi",
                "seconds": 30.0,
            },
            {"t": 60.0, "kind": "call_ended", "duration_secs": 60.0},
        ],
    )
    r = call_costs.report(path)
    assert r.stt_usd == pytest.approx(0.0078 * 0.5)
    assert not r.unpriced


def test_unpriced_eval_caller_model_is_flagged(tmp_path):
    path = write_jsonl(
        tmp_path / "eval_unknown.jsonl",
        [
            {"t": 0.0, "kind": "call_started", "schema": 1, "channel": "eval", "voice": "none"},
            {
                "t": 0.1,
                "kind": "usage",
                "service": "eval_caller",
                "model": "unknown-caller-v9",
                "input_tokens": 1000,
                "output_tokens": 200,
            },
            {"t": 0.5, "kind": "call_ended", "duration_secs": 0.5},
        ],
    )
    r = call_costs.report(path)
    assert r.eval_unpriced == {"unknown-caller-v9"}
    assert r.eval_caller_usd == 0.0
    table = "\n".join(call_costs.group_table([r]))
    assert "unknown-caller-v9" in table
    assert "*" in table


def test_vo04_audio_metrics_integrated_into_cost_report(tmp_path):
    path = write_jsonl(
        tmp_path / "rec000000001.jsonl",
        [
            {
                "t": 0.0,
                "kind": "call_started",
                "schema": 1,
                "channel": "browser",
                "voice": "gemini",
            },
            {"t": 0.01, "kind": "voice_config", "voice": "gemini", "s2s": "gemini-3.8-live"},
            {
                "t": 30.0,
                "kind": "usage",
                "service": "s2s",
                "model": "gemini-3.8-live",
                "input_tokens": 10_000,
                "input_audio_tokens": 8_000,
                "output_tokens": 4_000,
                "output_audio_tokens": 3_000,
            },
            {
                "t": 35.0,
                "kind": "usage",
                "service": "brain",
                "model": "claude-haiku-5-5",
                "input_tokens": 20_000,
                "output_tokens": 1_000,
            },
            {
                "t": 59.5,
                "kind": "recording_saved",
                "path": "recordings/rec000000001.wav",
                "secs": 60.0,
                "rate": 24000,
            },
            {
                "t": 59.6,
                "kind": "audio_metrics",
                "greeting_secs": 0.45,
                "turns": 4,
                "answered_turns": 3,
                "overlapped_turns": 1,
                "overlap_rate": 0.25,
                "unanswered_turns": 1,
                "latency_p50_ms": 950.0,
                "latency_p90_ms": 1400.0,
                "skipped_turns": 0,
                "guard_firings": 1,
                "dead_air_secs": 0.0,
                "barge_ins": 1,
                "yield_p50_ms": 220.0,
                "underruns": 0,
                "echo_transcripts": 0,
                "transcripts_missing": 0,
            },
            {"t": 60.0, "kind": "call_ended", "duration_secs": 60.0},
        ],
    )
    r = call_costs.report(path)
    assert r.greeting == pytest.approx(0.45)
    assert r.audio_metrics is not None
    assert r.s2s_usd > 0 and r.llm_usd > 0
    table = "\n".join(call_costs.group_table([r]))
    assert "recorder (gemini:gemini-3.8-live):" in table
    assert "n = 3 answered, overlap 25%, 1 unanswered" in table


async def test_eval_simulator_logs_eval_caller_usage_end_to_end(tmp_path):
    scenario = next(s for s in load_scenarios() if s["id"] == "info-es-01")
    db = tmp_path / "clinic.db"
    seed_database(db, scenario)

    client = AsyncMock()
    client.messages.create.side_effect = [
        SimpleNamespace(
            content=[
                SimpleNamespace(
                    type="text", text='{"line": "¿A qué hora abren?", "language": "es"}'
                )
            ],
            usage=SimpleNamespace(
                input_tokens=500,
                output_tokens=40,
                cache_read_input_tokens=0,
                cache_creation_input_tokens=0,
            ),
        ),
        SimpleNamespace(
            content=[SimpleNamespace(type="text", text="null")],
            usage=SimpleNamespace(
                input_tokens=600,
                output_tokens=10,
                cache_read_input_tokens=100,
                cache_creation_input_tokens=0,
            ),
        ),
    ]
    caller_model = AnthropicModel(client, "claude-haiku-5-5")

    class FakeBrain:
        def __init__(self, session):
            self.session = session

        async def ask(self, request, language):
            self.session.log(
                "usage",
                service="brain",
                model="claude-haiku-5-5",
                input_tokens=2000,
                output_tokens=80,
                cache_read_tokens=0,
                cache_write_tokens=0,
            )
            self.session.record_no_action("info_only")
            return {"say": "Abrimos de lunes a viernes.", "phrase": None}

    log_path = await simulate(scenario, db, tmp_path, caller_model, FakeBrain)
    log_events = events(log_path)
    caller_usages = [
        e for e in log_events if e["kind"] == "usage" and e.get("service") == "eval_caller"
    ]
    assert len(caller_usages) == 2
    assert sum(e["input_tokens"] for e in caller_usages) == 1100

    r = call_costs.report(log_path)
    assert r.channel == "eval"
    assert r.label == "eval"
    assert r.finished
    assert r.usd == pytest.approx((2000 * 0.10 + 80 * 0.50) / 1e6)
    assert r.eval_caller_usd == pytest.approx((1100 * 0.10 + 50 * 0.50 + 100 * 0.01) / 1e6)


def test_default_calls_dir_empty_prints_no_finished_calls(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(config, "CALLS_DIR", tmp_path / "empty")
    call_costs.main([])
    assert "no finished calls" in capsys.readouterr().out
