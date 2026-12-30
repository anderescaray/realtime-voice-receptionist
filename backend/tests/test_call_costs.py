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


# --- Round 1 review regression tests ----------------------------------------


def test_malformed_jsonl_and_null_usage_fields_do_not_crash(tmp_path):
    path = tmp_path / "partial000001.jsonl"
    raw_lines = [
        json.dumps(
            {
                "t": 0.0,
                "kind": "voice_config",
                "voice": "cascade",
                "stt": "nova-3",
                "stt_language": "multi",
            }
        ),
        "not valid json at all",
        "123",
        '{"t": 0.1}',  # missing kind
        json.dumps(
            {
                "t": 1.0,
                "kind": "usage",
                "service": "brain",
                "model": "claude-haiku-5-5",
                "input_tokens": 100_000,
                "output_tokens": 10_000,
                "cache_read_tokens": None,
                "cache_write_tokens": None,
            }
        ),
        json.dumps(
            {
                "t": 2.0,
                "kind": "usage",
                "service": "stt",
                "model": "nova-3",
                "language": None,
                "seconds": None,
                "minutes": 1.0,
            }
        ),
        json.dumps({"t": 3.0, "kind": "usage", "service": "s2s"}),  # partial s2s
        json.dumps(
            {
                "t": 4.0,
                "kind": "usage",
                "service": "tts",
                "model": "kokoro-local",
                "characters": None,
            }
        ),
        json.dumps({"t": 5.0, "kind": "audio_metrics", "answered_turns": 2, "overlapped_turns": 0}),
        json.dumps({"t": 60.0, "kind": "call_ended", "duration_secs": 60.0}),
        '{"t": 60.1, "kind": "truncated_trailing',  # half-written line
    ]
    path.write_text("\n".join(raw_lines), encoding="utf-8")

    r = call_costs.report(path)
    assert r.finished
    assert r.llm_usd == pytest.approx((100_000 * 0.10 + 10_000 * 0.50) / 1e6)
    # language=None fell back to stt_language="multi" -> nova-3:multi ($0.0092/min).
    assert r.stt_usd == pytest.approx(0.0092)
    # Missing unanswered_turns must render as "unanswered unknown", never "0 unanswered".
    table = "\n".join(call_costs.group_table([r]))
    assert "unanswered unknown" in table


def test_missing_path_fails_cleanly_and_duplicate_paths_deduplicate(tmp_path, capsys):
    with pytest.raises(SystemExit) as excinfo:
        call_costs.main([str(tmp_path / "does_not_exist.jsonl")])
    assert excinfo.value.code == 2
    assert "path not found" in capsys.readouterr().err

    p = write_jsonl(
        tmp_path / "dup000000001.jsonl",
        [
            {"t": 0.0, "kind": "call_started", "schema": 1, "channel": "eval", "voice": "none"},
            {
                "t": 0.1,
                "kind": "usage",
                "service": "brain",
                "model": "claude-haiku-5-5",
                "input_tokens": 100_000,
                "output_tokens": 0,
            },
            {"t": 0.2, "kind": "call_ended", "duration_secs": 0.2},
        ],
    )
    # Passing both the directory and the file via a non-normalized relative segment counts once.
    non_norm = tmp_path / "." / p.name
    call_costs.main(["--json", str(tmp_path), str(non_norm)])
    payload = json.loads(capsys.readouterr().out)
    assert payload["calls_count"] == 1
    assert payload["pricing_note"] == call_costs.PRICING_NOTE


def test_eval_group_table_labels_and_unpriced_markdown_bold(tmp_path, capsys):
    p = write_jsonl(
        tmp_path / "ev0000000001.jsonl",
        [
            {"t": 0.0, "kind": "call_started", "schema": 1, "channel": "eval", "voice": "none"},
            {
                "t": 0.1,
                "kind": "usage",
                "service": "brain",
                "model": "unknown-agent-x",
                "input_tokens": 1000,
                "output_tokens": 100,
            },
            {
                "t": 0.2,
                "kind": "usage",
                "service": "eval_caller",
                "model": "unknown-caller-y",
                "input_tokens": 1000,
                "output_tokens": 100,
            },
            {"t": 0.5, "kind": "call_ended", "duration_secs": 0.5},
        ],
    )
    call_costs.main([str(p)])
    out = capsys.readouterr().out
    assert "agent $" in out
    assert "| agent spent $ |" in out
    assert "| eval caller spent $ |" in out
    assert "| total spent $ (agent + eval) |" in out
    # Markdown bold must close before the unpriced asterisk (`**0.0000** *`, never `**0.0000 ***`).
    assert "**0.0000** *" in out
    assert "***" not in out


async def test_eval_caller_usage_logged_and_cleared_even_when_next_turn_raises(tmp_path):
    scenario = next(s for s in load_scenarios() if s["id"] == "info-es-01")
    db = tmp_path / "clinic.db"
    seed_database(db, scenario)

    client = AsyncMock()
    client.messages.create.return_value = SimpleNamespace(
        content=[SimpleNamespace(type="text", text="{not valid json")],
        usage=SimpleNamespace(
            input_tokens=400,
            output_tokens=20,
            cache_read_input_tokens=0,
            cache_creation_input_tokens=0,
        ),
    )
    caller_model = AnthropicModel(client, "claude-haiku-5-5")

    with pytest.raises(json.JSONDecodeError):
        await simulate(scenario, db, tmp_path, caller_model, lambda _: None)

    # Usage was still logged to the failed scenario's JSONL log AND cleared from caller_model!
    assert caller_model.last_usage is None
    log_files = list(tmp_path.glob("*.jsonl"))
    assert len(log_files) == 1
    log_events = events(log_files[0])
    caller_usages = [
        e for e in log_events if e["kind"] == "usage" and e.get("service") == "eval_caller"
    ]
    assert len(caller_usages) == 1
    assert caller_usages[0]["input_tokens"] == 400
