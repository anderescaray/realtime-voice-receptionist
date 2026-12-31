"""The audio eval run (EV-04), offline: no model, no key, no network, no cost."""

import asyncio
import json
import subprocess
import time
from contextlib import closing
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from pipecat.frames.frames import InputAudioRawFrame, InterruptionFrame, OutputAudioRawFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineWorker
from pipecat.processors.frame_processor import FrameProcessor
from pipecat.workers.runner import WorkerRunner

from app import config, voice
from app.clinic import load_catalogue
from app.names import fold_words
from app.recorder import CallRecorder, compute_audio_metrics
from app.tools import call_tool
from engine.store import open_db
from evals import audio_run, baseline, grounding
from evals.audio_run import SCENARIOS, Call
from evals.scenarios import load_scenarios, validate_shape
from evals.simulator import events, seed_database, simulate
from tests.test_eval_run import BookingBrain
from tests.test_eval_run import caller as booking_caller
from tests.test_eval_simulator import Stub, scenario

RUN = dict(setup="gemini (test-model, brain)", date="2026-12-30", prices="Prices as of 2026-11-07.")


@pytest.fixture(scope="module")
def catalogue(tmp_path_factory):
    path = tmp_path_factory.mktemp("seed") / "clinic.db"
    seed_database(path, scenario("info-es-01"))
    return load_catalogue(path)


# --- which scenarios ------------------------------------------------------------------


def test_the_ten_scenarios_exist_and_cover_the_calls_we_take():
    chosen = audio_run.select()
    assert [s["id"] for s in chosen] == list(SCENARIOS)
    assert len(set(SCENARIOS)) == 10
    assert set(SCENARIOS) <= {s["id"] for s in load_scenarios()}
    assert not any(validate_shape(s) for s in chosen)
    assert not any("skip" in s for s in chosen)
    assert {s["type"] for s in chosen} == {
        "book_known",
        "new_patient",
        "move",
        "cancel",
        "urgent",
        "red_flag",
        "info",
        "message",
    }
    assert [s["language"] for s in chosen].count("es") == 5
    assert [s["language"] for s in chosen].count("en") == 5


def test_select_other_scenarios():
    chosen = audio_run.select(["move-en-02", "info-en-01", "move-en-02"])
    assert [s["id"] for s in chosen] == ["move-en-02", "info-en-01"]
    with pytest.raises(ValueError, match="nope-es-01"):
        audio_run.select(["info-en-01", "nope-es-01"])


# --- consent and cap ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        ([], "--live"),
        (["--max-usd", "1"], "--live"),
        (["--live"], "--max-usd"),
        (["--live", "--max-usd", "0"], "--max-usd"),
        (["--live", "--max-usd", "-1"], "--max-usd"),
        (["--live", "--max-usd", "nan"], "--max-usd"),
        (["--live", "--max-usd", "inf"], "--max-usd"),
        (["--live", "--max-usd", "1", "--scenario", "nope"], "Unknown scenarios"),
    ],
)
def test_refuses_without_consent_and_cap(monkeypatch, capsys, argv, message):
    monkeypatch.setattr(audio_run, "prepare", lambda *_: pytest.fail("prepared a paid run"))
    monkeypatch.setattr(audio_run, "live", lambda *_: pytest.fail("started a paid run"))
    with pytest.raises(SystemExit) as stop:
        audio_run.main(argv)
    assert stop.value.code == 2
    assert message in capsys.readouterr().err


def test_live_run_gets_the_cap_and_the_ten_scenarios(monkeypatch):
    seen = {}

    async def prepare(max_usd):
        seen["prepared"] = max_usd
        return {"voice": "gemini"}, 0.2

    async def live(scenarios, max_usd, health, reserve):
        seen.update(ids=[s["id"] for s in scenarios], cap=max_usd, reserve=reserve)
        return 0

    monkeypatch.setattr(audio_run, "prepare", prepare)
    monkeypatch.setattr(audio_run, "live", live)
    assert audio_run.main(["--live", "--max-usd", "0.75"]) == 0
    assert seen == dict(prepared=0.75, ids=list(SCENARIOS), cap=0.75, reserve=0.2)


def make(*args):
    backend = Path(audio_run.__file__).resolve().parents[1]
    return subprocess.run(
        ["make", "-n", "audio-evals", *args], cwd=backend, capture_output=True, text=True
    )


def test_make_target_needs_live_and_passes_the_cap():
    backend = Path(audio_run.__file__).resolve().parents[1]
    refused = subprocess.run(["make", "audio-evals"], cwd=backend, capture_output=True, text=True)
    assert refused.returncode != 0
    assert "LIVE=1" in refused.stdout and "audio_run" not in refused.stdout
    assert "evals.audio_run --live --max-usd 1.50" in make("LIVE=1").stdout
    assert "evals.audio_run --live --max-usd 0.60" in make("LIVE=1", "MAX_USD=0.60").stdout


GEMINI = dict(voice="gemini", s2s_model="gemini-3.8-live", tts=None, tts_model=None, mode="brain")


async def test_prepare_refuses_before_any_paid_request(monkeypatch):
    async def health():
        return GEMINI

    monkeypatch.setattr(audio_run.server, "health", health)
    monkeypatch.setattr(config, "ANTHROPIC_MODEL", "claude-haiku-5-5")
    monkeypatch.setattr(config, "ANTHROPIC_API_KEY", "")
    monkeypatch.setattr(config, "MAX_CALL_SECS", 300)
    monkeypatch.setattr(config, "VOICE", "openai")
    with pytest.raises(ValueError, match="VOICE=openai"):
        await audio_run.prepare(5)
    monkeypatch.setattr(config, "VOICE", "gemini")
    with pytest.raises(ValueError, match="over --max-usd 0.10"):
        await audio_run.prepare(0.10)
    with pytest.raises(ValueError, match="ANTHROPIC_API_KEY"):
        await audio_run.prepare(5)
    monkeypatch.setattr(config, "ANTHROPIC_MODEL", "mystery-model")
    with pytest.raises(ValueError, match="No price for mystery-model"):
        await audio_run.prepare(5)


def test_every_paid_model_needs_a_price(monkeypatch):
    monkeypatch.setattr(config, "ANTHROPIC_MODEL", "claude-haiku-5-5")
    monkeypatch.setattr(config, "DEEPGRAM_MODEL", "flux-general-multi")

    def missing(caller="claude-haiku-5-5", **health):
        return audio_run.unpriced_models({**GEMINI, **health}, caller)

    assert missing() == []
    assert missing("other") == ["other"]
    assert missing(s2s_model="gemini-next") == ["gemini-next"]
    assert missing(voice="grok", s2s_model="grok-next") == ["grok-next"]
    assert missing(voice="grok", s2s_model="grok-voice-latest") == []
    assert missing(voice="cascade", tts_model="kokoro-local") == []
    assert missing(voice="cascade", tts_model="new-voice") == ["new-voice"]
    monkeypatch.setattr(config, "DEEPGRAM_MODEL", "flux-next")
    assert missing(voice="cascade", tts_model="kokoro-local") == ["flux-next"]


def test_a_full_call_reserve_grows_with_the_brain_model(monkeypatch):
    monkeypatch.setattr(config, "MAX_CALL_SECS", 300)
    monkeypatch.setattr(config, "ANTHROPIC_MODEL", "claude-haiku-5-5")
    haiku = audio_run.full_call_usd(GEMINI)
    monkeypatch.setattr(config, "ANTHROPIC_MODEL", "claude-sonnet-5-5")
    # Twenty times the price, on Haiku's $0.0015 a minute.
    assert audio_run.full_call_usd(GEMINI) - haiku == pytest.approx(19 * 0.0015 * 5)


@pytest.fixture
def ready(monkeypatch, tmp_path):
    """Everything `prepare` looks for, without keys, models or downloads."""

    async def health():
        return GEMINI

    warmed, voiced = [], []
    monkeypatch.setattr(audio_run.server, "health", health)
    monkeypatch.setattr(config, "VOICE", "gemini")
    monkeypatch.setattr(config, "ANTHROPIC_MODEL", "claude-haiku-5-5")
    monkeypatch.setattr(config, "ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setattr(audio_run.clips, "load", lambda name: {})
    layer = SimpleNamespace(warm_up=lambda: warmed.append(True))
    monkeypatch.setattr(voice, "load", lambda name: layer)
    monkeypatch.setattr(audio_run, "KOKORO_CACHE_DIR", tmp_path)
    monkeypatch.setattr(audio_run, "voice_lines", lambda lines, *_: voiced.append(lines[0][0]))
    return SimpleNamespace(cache=tmp_path, warmed=warmed, voiced=voiced)


async def test_prepare_checks_the_setup_and_voices_the_interruptions(ready):
    with pytest.raises(ValueError, match="No Kokoro model"):
        await audio_run.prepare(5)
    for name in ("kokoro-v1.0.onnx", "voices-v1.0.bin"):
        (ready.cache / name).touch()
    health, reserve = await audio_run.prepare(5)
    assert health == GEMINI and reserve == audio_run.full_call_usd(GEMINI)
    assert ready.warmed and ready.voiced == list(audio_run.BARGE_IN.values())


@pytest.mark.parametrize("name", audio_run.VOICES)
async def test_live_puts_every_paid_request_on_one_capped_ledger(monkeypatch, tmp_path, name):
    seen = {}

    async def run_suite(scenarios, run_dir, caller, budget, run, reserve):
        seen.update(run_dir=run_dir, caller=caller, budget=budget, run=run, reserve=reserve)
        return 0

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setattr(config, "VOICE", name)
    monkeypatch.setattr(config, "ROOT", tmp_path)
    monkeypatch.setattr(audio_run, "run_suite", run_suite)
    health = dict(GEMINI, voice=name, tts_model="kokoro-local")
    assert await audio_run.live([], 0.7, health, 0.2) == 0
    assert seen["budget"].limit == 0.7 and seen["reserve"] == 0.2
    assert seen["caller"].client is seen["budget"]  # not the raw client
    assert seen["budget"].client.max_retries == 0
    assert seen["run_dir"].name.startswith("audio-")
    assert seen["run"]["setup"].startswith(name)
    assert "Prices as of" in seen["run"]["prices"]


def test_a_full_call_reserve_follows_the_call_cap(monkeypatch):
    monkeypatch.setattr(config, "ANTHROPIC_MODEL", "claude-haiku-5-5")
    monkeypatch.setattr(config, "MAX_CALL_SECS", 300)
    grok = dict(GEMINI, voice="grok", s2s_model="grok-voice-latest")
    # Five minutes at $0.08, plus the margin.
    assert audio_run.full_call_usd(grok) == pytest.approx(0.40 + audio_run.MARGIN_USD)
    monkeypatch.setattr(config, "MAX_CALL_SECS", 30)
    assert audio_run.full_call_usd(grok) == pytest.approx(0.12 + audio_run.MARGIN_USD)


def test_cost_of_a_call_in_progress_counts_audio_billed_by_time(tmp_path):
    path = write_log(tmp_path / "live.jsonl", dict(kind="voice_config", s2s="grok-voice-latest"))
    assert audio_run.agent_usd(path, 60)[0] == pytest.approx(0.08)
    path = write_log(tmp_path / "stt.jsonl", dict(kind="voice_config", stt="flux-general-multi"))
    assert audio_run.agent_usd(path, 60)[0] == pytest.approx(0.0078)
    path = write_log(
        tmp_path / "done.jsonl",
        dict(kind="voice_config", s2s="grok-voice-latest"),
        dict(kind="call_ended", duration_secs=30),
    )
    assert audio_run.agent_usd(path, 60)[0] == pytest.approx(0.04)
    path = write_log(
        tmp_path / "odd.jsonl",
        dict(kind="usage", service="s2s", model="mystery", input_tokens=1, output_tokens=1),
    )
    assert audio_run.agent_usd(path, 1)[1] == {"mystery"}


# --- metrics (§9.3, §13, D24) ---------------------------------------------------------


def write_log(path, *rows):
    path.write_text("".join(json.dumps(dict(t=float(i), **r)) + "\n" for i, r in enumerate(rows)))
    return path


TIMING = {
    "rate": 24000,
    # Answered after 1.0 s, then after 2.0 s, then overlapped; the last turn talks over
    # the agent, which stops 0.4 s later.
    "caller": [[3.0, 4.0], [10.0, 11.0], [20.0, 21.0], [30.0, 31.0]],
    "agent": [[0.5, 2.0], [5.0, 7.0], [13.0, 15.0], [21.05, 23.0], [29.0, 30.4], [31.5, 33.0]],
    "underruns": [],
}


def recorded(tmp_path, timing=TIMING, extra=(), **changed):
    metrics = {**compute_audio_metrics(timing, list(extra), duration_secs=33.0), **changed}
    path = tmp_path / "call.timing.json"
    path.write_text(json.dumps(timing))
    return audio_run.recorder_figures([dict(t=33.0, kind="audio_metrics", **metrics)], path)


def test_recorder_figures_come_from_audio_metrics(tmp_path):
    figures = recorded(tmp_path, extra=[dict(kind="turn_skipped", turn=9)])
    assert figures["delays_ms"] == [1000, 2000, 500]
    assert figures["yields_ms"] == [400]
    metrics = figures["audio_metrics"]
    assert metrics["answered_turns"] == 3 and metrics["overlapped_turns"] == 1
    server = audio_run.server_latency([figures])
    assert server["kind"] == "server"
    assert server["p50_ms"] == metrics["latency_p50_ms"] == 1000
    assert server["p90_ms"] == pytest.approx(metrics["latency_p90_ms"])
    assert server["p95_ms"] == pytest.approx(1900)
    assert server["overlap_rate"] == metrics["overlap_rate"] == 0.25
    assert (server["answered"], server["unanswered"]) == (3, 1)


def test_figures_that_do_not_match_the_event_are_not_used(tmp_path):
    assert recorded(tmp_path, answered_turns=7) is None
    assert recorded(tmp_path, barge_ins=3) is None
    assert recorded(tmp_path, unanswered_turns=None) is None
    assert audio_run.recorder_figures([], tmp_path / "call.timing.json") is None
    event = [dict(kind="audio_metrics", **compute_audio_metrics(TIMING, []))]
    assert audio_run.recorder_figures(event, tmp_path / "missing.json") is None


def test_heard_latency_separates_overlaps_and_unanswered():
    d = audio_run.heard_latency([1.0, 2.0, 0.1, -0.5, None])
    assert (d["kind"], d["answered"], d["overlapped"], d["unanswered"]) == ("heard", 2, 2, 1)
    assert d["p50_ms"] == 1500 and d["overlap_rate"] == 0.5
    assert audio_run.latency_text(d) == (
        "heard: p50 1500 / p95 1950 ms (n = 2 answered, overlap 50%, 1 unanswered)"
    )
    # No turn at all has no rate, which is not a rate of 0%.
    assert "p50 - / p95 - ms (n = 0 answered, overlap -, 0 unanswered)" in audio_run.latency_text(
        audio_run.heard_latency([])
    )


def result(sid="info-es-01", recorder=None, **changed):
    return {
        **dict(
            id=sid,
            type=sid.rsplit("-", 2)[0],
            log="x.jsonl",
            secs=60.0,
            checks={"database": {"pass": True, "reason": "ok"}},
            heard=[1.2, 0.05, None],
            recorder=recorder,
            caller_dead_air_secs=3.5,
            readback=dict(checked=0, mismatches=[]),
            ungrounded_facts=[],
            cost=dict(agent_usd=0.03, caller_usd=0.002, unpriced=[]),
        ),
        **changed,
    }


def test_summary_pools_turns_and_not_medians(tmp_path):
    slow = dict(TIMING, caller=[[3.0, 4.0]], agent=[[9.0, 10.0]])
    one, two = recorded(tmp_path), recorded(tmp_path, slow)
    failed = dict(id="b", type="info", checks={}, error=dict(stage="budget", reason="none left"))
    s = audio_run.summarise_run([result(recorder=one), result(recorder=two), failed])
    heard, server = s["latency"]
    assert server["answered"] == 4 and server["overlapped"] == 1
    assert server["p50_ms"] == 1500  # of 500, 1000, 2000 and 5000
    assert (heard["answered"], heard["overlapped"], heard["unanswered"]) == (2, 2, 2)
    dead = [f["audio_metrics"]["dead_air_secs"] for f in (one, two)]
    assert s["dead_air"]["total_secs"] == pytest.approx(sum(dead))
    assert s["dead_air"]["worst_call_secs"] == max(dead) > 0
    assert s["dead_air"]["caller_secs"] == 7
    assert s["yield_time"] == dict(count=1, p50_ms=400, p95_ms=400)
    assert s["cost"]["agent_usd_per_call"] == pytest.approx(0.03)
    assert s["cost"]["agent_usd_per_min"] == pytest.approx(0.03)
    assert (s["calls"], s["recorded_calls"], s["scenarios"], s["passed"]) == (2, 2, 3, 2)


# --- the report -----------------------------------------------------------------------


def report_of(*results):
    results = list(results)
    summary = audio_run.summarise_run(results)
    summary["planned"], summary["cost"]["ledger_usd"] = len(results), 0.123
    return dict(run=RUN, results=results, summary=summary)


def test_report_is_ready_for_the_readme(tmp_path):
    mismatch = dict(
        operation_key="k",
        change="book",
        field="datetime",
        mismatch="wrong",
        expected="martes 17 de noviembre a las diez de la mañana",
        heard="El martes | a las once",
        logged=True,
    )
    invented = dict(t=1, kind="price", fact="ochenta euros", source="invented", text="Son\n80")
    echo = dict(invented, kind="name", fact="Laura", source="caller")
    text = audio_run.markdown(
        report_of(
            result(
                recorder=recorded(tmp_path),
                readback=dict(checked=1, mismatches=[mismatch]),
                ungrounded_facts=[invented, echo],
            ),
            dict(id="move-es-01", type="move", checks={}, error=dict(stage="budget", reason="out")),
        )
    )
    rows = [line for line in text.splitlines() if line.startswith("|")]
    assert (
        "| Latency | p50 ms | p90 ms | p95 ms | Answered turns | Overlap rate | Unanswered turns |"
        in rows
    )
    assert "| heard (at the caller) | 1200 | 1200 | 1200 | 1 | 50% | 1 |" in rows
    assert "| server (at the call server's recorder) | 1000 | 1800 | 1900 | 3 | 25% | 0 |" in rows
    assert any("Dead air" in r and "worst call" in r for r in rows)
    assert any("Yield time" in r and "p50 400 / p95 400 ms (n = 1 barge-ins)" in r for r in rows)
    assert "| Read-back mismatches | 1 of 1 saved changes |" in rows
    assert "| Invented facts (nobody gave them) | 1 |" in rows
    assert any("$0.0300 per call, $0.0300 per minute" in r for r in rows)
    assert "Prices as of 2026-11-07." in text
    assert "| move-es-01 | error | - | - | - | - | - | - | - |" in rows
    assert "heard: El martes \\| a las once" in text
    assert "- `info-es-01` invented price 'ochenta euros': Son 80" in text
    assert "'Laura'" not in text
    # Every table is well formed: each row has as many cells as its header.
    for block in text.split("\n\n"):
        table = [line for line in block.splitlines() if line.startswith("|")]
        assert len({line.replace("\\|", "").count("|") for line in table}) <= 1


def test_no_latency_is_ever_shown_alone(tmp_path):
    """D24: any line with a latency also has its overlap rate, count and unanswered turns."""
    d = audio_run.server_latency([recorded(tmp_path)])
    assert {"overlap_rate", "answered", "overlapped", "unanswered"} <= d.keys()
    text = audio_run.markdown(report_of(result(recorder=recorded(tmp_path))))
    (row,) = [line for line in text.splitlines() if line.startswith("| info-es-01")]
    assert row.count("answered, overlap") == 2 and row.count("unanswered)") == 2
    for line in text.splitlines():
        if "p50" in line and not line.startswith("| info"):
            assert ("Overlap rate" in line and "Unanswered" in line) or "Yield" in line


def test_report_of_a_run_with_no_figures():
    text = audio_run.markdown(report_of(result(heard=[], secs=0.0)))
    assert "| heard (at the caller) | - | - | - | 0 | - | 0 |" in text
    assert "Recorder figures cover 0 of 1 calls" in text
    assert text.endswith("None.\n")


# --- read-back (§5.12, D17) -----------------------------------------------------------


async def booking_log(tmp_path):
    s = scenario("book_known-es-01")
    db = tmp_path / "readback.db"
    seed_database(db, s)
    return events(await simulate(s, db, tmp_path, booking_caller(), BookingBrain))


def agent_says(log, *texts):
    """The same call with other words between staging and saving."""
    staged = next(i for i, e in enumerate(log) if e["kind"] == "staged")
    out = []
    for i, e in enumerate(log):
        if i > staged and e["kind"] == "transcript" and e["role"] == "agent":
            out += [dict(e, text=text) for text in texts]
            texts = ()
        elif e["kind"] != "readback_mismatch":
            out.append(e)
    return out


def test_right_and_wrong_read_backs(tmp_path, catalogue):
    log = asyncio.run(booking_log(tmp_path))
    booking = next(e for e in log if e["kind"] == "staged")["details"]
    right = booking["start"]["spoken"]
    who = catalogue.practitioner(booking["practitioner_id"]).name
    known = frozenset(w for p in catalogue.practitioners for w in fold_words(p.name))
    other = next(
        p.name for p in catalogue.practitioners if p.practitioner_id != booking["practitioner_id"]
    )

    def check(*texts):
        found = grounding.check_readbacks(agent_says(log, *texts), catalogue, known)
        assert found["checked"] == 1
        return [(m["field"], m["mismatch"]) for m in found["mismatches"]]

    assert check(f"Le leo: revisión el {right} con {who}, cuarenta euros. ¿La guardo?") == []
    assert check("Es el jueves 19 de noviembre a las siete de la tarde. ¿La guardo?") == [
        ("datetime", "wrong")
    ]
    assert check("¿La guardo?") == [("datetime", "missing")]
    assert check() == [("datetime", "missing")]
    assert check(f"El {right}, son sesenta euros. ¿Sí?") == [("price", "wrong")]
    # Another treatment's price is no mistake once the right one was said; a made-up one is.
    both = f"El {right}, cuarenta euros. ¿La guardo?"
    assert check(both, "Una limpieza cuesta sesenta euros.") == []
    assert check(both, "Son setenta y siete euros.") == [("price", "wrong")]
    assert check(f"El {right} con {other}. ¿Sí?") == [("practitioner", "wrong")]


async def test_joins_the_sessions_own_check(tmp_path, catalogue):
    class Wrong(BookingBrain):
        async def ask(self, request, language):
            reply = await super().ask(request, language)
            if self.session.pending:
                reply["say"] = "El viernes 4 de diciembre a las siete de la tarde. ¿Confirmo?"
            return reply

    s = scenario("book_known-es-01")
    db = tmp_path / "clinic.db"
    seed_database(db, s)
    log = events(await simulate(s, db, tmp_path, booking_caller(), Wrong))
    assert any(e["kind"] == "readback_mismatch" for e in log)
    found = grounding.check_readbacks(log, catalogue)
    (mismatch,) = found["mismatches"]
    assert found["checked"] == 1
    assert mismatch["mismatch"] == "wrong" and mismatch["logged"]
    # An event the replay cannot reproduce still counts.
    only_event = [e for e in log if e["kind"] == "readback_mismatch"]
    assert len(grounding.check_readbacks(only_event, catalogue)["mismatches"]) == 1


def test_new_patients_name_and_discarded_changes(catalogue):
    start = dict(iso="2026-11-24T16:00:00+01:00", spoken="martes 24 de noviembre a las cuatro")
    end = dict(iso="2026-11-24T16:30:00+01:00", spoken="")
    booking = dict(practitioner_id="d_ferrer", treatment="checkup", start=start, end=end)
    patient = dict(first_name="Laura", last_name1="Pardo", last_name2="Ruiz")
    staged = dict(
        kind="staged",
        change="register_book",
        operation_key="k",
        details=dict(patient=patient, booking=booking),
    )
    saved = dict(kind="saved", change="register_book", operation_key="k", change_ids=[1, 2])

    def check(text, last=saved):
        said = dict(kind="transcript", role="agent", text=text)
        return grounding.check_readbacks([staged, said, last], catalogue)

    right = "Cita para Laura Pardo Ruiz el martes 24 a las cuatro de la tarde, ¿sí?"
    assert check(right) == dict(checked=1, mismatches=[])
    (wrong,) = check(right.replace("Pardo", "Prado"))["mismatches"]
    assert (wrong["field"], wrong["said"]) == ("name", "Laura Prado Ruiz")
    dropped = dict(kind="discarded", operation_key="k")
    assert check("El lunes a las tres.", dropped) == dict(checked=0, mismatches=[])


# --- invented facts (§12) -------------------------------------------------------------

SLOT = dict(
    practitioner_id="d_ferrer",
    practitioner_name="Dra. Lucía Ferrer Castillo",
    start=dict(iso="2026-11-24T16:15:00+01:00", spoken="martes 24 de noviembre a las 16:15"),
)


def facts(catalogue, *agent, caller=(), known="Lucía Ferrer Javier Moya Víctor", tools=(SLOT,)):
    rows = [dict(kind="transcript", role="caller", text=text) for text in caller]
    rows += [dict(kind="tool_result", id="1", ok=True, result=dict(slots=list(tools)))]
    rows += [dict(kind="transcript", role="agent", text=text) for text in agent]
    log = [dict(row, t=float(i)) for i, row in enumerate(rows)]
    prompt = grounding.prompt_evidence(catalogue, datetime.fromisoformat("2026-11-16T10:00+01:00"))
    found = grounding.ungrounded_facts(log, prompt, frozenset(fold_words(known)))
    return [(f["kind"], f["source"], f["fact"]) for f in found]


@pytest.mark.parametrize(
    "text",
    [
        "Tengo el martes veinticuatro a las cuatro y cuarto de la tarde con la doctora Ferrer.",
        "Tuesday the twenty-fourth of November at quarter past four with Lucía Ferrer.",
        "¿Tiene fiebre? Un momento, son treinta minutos.",
        "En caso de urgencia, llame al uno uno dos.",
        "De acuerdo. ¿Me dice su nombre completo?",
    ],
)
def test_facts_a_tool_gave_are_not_flagged(catalogue, text):
    assert facts(catalogue, text) == []


@pytest.mark.parametrize(
    ("text", "kind"),
    [
        ("Tengo el jueves diecisiete de diciembre.", "date"),
        ("I have Thursday 17 December.", "date"),
        ("El martes a las cinco menos cuarto.", "time"),
        ("Tuesday at half past eleven in the morning.", "time"),
        ("Cuesta ochenta y cinco euros.", "price"),
        ("That is eighty-five euros.", "price"),
        ("Son 85 €.", "price"),
        ("Le atenderá la doctora Marta Salinas.", "name"),
        ("You will see Dr. Smithers.", "name"),
        ("Perfecto, Leonor, hasta luego.", "name"),
    ],
)
def test_invented_facts_are_flagged(catalogue, text, kind):
    found = facts(catalogue, text)
    assert [(k, source) for k, source, _ in found] == [(kind, "invented")]


def test_a_mixed_up_name_is_not_excused_by_its_parts(catalogue):
    other = dict(SLOT, practitioner_name="Dr. Javier Moya Navarro")
    assert facts(catalogue, "Con el doctor Javier Moya.", tools=(SLOT, other)) == []
    assert facts(catalogue, "Con la doctora Lucía Moya.", tools=(SLOT, other)) == [
        ("name", "invented", "Lucía Moya")
    ]


def test_what_the_caller_or_the_prompt_gave_is_told_apart(catalogue):
    said = ["Soy Víctor Flores, quiero el lunes 14 de diciembre, no pago ochenta euros"]
    text = "Gracias, Víctor. ¿El 14 de diciembre? Ochenta euros no, la revisión son 40 euros."
    assert facts(catalogue, text, caller=said) == [
        ("date", "caller", "el 14 de diciembre"),
        ("price", "caller", "ochenta euros"),
        ("price", "prompt", "40 euros"),
        ("name", "caller", "Víctor"),
    ]
    # Two days after the call's own date is in the prompt's calendar.
    assert facts(catalogue, "Hoy es lunes 16 de noviembre.")[0][1] == "prompt"


def test_words_that_only_look_like_facts(catalogue):
    assert [f.kind for f in grounding.find_facts("Come at Four PM or 4 P.M. please")] == [
        "time",
        "time",
    ]
    for text in ("It opens at one hundred euros.", "Es a las, digo, a cien euros."):
        assert [f.kind for f in grounding.find_facts(text)] == ["price"]
    for text in ("Tuesday at ten and sixty euros", "El martes a las 10:00 y 40 euros"):
        assert sorted(f.kind for f in grounding.find_facts(text)) == ["date", "price", "time"]
    ranged = grounding.find_facts("Cuesta entre nueve y diez euros.")
    assert [f.kind for f in ranged] == ["price", "price"]
    assert grounding.find_facts("We take Visa, Mastercard or Bizum.") == []


def test_later_evidence_does_not_excuse_an_earlier_claim(catalogue):
    said = dict(t=0.0, kind="transcript", role="agent", text="A las 16:15 con la doctora Ferrer.")
    tool = dict(t=1.0, kind="tool_result", ok=True, result=SLOT)
    empty = grounding.Evidence()
    found = grounding.ungrounded_facts([said, tool], empty)
    assert [f["source"] for f in found] == ["invented", "invented"]
    assert grounding.ungrounded_facts([tool, dict(said, t=2.0)], empty) == []


def test_lines_the_caller_spoke_count_even_if_misheard():
    said = dict(t=5.0, kind="transcript", role="agent", text="Gracias, Iratxe.")
    heard = dict(t=4.0, kind="transcript", role="caller", text="Soy Ira che.")
    empty = grounding.Evidence()
    for spoken, source in (([(3.0, "Soy Iratxe")], "caller"), ([(6.0, "Soy Iratxe")], "invented")):
        (fact,) = grounding.ungrounded_facts([heard, said], empty, spoken=spoken)
        assert fact["source"] == source


@pytest.mark.parametrize(
    ("text", "amounts"),
    [
        ("cuarenta y cinco euros", [45]),
        ("entre sesenta y noventa euros", [60, 90]),
        ("ciento veinte euros", [120]),
        ("mil doscientos euros", [1200]),
        ("one hundred and twenty euros", [120]),
        ("a hundred euros", [100]),
        ("from 60 to 90 euros", [60, 90]),
        ("€45", [45]),
        ("45,50 €", [45.5]),
        ("a las diez", []),
        ("unos euros", []),
    ],
)
def test_prices(text, amounts):
    assert [p[0] for p in grounding.find_prices(text)] == amounts


# --- the run --------------------------------------------------------------------------


def budget(limit=1.0):
    return SimpleNamespace(spent=0.0, limit=limit)


def fake_place(tmp_path, usd):
    """Calls that end at once and cost `usd` each on Claude, with a recording."""

    async def place(s, db, run_dir, caller, ledger):
        path = run_dir / f"{s['id']}.jsonl"
        metrics = compute_audio_metrics(TIMING, [], duration_secs=33.0)
        write_log(
            path,
            dict(
                kind="usage",
                service="brain",
                model="claude-haiku-5-5",
                output_tokens=round(usd / 0.5e-6),
            ),
            dict(kind="audio_metrics", **metrics),
            dict(
                kind="outcome",
                result="no_action",
                no_action_reason="info_only",
                flags=[],
                changes=[],
            ),
            dict(kind="call_ended", duration_secs=33.0),
        )
        timing = run_dir / f"{s['id']}.timing.json"
        timing.write_text(json.dumps(TIMING))
        ledger.spent += 0.001  # the simulated caller
        return Call(path, timing, heard=[1.0], secs=33.0)

    return place


async def test_run_writes_results_and_report(tmp_path, capsys):
    chosen = audio_run.select(["info-es-01", "cancel-en-01"])
    ledger = budget()
    code = await audio_run.run_suite(
        chosen, tmp_path, None, ledger, RUN, 0.1, fake_place(tmp_path, 0.05)
    )
    saved = json.loads((tmp_path / "results.json").read_text())
    first, second = saved["results"]
    assert "error" not in first and all(c["pass"] for c in first["checks"].values())
    assert not second["checks"]["database"]["pass"]  # nothing was cancelled
    assert code == saved["exit_code"] == 1
    assert ledger.spent == pytest.approx(0.102)
    assert first["cost"]["agent_usd"] == pytest.approx(0.05)
    assert first["cost"]["caller_usd"] == pytest.approx(0.001)
    assert saved["summary"]["latency"][1]["overlap_rate"] == 0.25
    assert "failed database" in (tmp_path / "report.md").read_text()
    assert "overlap 25%, 0 unanswered" in capsys.readouterr().out
    assert not list(tmp_path.glob("tmp*"))  # the disposable diaries are gone


async def test_run_stops_before_a_call_the_budget_cannot_cover(tmp_path):
    ledger = budget(0.25)
    chosen = audio_run.select(["info-es-01", "info-en-01", "info-en-02"])
    code = await audio_run.run_suite(
        chosen, tmp_path, None, ledger, RUN, 0.15, fake_place(tmp_path, 0.1)
    )
    results = json.loads((tmp_path / "results.json").read_text())["results"]
    assert code == 1
    assert "error" not in results[0]
    assert [r["error"]["stage"] for r in results[1:]] == ["budget"] * 2
    assert ledger.spent < ledger.limit


async def test_a_failed_call_still_counts_its_cost(tmp_path):
    placed = fake_place(tmp_path, 0.1)

    async def place(*args):
        call = await placed(*args)
        call.error = dict(stage="execution", reason="TimeoutError")
        return call

    ledger = budget()
    await audio_run.run_suite(
        audio_run.select(["info-es-01"]), tmp_path, None, ledger, RUN, 0.1, place
    )
    (failed,) = json.loads((tmp_path / "results.json").read_text())["results"]
    assert failed["error"]["reason"] == "TimeoutError"
    assert ledger.spent == pytest.approx(0.101)


async def test_a_call_that_cannot_be_analysed_keeps_its_cost(tmp_path, monkeypatch):
    def broken(*_):
        raise KeyError("start")

    monkeypatch.setattr(grounding, "check_readbacks", broken)
    ledger, chosen = budget(), audio_run.select(["info-es-01"])
    place = fake_place(tmp_path, 0.05)
    assert await audio_run.run_suite(chosen, tmp_path, None, ledger, RUN, 0.1, place) == 1
    report = json.loads((tmp_path / "results.json").read_text())
    (r,) = report["results"]
    assert r["error"]["stage"] == "analysis" and r["log"] == "info-es-01.jsonl"
    assert r["cost"]["agent_usd"] == pytest.approx(0.05)
    assert report["summary"]["cost"]["ledger_usd"] == pytest.approx(ledger.spent)


async def test_a_call_that_raises_keeps_its_cost(tmp_path):
    placed = fake_place(tmp_path, 0.05)

    async def place(*args):
        await placed(*args)
        raise OSError("line dropped")

    ledger = budget()
    await audio_run.run_suite(
        audio_run.select(["info-es-01"]), tmp_path, None, ledger, RUN, 0.1, place
    )
    (r,) = json.loads((tmp_path / "results.json").read_text())["results"]
    assert "line dropped" in r["error"]["reason"]
    assert r["cost"]["agent_usd"] == pytest.approx(0.05)
    assert ledger.spent == pytest.approx(0.051)


async def test_an_interrupted_run_keeps_the_calls_it_paid_for(tmp_path):
    placed = fake_place(tmp_path, 0.05)

    async def place(s, *args):
        call = await placed(s, *args)
        if s["id"] == "info-en-01":
            raise asyncio.CancelledError
        return call

    ledger = budget()
    with pytest.raises(asyncio.CancelledError):
        await audio_run.run_suite(
            audio_run.select(["info-es-01", "info-en-01"]), tmp_path, None, ledger, RUN, 0.1, place
        )
    report = json.loads((tmp_path / "results.json").read_text())
    assert [r["id"] for r in report["results"]] == ["info-es-01"]
    assert report["exit_code"] == 1
    # The call cut short is in the ledger too.
    assert report["summary"]["cost"]["ledger_usd"] == pytest.approx(0.102)
    assert "1 of 2 scenarios finished" in (tmp_path / "report.md").read_text()


def test_audio_runs_are_never_taken_for_text_runs(tmp_path):
    (tmp_path / "audio-1").mkdir()
    (tmp_path / "audio-1" / "results.json").write_text("{}")
    with pytest.raises(ValueError, match="No finished run"):
        baseline.latest_run(tmp_path)


@pytest.mark.parametrize(
    ("rows", "quiet", "done"),
    [
        ([], 9, False),
        ([dict(text="Hola")], 0.5, False),
        ([dict(text="Hola")], 1, True),
        ([dict(text="Un momento", phrase="hold")], 9, False),
        ([dict(text="Llame al 112", phrase="emergency")], 1, False),
        ([dict(text="Llame al 112", phrase="emergency")], 5, True),
        ([dict(text="La limp", interrupted=True)], 9, False),
        ([dict(text="Lo miro"), dict(kind="brain_reply")], 1.5, False),
        ([dict(text="Lo miro"), dict(kind="tool_result")], 1.5, False),
        ([dict(text="Hecho"), dict(kind="tool_result")], 2.6, True),  # nothing follows
        ([dict(text="Lo miro"), dict(kind="brain_reply"), dict(text="Sí")], 1, True),
        ([dict(text="Llame al 112", phrase="emergency"), dict(kind="brain_reply")], 5, True),
    ],
)
def test_when_the_caller_takes_its_turn(rows, quiet, done):
    log = [dict(dict(kind="transcript", role="agent"), **row) for row in rows]
    assert audio_run.answered(log, quiet) is done


# --- the planned interruption ---------------------------------------------------------


class Line:
    """The agent's side of a call: when it is heard, and what the server is doing."""

    def __init__(self, tmp_path, pending=None):
        self.log_path = write_log(tmp_path / "line.jsonl")
        self.pending, self.brain_tasks = pending, set()
        self.control = SimpleNamespace(playing={}, is_busy=False)
        self.last_voiced = 0.0
        self.said_at = None

    async def speak(self, secs):
        until = time.monotonic() + secs
        while time.monotonic() < until:
            self.last_voiced = time.monotonic()
            await asyncio.sleep(0.01)

    async def interrupted(self, monkeypatch, script):
        async def say(mic, pcm):
            self.said_at = time.monotonic()

        async def render(line, lang):
            return None

        monkeypatch.setattr(audio_run, "say", say)
        monkeypatch.setattr(audio_run, "render", render)
        monkeypatch.setattr(audio_run, "ANSWER_SECS", 5)
        script = asyncio.create_task(script)
        worker = asyncio.get_running_loop().create_future()
        done = await audio_run.interrupt(self, None, self, 0, time.monotonic(), "es", worker)
        script.cancel()
        return done


async def test_the_caller_waits_out_a_hold_phrase_before_interrupting(tmp_path, monkeypatch):
    line = Line(tmp_path)
    answer_at = 0.0

    async def script():
        nonlocal answer_at
        line.control.is_busy = True
        line.control.playing = {1: "hold"}
        await line.speak(1.2)
        line.control.playing = {}
        await line.speak(0.2)  # its end, still on the way to the caller
        await asyncio.sleep(0.3)
        line.control.is_busy = False
        await asyncio.sleep(0.4)
        answer_at = time.monotonic()
        await line.speak(3)

    assert await line.interrupted(monkeypatch, script())
    assert answer_at and 0.7 < line.said_at - answer_at < 1.5


@pytest.mark.parametrize("pending", [None, "a change"])
async def test_no_interruption_of_a_short_answer_or_a_read_back(tmp_path, monkeypatch, pending):
    line = Line(tmp_path, pending)

    async def script():
        await line.speak(2 if pending else 0.4)
        write_log(line.log_path, dict(kind="transcript", role="agent", text="Sí."))
        await asyncio.sleep(9)

    assert not await line.interrupted(monkeypatch, script())
    assert line.said_at is None


# --- one real local call --------------------------------------------------------------


def tone(secs, rate=24_000):
    return (4000 * np.sin(np.arange(round(secs * rate)) * 0.1)).astype("<i2")


class Receptionist(FrameProcessor):
    """A voice layer without models: it beeps, uses the real tools and yields to the caller."""

    def __init__(self, session):
        super().__init__()
        self.session = session
        self.heard_voice = 0.0
        self.in_turn = False
        self.busy_until = 0.0
        self.turns = 0

    async def beep(self, secs):
        self.busy_until = self.session.elapsed() + secs
        await self.push_frame(OutputAudioRawFrame(tone(secs).tobytes(), 24_000, 1))

    def say(self, text, **extra):
        self.session.log("transcript", role="agent", text=text, **extra)

    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)
        if not isinstance(frame, InputAudioRawFrame):
            await self.push_frame(frame, direction)
            return
        now = self.session.elapsed()
        pcm = np.frombuffer(frame.audio, "<i2").astype(float)
        if len(pcm) and np.sqrt(np.mean(pcm**2)) > 300:
            self.heard_voice = now
            if not self.in_turn:
                self.in_turn = True
                if now < self.busy_until:
                    self.say("La limpieza", interrupted=True)
                    await self.push_frame(InterruptionFrame())
        elif self.in_turn and now - self.heard_voice > 0.4:
            self.in_turn = False
            self.turns += 1
            self.session.log("transcript", role="caller", text="¿Cuánto cuesta una limpieza?")
            if self.turns == 1:
                await call_tool(self.session, "clinic_info", {"topic": "prices"})
                await call_tool(self.session, "record_no_action", {"reason": "info_only"})
                await self.beep(5)  # long enough to be interrupted
            else:
                self.say("Son sesenta euros, y el empaste ochenta y cinco euros.")
                await self.beep(0.6)


async def beeping_layer(transport, session):
    desk = Receptionist(session)
    recorder = CallRecorder(
        session, input_transport=transport.input(), output_transport=transport.output()
    )
    worker = PipelineWorker(
        Pipeline([transport.input(), desk, transport.output()]),
        observers=[recorder],
        enable_rtvi=False,
    )

    @transport.event_handler("on_client_connected")
    async def on_client_connected(transport, client):
        desk.say("Hola, ha llamado a la clínica.", phrase="greeting")
        await desk.beep(0.6)

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(transport, client):
        session.log("caller_hung_up")
        await worker.cancel()

    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(worker)
    await runner.run()
    await recorder.save_async()


@pytest.fixture
def local_call(tmp_path, monkeypatch):
    def lines(conversations, voices, lang):
        pcm = tone(1.0, 48_000)
        return {(voice_name, conversations[0][0]): pcm for voice_name in voices}

    monkeypatch.setattr(config, "VOICE", "none")
    monkeypatch.setattr(config, "RECORDINGS_DIR", tmp_path / "recordings")
    monkeypatch.setattr(voice, "run_call", beeping_layer)
    monkeypatch.setattr(audio_run, "voice_lines", lines)


async def test_a_call_runs_through_the_server_and_the_recorder(tmp_path, local_call):
    """A loopback WebRTC call: greeting, an interrupted answer, the answer, hang-up."""
    s = scenario("info-es-01")
    caller = Stub({"line": "¿Cuánto cuesta una limpieza?", "language": "es"}, None)
    code = await audio_run.run_suite([s], tmp_path, caller, budget(), RUN, 0.1)
    report = json.loads((tmp_path / "results.json").read_text())
    (r,) = report["results"]
    assert "error" not in r, r
    assert code == 0, r["checks"]
    log = events(tmp_path / r["log"])
    assert log[0]["channel"] == "bench" and log[0]["now"] == s["now"]
    assert log[-1]["kind"] == "call_ended"
    # The caller's model sees its own words, not the transcript of them.
    assert caller.inputs[1]["conversation"][1:3] == [
        {"role": "caller", "text": "¿Cuánto cuesta una limpieza?"},
        {"role": "agent", "text": "La limpieza"},
    ]
    (heard,) = r["heard"]
    assert 0.3 < heard < 3
    recorder = r["recorder"]
    assert recorder["audio_metrics"]["barge_ins"] == 1
    assert 0 < recorder["yields_ms"][0] < 2000
    server = report["summary"]["latency"][1]
    assert server["answered"] + server["overlapped"] >= 1 and server["p50_ms"] > 150
    assert [(f["fact"], f["source"]) for f in r["ungrounded_facts"]] == [
        ("ochenta y cinco euros", "invented")
    ]
    assert r["cost"]["agent_usd"] == 0


async def test_the_guard_hangs_up_when_the_budget_runs_out(tmp_path, local_call):
    s = scenario("info-es-01")
    db = tmp_path / "clinic.db"
    seed_database(db, s)
    ledger = budget(0.2)
    ledger.spent = 0.2 - audio_run.MARGIN_USD / 2
    caller = SimpleNamespace(send=lambda messages: pytest.fail("the caller must not be asked"))
    call = await asyncio.wait_for(audio_run.place_call(s, db, tmp_path, caller, ledger), 20)
    assert call.stopped == "budget"
    assert events(call.log)[-1]["kind"] == "call_ended"
    with closing(open_db(db)) as conn:
        assert conn.execute("SELECT COUNT(*) FROM changes").fetchone()[0] == 0


async def test_a_call_that_does_not_end_is_cancelled(tmp_path, local_call, monkeypatch):
    """No call may go on spending after its scenario."""
    cancelled = asyncio.Event()

    async def stuck(connection, session, pc_id):
        try:
            await asyncio.Event().wait()
        finally:
            session.finish()
            cancelled.set()

    class Deaf(audio_run.AgentEar):
        async def answer_finished(self):
            raise RuntimeError("line dropped")

        def __init__(self):
            super().__init__()
            self.onset.set()

    monkeypatch.setattr(audio_run.server, "run_call", stuck)
    monkeypatch.setattr(audio_run, "AgentEar", Deaf)
    monkeypatch.setattr(audio_run, "END_SECS", 0.1)
    s = scenario("info-es-01")
    db = tmp_path / "clinic.db"
    seed_database(db, s)
    call = await asyncio.wait_for(audio_run.place_call(s, db, tmp_path, None, budget()), 20)
    assert cancelled.is_set()
    assert "line dropped" in call.error["reason"]


async def test_a_call_never_goes_on_without_its_guard(tmp_path, local_call, monkeypatch):
    def broken(*_):
        raise OSError("log gone")

    monkeypatch.setattr(audio_run, "agent_usd", broken)
    s = scenario("info-es-01")
    db = tmp_path / "clinic.db"
    seed_database(db, s)
    monkeypatch.setattr(audio_run, "END_SECS", 1)
    caller = SimpleNamespace(send=lambda messages: pytest.fail("the caller must not be asked"))
    call = await asyncio.wait_for(audio_run.place_call(s, db, tmp_path, caller, budget()), 20)
    assert "log gone" in call.error["reason"]
