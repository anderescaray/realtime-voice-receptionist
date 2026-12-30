import json

import pytest

from evals import baseline
from evals.run import aggregate
from evals.scenarios import load_scenarios

IDS = [s["id"] for s in load_scenarios()]


def report(failing=(), ids=IDS, errors=()):
    results = []
    for sid in ids:
        checks = {
            "database": {"pass": sid not in failing, "reason": "a | b"},
            "scenario_1": {"pass": True, "reason": "ok", "item": "Repeats the time"},
        }
        result = {"id": sid, "type": sid.rsplit("-", 2)[0], "checks": checks}
        if sid in errors:
            result |= {"checks": {}, "error": {"stage": "execution", "reason": "timeout"}}
        results.append(result)
    return {"results": results, "summary": aggregate(results)}


@pytest.fixture
def files(tmp_path):
    def write(data):
        path = tmp_path / "results.json"
        path.write_text(json.dumps(data), encoding="utf-8")
        return str(path)

    target = str(tmp_path / "baseline.json")
    return write, ["--baseline", target], tmp_path


def test_save_then_compare(files, capsys):
    write, target, folder = files
    total = len(IDS)
    assert baseline.main(["save", write(report(failing=IDS[:2])), *target]) == 0
    table = (folder / "baseline.md").read_text()
    old_cell = f"{total - 2}/{total} ({(total - 2) / total:.0%})"
    new_cell = f"{total - 3}/{total} ({(total - 3) / total:.0%})"
    assert f"| database | {old_cell} |" in table
    assert f"- `{IDS[0]}` database: a \\| b" in table

    same = report(failing=IDS[2:4])  # other scenarios, same rate
    assert baseline.main(["compare", write(same), *target]) == 0
    assert baseline.main(["compare", write(report()), *target]) == 0
    capsys.readouterr()
    assert baseline.main(["compare", write(report(failing=IDS[:3])), *target]) == 1
    out = capsys.readouterr().out
    assert f"database dropped: {old_cell} to {new_cell}" in out
    assert "## Failures in this run" in out
    assert f"- `{IDS[0]}` database: a \\| b" in out


def test_an_incomplete_run_never_passes(files, capsys):
    write, target, _ = files
    broken = report(errors=IDS[:1])
    assert broken["summary"]["check"]["database"]["rate"] == 1  # the rates alone look perfect
    extra = report(ids=[*IDS, "extra-es-99"])
    duped = report(ids=[*IDS, IDS[0]])
    for data, reason in (
        (broken, "execution error (timeout)"),
        (report(ids=IDS[1:]), "not run"),
        (extra, "Unexpected scenarios: extra-es-99"),
        (duped, f"Duplicate scenarios: {IDS[0]}"),
    ):
        assert baseline.main(["save", write(data), *target]) == 2
        assert reason in capsys.readouterr().err
    baseline.main(["save", write(report()), *target])
    for data in (broken, report(ids=IDS[1:]), extra, duped):
        assert baseline.main(["compare", write(data), *target]) == 1


def test_judge_error_is_rejected(files, capsys):
    write, target, _ = files
    data = report()
    data["results"][0]["error"] = {"stage": "judge", "reason": "BudgetExceeded"}
    data["summary"] = aggregate(data["results"])
    assert baseline.main(["save", write(data), *target]) == 2
    assert "judge error (BudgetExceeded)" in capsys.readouterr().err


def test_a_check_that_disappears_is_a_drop():
    old = baseline.to_baseline(report())
    new = report()
    del new["summary"]["check"]["database"]
    table, ok = baseline.compare(old, new)
    assert not ok and "database dropped" in table


def test_new_check_and_markdown_formatting():
    old = baseline.to_baseline(report())
    assert "None.\n" in baseline.baseline_table(old)

    with_item_fail = report()
    with_item_fail["results"][0]["checks"]["scenario_1"] = {
        "pass": False,
        "reason": "line1\nline2 | pipe",
        "item": "Repeats the time",
    }
    md = baseline.baseline_table(baseline.to_baseline(with_item_fail))
    assert f"- `{IDS[0]}` Repeats the time: line1 line2 \\| pipe" in md

    new = report()
    new["summary"]["check"]["new_metric"] = {"passed": len(IDS), "total": len(IDS), "rate": 1.0}
    table, ok = baseline.compare(old, new)
    assert ok and "| new_metric | – |" in table


def test_missing_and_malformed_files(files, monkeypatch, capsys):
    write, target, _ = files
    assert baseline.main(["compare", write(report()), *target]) == 2
    assert "No baseline yet" in capsys.readouterr().err
    assert baseline.main(["save", write({"wrong": "shape"}), *target]) == 2
    assert "Error:" in capsys.readouterr().err
    assert baseline.main(["save", write(["not-a-dict"]), *target]) == 2
    assert "Error:" in capsys.readouterr().err
    monkeypatch.setattr(baseline, "latest_run", lambda: baseline.RUNS / "none")
    assert baseline.main(["compare", *target]) == 2


def test_latest_run(tmp_path):
    import os

    with pytest.raises(ValueError, match="No finished run"):
        baseline.latest_run(tmp_path)
    for name, age in (("run-b", 1), ("run-a", 2)):
        (tmp_path / name).mkdir()
        (tmp_path / name / "results.json").write_text("{}")
        os.utime(tmp_path / name / "results.json", (age, age))
    assert baseline.latest_run(tmp_path).parent.name == "run-a"


@pytest.mark.skipif(not baseline.BASELINE.exists(), reason="no baseline saved yet")
def test_committed_baseline_covers_the_suite():
    saved = json.loads(baseline.BASELINE.read_text(encoding="utf-8"))
    assert saved["scenarios"] == sorted(IDS), "scenarios changed: save a new baseline"
    assert baseline.BASELINE.with_suffix(".md").read_text(
        encoding="utf-8"
    ) == baseline.baseline_table(saved)
