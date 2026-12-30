"""Save a text eval run as the baseline, or compare a run with it. Starts no model.

uv run python -m evals.baseline save       # newest run -> evals/baseline.json and .md
uv run python -m evals.baseline compare    # exit 1 when a check drops below it
"""

import argparse
import json
import sys
from pathlib import Path

from evals.scenarios import load_scenarios

BASELINE = Path(__file__).with_name("baseline.json")
RUNS = Path(__file__).resolve().parents[2] / "data" / "evals"


def latest_run(root: Path = RUNS) -> Path:
    runs = sorted(
        (p for p in root.glob("run-*/results.json") if p.is_file()),
        key=lambda p: (p.stat().st_mtime_ns, p.parent.name),
    )
    if not runs:
        raise ValueError(f"No finished run under {root}")
    return runs[-1]


def problems(report: dict, scenario_ids: set[str]) -> list[str]:
    """Why a run cannot stand for the whole suite: errors and gaps would inflate its rates."""
    results = report["results"]
    found = []
    for r in results:
        if "error" in r:
            err = r["error"]
            reason = f" ({err['reason']})" if err.get("reason") else ""
            found.append(f"{r['id']}: {err['stage']} error{reason}")
    seen: set[str] = set()
    dupes: set[str] = set()
    for r in results:
        sid = r["id"]
        if sid in seen:
            dupes.add(sid)
        seen.add(sid)
    if dupes:
        found.append(f"Duplicate scenarios: {', '.join(sorted(dupes))}")
    if missing := sorted(scenario_ids - seen):
        found.append(f"Scenarios not run: {', '.join(missing)}")
    if unknown := sorted(seen - scenario_ids):
        found.append(f"Unexpected scenarios: {', '.join(unknown)}")
    return found


def to_baseline(report: dict) -> dict:
    return {
        "scenarios": sorted(r["id"] for r in report["results"]),
        "summary": report["summary"],
        "failures": [
            {"id": r["id"], "check": check.get("item", name), "reason": check["reason"]}
            for r in report["results"]
            for name, check in r["checks"].items()
            if not check["pass"]
        ],
    }


def cell(stats: dict | None) -> str:
    return f"{stats['passed']}/{stats['total']} ({stats['rate']:.0%})" if stats else "–"


def plain(text: str) -> str:
    return " ".join(text.splitlines()).replace("|", "\\|")


def baseline_table(baseline: dict) -> str:
    lines = [
        "# Text eval baseline",
        "",
        "Written by `python -m evals.baseline save`; do not edit. These runs measure the",
        "brain's decisions, not what a voice layer says (contracts §13).",
    ]
    for group, title in (("check", "Check"), ("type", "Scenario type")):
        lines += ["", f"| {title} | Passed |", "|---|---|"]
        lines += [f"| {k} | {cell(v)} |" for k, v in baseline["summary"][group].items()]
    lines += ["", "## Failures", ""]
    lines += [
        f"- `{f['id']}` {plain(f['check'])}: {plain(f['reason'])}" for f in baseline["failures"]
    ] or ["None."]
    return "\n".join(lines) + "\n"


def compare(baseline: dict, report: dict) -> tuple[str, bool]:
    """A Markdown table of both runs, and whether the new one holds up."""
    before, after = baseline["summary"]["check"], report["summary"]["check"]
    issues = problems(report, set(baseline["scenarios"]))
    lines = ["| Check | Baseline | This run | |", "|---|---|---|---|"]
    for name in [*before, *(n for n in after if n not in before)]:
        old, new = before.get(name), after.get(name)
        dropped = old is not None and (new is None or new["rate"] < old["rate"])
        if dropped:
            issues.append(f"{name} dropped: {cell(old)} to {cell(new)}")
        lines.append(f"| {name} | {cell(old)} | {cell(new)} | {'dropped' if dropped else ''} |")
    verdict = [f"- {plain(issue)}" for issue in issues] or ["No check dropped."]
    extra: list[str] = []
    if issues and (failures := to_baseline(report)["failures"]):
        extra = [
            "",
            "## Failures in this run",
            "",
            *(f"- `{f['id']}` {plain(f['check'])}: {plain(f['reason'])}" for f in failures),
        ]
    return "\n".join([*lines, "", *verdict, *extra]) + "\n", not issues


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("save", "compare"))
    parser.add_argument("results", nargs="?", type=Path, help="results.json (default: newest run)")
    parser.add_argument("--baseline", type=Path, default=BASELINE)
    args = parser.parse_args(argv)
    try:
        path = args.results or latest_run()
        report = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(report, dict):
            raise ValueError(f"{path} must contain a JSON object")
        if args.command == "save":
            if found := problems(report, {s["id"] for s in load_scenarios()}):
                raise ValueError("Not a full clean run. " + "; ".join(found))
            baseline = to_baseline(report)
            text = json.dumps(baseline, indent=2, ensure_ascii=False) + "\n"
            args.baseline.write_text(text, encoding="utf-8")
            args.baseline.with_suffix(".md").write_text(baseline_table(baseline), encoding="utf-8")
            print(f"Saved {path} as {args.baseline}")
            return 0
        if not args.baseline.exists():
            raise ValueError(f"No baseline yet at {args.baseline}: save a full run first")
        saved = json.loads(args.baseline.read_text(encoding="utf-8"))
        if not isinstance(saved, dict):
            raise ValueError(f"{args.baseline} must contain a JSON object")
        table, ok = compare(saved, report)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    print(table, end="")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
