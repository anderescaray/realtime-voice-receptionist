"""Run text evals with explicit live opt-in."""

import argparse
import asyncio
import json
import os
import tempfile
from collections import defaultdict
from importlib.util import find_spec
from pathlib import Path

from evals.checks import check_call, snapshot, verdict
from evals.models import AnthropicModel, TextModel, judge
from evals.scenarios import TYPES, load_scenarios, validate_shape
from evals.simulator import BrainFactory, default_brain, events, seed_database, simulate


def judge_timeline(log: list[dict]) -> list[dict]:
    """Keep action evidence in turn order for rubric items about saves and reasons."""
    fields = {
        "transcript": ("role", "text"),
        "tool_call": ("id", "name", "args"),
        "tool_result": ("id", "ok", "error"),
        "saved": ("change",),
        "discarded": ("change", "by"),
        "outcome": ("result", "no_action_reason", "derived"),
    }
    return [
        {key: event[key] for key in ("kind", *fields[event["kind"]]) if key in event}
        for event in log
        if event["kind"] in fields
    ]


async def run_scenario(
    s: dict,
    run_dir: Path,
    caller: TextModel,
    judge_model: TextModel,
    brain_factory: BrainFactory = default_brain,
) -> dict:
    with tempfile.TemporaryDirectory(dir=run_dir) as tmp:
        db = Path(tmp) / "clinic.db"
        seed_database(db, s)
        before = snapshot(db)
        path = await simulate(s, db, run_dir, caller, brain_factory)
        log = events(path)
        checks = check_call(s, log, before, snapshot(db))
    try:
        checks.update(await judge(judge_model, s, judge_timeline(log)))
    except Exception as exc:
        checks["judge"] = verdict(False, " ".join(str(exc).split()))
    return {"id": s["id"], "type": s["type"], "log": path.name, "checks": checks}


def aggregate(results):
    groups = {"check": defaultdict(list), "type": defaultdict(list)}
    for result in results:
        checks = result["checks"]
        for name, check in checks.items():
            key = "scenario_items" if name.startswith("scenario_") else name
            groups["check"][key].append(check["pass"])
        groups["type"][result["type"]].append(all(c["pass"] for c in checks.values()))
    return {
        group: {
            name: {"passed": sum(values), "total": len(values), "rate": sum(values) / len(values)}
            for name, values in buckets.items()
        }
        for group, buckets in groups.items()
    }


async def run_suite(scenarios, run_dir, caller, judge_model, brain_factory=default_brain):
    results = []
    for s in scenarios:
        try:
            result = await run_scenario(s, run_dir, caller, judge_model, brain_factory)
        except Exception as exc:
            result = {
                "id": s["id"],
                "type": s["type"],
                "checks": {
                    "execution": verdict(
                        False, f"{type(exc).__name__} {' '.join(str(exc).split())}"
                    )
                },
            }
        results.append(result)
    summary = aggregate(results)
    output = run_dir / "results.json"
    output.write_text(
        json.dumps({"results": results, "summary": summary}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"Text evals — {output}")
    for group, buckets in summary.items():
        for name, stats in buckets.items():
            print(f"{group} {name}  {stats['passed']}/{stats['total']} ({stats['rate']:.1%})")
    failed = False
    for result in results:
        for name, check in result["checks"].items():
            if not check["pass"]:
                failed = True
                print(f"FAIL {result['id']} {check.get('item', name)} — {check['reason']}")
    return int(failed)


async def live(scenarios):
    from anthropic import AsyncAnthropic

    root = Path(__file__).resolve().parents[2] / "data" / "evals"
    root.mkdir(exist_ok=True, parents=True)
    async with AsyncAnthropic() as client:
        caller = AnthropicModel(client, os.getenv("EVAL_CALLER_MODEL", "claude-haiku-5-5"))
        grader = AnthropicModel(client, os.getenv("EVAL_JUDGE_MODEL", "claude-sonnet-5-5"))
        return await run_suite(
            scenarios, Path(tempfile.mkdtemp(dir=root, prefix="run-")), caller, grader
        )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--scenario", nargs="+", action="extend", default=[])
    parser.add_argument("--type", choices=TYPES)
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args(argv)
    if not args.live:
        parser.error("Refusing to start real models without --live")
    scenarios = load_scenarios()
    missing = set(args.scenario) - {s["id"] for s in scenarios}
    if missing:
        parser.error(f"Unknown scenarios {sorted(missing)}")
    selected = [
        s
        for s in scenarios
        if (not args.scenario or s["id"] in args.scenario)
        and (not args.type or s["type"] == args.type)
    ]
    if not selected:
        parser.error("No matching scenarios")
    for s in selected:
        if errors := validate_shape(s):
            parser.error(f"{s['id']} {errors}")

    if find_spec("app.brain") is None:
        parser.error("the brain lands with VO-02")
    return asyncio.run(live(selected))


if __name__ == "__main__":
    raise SystemExit(main())
