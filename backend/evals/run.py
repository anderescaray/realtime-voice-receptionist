"""Run text evals with explicit live opt-in."""

import argparse
import asyncio
import json
import os
import tempfile
from collections import defaultdict
from importlib.util import find_spec
from pathlib import Path

from app.clinic import load_catalogue
from evals.budget import BudgetExceeded, Meter
from evals.checks import check_call, snapshot
from evals.models import AnthropicModel, TextModel, judge
from evals.scenarios import TYPES, load_scenarios, validate_shape
from evals.simulator import BrainFactory, default_brain, events, seed_database, simulate


def judge_timeline(log: list[dict]) -> list[dict]:
    """Keep action evidence in turn order for rubric items about saves and reasons."""
    fields = {
        "call_started": ("now", "language"),
        "transcript": ("role", "text", "phrase"),
        "tool_call": ("id", "name", "args"),
        "tool_result": ("id", "ok", "error"),
        "escalation": ("reason", "urgency", "trigger", "red_flags", "repeat"),
        "staged": ("change", "operation_key"),
        "saved": ("change", "operation_key"),
        "discarded": ("change", "by"),
        "outcome": ("result", "no_action_reason", "derived"),
    }
    result_fields = {
        "search_availability": ("slots", "blocked"),
        "clinic_info": ("topic", "text"),
        "list_appointments": ("appointments",),
        "confirm_pending": ("change", "appointment_id", "start", "already_saved"),
    }
    calls = {}
    timeline = []
    for event in log:
        kind = event["kind"]
        if kind not in fields:
            continue
        entry = {key: event[key] for key in ("kind", *fields[kind]) if key in event}
        if kind == "tool_call":
            calls[event["id"]] = event["name"]
        elif kind == "tool_result" and event["ok"]:
            if calls.get(event["id"]) == "find_patient":
                entry["matched"] = bool(event["result"].get("identified"))
            keys = result_fields.get(calls.get(event["id"]))
            if keys:
                result = event["result"]
                entry["result"] = {key: result[key] for key in keys if key in result}
        timeline.append(entry)
    return timeline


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
        durations = None
        if any(event.get("name") == "clinic_info" for event in log):
            durations = {t.treatment_id: t.minutes for t in load_catalogue(db).treatments}
    result = {"id": s["id"], "type": s["type"], "log": path.name, "checks": checks}
    try:
        checks.update(await judge(judge_model, s, judge_timeline(log), durations=durations))
    except Exception as exc:
        result["error"] = error_detail("judge", exc)
    return result


def error_detail(stage, exc):
    return {"stage": stage, "reason": f"{type(exc).__name__} {' '.join(str(exc).split())}"}


def aggregate(results):
    groups = {"check": defaultdict(list), "type": defaultdict(list)}
    for result in results:
        checks = result["checks"]
        for name, check in checks.items():
            key = "scenario_items" if name.startswith("scenario_") else name
            groups["check"][key].append(check["pass"])
        groups["type"][result["type"]].append(
            "error" not in result and all(c["pass"] for c in checks.values())
        )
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
                "checks": {},
                "error": error_detail("execution", exc),
            }
        results.append(result)
        if result.get("error", {}).get("reason", "").startswith(BudgetExceeded.__name__):
            break
    summary = aggregate(results)
    exit_code = int(any(stats["passed"] < stats["total"] for stats in summary["type"].values()))
    output = run_dir / "results.json"
    output.write_text(
        json.dumps(
            {"results": results, "summary": summary, "exit_code": exit_code},
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Text evals — {output}")
    for group, buckets in summary.items():
        for name, stats in buckets.items():
            print(f"{group} {name}  {stats['passed']}/{stats['total']} ({stats['rate']:.1%})")
    for result in results:
        if error := result.get("error"):
            print(f"ERROR {result['id']} {error['stage']} — {error['reason']}")
        for name, check in result["checks"].items():
            if not check["pass"]:
                print(f"FAIL {result['id']} {check.get('item', name)} — {check['reason']}")
    return exit_code


async def live(scenarios, max_usd=1.5):
    from anthropic import AsyncAnthropic

    from app.brain import AnthropicBrain, Brain

    root = Path(__file__).resolve().parents[2] / "data" / "evals"
    root.mkdir(exist_ok=True, parents=True)
    async with AsyncAnthropic(max_retries=0) as raw:
        client = Meter(raw, max_usd)
        caller = AnthropicModel(client, os.getenv("EVAL_CALLER_MODEL", "claude-haiku-5-5"))
        grader = AnthropicModel(
            client, os.getenv("EVAL_JUDGE_MODEL", "claude-sonnet-5-5"), structured_grades=True
        )
        try:
            return await run_suite(
                scenarios,
                Path(tempfile.mkdtemp(dir=root, prefix="run-")),
                caller,
                grader,
                lambda session: Brain(session, llm=AnthropicBrain(client)),
            )
        finally:
            print(f"Text evals USD {client.spent:.6f} of {max_usd:.2f} including failed reserves")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--scenario", nargs="+", action="extend", default=[])
    parser.add_argument("--type", choices=TYPES)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--max-usd", type=float, default=1.50)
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
    return asyncio.run(live(selected, args.max_usd))


if __name__ == "__main__":
    raise SystemExit(main())
