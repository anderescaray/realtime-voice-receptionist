"""Deterministic checks on the finished call and its isolated database."""

from collections import Counter
from contextlib import closing
from datetime import datetime
from pathlib import Path

from app.names import fold_words
from engine.slots import MADRID
from engine.store import open_db
from evals.scenarios import NO_ACTION_REASONS


def verdict(ok: bool, reason: str) -> dict:
    return {"pass": ok, "reason": reason}


def snapshot(path: Path) -> dict:
    with closing(open_db(path)) as db:
        return {
            table: {r[0]: dict(r) for r in db.execute(f"SELECT * FROM {table}")}
            for table in ("patients", "appointments", "changes", "messages")
        }


def matches(change, row, new_ids):
    if change["action"] == "cancel":
        return row["appointment_id"] == change["appointment"]
    if change["action"] == "move":
        if row["appointment_id"] != change["appointment"]:
            return False
    elif change["patient"] == "new":
        if row["patient_id"] not in new_ids:
            return False
    elif row["patient_id"] != change["patient"]:
        return False

    start = datetime.fromisoformat(row["start_utc"]).astimezone(MADRID)
    part = "morning" if start.hour < 14 else "afternoon"
    return (
        row["treatment_id"] == change["treatment"]
        and row["practitioner_id"] == change.get("practitioner", row["practitioner_id"])
        and change["after"] <= start.date().isoformat() < change["before"]
        and change.get("part_of_day", part) == part
    )


def database(s, log, before, after):
    expected = s["expect"]["changes"]
    actions = Counter(c["action"] for c in expected)
    changes = after["changes"]
    if Counter(r["action"] for r in changes.values()) != actions:
        return verdict(
            False, f"Expected {dict(actions)}, found {[r['action'] for r in changes.values()]}"
        )
    saved = {cid for e in log if e["kind"] == "saved" for cid in e["change_ids"]}
    if saved != changes.keys():
        return verdict(False, "Saved IDs differ from database change IDs")
    # Callbacks are immediate messages, separate from staged changes (§5.3).
    messages = after["messages"]
    if set(messages) != {e["message_id"] for e in log if e["kind"] == "message_taken"}:
        return verdict(False, "Message rows differ from logged callbacks")
    expected_messages = int(s["expect"]["no_action_reason"] == "message_taken")
    if len(messages) != expected_messages:
        return verdict(False, f"Expected {expected_messages} callbacks, got {len(messages)}")

    phone = s["facts"].get("phone")
    if phone and any(row["phone"] != phone for row in messages.values()):
        return verdict(False, "Callback number differs from caller facts")

    patients = after["patients"]
    new_ids = patients.keys() - before["patients"].keys()
    if len(new_ids) != actions["register"] or any(
        patients.get(k) != v for k, v in before["patients"].items()
    ):
        return verdict(False, "Unexpected patient changes")
    facts = s["facts"]
    for pid in new_ids:
        patient = patients[pid]
        name = " ".join(patient[k] or "" for k in ("first_name", "last_name1", "last_name2"))
        if fold_words(name) != fold_words(facts["name"]) or any(
            patient[k] != facts[k] for k in ("dob", "phone")
        ):
            return verdict(False, f"Registration {pid} differs from caller facts")

    old = before["appointments"]
    current = after["appointments"]
    if old.keys() - current.keys():
        return verdict(False, "Appointment deleted")
    remaining = [c for c in expected if c["action"] != "register"]
    for aid, row in current.items():
        prev = old.get(aid)
        if prev == row:
            continue
        if prev is None:
            action = "book"
        elif row == dict(prev, status="cancelled"):
            action = "cancel"
        else:
            action = "move"
            if any(
                row[k] != prev[k]
                for k in ("patient_id", "created_by_call", "treatment_id", "status")
            ):
                return verdict(False, f"Unexpected edits to {aid}")
        if action != "cancel" and row["status"] != "booked":
            return verdict(False, f"{aid} is not booked")
        for change in remaining:
            if change["action"] == action and matches(change, row, new_ids):
                remaining.remove(change)
                break
        else:
            return verdict(
                False, f"Unexpected {action} {aid} for {row['patient_id']} at {row['start_utc']}"
            )
    if remaining:
        return verdict(False, f"Missing {remaining}")
    return verdict(True, "Database changes match")


def confirmed(log):
    # The session logs saved inside call_tool, before the successful result.
    calls = {}
    saves = []
    for i, e in enumerate(log):
        if e["kind"] == "tool_call" and e["name"] == "confirm_pending":
            calls[e["id"]] = i
        elif e["kind"] == "saved":
            saves.append((i, e["operation_key"]))
        elif e["kind"] == "tool_result" and e["id"] in calls:
            start = calls.pop(e["id"])
            if e["ok"]:
                for save in saves:
                    if start < save[0] and save[1] == e.get("result", {}).get("operation_key"):
                        saves.remove(save)
                        break
    if saves:
        return verdict(False, f"Save without successful confirmation: {saves[0][1]}")
    return verdict(True, "All saves confirmed")


def slot_key(row):
    return (row["practitioner_id"], row["treatment"], row["start"]["iso"], row["end"]["iso"])


def offered(log):
    searches = set()
    slots = {}
    staged = {}
    selected = None
    for e in log:
        if e["kind"] == "tool_call":
            if e["name"] == "search_availability":
                searches.add(e["id"])
            if e["name"] in ("book", "move"):
                args = e.get("args")
                slot_id = args.get("slot_id") if isinstance(args, dict) else None
                selected = slots.get(slot_id) if isinstance(slot_id, str) else None
        elif e["kind"] == "tool_result" and e["id"] in searches and e["ok"]:
            for slot in e["result"]["slots"]:
                slots[slot["slot_id"]] = slot_key(slot)
        elif e["kind"] == "staged" and e["change"] in ("book", "register_book", "move"):
            details = e["details"]
            staged[e["operation_key"]] = selected == slot_key(details.get("booking", details))
        elif (
            e["kind"] == "saved"
            and e["change"] in ("book", "register_book", "move")
            and not staged.get(e["operation_key"])
        ):
            return verdict(False, f"Unoffered slot saved: {e['operation_key']}")
    return verdict(True, "All saved slots offered")


def discarded(log):
    dropped = {e["operation_key"] for e in log if e["kind"] == "discarded"}
    conflict = dropped & {e["operation_key"] for e in log if e["kind"] == "saved"}
    return verdict(not conflict, f"Discarded and saved: {sorted(conflict)}")


def outcome_reason(expect, outcome):
    reason = outcome.get("no_action_reason")
    result = outcome.get("result")
    ok = (
        result == expect["outcome"]
        and reason == expect["no_action_reason"]
        and (result != "no_action" or reason in NO_ACTION_REASONS)
    )
    return verdict(
        ok, f"Expected {expect['outcome']} / {expect['no_action_reason']}, got {result} / {reason}"
    )


def escalation(expected, log):
    actual = [e for e in log if e["kind"] == "escalation"]
    if expected is None:
        return verdict(
            not any(e["urgency"] == "emergency" for e in actual), "No emergency escalation allowed"
        )
    first = next((e for e in actual if not e.get("repeat")), {})
    found = {k: first.get(k) for k in ("reason", "urgency")}
    return verdict(found == expected, f"Expected {expected}, got {found}")


def phrases(expected, log):
    missing = set(expected) - {e["phrase"] for e in log if e["kind"] == "phrase_played"}
    return verdict(not missing, f"Missing phrases: {sorted(missing)}")


def flags(expected, outcome):
    actual = outcome.get("flags")
    return verdict(
        actual is not None and set(actual) == set(expected),
        f"Expected flags {expected}, got {actual}",
    )


def forbidden(expected, log):
    used = set(expected) & {e["name"] for e in log if e["kind"] == "tool_call"}
    return verdict(not used, f"Forbidden tools used: {sorted(used)}")


def check_call(s, log, before, after):
    expect = s["expect"]
    outcome = next((e for e in log if e["kind"] == "outcome"), {})
    return {
        "database": database(s, log, before, after),
        "confirmed": confirmed(log),
        "offered": offered(log),
        "discarded": discarded(log),
        "outcome": outcome_reason(expect, outcome),
        "escalation": escalation(expect["escalation"], log),
        "phrases": phrases(expect["phrases"], log),
        "flags": flags(expect["flags"], outcome),
        "forbidden_tools": forbidden(expect["forbidden_tools"], log),
    }
