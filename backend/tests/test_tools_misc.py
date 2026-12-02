"""Tests for specs, validator, error handling, triage, messages, no-action, info, escalation."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

from app import clinic, tools
from app.tools import ERROR_CODES, TOOL_SPECS, call_tool, tools_for_session
from engine.store import open_db
from tests.tools_fixtures import (
    TRIAGE_NO_FLAGS,
    FakeControl,
    anchor_now,
    build_seeded_db,
    find_patient_id,
    invoke,
    make_session,
    read_events,
)

_TC_ID_RE = re.compile(r"^tc_[0-9a-f]{8}$")

EXPECTED_TOOL_ORDER = [
    "find_patient",
    "register_patient",
    "list_appointments",
    "search_availability",
    "book",
    "move",
    "cancel",
    "confirm_pending",
    "discard_pending",
    "record_triage",
    "take_message",
    "record_no_action",
    "clinic_info",
    "escalate",
]

EXPECTED_REQUIRED: dict[str, list[str]] = {
    "find_patient": ["name", "dob"],
    "register_patient": ["first", "last1", "dob", "phone"],
    "list_appointments": ["patient_id"],
    "search_availability": ["treatment"],
    "book": ["slot_id", "patient_id", "treatment"],
    "move": ["appointment_id", "slot_id"],
    "cancel": ["appointment_id"],
    "confirm_pending": [],
    "discard_pending": [],
    "record_triage": [
        "pain",
        "swelling",
        "fever",
        "breathing_difficulty",
        "trauma",
        "heavy_bleeding",
    ],
    "take_message": ["name", "phone", "text"],
    "record_no_action": ["reason"],
    "clinic_info": ["topic"],
    "escalate": ["reason", "urgency"],
}

EXPECTED_ERROR_CODES = {
    "bad_arguments",
    "too_many_dob_attempts",
    "lookup_first",
    "already_registered",
    "bad_phone",
    "bad_dob",
    "not_identified",
    "wrong_patient",
    "unknown_treatment",
    "unknown_practitioner",
    "bad_range",
    "slot_not_offered",
    "treatment_mismatch",
    "slot_taken",
    "same_day",
    "too_soon",
    "patient_overlap",
    "pending_exists",
    "triage_required",
    "appointment_not_seen",
    "appointment_started",
    "nothing_pending",
    "no_caller_reply",
    "caller_said_no",
    "change_saved",
    "unknown_reason",
    "unknown_topic",
    "store_unavailable",
}


def test_tool_specs_shape_order_required_and_deep_copy(tmp_path: Path) -> None:
    session = make_session(tmp_path)
    try:
        assert len(TOOL_SPECS) == 14
        assert [s["name"] for s in TOOL_SPECS] == EXPECTED_TOOL_ORDER

        for spec in TOOL_SPECS:
            assert set(spec.keys()) == {"name", "description", "parameters"}
            assert isinstance(spec["description"], str) and spec["description"].strip()
            params = spec["parameters"]
            assert params["type"] == "object"
            assert params["additionalProperties"] is False
            assert params["required"] == EXPECTED_REQUIRED[spec["name"]]
            assert set(params["required"]).issubset(params["properties"].keys())

        # Closed vocabularies appear as enums and date fields declare format: date.
        by_name = {s["name"]: s["parameters"]["properties"] for s in TOOL_SPECS}
        assert by_name["find_patient"]["dob"]["format"] == "date"
        assert by_name["register_patient"]["dob"]["format"] == "date"
        assert by_name["search_availability"]["after"]["format"] == "date"
        assert by_name["search_availability"]["before"]["format"] == "date"
        assert set(by_name["search_availability"]["treatment"]["enum"]) == set(tools.TREATMENTS)
        assert set(by_name["search_availability"]["part_of_day"]["enum"]) == {
            "morning",
            "afternoon",
        }
        assert set(by_name["book"]["treatment"]["enum"]) == set(tools.TREATMENTS)
        assert set(by_name["record_no_action"]["reason"]["enum"]) == set(tools.NO_ACTION_REASONS)
        assert set(by_name["clinic_info"]["topic"]["enum"]) == set(clinic.TOPICS)
        assert set(by_name["escalate"]["reason"]["enum"]) == set(tools.ESCALATION_REASONS)
        assert set(by_name["escalate"]["urgency"]["enum"]) == {"emergency", "urgent", "routine"}

        # tools_for_session returns deep copies.
        copy1 = tools_for_session(session)
        assert copy1 == TOOL_SPECS
        copy1[0]["description"] = "MUTATED"
        copy1[0]["parameters"]["required"].append("mutated")
        copy1.pop()

        copy2 = tools_for_session(session)
        assert len(copy2) == 14
        assert copy2[0]["description"] != "MUTATED"
        assert "mutated" not in copy2[0]["parameters"]["required"]
    finally:
        session.finish()


async def test_call_tool_validation_json_and_logging(tmp_path: Path) -> None:
    db_path = build_seeded_db(tmp_path)
    session = make_session(tmp_path, db_path=db_path, now=anchor_now())
    try:
        # Unknown tool -> bad_arguments.
        r_unk = await invoke(session, "does_not_exist", {})
        assert r_unk["ok"] is False and r_unk["error"] == "bad_arguments"

        # Bad JSON string, JSON non-object strings, non-dict python value -> bad_arguments.
        for bad_args in ("{bad json", "null", "[1, 2]", '"hello"', 42):
            r_bad = await invoke(session, "clinic_info", bad_args)  # type: ignore[arg-type]
            assert r_bad["ok"] is False and r_bad["error"] == "bad_arguments"

        # Valid JSON string works.
        r_json = await invoke(
            session, "clinic_info", json.dumps({"topic": "hours"}), tool_call_id="tc_custom01"
        )
        assert r_json["ok"] is True and r_json["topic"] == "hours"

        # None args works for zero-arg tool.
        r_none = await invoke(session, "discard_pending", None)
        assert r_none["ok"] is False and r_none["error"] == "nothing_pending"

        # Extra key -> bad_arguments.
        r_extra = await invoke(session, "clinic_info", {"topic": "hours", "extra": "nope"})
        assert r_extra["ok"] is False and r_extra["error"] == "bad_arguments"

        # Missing required key -> bad_arguments.
        r_miss = await invoke(session, "find_patient", {"name": "Ana Ruiz"})
        assert r_miss["ok"] is False and r_miss["error"] == "bad_arguments"

        # Wrong types: bool for string, string/int for bool, int for string, None for string.
        assert (await invoke(session, "clinic_info", {"topic": True}))["error"] == "bad_arguments"
        assert (await invoke(session, "clinic_info", {"topic": 123}))["error"] == "bad_arguments"
        assert (await invoke(session, "clinic_info", {"topic": None}))["error"] == "bad_arguments"
        bad_triage_str: dict[str, Any] = {**TRIAGE_NO_FLAGS, "pain": "yes"}
        bad_triage_int: dict[str, Any] = {**TRIAGE_NO_FLAGS, "pain": 1}
        assert (await invoke(session, "record_triage", bad_triage_str))["error"] == "bad_arguments"
        assert (await invoke(session, "record_triage", bad_triage_int))["error"] == "bad_arguments"

        # Empty / whitespace required string without specific error code -> bad_arguments.
        assert (await invoke(session, "find_patient", {"name": "   ", "dob": "1990-01-01"}))[
            "error"
        ] == "bad_arguments"

        # Verify every call logged `tool_call` followed by `tool_result` with matching `id`.
        events = read_events(session)
        tool_events = [e for e in events if e["kind"] in ("tool_call", "tool_result")]
        assert len(tool_events) % 2 == 0
        custom_seen = False
        for i in range(0, len(tool_events), 2):
            call_ev, res_ev = tool_events[i], tool_events[i + 1]
            assert call_ev["kind"] == "tool_call"
            assert res_ev["kind"] == "tool_result"
            assert call_ev["id"] == res_ev["id"]
            if call_ev["id"] == "tc_custom01":
                custom_seen = True
                assert res_ev["ok"] is True
                assert "result" in res_ev and res_ev["result"]["topic"] == "hours"
            else:
                assert _TC_ID_RE.fullmatch(call_ev["id"])
            if res_ev["ok"] is False:
                assert res_ev["error"] in ERROR_CODES
                assert isinstance(res_ev["message"], str) and res_ev["message"]
        assert custom_seen
    finally:
        session.finish()


async def test_call_tool_unexpected_exception_logs_tool_error_and_returns_store_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session = make_session(tmp_path, db_path=tmp_path / "missing.db")
    try:
        # 1. CatalogueUnavailable in clinic_info falls into the generic exception path.
        r_cat = await invoke(session, "clinic_info", {"topic": "hours"}, tool_call_id="tc_cat0001")
        assert r_cat["ok"] is False
        assert r_cat["error"] == "store_unavailable"

        # 2. Monkeypatched handler raising RuntimeError never raises out of call_tool.
        async def boom(_session: Any, _args: dict[str, Any]) -> dict[str, Any]:
            raise RuntimeError("boom inside handler")

        monkeypatch.setitem(tools._HANDLERS, "discard_pending", boom)
        r_boom = await call_tool(session, "discard_pending", {}, tool_call_id="tc_boom001")
        assert r_boom["ok"] is False
        assert r_boom["error"] == "store_unavailable"

        events = read_events(session)
        errors = [e for e in events if e["kind"] == "tool_error"]
        assert len(errors) == 2
        assert errors[0]["id"] == "tc_cat0001"
        assert errors[0]["name"] == "clinic_info"
        assert "CatalogueUnavailable" in errors[0]["error"]

        assert errors[1]["id"] == "tc_boom001"
        assert errors[1]["name"] == "discard_pending"
        assert "RuntimeError" in errors[1]["error"]
        assert "boom inside handler" in errors[1]["error"]

        # Both calls still logged tool_call before and tool_result after.
        for tc_id in ("tc_cat0001", "tc_boom001"):
            seq = [e["kind"] for e in events if e.get("id") == tc_id]
            assert seq == ["tool_call", "tool_error", "tool_result"]
    finally:
        session.finish()


async def test_record_triage_clean_red_flag_and_control_none(tmp_path: Path) -> None:
    db_path = build_seeded_db(tmp_path)
    now = anchor_now()

    # 1. No flags -> no escalation, unlocks urgency search.
    control1 = FakeControl()
    s1 = make_session(tmp_path, db_path=db_path, now=now, control=control1, call_id="tr_clean_01")
    try:
        res = await invoke(s1, "record_triage", TRIAGE_NO_FLAGS)
        assert res["ok"] is True
        assert res["red_flags"] == []
        assert res["emergency_phrase_played"] is False
        assert control1.played == []
        assert [e for e in read_events(s1) if e["kind"] == "escalation"] == []

        avail = await invoke(s1, "search_availability", {"treatment": "urgency"})
        assert avail["ok"] is True
    finally:
        s1.finish()

    # 2. Trauma red flag with FakeControl -> plays emergency, logs escalation with trigger: triage.
    control2 = FakeControl()
    s2 = make_session(tmp_path, db_path=db_path, now=now, control=control2, call_id="tr_trauma01")
    try:
        res = await invoke(s2, "record_triage", {**TRIAGE_NO_FLAGS, "trauma": True})
        assert res["ok"] is True
        assert res["red_flags"] == ["red_flag_trauma"]
        assert res["emergency_phrase_played"] is True
        assert control2.played == ["emergency"]
        assert "next" in res and "112" in res["next"]

        escs = [e for e in read_events(s2) if e["kind"] == "escalation"]
        assert len(escs) == 1
        assert escs[0]["trigger"] == "triage"
        assert escs[0]["reason"] == "red_flag_trauma"
        assert escs[0]["urgency"] == "emergency"
        assert escs[0]["red_flags"] == ["red_flag_trauma"]
    finally:
        s2.finish()

    # 3. Multiple flags with control=None (matcher-free headless session) works cleanly.
    s3 = make_session(tmp_path, db_path=db_path, now=now, control=None, call_id="tr_none_001")
    try:
        res = await invoke(
            s3,
            "record_triage",
            {
                "pain": True,
                "swelling": True,
                "fever": True,
                "breathing_difficulty": False,
                "trauma": False,
                "heavy_bleeding": True,
            },
        )
        assert res["ok"] is True
        assert res["red_flags"] == ["red_flag_swelling_fever", "red_flag_bleeding"]
        assert res["emergency_phrase_played"] is True

        escs = [e for e in read_events(s3) if e["kind"] == "escalation"]
        assert len(escs) == 1
        assert escs[0]["trigger"] == "triage"
        assert escs[0]["reason"] == "red_flag_swelling_fever"
    finally:
        s3.finish()


async def test_take_message_saves_row_normalizes_phone_and_urgent_flag(tmp_path: Path) -> None:
    db_path = build_seeded_db(tmp_path)
    now = anchor_now()
    session = make_session(tmp_path, db_path=db_path, now=now, call_id="msg_tool_01")
    try:
        # Validation failures.
        assert (
            await invoke(
                session, "take_message", {"name": "   ", "phone": "612345678", "text": "hi"}
            )
        )["error"] == "bad_arguments"
        assert (
            await invoke(session, "take_message", {"name": "Ana", "phone": "612345678", "text": ""})
        )["error"] == "bad_arguments"
        assert (
            await invoke(
                session,
                "take_message",
                {"name": "Ana", "phone": "612345678", "text": "hi", "urgent": "yes"},
            )
        )["error"] == "bad_arguments"
        assert (
            await invoke(session, "take_message", {"name": "Ana", "phone": "12345", "text": "hi"})
        )["error"] == "bad_phone"
        assert (await invoke(session, "take_message", {"name": "Ana", "phone": "", "text": "hi"}))[
            "error"
        ] == "bad_phone"

        # Routine message (default urgent=False) with UK number.
        r1 = await invoke(
            session,
            "take_message",
            {"name": "Sofía", "phone": "+44 20 7946 0123", "text": "Llamar por la tarde"},
        )
        assert r1["ok"] is True
        assert r1["urgent"] is False
        assert r1["message_id"].startswith("m_")

        # Urgent message with 00-prefixed number.
        r2 = await invoke(
            session,
            "take_message",
            {
                "name": "Sofía",
                "phone": "0034 612-345-678",
                "text": "Dolor fuerte, pide devolución hoy",
                "urgent": True,
            },
        )
        assert r2["ok"] is True
        assert r2["urgent"] is True

        check = open_db(db_path)
        try:
            rows = {
                str(r["message_id"]): dict(r)
                for r in check.execute(
                    "SELECT * FROM messages WHERE call_id = ?", (session.call_id,)
                ).fetchall()
            }
            assert rows[r1["message_id"]]["phone"] == "+442079460123"
            assert rows[r1["message_id"]]["urgent"] == 0
            assert rows[r2["message_id"]]["phone"] == "+34612345678"
            assert rows[r2["message_id"]]["urgent"] == 1
        finally:
            check.close()
    finally:
        session.finish()

    outcome = [e for e in read_events(session) if e["kind"] == "outcome"][0]
    assert "urgent_callback" in outcome["flags"]
    assert outcome["no_action_reason"] == "message_taken"


async def test_record_no_action_and_change_saved(tmp_path: Path) -> None:
    db_path = build_seeded_db(tmp_path)
    now = anchor_now()

    # 1. Unknown reason, then valid reasons (last wins in outcome).
    s1 = make_session(tmp_path, db_path=db_path, now=now, call_id="noact_00001")
    try:
        r_bad = await invoke(s1, "record_no_action", {"reason": "just_browsing"})
        assert r_bad["ok"] is False and r_bad["error"] == "unknown_reason"

        r1 = await invoke(s1, "record_no_action", {"reason": "info_only"})
        assert r1 == {"ok": True, "reason": "info_only"}
        r2 = await invoke(s1, "record_no_action", {"reason": "caller_declined"})
        assert r2 == {"ok": True, "reason": "caller_declined"}
    finally:
        s1.finish()

    outcome1 = [e for e in read_events(s1) if e["kind"] == "outcome"][0]
    assert outcome1["result"] == "no_action"
    assert outcome1["no_action_reason"] == "caller_declined"
    assert outcome1["derived"] is False

    # 2. After a save, record_no_action refuses with change_saved.
    s2 = make_session(tmp_path, db_path=db_path, now=now, call_id="noact_00002")
    try:
        pid = find_patient_id(s2.db)
        s2.identify(pid)
        search = await invoke(s2, "search_availability", {"treatment": "checkup"})
        slot = search["slots"][0]
        await invoke(
            s2, "book", {"slot_id": slot["slot_id"], "patient_id": pid, "treatment": "checkup"}
        )
        s2.log("transcript", role="agent", text=f"Cita el {slot['start']['spoken']}.")
        s2.log("transcript", role="caller", text="sí")
        assert (await invoke(s2, "confirm_pending", {}))["ok"] is True

        r_after = await invoke(s2, "record_no_action", {"reason": "info_only"})
        assert r_after["ok"] is False and r_after["error"] == "change_saved"
    finally:
        s2.finish()


async def test_clinic_info_all_topics_both_languages_and_unknown_topic(tmp_path: Path) -> None:
    db_path = build_seeded_db(tmp_path)
    for lang in ("es", "en"):
        session = make_session(
            tmp_path, db_path=db_path, now=anchor_now(), language=lang, call_id=f"info_{lang}_001"
        )
        try:
            for topic in clinic.TOPICS:
                res = await invoke(session, "clinic_info", {"topic": topic})
                assert res["ok"] is True
                assert res["topic"] == topic
                assert isinstance(res["text"], str) and res["text"].strip()

            bad = await invoke(session, "clinic_info", {"topic": "parking"})
            assert bad["ok"] is False and bad["error"] == "unknown_topic"
        finally:
            session.finish()

        outcome = [e for e in read_events(session) if e["kind"] == "outcome"][0]
        assert outcome["no_action_reason"] == "info_only"
        assert outcome["derived"] is True


async def test_escalate_refusals_routine_and_emergency_once(tmp_path: Path) -> None:
    db_path = build_seeded_db(tmp_path)
    control = FakeControl()
    session = make_session(
        tmp_path, db_path=db_path, now=anchor_now(), control=control, call_id="esc_tool_01"
    )
    try:
        # unknown_reason and bad urgency.
        r_bad_r = await invoke(
            session, "escalate", {"reason": "not_a_reason", "urgency": "routine"}
        )
        assert r_bad_r["ok"] is False and r_bad_r["error"] == "unknown_reason"

        r_bad_u = await invoke(
            session, "escalate", {"reason": "wants_human", "urgency": "critical"}
        )
        assert r_bad_u["ok"] is False and r_bad_u["error"] == "bad_arguments"

        # routine logs escalation without playing anything.
        r_routine = await invoke(
            session,
            "escalate",
            {"reason": "medical_advice_request", "urgency": "routine"},
        )
        assert r_routine == {
            "ok": True,
            "reason": "medical_advice_request",
            "urgency": "routine",
            "emergency_phrase_played": False,
        }
        assert control.played == []

        # emergency plays once; second emergency call does not replay.
        r_em1 = await invoke(
            session,
            "escalate",
            {"reason": "red_flag_breathing", "urgency": "emergency"},
        )
        assert r_em1["ok"] is True
        assert r_em1["emergency_phrase_played"] is True
        assert control.played == ["emergency"]

        r_em2 = await invoke(
            session,
            "escalate",
            {"reason": "red_flag_bleeding", "urgency": "emergency"},
        )
        assert r_em2["ok"] is True
        assert r_em2["emergency_phrase_played"] is False
        assert control.played == ["emergency"]

        escs = [e for e in read_events(session) if e["kind"] == "escalation"]
        assert len(escs) == 3
        assert escs[0]["urgency"] == "routine" and escs[0]["trigger"] == "escalate"
        assert escs[1]["urgency"] == "emergency" and "repeat" not in escs[1]
        assert escs[2]["urgency"] == "emergency" and escs[2]["repeat"] is True
    finally:
        session.finish()


def test_error_codes_matches_contract_and_all_seen_codes_are_valid() -> None:
    assert ERROR_CODES == EXPECTED_ERROR_CODES


@pytest.mark.parametrize("failing_kind", ["tool_call", "tool_result"])
async def test_call_tool_never_raises_when_the_log_cannot_be_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failing_kind: str
) -> None:
    session = make_session(tmp_path, db_path=build_seeded_db(tmp_path), now=anchor_now())
    real_log = session.log

    def flaky_log(kind: str, **data: Any) -> None:
        if kind == failing_kind:
            raise OSError("disk full")
        real_log(kind, **data)

    monkeypatch.setattr(session, "log", flaky_log)
    try:
        result = await call_tool(session, "discard_pending", {})
        if failing_kind == "tool_call":
            assert result["error"] == "store_unavailable"
        else:
            assert result["error"] == "nothing_pending"  # the handler's real result
    finally:
        monkeypatch.setattr(session, "log", real_log)
        session.finish()
