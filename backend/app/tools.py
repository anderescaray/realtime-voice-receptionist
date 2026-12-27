"""Clinic tools exposed to the brain model (contracts §5, §6.2, §8).

Tools validate arguments, enforce per-call lookup and timing rules, and delegate
staging, confirmation, emergencies, messages and outcomes to `CallSession` and
`engine`. Nothing in this module reads the wall clock (contracts §1.4).
"""

from __future__ import annotations

import contextlib
import copy
import json
import re
import secrets
from collections.abc import Awaitable, Callable
from datetime import UTC, date, datetime, timedelta
from typing import Any

from app import clinic
from app.names import name_matches, words_present
from app.session import PROVISIONAL_PATIENT_ID, CallSession
from app.spoken import iso, spoken_datetime
from engine.slots import (
    MADRID,
    PARTS_OF_DAY,
    URGENCY,
    SlotSearchError,
    check_slot,
    search_slots,
)
from engine.store import (
    Booking,
    Cancel,
    Move,
    NewPatient,
    add_message,
    all_patients,
    booked_appointments,
    patient_exists,
    practitioner_names,
)

# Closed vocabularies (contracts §5.4–§5.8).

ERROR_CODES: frozenset[str] = frozenset(
    {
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
)

TREATMENTS: tuple[str, ...] = (
    "checkup",
    "cleaning",
    "filling",
    "extraction",
    "ortho_consult",
    "urgency",
)

NO_ACTION_REASONS: tuple[str, ...] = (
    "info_only",
    "message_taken",
    "no_suitable_slot",
    "caller_declined",
    "not_identified",
    "out_of_scope",
    "emergency_referred",
    "technical_failure",
    "caller_hung_up",
)

ESCALATION_REASONS: tuple[str, ...] = (
    "red_flag_breathing",
    "red_flag_swelling_fever",
    "red_flag_trauma",
    "red_flag_bleeding",
    "medical_advice_request",
    "wants_human",
    "complaint",
    "other",
)

ESCALATION_URGENCIES: tuple[str, ...] = ("emergency", "urgent", "routine")

# Tool schemas in the exact order of contracts §5.3.

TOOL_SPECS: list[dict[str, Any]] = [
    {
        "name": "find_patient",
        "description": (
            "Look up an existing patient by full name and date of birth to identify them "
            "for this call; call before accessing appointments or registering a new patient. "
            "Follow the returned hint (`check_details` or `ask_second_surname`), and on "
            "`too_many_dob_attempts` stop looking up records and offer to take a message."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "The patient's spoken full name (first name and surname(s)).",
                },
                "dob": {
                    "type": "string",
                    "format": "date",
                    "description": "The patient's date of birth in YYYY-MM-DD format.",
                },
            },
            "required": ["name", "dob"],
            "additionalProperties": False,
        },
    },
    {
        "name": "register_patient",
        "description": (
            "Stage a new patient registration and identify them under a provisional ID "
            "usable by `book` in this call (which extends the same pending change); call "
            "only after `find_patient` found no match. On `already_registered`, look them "
            "up with `find_patient`; on `bad_phone` or `bad_dob`, ask the caller to repeat."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "first": {"type": "string", "description": "Patient's first name."},
                "last1": {"type": "string", "description": "Patient's first surname."},
                "last2": {
                    "type": "string",
                    "description": "Patient's second surname, if given.",
                },
                "dob": {
                    "type": "string",
                    "format": "date",
                    "description": "Patient's date of birth in YYYY-MM-DD format.",
                },
                "phone": {
                    "type": "string",
                    "description": "Callback phone number (Spanish 9-digit or international).",
                },
            },
            "required": ["first", "last1", "dob", "phone"],
            "additionalProperties": False,
        },
    },
    {
        "name": "list_appointments",
        "description": (
            "List the identified patient's upcoming booked appointments; call before "
            "moving or cancelling an appointment. Requires `find_patient` first and "
            "refuses any patient ID other than the currently identified patient."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "patient_id": {
                    "type": "string",
                    "description": "The identified patient's ID.",
                },
            },
            "required": ["patient_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "search_availability",
        "description": (
            "Search up to 5 bookable appointment slots for a treatment, plus why any "
            "practitioner has no slot in the range; offer only returned slots. For "
            "`urgency`, call `record_triage` first (`triage_required`); on `bad_range` or "
            "`treatment_mismatch`, adjust the dates or practitioner and search again."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "treatment": {
                    "type": "string",
                    "enum": list(TREATMENTS),
                    "description": "The clinic treatment ID to search for.",
                },
                "practitioner_id": {
                    "type": "string",
                    "description": "Optional practitioner ID to filter by.",
                },
                "after": {
                    "type": "string",
                    "format": "date",
                    "description": "Optional inclusive earliest date (YYYY-MM-DD).",
                },
                "before": {
                    "type": "string",
                    "format": "date",
                    "description": "Optional inclusive latest date (YYYY-MM-DD).",
                },
                "part_of_day": {
                    "type": "string",
                    "enum": list(PARTS_OF_DAY),
                    "description": "Optional time-of-day filter: morning (<14:00) or afternoon.",
                },
            },
            "required": ["treatment"],
            "additionalProperties": False,
        },
    },
    {
        "name": "book",
        "description": (
            "Stage a booking for an offered slot and the identified patient, returning a "
            "summary to read back before asking for a clear yes and calling `confirm_pending`. "
            "On `slot_taken` or `patient_overlap`, search again; on `pending_exists`, "
            "confirm or discard the current staged change first."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "slot_id": {
                    "type": "string",
                    "description": "A slot ID returned by `search_availability` in this call.",
                },
                "patient_id": {
                    "type": "string",
                    "description": "The identified patient's ID (or provisional ID `p_new1`).",
                },
                "treatment": {
                    "type": "string",
                    "enum": list(TREATMENTS),
                    "description": "Treatment ID matching the offered slot.",
                },
            },
            "required": ["slot_id", "patient_id", "treatment"],
            "additionalProperties": False,
        },
    },
    {
        "name": "move",
        "description": (
            "Stage moving a previously listed future appointment to an offered slot for "
            "the same treatment, then read back both old and new times before `confirm_pending`. "
            "Requires `list_appointments` and `search_availability` first; on `slot_taken` "
            "or `patient_overlap`, search for another slot."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "appointment_id": {
                    "type": "string",
                    "description": "Appointment ID returned by `list_appointments` in this call.",
                },
                "slot_id": {
                    "type": "string",
                    "description": "Replacement slot ID returned by `search_availability`.",
                },
            },
            "required": ["appointment_id", "slot_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "cancel",
        "description": (
            "Stage cancelling a previously listed future appointment, then read back its "
            "details and get a clear yes before `confirm_pending`. Requires `list_appointments` "
            "first and refuses appointments that have already started."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "appointment_id": {
                    "type": "string",
                    "description": "Appointment ID returned by `list_appointments` in this call.",
                },
            },
            "required": ["appointment_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "confirm_pending",
        "description": (
            "Save the currently staged change after the caller has replied with a clear yes "
            "in a turn following your read-back. On `caller_said_no`, ask one closed "
            "yes-or-no question (or inform the caller nothing was saved if `discarded: true`); "
            "on `slot_taken`, search for another slot."
        ),
        "parameters": {
            "type": "object",
            "properties": {},
            "required": [],
            "additionalProperties": False,
        },
    },
    {
        "name": "discard_pending",
        "description": (
            "Discard the currently staged change (including a staged registration) when the "
            "caller changes their mind or before staging a different change."
        ),
        "parameters": {
            "type": "object",
            "properties": {},
            "required": [],
            "additionalProperties": False,
        },
    },
    {
        "name": "record_triage",
        "description": (
            "Record all six urgent-pain triage answers before searching for `urgency` slots. "
            "If any red flag is present, code automatically plays the emergency instruction "
            "and logs an escalation; follow the returned `next` guidance."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "pain": {"type": "boolean", "description": "Caller reports dental pain."},
                "swelling": {"type": "boolean", "description": "Caller reports facial swelling."},
                "fever": {"type": "boolean", "description": "Caller reports fever."},
                "breathing_difficulty": {
                    "type": "boolean",
                    "description": "Caller reports trouble breathing or swallowing.",
                },
                "trauma": {
                    "type": "boolean",
                    "description": "Caller reports a blow or accident to the face or mouth.",
                },
                "heavy_bleeding": {
                    "type": "boolean",
                    "description": "Caller reports bleeding that will not stop.",
                },
            },
            "required": [
                "pain",
                "swelling",
                "fever",
                "breathing_difficulty",
                "trauma",
                "heavy_bleeding",
            ],
            "additionalProperties": False,
        },
    },
    {
        "name": "take_message",
        "description": (
            "Save a callback message for clinic staff immediately (not staged); use for "
            "requests outside diary actions, after `too_many_dob_attempts`, or with "
            "`urgent: true` when no same-day urgency slot is available. On `bad_phone`, "
            "ask the caller to repeat their phone number."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Caller or patient's name."},
                "phone": {
                    "type": "string",
                    "description": "Callback phone number (Spanish 9-digit or international).",
                },
                "text": {"type": "string", "description": "Short summary of the callback request."},
                "urgent": {
                    "type": "boolean",
                    "description": "True for urgent-pain callbacks needing same-day staff review.",
                },
            },
            "required": ["name", "phone", "text"],
            "additionalProperties": False,
        },
    },
    {
        "name": "record_no_action",
        "description": (
            "Record why the call ended without saving any diary change; may be called "
            "again if the reason changes (the last call wins). Refused with `change_saved` "
            "if a change was already saved in this call."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "reason": {
                    "type": "string",
                    "enum": list(NO_ACTION_REASONS),
                    "description": "Closed reason code explaining why nothing was changed.",
                },
            },
            "required": ["reason"],
            "additionalProperties": False,
        },
    },
    {
        "name": "clinic_info",
        "description": (
            "Return the clinic catalogue text for one topic in the call's language; use "
            "before stating hours, location, prices, insurance, treatments, payment or "
            "contact details."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "topic": {
                    "type": "string",
                    "enum": list(clinic.TOPICS),
                    "description": "Catalogue topic to retrieve.",
                },
            },
            "required": ["topic"],
            "additionalProperties": False,
        },
    },
    {
        "name": "escalate",
        "description": (
            "Log an escalation for red flags, medical-advice requests, complaints or "
            "human-transfer requests. Setting `urgency` to `emergency` makes code play "
            "the recorded emergency instruction (subject to playback limits)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "reason": {
                    "type": "string",
                    "enum": list(ESCALATION_REASONS),
                    "description": "Closed escalation reason code.",
                },
                "urgency": {
                    "type": "string",
                    "enum": list(ESCALATION_URGENCIES),
                    "description": "Urgency level: emergency, urgent or routine.",
                },
            },
            "required": ["reason", "urgency"],
            "additionalProperties": False,
        },
    },
]

_SPECS_BY_NAME: dict[str, dict[str, Any]] = {spec["name"]: spec for spec in TOOL_SPECS}

# Required string fields that each tool validates itself so it can return a more
# specific error code (e.g. `bad_dob`, `bad_phone`, `unknown_treatment`) when empty.
_SPECIFIC_EMPTY_FIELDS: dict[str, frozenset[str]] = {
    "find_patient": frozenset({"dob"}),
    "register_patient": frozenset({"dob", "phone"}),
    "search_availability": frozenset({"treatment"}),
    "take_message": frozenset({"phone"}),
    "record_no_action": frozenset({"reason"}),
    "clinic_info": frozenset({"topic"}),
    "escalate": frozenset({"reason"}),
}

_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_PHONE_STRIP_RE = re.compile(r"[\s.\-()]")
_E164_RE = re.compile(r"^\+[0-9]{8,15}$")
_ES_LOCAL_RE = re.compile(r"^[6789][0-9]{8}$")
# A country code said without "plus": Spanish, or British without its leading 0. The
# exact lengths keep a misheard Spanish number with extra digits out.
_BARE_PREFIX_RE = re.compile(r"^(?:34[6789][0-9]{8}|44[1-9][0-9]{9})$")

_REFUSAL_MESSAGES: dict[str, str] = {
    "unknown_treatment": (
        "That treatment is not in the clinic catalogue, so choose one of the listed treatments."
    ),
    "unknown_practitioner": (
        "No practitioner with that ID works at the clinic, so choose a listed practitioner "
        "or omit it."
    ),
    "treatment_mismatch": (
        "That practitioner or slot does not match the requested treatment, so search again."
    ),
    "bad_range": (
        "The requested date range or part of day is invalid, so ask for valid dates within "
        "the booking window."
    ),
    "slot_taken": (
        "That slot is no longer available, so search availability again and offer another time."
    ),
    "patient_overlap": (
        "The patient already has another booked appointment overlapping that time, so offer "
        "a different slot."
    ),
    "same_day": (
        "Same-day appointments are only allowed for urgency visits, so offer a slot starting "
        "from tomorrow."
    ),
    "too_soon": (
        "A same-day urgency slot must start after the minimum lead time, so offer a later "
        "slot or take an urgent callback message."
    ),
    "store_unavailable": (
        "The clinic system hit an unexpected error and could not complete that request."
    ),
}


def tools_for_session(session: CallSession) -> list[dict[str, Any]]:
    """Return deep copies of all 14 clinic tool specifications for `session`."""
    _ = session
    return copy.deepcopy(TOOL_SPECS)


def normalize_phone(raw: str) -> str | None:
    """Normalise a spoken phone number to E.164, or return `None` when invalid."""
    cleaned = _PHONE_STRIP_RE.sub("", raw)
    if not cleaned:
        return None
    if cleaned.startswith("00"):
        cleaned = "+" + cleaned[2:]
    if _E164_RE.fullmatch(cleaned):
        return cleaned
    if _ES_LOCAL_RE.fullmatch(cleaned):
        return "+34" + cleaned
    if _BARE_PREFIX_RE.fullmatch(cleaned):
        return "+" + cleaned
    return None


def _parse_iso_date(text: str) -> date | None:
    if not _DATE_RE.fullmatch(text):
        return None
    year, month, day = (int(part) for part in text.split("-"))
    try:
        return date(year, month, day)
    except ValueError:
        return None


def _time_pair(moment: datetime, lang: str) -> dict[str, str]:
    return {"iso": iso(moment), "spoken": spoken_datetime(moment, lang)}


def _refuse(code: str, message: str) -> dict[str, Any]:
    return {"ok": False, "error": code, "message": message}


def _refusal_message(code: str) -> str:
    return _REFUSAL_MESSAGES.get(
        code, "That request could not be completed with the given details."
    )


def _check_slot_timing(session: CallSession, *, treatment: str, start: datetime) -> str | None:
    """Re-check same-day and urgency lead-time rules against `session.now`."""
    today = session.now.date()
    start_day = start.astimezone(MADRID).date()
    if start_day == today:
        if treatment != URGENCY:
            return "same_day"
        cutoff = session.now.astimezone(UTC) + timedelta(
            minutes=session.settings.urgency_lead_minutes
        )
        if start.astimezone(UTC) < cutoff:
            return "too_soon"
    return None


def _parse_raw_args(args: Any) -> tuple[dict[str, Any] | None, Any, str | None]:
    """Return `(parsed_dict, logged_args, error_message)` for raw `call_tool` args."""
    if args is None:
        return {}, {}, None
    if isinstance(args, str):
        try:
            decoded = json.loads(args)
        except ValueError:
            return None, args, "Tool arguments must be valid JSON representing an object."
        if not isinstance(decoded, dict):
            return None, decoded, "Tool arguments must decode to a JSON object."
        return decoded, dict(decoded), None
    if isinstance(args, dict):
        return args, dict(args), None
    return None, args, "Tool arguments must be a JSON object."


def _validate_args(name: Any, parsed: dict[str, Any]) -> dict[str, Any] | None:
    """Validate structure, required keys, unknown keys, and JSON types (no enum/format)."""
    if not isinstance(name, str):
        return _refuse("bad_arguments", "Tool name must be a string.")
    spec = _SPECS_BY_NAME.get(name)
    if spec is None:
        return _refuse("bad_arguments", f"Unknown tool '{name}'.")

    params = spec["parameters"]
    properties: dict[str, dict[str, Any]] = params["properties"]
    required: list[str] = params["required"]

    unknown = [key for key in parsed if key not in properties]
    if unknown:
        return _refuse(
            "bad_arguments",
            f"Unexpected argument(s) for {name}: {', '.join(sorted(str(k) for k in unknown))}.",
        )

    missing = [key for key in required if key not in parsed]
    if missing:
        return _refuse(
            "bad_arguments",
            f"Missing required argument(s) for {name}: {', '.join(missing)}.",
        )

    allow_empty = _SPECIFIC_EMPTY_FIELDS.get(name, frozenset())
    for key, value in parsed.items():
        expected_type = properties[key]["type"]
        if expected_type == "string":
            if not isinstance(value, str):
                return _refuse("bad_arguments", f"Argument '{key}' must be a string.")
            if key in required and key not in allow_empty and not value.strip():
                return _refuse("bad_arguments", f"Argument '{key}' must not be empty.")
        elif expected_type == "boolean":
            if not isinstance(value, bool):
                return _refuse("bad_arguments", f"Argument '{key}' must be a boolean.")
        else:  # pragma: no cover - schemas only declare string and boolean
            return _refuse("bad_arguments", f"Unsupported schema type for '{key}'.")

    return None


# --- individual tool handlers ----------------------------------------------


async def _handle_find_patient(session: CallSession, args: dict[str, Any]) -> dict[str, Any]:
    if session.dob_failures >= session.settings.max_dob_failures:
        return _refuse(
            "too_many_dob_attempts",
            "Too many failed date-of-birth attempts in this call; stop looking up records "
            "and offer to take a message for the clinic.",
        )

    dob_text: str = args["dob"]
    dob_date = _parse_iso_date(dob_text)
    if dob_date is None or dob_date > session.now.date():
        return _refuse(
            "bad_dob",
            "The date of birth must be a valid calendar date in YYYY-MM-DD format and not "
            "in the future.",
        )

    session.note("find_patient")
    spoken_name: str = args["name"]
    patients = all_patients(session.db)
    name_matched = [
        row
        for row in patients
        if name_matches(spoken_name, str(row["first_name"]), str(row["last_name1"]))
    ]
    match_count = min(len(name_matched), 4)
    dob_matched = [row for row in name_matched if str(row["dob"]) == dob_text]

    selected = None
    if len(dob_matched) == 1:
        selected = dob_matched[0]
    elif len(dob_matched) > 1:
        narrowed = [row for row in dob_matched if words_present(spoken_name, row["last_name2"])]
        if len(narrowed) == 1:
            selected = narrowed[0]
        else:
            return {
                "ok": True,
                "identified": None,
                "name_matches": match_count,
                "hint": "ask_second_surname",
            }
    else:
        if name_matched:
            session.dob_failures += 1
        return {
            "ok": True,
            "identified": None,
            "name_matches": match_count,
            "hint": "check_details",
        }

    patient_id = str(selected["patient_id"])
    identified = {
        "patient_id": patient_id,
        "first_name": str(selected["first_name"]),
        "last_name1": str(selected["last_name1"]),
    }
    switched = session.identify(patient_id)
    payload: dict[str, Any] = {"ok": True, "identified": identified}
    if not switched:
        payload["acting_for_unchanged"] = True
        payload["message"] = (
            "A change is still pending for another patient, so the call keeps acting for "
            "the current patient until that pending change is confirmed or discarded."
        )
    return payload


async def _handle_register_patient(session: CallSession, args: dict[str, Any]) -> dict[str, Any]:
    dob_text: str = args["dob"]
    dob_date = _parse_iso_date(dob_text)
    if dob_date is None or dob_date > session.now.date():
        return _refuse(
            "bad_dob",
            "The date of birth must be a valid calendar date in YYYY-MM-DD format and not "
            "in the future.",
        )

    phone_e164 = normalize_phone(args["phone"])
    if phone_e164 is None:
        return _refuse(
            "bad_phone",
            "That phone number is not valid, so ask the caller to repeat a Spanish or "
            "international phone number.",
        )

    if not session.has_noted("find_patient"):
        return _refuse(
            "lookup_first",
            "Look up the patient with find_patient before registering a new patient record.",
        )

    if session.pending is not None:
        return _refuse(
            "pending_exists",
            "Another change is already staged, so confirm or discard it before registering "
            "a new patient.",
        )

    raw_last2 = args.get("last2")
    last2 = raw_last2.strip() or None if raw_last2 is not None else None
    new_patient = NewPatient(
        first=args["first"].strip(),
        last1=args["last1"].strip(),
        last2=last2,
        dob=dob_text,
        phone=phone_e164,
        language=session.language,
    )
    if patient_exists(session.db, new_patient):
        return _refuse(
            "already_registered",
            "A patient with that exact name and date of birth is already registered, so "
            "identify them with find_patient instead.",
        )

    staged = session.stage_register(new_patient)
    return {
        "ok": True,
        "patient_id": staged.provisional_patient_id,
        "change": staged.kind,
        "operation_key": staged.operation_key,
        "next": (
            "You can call book for this patient now (which extends the same pending change), "
            "or read the details back, ask for a clear yes, and call confirm_pending."
        ),
    }


async def _handle_list_appointments(session: CallSession, args: dict[str, Any]) -> dict[str, Any]:
    if session.identified is None:
        return _refuse(
            "not_identified",
            "No patient is identified yet, so look up the patient with find_patient first.",
        )
    patient_id: str = args["patient_id"]
    if patient_id != session.identified:
        return _refuse(
            "wrong_patient",
            "This call is acting for a different patient, so only list appointments for "
            "the currently identified patient.",
        )
    if patient_id == PROVISIONAL_PATIENT_ID:
        return {"ok": True, "appointments": []}

    rows = booked_appointments(session.db, patient_id, now=session.now)
    items: list[dict[str, Any]] = []
    for row in rows:
        aid = str(row["appointment_id"])
        session.remember_appointment(row)
        seen = session.appointments_seen[aid]
        items.append(
            {
                "appointment_id": aid,
                "treatment": seen.treatment,
                "practitioner_id": seen.practitioner_id,
                "practitioner_name": str(row["practitioner_name"]),
                "start": _time_pair(seen.start, session.language),
                "end": _time_pair(seen.end, session.language),
            }
        )
    return {"ok": True, "appointments": items}


async def _handle_search_availability(session: CallSession, args: dict[str, Any]) -> dict[str, Any]:
    treatment: str = args["treatment"]
    if treatment not in TREATMENTS:
        return _refuse("unknown_treatment", _refusal_message("unknown_treatment"))

    part_of_day: str | None = args.get("part_of_day")
    if part_of_day is not None and part_of_day not in PARTS_OF_DAY:
        return _refuse("bad_range", _refusal_message("bad_range"))

    after_date: date | None = None
    if "after" in args:
        after_date = _parse_iso_date(args["after"])
        if after_date is None:
            return _refuse("bad_range", _refusal_message("bad_range"))

    before_date: date | None = None
    if "before" in args:
        before_date = _parse_iso_date(args["before"])
        if before_date is None:
            return _refuse("bad_range", _refusal_message("bad_range"))

    first_bookable = (
        session.now.date() if treatment == URGENCY else session.now.date() + timedelta(days=1)
    )
    if (after_date is not None and before_date is not None and after_date > before_date) or (
        before_date is not None and before_date < first_bookable
    ):
        return _refuse("bad_range", _refusal_message("bad_range"))

    if treatment == URGENCY and session.triage is None:
        return _refuse(
            "triage_required",
            "Ask the urgent-pain triage questions and call record_triage before searching "
            "for urgency availability.",
        )

    search_patient_id = (
        None if session.identified in (None, PROVISIONAL_PATIENT_ID) else session.identified
    )
    try:
        found = search_slots(
            session.db,
            now=session.now,
            treatment=treatment,
            practitioner_id=args.get("practitioner_id"),
            after=after_date,
            before=before_date,
            part_of_day=part_of_day,
            patient_id=search_patient_id,
            horizon_days=session.settings.horizon_days,
            urgency_lead_minutes=session.settings.urgency_lead_minutes,
        )
    except SlotSearchError as exc:
        return _refuse(exc.code, _refusal_message(exc.code))

    names = practitioner_names(session.db)
    slots_out: list[dict[str, Any]] = []
    for slot in found.slots:
        slot_id = session.offer_slot(slot)
        slots_out.append(
            {
                "slot_id": slot_id,
                "practitioner_id": slot.practitioner_id,
                "practitioner_name": names.get(slot.practitioner_id, slot.practitioner_id),
                "treatment": slot.treatment,
                "start": _time_pair(slot.start, session.language),
                "end": _time_pair(slot.end, session.language),
                "same_day": slot.same_day,
            }
        )

    if not slots_out:
        session.note("search_empty")

    return {
        "ok": True,
        "slots": slots_out,
        "blocked": [entry.as_dict() for entry in found.blocked],
        "window_start": found.window_start.isoformat(),
        "window_end": found.window_end.isoformat(),
    }


async def _handle_book(session: CallSession, args: dict[str, Any]) -> dict[str, Any]:
    if session.identified is None:
        return _refuse(
            "not_identified",
            "No patient is identified yet, so look up or register the patient before booking.",
        )
    patient_id: str = args["patient_id"]
    if patient_id != session.identified:
        return _refuse(
            "wrong_patient",
            "This call is acting for a different patient, so only book for the identified patient.",
        )

    slot_id: str = args["slot_id"]
    offered = session.slots_offered.get(slot_id)
    if offered is None:
        return _refuse(
            "slot_not_offered",
            "That slot ID was not offered in this call, so search availability and pick "
            "a returned slot.",
        )

    treatment: str = args["treatment"]
    if treatment != offered.treatment:
        return _refuse(
            "treatment_mismatch",
            "That slot was offered for a different treatment, so search availability for "
            "the requested treatment.",
        )

    if treatment == URGENCY and session.triage is None:
        return _refuse(
            "triage_required",
            "Ask the urgent-pain triage questions and call record_triage before booking "
            "an urgency slot.",
        )

    timing_err = _check_slot_timing(session, treatment=offered.treatment, start=offered.start)
    if timing_err is not None:
        return _refuse(timing_err, _refusal_message(timing_err))

    pending = session.pending
    can_extend = (
        pending is not None
        and pending.kind == "register"
        and pending.provisional_patient_id == patient_id
    )
    if pending is not None and not can_extend:
        return _refuse(
            "pending_exists",
            "Another change is already staged, so confirm or discard it before booking.",
        )

    check_patient_id = None if patient_id == PROVISIONAL_PATIENT_ID else patient_id
    try:
        live_err = check_slot(
            session.db,
            now=session.now,
            practitioner_id=offered.practitioner_id,
            treatment=offered.treatment,
            start=offered.start,
            patient_id=check_patient_id,
            horizon_days=session.settings.horizon_days,
            urgency_lead_minutes=session.settings.urgency_lead_minutes,
        )
    except SlotSearchError as exc:
        return _refuse(exc.code, _refusal_message(exc.code))
    if live_err is not None:
        return _refuse(live_err, _refusal_message(live_err))

    staged = session.stage_booking(
        Booking(
            patient_id=patient_id,
            practitioner_id=offered.practitioner_id,
            treatment=offered.treatment,
            start=offered.start,
            end=offered.end,
        )
    )
    names = practitioner_names(session.db)
    return {
        "ok": True,
        "change": staged.kind,
        "operation_key": staged.operation_key,
        "summary": {
            "patient_id": patient_id,
            "treatment": offered.treatment,
            "practitioner_id": offered.practitioner_id,
            "practitioner_name": names.get(offered.practitioner_id, offered.practitioner_id),
            "start": _time_pair(offered.start, session.language),
            "end": _time_pair(offered.end, session.language),
        },
        "next": (
            "Read these booking details back to the caller, ask for a clear yes, and then "
            "call confirm_pending."
        ),
    }


async def _handle_move(session: CallSession, args: dict[str, Any]) -> dict[str, Any]:
    if session.identified is None:
        return _refuse(
            "not_identified",
            "No patient is identified yet, so look up the patient before moving an appointment.",
        )

    appointment_id: str = args["appointment_id"]
    seen = session.appointments_seen.get(appointment_id)
    if seen is None:
        return _refuse(
            "appointment_not_seen",
            "That appointment was not looked up in this call, so call list_appointments first.",
        )

    if seen.patient_id != session.identified:
        return _refuse(
            "wrong_patient",
            "That appointment belongs to a different patient than the one this call is acting for.",
        )

    if seen.start.astimezone(UTC) <= session.now.astimezone(UTC):
        return _refuse(
            "appointment_started",
            "That appointment has already started or passed and can no longer be moved.",
        )

    slot_id: str = args["slot_id"]
    offered = session.slots_offered.get(slot_id)
    if offered is None:
        return _refuse(
            "slot_not_offered",
            "That slot ID was not offered in this call, so search availability and pick "
            "a returned slot.",
        )

    if offered.treatment != seen.treatment:
        return _refuse(
            "treatment_mismatch",
            "The replacement slot is for a different treatment than the appointment being moved.",
        )

    timing_err = _check_slot_timing(session, treatment=offered.treatment, start=offered.start)
    if timing_err is not None:
        return _refuse(timing_err, _refusal_message(timing_err))

    if session.pending is not None:
        return _refuse(
            "pending_exists",
            "Another change is already staged, so confirm or discard it before moving.",
        )

    try:
        live_err = check_slot(
            session.db,
            now=session.now,
            practitioner_id=offered.practitioner_id,
            treatment=offered.treatment,
            start=offered.start,
            patient_id=seen.patient_id,
            exclude_appointment_id=appointment_id,
            horizon_days=session.settings.horizon_days,
            urgency_lead_minutes=session.settings.urgency_lead_minutes,
        )
    except SlotSearchError as exc:
        return _refuse(exc.code, _refusal_message(exc.code))
    if live_err is not None:
        return _refuse(live_err, _refusal_message(live_err))

    staged = session.stage_move(
        Move(
            appointment_id=appointment_id,
            patient_id=seen.patient_id,
            seen_practitioner_id=seen.practitioner_id,
            seen_start=seen.start,
            seen_end=seen.end,
            practitioner_id=offered.practitioner_id,
            start=offered.start,
            end=offered.end,
        )
    )
    names = practitioner_names(session.db)
    return {
        "ok": True,
        "change": staged.kind,
        "operation_key": staged.operation_key,
        "summary": {
            "appointment_id": appointment_id,
            "treatment": seen.treatment,
            "from_practitioner_id": seen.practitioner_id,
            "from_practitioner_name": names.get(seen.practitioner_id, seen.practitioner_id),
            "from_start": _time_pair(seen.start, session.language),
            "from_end": _time_pair(seen.end, session.language),
            "practitioner_id": offered.practitioner_id,
            "practitioner_name": names.get(offered.practitioner_id, offered.practitioner_id),
            "start": _time_pair(offered.start, session.language),
            "end": _time_pair(offered.end, session.language),
        },
        "next": (
            "Read the new day and time back to the caller, ask for a "
            "clear yes, and then call confirm_pending."
        ),
    }


async def _handle_cancel(session: CallSession, args: dict[str, Any]) -> dict[str, Any]:
    if session.identified is None:
        return _refuse(
            "not_identified",
            "No patient is identified yet, so look up the patient before cancelling "
            "an appointment.",
        )

    appointment_id: str = args["appointment_id"]
    seen = session.appointments_seen.get(appointment_id)
    if seen is None:
        return _refuse(
            "appointment_not_seen",
            "That appointment was not looked up in this call, so call list_appointments first.",
        )

    if seen.patient_id != session.identified:
        return _refuse(
            "wrong_patient",
            "That appointment belongs to a different patient than the one this call is acting for.",
        )

    if seen.start.astimezone(UTC) <= session.now.astimezone(UTC):
        return _refuse(
            "appointment_started",
            "That appointment has already started or passed and can no longer be cancelled.",
        )

    if session.pending is not None:
        return _refuse(
            "pending_exists",
            "Another change is already staged, so confirm or discard it before cancelling.",
        )

    staged = session.stage_cancel(
        Cancel(
            appointment_id=appointment_id,
            patient_id=seen.patient_id,
            seen_practitioner_id=seen.practitioner_id,
            seen_start=seen.start,
            seen_end=seen.end,
        )
    )
    names = practitioner_names(session.db)
    return {
        "ok": True,
        "change": staged.kind,
        "operation_key": staged.operation_key,
        "summary": {
            "appointment_id": appointment_id,
            "treatment": seen.treatment,
            "practitioner_id": seen.practitioner_id,
            "practitioner_name": names.get(seen.practitioner_id, seen.practitioner_id),
            "start": _time_pair(seen.start, session.language),
            "end": _time_pair(seen.end, session.language),
        },
        "next": (
            "Read the appointment to be cancelled back to the caller, ask for a clear yes, "
            "and then call confirm_pending."
        ),
    }


async def _handle_confirm_pending(session: CallSession, _args: dict[str, Any]) -> dict[str, Any]:
    return await session.confirm()


async def _handle_discard_pending(session: CallSession, _args: dict[str, Any]) -> dict[str, Any]:
    if session.pending is None:
        return _refuse("nothing_pending", "There is no staged change to discard.")
    dropped = session.discard(by="tool")
    return {"ok": True, "discarded": dropped.kind}


async def _handle_record_triage(session: CallSession, args: dict[str, Any]) -> dict[str, Any]:
    red_flags = session.record_triage(args)
    if red_flags:
        played = await session.emergency(
            trigger="triage",
            reason=red_flags[0],
            red_flags=red_flags,
        )
        if played:
            next_hint = (
                "Code has already played the emergency instruction to call 112 or go to an "
                "emergency department; do not repeat it word for word, never give medical "
                "advice, and only take a message or book an urgency slot if the caller asks."
            )
        else:
            next_hint = (
                "The emergency instruction was already played or could not be played; remind "
                "the caller in your own words to call 112 or go to an emergency department, "
                "never give medical advice, and only take a message or book an urgency slot "
                "if the caller asks."
            )
        return {
            "ok": True,
            "red_flags": red_flags,
            "emergency_phrase_played": played,
            "next": next_hint,
        }

    return {
        "ok": True,
        "red_flags": [],
        "emergency_phrase_played": False,
        "next": (
            "No red flags were reported; you may now search urgency availability with "
            "search_availability."
        ),
    }


async def _handle_take_message(session: CallSession, args: dict[str, Any]) -> dict[str, Any]:
    phone_e164 = normalize_phone(args["phone"])
    if phone_e164 is None:
        return _refuse(
            "bad_phone",
            "That phone number is not valid, so ask the caller to repeat a Spanish or "
            "international phone number.",
        )

    urgent = bool(args.get("urgent", False))
    message_id = add_message(
        session.db,
        call_id=session.call_id,
        name=args["name"].strip(),
        phone=phone_e164,
        text=args["text"].strip(),
        urgent=urgent,
        saved_utc=session.current_utc(),
    )
    session.note_message(message_id, urgent)
    return {"ok": True, "message_id": message_id, "urgent": urgent}


async def _handle_record_no_action(session: CallSession, args: dict[str, Any]) -> dict[str, Any]:
    reason: str = args["reason"]
    if reason not in NO_ACTION_REASONS:
        return _refuse(
            "unknown_reason",
            "That is not a valid no-action reason, so choose one of the allowed reasons.",
        )
    if session.has_saved():
        return _refuse(
            "change_saved",
            "A change was already saved in this call, so a no-action reason cannot be recorded.",
        )
    session.record_no_action(reason)
    return {"ok": True, "reason": reason}


async def _handle_clinic_info(session: CallSession, args: dict[str, Any]) -> dict[str, Any]:
    topic: str = args["topic"]
    if topic not in clinic.TOPICS:
        return _refuse(
            "unknown_topic",
            "That clinic information topic does not exist, so choose one of the listed topics.",
        )
    catalogue = clinic.load_catalogue(session.db_path)
    text = clinic.topic_text(topic, session.language, catalogue)
    session.note("clinic_info")
    return {"ok": True, "topic": topic, "text": text}


async def _handle_escalate(session: CallSession, args: dict[str, Any]) -> dict[str, Any]:
    reason: str = args["reason"]
    if reason not in ESCALATION_REASONS:
        return _refuse(
            "unknown_reason",
            "That is not a valid escalation reason, so choose one of the allowed reasons.",
        )
    urgency: str = args["urgency"]
    if urgency not in ESCALATION_URGENCIES:
        return _refuse(
            "bad_arguments",
            "Escalation urgency must be one of 'emergency', 'urgent' or 'routine'.",
        )

    if urgency == "emergency":
        played = await session.emergency(trigger="escalate", reason=reason)
        next_hint = (
            "Code has already played the emergency instruction; do not repeat it word for "
            "word and never give medical advice."
            if played
            else "The emergency instruction was not played again; remind the caller in your "
            "own words to call 112 or go to an emergency department if needed, and never "
            "give medical advice."
        )
        return {
            "ok": True,
            "reason": reason,
            "urgency": urgency,
            "emergency_phrase_played": played,
            "next": next_hint,
        }

    session.escalation(reason=reason, urgency=urgency)
    return {
        "ok": True,
        "reason": reason,
        "urgency": urgency,
        "emergency_phrase_played": False,
    }


_Handler = Callable[[CallSession, dict[str, Any]], Awaitable[dict[str, Any]]]

_HANDLERS: dict[str, _Handler] = {
    "find_patient": _handle_find_patient,
    "register_patient": _handle_register_patient,
    "list_appointments": _handle_list_appointments,
    "search_availability": _handle_search_availability,
    "book": _handle_book,
    "move": _handle_move,
    "cancel": _handle_cancel,
    "confirm_pending": _handle_confirm_pending,
    "discard_pending": _handle_discard_pending,
    "record_triage": _handle_record_triage,
    "take_message": _handle_take_message,
    "record_no_action": _handle_record_no_action,
    "clinic_info": _handle_clinic_info,
    "escalate": _handle_escalate,
}


def _log_tool_result(session: CallSession, tc_id: str, result: dict[str, Any]) -> None:
    if result.get("ok") is True:
        payload = {k: v for k, v in result.items() if k != "ok"}
        session.log("tool_result", id=tc_id, ok=True, result=payload)
        return
    extra = {k: v for k, v in result.items() if k not in ("ok", "error", "message")}
    session.log(
        "tool_result",
        id=tc_id,
        ok=False,
        error=result.get("error"),
        message=result.get("message"),
        **extra,
    )


async def call_tool(
    session: CallSession,
    name: str,
    args: dict[str, Any] | str | None = None,
    *,
    tool_call_id: str | None = None,
) -> dict[str, Any]:
    """Validate, execute and log one clinic tool call; never raises."""
    tc_id = tool_call_id or f"tc_{secrets.token_hex(4)}"
    try:
        parsed, logged_args, parse_err = _parse_raw_args(args)
        session.log("tool_call", id=tc_id, name=name, args=logged_args)
        if parse_err is not None or parsed is None:
            result = _refuse("bad_arguments", parse_err or "Tool arguments must be a JSON object.")
        else:
            result = _validate_args(name, parsed) or await _HANDLERS[name](session, parsed)
    except Exception as exc:
        detail = str(exc)
        err_text = f"{type(exc).__name__}: {detail}" if detail else type(exc).__name__
        result = _refuse("store_unavailable", _refusal_message("store_unavailable"))
        try:
            session.log("tool_error", id=tc_id, name=name, error=err_text)
        except Exception:
            return result
    # The caller still gets the result if the log cannot be written: tools never raise (§1.3).
    with contextlib.suppress(Exception):
        _log_tool_result(session, tc_id, result)
    return result
