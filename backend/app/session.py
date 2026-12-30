"""Per-call state: clock, JSONL log, staging, confirmation, emergencies and outcome.

Tools are thin wrappers over `CallSession`, so the rules about identification,
staging, confirmation, red-flag playback and call outcomes live here (contracts
§2, §3.3, §5.2–§5.12, §6.2, §7.7, §8, §10).
"""

from __future__ import annotations

import asyncio
import json
import secrets
import sqlite3
import time
import uuid
from collections.abc import Callable, Mapping
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Protocol

from loguru import logger

from app import clinic, config, prompt, reviews
from app.negatives import find_negative
from app.phrases import phrase_text
from app.readback import check_readback
from app.spoken import iso, spoken_datetime
from engine.slots import MADRID, Slot, SlotSearchError, check_slot
from engine.store import (
    Booking,
    Cancel,
    Move,
    NewPatient,
    PendingChange,
    Staging,
    StoreError,
    open_db,
    save,
)

GREETING_ES = phrase_text("greeting", "es")

VALID_LANGUAGES: tuple[str, str] = ("es", "en")
PROVISIONAL_PATIENT_ID = "p_new1"

OUTCOME_FLAGS: frozenset[str] = frozenset(
    {
        "emergency",
        "provider_quota",
        "voice_unresponsive",
        "call_cap",
        "brain_error",
        "same_day_urgent",
        "urgent_callback",
        "readback_mismatch",
    }
)

DISCARD_REASONS: frozenset[str] = frozenset({"tool", "finish", "race", "said_no"})
EMERGENCY_TRIGGERS: frozenset[str] = frozenset({"triage", "escalate", "matcher"})
EVIDENCE_KINDS: frozenset[str] = frozenset({"find_patient", "search_empty", "clinic_info"})
TRIAGE_FIELDS: tuple[str, ...] = (
    "pain",
    "swelling",
    "fever",
    "breathing_difficulty",
    "trauma",
    "heavy_bleeding",
)

_RACE_MESSAGES: dict[str, str] = {
    "slot_taken": (
        "That slot was just taken by someone else, so the staged change was discarded. "
        "Search availability again and offer another time."
    ),
    "patient_overlap": (
        "The patient now has another overlapping appointment at that time, so the staged "
        "change was discarded."
    ),
    "appointment_not_seen": (
        "That appointment was changed or cancelled since it was looked up, so the staged "
        "change was discarded. List the patient's appointments again."
    ),
    "already_registered": (
        "A patient with that exact name and date of birth was already registered, so the "
        "staged change was discarded."
    ),
}

# Refusals from the slot re-check inside the save transaction (§5.3 "Re-check on save").
# The slot was fine when staged; the call clock or the diary has moved since.
_RECHECK_MESSAGES: dict[str, str] = {
    "slot_taken": (
        "That slot can no longer be booked (it was taken, has passed, or the practitioner "
        "is no longer available then), so the staged change was discarded. "
        "Search availability again and offer another time."
    ),
    "patient_overlap": _RACE_MESSAGES["patient_overlap"],
    "same_day": (
        "That slot is now today, and only urgency appointments can be booked for today, "
        "so the staged change was discarded. Search availability again."
    ),
    "too_soon": (
        "That urgency slot now starts too soon to be booked, so the staged change was "
        "discarded. Search again, or take an urgent callback message."
    ),
    "treatment_mismatch": (
        "That practitioner no longer offers this treatment, so the staged change was "
        "discarded. Search availability again."
    ),
    "appointment_started": (
        "That appointment has started or passed while the call went on, so it can no "
        "longer be changed and the staged change was discarded."
    ),
}


class _SlotRecheckFailed(Exception):
    """Raised inside the save transaction when the staged slot is no longer bookable."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


_STORE_UNAVAILABLE_MESSAGE = (
    "The clinic diary could not be written right now. The change is still staged; "
    "you may retry confirm_pending once."
)


class CallControlLike(Protocol):
    """Subset of `CallControl` (contracts §3.4) used by the session."""

    async def play(self, phrase_id: str) -> None: ...

    def busy(self, reason: str) -> AbstractContextManager[Any]: ...


@dataclass(frozen=True)
class SessionSettings:
    """Per-call numeric limits read from `app.config` at call start."""

    horizon_days: int = 28
    urgency_lead_minutes: int = 120
    confirm_wait_secs: float = 1.0
    max_dob_failures: int = 3

    @classmethod
    def from_config(cls) -> SessionSettings:
        return cls(
            horizon_days=config.BOOKING_HORIZON_DAYS,
            urgency_lead_minutes=config.URGENCY_MIN_LEAD_MINUTES,
            confirm_wait_secs=config.CONFIRM_TRANSCRIPT_WAIT_SECS,
            max_dob_failures=config.FIND_PATIENT_MAX_DOB_FAILURES,
        )


@dataclass(frozen=True)
class CallerTurn:
    """Latest final non-echo caller transcript and when it was logged (contracts §5.2)."""

    n: int
    t: float
    text: str


@dataclass(frozen=True)
class OfferedSlot:
    """One slot offered to the caller in this call (contracts §5.2)."""

    practitioner_id: str
    treatment: str
    start: datetime
    end: datetime
    same_day: bool


@dataclass(frozen=True)
class SeenAppointment:
    """One booked appointment looked up in this call (contracts §5.2)."""

    patient_id: str
    practitioner_id: str
    treatment: str
    start: datetime
    end: datetime


def _require_madrid(moment: datetime) -> datetime:
    if moment.tzinfo is None or moment.utcoffset() is None:
        raise ValueError("datetime must be timezone-aware")
    return moment.astimezone(MADRID)


def _parse_moment(value: datetime | str) -> datetime:
    if isinstance(value, datetime):
        return _require_madrid(value)
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return _require_madrid(parsed)


def _time_pair(moment: datetime, lang: str) -> dict[str, str]:
    return {"iso": iso(moment), "spoken": spoken_datetime(moment, lang)}


def _patient_details(patient_id: str | None, patient: NewPatient) -> dict[str, Any]:
    return {
        "patient_id": patient_id,
        "first_name": patient.first,
        "last_name1": patient.last1,
        "last_name2": patient.last2,
        "dob": patient.dob,
        "phone": patient.phone,
        "language": patient.language,
    }


def _booking_details(booking: Booking, lang: str) -> dict[str, Any]:
    return {
        "patient_id": booking.patient_id,
        "practitioner_id": booking.practitioner_id,
        "treatment": booking.treatment,
        "start": _time_pair(booking.start, lang),
        "end": _time_pair(booking.end, lang),
    }


def _expected_start(pending: PendingChange) -> datetime | None:
    if pending.kind in ("book", "register_book") and pending.booking is not None:
        return pending.booking.start
    if pending.kind == "move" and pending.move is not None:
        return pending.move.start
    if pending.kind == "cancel" and pending.cancel is not None:
        return pending.cancel.seen_start
    return None


@dataclass
class CallSession:
    """Per-call state, log, staging, confirmation, emergencies and outcome.

    Call clock (`session.now`, contracts §2): a timezone-aware `datetime` in
    `Europe/Madrid`, fixed when the call starts and constant for the whole call.
    "Today" is `session.now.date()` in the clinic's zone.
    """

    call_id: str
    now: datetime
    log_path: Path
    greeting: str = GREETING_ES
    voice: str = field(default_factory=lambda: config.VOICE, kw_only=True)
    started_monotonic: float = field(default_factory=time.monotonic)
    finished: bool = False
    public_channel: bool = False
    review_token: str | None = field(default=None, repr=False)
    receipt: str | None = field(default=None, repr=False)
    language: str = "es"
    control: CallControlLike | None = None
    # Shielded hand-offs belong to the call even after Pipecat cancels their handlers.
    brain_tasks: set[asyncio.Task] = field(default_factory=set, init=False, repr=False)
    settings: SessionSettings = field(default_factory=SessionSettings.from_config)

    # Per-call state looked up or created during this call (contracts §5.2).
    patients_seen: set[str] = field(default_factory=set)
    dob_failures: int = 0
    identified: str | None = None
    slots_offered: dict[str, OfferedSlot] = field(default_factory=dict)
    appointments_seen: dict[str, SeenAppointment] = field(default_factory=dict)
    triage: dict[str, bool] | None = None
    last_caller_text: CallerTurn | None = None

    _db_path: Path = field(default_factory=lambda: config.CLINIC_DB, repr=False)
    _db: sqlite3.Connection | None = field(default=None, init=False, repr=False)
    _closed: bool = field(default=False, init=False, repr=False)
    _staging: Staging = field(init=False, repr=False)
    _slot_id_by_key: dict[tuple[str, datetime, str], str] = field(
        default_factory=dict, init=False, repr=False
    )
    _caller_turn_n: int = field(default=0, init=False, repr=False)
    _caller_turn_waiters: list[asyncio.Event] = field(default_factory=list, init=False, repr=False)
    _agent_turns: list[tuple[float, str]] = field(default_factory=list, init=False, repr=False)
    _staged_t: float | None = field(default=None, init=False, repr=False)
    _staged_caller_turn_n: int = field(default=0, init=False, repr=False)
    _staged_agent_turn_index: int = field(default=0, init=False, repr=False)
    _said_no_count: int = field(default=0, init=False, repr=False)
    _said_no_last_turn_n: int | None = field(default=None, init=False, repr=False)
    _saved_change_ids: list[int] = field(default_factory=list, init=False, repr=False)
    _readback_checked_keys: set[str] = field(default_factory=set, init=False, repr=False)
    _flags: set[str] = field(default_factory=set, init=False, repr=False)
    _escalations: list[dict[str, str]] = field(default_factory=list, init=False, repr=False)
    _emergency_triggers_seen: int = field(default=0, init=False, repr=False)
    _emergency_play_triggers: list[str] = field(default_factory=list, init=False, repr=False)
    _no_action_reason: str | None = field(default=None, init=False, repr=False)
    _technical_failure: bool = field(default=False, init=False, repr=False)
    _message_taken: bool = field(default=False, init=False, repr=False)
    _discarded_at_finish: bool = field(default=False, init=False, repr=False)
    _discarded_by_said_no: bool = field(default=False, init=False, repr=False)
    _evidence: set[str] = field(default_factory=set, init=False, repr=False)

    def __post_init__(self) -> None:
        self.now = _require_madrid(self.now)
        if self.language not in VALID_LANGUAGES:
            self.language = "es"
        self._staging = Staging(self.call_id)

    @classmethod
    def start(
        cls,
        *,
        call_id: str | None = None,
        now: datetime | None = None,
        calls_dir: Path | None = None,
        db_path: Path | None = None,
        language: str = "es",
        control: CallControlLike | None = None,
        settings: SessionSettings | None = None,
        **info: Any,
    ) -> CallSession:
        """Start a new call session with a fixed Madrid call clock (contracts §2)."""
        if now is None:
            now = datetime.now(MADRID)  # wall-clock: call start
        call_now = _require_madrid(now)

        call_id = call_id or uuid.uuid4().hex[:12]
        calls_dir_path = Path(calls_dir) if calls_dir is not None else config.CALLS_DIR
        calls_dir_path.mkdir(parents=True, exist_ok=True)
        lang = language if language in VALID_LANGUAGES else "es"
        resolved_db = Path(db_path) if db_path is not None else config.CLINIC_DB
        resolved_settings = settings if settings is not None else SessionSettings.from_config()

        session = cls(
            call_id=call_id,
            now=call_now,
            log_path=calls_dir_path / f"{call_id}.jsonl",
            language=lang,
            greeting=phrase_text("greeting", lang),
            voice=info.get("voice", config.VOICE),
            control=control,
            settings=resolved_settings,
            _db_path=resolved_db,
            public_channel=info.get("channel") in ("browser", "phone"),
        )
        if session.public_channel:
            reviews.reserve(session)
        session.log(
            "call_started",
            schema=1,
            now=session.now.isoformat(),
            monotonic=round(session.started_monotonic, 3),
            language=session.language,
            **info,
        )
        return session

    @property
    def db_path(self) -> Path:
        """Path to the SQLite clinic database this session opens."""
        return self._db_path

    @property
    def db(self) -> sqlite3.Connection:
        """Lazily opened clinic SQLite connection, closed for good by `finish()`."""
        if self._closed:
            raise sqlite3.ProgrammingError("the call is finished")
        if self._db is None:
            self._db = open_db(self._db_path)
        return self._db

    @property
    def pending(self) -> PendingChange | None:
        """The call's currently staged change, if any."""
        return self._staging.pending

    def instructions(self, *, brain: bool = False) -> str:
        if self.voice == "openai" and not brain:
            return prompt.OPENAI_VOICE_ONLY
        try:
            catalogue = clinic.load_catalogue(self.db_path)
        except clinic.CatalogueUnavailable:
            catalogue = None
        if brain:
            return prompt.brain_prompt(self.now, self.language, catalogue)
        if self.voice == "cascade" or (self.voice == "gemini" and config.GEMINI_MODE == "direct"):
            return prompt.cascade_prompt(self.now, self.language, catalogue)
        name = catalogue.site.name if catalogue else "the dental clinic"
        return prompt.voice_prompt(self.language, name)

    def elapsed(self) -> float:
        return time.monotonic() - self.started_monotonic

    def current_utc(self) -> datetime:
        """Call clock advanced by monotonic elapsed seconds, in UTC (never wall clock)."""
        return self.now.astimezone(UTC) + timedelta(seconds=self.elapsed())

    def set_language(self, lang: str) -> None:
        """Switch call language (`es` or `en`), logging only on an actual change."""
        if lang not in VALID_LANGUAGES or lang == self.language:
            return
        self.language = lang
        self.log("language_changed", language=lang)

    def log(self, kind: str, **data: Any) -> None:
        """Append one event to the call's JSONL log and update session trackers.

        `last_caller_text` is updated whenever a `transcript` event with
        `role: "caller"` and without `echo: true` is written (contracts §5.2, §7.7).
        """
        if self._closed:
            # A voice layer that would not stop. Nothing may follow `call_ended`.
            logger.warning(f"call {self.call_id}: dropped {kind} after the end")
            return
        if kind == "call_cap_reached" and "call_cap" in self._flags:
            return
        t = round(self.elapsed(), 3)
        event = {"t": t, "kind": kind, **data}
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(event, ensure_ascii=False, default=str) + "\n")

        if kind == "transcript":
            role = data.get("role")
            text = str(data.get("text", ""))
            if role == "caller" and data.get("echo") is not True:
                self._caller_turn_n += 1
                self.last_caller_text = CallerTurn(n=self._caller_turn_n, t=t, text=text)
                for waiter in self._caller_turn_waiters:
                    waiter.set()
                self._caller_turn_waiters.clear()
            elif role == "agent":
                self._agent_turns.append((t, text))
        elif kind == "provider_error":
            self._technical_failure = True
            if data.get("category") == "quota":
                self._flags.add("provider_quota")
        elif kind == "voice_unresponsive":
            self._technical_failure = True
            self._flags.add("voice_unresponsive")
        elif kind in ("voice_error", "voice_unavailable"):
            self._technical_failure = True
        elif kind == "call_cap_reached":
            self._flags.add("call_cap")
        elif kind == "brain_error" or (kind == "brain_reply" and data.get("error")):
            self._flags.add("brain_error")

    # --- call state (§5.2) -------------------------------------------------

    def offer_slot(self, slot: Slot) -> str:
        """Record a slot returned by `search_availability` and return its call-scoped id."""
        start_local = _require_madrid(slot.start)
        end_local = _require_madrid(slot.end)
        key = (slot.practitioner_id, start_local.astimezone(UTC), slot.treatment)
        existing = self._slot_id_by_key.get(key)
        if existing is not None:
            return existing

        slot_id = f"s_{secrets.token_hex(4)}"
        while slot_id in self.slots_offered:
            slot_id = f"s_{secrets.token_hex(4)}"

        self.slots_offered[slot_id] = OfferedSlot(
            practitioner_id=slot.practitioner_id,
            treatment=slot.treatment,
            start=start_local,
            end=end_local,
            same_day=bool(slot.same_day),
        )
        self._slot_id_by_key[key] = slot_id
        return slot_id

    def remember_appointment(self, row: sqlite3.Row | Mapping[str, Any]) -> None:
        """Store a `booked_appointments` row in `appointments_seen`."""
        keys = row.keys()
        treatment = str(row["treatment_id"] if "treatment_id" in keys else row["treatment"])
        appointment_id = str(row["appointment_id"])
        self.appointments_seen[appointment_id] = SeenAppointment(
            patient_id=str(row["patient_id"]),
            practitioner_id=str(row["practitioner_id"]),
            treatment=treatment,
            start=_parse_moment(row["start_utc"]),
            end=_parse_moment(row["end_utc"]),
        )

    def identify(self, patient_id: str) -> bool:
        """Identify `patient_id` for the call (contracts §5.2).

        A later `find_patient` that identifies a different patient replaces the
        identified one only if no change is pending.
        """
        if (
            self._staging.pending is not None
            and self.identified is not None
            and self.identified != patient_id
        ):
            return False
        self.identified = patient_id
        self.patients_seen.add(patient_id)
        return True

    # --- staging and discarding (§5.3, §10) --------------------------------

    def _mark_staged(self) -> None:
        self._staged_t = round(self.elapsed(), 3)
        self._staged_caller_turn_n = self._caller_turn_n
        self._staged_agent_turn_index = len(self._agent_turns)
        self._said_no_count = 0
        self._said_no_last_turn_n = None

    def _reset_staging_state(self) -> None:
        self._staged_t = None
        self._staged_caller_turn_n = 0
        self._staged_agent_turn_index = len(self._agent_turns)
        self._said_no_count = 0
        self._said_no_last_turn_n = None

    def stage_register(self, patient: NewPatient) -> PendingChange:
        """Stage a new patient registration with provisional id `p_new1` (contracts §5.3)."""
        pending = self._staging.stage_register(patient, PROVISIONAL_PATIENT_ID)
        self.identified = PROVISIONAL_PATIENT_ID
        self.patients_seen.add(PROVISIONAL_PATIENT_ID)
        self._mark_staged()
        self.log(
            "staged",
            change=pending.kind,
            operation_key=pending.operation_key,
            details=_patient_details(pending.provisional_patient_id, patient),
        )
        return pending

    def stage_booking(self, booking: Booking) -> PendingChange:
        """Stage a booking, extending a staged registration into `register_book` when applicable."""
        pending = self._staging.stage_booking(booking)
        self._mark_staged()
        if pending.kind == "register_book":
            assert pending.new_patient is not None
            details: dict[str, Any] = {
                "patient": _patient_details(pending.provisional_patient_id, pending.new_patient),
                "booking": _booking_details(booking, self.language),
            }
        else:
            details = _booking_details(booking, self.language)
        self.log(
            "staged",
            change=pending.kind,
            operation_key=pending.operation_key,
            details=details,
        )
        return pending

    def stage_move(self, move: Move) -> PendingChange:
        """Stage an appointment move."""
        pending = self._staging.stage_move(move)
        self._mark_staged()
        details: dict[str, Any] = {
            "appointment_id": move.appointment_id,
            "patient_id": move.patient_id,
            "from_practitioner_id": move.seen_practitioner_id,
            "from_start": _time_pair(move.seen_start, self.language),
            "from_end": _time_pair(move.seen_end, self.language),
            "practitioner_id": move.practitioner_id,
            "start": _time_pair(move.start, self.language),
            "end": _time_pair(move.end, self.language),
        }
        seen = self.appointments_seen.get(move.appointment_id)
        if seen is not None:
            details["treatment"] = seen.treatment
        self.log(
            "staged",
            change=pending.kind,
            operation_key=pending.operation_key,
            details=details,
        )
        return pending

    def stage_cancel(self, cancel: Cancel) -> PendingChange:
        """Stage an appointment cancellation."""
        pending = self._staging.stage_cancel(cancel)
        self._mark_staged()
        details: dict[str, Any] = {
            "appointment_id": cancel.appointment_id,
            "patient_id": cancel.patient_id,
            "practitioner_id": cancel.seen_practitioner_id,
            "start": _time_pair(cancel.seen_start, self.language),
            "end": _time_pair(cancel.seen_end, self.language),
        }
        seen = self.appointments_seen.get(cancel.appointment_id)
        if seen is not None:
            details["treatment"] = seen.treatment
        self.log(
            "staged",
            change=pending.kind,
            operation_key=pending.operation_key,
            details=details,
        )
        return pending

    def discard(self, by: str) -> PendingChange:
        """Drop the pending change and log `discarded` (contracts §5.3, §8)."""
        if by not in DISCARD_REASONS:
            raise ValueError(f"invalid discard reason: {by!r}")
        dropped = self._staging.discard()
        self._reset_staging_state()
        if dropped.kind in ("register", "register_book") and dropped.provisional_patient_id:
            if self.identified == dropped.provisional_patient_id:
                self.identified = None
            self.patients_seen.discard(dropped.provisional_patient_id)
        if by == "finish":
            self._discarded_at_finish = True
        elif by == "said_no":
            self._discarded_by_said_no = True
        self.log(
            "discarded",
            change=dropped.kind,
            operation_key=dropped.operation_key,
            by=by,
        )
        return dropped

    # --- confirmation (§5.3, §5.9, §5.11, §5.12) ---------------------------

    def _busy(self, reason: str) -> AbstractContextManager[Any]:
        if self.control is None:
            return nullcontext()
        return self.control.busy(reason)

    def _slot_recheck(self, pending: PendingChange) -> Callable[[sqlite3.Connection], None] | None:
        """The re-check `save` runs inside its write transaction (§5.3 "Re-check on save").

        It reads the call clock once the write lock is held, not when the change was
        staged: a new slot that has passed, become same-day, or fallen inside the urgency
        lead time is refused, as is one that hours, absences, closures, other bookings or
        the patient's diary no longer allow; a moved or cancelled appointment that has
        started meanwhile is refused with `appointment_started`.
        """
        horizon_days = self.settings.horizon_days
        lead_minutes = self.settings.urgency_lead_minutes

        def check_new_slot(
            conn: sqlite3.Connection,
            now: datetime,
            *,
            practitioner_id: str,
            treatment: str,
            start: datetime,
            patient_id: str | None,
            exclude_appointment_id: str | None,
        ) -> None:
            try:
                code = check_slot(
                    conn,
                    now=now,
                    practitioner_id=practitioner_id,
                    treatment=treatment,
                    start=start,
                    patient_id=patient_id,
                    exclude_appointment_id=exclude_appointment_id,
                    horizon_days=horizon_days,
                    urgency_lead_minutes=lead_minutes,
                )
            except SlotSearchError:
                # The treatment itself is gone from the catalogue: the slot is not bookable.
                code = "slot_taken"
            if code is not None:
                raise _SlotRecheckFailed(code if code in _RECHECK_MESSAGES else "slot_taken")

        def check_not_started(seen_start: datetime, now: datetime) -> None:
            if seen_start.astimezone(UTC) <= now:
                raise _SlotRecheckFailed("appointment_started")

        booking = pending.booking
        if booking is not None:
            patient_id = None if pending.kind == "register_book" else booking.patient_id

            def recheck_booking(conn: sqlite3.Connection) -> None:
                check_new_slot(
                    conn,
                    self.current_utc(),
                    practitioner_id=booking.practitioner_id,
                    treatment=booking.treatment,
                    start=booking.start,
                    patient_id=patient_id,
                    exclude_appointment_id=None,
                )

            return recheck_booking

        move = pending.move
        if move is not None:

            def recheck_move(conn: sqlite3.Connection) -> None:
                # `save` calls this only after confirming the appointment is unchanged.
                now = self.current_utc()
                check_not_started(move.seen_start, now)
                row = conn.execute(
                    "SELECT treatment_id FROM appointments WHERE appointment_id = ?",
                    (move.appointment_id,),
                ).fetchone()
                if row is None:
                    raise _SlotRecheckFailed("slot_taken")
                check_new_slot(
                    conn,
                    now,
                    practitioner_id=move.practitioner_id,
                    treatment=str(row[0]),
                    start=move.start,
                    patient_id=move.patient_id,
                    exclude_appointment_id=move.appointment_id,
                )

            return recheck_move

        cancel = pending.cancel
        if cancel is not None:

            def recheck_cancel(conn: sqlite3.Connection) -> None:
                check_not_started(cancel.seen_start, self.current_utc())

            return recheck_cancel

        return None

    async def confirm(self) -> dict[str, Any]:
        """Validate caller reply, check negatives, persist the pending change, and check read-back.

        Returns a tool-shaped dict (`{"ok": True, ...}` or
        `{"ok": False, "error": ..., "message": ...}`).
        """
        pending = self._staging.pending
        if pending is None:
            return {
                "ok": False,
                "error": "nothing_pending",
                "message": "There is no staged change to confirm.",
            }

        # Step 2: reply check (§5.11) — wait inside a busy scope if no non-echo turn arrived yet.
        if self._caller_turn_n <= self._staged_caller_turn_n:
            with self._busy("confirm_wait"):
                deadline = time.monotonic() + max(0.0, float(self.settings.confirm_wait_secs))
                while self._caller_turn_n <= self._staged_caller_turn_n:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    waiter = asyncio.Event()
                    self._caller_turn_waiters.append(waiter)
                    try:
                        await asyncio.wait_for(waiter.wait(), timeout=remaining)
                    except TimeoutError:
                        break
                    finally:
                        if waiter in self._caller_turn_waiters:
                            self._caller_turn_waiters.remove(waiter)

            current = self._staging.pending
            if current is None or current.operation_key != pending.operation_key:
                return {
                    "ok": False,
                    "error": "nothing_pending",
                    "message": "There is no staged change to confirm.",
                }
            pending = current

        if self._caller_turn_n <= self._staged_caller_turn_n or self.last_caller_text is None:
            return {
                "ok": False,
                "error": "no_caller_reply",
                "message": (
                    "The caller has not replied since this change was staged. "
                    "Read the details back and wait for the caller to answer before confirming."
                ),
            }

        # Step 3: clear-negative check (§5.9, D19).
        turn = self.last_caller_text
        if find_negative(turn.text) is not None:
            if self._said_no_last_turn_n is None or turn.n > self._said_no_last_turn_n:
                self._said_no_count += 1
                self._said_no_last_turn_n = turn.n
            if self._said_no_count >= 2:
                self.discard(by="said_no")
                return {
                    "ok": False,
                    "error": "caller_said_no",
                    "discarded": True,
                    "message": (
                        "The caller declined a second time, so the staged change has been "
                        "discarded. Tell the caller the change was not saved."
                    ),
                }
            return {
                "ok": False,
                "error": "caller_said_no",
                "message": (
                    "The caller's latest reply contained a negative or hesitation, so nothing "
                    "was saved. Ask one closed yes-or-no question about the staged change."
                ),
            }

        # A newer caller turn without a negative breaks the run of refusals ("in a row").
        self._said_no_count = 0
        self._said_no_last_turn_n = None

        # Step 4: transactional save with re-check inside the store (§5.3, §10).
        agent_texts_since_stage = [
            text for _, text in self._agent_turns[self._staged_agent_turn_index :]
        ]
        try:
            result = save(
                self.db,
                pending,
                # One clock for the whole save: the same-day urgency flag is judged by
                # the call clock at confirmation, as the re-check is.
                now=self.current_utc(),
                saved_utc=self.current_utc(),
                recheck=self._slot_recheck(pending),
            )
        except _SlotRecheckFailed as exc:
            self.discard(by="race")
            return {
                "ok": False,
                "error": exc.code,
                "message": _RECHECK_MESSAGES[exc.code],
            }
        except StoreError as exc:
            if exc.code in _RACE_MESSAGES:
                self.discard(by="race")
                return {
                    "ok": False,
                    "error": exc.code,
                    "message": _RACE_MESSAGES[exc.code],
                }
            return {
                "ok": False,
                "error": "store_unavailable",
                "message": _STORE_UNAVAILABLE_MESSAGE,
            }
        except sqlite3.Error:
            return {
                "ok": False,
                "error": "store_unavailable",
                "message": _STORE_UNAVAILABLE_MESSAGE,
            }

        # Step 5: record the save, promote real patient id, clear staging.
        self.log(
            "saved",
            change=result.kind,
            operation_key=result.operation_key,
            change_ids=list(result.change_ids),
            already_saved=result.already_saved,
        )
        for cid in result.change_ids:
            if cid not in self._saved_change_ids:
                self._saved_change_ids.append(cid)
        if result.same_day_urgent:
            self._flags.add("same_day_urgent")
        if result.kind in ("register", "register_book") and result.patient_id is not None:
            if pending.provisional_patient_id is not None:
                self.patients_seen.discard(pending.provisional_patient_id)
            self.identified = result.patient_id
            self.patients_seen.add(result.patient_id)

        self._staging.clear()
        self._reset_staging_state()

        # Step 6: read-back check (§5.12, D17), non-blocking, once per operation key.
        expected = _expected_start(pending)
        if (
            pending.kind in ("book", "register_book", "move", "cancel")
            and expected is not None
            and result.operation_key not in self._readback_checked_keys
        ):
            self._readback_checked_keys.add(result.operation_key)
            # The agent may also name the end time, and for a move the old appointment.
            also_allowed: tuple[datetime, ...] = ()
            if pending.booking is not None:
                also_allowed = (pending.booking.end,)
            elif pending.move is not None:
                also_allowed = (pending.move.end, pending.move.seen_start, pending.move.seen_end)
            elif pending.cancel is not None:
                also_allowed = (pending.cancel.seen_end,)
            verdict = check_readback(expected, agent_texts_since_stage, also_allowed=also_allowed)
            if verdict is not None:
                # Top-level `kind` is reserved for the JSONL event discriminator
                # ("readback_mismatch"), so `verdict.kind` ("wrong" | "missing") is
                # logged under `mismatch`.
                self.log(
                    "readback_mismatch",
                    change=result.kind,
                    operation_key=result.operation_key,
                    mismatch=verdict.kind,
                    expected=_time_pair(expected, self.language),
                    heard=verdict.heard,
                )
                self._flags.add("readback_mismatch")

        payload: dict[str, Any] = {
            "ok": True,
            "change": result.kind,
            "operation_key": result.operation_key,
            "already_saved": result.already_saved,
        }
        if result.patient_id is not None:
            payload["patient_id"] = result.patient_id
        if result.appointment_id is not None:
            payload["appointment_id"] = result.appointment_id
        if expected is not None:
            payload["start"] = _time_pair(expected, self.language)
        return payload

    # --- emergencies and escalations (§6.2, D21) ---------------------------

    async def emergency(
        self,
        *,
        trigger: str,
        reason: str,
        red_flags: list[str] | None = None,
    ) -> bool:
        """Handle an emergency trigger, enforcing the at-most-twice playback rule (contracts §6.2).

        Plays `emergency` on the first trigger, and once more only if the sole prior
        playback came from `matcher` and this trigger is `triage` or `escalate`.
        """
        if trigger not in EMERGENCY_TRIGGERS:
            raise ValueError(f"invalid emergency trigger: {trigger!r}")

        is_repeat = self._emergency_triggers_seen > 0
        play_count = len(self._emergency_play_triggers)
        should_play = play_count == 0 or (
            play_count == 1
            and self._emergency_play_triggers[0] == "matcher"
            and trigger in ("triage", "escalate")
        )

        self._emergency_triggers_seen += 1
        played = False
        if should_play:
            if self.control is not None:
                try:
                    await self.control.play("emergency")
                    played = True
                except Exception as exc:
                    # A failed clip does not end the call, so it is not a technical failure
                    # for the derived no-action reason (§5.7 rule 1), and it does not use up
                    # the playback budget: the next trigger tries again.
                    was_technical = self._technical_failure
                    self.log("voice_error", error=str(exc) or repr(exc))
                    self._technical_failure = was_technical
            else:
                played = True
            if played:
                self._emergency_play_triggers.append(trigger)

        event_data: dict[str, Any] = {
            "reason": reason,
            "urgency": "emergency",
            "trigger": trigger,
        }
        if red_flags:
            event_data["red_flags"] = list(red_flags)
        if is_repeat:
            event_data["repeat"] = True
        self.log("escalation", **event_data)

        self._flags.add("emergency")
        self._escalations.append({"reason": reason, "urgency": "emergency", "trigger": trigger})
        return played

    def escalation(self, *, reason: str, urgency: str) -> None:
        """Record a non-emergency escalation (log only, no playback, no flag)."""
        self.log("escalation", reason=reason, urgency=urgency, trigger="escalate")
        self._escalations.append({"reason": reason, "urgency": urgency, "trigger": "escalate"})

    # --- other recorders ---------------------------------------------------

    def record_triage(self, answers: dict[str, bool]) -> list[str]:
        """Store urgent-pain triage answers, log `triage`, and return red-flag reasons in order."""
        normalized = {name: bool(answers.get(name, False)) for name in TRIAGE_FIELDS}
        self.triage = normalized
        red_flags: list[str] = []
        if normalized["breathing_difficulty"]:
            red_flags.append("red_flag_breathing")
        if normalized["swelling"] and normalized["fever"]:
            red_flags.append("red_flag_swelling_fever")
        if normalized["trauma"]:
            red_flags.append("red_flag_trauma")
        if normalized["heavy_bleeding"]:
            red_flags.append("red_flag_bleeding")
        self.log("triage", **normalized, red_flags=red_flags)
        return red_flags

    def record_no_action(self, reason: str) -> None:
        """Record why the call made no diary change; the last call wins."""
        self._no_action_reason = reason

    def note_message(self, message_id: str, urgent: bool = False) -> None:
        """Log `message_taken`, set `urgent_callback` when urgent, and note evidence."""
        is_urgent = bool(urgent)
        self.log("message_taken", message_id=message_id, urgent=is_urgent)
        self._message_taken = True
        if is_urgent:
            self._flags.add("urgent_callback")

    def note(self, evidence: str) -> None:
        """Record evidence (`find_patient`, `search_empty`, `clinic_info`) for derived outcome."""
        if evidence not in EVIDENCE_KINDS:
            raise ValueError(f"invalid outcome evidence: {evidence!r}")
        self._evidence.add(evidence)

    def has_noted(self, evidence: str) -> bool:
        """True if `note(evidence)` was called in this call."""
        return evidence in self._evidence

    @property
    def emergency_referred(self) -> bool:
        return any(event["urgency"] == "emergency" for event in self._escalations)

    def can_say_goodbye(self) -> bool:
        return self.pending is None and bool(
            self.has_saved() or self._message_taken or self._no_action_reason
        )

    def has_saved(self) -> bool:
        """True if at least one change was saved in this call."""
        return bool(self._saved_change_ids)

    # --- outcome and finish (§5.3, §5.7, §8) -------------------------------

    def _derive_no_action_reason(self) -> str:
        """Derive a no-action reason in the contract §5.7 priority order."""
        if self._technical_failure:
            return "technical_failure"
        if any(e["urgency"] == "emergency" for e in self._escalations):
            return "emergency_referred"
        if self._message_taken:
            return "message_taken"
        if self._discarded_at_finish:
            return "caller_hung_up"
        if self._discarded_by_said_no:
            return "caller_declined"
        if "find_patient" in self._evidence and self.identified is None:
            return "not_identified"
        if "search_empty" in self._evidence:
            return "no_suitable_slot"
        if "clinic_info" in self._evidence:
            return "info_only"
        return "out_of_scope"

    def finish(self) -> None:
        """Discard any pending change, log `outcome` and `call_ended` once, and close the DB.

        Contracts §5.3 & §8: any pending change is discarded with `by: "finish"`, and
        `outcome` is written exactly once, before `call_ended`.
        """
        if self.finished:
            return
        self.finished = True
        try:
            if self._staging.pending is not None:
                self.discard(by="finish")

            flags = sorted(self._flags & OUTCOME_FLAGS)
            escalations = [dict(e) for e in self._escalations]
            if self.has_saved():
                self.log(
                    "outcome",
                    result="changed",
                    changes=list(self._saved_change_ids),
                    derived=False,
                    escalations=escalations,
                    flags=flags,
                )
            else:
                if self._no_action_reason is not None:
                    reason = self._no_action_reason
                    derived = False
                else:
                    reason = self._derive_no_action_reason()
                    derived = True
                self.log(
                    "outcome",
                    result="no_action",
                    changes=[],
                    no_action_reason=reason,
                    derived=derived,
                    escalations=escalations,
                    flags=flags,
                )

            try:
                if self.public_channel:
                    self.review_token = reviews.issue(self)
            finally:
                self.log("call_ended", duration_secs=round(self.elapsed(), 3))
        finally:
            self._closed = True
            if self._db is not None:
                try:
                    self._db.close()
                finally:
                    self._db = None
