"""Speak from a successful tool result without another model round trip."""

import re
from dataclasses import dataclass
from datetime import datetime

from app import clinic
from app.negatives import normalise_words
from app.readback import DateMention, TimeMention, check_readback, find_mentions
from app.session import CallSession
from app.spoken import MADRID, spoken_date, spoken_time

# "From Monday the 28th, the first is ..." only gives the start of the search.
_SEARCHED_FROM = re.compile(r"^\W*(?:desde|a partir del?|from|starting|after)\b[^,]*,", re.I)


def was_read(pending, say: str) -> bool:
    """Whether a reply states the pending change's own date or time, and no other."""
    if patient := pending.new_patient:
        # "Julio" and "Domingo" are names here, not dates.
        names = normalise_words(" ".join(filter(None, (patient.first, patient.last1))))
        if pending.kind == "register":
            return set(names) <= set(normalise_words(say))
        for name in filter(None, (patient.first, patient.last1, patient.last2)):
            say = re.sub(rf"\b{re.escape(name)}\b", " ", say)
    if change := pending.booking or pending.move:
        allowed = (change.end,)
        if pending.move:
            allowed += (change.seen_start, change.seen_end)
        return check_readback(change.start, [say], allowed) is None
    if change := pending.cancel:
        return check_readback(change.seen_start, [say], (change.seen_end,)) is None
    return False


def registration_question(patient, language: str) -> str:
    name = " ".join(filter(None, (patient.first, patient.last1, patient.last2)))
    if language == "es":
        return f"Doy de alta a {name}. ¿Lo guardo?"
    return f"I'll register {name}. Shall I save it?"


def _option_matches(option: str, slots: list[dict], existing: tuple[datetime, ...]) -> bool:
    # Only interpret one start per alternative. A move can also name an
    # existing visit, which is not part of this availability result.
    offer = _SEARCHED_FROM.sub("", option)
    if any(isinstance(m, DateMention) for m in find_mentions(offer)):
        option = offer
    if sum(isinstance(m, TimeMention) for m in find_mentions(option)) != 1:
        return True
    words = " " + " ".join(normalise_words(option)) + " "
    named = set()
    for slot in slots:
        name = slot["practitioner_name"]
        tokens = normalise_words(name)
        if tokens and tokens[0] in {"dr", "dra", "doctor", "doctora"}:
            tokens = tokens[1:]
        # Use pairs so a first name alone cannot bind a time to a person.
        if any(f" {a} {b} " in words for a, b in zip(tokens, tokens[1:], strict=False)):
            named.add(name)
    return any(
        (not named or slot["practitioner_name"] in named)
        and check_readback(datetime.fromisoformat(slot["start"]["iso"]), [option], existing) is None
        for slot in slots
    )


def move_dates(say: str, visits: list[dict], slots: list[dict], language: str) -> str:
    """Orient an identified caller with several visits before the first move offer.

    Name dates only. Omit dates already spoken and never guess between two
    visits for the same treatment.
    """
    if not 2 <= len(visits) <= 3 or not slots:
        return say
    matching = [v for v in visits if v["treatment"] == slots[0]["treatment"]]
    if len(matching) != 1:
        return say
    times = [datetime.fromisoformat(v["start"]["iso"]).astimezone(MADRID) for v in visits]
    if len({t.date() for t in times}) != len(times):
        return say
    days = {m.day for m in find_mentions(say) if isinstance(m, DateMention)}
    dates = [spoken_date(t, language).split(" ", 1)[1] for t in times if t.day not in days]
    if not dates or len(dates) < len(times) - 1:
        return say
    es = language == "es"
    if len(dates) == 1:
        lead = "También tiene cita el " if es else "You also have a visit on "
    elif len(dates) < len(times):
        lead = "También tiene citas el " if es else "You also have visits on "
    else:
        lead = "Tiene citas el " if es else "You have visits on "
    listing = ", ".join(dates[:-1]) + (" y el " if es else " and ") if len(dates) > 1 else ""
    return f"{lead}{listing}{dates[-1]}. {say}"


def checked_offer(
    say: str, slots: list[dict], language: str, existing: tuple[datetime, ...] = ()
) -> str:
    """Rebuild a mismatched offer from a real slot. The caller still has to
    choose it and then separately confirm the staged appointment.
    """
    # Leave explanations about unavailable times, refusals and medical
    # referrals intact. Check affirmative alternatives independently.
    if not slots or re.search(
        r"\b(no|sin|urgencias|112|cannot|unavailable|sorry|can't)\b", say, re.I
    ):
        return say
    options = re.split(r"\s+(?:o|or)\s+", say, flags=re.I)
    # Earlier dates in the same sentence can identify existing visits.
    # Their times must never substitute for the proposed slot's start.
    if all(_option_matches(option, slots, existing) for option in options):
        return say
    first = slots[0]
    when, doctor = first["start"]["spoken"], first["practitioner_name"]
    if language == "es":
        return f"Tengo un hueco el {when} con {doctor}. ¿Le viene bien?"
    return f"I have an opening on {when} with {doctor}. Would that work?"


def correcting_registration(session: CallSession, request: str) -> bool:
    pending, caller = session.pending, session.last_caller_text
    if not pending or not pending.new_patient or not caller or caller.text not in request:
        return False
    words = " ".join(normalise_words(caller.text))
    return bool(
        re.search(r"\b(apellido|nombre|telefono|nacimiento|surname|name|phone|birth)\b", words)
        and re.search(
            r"\b(dicho mal|me equivoque|corrijo|mal escrito|"
            r"wrong|misspelled|correction|mistake|incorrect)\b",
            words,
        )
    )


@dataclass(frozen=True)
class Readback:
    action: str
    treatment: str
    practitioner: str
    when: str
    name: str
    language: str
    subject: str
    previous_date: str

    @classmethod
    def staged(cls, session: CallSession, result: dict):
        pending = session.pending
        if not pending or pending.operation_key != result["operation_key"]:
            return None
        slot = result["summary"]
        treatment = clinic.load_catalogue(session.db_path).treatment(slot["treatment"])
        if not treatment:
            return None
        patient = pending.new_patient
        name = (
            " ".join(filter(None, (patient.first, patient.last1, patient.last2))) if patient else ""
        )
        subject = slot.get("appointment_id", slot.get("patient_id"))
        return cls(
            pending.kind,
            treatment.name_es if session.language == "es" else treatment.name_en,
            slot["practitioner_name"],
            slot["start"]["spoken"],
            name,
            session.language,
            subject,
            re.split(r" a las? | at ", slot.get("from_start", {}).get("spoken", ""))[0],
        )

    def question(self, previous, session):
        es = self.language == "es"
        correction = previous and (
            previous.action,
            previous.subject,
            previous.treatment,
            previous.language,
        ) == (self.action, self.subject, self.treatment, self.language)
        when = self.when
        if (
            correction
            and previous.when == self.when
            and previous.practitioner == self.practitioner
            and self.name != previous.name
        ):
            # Keep the hour tied to the fresh confirmation after restaging.
            moment = session.pending.booking.start
            when = spoken_time(moment, self.language)
            return (
                f"{self.name}, a {when}. ¿La guardo?"
                if es
                else f"{self.name}, at {when}. Shall I book it?"
            )
        who = self.name if not correction or self.name != previous.name else ""
        doctor = (
            self.practitioner
            if not correction or previous.practitioner != self.practitioner
            else ""
        )
        if es and doctor.startswith("Dr. "):
            doctor = "el doctor " + doctor[4:]
        elif es and doctor.startswith("Dra. "):
            doctor = "la doctora " + doctor[5:]
        visit = "" if correction else self.treatment
        if visit and self.previous_date:
            visit += (" del " if es else " from ") + self.previous_date
        if es:
            parts = [
                visit,
                f"para {who}" if who else "",
                f"al {when}" if visit and self.previous_date else f"el {when}",
                f"con {doctor}" if doctor else "",
            ]
            ask = {"move": "¿La cambio?", "cancel": "¿La cancelo, sí o no?"}.get(
                self.action, "¿La guardo?"
            )
        else:
            parts = [
                visit,
                f"for {who}" if who else "",
                f"to {when}" if visit and self.previous_date else f"on {when}",
                f"with {doctor}" if doctor else "",
            ]
            ask = {"move": "Shall I move it?", "cancel": "Shall I cancel it, yes or no?"}.get(
                self.action, "Shall I book it?"
            )
        line = " ".join(filter(None, parts))
        return f"{line[0].upper()}{line[1:]}. {ask}"


def receipt(change: str, language: str):
    messages = {
        "book": ("Su cita queda reservada.", "You're booked in."),
        "register_book": ("Su cita queda reservada.", "You're booked in."),
        "cancel": ("He cancelado la cita.", "I've cancelled the appointment."),
        "move": ("Ya está cambiada la cita.", "I've moved the appointment."),
        "register": ("Ya está hecha el alta.", "You're registered."),
    }
    return messages[change][1 if language == "en" else 0]
