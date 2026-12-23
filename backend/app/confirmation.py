"""Speak from a successful tool result without another model round trip."""

import re
from dataclasses import dataclass

from app import clinic
from app.negatives import normalise_words
from app.session import CallSession
from app.spoken import spoken_time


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
