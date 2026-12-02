"""Reserved Studio patients guaranteed in every seeded database."""

from __future__ import annotations

from typing import TypedDict


class ReservedPatient(TypedDict):
    first_name: str
    last_name1: str
    last_name2: str
    dob: str
    language: str


STUDIO_PATIENTS: dict[str, ReservedPatient] = {
    "p_0097": {
        "first_name": "Miguel",
        "last_name1": "Núñez",
        "last_name2": "Pérez",
        "dob": "1977-05-06",
        "language": "es",
    },
    "p_0181": {
        "first_name": "Isabel",
        "last_name1": "Ramírez",
        "last_name2": "Jiménez",
        "dob": "1984-06-20",
        "language": "es",
    },
    "p_0042": {
        "first_name": "Yolanda",
        "last_name1": "Calvo",
        "last_name2": "Suárez",
        "dob": "2001-11-14",
        "language": "es",
    },
    "p_0157": {
        "first_name": "Carlos",
        "last_name1": "Hernández",
        "last_name2": "Martín",
        "dob": "1997-10-12",
        "language": "es",
    },
}
