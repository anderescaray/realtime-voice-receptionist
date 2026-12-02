"""Bilingual spoken dates and times, and Europe/Madrid ISO formatting (contracts §5.1)."""

from __future__ import annotations

from datetime import date, datetime
from zoneinfo import ZoneInfo

MADRID = ZoneInfo("Europe/Madrid")

WEEKDAYS: dict[str, tuple[str, ...]] = {
    "es": ("lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo"),
    "en": ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"),
}

MONTHS: dict[str, tuple[str, ...]] = {
    "es": (
        "enero",
        "febrero",
        "marzo",
        "abril",
        "mayo",
        "junio",
        "julio",
        "agosto",
        "septiembre",
        "octubre",
        "noviembre",
        "diciembre",
    ),
    "en": (
        "January",
        "February",
        "March",
        "April",
        "May",
        "June",
        "July",
        "August",
        "September",
        "October",
        "November",
        "December",
    ),
}

_HOURS_ES: dict[int, str] = {
    1: "una",
    2: "dos",
    3: "tres",
    4: "cuatro",
    5: "cinco",
    6: "seis",
    7: "siete",
    8: "ocho",
    9: "nueve",
    10: "diez",
    11: "once",
    12: "doce",
}

_HOURS_EN: dict[int, str] = {
    1: "one",
    2: "two",
    3: "three",
    4: "four",
    5: "five",
    6: "six",
    7: "seven",
    8: "eight",
    9: "nine",
    10: "ten",
    11: "eleven",
    12: "twelve",
}

_ES_1_TO_29: tuple[str, ...] = (
    "",
    "uno",
    "dos",
    "tres",
    "cuatro",
    "cinco",
    "seis",
    "siete",
    "ocho",
    "nueve",
    "diez",
    "once",
    "doce",
    "trece",
    "catorce",
    "quince",
    "dieciséis",
    "diecisiete",
    "dieciocho",
    "diecinueve",
    "veinte",
    "veintiuno",
    "veintidós",
    "veintitrés",
    "veinticuatro",
    "veinticinco",
    "veintiséis",
    "veintisiete",
    "veintiocho",
    "veintinueve",
)

_ES_TENS: dict[int, str] = {30: "treinta", 40: "cuarenta", 50: "cincuenta"}

NUMBERS_ES: dict[int, str] = {
    n: (
        _ES_1_TO_29[n]
        if n < 30
        else (_ES_TENS[n] if n % 10 == 0 else f"{_ES_TENS[n - n % 10]} y {_ES_1_TO_29[n % 10]}")
    )
    for n in range(1, 60)
}

_EN_1_TO_19: tuple[str, ...] = (
    "",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
)

_EN_TENS: dict[int, str] = {20: "twenty", 30: "thirty", 40: "forty", 50: "fifty"}

NUMBERS_EN: dict[int, str] = {
    n: (
        _EN_1_TO_19[n]
        if n < 20
        else (_EN_TENS[n] if n % 10 == 0 else f"{_EN_TENS[n - n % 10]}-{_EN_1_TO_19[n % 10]}")
    )
    for n in range(1, 60)
}


def _check_lang(lang: str) -> None:
    if lang not in ("es", "en"):
        raise ValueError(f"Unsupported language {lang!r}; expected 'es' or 'en'")


def _to_madrid(moment: datetime) -> datetime:
    if moment.tzinfo is None or moment.utcoffset() is None:
        raise ValueError("datetime must be timezone-aware")
    return moment.astimezone(MADRID)


def _part_of_day_es(hour: int) -> str:
    if hour < 12:
        return "de la mañana"
    if hour <= 13:
        return "del mediodía"
    if hour <= 20:
        return "de la tarde"
    return "de la noche"


def _part_of_day_en(hour: int) -> str:
    if hour < 12:
        return "in the morning"
    if hour <= 17:
        return "in the afternoon"
    return "in the evening"


def spoken_date(day: date, lang: str) -> str:
    """Format a date in Spanish ('martes 10 de noviembre') or English ('Tuesday 10 November')."""
    _check_lang(lang)
    if isinstance(day, datetime):
        day = _to_madrid(day).date()
    weekday = WEEKDAYS[lang][day.weekday()]
    month = MONTHS[lang][day.month - 1]
    if lang == "es":
        return f"{weekday} {day.day} de {month}"
    return f"{weekday} {day.day} {month}"


def spoken_time(moment: datetime, lang: str) -> str:
    """Format an aware datetime's Madrid local time in spoken 12-hour words with part of day."""
    _check_lang(lang)
    local = _to_madrid(moment)
    hour = local.hour
    minute = local.minute
    h12 = hour % 12 or 12
    next_h12 = (hour + 1) % 12 or 12

    if lang == "es":
        if minute == 0:
            spoken_h = h12
            body = _HOURS_ES[spoken_h]
        elif minute == 15:
            spoken_h = h12
            body = f"{_HOURS_ES[spoken_h]} y cuarto"
        elif minute == 30:
            spoken_h = h12
            body = f"{_HOURS_ES[spoken_h]} y media"
        elif minute < 30:
            spoken_h = h12
            body = f"{_HOURS_ES[spoken_h]} y {NUMBERS_ES[minute]}"
        elif minute == 45:
            spoken_h = next_h12
            body = f"{_HOURS_ES[spoken_h]} menos cuarto"
        else:
            spoken_h = next_h12
            body = f"{_HOURS_ES[spoken_h]} menos {NUMBERS_ES[60 - minute]}"
        article = "la" if spoken_h == 1 else "las"
        return f"{article} {body} {_part_of_day_es(hour)}"

    if minute == 0:
        body = f"{_HOURS_EN[h12]} o'clock"
    elif minute == 15:
        body = f"quarter past {_HOURS_EN[h12]}"
    elif minute == 30:
        body = f"half past {_HOURS_EN[h12]}"
    elif minute == 45:
        body = f"quarter to {_HOURS_EN[next_h12]}"
    elif minute < 10:
        body = f"{_HOURS_EN[h12]} oh {NUMBERS_EN[minute]}"
    else:
        body = f"{_HOURS_EN[h12]} {NUMBERS_EN[minute]}"
    return f"{body} {_part_of_day_en(hour)}"


def spoken_datetime(moment: datetime, lang: str) -> str:
    """Combine spoken date and spoken time in Europe/Madrid."""
    _check_lang(lang)
    local = _to_madrid(moment)
    date_part = spoken_date(local.date(), lang)
    time_part = spoken_time(local, lang)
    if lang == "es":
        return f"{date_part} a {time_part}"
    return f"{date_part} at {time_part}"


def iso(moment: datetime) -> str:
    """Format an aware datetime in Europe/Madrid ISO 8601 with seconds and offset."""
    return _to_madrid(moment).isoformat(timespec="seconds")
