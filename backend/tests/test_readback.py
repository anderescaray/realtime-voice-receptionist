"""Unit tests for app.readback (contracts §5.12)."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from app.readback import (
    DateMention,
    ReadbackVerdict,
    TimeMention,
    check_readback,
    find_mentions,
)
from app.spoken import MADRID, spoken_datetime, spoken_time


@pytest.mark.parametrize(
    ("text", "hour", "minute", "twelve_hour"),
    [
        ("a la una", 1, 0, True),
        ("a las diez", 10, 0, True),
        ("las diez y media", 10, 30, True),
        ("diez y cuarto", 10, 15, True),
        ("once menos cuarto", 10, 45, True),
        ("nueve y veinte", 9, 20, True),
        ("diez menos diez", 9, 50, True),
        ("a las 10", 10, 0, True),
        ("a las 10:30", 10, 30, True),
        ("a las diez en punto", 10, 0, True),
        ("diez en punto", 10, 0, True),
        ("a las diez de la mañana", 10, 0, False),
        ("a la una del mediodía", 13, 0, False),
        ("la una menos cuarto del mediodía", 12, 45, False),
        ("a las cuatro y media de la tarde", 16, 30, False),
        ("a las nueve de la noche", 21, 0, False),
        ("las doce menos cuarto de la mañana", 11, 45, False),
        ("10.30", 10, 30, True),
        ("Es a las 10.30.", 10, 30, True),
        ("10h30", 10, 30, True),
        ("10h30 de la mañana", 10, 30, False),
        ("9:30h", 9, 30, True),
        ("10h", 10, 0, True),
        ("a las 14:30", 14, 30, False),
        ("a las 16h", 16, 0, False),
        ("son las diez y media", 10, 30, True),
        ("a las once menos veinte", 10, 40, True),
    ],
)
def test_parse_spanish_times(text: str, hour: int, minute: int, twelve_hour: bool) -> None:
    mentions = find_mentions(text)
    assert len(mentions) == 1
    m = mentions[0]
    assert isinstance(m, TimeMention)
    assert (m.hour, m.minute, m.twelve_hour) == (hour, minute, twelve_hour)


@pytest.mark.parametrize(
    ("text", "hour", "minute", "twelve_hour"),
    [
        ("at ten", 10, 0, True),
        ("at 10", 10, 0, True),
        ("ten o'clock", 10, 0, True),
        ("half past ten", 10, 30, True),
        ("quarter past nine", 9, 15, True),
        ("quarter to eleven", 10, 45, True),
        ("a quarter to eleven", 10, 45, True),
        ("ten thirty", 10, 30, True),
        ("nine fifteen", 9, 15, True),
        ("nine oh five", 9, 5, True),
        ("nine forty-five", 9, 45, True),
        ("10:30", 10, 30, True),
        ("10 am", 10, 0, False),
        ("12 am", 0, 0, False),
        ("12 pm", 12, 0, False),
        ("3 pm", 15, 0, False),
        ("3pm", 15, 0, False),
        ("10:30 am", 10, 30, False),
        ("10:30 p.m.", 22, 30, False),
        ("half past nine in the morning", 9, 30, False),
        ("one o'clock in the afternoon", 13, 0, False),
        ("quarter to one in the afternoon", 12, 45, False),
        ("seven o'clock in the evening", 19, 0, False),
        ("at 14", 14, 0, False),
    ],
)
def test_parse_english_times(text: str, hour: int, minute: int, twelve_hour: bool) -> None:
    mentions = find_mentions(text)
    assert len(mentions) == 1
    m = mentions[0]
    assert isinstance(m, TimeMention)
    assert (m.hour, m.minute, m.twelve_hour) == (hour, minute, twelve_hour)


@pytest.mark.parametrize(
    ("text", "weekday", "day", "month"),
    [
        ("lunes", 0, None, None),
        ("miercoles", 2, None, None),
        ("miércoles", 2, None, None),
        ("sabado", 5, None, None),
        ("sábado", 5, None, None),
        ("Tuesday", 1, None, None),
        ("10 de noviembre", None, 10, 11),
        ("el 10", None, 10, None),
        ("el día 10", None, 10, None),
        ("el diez de noviembre", None, 10, 11),
        ("el veintidós", None, 22, None),
        ("el treinta y uno", None, 31, None),
        ("el treinta y uno de octubre", None, 31, 10),
        ("el uno", None, 1, None),
        ("el primero", None, 1, None),
        ("día uno", None, 1, None),
        ("día primero", None, 1, None),
        ("martes 10", 1, 10, None),
        ("el martes 10 de noviembre", 1, 10, 11),
        ("November 10", None, 10, 11),
        ("November 10th", None, 10, 11),
        ("10 November", None, 10, 11),
        ("the tenth", None, 10, None),
        ("the twenty-second", None, 22, None),
        ("the thirty-first", None, 31, None),
        ("1st", None, 1, None),
        ("10th", None, 10, None),
        ("22nd", None, 22, None),
        ("Tuesday the tenth", 1, 10, None),
        ("Tuesday 10", 1, 10, None),
        ("Tuesday 10 November", 1, 10, 11),
        ("Tuesday, November 10th", 1, 10, 11),
        ("noviembre", None, None, 11),
        ("November", None, None, 11),
        ("May", None, None, 5),
        ("May 5th", None, 5, 5),
    ],
)
def test_parse_dates(text: str, weekday: int | None, day: int | None, month: int | None) -> None:
    mentions = find_mentions(text)
    assert len(mentions) == 1
    m = mentions[0]
    assert isinstance(m, DateMention)
    assert (m.weekday, m.day, m.month) == (weekday, day, month)


@pytest.mark.parametrize(
    "text",
    [
        "",
        "   ",
        "112",
        "Llame al 112 si es urgente.",
        "Llame al uno uno dos.",
        "910 123 456",
        "Puede llamar al +44 20 7946 0001.",
        "40 euros",
        "€40",
        "€10.30",
        "10.30 euros",
        "40 pounds",
        "30 minutos",
        "45 minutes",
        "dos horas",
        "2 hours",
        "mañana",
        "Podemos verlo mañana.",
        "tiene dos citas",
        "dos pacientes",
        "las dos citas",
        "May I help you?",
        "That may be possible.",
        "The first available slot is ready.",
        "Wait a second, please.",
        "¿Le va bien?",
    ],
)
def test_do_not_read_cases(text: str) -> None:
    assert find_mentions(text) == []


def test_combined_date_and_time_extraction() -> None:
    es = find_mentions("Le reservo el martes 10 de noviembre a las nueve y media, ¿le parece bien?")
    assert len(es) == 2
    assert isinstance(es[0], DateMention)
    assert (es[0].weekday, es[0].day, es[0].month) == (1, 10, 11)
    assert isinstance(es[1], TimeMention)
    assert (es[1].hour, es[1].minute, es[1].twelve_hour) == (9, 30, True)

    en = find_mentions("Tuesday the tenth at half past nine")
    assert len(en) == 2
    assert isinstance(en[0], DateMention)
    assert (en[0].weekday, en[0].day, en[0].month) == (1, 10, None)
    assert isinstance(en[1], TimeMention)
    assert (en[1].hour, en[1].minute, en[1].twelve_hour) == (9, 30, True)

    # "Tuesday 10 in the morning" must not steal "10" as a time.
    tricky = find_mentions("Tuesday 10 in the morning")
    assert len(tricky) == 1
    assert isinstance(tricky[0], DateMention)
    assert (tricky[0].weekday, tricky[0].day, tricky[0].month) == (1, 10, None)

    # "that 10:30" must not capture "at" from inside "that".
    prefix_boundary = find_mentions("I confirm that 10:30 works")
    assert len(prefix_boundary) == 1
    assert isinstance(prefix_boundary[0], TimeMention)
    assert prefix_boundary[0].text == "10:30"

    # "el 10 por la mañana" is day 10, not 10:00.
    es_day_pod = find_mentions("el 10 por la mañana")
    assert len(es_day_pod) == 1
    assert isinstance(es_day_pod[0], DateMention)
    assert (es_day_pod[0].weekday, es_day_pod[0].day, es_day_pod[0].month) == (None, 10, None)

    # Modal "May" after a weekday must not be misread as Month 5.
    modal_may = find_mentions("Tuesday, May I confirm at half past nine?")
    assert len(modal_may) == 2
    assert isinstance(modal_may[0], DateMention)
    assert (modal_may[0].weekday, modal_may[0].day, modal_may[0].month) == (1, None, None)
    assert isinstance(modal_may[1], TimeMention)
    assert (modal_may[1].hour, modal_may[1].minute, modal_may[1].twelve_hour) == (9, 30, True)

    # Prices next to real dates/times are ignored without dropping the date/time.
    price_and_slot = find_mentions("El precio son 40€, el martes 10 a las 9:30")
    assert len(price_and_slot) == 2
    assert isinstance(price_and_slot[0], DateMention)
    assert (price_and_slot[0].weekday, price_and_slot[0].day) == (1, 10)
    assert isinstance(price_and_slot[1], TimeMention)
    assert (price_and_slot[1].hour, price_and_slot[1].minute) == (9, 30)


def test_spoken_module_round_trips_through_readback() -> None:
    # Check representative hours across the whole 24-hour clock in both languages.
    for hour in (0, 1, 8, 9, 11, 12, 13, 14, 17, 18, 20, 21, 23):
        for minute in (0, 5, 15, 25, 30, 40, 45, 55):
            moment = datetime(2026, 11, 10, hour, minute, tzinfo=MADRID)
            for lang in ("es", "en"):
                assert check_readback(moment, [spoken_time(moment, lang)]) is None
                assert check_readback(moment, [spoken_datetime(moment, lang)]) is None


def test_check_readback_valid_spanish_and_english() -> None:
    expected = datetime(2026, 11, 10, 9, 30, tzinfo=MADRID)  # Tuesday 10 Nov 09:30
    assert (
        check_readback(
            expected,
            ["Le reservo el martes 10 de noviembre a las nueve y media, ¿le parece bien?"],
        )
        is None
    )
    assert check_readback(expected, ["Tuesday the tenth at half past nine"]) is None
    # Split across multiple agent transcripts.
    assert (
        check_readback(
            expected,
            ["Le confirmo el martes 10 de noviembre.", "Será a las nueve y media de la mañana."],
        )
        is None
    )
    # UTC input converts to Madrid before checking.
    expected_utc = datetime(2026, 11, 10, 8, 30, tzinfo=UTC)
    assert check_readback(expected_utc, ["martes 10 a las 9:30 de la mañana"]) is None


def test_check_readback_wrong_time_day_weekday_and_meridiem() -> None:
    expected = datetime(2026, 11, 10, 9, 30, tzinfo=MADRID)  # Tuesday 10 Nov 09:30

    wrong_time = check_readback(expected, ["Le reservo el martes 10 a las diez."])
    assert wrong_time is not None
    assert wrong_time.kind == "wrong"
    assert wrong_time.heard == "Le reservo el martes 10 a las diez."

    wrong_day = check_readback(expected, ["Queda para el 11 de noviembre a las nueve y media."])
    assert wrong_day is not None
    assert wrong_day.kind == "wrong"

    wrong_weekday = check_readback(expected, ["Le apunto el miércoles 10 de noviembre."])
    assert wrong_weekday is not None
    assert wrong_weekday.kind == "wrong"

    # A pm time ("de la tarde") against a 09:30 slot is wrong.
    wrong_pm = check_readback(expected, ["Queda el martes 10 a las nueve y media de la tarde."])
    assert wrong_pm is not None
    assert wrong_pm.kind == "wrong"


def test_check_readback_wrong_puts_offending_text_first() -> None:
    expected = datetime(2026, 11, 10, 9, 30, tzinfo=MADRID)
    verdict = check_readback(
        expected,
        ["Perfecto, se la reservo.", "Queda para el miércoles 11 a las diez."],
    )
    assert verdict == ReadbackVerdict(
        kind="wrong",
        heard="Queda para el miércoles 11 a las diez. / Perfecto, se la reservo.",
    )


def test_check_readback_missing_cases() -> None:
    expected = datetime(2026, 11, 10, 9, 30, tzinfo=MADRID)
    assert check_readback(expected, ["¿Le va bien?"]) == ReadbackVerdict(
        kind="missing", heard="¿Le va bien?"
    )
    assert check_readback(expected, []) == ReadbackVerdict(kind="missing", heard="")
    assert check_readback(expected, ["   "]) == ReadbackVerdict(kind="missing", heard="")


def test_check_readback_move_with_also_allowed() -> None:
    old_start = datetime(2026, 11, 9, 11, 0, tzinfo=MADRID)  # Monday 9 Nov 11:00
    new_start = datetime(2026, 11, 10, 9, 30, tzinfo=MADRID)  # Tuesday 10 Nov 09:30

    # Naming both the old and the new appointment agrees.
    assert (
        check_readback(
            new_start,
            ["Cambio su cita del lunes 9 a las once al martes 10 a las nueve y media."],
            also_allowed=(old_start,),
        )
        is None
    )

    # Naming only the old appointment is missing (never mentioned the new slot).
    verdict = check_readback(
        new_start,
        ["Voy a cambiar su cita del lunes 9 a las once, ¿confirmamos?"],
        also_allowed=(old_start,),
    )
    assert verdict is not None
    assert verdict.kind == "missing"


def test_check_readback_twelve_hour_matches_both_halves() -> None:
    morning = datetime(2026, 11, 10, 10, 0, tzinfo=MADRID)
    evening = datetime(2026, 11, 10, 22, 0, tzinfo=MADRID)
    assert check_readback(morning, ["a las diez"]) is None
    assert check_readback(evening, ["a las diez"]) is None


def test_check_readback_rejects_naive_datetimes() -> None:
    naive = datetime(2026, 11, 10, 9, 30)
    aware = datetime(2026, 11, 10, 9, 30, tzinfo=MADRID)
    with pytest.raises(ValueError):
        check_readback(naive, ["a las nueve y media"])
    with pytest.raises(ValueError):
        check_readback(aware, ["a las nueve y media"], also_allowed=(naive,))


def test_end_time_alone_is_wrong_but_next_to_the_start_is_fine() -> None:
    start = datetime(2026, 11, 10, 10, 0, tzinfo=MADRID)
    end = datetime(2026, 11, 10, 10, 30, tzinfo=MADRID)
    slip = check_readback(start, ["Le apunto el martes a las diez y media, ¿lo confirmo?"], (end,))
    assert slip is not None and slip.kind == "wrong"
    both = check_readback(
        start, ["El martes a las diez hasta las diez y media, ¿lo confirmo?"], (end,)
    )
    assert both is None


def test_move_naming_only_the_old_time_on_the_new_day_is_wrong() -> None:
    old_start = datetime(2026, 11, 10, 10, 0, tzinfo=MADRID)
    old_end = datetime(2026, 11, 10, 10, 30, tzinfo=MADRID)
    new_start = datetime(2026, 11, 12, 11, 0, tzinfo=MADRID)
    new_end = datetime(2026, 11, 12, 11, 30, tzinfo=MADRID)
    allowed = (new_end, old_start, old_end)
    slip = check_readback(new_start, ["La paso al jueves a las diez."], allowed)
    assert slip is not None and slip.kind == "wrong"
    fine = check_readback(
        new_start, ["La paso del martes a las diez al jueves a las once."], allowed
    )
    assert fine is None


@pytest.mark.parametrize(
    "dob",
    [
        "fecha de nacimiento veintinueve de agosto de dos mil cuatro",
        "nacida el 29 de agosto de 2004",
        "born on August 29th 2004",
        "date of birth is the 29th of August",
    ],
)
def test_birth_date_is_not_the_appointment(dob):
    expected = datetime(2026, 12, 30, 17, tzinfo=MADRID)
    correct = f"{dob}, el miércoles treinta de diciembre a las cinco de la tarde"
    assert check_readback(expected, [correct]) is None
    assert check_readback(expected, [dob]).kind == "missing"
    assert check_readback(expected, [correct.replace("cinco", "cuatro")]).kind == "wrong"
    assert check_readback(expected, [correct.replace("miércoles", "martes")]).kind == "wrong"
    assert check_readback(expected, ["29 de agosto", correct]).kind == "wrong"
