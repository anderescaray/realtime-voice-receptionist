"""Unit tests for app.spoken (contracts §5.1)."""

from __future__ import annotations

from datetime import UTC, date, datetime

import pytest

from app.spoken import (
    MADRID,
    MONTHS,
    NUMBERS_EN,
    NUMBERS_ES,
    WEEKDAYS,
    iso,
    spoken_date,
    spoken_datetime,
    spoken_time,
)


def test_tables_shape() -> None:
    assert WEEKDAYS["es"][2] == "miércoles"
    assert WEEKDAYS["es"][5] == "sábado"
    assert WEEKDAYS["en"][0] == "Monday"
    assert len(WEEKDAYS["es"]) == 7
    assert len(WEEKDAYS["en"]) == 7
    assert len(MONTHS["es"]) == 12
    assert len(MONTHS["en"]) == 12
    assert MONTHS["es"][10] == "noviembre"
    assert MONTHS["en"][10] == "November"


def test_number_word_tables() -> None:
    assert len(NUMBERS_ES) == 59
    assert len(NUMBERS_EN) == 59
    assert NUMBERS_ES[16] == "dieciséis"
    assert NUMBERS_ES[21] == "veintiuno"
    assert NUMBERS_ES[22] == "veintidós"
    assert NUMBERS_ES[29] == "veintinueve"
    assert NUMBERS_ES[31] == "treinta y uno"
    assert NUMBERS_ES[59] == "cincuenta y nueve"
    assert NUMBERS_EN[21] == "twenty-one"
    assert NUMBERS_EN[40] == "forty"
    assert NUMBERS_EN[59] == "fifty-nine"


def test_contract_example_exact() -> None:
    moment = datetime(2026, 11, 10, 9, 30, tzinfo=MADRID)
    assert spoken_date(date(2026, 11, 10), "es") == "martes 10 de noviembre"
    assert spoken_date(date(2026, 11, 10), "en") == "Tuesday 10 November"
    assert (
        spoken_datetime(moment, "es") == "martes 10 de noviembre a las nueve y media de la mañana"
    )
    assert spoken_datetime(moment, "en") == "Tuesday 10 November at half past nine in the morning"
    assert iso(moment) == "2026-11-10T09:30:00+01:00"


@pytest.mark.parametrize(
    ("hour", "minute", "lang", "expected"),
    [
        (9, 0, "es", "las nueve de la mañana"),
        (9, 5, "es", "las nueve y cinco de la mañana"),
        (9, 15, "es", "las nueve y cuarto de la mañana"),
        (9, 25, "es", "las nueve y veinticinco de la mañana"),
        (9, 30, "es", "las nueve y media de la mañana"),
        (9, 40, "es", "las diez menos veinte de la mañana"),
        (9, 45, "es", "las diez menos cuarto de la mañana"),
        (12, 0, "es", "las doce del mediodía"),
        (12, 45, "es", "la una menos cuarto del mediodía"),
        (13, 0, "es", "la una del mediodía"),
        (13, 15, "es", "la una y cuarto del mediodía"),
        (13, 45, "es", "las dos menos cuarto del mediodía"),
        (14, 0, "es", "las dos de la tarde"),
        (20, 30, "es", "las ocho y media de la tarde"),
        (21, 0, "es", "las nueve de la noche"),
        (0, 0, "es", "las doce de la mañana"),
        (0, 45, "es", "la una menos cuarto de la mañana"),
        (9, 0, "en", "nine o'clock in the morning"),
        (9, 5, "en", "nine oh five in the morning"),
        (9, 15, "en", "quarter past nine in the morning"),
        (9, 30, "en", "half past nine in the morning"),
        (9, 40, "en", "nine forty in the morning"),
        (9, 45, "en", "quarter to ten in the morning"),
        (9, 55, "en", "nine fifty-five in the morning"),
        (12, 45, "en", "quarter to one in the afternoon"),
        (13, 0, "en", "one o'clock in the afternoon"),
        (17, 15, "en", "quarter past five in the afternoon"),
        (18, 0, "en", "six o'clock in the evening"),
        (21, 45, "en", "quarter to ten in the evening"),
        (0, 0, "en", "twelve o'clock in the morning"),
    ],
)
def test_spoken_time_cases(hour: int, minute: int, lang: str, expected: str) -> None:
    moment = datetime(2026, 11, 10, hour, minute, tzinfo=MADRID)
    assert spoken_time(moment, lang) == expected


def test_spoken_datetime_article_la_vs_las() -> None:
    one_pm = datetime(2026, 11, 10, 13, 0, tzinfo=MADRID)
    assert spoken_datetime(one_pm, "es") == "martes 10 de noviembre a la una del mediodía"
    assert spoken_datetime(one_pm, "en") == "Tuesday 10 November at one o'clock in the afternoon"

    quarter_to_one = datetime(2026, 11, 10, 12, 45, tzinfo=MADRID)
    assert (
        spoken_datetime(quarter_to_one, "es")
        == "martes 10 de noviembre a la una menos cuarto del mediodía"
    )


def test_utc_converted_to_madrid_summer_and_winter() -> None:
    summer_utc = datetime(2026, 7, 15, 8, 15, tzinfo=UTC)  # 10:15 CEST (+02:00)
    assert iso(summer_utc) == "2026-07-15T10:15:00+02:00"
    assert spoken_time(summer_utc, "es") == "las diez y cuarto de la mañana"
    assert spoken_time(summer_utc, "en") == "quarter past ten in the morning"
    assert (
        spoken_datetime(summer_utc, "es")
        == "miércoles 15 de julio a las diez y cuarto de la mañana"
    )

    winter_utc = datetime(2026, 11, 10, 8, 30, tzinfo=UTC)  # 09:30 CET (+01:00)
    assert iso(winter_utc) == "2026-11-10T09:30:00+01:00"
    assert spoken_time(winter_utc, "es") == "las nueve y media de la mañana"
    assert spoken_time(winter_utc, "en") == "half past nine in the morning"


def test_dst_transition_days_2027() -> None:
    # Spring forward: 2027-03-28, 00:30 UTC -> 01:30 +01:00; 01:30 UTC -> 03:30 +02:00.
    before_spring = datetime(2027, 3, 28, 0, 30, tzinfo=UTC)
    after_spring = datetime(2027, 3, 28, 1, 30, tzinfo=UTC)
    assert iso(before_spring) == "2027-03-28T01:30:00+01:00"
    assert spoken_time(before_spring, "es") == "la una y media de la mañana"
    assert iso(after_spring) == "2027-03-28T03:30:00+02:00"
    assert spoken_time(after_spring, "es") == "las tres y media de la mañana"
    assert spoken_time(after_spring, "en") == "half past three in the morning"

    # Fall back: 2027-10-31, 00:30 UTC -> 02:30 +02:00; 01:30 UTC -> 02:30 +01:00.
    before_fall = datetime(2027, 10, 31, 0, 30, tzinfo=UTC)
    after_fall = datetime(2027, 10, 31, 1, 30, tzinfo=UTC)
    assert iso(before_fall) == "2027-10-31T02:30:00+02:00"
    assert spoken_time(before_fall, "en") == "half past two in the morning"
    assert iso(after_fall) == "2027-10-31T02:30:00+01:00"
    assert spoken_time(after_fall, "en") == "half past two in the morning"

    after_fall_later = datetime(2027, 10, 31, 9, 0, tzinfo=UTC)
    assert iso(after_fall_later) == "2027-10-31T10:00:00+01:00"
    assert (
        spoken_datetime(after_fall_later, "es") == "domingo 31 de octubre a las diez de la mañana"
    )


def test_iso_drops_microseconds_and_includes_seconds() -> None:
    moment = datetime(2026, 11, 10, 9, 30, 0, 987654, tzinfo=MADRID)
    assert iso(moment) == "2026-11-10T09:30:00+01:00"


def test_naive_datetime_and_unknown_language_raise() -> None:
    naive = datetime(2026, 11, 10, 9, 30)
    with pytest.raises(ValueError):
        spoken_time(naive, "es")
    with pytest.raises(ValueError):
        spoken_datetime(naive, "en")
    with pytest.raises(ValueError):
        iso(naive)
    with pytest.raises(ValueError):
        spoken_date(naive, "es")

    aware = datetime(2026, 11, 10, 9, 30, tzinfo=MADRID)
    with pytest.raises(ValueError):
        spoken_date(date(2026, 11, 10), "fr")
    with pytest.raises(ValueError):
        spoken_time(aware, "fr")
    with pytest.raises(ValueError):
        spoken_datetime(aware, "fr")
