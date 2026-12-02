"""Unit tests for app.names (contracts §5.10)."""

from __future__ import annotations

import pytest

from app.names import PARTICLES, fold_words, name_matches, words_present

MATCHING_SURNAME_PAIRS: tuple[tuple[str, str], ...] = (
    ("Jiménez", "Giménez"),
    ("Vázquez", "Basques"),
    ("Hernández", "Ernandes"),
    ("Llorente", "Yorente"),
    ("González", "Gonsalez"),
    ("Castillo", "Castiyo"),
    ("Carrasco", "Carasco"),
    ("de la Fuente", "Fuente"),
)

MATCHING_FIRST_NAME_PAIRS: tuple[tuple[str, str], ...] = (
    ("Isabel", "Ysabel"),
    ("Cecilia", "Sesilia"),
    ("Ximena", "Jimena"),
)

NON_MATCHING_PAIRS: tuple[tuple[str, str], ...] = (
    ("Martín", "Martina"),
    ("Rosa", "Rosas"),
    ("Pérez", "Peña"),
    ("Luis", "Luisa"),
)


@pytest.mark.parametrize(("left", "right"), MATCHING_SURNAME_PAIRS)
def test_matching_surname_pairs_both_directions(left: str, right: str) -> None:
    assert fold_words(left) == fold_words(right)
    assert name_matches(f"Ana {left}", "Ana", right) is True
    assert name_matches(f"Ana {right}", "Ana", left) is True


@pytest.mark.parametrize(("left", "right"), MATCHING_FIRST_NAME_PAIRS)
def test_matching_first_name_pairs_both_directions(left: str, right: str) -> None:
    assert fold_words(left) == fold_words(right)
    assert name_matches(f"{left} López", right, "López") is True
    assert name_matches(f"{right} López", left, "López") is True


@pytest.mark.parametrize(("left", "right"), NON_MATCHING_PAIRS)
def test_non_matching_pairs(left: str, right: str) -> None:
    assert fold_words(left) != fold_words(right)
    assert name_matches(f"Ana {left}", "Ana", right) is False
    assert name_matches(f"Ana {right}", "Ana", left) is False
    assert name_matches(f"{left} García", right, "García") is False
    assert name_matches(f"{right} García", left, "García") is False


def test_specific_fold_rules() -> None:
    assert fold_words("Carrasco") == ["karasko"]
    assert fold_words("Rey") == ["rei"]
    # ch keeps its c and h; word-final c is kept; standalone h drops to empty.
    assert fold_words("Chávez") == ["chabes"]
    assert fold_words("Isaac") == ["isac"]
    assert fold_words("H") == []
    assert fold_words("Begoña Agüero") == ["begona", "aguero"]


def test_case_accents_and_punctuation_never_matter() -> None:
    assert fold_words("MARÍA-JOSÉ   o'brien") == fold_words("María José O Brien")
    assert name_matches("MARÍA-JOSÉ   o'brien", "María José", "O'Brien") is True
    assert name_matches("  ¡GIMÉNEZ, ANA!  ", "ana", "Jiménez") is True


def test_order_extra_words_and_compound_names() -> None:
    # Surname first, extra second surname ignored.
    assert name_matches("García López, María", "María", "García") is True
    # Extra middle name and second surname ignored.
    assert name_matches("María Carmen García López", "María", "García") is True
    # Missing surname does not match.
    assert name_matches("María", "María", "García") is False
    # Compound first name matches on its first folded word only.
    assert name_matches("María García", "María José", "García") is True
    assert name_matches("José García", "María José", "García") is False


def test_compound_first_surname_needs_every_non_particle_word() -> None:
    assert name_matches("Carlos Ruiz Velasco", "Carlos", "Ruiz de Velasco") is True
    assert name_matches("Carlos Ruiz de Velasco", "Carlos", "Ruiz de Velasco") is True
    assert name_matches("Carlos Ruiz", "Carlos", "Ruiz de Velasco") is False
    assert name_matches("Carlos Velasco", "Carlos", "Ruiz de Velasco") is False


def test_empty_or_particle_only_inputs() -> None:
    assert set(PARTICLES) == {"de", "del", "la", "las", "los", "y", "i"}
    assert fold_words("de del la las los y i") == []
    assert name_matches("Ana García", "", "García") is False
    assert name_matches("Ana García", "Ana", "") is False
    assert name_matches("Ana García", "de la", "García") is False
    assert name_matches("Ana García", "Ana", "de la") is False


def test_words_present_for_second_surname() -> None:
    assert words_present("Ana García Vázquez", "Basques") is True
    assert words_present("Ana García de la Fuente", "Fuente") is True
    assert words_present("Ana García Ruiz Velasco", "Ruiz de Velasco") is True
    assert words_present("Ana García Ruiz", "Ruiz de Velasco") is False
    assert words_present("Ana García", None) is False
    assert words_present("Ana García", "") is False
    assert words_present("Ana García", "   ") is False
    assert words_present("Ana García", "de la") is False
