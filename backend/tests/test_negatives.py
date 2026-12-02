"""Unit tests for app.negatives (contracts §5.9)."""

from __future__ import annotations

import pytest

from app.negatives import (
    NEGATIVES_EN,
    NEGATIVES_ES,
    find_negative,
    is_clear_negative,
    normalise_words,
)

SPANISH_SENTENCES: dict[str, str] = {
    "no": "No, ese día me viene fatal.",
    "mejor no": "Pensándolo bien, mejor no la guarde.",
    "todavía no": "Todavía no sé si puedo salir del trabajo.",
    "aún no": "Aún no me han confirmado el horario.",
    "espera": "Espera, que voy a consultar la agenda.",
    "espere": "Espere, que lo miro con mi mujer.",
    "un momento": "Un momento, déjeme comprobar si tengo libre.",
    "cancela": "Cancela eso, por favor.",
    "cancele": "Cancele la reserva, prefiero otro día.",
    "cancelar": "Quiero cancelar antes de guardar nada.",
    "olvídalo": "Olvídalo, ya llamaré más tarde.",
    "olvídelo": "Olvídelo, al final no voy a poder ir.",
    "déjalo": "Déjalo así, gracias.",
    "déjelo": "Déjelo, mejor lo hablamos la semana que viene.",
}

ENGLISH_SENTENCES: dict[str, str] = {
    "no": "No, Thursday does not work for me.",
    "nope": "Nope, that's too early in the morning.",
    "not yet": "Not yet, let me check my calendar first.",
    "wait": "Wait, I think I have a meeting then.",
    "hold on": "Hold on, let me ask my partner.",
    "cancel": "Please cancel that booking.",
    "don't": "Don't book it just yet.",
    "do not": "Please do not confirm that slot.",
    "never mind": "Never mind, I will call back tomorrow.",
    "stop": "Stop, that is the wrong Tuesday.",
}


def test_sentence_tables_cover_every_list_entry() -> None:
    assert set(SPANISH_SENTENCES) == set(NEGATIVES_ES)
    assert set(ENGLISH_SENTENCES) == set(NEGATIVES_EN)


@pytest.mark.parametrize("entry", NEGATIVES_ES)
def test_spanish_entry_triggers_alone_and_in_sentence(entry: str) -> None:
    assert is_clear_negative(entry) is True
    assert find_negative(entry) is not None
    sentence = SPANISH_SENTENCES[entry]
    assert is_clear_negative(sentence) is True
    assert find_negative(sentence) is not None


@pytest.mark.parametrize("entry", NEGATIVES_EN)
def test_english_entry_triggers_alone_and_in_sentence(entry: str) -> None:
    assert is_clear_negative(entry) is True
    assert find_negative(entry) is not None
    sentence = ENGLISH_SENTENCES[entry]
    assert is_clear_negative(sentence) is True
    assert find_negative(sentence) is not None


@pytest.mark.parametrize(
    "text",
    [
        "¡NO!",
        "Aun no",
        "AÚN NO.",
        "No, el jueves no",
        "wait...",
        "Don\u2019t",
        "OLVIDALO!",
        "DEJELO, por favor",
        "HOLD ON!!!",
        "Never   mind...",
    ],
)
def test_case_accents_and_punctuation_do_not_matter(text: str) -> None:
    assert is_clear_negative(text) is True


@pytest.mark.parametrize(
    "text",
    [
        "noviembre",
        "nota",
        "cancellation",
        "waiter",
        "stopped",
        "nonstop",
        "knot",
        "esperanza",
        "momentos",
        "momento",
        "el momento es bueno",
        "hold",
        "mind",
        "yet",
        "notable",
    ],
)
def test_whole_word_matching_holds(text: str) -> None:
    assert is_clear_negative(text) is False
    assert find_negative(text) is None


@pytest.mark.parametrize(
    "text",
    [
        "sí",
        "vale, perfecto",
        "sí, por favor",
        "yes please",
        "that's fine",
        "perfecto, gracias",
        "okay, book it",
    ],
)
def test_clear_yeses_pass(text: str) -> None:
    assert is_clear_negative(text) is False
    assert find_negative(text) is None


@pytest.mark.parametrize(
    "text",
    [
        # Deliberate false refusals (contracts §5.9): the list errs towards refusing
        # so a missed "no" never saves an unwanted change.
        "sí, no hay problema",
        "yes, don't worry",
    ],
)
def test_known_false_refusals_are_deliberately_refused(text: str) -> None:
    assert is_clear_negative(text) is True


@pytest.mark.parametrize("text", ["", "   ", "\t\n  ", ".,!?—"])
def test_empty_and_whitespace_are_not_negatives(text: str) -> None:
    assert is_clear_negative(text) is False
    assert find_negative(text) is None


def test_find_negative_precedence_and_normalised_output() -> None:
    # Spanish entries are checked before English ones.
    assert find_negative("wait, espera por favor") == "espera"
    # Returned label is normalised (accents stripped, apostrophe normalised).
    assert find_negative("Olvídalo") == "olvidalo"
    assert find_negative("Déjelo") == "dejelo"
    assert find_negative("Don\u2019t book it") == "don't"
    assert find_negative("Hold on please") == "hold on"


def test_normalise_words_rules() -> None:
    assert normalise_words("¡Aún no, don\u2019t!") == ["aun", "no", "don't"]
    assert normalise_words("cita_10:30") == ["cita", "10", "30"]
    assert normalise_words("   ") == []
