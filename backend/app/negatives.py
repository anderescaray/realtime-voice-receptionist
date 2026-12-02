"""Bilingual clear-negative matching for confirmation checks (contracts §5.9)."""

from __future__ import annotations

import unicodedata

NEGATIVES_ES: tuple[str, ...] = (
    "no",
    "mejor no",
    "todavía no",
    "aún no",
    "espera",
    "espere",
    "un momento",
    "cancela",
    "cancele",
    "cancelar",
    "olvídalo",
    "olvídelo",
    "déjalo",
    "déjelo",
)

NEGATIVES_EN: tuple[str, ...] = (
    "no",
    "nope",
    "not yet",
    "wait",
    "hold on",
    "cancel",
    "don't",
    "do not",
    "never mind",
    "stop",
)


def normalise_words(text: str) -> list[str]:
    """Lowercase, strip accents (NFKD, drop combining marks), map the typographic apostrophe
    U+2019 to "'", replace every char that is not a letter, digit or "'" with a space, split.
    """
    decomposed = unicodedata.normalize("NFKD", text.lower().replace("\u2019", "'"))
    cleaned = [
        ch if (ch.isalpha() or ch.isdigit() or ch == "'") else " "
        for ch in decomposed
        if unicodedata.category(ch) != "Mn"
    ]
    return "".join(cleaned).split()


_PATTERNS: tuple[tuple[str, tuple[str, ...]], ...] = tuple(
    (" ".join(tokens), tuple(tokens))
    for entry in (*NEGATIVES_ES, *NEGATIVES_EN)
    if (tokens := normalise_words(entry))
)


def _contains_run(words: list[str], target: tuple[str, ...]) -> bool:
    n = len(target)
    if n == 0 or n > len(words):
        return False
    if n == 1:
        return target[0] in words
    return any(tuple(words[i : i + n]) == target for i in range(len(words) - n + 1))


def find_negative(text: str) -> str | None:
    """The first list entry (normalised) found in the text as a whole word or whole run of
    consecutive words, or None. Spanish entries are checked before English ones.
    """
    words = normalise_words(text)
    if not words:
        return None
    for label, target in _PATTERNS:
        if _contains_run(words, target):
            return label
    return None


def is_clear_negative(text: str) -> bool:
    """True when text contains any clear negative phrase in Spanish or English."""
    return find_negative(text) is not None
