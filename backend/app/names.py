"""Normalisation and Spanish phonetic folding for patient name matching (contracts §5.10)."""

from __future__ import annotations

import re
import unicodedata

PARTICLES: frozenset[str] = frozenset({"de", "del", "la", "las", "los", "y", "i"})

_RE_GE_GI = re.compile(r"g([ei])")
_RE_CE_CI = re.compile(r"c([ei])")
_RE_H_NOT_AFTER_C = re.compile(r"(?<!c)h")
_RE_Y_NON_VOWEL = re.compile(r"y(?![aeiou])")
_RE_DOUBLE = re.compile(r"(.)\1+")


def _split_letters(text: str) -> list[str]:
    decomposed = unicodedata.normalize("NFKD", text.lower())
    cleaned = [ch if ch.isalpha() else " " for ch in decomposed if unicodedata.category(ch) != "Mn"]
    return "".join(cleaned).split()


def _fold_word(word: str) -> str:
    word = _RE_GE_GI.sub(r"j\1", word)
    word = _RE_CE_CI.sub(r"s\1", word)
    word = word.replace("z", "s")
    word = word.replace("qu", "k")
    word = "".join(
        "k" if ch == "c" and i + 1 < len(word) and word[i + 1] not in ("e", "i", "h") else ch
        for i, ch in enumerate(word)
    )
    word = word.replace("v", "b")
    word = word.replace("ll", "y")
    word = _RE_H_NOT_AFTER_C.sub("", word)
    word = _RE_Y_NON_VOWEL.sub("i", word)
    if word.startswith("x"):
        word = "j" + word[1:]
    return _RE_DOUBLE.sub(r"\1", word)


def fold_words(text: str) -> list[str]:
    """Steps 1-3 of §5.10, applied word by word, in the contract's order. Particles are dropped
    after step 1 (before folding). Words that fold to the empty string are dropped.
    """
    folded: list[str] = []
    for raw in _split_letters(text):
        if raw in PARTICLES:
            continue
        result = _fold_word(raw)
        if result:
            folded.append(result)
    return folded


def name_matches(spoken: str, first_name: str, last_name1: str) -> bool:
    """True when the first folded word of first_name and every folded word of last_name1 are
    all among the folded spoken words. False if first_name or last_name1 folds to nothing.
    """
    first_words = fold_words(first_name)
    last_words = fold_words(last_name1)
    if not first_words or not last_words:
        return False
    spoken_set = set(fold_words(spoken))
    return first_words[0] in spoken_set and all(word in spoken_set for word in last_words)


def words_present(spoken: str, stored: str | None) -> bool:
    """True when stored is non-empty and every folded word of it is among the folded spoken
    words. Used to narrow namesakes by second surname.
    """
    if not stored:
        return False
    stored_words = fold_words(stored)
    if not stored_words:
        return False
    spoken_set = set(fold_words(spoken))
    return all(word in spoken_set for word in stored_words)
