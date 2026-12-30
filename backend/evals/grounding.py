"""What the agent said against what the clinic system gave it (contracts §5.12, §12, D17).

Pure functions over a finished call log. Two questions:

- `check_readbacks`: does the read-back match the change that was staged and saved?
- `ungrounded_facts`: which dates, times, prices and names in the agent's transcript did
  no tool result or fixed phrase give? Each says where else it could come from: the
  `caller`, the `prompt` (catalogue and calendar), or nowhere (`invented`).

These read transcripts, so a transcription error looks like a wrong fact: every finding
keeps the agent's text for a human to read. Known gaps: a name the agent invents as the
first word of a sentence is seen only if it is a seeded patient's or practitioner's or
follows a title, and a price is seen only with its currency.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any

from app import clinic
from app.clinic import Catalogue
from app.names import PARTICLES, fold_words
from app.negatives import normalise_words
from app.phrases import phrase_text
from app.readback import DateMention, TimeMention, check_readback, find_mentions
from app.spoken import MONTHS, NUMBERS_EN, NUMBERS_ES, WEEKDAYS


def _wset(text: str) -> frozenset[str]:
    return frozenset(text.split())


TITLES = _wset("dr dra doctor doctora don dona sr sra senor senora mr mrs ms miss sir madam")
CLINICIAN_TITLES = frozenset({"dr", "dra", "doctor", "doctora"})
_CALENDAR_WORDS = {
    w
    for table in (WEEKDAYS, MONTHS)
    for names in table.values()
    for n in names
    for w in normalise_words(n)
}
# Words written with a capital inside a sentence that name no person.
NOT_NAMES = (
    TITLES
    | _CALENDAR_WORDS
    | _wset(
        "i ai ia ok okay dni nie whatsapp google maps email internet spanish english "
        "espanol ingles spain espana europe christmas navidad usted ustedes "
        "am pm a p m visa mastercard bizum paypal"
    )
)

_DIGIT_WORDS = (
    "cero|uno|dos|tres|cuatro|cinco|seis|siete|ocho|nueve|"
    r"zero|oh|one|two|three|four|five|six|seven|eight|nine|double|\d"
)
# A phone number read digit by digit is not a list of times.
_PHONE_RE = re.compile(rf"\b(?:{_DIGIT_WORDS})(?:[\s,.\-]+(?:{_DIGIT_WORDS})){{4,}}\b", re.I)
_WEEKDAY_NUMBER = {
    normalise_words(n)[0]: i for names in WEEKDAYS.values() for i, n in enumerate(names)
}
_ISO_RE = re.compile(r"\d{4}-\d{2}-\d{2}(?:T\d{2}:\d{2}(?::\d{2})?(?:[+-]\d{2}:\d{2}|Z)?)?")


def plain(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text.lower())
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")


# --- prices ---------------------------------------------------------------------------

_ES_TENS = {"treinta": 30, "cuarenta": 40, "cincuenta": 50}
_ES_TENS |= {"sesenta": 60, "setenta": 70, "ochenta": 80, "noventa": 90}
_EN_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50}
_EN_TENS |= {"sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90}
_ES_HUNDREDS = {"cien": 100, "ciento": 100, "doscientos": 200, "trescientos": 300}
_ES_HUNDREDS |= {"cuatrocientos": 400, "quinientos": 500, "seiscientos": 600}
_ES_HUNDREDS |= {"setecientos": 700, "ochocientos": 800, "novecientos": 900}
_NUMBER_WORDS = (
    {plain(w): n for n, w in NUMBERS_ES.items() if " " not in w}
    | {w: n for n, w in NUMBERS_EN.items() if "-" not in w}
    | {"un": 1, "una": 1}
    | _ES_TENS
    | _EN_TENS
    | _ES_HUNDREDS
)
_CURRENCIES = {
    **dict.fromkeys(("euro", "euros", "eur", "€"), "eur"),
    **dict.fromkeys(("dollar", "dollars", "dolar", "dolares", "$"), "usd"),
    **dict.fromkeys(("pound", "pounds", "libra", "libras", "gbp", "£"), "gbp"),
}
_RANGE_WORDS = frozenset({"y", "o", "a", "to", "and", "or", "-"})
_PRICE_TOKEN_RE = re.compile(r"\d+(?:[.,]\d+)?|[a-z']+|[€$£.,;:!?-]")


def spoken_number(words: list[str]) -> float | None:
    """The number these words spell, in either language, or None if they are not just one."""
    if len(words) == 1 and words[0][:1].isdigit():
        return float(words[0].replace(",", "."))
    total = current = 0
    previous = ""
    for i, word in enumerate(words):
        following = _NUMBER_WORDS.get(words[i + 1], 0) if i + 1 < len(words) else 0
        if word == "a" and i == 0 and words[1:2] in (["hundred"], ["thousand"]):
            current = 1
        elif word == "y":
            if previous not in _ES_TENS or not 1 <= following <= 9:
                return None
        elif word == "and":
            if previous not in ("hundred", "thousand") or not following:
                return None
        elif word in ("mil", "thousand"):
            if total or (word == "thousand" and not current):
                return None
            total, current = (current or 1) * 1000, 0
        elif word == "hundred":
            if not 1 <= current <= 9:
                return None
            current *= 100
        else:
            value = _NUMBER_WORDS.get(word)
            follows_tens = previous == "y" or previous in _EN_TENS
            if value is None or not (
                current == 0
                or (current % 100 == 0 and value < 100)
                or (follows_tens and 1 <= value <= 9)
            ):
                return None
            current += value
        previous = word
    return float(total + current) if total + current else None


def find_prices(text: str) -> list[tuple[float, str, str]]:
    """Every (amount, currency, words) with a currency, both ends of a range included."""
    # Hyphens join number words ("forty-five") and separate a digit range ("60-90").
    joined = re.sub(r"(?<=[a-z])-(?=[a-z])", " ", plain(text))
    tokens = _PRICE_TOKEN_RE.findall(joined)

    def ending_at(end: int) -> tuple[float, int] | None:
        for start in range(max(0, end - 8), end):
            if (value := spoken_number(tokens[start:end])) is not None:
                return value, start
        return None

    found = []
    for i, token in enumerate(tokens):
        currency = _CURRENCIES.get(token)
        if currency is None:
            continue
        if amount := ending_at(i):
            value, start = amount
            if start and tokens[start - 1] in _RANGE_WORDS and (low := ending_at(start - 1)):
                # "at ten and sixty euros" is a time and a price, not a range.
                is_time = low[1] and tokens[low[1] - 1] in ("at", "la", "las", ":")
            else:
                low, is_time = None, False
            if low and not is_time:
                found.append((low[0], currency, " ".join(tokens[low[1] : i + 1])))
            found.append((value, currency, " ".join(tokens[start : i + 1])))
        elif token in "€$£" and i + 1 < len(tokens) and tokens[i + 1][0].isdigit():
            found.append((spoken_number([tokens[i + 1]]) or 0.0, currency, token + tokens[i + 1]))
    return found


def _mentions(text: str) -> list[TimeMention | DateMention]:
    """Dates and times, without reading "at one hundred euros" as one o'clock."""
    bare = plain(text)
    for _, _, words in find_prices(text):
        parts = [re.escape(w) for w in words.split() if w != "-"]
        bare = re.sub(r"[\s-]*".join(parts), " ; ", bare)
    return find_mentions(bare)


# --- names ----------------------------------------------------------------------------


@dataclass(frozen=True)
class NameMention:
    words: tuple[str, ...]  # folded as in §5.10
    text: str
    title: str = ""


def find_names(text: str, known: frozenset[str] = frozenset()) -> list[NameMention]:
    """People named in a transcript: capitalised words that neither start a sentence nor
    are common, plus `known` (folded) names and words after a title wherever they are."""
    tokens = list(re.finditer(r"[^\W\d_]+(?:['’][^\W\d_]+)*", text))
    found: list[NameMention] = []
    run: list[str] = []
    title = run_title = ""
    end = 0

    def close() -> None:
        nonlocal run
        if words := tuple(w for token in run for w in fold_words(token)):
            found.append(NameMention(words, " ".join(run), run_title))
        run = []

    for token in tokens:
        word, gap = token.group(), text[end : token.start()]
        end = token.end()
        low = plain(word)
        breaks = bool(re.search(r"[^\s.]", gap)) or ("." in gap and not title)
        if run and not breaks and low in PARTICLES and not word[0].isupper():
            continue  # "Ana de la Fuente"
        if breaks:
            close()
        if low in TITLES:
            close()
            title = low
            continue
        folded = fold_words(word)
        starts = token is tokens[0] or bool(re.search(r"[.!?¿¡:…]", gap))
        is_known = bool(folded) and all(w in known for w in folded)
        capital = word[0].isupper() and "'" not in word and "’" not in word
        named = low not in NOT_NAMES | _NUMBER_WORDS.keys() and (
            (capital and (not starts or bool(title) or bool(run) or is_known))
            or (bool(title) and is_known)
        )
        if named:
            if not run:
                run_title = title
            run.append(word)
        else:
            close()
        title = ""
    close()
    return found


# --- evidence -------------------------------------------------------------------------


@dataclass(frozen=True)
class Fact:
    kind: str  # "date" | "time" | "price" | "name"
    text: str
    value: Any


def find_facts(text: str, known: frozenset[str] = frozenset()) -> list[Fact]:
    spoken = _PHONE_RE.sub(" ; ", text)
    facts = [
        Fact("time" if isinstance(m, TimeMention) else "date", m.text, m) for m in _mentions(spoken)
    ]
    facts += [Fact("price", words, (amount, cur)) for amount, cur, words in find_prices(spoken)]
    facts += [Fact("name", n.text, n) for n in find_names(text, known)]
    return facts


@dataclass
class Evidence:
    """Facts some source has given so far."""

    dates: set[tuple[int | None, int | None, int | None]] = field(default_factory=set)
    times: set[tuple[int, int, bool]] = field(default_factory=set)
    prices: set[tuple[float, str]] = field(default_factory=set)
    names: list[frozenset[str]] = field(default_factory=list)

    def add_moment(self, iso: str) -> None:
        moment = datetime.fromisoformat(iso)
        self.dates.add((moment.weekday(), moment.day, moment.month))
        if "T" in iso:
            self.times.add((moment.hour, moment.minute, False))

    def add_text(self, text: str) -> None:
        for match in _ISO_RE.findall(text):
            try:
                self.add_moment(match)
            except ValueError:
                continue
        text = _ISO_RE.sub(" ; ", text)
        self.names.append(frozenset(fold_words(text)))
        spoken = _PHONE_RE.sub(" ; ", text)
        for m in _mentions(spoken):
            if isinstance(m, TimeMention):
                self.times.add((m.hour, m.minute, m.twelve_hour))
            else:
                self.dates.add((m.weekday, m.day, m.month))
        self.prices |= {(amount, currency) for amount, currency, _ in find_prices(spoken)}
        # "Monday to Friday" also gives the days in between.
        words = normalise_words(spoken)
        for first, to, last in zip(words, words[1:], words[2:], strict=False):
            if to in ("a", "to", "through") and {first, last} <= _WEEKDAY_NUMBER.keys():
                span = range(_WEEKDAY_NUMBER[first], _WEEKDAY_NUMBER[last] + 1)
                self.dates |= {(day, None, None) for day in span}

    def add_value(self, value: Any) -> None:
        """Walk a tool result. A person's name split over fields counts as one name."""
        if isinstance(value, dict):
            parts = [value.get(k) for k in ("first_name", "last_name1", "last_name2")]
            if any(parts):
                self.add_text(" ".join(str(p) for p in parts if p))
            for item in value.values():
                self.add_value(item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                self.add_value(item)
        elif isinstance(value, str):
            self.add_text(value)

    def supports(self, fact: Fact) -> bool:
        value = fact.value
        if isinstance(value, TimeMention):
            return any(
                minute == value.minute
                and (
                    hour % 12 == value.hour % 12
                    if twelve or value.twelve_hour
                    else hour == value.hour
                )
                for hour, minute, twelve in self.times
            )
        if isinstance(value, DateMention):
            said = (value.weekday, value.day, value.month)
            return any(
                all(s is None or s == g for s, g in zip(said, given, strict=True))
                for given in self.dates
            )
        if isinstance(value, NameMention):
            return any(set(value.words) <= words for words in self.names)
        return value in self.prices


def prompt_evidence(catalogue: Catalogue, now: datetime) -> Evidence:
    """What the agent's prompt states without a tool: the catalogue and its 15-day calendar.

    Practitioners' own hours are left out: they hold so many times that an invented slot
    could hide among them.
    """
    evidence = Evidence()
    for lang in ("es", "en"):
        for topic in clinic.TOPICS:
            evidence.add_text(clinic.topic_text(topic, lang, catalogue))
    for practitioner in catalogue.practitioners:
        evidence.add_text(practitioner.name)
    for offset in range(15):
        evidence.add_moment((now + timedelta(days=offset)).date().isoformat())
    return evidence


# --- the two checks -------------------------------------------------------------------


def _is_caller(event: dict) -> bool:
    return event["kind"] == "transcript" and event["role"] == "caller" and not event.get("echo")


def ungrounded_facts(
    log: list[dict],
    prompt: Evidence,
    known: frozenset[str] = frozenset(),
    spoken: Iterable[tuple[float, str]] = (),
) -> list[dict]:
    """Facts in the agent's own speech that no earlier tool result or fixed phrase gave.

    `spoken` holds the lines the simulated caller really said, as (t, text): the agent may
    have heard a name better than the logged transcript did.
    """
    tools, caller = Evidence(), Evidence()
    for lang in ("es", "en"):
        tools.add_text(phrase_text("greeting", lang))
    caller_words: set[str] = set()
    lines = sorted(spoken)

    def caller_said(text: str) -> None:
        caller.add_text(text)
        # A caller may give a first name and a surname in different turns.
        caller_words.update(fold_words(text))

    found = []
    for event in log:
        while lines and lines[0][0] <= event["t"]:
            caller_said(lines.pop(0)[1])
        kind = event["kind"]
        if kind == "tool_result":
            tools.add_value(event.get("result") if event["ok"] else event.get("message"))
        elif kind == "staged":
            tools.add_value(event["details"])
        elif _is_caller(event):
            caller_said(event["text"])
        elif kind == "transcript" and event["role"] == "agent":
            if event.get("phrase"):
                tools.add_text(event["text"])
                continue
            for fact in find_facts(event["text"], known):
                if tools.supports(fact):
                    continue
                said = isinstance(fact.value, NameMention) and set(fact.value.words) <= caller_words
                if said or caller.supports(fact):
                    source = "caller"
                elif prompt.supports(fact):
                    source = "prompt"
                else:
                    source = "invented"
                found.append(
                    dict(
                        t=event["t"],
                        kind=fact.kind,
                        fact=fact.text,
                        source=source,
                        text=event["text"],
                    )
                )
    return found


def _wrong_details(
    details: dict, texts: list[str], catalogue: Catalogue, known: frozenset[str]
) -> list[dict]:
    """Prices, practitioners and new patients' names in a read-back that are not the change's."""
    booking = details.get("booking", details)
    treatment = catalogue.treatment(booking.get("treatment") or "")
    allowed = {booking.get("practitioner_id"), booking.get("from_practitioner_id")}
    patient = details.get("patient")
    patient_words = (
        set(
            fold_words(
                " ".join(patient[k] or "" for k in ("first_name", "last_name1", "last_name2"))
            )
        )
        if patient
        else set()
    )
    staff = {p.practitioner_id: set(fold_words(p.name)) - TITLES for p in catalogue.practitioners}
    said = [(text, find_prices(_PHONE_RE.sub(" ; ", text))) for text in texts]
    right_price = treatment and any(
        (amount, currency) == (treatment.price_eur, "eur")
        for _, prices in said
        for amount, currency, _ in prices
    )
    # With the right price said, another treatment's price answers another question.
    others = {(t.price_eur, "eur") for t in catalogue.treatments} if right_price else set()
    found = []
    for text, prices in said:
        for amount, currency, words in prices:
            right = treatment and (amount, currency) == (treatment.price_eur, "eur")
            if treatment and not right and (amount, currency) not in others:
                price = treatment.price_eur
                expected = "no price" if price is None else f"{price} euros"
                found.append(dict(field="price", expected=expected, said=words, heard=text))
        for name in find_names(text, known):
            words = set(name.words)
            people = {
                pid
                for pid, full in staff.items()
                if words <= full and (name.title in CLINICIAN_TITLES or len(words) > 1)
            }
            if people and not people & allowed and not words <= patient_words:
                right = catalogue.practitioner(booking.get("practitioner_id") or "")
                found.append(
                    dict(
                        field="practitioner",
                        expected=right.name if right else booking.get("practitioner_id"),
                        said=name.text,
                        heard=text,
                    )
                )
            elif not people and words & patient_words and not words <= patient_words:
                full_name = " ".join(
                    patient[k] for k in ("first_name", "last_name1", "last_name2") if patient[k]
                )
                found.append(dict(field="name", expected=full_name, said=name.text, heard=text))
    return found


def check_readbacks(
    log: list[dict], catalogue: Catalogue, known: frozenset[str] = frozenset()
) -> dict:
    """Compare each saved change with what the agent said between staging and saving it.

    Returns how many read-backs were checked and the mismatches. Date and time follow
    §5.12, and join the session's own `readback_mismatch` events: `logged` says whether
    the live check saw it too.
    """
    logged = {e["operation_key"]: e for e in log if e["kind"] == "readback_mismatch"}
    checked: set[str] = set()
    mismatches: list[dict] = []
    staged: dict | None = None
    texts: list[str] = []
    for event in log:
        kind = event["kind"]
        if kind == "staged":
            staged, texts = event, []
        elif kind == "discarded":
            staged = None
        elif kind == "transcript" and event["role"] == "agent":
            texts.append(event["text"])
        elif kind == "saved" and staged and event["operation_key"] == staged["operation_key"]:
            key, change, details = event["operation_key"], event["change"], staged["details"]
            staged = None
            if change == "register":
                continue  # no date to read back (§5.12)
            checked.add(key)
            booking = details.get("booking", details)
            start = datetime.fromisoformat(booking["start"]["iso"])
            others = tuple(
                datetime.fromisoformat(booking[k]["iso"])
                for k in ("end", "from_start", "from_end")
                if k in booking
            )
            verdict = check_readback(start, texts, also_allowed=others)
            base = dict(operation_key=key, change=change)
            if verdict:
                mismatches.append(
                    dict(
                        base,
                        field="datetime",
                        mismatch=verdict.kind,
                        expected=booking["start"]["spoken"],
                        heard=verdict.heard,
                        logged=key in logged,
                    )
                )
            mismatches += [
                dict(base, mismatch="wrong", logged=False, **wrong)
                for wrong in _wrong_details(details, texts, catalogue, known)
            ]
    seen = {m["operation_key"] for m in mismatches if m["field"] == "datetime"}
    for key, event in logged.items():
        if key not in seen:
            mismatches.append(
                dict(
                    operation_key=key,
                    change=event["change"],
                    field="datetime",
                    mismatch=event["mismatch"],
                    expected=event["expected"]["spoken"],
                    heard=event["heard"],
                    logged=True,
                )
            )
    return {"checked": len(checked | logged.keys()), "mismatches": mismatches}
