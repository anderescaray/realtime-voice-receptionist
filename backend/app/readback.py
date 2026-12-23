"""Bilingual date/time parser and read-back checker (contracts §5.12)."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from datetime import datetime

from app.negatives import normalise_words
from app.spoken import MADRID, MONTHS, NUMBERS_EN, NUMBERS_ES, WEEKDAYS


@dataclass(frozen=True)
class TimeMention:
    hour: int  # 0-23 as heard; when the phrase gives no am/pm or part of day, 1-12
    minute: int
    twelve_hour: bool  # True when the hour could be either half of the day
    text: str  # the words it was read from


@dataclass(frozen=True)
class DateMention:
    weekday: int | None  # 0 = Monday
    day: int | None  # day of month
    month: int | None  # 1-12
    text: str


@dataclass(frozen=True)
class ReadbackVerdict:
    kind: str  # "wrong" | "missing"
    heard: str  # the agent text(s) that were read, joined with " / "; offending text first


def _wset(text: str) -> frozenset[str]:
    return frozenset(text.split())


_WEEKDAYS = {normalise_words(n)[0]: i for names in WEEKDAYS.values() for i, n in enumerate(names)}
_MONTHS = {
    normalise_words(n)[0]: i for names in MONTHS.values() for i, n in enumerate(names, 1)
} | {"setiembre": 9}
_ES_NUMS = {normalise_words(w)[0]: n for n, w in NUMBERS_ES.items() if " " not in w}
_ES_HOURS = {"una": 1, **{w: n for w, n in _ES_NUMS.items() if 2 <= n <= 12}}
_EN_HOURS = {NUMBERS_EN[n]: n for n in range(1, 13)}
_EN_UNITS = {NUMBERS_EN[n]: n for n in range(1, 10)}
_EN_TEENS = {NUMBERS_EN[n]: n for n in range(10, 20)}
_EN_TENS = {NUMBERS_EN[n]: n for n in (20, 30, 40, 50)}
_EN_ORD_WORDS = (
    "first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth "
    "thirteenth fourteenth fifteenth sixteenth seventeenth eighteenth nineteenth twentieth"
)
_EN_ORDINALS = {w: i for i, w in enumerate(_EN_ORD_WORDS.split(), 1)} | {"thirtieth": 30}
_ES_FIXED_MIN = {
    ("en", "punto"): (0, False),
    ("y", "media"): (30, False),
    ("y", "cuarto"): (15, False),
    ("menos", "cuarto"): (15, True),
}
_PART_OF_DAY: tuple[tuple[tuple[str, ...], str], ...] = (
    (("de", "la", "manana"), "am"),
    (("por", "la", "manana"), "am"),
    (("del", "mediodia"), "pm"),
    (("de", "mediodia"), "pm"),
    (("de", "la", "tarde"), "pm"),
    (("por", "la", "tarde"), "pm"),
    (("de", "la", "noche"), "pm"),
    (("por", "la", "noche"), "pm"),
    (("in", "the", "morning"), "am"),
    (("in", "the", "afternoon"), "pm"),
    (("in", "the", "evening"), "pm"),
    (("at", "night"), "pm"),
)
_UNIT_FOLLOWERS = _wset(
    "euro euros eur pound pounds gbp dollar dollars dolar dolares minuto minutos "
    "minute minutes hora horas hour hours cita citas appointment appointments "
    "paciente pacientes patient patients dia dias day days semana semanas week weeks "
    "mes meses month months ano anos year years vez veces time times persona personas"
)
_ORDINAL_NON_DATE = _UNIT_FOLLOWERS | _wset(
    "slot available option surname name one thing visit call floor question "
    "dentist doctor point place step choice"
)
_MAY_MODAL = _wset(
    "i we you they he she it there be have not also still already just need want "
    "take call ask come go get make see prefer like wish help change book cancel move offer"
)

_MASK_RES = (
    re.compile(r"[€£$]\s*\d+(?:[.,]\d+)?"),
    re.compile(
        r"\b\d+(?:[.,]\d+)?\s*(?:euros?|eur|pounds?|gbp|dolares?|dollars?|[€£$])(?![a-z0-9])"
    ),
    re.compile(r"\+\d{1,3}(?:[\s\-]\d{1,4}){2,}"),
    re.compile(r"\b\d{2,4}(?:[\s\-]\d{2,4}){2,}\b"),
    re.compile(r"\b\d{3,}\b"),
    re.compile(r"\b\d+(?:[.,]\d+)?\s*(?:minutos?|minutes?|horas?|hours?)\b"),
)
_POD_RE = "(?:" + "|".join(r"\s+".join(p) for p, _ in _PART_OF_DAY) + ")"
_PFX_RE = r"(?:\b(?:a\s+las?|las?|at)\s+)?"
_AP_RE = r"(a\.?m\.?|p\.?m\.?)"
_RAW_TIME_RES = (
    re.compile(
        rf"{_PFX_RE}(?<!\d[.:])\b(?P<h>\d{{1,2}})[:.](?P<m>\d{{2}})h?\b(?![.:]\d)"
        rf"(?:\s*(?:en\s+punto|o'clock))?(?:\s*(?P<ap>{_AP_RE})(?![a-z0-9]))?"
        rf"(?:\s+(?P<pod>{_POD_RE})\b)?"
    ),
    re.compile(
        rf"{_PFX_RE}\b(?P<h>\d{{1,2}})h(?P<m>\d{{2}})?\b"
        rf"(?:\s*(?:en\s+punto))?(?:\s+(?P<pod>{_POD_RE})\b)?"
    ),
    re.compile(
        rf"{_PFX_RE}\b(?P<h>\d{{1,2}})\s*(?P<ap>{_AP_RE})(?![a-z0-9])"
        rf"(?:\s+(?P<pod>{_POD_RE})\b)?"
    ),
)
_RE_AM_PM_DOT = re.compile(r"(?<![a-z0-9])([ap])\.m\.(?![a-z0-9])")
_RE_DIG_ORD = re.compile(r"^([1-9]|[12]\d|3[01])(st|nd|rd|th)$")


def _strip_accents(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text.lower().replace("\u2019", "'"))
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")


def _resolve_time(
    raw_hour: int, minute: int, *, is_minus: bool = False, meridiem: str | None = None
) -> tuple[int, int, bool]:
    if raw_hour == 0 or raw_hour > 12:
        return (
            (raw_hour - 1) % 24 if is_minus else raw_hour,
            (60 - minute if is_minus else minute),
            False,
        )
    h12 = ((raw_hour - 2) % 12) + 1 if is_minus else raw_hour
    final_min = 60 - minute if is_minus else minute
    if meridiem == "am":
        return (0 if h12 == 12 else h12), final_min, False
    if meridiem == "pm":
        return (12 if h12 == 12 else h12 + 12), final_min, False
    return h12, final_min, True


def _consume_pod(words: list[str], i: int) -> tuple[str | None, int]:
    for pat, mer in _PART_OF_DAY:
        if tuple(words[i : i + len(pat)]) == pat:
            return mer, i + len(pat)
    return None, i


def _extract_raw_times(
    raw: str,
) -> tuple[list[tuple[int, int, TimeMention]], list[tuple[int, int]]]:
    masked = [m.span() for pat in _MASK_RES for m in pat.finditer(raw)]
    found: list[tuple[int, int, TimeMention]] = []
    for pat in _RAW_TIME_RES:
        for m in pat.finditer(raw):
            span = m.span()
            if any(span[0] < e and s < span[1] for s, e in masked):
                continue
            h = int(m.group("h"))
            m_str = m.groupdict().get("m")
            minute = int(m_str) if m_str is not None else 0
            ap, pod = m.groupdict().get("ap"), m.groupdict().get("pod")
            if (ap and not (1 <= h <= 12)) or not (0 <= h <= 23 and 0 <= minute <= 59):
                continue
            mer = (
                ("am" if ap.startswith("a") else "pm")
                if ap
                else (_consume_pod(normalise_words(pod), 0)[0] if pod else None)
            )
            hour, fmin, t12 = _resolve_time(h, minute, meridiem=mer)
            masked.append(span)
            found.append((span[0], 0, TimeMention(hour, fmin, t12, m.group(0).strip())))
    return found, sorted(masked)


def _unmasked_chunks(raw: str, masked: list[tuple[int, int]]) -> list[tuple[int, str]]:
    chunks: list[tuple[int, str]] = []
    cursor = 0
    for start, end in masked:
        if start > cursor:
            chunks.append((cursor, raw[cursor:start]))
        cursor = max(cursor, end)
    if cursor < len(raw):
        chunks.append((cursor, raw[cursor:]))
    return chunks


def _next_in(words: list[str], idx: int, vocab: frozenset[str]) -> bool:
    return idx < len(words) and words[idx] in vocab


def _parse_es_num(
    words: list[str], i: int, *, max_val: int, allow_primero: bool = False
) -> tuple[int, int] | None:
    if i >= len(words):
        return None
    tok = words[i]
    if tok.isdigit() and len(tok) <= 2:
        return (int(tok), i + 1) if 1 <= int(tok) <= max_val else None
    if allow_primero and tok == "primero":
        return 1, i + 1
    val = _ES_NUMS.get(tok)
    if val is None:
        return None
    if (
        val in (30, 40, 50)
        and i + 2 < len(words)
        and words[i + 1] == "y"
        and 1 <= (unit := _ES_NUMS.get(words[i + 2], 0)) <= 9
        and val + unit <= max_val
    ):
        return val + unit, i + 3
    return (val, i + 1) if val <= max_val else None


def _parse_en_min(words: list[str], i: int) -> tuple[int, int] | None:
    if i >= len(words):
        return None
    tok = words[i]
    if tok == "oh" and i + 1 < len(words) and words[i + 1] in _EN_UNITS:
        return _EN_UNITS[words[i + 1]], i + 2
    if tok in _EN_TENS:
        if i + 1 < len(words) and words[i + 1] in _EN_UNITS:
            return _EN_TENS[tok] + _EN_UNITS[words[i + 1]], i + 2
        return _EN_TENS[tok], i + 1
    return (_EN_TEENS[tok], i + 1) if tok in _EN_TEENS else None


def _parse_digit_ord(tok: str) -> int | None:
    m = _RE_DIG_ORD.match(tok)
    if not m:
        return None
    val, suf = int(m.group(1)), m.group(2)
    by_suf = {"st": (1, 21, 31), "nd": (2, 22), "rd": (3, 23)}
    if suf in by_suf:
        return val if val in by_suf[suf] else None
    return val if (4 <= val <= 20 or 24 <= val <= 30) else None


def _parse_en_ord(words: list[str], i: int) -> tuple[int, int, bool] | None:
    if i >= len(words):
        return None
    tok = words[i]
    if (d := _parse_digit_ord(tok)) is not None:
        return d, i + 1, True
    if tok in _EN_ORDINALS:
        return _EN_ORDINALS[tok], i + 1, False
    if tok == "twenty" and i + 1 < len(words) and 1 <= _EN_ORDINALS.get(words[i + 1], 0) <= 9:
        return 20 + _EN_ORDINALS[words[i + 1]], i + 2, False
    if tok == "thirty" and i + 1 < len(words) and words[i + 1] == "first":
        return 31, i + 2, False
    return None


def _parse_en_day(words: list[str], i: int) -> tuple[int, int] | None:
    if (ord_res := _parse_en_ord(words, i)) is not None:
        return ord_res[0], ord_res[1]
    if i < len(words) and words[i].isdigit() and len(words[i]) <= 2 and 1 <= int(words[i]) <= 31:
        return int(words[i]), i + 1
    return None


def _parse_en_hour(tok: str, *, allow_24: bool) -> int | None:
    if tok in _EN_HOURS:
        return _EN_HOURS[tok]
    if tok.isdigit() and len(tok) <= 2:
        val = int(tok)
        return val if (allow_24 and 0 <= val <= 23) or (1 <= val <= 12) else None
    return None


def _match_es_time(words: list[str], i: int) -> tuple[int, TimeMention] | None:
    n, j, pfx = len(words), i, ""
    if tuple(words[j : j + 2]) in (("a", "la"), ("a", "las")):
        pfx, j = f"a {words[j + 1]}", j + 2
    elif words[j] in ("la", "las"):
        pfx, j = words[j], j + 1
    if j >= n:
        return None
    tok = words[j]
    raw_h = _ES_HOURS.get(tok)
    if raw_h is None and tok.isdigit() and len(tok) <= 2:
        val = int(tok)
        if (pfx and 0 <= val <= 23) or (not pfx and 1 <= val <= 12):
            raw_h = val
    if raw_h is None or (pfx in ("a la", "la") and raw_h != 1):
        return None
    j += 1

    has_mod, is_minus, minute = False, False, 0
    if (fixed := _ES_FIXED_MIN.get(tuple(words[j : j + 2]))) is not None:
        has_mod, minute, is_minus, j = True, fixed[0], fixed[1], j + 2
    elif (
        j + 1 < n
        and words[j] in ("y", "menos")
        and (parsed := _parse_es_num(words, j + 1, max_val=59)) is not None
        and not (words[j] == "y" and not pfx and _next_in(words, parsed[1], _UNIT_FOLLOWERS))
    ):
        has_mod, is_minus, minute, j = True, (words[j] == "menos"), parsed[0], parsed[1]

    if not pfx and not has_mod:
        return None
    mer, j = _consume_pod(words, j)
    if (
        not has_mod
        and mer is None
        and _next_in(words, j, _UNIT_FOLLOWERS)
        and (pfx in ("la", "las") or words[j] not in ("horas", "hora"))
    ):
        return None
    hour, fmin, t12 = _resolve_time(raw_h, minute, is_minus=is_minus, meridiem=mer)
    return j, TimeMention(hour, fmin, t12, " ".join(words[i:j]))


def _match_en_time(words: list[str], i: int) -> tuple[int, TimeMention] | None:
    n, has_at = len(words), words[i] == "at"
    j = i + (1 if has_at else 0)
    if j >= n:
        return None

    # half past <h> / [a] quarter past|to <h>
    q = j + (1 if words[j] == "a" and j + 1 < n else 0)
    rel = (
        (30, False, j + 2)
        if tuple(words[j : j + 2]) == ("half", "past")
        else (
            (15, words[q + 1] == "to", q + 2)
            if q + 2 < n and words[q] == "quarter" and words[q + 1] in ("past", "to")
            else None
        )
    )
    if (
        rel is not None
        and rel[2] < n
        and (h := _parse_en_hour(words[rel[2]], allow_24=False)) is not None
    ):
        end = rel[2] + 1
        ap = words[end] if end < n and words[end] in ("am", "pm") else None
        pod, end = _consume_pod(words, end + (1 if ap else 0))
        hour, fmin, t12 = _resolve_time(h, rel[0], is_minus=rel[1], meridiem=ap or pod)
        return end, TimeMention(hour, fmin, t12, " ".join(words[i:end]))

    raw_h = _parse_en_hour(words[j], allow_24=has_at)
    if raw_h is None:
        return None
    j += 1
    has_mod, minute = False, 0
    if j < n and words[j] == "o'clock":
        has_mod, j = True, j + 1
    elif (
        raw_h <= 12
        and (has_at or words[j - 1] in _EN_HOURS)
        and (mr := _parse_en_min(words, j)) is not None
        and not _next_in(words, mr[1], _UNIT_FOLLOWERS)
    ):
        has_mod, minute, j = True, mr[0], mr[1]

    ap = words[j] if j < n and words[j] in ("am", "pm") else None
    j += 1 if ap else 0
    if not has_at and not has_mod and ap is None:
        return None
    pod, j = _consume_pod(words, j)
    mer = ap or pod
    if has_at and not has_mod and mer is None and _next_in(words, j, _ORDINAL_NON_DATE):
        return None
    hour, fmin, t12 = _resolve_time(raw_h, minute, meridiem=mer)
    return j, TimeMention(hour, fmin, t12, " ".join(words[i:j]))


def _consume_month(
    words: list[str], i: int, preps: tuple[str, ...], *, bare: bool = False
) -> tuple[int | None, int]:
    if i + 1 < len(words) and words[i] in preps and words[i + 1] in _MONTHS:
        return _MONTHS[words[i + 1]], i + 2
    if bare and i < len(words) and words[i] in _MONTHS:
        return _MONTHS[words[i]], i + 1
    return None, i


def _match_date(words: list[str], i: int) -> tuple[int, DateMention] | None:
    n, tok = len(words), words[i]

    # D1: [el|del] <weekday> [<month> [the] <day> | [el|del|the] [dia] <day> [[de|of] <month>]]
    wd_i = i + 1 if tok in ("el", "del") and i + 1 < n and words[i + 1] in _WEEKDAYS else i
    if words[wd_i] in _WEEKDAYS:
        wd, j = _WEEKDAYS[words[wd_i]], wd_i + 1
        if j < n and words[j] in _MONTHS:
            k = j + (2 if j + 1 < n and words[j + 1] == "the" else 1)
            if (dr := _parse_en_day(words, k)) is not None:
                return dr[1], DateMention(wd, dr[0], _MONTHS[words[j]], " ".join(words[i : dr[1]]))
        k = j + (1 if j < n and words[j] in ("el", "del", "the") else 0)
        k += 1 if k < n and words[k] == "dia" else 0
        dr = _parse_en_day(words, k) or _parse_es_num(words, k, max_val=31, allow_primero=True)
        if dr is not None:
            day, end = dr
            month, end = _consume_month(words, end, ("de", "of"), bare=True)
            if month is not None or not _next_in(words, end, _ORDINAL_NON_DATE):
                return end, DateMention(wd, day, month, " ".join(words[i:end]))
        return j, DateMention(wd, None, None, " ".join(words[i:j]))

    # D2: <month> [[the] <day>]
    if tok in _MONTHS:
        k = i + (2 if i + 1 < n and words[i + 1] == "the" else 1)
        if (dr := _parse_en_day(words, k)) is not None and not _next_in(
            words, dr[1], _UNIT_FOLLOWERS
        ):
            return dr[1], DateMention(None, dr[0], _MONTHS[tok], " ".join(words[i : dr[1]]))
        if tok == "may" and _next_in(words, i + 1, _MAY_MODAL):
            return None
        return i + 1, DateMention(None, None, _MONTHS[tok], tok)

    # D3 & D5: [el|del] [dia] <es_day> [de <month>]
    has_es_pfx = tok in ("el", "del", "dia")
    k = i + (1 if tok in ("el", "del") else 0)
    k += 1 if k < n and words[k] == "dia" else 0
    if (es_d := _parse_es_num(words, k, max_val=31, allow_primero=True)) is not None:
        day, after = es_d
        month, end = _consume_month(words, after, ("de",))
        if month is not None:
            return end, DateMention(None, day, month, " ".join(words[i:end]))
        if has_es_pfx and not _next_in(words, after, _UNIT_FOLLOWERS):
            return after, DateMention(None, day, None, " ".join(words[i:after]))

    # D4: [the] <en_day> [of] <month>
    if (en_d := _parse_en_day(words, i + (1 if tok == "the" else 0))) is not None:
        day, after = en_d
        month, end = _consume_month(words, after, ("of",), bare=True)
        if month is not None:
            return end, DateMention(None, day, month, " ".join(words[i:end]))

    # D6: "the <en_ordinal>" or bare digit ordinal ("10th", "1st", "22nd")
    if tok == "the" and (ord_r := _parse_en_ord(words, i + 1)) is not None:
        if ord_r[2] or not _next_in(words, ord_r[1], _ORDINAL_NON_DATE):
            return ord_r[1], DateMention(None, ord_r[0], None, " ".join(words[i : ord_r[1]]))
    elif (d := _parse_digit_ord(tok)) is not None and not _next_in(words, i + 1, _ORDINAL_NON_DATE):
        return i + 1, DateMention(None, d, None, tok)
    return None


# Match only a labelled birth date. Keep adjacent appointment dates, even
# within the same sentence, and keep the original text as audit evidence.
_BIRTH_LABEL = re.compile(
    r"\b(?:fecha de nacimiento|nacid[oa]|nacio|date of birth|born|dob)"
    r"(?: (?:es|el|on|is|was|the))*$"
)


def find_mentions(text: str, *, skip_birth_dates: bool = False) -> list[TimeMention | DateMention]:
    """Find all date and time mentions in Spanish or English, in left-to-right order."""
    if not text or not text.strip():
        return []
    raw = _strip_accents(text)
    raw_times, masked = _extract_raw_times(raw)
    collected: list[tuple[int, int, TimeMention | DateMention]] = list(raw_times)

    for c_start, chunk in _unmasked_chunks(raw, masked):
        words = normalise_words(_RE_AM_PM_DOT.sub(r"\1m", chunk))
        consumed: set[int] = set()
        i = 0
        while i < len(words):
            if (m := _match_es_time(words, i) or _match_en_time(words, i)) is not None:
                collected.append((c_start, i, m[1]))
                consumed.update(range(i, m[0]))
                i = m[0]
            else:
                i += 1
        i = 0
        while i < len(words):
            if i in consumed:
                i += 1
                continue
            start = i
            while i < len(words) and i not in consumed:
                i += 1
            sub, j = words[start:i], 0
            while j < len(sub):
                if (dm := _match_date(sub, j)) is not None:
                    if not skip_birth_dates or not _BIRTH_LABEL.search(" ".join(sub[:j])):
                        collected.append((c_start, start + j, dm[1]))
                    j = dm[0]
                else:
                    j += 1

    collected.sort(key=lambda item: (item[0], item[1]))
    return [mention for _, _, mention in collected]


def _to_madrid(moment: datetime) -> datetime:
    if moment.tzinfo is None or moment.utcoffset() is None:
        raise ValueError("datetime must be timezone-aware")
    return moment.astimezone(MADRID)


def _mention_agrees(mention: TimeMention | DateMention, moment: datetime) -> bool:
    if isinstance(mention, TimeMention):
        if mention.minute != moment.minute:
            return False
        return (
            mention.hour % 12 == moment.hour % 12
            if mention.twelve_hour
            else mention.hour == moment.hour
        )
    local_date = moment.date()
    return (
        (mention.weekday is None or mention.weekday == local_date.weekday())
        and (mention.day is None or mention.day == local_date.day)
        and (mention.month is None or mention.month == local_date.month)
    )


def check_readback(
    expected: datetime,
    agent_texts: list[str],
    also_allowed: tuple[datetime, ...] = (),
) -> ReadbackVerdict | None:
    """Compare date/time mentions across agent_texts against expected (and also_allowed)."""
    expected_local = _to_madrid(expected)
    allowed = (expected_local, *(_to_madrid(dt) for dt in also_allowed))

    cleaned = [t.strip() for t in agent_texts if t.strip()]
    if not cleaned:
        return ReadbackVerdict(kind="missing", heard="")

    def ordered(idx: int) -> str:
        return " / ".join([cleaned[idx], *(o for j, o in enumerate(cleaned) if j != idx)])

    matched_expected = False
    matched_expected_time = False
    only_other_time: int | None = None  # a time that agrees only with an also-allowed moment
    for idx, text in enumerate(cleaned):
        for mention in find_mentions(text, skip_birth_dates=True):
            if not any(_mention_agrees(mention, moment) for moment in allowed):
                return ReadbackVerdict(kind="wrong", heard=ordered(idx))
            if _mention_agrees(mention, expected_local):
                matched_expected = True
                if isinstance(mention, TimeMention):
                    matched_expected_time = True
            elif isinstance(mention, TimeMention) and only_other_time is None:
                only_other_time = idx

    # An end time or the old time of a move is fine next to the right start time. Said with
    # the change's date but without its start time, it is the likeliest slip (the next slot
    # on the grid), so it counts as wrong. Without the change's date it stays "missing".
    if only_other_time is not None and matched_expected and not matched_expected_time:
        return ReadbackVerdict(kind="wrong", heard=ordered(only_other_time))
    if not matched_expected:
        return ReadbackVerdict(kind="missing", heard=" / ".join(cleaned))
    return None
