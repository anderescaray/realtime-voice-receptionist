"""Classify caller transcripts using call-relative times (contracts §7.7)."""

from app import config
from app.negatives import normalise_words


def is_echo(
    text: str,
    start: float | None,
    now: float,
    audio: list[tuple[float, float | None]],
    agent: list[tuple[float, str]],
) -> bool:
    if start is None or not any(
        begin <= start and (end is None or start < end + config.ECHO_TAIL_SECS)
        for begin, end in audio
    ):
        return False

    words = normalise_words(text)
    if len(words) < 3:
        return False
    recent = " ".join(chunk for t, chunk in agent if 0 <= now - t <= config.ECHO_WINDOW_SECS)
    # Longest common subsequence. A missing or repeated word can occur anywhere.
    lengths = [0] * (len(words) + 1)
    for token in normalise_words(recent):
        previous = lengths.copy()
        for i, word in enumerate(words, 1):
            lengths[i] = previous[i - 1] + 1 if word == token else max(previous[i], lengths[i - 1])
    return lengths[-1] / len(words) >= config.ECHO_MATCH_RATIO
