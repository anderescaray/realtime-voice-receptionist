import json
import math
import re
from pathlib import Path
from typing import Any

CALL_ID_RE = re.compile(r"^[0-9a-f]{12}$")


def _reject_constant(name: str) -> Any:
    raise ValueError(f"non-finite number {name}")


def _finite_float(text: str) -> float:
    number = float(text)
    if not math.isfinite(number):
        raise ValueError(f"non-finite number {text}")
    return number


def _loads(text: str) -> Any:
    """json.loads that refuses NaN, Infinity and overflowing floats such as 1e999."""
    return json.loads(text, parse_constant=_reject_constant, parse_float=_finite_float)


def parse_jsonl(path: Path) -> tuple[list[dict[str, Any]], int]:
    """Valid events in file order, and how many lines were skipped.

    A call still being written may end with a half line; it is skipped like any
    other line that is not a JSON object with a numeric `t` and a string `kind`.
    Raises OSError when the file cannot be read (for example, it was just purged).
    """
    events: list[dict[str, Any]] = []
    bad_lines = 0
    # Read in one call, so a file removed meanwhile raises instead of looking empty.
    for line in path.read_text(encoding="utf-8", errors="replace").split("\n"):
        if not line.strip():
            continue
        try:
            obj = _loads(line)
        except ValueError:
            bad_lines += 1
            continue
        if (
            not isinstance(obj, dict)
            or not isinstance(obj.get("t"), (int, float))
            or not isinstance(obj.get("kind"), str)
        ):
            bad_lines += 1
            continue
        events.append(obj)
    return events, bad_lines
