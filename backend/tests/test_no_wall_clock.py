"""Enforce contracts §1.4 and §2: no wall-clock reads outside `CallSession.start()`."""

from __future__ import annotations

import ast
from pathlib import Path

BACKEND = Path(__file__).resolve().parent.parent
ENGINE_DIR = BACKEND / "engine"
APP_FILES = (
    BACKEND / "app" / "session.py",
    BACKEND / "app" / "tools.py",
    BACKEND / "app" / "prompt.py",
    BACKEND / "app" / "clinic.py",
)

FORBIDDEN_CALLS: tuple[str, ...] = (
    "datetime.now(",
    "datetime.utcnow(",
    "date.today(",
    "time.time(",
)
WALL_CLOCK_MARKER = "# wall-clock: call start"
ALLOWED_QUALNAME = "CallSession.start"


def _enclosing_qualname(tree: ast.AST, lineno: int) -> str | None:
    """Return the innermost enclosing function qualname (e.g. `CallSession.start`) for `lineno`."""
    best: tuple[int, str] | None = None

    def visit(node: ast.AST, prefix: str) -> None:
        nonlocal best
        if isinstance(node, ast.ClassDef):
            cls_prefix = f"{prefix}.{node.name}" if prefix else node.name
            for child in node.body:
                visit(child, cls_prefix)
            return
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            start = node.lineno
            end = node.end_lineno or node.lineno
            if start <= lineno <= end:
                qual = f"{prefix}.{node.name}" if prefix else node.name
                span = end - start
                if best is None or span < best[0]:
                    best = (span, qual)
                for child in node.body:
                    visit(child, qual)
            return
        for child in ast.iter_child_nodes(node):
            visit(child, prefix)

    visit(tree, "")
    return best[1] if best is not None else None


def scan_source(
    source: str,
    *,
    filename: str,
    allow_start_marker: bool = False,
) -> tuple[list[str], int]:
    """Scan Python source text for forbidden wall-clock reads and marker misuse.

    Returns `(violations, marker_count)`.
    """
    tree = ast.parse(source, filename=filename)
    violations: list[str] = []
    marker_count = 0

    for lineno, line in enumerate(source.splitlines(), start=1):
        has_marker = WALL_CLOCK_MARKER in line
        matched_tokens = [tok for tok in FORBIDDEN_CALLS if tok in line]
        enclosing = _enclosing_qualname(tree, lineno) if (has_marker or matched_tokens) else None

        if has_marker:
            marker_count += 1
            if not allow_start_marker:
                violations.append(f"{filename}:{lineno}: wall-clock marker not allowed here")
            elif enclosing != ALLOWED_QUALNAME:
                violations.append(
                    f"{filename}:{lineno}: wall-clock marker outside {ALLOWED_QUALNAME} "
                    f"(found in {enclosing!r})"
                )
            elif not line.rstrip().endswith(WALL_CLOCK_MARKER):
                violations.append(
                    f"{filename}:{lineno}: line with marker must end with {WALL_CLOCK_MARKER!r}"
                )

        if matched_tokens:
            allowed_line = (
                allow_start_marker
                and has_marker
                and line.rstrip().endswith(WALL_CLOCK_MARKER)
                and enclosing == ALLOWED_QUALNAME
                and len(matched_tokens) == 1
                and line.count(matched_tokens[0]) == 1
            )
            if not allowed_line:
                violations.append(
                    f"{filename}:{lineno}: forbidden wall-clock call {matched_tokens} "
                    f"in {enclosing!r}"
                )

    if marker_count > 1:
        violations.append(f"{filename}: wall-clock marker appears {marker_count} times (max 1)")

    return violations, marker_count


def files_to_scan() -> list[Path]:
    """All existing `.py` files bound by contracts §1.4."""
    engine_files = sorted(ENGINE_DIR.rglob("*.py"))
    app_files = [path for path in APP_FILES if path.exists()]
    return [*engine_files, *app_files]


def test_project_has_single_marked_wall_clock_in_call_session_start() -> None:
    session_path = (BACKEND / "app" / "session.py").resolve()
    all_violations: list[str] = []
    total_markers = 0

    scanned = files_to_scan()
    assert session_path in {p.resolve() for p in scanned}

    for path in scanned:
        is_session = path.resolve() == session_path
        rel = str(path.relative_to(BACKEND))
        violations, markers = scan_source(
            path.read_text(encoding="utf-8"),
            filename=rel,
            allow_start_marker=is_session,
        )
        all_violations.extend(violations)
        total_markers += markers

    assert not all_violations, "\n".join(all_violations)
    assert total_markers == 1, f"expected exactly 1 wall-clock marker, found {total_markers}"


def test_scanner_catches_forbidden_calls_and_marker_misuse() -> None:
    for call in ("datetime.now()", "datetime.utcnow()", "date.today()", "time.time()"):
        sample = f"def f():\n    return {call}\n"
        violations, _ = scan_source(sample, filename="sample.py", allow_start_marker=False)
        assert violations, f"scanner failed to catch {call}"

    # Marker outside CallSession.start() is rejected even in session.py.
    wrong_method = (
        "class CallSession:\n"
        "    def finish(self):\n"
        "        return datetime.now()  # wall-clock: call start\n"
    )
    violations, _ = scan_source(wrong_method, filename="app/session.py", allow_start_marker=True)
    assert violations

    # Marker in another file is rejected even inside a class named CallSession.
    wrong_file = (
        "class CallSession:\n"
        "    def start(self):\n"
        "        return datetime.now()  # wall-clock: call start\n"
    )
    violations, _ = scan_source(wrong_file, filename="engine/store.py", allow_start_marker=False)
    assert violations

    # Duplicate marker inside CallSession.start() is rejected.
    duplicate_marker = (
        "class CallSession:\n"
        "    @classmethod\n"
        "    def start(cls):\n"
        "        a = datetime.now()  # wall-clock: call start\n"
        "        b = datetime.now()  # wall-clock: call start\n"
        "        return a, b\n"
    )
    violations, markers = scan_source(
        duplicate_marker, filename="app/session.py", allow_start_marker=True
    )
    assert markers == 2
    assert violations

    # One marked line inside CallSession.start() plus monotonic timing clock is accepted.
    valid = (
        "import time\n"
        "class CallSession:\n"
        "    @classmethod\n"
        "    def start(cls):\n"
        "        t0 = time.monotonic()\n"
        "        now = datetime.now()  # wall-clock: call start\n"
        "        return t0, now\n"
    )
    violations, markers = scan_source(valid, filename="app/session.py", allow_start_marker=True)
    assert violations == []
    assert markers == 1
