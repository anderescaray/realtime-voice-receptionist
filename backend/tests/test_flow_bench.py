import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import numpy as np
import pytest

from evals.budget import BudgetExceeded, Meter
from scripts.call_costs import report
from scripts.flow_bench import gaps, next_line


def test_progress_does_not_hide_second_silence():
    chunks = [(t, np.array([500])) for t in (2, 2.2, 2.5, 6, 6.1)]
    assert gaps(chunks, 1, 7, 1) == (1, 5, 3.5)
    assert gaps([], 1, 9, 0) == (None, None, 8)
    assert gaps(chunks[:2], 1, 9, 1) == (1, None, 6.8)


def test_script_requires_correction_and_time_change():
    said = ["book", "clear", "day", "patient", "dob", "phone"]
    for expected in ["correct", "later", "yes"]:
        assert next_line("book", said, "", True, False) == expected
        said.append(expected)
    assert next_line("book", said, "", None, True) == "bye"


def test_brain_usage_counts_towards_voice_limit(tmp_path):
    path = tmp_path / "call.jsonl"
    path.write_text(
        json.dumps(
            dict(
                kind="usage",
                service="brain",
                model="claude-haiku-5-5",
                input_tokens=100,
                output_tokens=20,
                cache_read_tokens=1000,
            )
        )
    )
    assert report(path).usd == pytest.approx(0.00003)


async def test_eval_budget_accounts_for_cached_usage_and_denies_overspend():
    raw = AsyncMock()
    raw.messages.create.return_value.usage = SimpleNamespace(
        input_tokens=100,
        output_tokens=20,
        cache_read_input_tokens=1000,
        cache_creation_input_tokens=0,
    )
    meter = Meter(raw, 0.02)
    await meter.create(model="claude-haiku-5-5", max_tokens=10)
    assert meter.spent == pytest.approx(0.00003)
    with pytest.raises(BudgetExceeded):
        await meter.create(model="claude-sonnet-5-5", max_tokens=2048)
    raw.messages.create.assert_awaited_once()
