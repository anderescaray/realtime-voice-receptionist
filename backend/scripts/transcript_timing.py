"""Run python -m scripts.transcript_timing to summarise late finals per voice."""

import json
from collections import defaultdict
from collections.abc import Iterable

from app import config
from app.latency_report import pct


def report(delays: Iterable[float | None]) -> dict:
    values = list(delays)
    matched = [v for v in values if v is not None]
    late = [v for v in matched if v > 0]
    return dict(
        total=len(values),
        unmatched=len(values) - len(matched),
        late=len(late),
        late_pct=100 * len(late) / len(matched) if matched else None,
        p50_secs=pct(late, 50),
        p90_secs=pct(late, 90),
        max_secs=max(late, default=None),
    )


def read_calls(directory):
    layers = defaultdict(list)
    for path in directory.glob("*.jsonl"):
        voice = "unknown"
        with path.open(encoding="utf-8") as events:
            for line in events:
                if not line.strip():
                    continue
                event = json.loads(line)
                if event["kind"] in ("voice_config", "call_started"):
                    voice = event.get("voice", voice)
                elif event["kind"] == "ask_clinic_timing":
                    layers[voice].append(event["delay_secs"])
    return {voice: report(delays) for voice, delays in layers.items()}


if __name__ == "__main__":
    print(json.dumps(read_calls(config.CALLS_DIR), indent=2))
