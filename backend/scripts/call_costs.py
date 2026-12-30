"""Cost and latency per call, from the call logs (data/calls/*.jsonl, data/evals/run-*/*.jsonl).

    uv run python -m scripts.call_costs                       # every call in data/calls/
    uv run python -m scripts.call_costs data/calls/abc.jsonl  # one or more files
    uv run python -m scripts.call_costs data/evals/run-xxx/   # a directory of call logs
    uv run python -m scripts.call_costs --json data/calls/    # machine-readable summary

Usage is logged during the call; prices live here, dated, so an old call can be
re-priced when a provider changes its rates. Reports dollars per call and per minute
for the agent and, when eval caller usage is present, for the eval caller, along with
the assumed price table (contracts §13, OP-03).
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app import config
from app.latency_report import OVERLAP_SECS, LatencySummary, pct, summarise

PRICES_AS_OF = "2026-11-07"

# Speech-to-text, US$ per minute of streamed audio (Deepgram pay-as-you-go, streaming).
# The whole call is streamed, so a call is billed for its full length.
STT_PER_MIN = {
    "flux-general-en": 0.0077,
    "flux-general-multi": 0.0078,
    "nova-3": 0.0077,  # one language
    "nova-3:multi": 0.0092,  # code-switching
}

# Language models, US$ per million tokens: input, output, cache read, cache write.
# Haiku 5.5 cache rates are assumed at the usual 0.1x / 1.25x of input.
LLM_PER_MTOK = {
    "claude-haiku-5-5": (0.10, 0.50, 0.01, 0.125),
    "claude-sonnet-5-5": (2.00, 10.00, 0.10, 2.50),
}

# Speech-to-speech models, US$ per million tokens by modality (Gemini API paid tier):
# text in, audio in, text out, audio out. The free tier bills nothing; the report
# prices free-tier calls at these rates anyway, as what they would cost in production.
# Gemini reports input tokens gross of its cache, so cached tokens are not added again.
S2S_PER_MTOK = {
    "gemini-3.8-live": (0.75, 3.00, 4.50, 12.00),
}

# Speech-to-speech models billed per minute of live audio (prices as of 2026-12-02).
# Usage reports are cumulative for the session, so only the largest value per model
# counts, and never less than the call's length (see report()).
S2S_PER_MIN_AS_OF = "2026-12-02"
S2S_PER_MIN = {
    "gpt-live-1": 0.05,
}

# Synthesised characters, US$ per million. Kokoro runs on our own machine: no per-call
# charge. ElevenLabs Flash/Turbo: API list price per 1K characters, 2026-12-25 ($0.04).
# On a subscription the plan's monthly credits cover it until they run out, so this is
# what a call costs once the plan is used up, or on a pay-as-you-go API account.
TTS_PER_MCHAR_AS_OF = "2026-12-25"
TTS_PER_MCHAR = {
    "kokoro-local": 0.0,
    "elevenlabs-eleven_flash_v2_5": 40.0,
}


# Server stages, in pipeline order, as the latency breakdown names them.
STAGES = [
    ("endpointing_wait", "silence wait (VAD)"),
    ("transcription", "final transcript"),
    ("turn_detection", "turn decision"),
    ("llm_inference", "Claude to first text"),
    ("sentence_aggregation", "first sentence complete"),
    ("speech_synthesis", "TTS first audio"),
    ("output_transport", "output transport"),
    ("pipeline", "pipeline hops"),
]


@dataclass
class Turn:
    """One answered turn: what the caller heard, and the server's stages for it."""

    heard: float
    stages: dict[str, float]  # empty when the server's breakdown for the turn was unusable

    @property
    def outside_server(self) -> float | None:
        """Time the server's timeline does not see: audio in, silence detection, audio out."""
        return self.heard - sum(self.stages.values()) if self.stages else None


@dataclass
class CallReport:
    call_id: str
    voice: str = "?"
    channel: str = ""
    stt: str = ""
    s2s: str = ""
    tts: str = ""
    secs: float = 0.0
    finished: bool = False
    stt_usd: float = 0.0
    llm_usd: float = 0.0
    tts_usd: float = 0.0
    s2s_usd: float = 0.0
    eval_caller_usd: float = 0.0
    audio_in_tokens: int = 0
    audio_out_tokens: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    eval_caller_input_tokens: int = 0
    eval_caller_output_tokens: int = 0
    eval_caller_models: set[str] = field(default_factory=set)
    tts_chars: int = 0
    unpriced: set[str] = field(default_factory=set)
    eval_unpriced: set[str] = field(default_factory=set)
    greeting: float | None = None
    latencies: list[float] = field(default_factory=list)  # server: caller silent -> audio out
    heard_turns: list[float | None] = field(default_factory=list)
    turns: list[Turn] = field(default_factory=list)
    audio_metrics: dict[str, Any] | None = None

    @property
    def heard_summary(self) -> LatencySummary:
        return summarise(self.heard_turns)

    @property
    def usd(self) -> float:
        """Agent cost in USD (STT + LLM/brain + TTS + S2S)."""
        return self.stt_usd + self.llm_usd + self.tts_usd + self.s2s_usd

    @property
    def agent_usd(self) -> float:
        return self.usd

    @property
    def total_usd(self) -> float:
        """Combined agent + eval caller cost in USD."""
        return self.usd + self.eval_caller_usd

    @property
    def usd_per_min(self) -> float:
        return self.usd / (self.secs / 60) if self.secs > 0 else 0.0

    @property
    def has_eval_caller(self) -> bool:
        return bool(self.eval_caller_models or self.eval_unpriced or self.eval_caller_usd > 0)

    @property
    def label(self) -> str:
        model = self.stt or self.s2s
        if self.channel == "eval" and not model and self.voice in ("none", "?"):
            return "eval"
        label = f"{self.voice}:{model}" if model else self.voice
        if self.voice == "cascade":
            # Calls logged before B2 have no `tts`: they all spoke with Kokoro.
            label += f"+{(self.tts or 'kokoro').split(':')[0]}"
        if self.channel == "eval" and not label.startswith("eval"):
            label = f"eval:{label}"
        return label


def stt_rate(model: str, language: str) -> float | None:
    key = f"{model}:multi" if model.startswith("nova") and language == "multi" else model
    return STT_PER_MIN.get(key)


def _llm_event_usd(e: dict, unpriced: set[str]) -> float:
    price = LLM_PER_MTOK.get(e["model"])
    if price is None:
        unpriced.add(e["model"])
        return 0.0
    return (
        e["input_tokens"] * price[0]
        + e["output_tokens"] * price[1]
        + e.get("cache_read_tokens", 0) * price[2]
        + e.get("cache_write_tokens", 0) * price[3]
    ) / 1e6


def s2s_usd(e: dict, r: CallReport) -> float:
    """Price one speech-to-speech usage event by modality; flags unknown models."""
    audio_in = e.get("input_audio_tokens") or 0
    audio_out = e.get("output_audio_tokens") or 0
    r.input_tokens += e["input_tokens"]
    r.output_tokens += e["output_tokens"]
    r.audio_in_tokens += audio_in
    r.audio_out_tokens += audio_out
    price = S2S_PER_MTOK.get(e["model"])
    if price is None:
        r.unpriced.add(e["model"])
        return 0.0
    text_in = max(e["input_tokens"] - audio_in, 0)
    text_out = max(e["output_tokens"] - audio_out, 0)
    return (
        text_in * price[0] + audio_in * price[1] + text_out * price[2] + audio_out * price[3]
    ) / 1e6


def usable(breakdown: dict) -> bool:
    """A turn breakdown that runs from the caller's silence through Claude to audio."""
    keys = {s["key"] for s in breakdown["stages"]}
    return breakdown["measured_from"] == "user_silence" and "llm_inference" in keys


def report(path: Path) -> CallReport:
    r = CallReport(call_id=path.stem)
    stt_language = "multi"
    last_breakdown: dict | None = None
    live_secs: dict[str, float] = {}
    has_explicit_stt = False
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        e = json.loads(line)
        kind = e["kind"]
        if kind == "call_started":
            r.channel = e.get("channel", "") or ""
            if r.voice == "?" and e.get("voice"):
                r.voice = e["voice"]
        elif kind == "voice_config":
            r.voice = e.get("voice", "?")
            r.stt = e.get("stt", "")
            r.s2s = e.get("s2s", "")
            r.tts = e.get("tts", "")
            stt_language = e.get("stt_language", stt_language)
        elif kind == "call_ended":
            r.secs = float(e["duration_secs"])
            r.finished = True
        elif kind == "greeting_latency":
            r.greeting = float(e["secs"])
        elif kind == "audio_metrics":
            r.audio_metrics = {k: v for k, v in e.items() if k not in ("t", "kind")}
            if r.greeting is None and r.audio_metrics.get("greeting_secs") is not None:
                r.greeting = float(r.audio_metrics["greeting_secs"])
        elif kind == "latency":
            r.latencies.append(float(e["secs"]))
        elif kind == "latency_breakdown" and e.get("measured_from") == "user_silence":
            last_breakdown = e
        elif kind == "heard_latency":
            secs = float(e["secs"])
            answered = not e.get("overlapped") and secs >= OVERLAP_SECS
            # A turn flagged as overlapped counts as one, whatever its secs.
            r.heard_turns.append(secs if answered else min(secs, 0.0))
            if answered:
                stages: dict[str, float] = {}
                if last_breakdown and usable(last_breakdown) and e["t"] - last_breakdown["t"] < 3:
                    for stage in last_breakdown["stages"]:
                        stages[stage["key"]] = stages.get(stage["key"], 0) + stage["secs"]
                r.turns.append(Turn(heard=secs, stages=stages))
                last_breakdown = None
            else:
                last_breakdown = None
        elif kind == "heard_unanswered":
            r.heard_turns.append(None)
        elif kind == "usage" and e.get("service") in ("brain", "llm"):
            r.input_tokens += e["input_tokens"]
            r.output_tokens += e["output_tokens"]
            r.llm_usd += _llm_event_usd(e, r.unpriced)
        elif kind == "usage" and e.get("service") == "eval_caller":
            r.eval_caller_input_tokens += e["input_tokens"]
            r.eval_caller_output_tokens += e["output_tokens"]
            r.eval_caller_models.add(e["model"])
            r.eval_caller_usd += _llm_event_usd(e, r.eval_unpriced)
        elif kind == "usage" and e.get("service") == "stt":
            has_explicit_stt = True
            model = e["model"]
            lang = e.get("language", stt_language)
            dur_secs = (
                float(e["seconds"])
                if "seconds" in e and e["seconds"] is not None
                else float(e.get("minutes", 0.0)) * 60.0
            )
            rate = stt_rate(model, lang)
            if rate is None:
                r.unpriced.add(model)
            else:
                r.stt_usd += rate * dur_secs / 60.0
        elif kind == "usage" and e.get("service") == "s2s":
            if "live_seconds" in e:
                reported = e["live_seconds"]
                if reported is not None:
                    model = e["model"]
                    live_secs[model] = max(live_secs.get(model, 0.0), float(reported))
            else:
                r.s2s_usd += s2s_usd(e, r)
        elif kind == "usage" and e.get("service") == "tts":
            r.tts_chars += e["characters"]
            price = TTS_PER_MCHAR.get(e["model"])
            if price is None:
                r.unpriced.add(e["model"])
            else:
                r.tts_usd += e["characters"] * price / 1e6
    # The live session lasts as long as the call, and its last cumulative report can be
    # lost when the caller hangs up, so the call's own length is the floor.
    if r.s2s in S2S_PER_MIN:
        live_secs[r.s2s] = max(live_secs.get(r.s2s, 0.0), r.secs)
    for model, model_secs in live_secs.items():
        rate = S2S_PER_MIN.get(model)
        if rate is None:
            r.unpriced.add(model)
        else:
            r.s2s_usd += rate * model_secs / 60
    if r.stt and not has_explicit_stt:
        rate = stt_rate(r.stt, stt_language)
        if rate is None:
            r.unpriced.add(r.stt)
        else:
            r.stt_usd = rate * r.secs / 60
    return r


def ms(value: float | None) -> str:
    return "-" if value is None else f"{value * 1000:.0f}"


def _overlap_rate_cell(rs: list[CallReport]) -> str:
    summaries = [r.heard_summary for r in rs]
    if not any(s.overlapped or s.answered for s in summaries):
        return "-"
    overlapped = sum(s.overlapped for s in summaries)
    denom = sum(s.overlapped + len(s.answered) for s in summaries)
    return f"{round(100 * overlapped / max(denom, 1))}%"


def assumed_prices_lines() -> list[str]:
    """Human-readable summary of all prices assumed by this script (contracts §13, OP-03)."""
    lines = [
        f"Assumed prices (paid-tier rates; free-tier runs are not billed, priced as production; "
        f"base as of {PRICES_AS_OF}):",
        "  STT (US$/min): "
        + ", ".join(f"{model}=${rate:.4f}" for model, rate in sorted(STT_PER_MIN.items())),
        "  LLM / brain / eval caller (US$/Mtok in/out/cache_r/cache_w): "
        + ", ".join(
            f"{model}=${p[0]:.2f}/${p[1]:.2f}/${p[2]:.2f}/${p[3]:.3f}"
            for model, p in sorted(LLM_PER_MTOK.items())
        ),
        "  S2S token-billed (US$/Mtok txt_in/aud_in/txt_out/aud_out): "
        + ", ".join(
            f"{model}=${p[0]:.2f}/${p[1]:.2f}/${p[2]:.2f}/${p[3]:.2f}"
            for model, p in sorted(S2S_PER_MTOK.items())
        ),
        f"  S2S per-minute (US$/min, as of {S2S_PER_MIN_AS_OF}): "
        + ", ".join(f"{model}=${rate:.4f}" for model, rate in sorted(S2S_PER_MIN.items())),
        f"  TTS (US$/Mchar, as of {TTS_PER_MCHAR_AS_OF}): "
        + ", ".join(f"{model}=${rate:.2f}" for model, rate in sorted(TTS_PER_MCHAR.items())),
    ]
    return lines


def group_table(reports: list[CallReport]) -> list[str]:
    """Markdown table of latency by stage (p50 / p90) and cost, one column per voice setup."""
    groups: dict[str, list[CallReport]] = {}
    for r in reports:
        groups.setdefault(r.label, []).append(r)
    names = list(groups)
    any_eval = any(r.has_eval_caller for r in reports)
    rows = [
        "| ms, p50 / p90 | " + " | ".join(names) + " |",
        "|---|" + "---:|" * len(names),
    ]

    def row(title: str, values_of) -> None:
        cells = []
        for name in names:
            values = values_of(groups[name])
            cells.append(f"{ms(pct(values, 50))} / {ms(pct(values, 90))}" if values else "-")
        rows.append(f"| {title} | " + " | ".join(cells) + " |")

    def turns(rs: list[CallReport]) -> list[Turn]:
        return [t for r in rs for t in r.turns if t.heard >= OVERLAP_SECS]

    row(
        "**Heard by the caller** (stops talking -> hears agent)",
        lambda rs: [t.heard for t in turns(rs)],
    )
    for key, title in STAGES:
        row(
            f"&nbsp;&nbsp;{title}",
            lambda rs, key=key: [t.stages.get(key, 0.0) for t in turns(rs) if t.stages],
        )
    row(
        "&nbsp;&nbsp;outside the server's timeline (audio in/out, VAD lag)",
        lambda rs: [t.outside_server for t in turns(rs) if t.outside_server is not None],
    )
    row(
        "Greeting (connected -> first audio out)", lambda rs: [r.greeting for r in rs if r.greeting]
    )

    def per_min(attr: str):
        def cell(rs: list[CallReport]) -> str:
            minutes = sum(r.secs for r in rs) / 60
            return f"{sum(getattr(r, attr) for r in rs) / minutes:.4f}" if minutes > 0 else "-"

        return cell

    def per_call(attr: str, *, flag_eval: bool = False):
        def cell(rs: list[CallReport]) -> str:
            avg = sum(getattr(r, attr) for r in rs) / len(rs)
            incomplete = any(r.eval_unpriced if flag_eval else r.unpriced for r in rs)
            return f"{avg:.4f}" + (" *" if incomplete else "")

        return cell

    def total_per_min(rs: list[CallReport]) -> str:
        minutes = sum(r.secs for r in rs) / 60
        if minutes <= 0:
            return "-"
        return f"**{sum(r.usd for r in rs) / minutes:.4f}**" + (
            " *" if any(r.unpriced for r in rs) else ""
        )

    rows.append("")
    rows.append("| | " + " | ".join(names) + " |")
    rows.append("|---|" + "---:|" * len(names))
    summary_rows: list[tuple[str, Any]] = [
        ("calls", lambda rs: f"{len(rs)}"),
        (
            "answered turns (with stage breakdown)",
            lambda rs: f"{len(turns(rs))} ({sum(1 for t in turns(rs) if t.stages)})",
        ),
        (
            "overlapped turns",
            lambda rs: f"{sum(s.overlapped for s in (r.heard_summary for r in rs))}",
        ),
        (
            "overlap rate",
            lambda rs: _overlap_rate_cell(rs),
        ),
        (
            "unanswered turns",
            lambda rs: f"{sum(s.unanswered for s in (r.heard_summary for r in rs))}",
        ),
        ("minutes", lambda rs: f"{sum(r.secs for r in rs) / 60:.1f}"),
        ("speech-to-text $/min", per_min("stt_usd")),
        ("language model $/min", per_min("llm_usd")),
        ("text-to-speech $/min", per_min("tts_usd")),
        ("speech-to-speech $/min", per_min("s2s_usd")),
        ("**total $/min**", total_per_min),
        ("**agent $/call**", lambda rs: f"**{per_call('usd')(rs)}**"),
    ]
    if any_eval:
        summary_rows.extend(
            [
                (
                    "**eval caller $/call**",
                    lambda rs: f"**{per_call('eval_caller_usd', flag_eval=True)(rs)}**",
                ),
                (
                    "**total $/call (agent + eval)**",
                    lambda rs: (
                        f"**{sum(r.total_usd for r in rs) / len(rs):.4f}**"
                        + (" *" if any(r.unpriced or r.eval_unpriced for r in rs) else "")
                    ),
                ),
                (
                    "eval caller spent $",
                    lambda rs: (
                        f"{sum(r.eval_caller_usd for r in rs):.4f}"
                        + (" *" if any(r.eval_unpriced for r in rs) else "")
                    ),
                ),
            ]
        )
    summary_rows.append(
        (
            "total spent $",
            lambda rs: (
                f"{sum(r.usd for r in rs):.4f}" + (" *" if any(r.unpriced for r in rs) else "")
            ),
        )
    )
    for title, fn in summary_rows:
        rows.append(f"| {title} | " + " | ".join(fn(groups[n]) for n in names) + " |")

    unpriced_groups = [
        (name, sorted({u for r in groups[name] for u in (r.unpriced | r.eval_unpriced)}))
        for name in names
        if any(r.unpriced or r.eval_unpriced for r in groups[name])
    ]
    if unpriced_groups:
        details = "; ".join(f"{name}: {', '.join(models)}" for name, models in unpriced_groups)
        rows.append(f"* incomplete total (unpriced: {details})")
    rows.append("")
    for name in names:
        hs = summarise(t for r in groups[name] for t in r.heard_turns)
        ss = summarise((v for r in groups[name] for v in r.latencies), split_overlaps=False)
        rows.append(hs.format("heard").replace("heard:", f"heard ({name}):"))
        rows.append(ss.format("server").replace("server:", f"server ({name}):"))
        recorded = [r.audio_metrics for r in groups[name] if r.audio_metrics]
        if recorded:
            rec_answered = sum(int(m.get("answered_turns") or 0) for m in recorded)
            rec_overlapped = sum(int(m.get("overlapped_turns") or 0) for m in recorded)
            rec_unanswered = sum(int(m.get("unanswered_turns") or 0) for m in recorded)
            p50s = [
                float(m["latency_p50_ms"])
                for m in recorded
                if m.get("latency_p50_ms") is not None and int(m.get("answered_turns") or 0) > 0
            ]
            denom = rec_answered + rec_overlapped
            ov = "-" if denom == 0 else f"{round(100 * rec_overlapped / denom)}%"
            p50_s = "-" if not p50s else f"{pct(p50s, 50):.0f}"
            p90_s = "-" if not p50s else f"{pct(p50s, 90):.0f}"
            rows.append(
                f"recorder ({name}): per-call p50 {p50_s} / p90 {p90_s} ms "
                f"(n = {rec_answered} answered, overlap {ov}, {rec_unanswered} unanswered; "
                f"{len(recorded)} recorded)"
            )
    return rows


def collect_paths(args: list[str]) -> list[Path]:
    """Expand file and directory arguments into sorted `.jsonl` call log paths."""
    if not args:
        return sorted(config.CALLS_DIR.glob("*.jsonl")) if config.CALLS_DIR.is_dir() else []
    paths: list[Path] = []
    seen: set[Path] = set()
    for raw in args:
        p = Path(raw)
        candidates = sorted(p.glob("*.jsonl")) if p.is_dir() else [p]
        for candidate in candidates:
            if candidate not in seen:
                seen.add(candidate)
                paths.append(candidate)
    return paths


def to_json_summary(reports: list[CallReport]) -> dict[str, Any]:
    """Machine-readable cost summary with assumed prices."""
    n = len(reports)
    total_secs = sum(r.secs for r in reports)
    agent_total = sum(r.usd for r in reports)
    eval_total = sum(r.eval_caller_usd for r in reports)
    return {
        "prices_as_of": {
            "base": PRICES_AS_OF,
            "s2s_per_min": S2S_PER_MIN_AS_OF,
            "tts_per_mchar": TTS_PER_MCHAR_AS_OF,
        },
        "assumed_prices": {
            "stt_per_min": STT_PER_MIN,
            "llm_per_mtok": {k: list(v) for k, v in LLM_PER_MTOK.items()},
            "s2s_per_mtok": {k: list(v) for k, v in S2S_PER_MTOK.items()},
            "s2s_per_min": S2S_PER_MIN,
            "tts_per_mchar": TTS_PER_MCHAR,
        },
        "calls_count": n,
        "agent_usd_total": round(agent_total, 6),
        "agent_usd_per_call": round(agent_total / n, 6) if n else 0.0,
        "agent_usd_per_min": round(agent_total / (total_secs / 60), 6) if total_secs > 0 else None,
        "eval_caller_usd_total": round(eval_total, 6),
        "eval_caller_usd_per_call": round(eval_total / n, 6) if n else 0.0,
        "calls": [
            {
                "call_id": r.call_id,
                "label": r.label,
                "channel": r.channel or None,
                "secs": r.secs,
                "agent_usd": round(r.usd, 6),
                "eval_caller_usd": round(r.eval_caller_usd, 6),
                "total_usd": round(r.total_usd, 6),
                "usd_per_min": round(r.usd_per_min, 6) if r.secs > 0 else None,
                "unpriced": sorted(r.unpriced | r.eval_unpriced),
            }
            for r in reports
        ],
    }


def main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(
        prog="call_costs",
        description="Compute dollars per call and per minute from call JSONL logs.",
        allow_abbrev=False,
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Print a structured JSON summary including assumed prices.",
    )
    parser.add_argument(
        "paths",
        nargs="*",
        help="Call log `.jsonl` files or directories containing them (default: CALLS_DIR).",
    )
    ns = parser.parse_args(argv)

    paths = collect_paths(ns.paths)
    reports = [r for r in (report(p) for p in paths) if r.finished or r.secs > 0]
    if not reports:
        if ns.as_json:
            print(json.dumps(to_json_summary([]), indent=2))
        else:
            print("no finished calls")
        return

    if ns.as_json:
        print(json.dumps(to_json_summary(reports), indent=2))
        return

    any_eval = any(r.has_eval_caller for r in reports)
    print(
        f"Prices as of {PRICES_AS_OF} (per-minute speech-to-speech: {S2S_PER_MIN_AS_OF}; "
        f"hosted TTS: {TTS_PER_MCHAR_AS_OF}), "
        "at paid-tier rates (calls on a free tier were not billed).\n"
    )
    header = f"{'call':12} {'setup':38} {'secs':>5} {'heard (§13)':<52} {'$':>7} {'$/min':>7}"
    if any_eval:
        header += f" {'eval $':>8}"
    print(header)
    for r in reports:
        short = r.heard_summary.format("heard").removeprefix("heard: ")
        per_min_s = f"{r.usd_per_min:7.4f}" if r.secs > 0 else f"{'-':>7}"
        line = f"{r.call_id:12} {r.label:38} {r.secs:5.0f} {short:<52} {r.usd:7.4f} {per_min_s}"
        if any_eval:
            line += f" {r.eval_caller_usd:8.4f}"
        all_unpriced = sorted(r.unpriced | r.eval_unpriced)
        if all_unpriced:
            line += f"  unpriced: {', '.join(all_unpriced)}"
        print(line)
    print()
    print("\n".join(group_table(reports)))
    print()
    print("\n".join(assumed_prices_lines()))


if __name__ == "__main__":
    main(sys.argv[1:])
