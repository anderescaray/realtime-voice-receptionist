"""Draw the project's context graph from the Kanvas board as an animated SVG.

    python docs/readme/build_graph.py [kanvas.json] [out.svg]

Every mark is board data: a large node is a task, a small dot is a note (a plan,
finding, contract change or review), an arrow is a dependency. The animation
replays the notes in the order they were written. Standard library only, and the
same board always gives the same picture.
"""

import json
import math
import random
import sys
from datetime import datetime
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
W, H = 1200, 700
LEFT, RIGHT, TOP, BOTTOM = 70, W - 70, 120, H - 78
LOOP, REPLAY = 24.0, 15.0  # seconds: whole loop, and the part that replays history
COLOURS = {
    "FD": "#8b9cf9", "EN": "#3cb8b0", "VO": "#f2a65a", "CO": "#7fd1ff",
    "EV": "#e98bc0", "OP": "#a6d96a", "LN": "#c4a7f5",
}  # fmt: skip


def when(stamp: str) -> datetime:
    return datetime.fromisoformat(stamp)


def depth_of(tasks: dict) -> dict:
    """Longest dependency path to each task: its column, left to right."""
    memo: dict[str, int] = {}

    def depth(tid: str) -> int:
        if tid not in memo:
            deps = [d for d in tasks[tid].get("deps", []) if d in tasks]
            memo[tid] = 1 + max(map(depth, deps)) if deps else 0
        return memo[tid]

    for tid in tasks:
        depth(tid)
    return memo


def radius(task: dict) -> float:
    return 9 + 1.1 * len(task.get("notes", []))


def reach(task: dict) -> float:
    """Radius of the task with its notes around it."""
    n = len(task.get("notes", []))
    return radius(task) + (12 if n else 4)


def layout(tasks: dict, groups: list[str]) -> dict:
    """Columns by dependency depth, relaxed so that nodes and labels do not touch."""
    rng = random.Random(7)
    depth = depth_of(tasks)
    step = (RIGHT - LEFT) / max(depth.values())
    home = {t: LEFT + depth[t] * step for t in tasks}
    lane = {g: TOP + (i + 0.5) * (BOTTOM - TOP) / len(groups) for i, g in enumerate(groups)}
    pos = {t: [home[t], lane[tasks[t]["group"]] + rng.uniform(-30, 30)] for t in tasks}
    ids = list(tasks)
    for i in range(1500):
        cool = 1 - i / 1500
        for t in ids:
            pos[t][0] += (home[t] - pos[t][0]) * 0.03 * cool
            pos[t][1] += (lane[tasks[t]["group"]] - pos[t][1]) * 0.012 * cool
            for d in tasks[t].get("deps", []):
                pull = (pos[d][1] - pos[t][1]) * 0.006 * cool
                pos[t][1] += pull
                pos[d][1] -= pull
        for a_i, a in enumerate(ids):
            for b in ids[a_i + 1 :]:
                dx, dy = pos[b][0] - pos[a][0], pos[b][1] - pos[a][1]
                # Taller than wide, to leave a line for the label under each node.
                far = math.hypot(dx, dy * 0.8) or 0.01
                need = reach(tasks[a]) + reach(tasks[b]) + 20
                if far < need:
                    push = (need - far) / far * 0.25
                    pos[a][0] -= dx * push
                    pos[a][1] -= dy * push
                    pos[b][0] += dx * push
                    pos[b][1] += dy * push
        for t in ids:
            pos[t][0] = min(max(pos[t][0], LEFT), RIGHT)
            pos[t][1] = min(max(pos[t][1], TOP + 10), BOTTOM - 10)
    return pos


def build(board: dict) -> str:
    tasks = {t["id"]: t for t in board["tasks"]}
    groups = [g["id"] for g in board["groups"]]
    pos = layout(tasks, groups)
    notes = sorted(
        ((when(n["at"]), t, i) for t in tasks for i, n in enumerate(tasks[t].get("notes", []))),
        key=lambda x: (x[0], x[1], x[2]),
    )
    # Replay by order, not by clock: work came in bursts, with days between them.
    second = {(t, i): 0.6 + REPLAY * k / len(notes) for k, (_, t, i) in enumerate(notes)}
    first, last = {}, {}
    for (t, _), at in second.items():
        first[t] = min(first.get(t, at), at)
        last[t] = max(last.get(t, at), at)

    css, edges, dots, nodes = [], [], [], []

    def appear(name: str, at: float) -> str:
        """A class that is dim until `at`, lights up, and holds until the loop ends."""
        a, b = 100 * at / LOOP, 100 * (at + 0.45) / LOOP
        css.append(
            f"@keyframes {name}{{0%,{a:.2f}%{{opacity:0}}{b:.2f}%,96%{{opacity:1}}100%{{opacity:0}}}}"
            f".{name}{{animation:{name} {LOOP:g}s linear infinite}}"
        )
        return name

    # Notes share a few hundred milliseconds: quantise them, to keep the file small.
    slots: dict[int, str] = {}

    def slot(at: float) -> str:
        k = round(at * 5)
        if k not in slots:
            slots[k] = appear(f"t{k}", k / 5)
        return slots[k]

    for t, task in tasks.items():
        x, y = pos[t]
        r = radius(task)
        colour = COLOURS.get(task["group"], "#8fa6b2")
        done = task["state"] == "done"
        active = task["state"] in ("doing", "review")
        for d in task.get("deps", []):
            x0, y0 = pos[d]
            bend = max(40, abs(x - x0) * 0.45)
            path = f"M{x0:.1f} {y0:.1f}C{x0 + bend:.1f} {y0:.1f} {x - bend:.1f} {y:.1f} {x:.1f} {y:.1f}"
            edges.append(f'<path class="e" d="{path}"/>')
            if done or active:
                lit = COLOURS.get(tasks[d]["group"], "#8fa6b2")
                edges.append(
                    f'<g class="{slot(first.get(t, 0))}"><path class="l" stroke="{lit}" d="{path}"/></g>'
                )
        for i, note in enumerate(task.get("notes", [])):
            angle = 2 * math.pi * i / len(task["notes"]) - math.pi / 2
            nx, ny = x + (r + 9) * math.cos(angle), y + (r + 9) * math.sin(angle)
            review = "review" in note.get("by", "")
            fill = "#ffffff" if review else colour
            dots.append(
                f'<circle class="{slot(second[t, i])}" cx="{nx:.1f}" cy="{ny:.1f}" '
                f'r="{3 if review else 2.5}" fill="{fill}"/>'
            )
        base = f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r:.1f}" class="p" stroke="{colour}"/>'
        if done or active:
            ring = (
                f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r:.1f}" class="live" stroke="{colour}"/>'
                if active
                else ""
            )
            disc = f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r + 1:.1f}"'
            # Outlined from the task's first note; filled, if it is done, from its last.
            base += (
                f'<g class="{slot(first.get(t, 0))}">{disc} class="o" stroke="{colour}"/>{ring}</g>'
            )
            if done:
                base += f'<g class="{slot(last.get(t, 0))}">{disc} fill="{colour}"/></g>'
        nodes.append(
            f"<g><title>{escape(t + ' ' + task['title'])} ({task['state']})</title>{base}"
            f'<text x="{x:.1f}" y="{y + r + 25:.1f}" class="id">{t}</text></g>'
        )

    def show(name: str, start: float, end: float) -> None:
        a, b = 100 * start / LOOP, 100 * end / LOOP
        css.append(
            f"@keyframes {name}{{0%,{a:.2f}%{{opacity:0}}{a + 0.01:.2f}%,{b - 0.01:.2f}%{{opacity:1}}{b:.2f}%,100%{{opacity:0}}}}"
            f".{name}{{animation:{name} {LOOP:g}s linear infinite}}"
        )

    # The date shown while the notes of that day are being replayed.
    days: list[tuple[str, float]] = []
    for at, t, i in notes:
        label = f"{at.day} {at:%b %Y}"
        if not days or days[-1][0] != label:
            days.append((label, second[t, i]))
    dates = []
    for k, (label, start) in enumerate(days):
        end = days[k + 1][1] if k + 1 < len(days) else LOOP * 0.96
        show(f"d{k}", start, end)
        final = " last" if k == len(days) - 1 else ""
        dates.append(f'<text x="{W - 32}" y="45" class="date d{k}{final}">{label}</text>')

    # Once a second, name the task whose note is being replayed.
    beats: list[tuple[str, float]] = []
    for _, t, i in notes:
        at = second[t, i]
        if not beats or (at - beats[-1][1] >= 1 and beats[-1][0] != t):
            beats.append((t, at))
    if notes and beats[-1][0] != notes[-1][1]:
        beats.append((notes[-1][1], second[notes[-1][1], notes[-1][2]]))
    for k, (t, start) in enumerate(beats):
        end = beats[k + 1][1] if k + 1 < len(beats) else LOOP * 0.96
        show(f"c{k}", start, end)
        final = " last" if k == len(beats) - 1 else ""
        title = escape(f"{t}  {tasks[t]['title']}")
        dates.append(f'<text x="{W - 32}" y="69" class="cap c{k}{final}">{title}</text>')

    n_deps = sum(len(t.get("deps", [])) for t in tasks.values())
    stats = f"{len(tasks)} tasks · {n_deps} dependencies · {len(notes)} notes"
    legend, lx = [], 32
    for g in board["groups"]:
        legend.append(
            f'<circle cx="{lx + 5}" cy="{H - 27}" r="5" fill="{COLOURS.get(g["id"], "#8fa6b2")}"/>'
            f'<text x="{lx + 16}" y="{H - 22}" class="k">{escape(g["name"])}</text>'
        )
        lx += 36 + 7.6 * len(g["name"])
    key = (
        f'<circle cx="{W - 392}" cy="{H - 27}" r="7" class="p" stroke="#8fa6b2"/>'
        f'<text x="{W - 379}" y="{H - 22}" class="k">planned</text>'
        f'<circle cx="{W - 301}" cy="{H - 27}" r="7" fill="#8fa6b2"/>'
        f'<text x="{W - 288}" y="{H - 22}" class="k">done</text>'
        f'<circle cx="{W - 232}" cy="{H - 27}" r="2.5" fill="#8fa6b2"/>'
        f'<text x="{W - 223}" y="{H - 22}" class="k">note</text>'
        f'<circle cx="{W - 172}" cy="{H - 27}" r="3" fill="#fff"/>'
        f'<text x="{W - 163}" y="{H - 22}" class="k">independent review</text>'
    )
    alt = f"Context graph of the project, replayed from its first note to its latest: {stats}"
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img" aria-label="{escape(alt)}">
<style>
text{{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Ubuntu,sans-serif}}
.h{{font-size:20px;font-weight:600;fill:#e6eef2}}.s,.k{{font-size:14px;fill:#8fa6b2}}
.date{{font-size:20px;font-weight:600;fill:#e6eef2;text-anchor:end;opacity:0}}
.cap{{font-size:14px;fill:#8fa6b2;text-anchor:end;opacity:0}}.o{{fill:#0f171b;stroke-width:2.5}}
.id{{font:600 12px ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;fill:#a8bcc6;text-anchor:middle;paint-order:stroke;stroke:#0f171b;stroke-width:4px}}
.e{{fill:none;stroke:#2c3f49;stroke-width:1.3}}
.l{{fill:none;stroke-width:1.8;stroke-opacity:.75;stroke-dasharray:5 7;animation:flow 1.6s linear infinite}}
@keyframes flow{{to{{stroke-dashoffset:-24}}}}
.p{{fill:#0f171b;stroke-width:1.5;stroke-dasharray:3 4;stroke-opacity:.8}}
.live{{fill:none;stroke-width:2;transform-box:fill-box;transform-origin:center;animation:ping 2s ease-out infinite}}
@keyframes ping{{from{{transform:scale(1);opacity:.9}}to{{transform:scale(1.9);opacity:0}}}}
{"".join(css)}
@media (prefers-reduced-motion:reduce){{*{{animation:none!important}}.last{{opacity:1}}}}
</style>
<rect x=".5" y=".5" width="{W - 1}" height="{H - 1}" rx="16" fill="#0f171b" stroke="#2c3f49"/>
<text x="32" y="45" class="h">This project, as a graph</text>
<text x="32" y="69" class="s">{stats}</text>
{"".join(dates)}
{"".join(edges)}
{"".join(nodes)}
{"".join(dots)}
{"".join(legend)}{key}
</svg>
"""


def main() -> None:
    args = sys.argv[1:]
    board = Path(args[0]) if args else ROOT / "kanvas.json"
    out = Path(args[1]) if len(args) > 1 else ROOT / "docs/readme/context-graph.svg"
    out.write_text(build(json.loads(board.read_text(encoding="utf-8"))), encoding="utf-8")
    print(f"Wrote {out} ({out.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
