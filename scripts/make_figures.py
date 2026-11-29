"""Draw the README charts from results/*.json, in a light and a dark version.

Usage: python scripts/make_figures.py          write docs/figures/*.svg
       python scripts/make_figures.py --check  fail if a figure is out of date (run by CI)

Hand-written SVG with the standard library only, so the output is byte-for-byte reproducible.
Colours: the categorical slots were checked for colour-vision separation and contrast against
GitHub's light and dark page colours; the brand navy is used for text, never as a data fill.
"""

from __future__ import annotations

import json
import math
import sys
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "figures"
FONT = '-apple-system, BlinkMacSystemFont, "Segoe UI", "Noto Sans", Helvetica, Arial, sans-serif'


@dataclass(frozen=True)
class Theme:
    name: str
    surface: str
    ink: str
    muted: str
    grid: str
    axis: str
    accent: str
    slot1: str  # navy step: the series the chart is about
    slot2: str  # amber: the one highlight
    slot3: str  # teal: a third series only
    rest: str  # slate: de-emphasised data


LIGHT = Theme(
    "light", "#ffffff", "#1f2328", "#59636e", "#e5e9ef", "#d1d9e0", "#0F4C81",
    "#2F6FB0", "#C96F06", "#12916A", "#94a3b8",
)  # fmt: skip
DARK = Theme(
    "dark", "#0d1117", "#e6edf3", "#9198a1", "#21262d", "#3d444d", "#79A8E0",
    "#5A8CE0", "#D3831A", "#1EA37A", "#6e7681",
)  # fmt: skip


def load(name: str) -> Any:
    return json.loads((ROOT / "results" / f"{name}.json").read_text(encoding="utf-8"))


def fmt(x: float) -> str:
    """Coordinates with at most one decimal, so the files do not churn."""
    return f"{x:.1f}".rstrip("0").rstrip(".")


class Svg:
    def __init__(self, width: int, height: int, title: str, desc: str, t: Theme) -> None:
        self.w, self.h, self.t = width, height, t
        self.parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}" role="img" font-family=\'{FONT}\'>',
            f"<title>{escape(title)}</title>",
            f"<desc>{escape(desc)}</desc>",
            f'<rect width="{width}" height="{height}" rx="6" fill="{t.surface}"/>',
        ]

    def text(
        self, x: float, y: float, s: str, *, size: int = 12, fill: str = "",
        anchor: str = "start", weight: int = 400,
    ) -> None:  # fmt: skip
        self.parts.append(
            f'<text x="{fmt(x)}" y="{fmt(y)}" font-size="{size}" fill="{fill or self.t.ink}" '
            f'text-anchor="{anchor}" font-weight="{weight}">{escape(s)}</text>'
        )

    def line(self, x1: float, y1: float, x2: float, y2: float, stroke: str, width: float) -> None:
        self.parts.append(
            f'<line x1="{fmt(x1)}" y1="{fmt(y1)}" x2="{fmt(x2)}" y2="{fmt(y2)}" '
            f'stroke="{stroke}" stroke-width="{fmt(width)}" stroke-linecap="round"/>'
        )

    def rect(self, x: float, y: float, w: float, h: float, fill: str, r: float = 0) -> None:
        self.parts.append(
            f'<rect x="{fmt(x)}" y="{fmt(y)}" width="{fmt(max(w, 0))}" height="{fmt(h)}" '
            f'rx="{fmt(r)}" fill="{fill}"/>'
        )

    def bar(self, x: float, y: float, w: float, h: float, fill: str, *, end: bool) -> None:
        """A bar segment, square at the start; a 4 px rounded data end when it is the last."""
        if w <= 0:
            return
        if not end or w < 8:
            self.rect(x, y, w, h, fill)
            return
        self.rect(x + w - 8, y, 8, h, fill, 4)
        self.rect(x, y, w - 4, h, fill)

    def dot(self, x: float, y: float, r: float, fill: str) -> None:
        self.parts.append(
            f'<circle cx="{fmt(x)}" cy="{fmt(y)}" r="{fmt(r)}" fill="{fill}" '
            f'stroke="{self.t.surface}" stroke-width="2"/>'
        )

    def legend(self, x: float, y: float, items: list[tuple[str, str]]) -> None:
        for color, label in items:
            self.rect(x, y - 9, 10, 10, color, 2)
            self.text(x + 15, y, label, size=12, fill=self.t.muted)
            x += 15 + 6.6 * len(label) + 22

    def done(self) -> str:
        return "\n".join([*self.parts, "</svg>"]) + "\n"


# ---------------------------------------------------------------- 1. planted mutants per task


def mutants(t: Theme) -> str:
    v = load("validate")
    tasks = [x for x in v["tasks"] if not x["skipped"]]
    tot = v["totals"]
    row, top, label_w, right = 21, 92, 150, 64
    width = 720
    height = top + row * len(tasks) + 44
    x0, x1 = label_w + 10, width - right
    most = max(x["mutants"] for x in tasks)
    scale = (x1 - x0) / most
    deep = tot["mutants_passing_obvious_check"]
    title = f"All {tot['killed']} of {tot['mutants']} planted bugs are killed"
    desc = (
        f"Planted bugs per task, {len(tasks)} tasks. {deep} of {tot['mutants']} get past every "
        "check marked obvious and are caught only by a deeper check."
    )
    s = Svg(width, height, title, desc, t)
    s.text(16, 28, title, size=16, weight=600)
    s.text(
        16,
        48,
        f"{deep} of them get past every obvious check and only a deeper check catches them",
        size=12,
        fill=t.muted,
    )
    s.legend(
        16,
        72,
        [(t.slot1, "caught only by a deeper check"), (t.rest, "an obvious check catches it too")],
    )
    for k in range(0, most + 1, 5):
        x = x0 + k * scale
        s.line(x, top - 6, x, top + row * len(tasks), t.grid, 1)
        s.text(x, top + row * len(tasks) + 16, str(k), size=11, fill=t.muted, anchor="middle")
    s.text(
        (x0 + x1) / 2,
        height - 8,
        "planted bugs (mutants) per task",
        size=11,
        fill=t.muted,
        anchor="middle",
    )
    for i, x in enumerate(tasks):
        y = top + i * row
        n_deep = x["mutants_passing_obvious_check"]
        n_obvious = x["mutants"] - n_deep
        s.text(label_w, y + 14, x["id"], size=12, anchor="end")
        w_deep = n_deep * scale
        s.bar(x0, y + 4, w_deep - (2 if n_obvious else 0), 13, t.slot1, end=not n_obvious)
        s.bar(x0 + w_deep, y + 4, n_obvious * scale, 13, t.rest, end=True)
        s.text(
            x0 + x["mutants"] * scale + 6,
            y + 14,
            f"{x['killed']}/{x['mutants']}",
            size=11,
            fill=t.muted,
        )
    s.line(x0, top - 6, x0, top + row * len(tasks), t.axis, 1)
    return s.done()


# ---------------------------------------------------------------- 2. agent pass@1 with intervals


def config_label(cfg: str) -> str:
    agent, model, _effort = cfg.split(" ")
    return f"{model} ({'Claude Code' if agent == 'claude' else 'Codex'})"


def agents(t: Theme) -> str:
    diff = load("difficulty")
    cfgs = list(diff)
    colors = [t.slot3, t.slot1, t.slot2]
    ids = sorted({tid for d in diff.values() for tid in d["tasks"]})
    row, top, label_w = 26, 118, 150
    width = 720
    height = top + row * len(ids) + 46
    x0, x1 = label_w + 14, width - 30
    title = "Measured pass@1 per task, with 95% Wilson intervals"
    summary = ", ".join(
        f"{config_label(c).split(' ')[0]} {diff[c]['passes']}/{diff[c]['attempts']}" for c in cfgs
    )
    split = [
        tid
        for tid in ids
        if len({d["tasks"][tid]["pass_at_1"] for d in diff.values() if tid in d["tasks"]}) > 1
    ]
    apart = ", ".join(split) if split else "none"
    lo_n = min(r["attempts"] for d in diff.values() for r in d["tasks"].values())
    hi_n = max(r["attempts"] for d in diff.values() for r in d["tasks"].values())
    desc = (
        f"Attempts passed: {summary}. Tasks where the agents differ: {apart}. Each dot is one "
        "agent on one task; the line is its 95% Wilson interval."
    )
    s = Svg(width, height, title, desc, t)
    s.text(16, 28, title, size=16, weight=600)
    s.text(16, 48, f"Attempts passed: {summary}.", size=12, fill=t.muted)
    s.text(
        16,
        66,
        f"{lo_n} to {hi_n} attempts per task, so intervals stay wide. Agents differ on: {apart}.",
        size=12,
        fill=t.muted,
    )
    s.legend(16, 92, [(colors[i], config_label(c)) for i, c in enumerate(cfgs)])
    for k in (0, 0.25, 0.5, 0.75, 1):
        x = x0 + k * (x1 - x0)
        s.line(x, top - 8, x, top + row * len(ids), t.grid, 1)
        s.text(x, top + row * len(ids) + 16, f"{k:g}", size=11, fill=t.muted, anchor="middle")
    s.text((x0 + x1) / 2, height - 8, "pass@1", size=11, fill=t.muted, anchor="middle")
    for i, tid in enumerate(ids):
        y = top + i * row + row / 2
        s.text(label_w, y + 4, tid, size=12, anchor="end")
        for j, c in enumerate(cfgs):
            r = diff[c]["tasks"].get(tid)
            if not r:
                continue
            yy = y + (j - 1) * 7
            lo, hi = r["wilson_95"]
            s.line(x0 + lo * (x1 - x0), yy, x0 + hi * (x1 - x0), yy, colors[j], 2)
            s.dot(x0 + r["pass_at_1"] * (x1 - x0), yy, 4, colors[j])
    return s.done()


# ---------------------------------------------------------------- 3. performance, log scale

SHORT = {
    "knl_online_softmax": "tiled attention vs full scores",
    "knl_ce_memory": "chunked cross entropy vs full logits",
    "knl_logsumexp": "logsumexp vs a Decimal loop",
    "knl_topk_throughput": "blocked top-k vs a Python sort",
}
PAIRS = {  # task: (before key, after key, unit, scale to the unit)
    "knl_online_softmax": ("full_bytes", "tiled_bytes", "MiB", 1 / 2**20),
    "knl_ce_memory": ("full_bytes", "chunked_bytes", "MiB", 1 / 2**20),
    "knl_logsumexp": ("decimal_seconds", "reference_seconds", "ms", 1e3),
    "knl_topk_throughput": ("loop_seconds", "reference_seconds", "ms", 1e3),
}


def performance(t: Theme) -> str:
    perf = load("performance")
    rows = []
    for m in perf["measurements"]:
        if m["task"] in PAIRS:
            b, a, unit, k = PAIRS[m["task"]]
            rows.append((m["task"], m["raw"][b] * k, m["raw"][a] * k, unit))
    width, label_w = 720, 250
    x0, x1 = label_w + 20, width - 70
    lo_exp, hi_exp = -1, 3  # 0.1 to 1000 in either unit
    height = 120 + 58 * len(rows) + 30

    def x_of(v: float) -> float:
        return x0 + (math.log10(v) - lo_exp) / (hi_exp - lo_exp) * (x1 - x0)

    title = "Reference solutions against naive baselines (log scale)"
    desc = "; ".join(f"{SHORT[n]}: {b:.3g} {u} before, {a:.3g} {u} after" for n, b, a, u in rows)
    s = Svg(width, height, title, desc, t)
    s.text(16, 28, title, size=16, weight=600)
    s.text(
        16,
        48,
        f"Peak memory (tracemalloc) and median time, measured on {perf['machine']}",
        size=12,
        fill=t.muted,
    )
    s.legend(16, 74, [(t.rest, "naive baseline"), (t.slot1, "reference solution")])
    top = 100
    for e in range(lo_exp, hi_exp + 1):
        x = x_of(10.0**e)
        s.line(x, top, x, top + 58 * len(rows), t.grid, 1)
        s.text(x, top + 58 * len(rows) + 16, f"{10.0**e:g}", size=11, fill=t.muted, anchor="middle")
    for i, (name, before, after, unit) in enumerate(rows):
        y = top + i * 58 + 30
        s.text(label_w, y - 4, SHORT[name], size=12, anchor="end")
        s.text(
            label_w,
            y + 12,
            f"{name}, {'peak memory' if unit == 'MiB' else 'time'} in {unit}",
            size=11,
            fill=t.muted,
            anchor="end",
        )
        s.line(x_of(after), y, x_of(before), y, t.axis, 2)
        s.dot(x_of(before), y, 5, t.rest)
        s.dot(x_of(after), y, 5, t.slot1)
        s.text(x_of(after), y - 10, f"{after:.3g}", size=11, fill=t.muted, anchor="middle")
        s.text(x_of(before), y - 10, f"{before:.3g}", size=11, fill=t.muted, anchor="middle")
        s.text(x1 + 12, y + 4, f"{before / after:.0f}x", size=13, weight=600)
    return s.done()


# ---------------------------------------------------------------- 4. automatic mutants

CATEGORY_ORDER = [
    "a check that is repeated elsewhere",
    "exact at the precision in use",
    "a special case the general path already handles",
    "equivalent order, symmetry or placeholder",
    "changes cost or a safe default, not results",
    "outside what the spec tests",
]


def automutate(t: Theme) -> str:
    auto = load("automutate")
    graded = sum(x["graded"] for x in auto.values())
    killed = sum(x["killed"] for x in auto.values())
    triage = load("automutate_triage")
    counts = Counter(e["category"] for v in triage.values() for e in v)
    unknown = set(counts) - set(CATEGORY_ORDER)
    if unknown:
        raise SystemExit(f"unknown survivor categories: {sorted(unknown)}")
    survivors = graded - killed
    if sum(counts.values()) != survivors:
        raise SystemExit("automutate_triage.json does not cover every survivor")
    width, label_w = 720, 330
    top = 150
    height = top + 28 * len(CATEGORY_ORDER) + 40
    title = f"Automatic mutants: {killed} of {graded} killed, all {survivors} survivors explained"
    desc = (
        f"{killed} of {graded} seeded single edits of the references fail the grader. "
        + "; ".join(f"{counts[c]} survivors: {c}" for c in CATEGORY_ORDER)
    )
    s = Svg(width, height, title, desc, t)
    s.text(16, 28, title, size=16, weight=600)
    s.text(
        16,
        48,
        "Up to 60 seeded single edits of each reference; each survivor was read and given a reason",
        size=12,
        fill=t.muted,
    )
    x0, x1 = 16, width - 16
    k = (x1 - x0) / graded
    s.bar(x0, 62, killed * k - 2, 26, t.slot1, end=False)
    s.bar(x0 + killed * k, 62, survivors * k, 26, t.slot2, end=True)
    inside = "#ffffff" if t.name == "light" else t.surface  # label inside a fill
    s.text(x0 + 10, 80, f"{killed} killed", size=12, fill=inside, weight=600)
    s.legend(
        16,
        112,
        [(t.slot1, "killed by the grader"), (t.slot2, f"survived ({survivors}), by reason below")],
    )
    bx0, bx1 = label_w + 10, width - 50
    most = max(counts.values())
    for i, c in enumerate(CATEGORY_ORDER):
        y = top + i * 28
        s.text(label_w, y + 14, c, size=12, anchor="end")
        w = counts[c] / most * (bx1 - bx0)
        s.bar(bx0, y + 3, w, 16, t.slot2, end=True)
        s.text(bx0 + w + 6, y + 15, str(counts[c]), size=12, fill=t.muted)
    s.line(bx0, top - 4, bx0, top + 28 * len(CATEGORY_ORDER) - 6, t.axis, 1)
    return s.done()


FIGURES: dict[str, Callable[[Theme], str]] = {
    "mutants": mutants,
    "agents": agents,
    "performance": performance,
    "automutate": automutate,
}


def main() -> int:
    stale = 0
    OUT.mkdir(parents=True, exist_ok=True)
    for name, draw in FIGURES.items():
        for theme in (LIGHT, DARK):
            path = OUT / f"{name}-{theme.name}.svg"
            svg = draw(theme)
            if "--check" in sys.argv:
                if not path.exists() or path.read_text(encoding="utf-8") != svg:
                    rel = path.relative_to(ROOT)
                    print(f"{rel} is out of date: run python scripts/make_figures.py")
                    stale = 1
            else:
                path.write_text(svg, encoding="utf-8")
    return stale


if __name__ == "__main__":
    raise SystemExit(main())
