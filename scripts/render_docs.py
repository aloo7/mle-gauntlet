"""Fill the generated blocks of README.md and EVIDENCE_REPORT.md from results/*.json.

Usage: python scripts/render_docs.py          rewrite the blocks
       python scripts/render_docs.py --check  fail if a block is out of date (run by CI)

A block is everything between `<!-- begin:NAME -->` and `<!-- end:NAME -->`. Nobody types a number
inside one. The text columns of the task table come from scripts/task_notes.toml.
"""

from __future__ import annotations

import json
import re
import sys
import tomllib
from collections.abc import Callable
from typing import Any

from gauntlet.report import mutant_header
from gauntlet.spec import discover, repo_root

ROOT = repo_root()


def load(name: str) -> Any:
    return json.loads((ROOT / "results" / f"{name}.json").read_text(encoding="utf-8"))


def label(cfg: str) -> str:
    """'claude claude-opus-5-5 high' -> 'claude-opus-5-5 (Claude Code, high effort)'."""
    agent, model, effort = cfg.split(" ")
    return f"{model} ({'Claude Code' if agent == 'claude' else 'Codex'}, {effort} effort)"


def validate_cmd() -> str:
    """The command behind results/validate.json: the Triton task needs its CPU interpreter."""
    skipped = any(t["skipped"] for t in load("validate")["tasks"])
    gpu = any(t.requires_gpu for t in discover())
    return f"{'TRITON_INTERPRET=1 ' if gpu and not skipped else ''}python -m gauntlet validate"


def validate_machine() -> str:
    m = load("validate")["machine"]
    return f"{m['platform']}, Python {m['python']}, NumPy {m['numpy']}, torch {m['torch']}"


def validate_block() -> str:
    text = (ROOT / "results" / "validate.txt").read_text(encoding="utf-8").rstrip()
    return f"```\n$ {validate_cmd()}\n{text}\n```"


def task_table() -> str:
    notes = tomllib.loads((ROOT / "scripts" / "task_notes.toml").read_text(encoding="utf-8"))
    val = {t["id"]: t for t in load("validate")["tasks"]}
    diff = load("difficulty")
    heads = [cfg.split(" ")[1] for cfg in diff]  # the model name
    out = [
        "| task | camp | what makes it hard | a bug the grader catches | mutants killed | "
        + " | ".join(f"{h} pass@1" for h in heads)
        + " |",
        "|---|---|---|---|---|" + "---|" * len(heads),
    ]
    for t in discover():
        n = notes[t.id]
        bug, _ = mutant_header(t.path / "mutants" / f"{n['bug']}.py")
        v = val[t.id]
        killed = "GPU or Linux only" if v["skipped"] else f"{v['killed']}/{v['mutants']}"
        rates = []
        for d in diff.values():
            row = d["tasks"].get(t.id)
            rates.append(f"{row['passes']}/{row['attempts']}" if row else "not run")
        out.append(
            f"| [{t.id}](tasks/{t.id}/TASK.md) | {t.camp} | {n['hard']} | {bug.rstrip('.')} "
            f"| {killed} | " + " | ".join(rates) + " |"
        )
    return "\n".join(out)


def headline() -> str:
    v, review = load("validate"), load("review_audit")["tasks"]
    flagged = sum(r["errors"] > 0 for r in review.values())
    auto = load("automutate")
    graded = sum(x["graded"] for x in auto.values())
    killed = sum(x["killed"] for x in auto.values())
    tot = v["totals"]
    files = (ROOT / "tests" / "properties").glob("*.py")
    given = sum(len(re.findall(r"^@given", f.read_text(encoding="utf-8"), re.M)) for f in files)
    sweep = load("seed_sweep").values()
    seeds = max(t["offsets"] for t in sweep)
    sweep_fails = sum(len(t["failures"]) for t in sweep)
    cmd = f"`{validate_cmd()}`"
    rows = [
        ("Tasks", f"{tot['tasks']} in {camps()} camps", "`python -m gauntlet list`"),
        (
            "Planted bugs (hand-written mutants) killed by the graders",
            f"{tot['killed']} of {tot['mutants']}, on {tot['validated']} of {tot['tasks']} tasks",
            cmd,
        ),
        (
            "Planted bugs that get past every check marked obvious",
            f"{tot['mutants_passing_obvious_check']} of {tot['mutants']}: only a deeper check "
            "catches them",
            cmd,
        ),
        (
            "Correct alternate solutions, written another way, accepted",
            f"{tot['alternates_accepted']} of {tot['alternates']}",
            cmd,
        ),
        ("Machine for the rows above", validate_machine(), cmd),
        (
            "Hypothesis property tests (`@given`) in tests/properties",
            f"{given}",
            "`awk '/^@given/ {n++} END {print n}' tests/properties/*.py`",
        ),
        (
            f"Seeds swept per reference and alternate ({len(sweep)} CPU tasks), failures",
            f"{seeds} seeds, {sweep_fails} failures",
            "`python scripts/seed_sweep.py --write`",
        ),
        (
            "Automatic mutants killed (a seeded sample of up to 60 single edits per reference, "
            f"on the {len(auto)} CPU tasks; the Triton kernel is not swept)",
            f"{killed} of {graded}; each survivor is read, explained and categorised in "
            "results/automutate_triage.json",
            "`python -m gauntlet automutate`",
        ),
        (
            "Flawed review tasks flagged by the audit",
            f"{flagged} of {len(review)}",
            "`python -m gauntlet audit --root review/flawed`",
        ),
    ]
    for cfg, d in load("difficulty").items():
        rows.append(
            (
                f"{label(cfg)}: attempts passed",
                f"{d['passes']} of {d['attempts']} (mean pass@1 {d['mean_pass_at_1']:.2f}; tasks: "
                f"{d['tasks_easy']} easy, {d['tasks_mixed']} mixed, {d['tasks_hard']} hard)",
                "`python scripts/difficulty.py`",
            )
        )
    rows.append(
        (
            "Machine for the seed, automatic-mutant and agent rows",
            "Apple silicon (macOS), committed at 8e24cfb",
            "`git show --stat 8e24cfb -- results/`",
        )
    )
    perf = load("performance")
    for p in perf["measurements"]:
        rows.append((p["what"], p["result"], "`python scripts/performance.py`"))
    rows.append(("Machine for the timing rows", perf["machine"], "`python scripts/performance.py`"))
    return "| result | value | command |\n|---|---|---|\n" + "\n".join(
        f"| {a} | {b} | {c} |" for a, b, c in rows
    )


def hardest() -> str:
    """The five tasks with the lowest pass@1, longest median time first among equals."""
    out = ["| agent | task | pass@1 | attempts | median seconds |", "|---|---|---|---|---|"]
    for cfg, d in load("difficulty").items():
        rows = sorted(
            d["tasks"].items(), key=lambda kv: (kv[1]["pass_at_1"], -kv[1]["median_wall_seconds"])
        )
        out += [
            f"| {label(cfg)} | {tid} | {v['pass_at_1']:.2f} | {v['attempts']} "
            f"| {v['median_wall_seconds']:.0f} |"
            for tid, v in rows[:5]
        ]
    return "\n".join(out)


def application() -> str:
    """One-paragraph summary. The numbers come from results, the sentences do not change."""
    tot, auto = load("validate")["totals"], load("automutate").values()
    review = load("review_audit")["tasks"].values()
    runs = load("difficulty")
    opus = next(d for cfg, d in runs.items() if "opus" in cfg)
    haiku = next((d for cfg, d in runs.items() if "haiku" in cfg), None)
    small = (
        f" and Claude Haiku 5.5 passed {haiku['passes']} of {haiku['attempts']}" if haiku else ""
    )
    survivors = sum(x["graded"] - x["killed"] for x in auto)
    text = f"""mle-gauntlet (https://github.com/aloo7/mle-gauntlet, MIT)

An open source suite of {tot["tasks"]} ML engineering tasks in {camps()} camps: inference, \
evaluation, data, retrieval, MLOps, compression and GPU/kernel work. I designed it \
around one question: how do you know that a PASS means something?

Each task has a spec, a broken starter, a reference, at least one correct solution \
written another way, and planted bugs. The grader must accept every correct solution and \
kill every bug, and a check that catches nothing fails the build. Current result: \
{tot["killed"]} of {tot["mutants"]} planted bugs killed, {tot["alternates_accepted"]} of \
{tot["alternates"]} alternates accepted. Truth comes from exact arithmetic, brute force \
or closed forms, never from the reference. Automatic one-token edits of the {len(auto)} \
CPU references (all but the Triton kernel) left {survivors} survivors, and each one has a \
written explanation.

Review work: five deliberately broken tasks (loose grader, impossible tolerance, hidden \
requirement, flaky check, wrong reference). The audit flags \
{sum(r["errors"] > 0 for r in review)} of {len(review)} without being told where to \
look, and REVIEWS.md has the fix for each.

Measurement, reported as measured: Claude Opus 5.5 passed {opus["passes"]} of \
{opus["attempts"]} attempts{small}. So the tasks are labelled easy for Opus, and \
DIFFICULTY.md explains why fully specified tasks no longer separate frontier agents and \
what would.

How I work: I write the brief, the gates and the failure criteria, coding agents write \
most of the code, and scripts decide what is accepted. HOW_I_WORK.md says who did what, \
including the mistakes."""
    assert len(text) < 1800, len(text)
    return f"```text\n{text}\n```"


CAMP_NAMES = {
    "inference": "Inference",
    "evaluation": "Evaluation",
    "data": "Data",
    "retrieval": "Retrieval",
    "mlops": "MLOps",
    "compression": "Compression",
    "kernel": "GPU / kernel (checked on CPU)",
}


def camps() -> int:
    return len({t.camp for t in discover()})


def hero() -> str:
    tot, auto = load("validate")["totals"], load("automutate").values()
    graded, killed = sum(x["graded"] for x in auto), sum(x["killed"] for x in auto)
    opus = next(d for cfg, d in load("difficulty").items() if "opus" in cfg)
    cells = [
        (f"{tot['killed']} / {tot['mutants']}", "planted bugs killed"),
        (f"{tot['alternates_accepted']} / {tot['alternates']}", "correct alternates accepted"),
        (f"{tot['tasks']} tasks", f"in {camps()} camps"),
        (f"{killed} / {graded}", f"automatic mutants killed on {len(auto)} CPU tasks"),
        (f"{opus['passes']} / {opus['attempts']}", "attempts passed by Claude Opus 5.5"),
    ]
    return " · ".join(f"**{a}** {b}" for a, b in cells)


def camp_table() -> str:
    val = {t["id"]: t for t in load("validate")["tasks"]}
    out = ["| camp | tasks | what they cover | planted bugs killed |", "|---|---|---|---|"]
    for camp, name in CAMP_NAMES.items():
        tasks = [t for t in discover() if t.camp == camp]
        if not tasks:
            continue
        links = ", ".join(f"[{t.id}](tasks/{t.id}/TASK.md)" for t in tasks)
        topics = "; ".join(dict.fromkeys(t.topic for t in tasks))
        ran = [val[t.id] for t in tasks if not val[t.id]["skipped"]]
        bugs = f"{sum(v['killed'] for v in ran)} of {sum(v['mutants'] for v in ran)}"
        out.append(f"| {name} | {links} | {topics} | {bugs} |")
    return "\n".join(out)


def picture(name: str, alt: str) -> str:
    alt = alt.replace('"', "'")
    return (
        "<picture>\n"
        f'  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/{name}-dark.svg">\n'
        f'  <img alt="{alt}" src="docs/figures/{name}-light.svg">\n'
        "</picture>"
    )


def fig_mutants() -> str:
    v = load("validate")
    tot, tasks = v["totals"], [t for t in v["tasks"] if not t["skipped"]]
    big = max(tasks, key=lambda t: t["mutants"])
    return picture(
        "mutants",
        f"Bar chart of planted bugs per task for {len(tasks)} tasks. All {tot['killed']} of "
        f"{tot['mutants']} are killed. {tot['mutants_passing_obvious_check']} of them get past "
        f"every check marked obvious and are caught only by a deeper check. The task with the "
        f"most planted bugs is {big['id']} with {big['mutants']}.",
    )


def fig_agents() -> str:
    diff = load("difficulty")
    summary = "; ".join(
        f"{label(cfg)}: {d['passes']} of {d['attempts']}" for cfg, d in diff.items()
    )
    ids = {tid for d in diff.values() for tid in d["tasks"]}
    split = sorted(
        tid
        for tid in ids
        if len({d["tasks"][tid]["pass_at_1"] for d in diff.values() if tid in d["tasks"]}) > 1
    )
    return picture(
        "agents",
        f"Dot plot of pass@1 per task with 95% Wilson intervals. Attempts passed: {summary}. "
        f"The agents differ only on {', '.join(split) or 'no task'}; elsewhere every agent "
        "passed every attempt, and the intervals are wide because attempts are few.",
    )


def fig_performance() -> str:
    perf = load("performance")
    parts = [f"{m['what']}: {m['result']}" for m in perf["measurements"][:5]]
    return picture(
        "performance",
        "Dot plot on a log scale of four reference solutions against naive baselines, measured "
        f"on {perf['machine']}. " + ". ".join(parts) + ".",
    )


def fig_automutate() -> str:
    auto, triage = load("automutate").values(), load("automutate_triage").values()
    graded, killed = sum(x["graded"] for x in auto), sum(x["killed"] for x in auto)
    counts: dict[str, int] = {}
    for entries in triage:
        for e in entries:
            counts[e["category"]] = counts.get(e["category"], 0) + 1
    reasons = "; ".join(f"{n} {c}" for c, n in sorted(counts.items(), key=lambda kv: -kv[1]))
    return picture(
        "automutate",
        f"Bar chart: {killed} of {graded} automatic single-edit mutants of the {len(auto)} CPU "
        "references are "
        f"killed. The {graded - killed} survivors, by reason: {reasons}.",
    )


def findings() -> str:
    """Findings as a short report. Sentences fixed, numbers from results."""
    diff, tot = load("difficulty"), load("validate")["totals"]
    rows = []
    for cfg, d in diff.items():
        n = sorted({r["attempts"] for r in d["tasks"].values()})
        per = f"{n[0]}" if len(n) == 1 else f"{n[0]} to {n[-1]}"
        rows.append(
            f"| {label(cfg)} | {len(d['tasks'])} | {per} | {d['passes']} of {d['attempts']} "
            f"| {d['tasks_easy']} / {d['tasks_mixed']} / {d['tasks_hard']} |"
        )
    hard = [
        (cfg, tid, r)
        for cfg, d in diff.items()
        for tid, r in d["tasks"].items()
        if r["passes"] < r["attempts"]
    ]
    misses = "; ".join(
        f"{label(cfg)} on {tid}: {r['passes']} of {r['attempts']}, failing "
        + ", ".join(f"`{c}`" for c in r["failed_checks"])
        for cfg, tid, r in hard
    )
    opus = next(d for cfg, d in diff.items() if "opus" in cfg)
    first = next(iter(opus["tasks"].values()))
    lo, hi = first["wilson_95"]
    ids = {tid for d in diff.values() for tid in d["tasks"]}
    split = [
        tid
        for tid in ids
        if len({d["tasks"][tid]["pass_at_1"] for d in diff.values() if tid in d["tasks"]}) > 1
    ]
    return "\n".join(
        [
            "**Question.** Once a task is fully specified and its grader has killed every "
            "planted bug, does it still separate frontier coding agents?",
            "",
            f"**Method.** {tot['tasks']} tasks, graders checked on {tot['mutants']} planted bugs "
            f"and {tot['alternates']} alternate solutions. Each agent got `TASK.md` and "
            "`starter.py` in a fresh sandbox, after a probe confirmed it could not read the "
            "reference, grader or mutants. Pass@1 per task with a 95% Wilson interval. Only valid "
            "attempts count: attempts that hit a network error or ran before the task last "
            "changed are excluded and listed in `results/DIFFICULTY.md` (each of those passed the "
            "grader of its day or gave no answer), and the one failed Opus attempt "
            "passed once a harness bug was fixed and it was graded again (case study 6).",
            "",
            "| agent and model | tasks | attempts per task | attempts passed "
            "| tasks easy / mixed / hard |",
            "|---|---|---|---|---|",
            *rows,
            "",
            f"**Findings.** The tasks barely separate these agents: {len(split)} of {len(ids)} "
            f"tasks produced any difference. Every miss: {misses or 'none'}. "
            "The adversary that did separate was the harness itself: three fresh reviewer agents "
            "forged a PASS before the verdict channel was hardened (case study 7).",
            "",
            f"**Limitations.** With {first['attempts']} attempts, a perfect score only bounds "
            "pass@1 to "
            f"[{lo:.2f}, {hi:.2f}]. The measured models also helped write the suite, so they are "
            "not independent of it. The agent runner uses the macOS sandbox. Difficulty labels "
            "in `task.toml` are the author's prior and were not recalibrated after measurement.",
        ]
    )


BLOCKS: dict[str, Callable[[], str]] = {
    "hero": hero,
    "camps": camp_table,
    "fig_mutants": fig_mutants,
    "fig_agents": fig_agents,
    "fig_performance": fig_performance,
    "fig_automutate": fig_automutate,
    "findings": findings,
    "validate": validate_block,
    "tasks": task_table,
    "headline": headline,
    "hardest": hardest,
    "application": application,
}


def render(text: str) -> str:
    for name, fn in BLOCKS.items():
        pat = re.compile(rf"(<!-- begin:{name} -->\n).*?(<!-- end:{name} -->)", re.S)
        if pat.search(text):
            parts = pat.split(text, maxsplit=1)  # before, begin marker, end marker, after
            text = f"{parts[0]}{parts[1]}{fn()}\n{parts[2]}{parts[3]}"
    return text


def main() -> int:
    stale = 0
    for name in ("README.md", "EVIDENCE_REPORT.md"):
        path = ROOT / name
        if not path.exists():
            continue
        old = path.read_text(encoding="utf-8")
        new = render(old)
        if "--check" in sys.argv:
            if old != new:
                print(f"{name} is out of date: run python scripts/render_docs.py")
                stale = 1
        else:
            path.write_text(new, encoding="utf-8")
    return stale


if __name__ == "__main__":
    raise SystemExit(main())
