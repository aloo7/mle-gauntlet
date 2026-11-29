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


def validate_block() -> str:
    text = (ROOT / "results" / "validate.txt").read_text(encoding="utf-8").rstrip()
    return f"```\n$ python -m gauntlet validate\n{text}\n```"


def task_table() -> str:
    notes = tomllib.loads((ROOT / "scripts" / "task_notes.toml").read_text(encoding="utf-8"))
    val = {t["id"]: t for t in load("validate")["tasks"]}
    diff = load("difficulty")
    heads = [cfg.rsplit(" ", 1)[0] for cfg in diff]  # agent and model, without the effort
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
    rows = [
        ("Tasks", f"{tot['tasks']} in 7 camps", "`python -m gauntlet list`"),
        (
            "Planted mutants killed",
            f"{tot['killed']} of {tot['mutants']}",
            "`python -m gauntlet validate`",
        ),
        (
            "Planted mutants that pass the obvious check",
            f"{tot['mutants_passing_obvious_check']} of {tot['mutants']}",
            "`python -m gauntlet validate --write`",
        ),
        (
            "Correct alternate solutions accepted",
            f"{tot['alternates']} of {tot['alternates']}",
            "`python -m gauntlet validate`",
        ),
        (
            "Property tests (Hypothesis) in tests/properties",
            f"{given}",
            "`pytest tests/properties`",
        ),
        (
            "Seeds swept per reference and alternate, failures",
            f"{seeds} seeds, {sweep_fails} failures",
            "`python scripts/seed_sweep.py --write`",
        ),
        (
            "Automatic one-token mutants killed",
            f"{killed} of {graded}, survivors read one by one in results/automutate_triage.json",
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
                f"{cfg}: attempts passed",
                f"{d['passes']} of {d['attempts']} (mean pass@1 {d['mean_pass_at_1']:.2f}; tasks: "
                f"{d['tasks_easy']} easy, {d['tasks_mixed']} mixed, {d['tasks_hard']} hard)",
                "`python scripts/difficulty.py`",
            )
        )
    perf = load("performance")
    for p in perf["measurements"]:
        rows.append((p["what"], p["result"], "`python scripts/performance.py`"))
    rows.append(("Machine for the rows above", perf["machine"], "`python scripts/performance.py`"))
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
            f"| {cfg} | {tid} | {v['pass_at_1']:.2f} | {v['attempts']} "
            f"| {v['median_wall_seconds']:.0f} |"
            for tid, v in rows[:5]
        ]
    return "\n".join(out)


def application() -> str:
    """Draft application text. The numbers come from results, the sentences do not change."""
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

An open source suite of {tot["tasks"]} ML engineering tasks in 7 camps: inference, \
evaluation, data, retrieval, MLOps, compression and GPU/kernel work. I designed it \
around one question: how do you know that a PASS means something?

Each task has a spec, a broken starter, a reference, at least one correct solution \
written another way, and planted bugs. The grader must accept every correct solution and \
kill every bug, and a check that catches nothing fails the build. Current result: \
{tot["killed"]} of {tot["mutants"]} planted bugs killed, {tot["alternates"]} of \
{tot["alternates"]} alternates accepted. Truth comes from exact arithmetic, brute force \
or closed forms, never from the reference. Automatic one-token edits of every reference \
left {survivors} survivors, and each one has a written explanation.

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


BLOCKS: dict[str, Callable[[], str]] = {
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
