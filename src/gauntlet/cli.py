"""Command line entry point: python -m gauntlet <command>."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from gauntlet import report
from gauntlet.runner import run_grader, validate_all
from gauntlet.spec import discover, repo_root


def _validate(a: argparse.Namespace) -> int:
    t0 = time.perf_counter()
    root = Path(a.root) if a.root else None
    reports = validate_all(discover(root, a.task or None), a.jobs)
    wall = time.perf_counter() - t0
    print(report.validate_table(reports))
    print(f"wall time {wall:.1f} s")
    if a.write:
        base = repo_root()
        report.write_json(base / "results" / "validate.json", report.validate_json(reports, wall))
        (base / "MUTATION_REPORT.md").write_text(report.mutation_report(reports), encoding="utf-8")
        table = report.validate_table(reports)
        (base / "results" / "validate.txt").write_text(table + "\n", encoding="utf-8")
    return 1 if any(not r.ok and not r.skipped for r in reports) else 0


def _grade(a: argparse.Namespace) -> int:
    task = discover(Path(a.root) if a.root else None, [a.task])[0]
    run = run_grader(task.grader, [Path(a.solution).resolve()])
    g = run.graded[0]
    if g.load_error:
        print(f"LOAD ERROR: {g.load_error}")
    for c in g.checks:
        print(f"{c.status.upper():<8}{c.name:<44}{c.message}")
    print("PASS" if g.passed else "FAIL")
    return 0 if g.passed else 1


def _list(a: argparse.Namespace) -> int:
    for t in discover():
        gpu = " [gpu]" if t.requires_gpu else ""
        print(f"{t.id:<22}{t.camp:<13}{t.difficulty:<10}{t.expert_minutes:>4} min  {t.title}{gpu}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="gauntlet")
    sub = p.add_subparsers(dest="cmd", required=True)

    v = sub.add_parser("validate", help="reference passes, starter fails, every mutant dies")
    v.add_argument("task", nargs="*")
    v.add_argument("--root")
    v.add_argument("--jobs", type=int)
    v.add_argument("--write", action="store_true", help="write results/ and MUTATION_REPORT.md")
    v.set_defaults(fn=_validate)

    g = sub.add_parser("grade", help="grade one solution file")
    g.add_argument("task")
    g.add_argument("solution")
    g.add_argument("--root")
    g.set_defaults(fn=_grade)

    ls = sub.add_parser("list", help="list tasks")
    ls.set_defaults(fn=_list)
    return p


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv if argv is not None else sys.argv[1:])
    return int(a.fn(a))
