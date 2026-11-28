"""Command line entry point: python -m gauntlet <command>."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from gauntlet import agents, audit, automutate, report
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


def _audit(a: argparse.Namespace) -> int:
    found = {
        t.id: audit.audit_task(t, a.seeds, a.repeats)
        for t in discover(Path(a.root) if a.root else None, a.task or None)
    }
    text = audit.audit_text(found)
    print(text)
    if a.out:
        base = repo_root() / "results" / a.out
        report.write_json(base.with_suffix(".json"), audit.audit_json(found, a.seeds, a.repeats))
        audit.write_text(base.with_suffix(".txt"), text)
    return 1 if any(f.severity == "error" for fs in found.values() for f in fs) else 0


def _automutate(a: argparse.Namespace) -> int:
    out = repo_root() / "results" / "automutate.json"
    data = json.loads(out.read_text(encoding="utf-8")) if a.write and out.exists() else {}
    for t in discover(Path(a.root) if a.root else None, a.task or None):
        if t.requires_gpu:
            continue
        n, left = automutate.survivors(t, a.limit)
        print(f"{t.id:<22}{n - len(left)}/{n} killed")
        for m in left:
            print(f"    line {m.line}: {m.edit}")
        data[t.id] = {
            "graded": n,
            "killed": n - len(left),
            "survivors": [{"line": m.line, "edit": m.edit} for m in left],
        }
        if a.write:
            report.write_json(out, dict(sorted(data.items())))
    return 0


def _agent_eval(a: argparse.Namespace) -> int:
    if a.regrade:
        base = repo_root() / "results" / "agent_runs"
        changed, stale = agents.regrade(discover(None, a.task or None), base)
        print(f"{changed} grades changed, {len(stale)} attempts are stale")
        print("\n".join(stale))
        return 1 if stale else 0
    cfg = agents.Config(
        agent=a.agent,
        model=a.model,
        venv=Path(a.venv).expanduser().resolve(),
        timeout_s=a.timeout,
        attempt_cap_usd=a.attempt_cap,
        effort=a.effort,
    )
    tasks = [t for t in discover(None, a.task or None) if not t.requires_gpu]
    base = repo_root() / "results" / "agent_runs"
    n, stop = agents.run(cfg, tasks, a.k, a.cap, a.jobs, base)
    print(f"{n} attempts, {agents.spent(agents.load_rows(base)):.2f} USD recorded so far")
    if stop:
        print(f"stopped: {stop}")
    return 1 if stop else 0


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

    u = sub.add_parser("audit", help="look for broken tasks")
    u.add_argument("task", nargs="*")
    u.add_argument("--root")
    u.add_argument("--seeds", type=int, default=10)
    u.add_argument("--repeats", type=int, default=5)
    u.add_argument("--out", help="write results/<name>.json and .txt")
    u.set_defaults(fn=_audit)

    m = sub.add_parser("automutate", help="grade mechanical edits of each reference")
    m.add_argument("task", nargs="*")
    m.add_argument("--root")
    m.add_argument("--limit", type=int, default=60)
    m.add_argument("--write", action="store_true")
    m.set_defaults(fn=_automutate)

    e = sub.add_parser("agent-eval", help="run a coding agent on each task and grade it")
    e.add_argument("task", nargs="*")
    e.add_argument("--agent", choices=["claude", "codex"], default="claude")
    e.add_argument("--model", default="claude-opus-5-5")
    e.add_argument("--effort", default="")
    e.add_argument("-k", type=int, default=3, help="attempts per task")
    e.add_argument("--cap", type=float, default=60.0, help="total spend cap in USD")
    e.add_argument("--attempt-cap", type=float, default=2.0, help="spend cap per attempt in USD")
    e.add_argument("--timeout", type=float, default=1500.0, help="seconds per attempt")
    e.add_argument("--jobs", type=int, default=2)
    e.add_argument("--venv", default="~/.cache/gauntlet-agent-venv")
    e.add_argument("--regrade", action="store_true", help="grade saved solutions again")
    e.set_defaults(fn=_agent_eval)

    ls = sub.add_parser("list", help="list tasks")
    ls.set_defaults(fn=_list)
    return p


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv if argv is not None else sys.argv[1:])
    return int(a.fn(a))
