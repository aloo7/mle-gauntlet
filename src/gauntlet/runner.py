"""Run worker processes and collect results."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from gauntlet.spec import Task

THREAD_ENV = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "PYTHONHASHSEED": "0",
    "PYTHONDONTWRITEBYTECODE": "1",
    "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
}


@dataclass(frozen=True)
class CheckInfo:
    name: str
    req: str
    proves: str
    obvious: bool


@dataclass(frozen=True)
class CheckResult:
    name: str
    status: str
    message: str
    seconds: float
    headroom: float = 0.0

    @property
    def passed(self) -> bool:
        return self.status == "pass"


@dataclass(frozen=True)
class Graded:
    """Result of grading one solution file."""

    path: Path
    load_error: str
    checks: tuple[CheckResult, ...]

    @property
    def passed(self) -> bool:
        return not self.load_error and bool(self.checks) and all(c.passed for c in self.checks)

    @property
    def tampered(self) -> bool:
        return any(c.status == "tamper" for c in self.checks)

    @property
    def failed_checks(self) -> list[str]:
        return [c.name for c in self.checks if not c.passed]


@dataclass(frozen=True)
class GradeRun:
    infos: tuple[CheckInfo, ...]
    graded: tuple[Graded, ...]


@dataclass
class TaskReport:
    """Everything `validate` learns about one task."""

    task: Task
    infos: tuple[CheckInfo, ...] = ()
    reference: Graded | None = None
    starter: Graded | None = None
    mutants: list[Graded] = field(default_factory=list)
    alternates: list[Graded] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)
    skipped: str = ""
    seconds: float = 0.0

    @property
    def killed(self) -> list[Graded]:
        return [m for m in self.mutants if not m.passed and not m.load_error and not m.tampered]

    @property
    def ok(self) -> bool:
        return not self.skipped and not self.problems


def run_grader(
    grader: Path,
    solutions: list[Path],
    *,
    seed_offset: int | None = None,
    reseed: int | None = None,
    timeout_s: float = 240.0,
    fail_fast: bool = False,
    extra_env: dict[str, str] | None = None,
) -> GradeRun:
    """Grade `solutions` in one fresh process. A dead worker fails every solution in the job.

    With `seed_offset=None` the worker inherits GAUNTLET_SEED_OFFSET from the environment.
    """
    if seed_offset is not None:
        extra_env = {"GAUNTLET_SEED_OFFSET": str(seed_offset), **(extra_env or {})}
    with tempfile.TemporaryDirectory(prefix="gauntlet-") as tmp:
        job, out = Path(tmp) / "job.json", Path(tmp) / "out.json"
        job.write_text(
            json.dumps(
                {
                    "grader": str(grader.resolve()),
                    "solutions": [str(p.resolve()) for p in solutions],
                    "reseed": reseed,
                    "fail_fast": fail_fast,
                }
            ),
            encoding="utf-8",
        )
        env = {**os.environ, **THREAD_ENV}
        env.update(extra_env or {})
        proc = subprocess.Popen(
            [sys.executable, "-m", "gauntlet.worker", str(job), str(out)],
            env=env,
            cwd=tmp,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        try:
            _, err = proc.communicate(timeout=timeout_s)
            why = f"worker exited with code {proc.returncode} and wrote no result: {err[-300:]}"
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.communicate()
            why = f"worker exceeded {timeout_s:g} s"
        if not out.exists():
            if len(solutions) > 1:
                # One solution took the process down. Grade each alone so the others keep theirs.
                runs = [
                    run_grader(
                        grader,
                        [p],
                        seed_offset=seed_offset,
                        reseed=reseed,
                        timeout_s=timeout_s,
                        fail_fast=fail_fast,
                        extra_env=extra_env,
                    )
                    for p in solutions
                ]
                infos = next((r.infos for r in runs if r.infos), ())
                return GradeRun(infos, tuple(g for r in runs for g in r.graded))
            return GradeRun((), tuple(Graded(p, why, ()) for p in solutions))
        data = json.loads(out.read_text(encoding="utf-8"))
    infos = tuple(CheckInfo(**c) for c in data["checks"])
    graded = tuple(
        Graded(
            Path(r["path"]),
            r["load_error"],
            tuple(CheckResult(**c) for c in r["checks"]),
        )
        for r in data["results"]
    )
    return GradeRun(infos, graded)


def gpu_available() -> bool:
    """True when CUDA is present, or when Triton's CPU interpreter was requested."""
    if os.environ.get("TRITON_INTERPRET") == "1":
        return True
    import torch

    return bool(torch.cuda.is_available())


def validate_task(task: Task) -> TaskReport:
    """Grade reference, starter, mutants and alternates, and list everything that is wrong."""
    import time

    rep = TaskReport(task)
    if task.requires_gpu and not gpu_available():
        rep.skipped = "requires_gpu"
        return rep
    t0 = time.perf_counter()
    paths = [task.reference, task.starter, *task.mutants, *task.alternates]
    run = run_grader(task.grader, paths)
    rep.seconds = time.perf_counter() - t0
    rep.infos = run.infos
    n_mut = len(task.mutants)
    rep.reference, rep.starter = run.graded[0], run.graded[1]
    rep.mutants = list(run.graded[2 : 2 + n_mut])
    rep.alternates = list(run.graded[2 + n_mut :])
    _find_problems(rep)
    return rep


def _first_failure(g: Graded) -> str:
    if g.load_error:
        return g.load_error
    bad = [c for c in g.checks if not c.passed]
    return f"{bad[0].name}: {bad[0].message}" if bad else "no checks ran"


def _find_problems(rep: TaskReport) -> None:
    assert rep.reference is not None
    assert rep.starter is not None
    p = rep.problems
    if not rep.reference.passed:
        p.append(f"reference fails ({_first_failure(rep.reference)})")
    if rep.starter.load_error:
        p.append(f"starter does not load ({rep.starter.load_error})")
    elif rep.starter.passed:
        p.append("starter passes")
    if len(rep.mutants) < 4:
        p.append(f"only {len(rep.mutants)} mutants (need 4)")
    for m in rep.mutants:
        if m.load_error:
            p.append(f"mutant {m.path.stem} does not load ({m.load_error})")
        elif m.tampered:
            p.append(f"mutant {m.path.stem} was failed by the tamper guard, which is not a kill")
        elif m.passed:
            p.append(f"mutant {m.path.stem} survives")
        elif not any(c.passed for c in m.checks):
            p.append(f"mutant {m.path.stem} fails every check (not a plausible bug)")
    if not rep.alternates:
        p.append("no alternate correct solution")
    for a in rep.alternates:
        if not a.passed:
            p.append(f"alternate {a.path.stem} fails ({_first_failure(a)})")
    if not any(i.obvious for i in rep.infos):
        p.append("no check is marked obvious")
    killers = {n for g in [*rep.mutants, rep.starter] for n in g.failed_checks}
    for i in rep.infos:
        if i.name not in killers:
            p.append(f"dead check {i.name} (fails no mutant and not the starter)")


def validate_all(tasks: list[Task], jobs: int | None = None) -> list[TaskReport]:
    """Validate tasks in parallel, then performance tasks alone so timing is not shared."""
    n = jobs or max(1, min(4, (os.cpu_count() or 2) - 1))
    shared = [t for t in tasks if "throughput" not in t.id]
    alone = [t for t in tasks if "throughput" in t.id]
    with ThreadPoolExecutor(max_workers=n) as ex:
        reports = {r.task.id: r for r in ex.map(validate_task, shared)}
    for t in alone:
        reports[t.id] = validate_task(t)
    return [reports[t.id] for t in tasks]
