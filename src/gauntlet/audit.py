"""Find broken tasks automatically: loose graders, tight tolerances, flakiness, spec gaps.

Dynamic detectors run the grader. Static detectors read the source. Every finding carries the
evidence a reviewer needs to agree or disagree with it.
"""

from __future__ import annotations

import ast
import builtins
import re
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from gauntlet.runner import Graded, run_grader, validate_task
from gauntlet.spec import Task

# A tolerance is saturated when the reference itself uses more than this share of it.
SATURATION = 0.5


@dataclass(frozen=True)
class Finding:
    """One defect. severity: error (the task must not ship) or warning (a reviewer must look)."""

    task: str
    detector: str
    severity: str
    evidence: str


def dynamic_findings(task: Task, seeds: int = 10, repeats: int = 5) -> Iterator[Finding]:
    """Run the grader: validity, seed sweep, repeated runs, tolerance headroom."""
    rep = validate_task(task)
    if rep.skipped:
        return
    for p in rep.problems:
        kind = "invalid"
        for prefix, name in (
            ("mutant", "surviving-mutant" if "survives" in p else "bad-mutant"),
            ("reference", "reference-fails"),
            ("starter", "starter"),
            ("alternate", "correct-solution-fails"),
            ("dead check", "dead-check"),
        ):
            if p.startswith(prefix):
                kind = name
        yield Finding(task.id, kind, "error", p)

    assert rep.reference is not None
    correct = [task.reference, *task.alternates]
    if rep.reference.passed:
        failed: dict[str, list[str]] = {}
        for s in range(1, seeds):
            for g in run_grader(task.grader, correct, seed_offset=s).graded:
                for name in g.failed_checks or (["load"] if g.load_error else []):
                    failed.setdefault(f"{g.path.stem}: {name}", []).append(str(s))
        for what, where in failed.items():
            yield Finding(
                task.id,
                "seed-sweep",
                "error",
                f"{what} fails for seed offsets {', '.join(where)} of 1 to {seeds - 1}",
            )

    runs = [
        run_grader(
            task.grader,
            [task.reference, *task.mutants],
            reseed=None if i == 0 else 7919 * i,
            extra_env={"PYTHONHASHSEED": str(i)},
        ).graded
        for i in range(repeats)
    ]
    for column in zip(*runs, strict=True):
        yield from _flaky(task, column)

    for c in rep.reference.checks:
        if c.passed and c.headroom > SATURATION:
            yield Finding(
                task.id,
                "tolerance-saturated",
                "warning",
                f"{c.name}: the reference uses {c.headroom:.0%} of the allowed error",
            )


def _flaky(task: Task, column: tuple[Graded, ...]) -> Iterator[Finding]:
    names = [c.name for c in column[0].checks]
    for name in names:
        seen = [next((c.status for c in g.checks if c.name == name), "missing") for g in column]
        if len({s == "pass" for s in seen}) > 1:
            yield Finding(
                task.id,
                "flaky-check",
                "error",
                f"{name} on {column[0].path.stem}: {', '.join(seen)} in {len(seen)} runs",
            )


# Names a grader may use on the solution without the spec spelling them out.
_PLAIN = re.compile(r"^__.*__$")


def static_findings(task: Task) -> Iterator[Finding]:
    """Read the grader and the spec side by side."""
    spec = task.spec_path.read_text(encoding="utf-8")
    src = task.grader.read_text(encoding="utf-8")
    tree = ast.parse(src)
    yield from _independence(task, tree, src)
    yield from _seeding(task, tree)
    yield from _below_precision(task, tree)

    tags = {
        r.strip()
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "check"
        for k in node.keywords
        if k.arg == "req" and isinstance(k.value, ast.Constant)
        for r in str(k.value.value).split(",")
    }
    stated = set(re.findall(r"\*\*(R\d+)\b", spec))
    for r in sorted(tags - stated):
        yield Finding(task.id, "spec-mismatch", "error", f"checks cite {r}, not in TASK.md")
    for r in sorted(stated - tags):
        yield Finding(task.id, "spec-mismatch", "error", f"TASK.md states {r}, no check covers it")

    for name, where in sorted(_solution_names(tree).items()):
        if not re.search(rf"\b{re.escape(name)}\b", spec):
            yield Finding(
                task.id,
                "spec-mismatch",
                "error",
                f"the grader uses `{name}` (line {where}) and TASK.md never mentions it",
            )
    for exc, where in sorted(_expected_exceptions(tree).items()):
        if exc not in spec:
            yield Finding(
                task.id,
                "spec-mismatch",
                "error",
                f"the grader requires {exc} (line {where}) and TASK.md never mentions it",
            )
    spec_numbers = {float(x) for x in re.findall(r"\d+(?:\.\d+)?(?:[eE][-+]?\d+)?", spec)}
    for value, where in sorted(_tolerances(tree).items()):
        if value not in spec_numbers and value > 1e-300:
            yield Finding(
                task.id,
                "unstated-tolerance",
                "warning",
                f"tolerance {value:g} (grader line {where}) does not appear in TASK.md",
            )


def _below_precision(task: Task, tree: ast.AST) -> Iterator[Finding]:
    """A relative tolerance near one ulp with no absolute slack rejects a reordered sum."""
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and getattr(node.func, "id", "") == "close"):
            continue
        tol = {
            k.arg: k.value.value
            for k in node.keywords
            if k.arg in ("rtol", "atol") and isinstance(k.value, ast.Constant)
        }
        rtol, atol = tol.get("rtol", 0.0), tol.get("atol", 0.0)
        if isinstance(rtol, float) and 0 < rtol < 1e-15 and not atol:
            yield Finding(
                task.id,
                "tolerance-below-precision",
                "error",
                f"line {node.lineno}: rtol {rtol:g} is within a few ulp of float64",
            )


def _independence(task: Task, tree: ast.AST, src: str) -> Iterator[Finding]:
    for node in ast.walk(tree):
        mods = (
            [n.name for n in node.names]
            if isinstance(node, ast.Import)
            else [node.module or ""]
            if isinstance(node, ast.ImportFrom)
            else []
        )
        if any(m.split(".")[0] == "reference" for m in mods):
            yield Finding(task.id, "circular-grader", "error", "the grader imports the reference")
            return
    if "reference.py" in src:
        yield Finding(task.id, "circular-grader", "error", "the grader reads reference.py")


_UNSEEDED = {"rand", "randn", "randint", "normal", "uniform", "choice", "shuffle", "permutation"}


def _dotted(node: ast.AST) -> str:
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
    return ".".join(reversed(parts))


def _seeding(task: Task, tree: ast.AST) -> Iterator[Finding]:
    modules: set[str] = set()
    seeded: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(a.asname or a.name for a in node.names)
        if isinstance(node, ast.Call) and node.args:
            head, _, tail = _dotted(node.func).rpartition(".")
            if tail in ("seed", "manual_seed"):
                seeded.add(head)
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        name = _dotted(node.func)
        head, _, tail = name.rpartition(".")
        bad = ""
        if tail == "default_rng" and not node.args:
            bad = f"{name}() without a seed"
        elif (
            head in ("np.random", "numpy.random", "random", "torch")
            and tail in (_UNSEEDED | {"random", "sample"})
            # A task about global generators seeds them itself. A local called `random` is not
            # the module. Repeated runs (flaky-check) still catch a draw made before its seed.
            and head not in seeded
            and not (head == "random" and "random" not in modules)
        ):
            bad = f"{name}() draws from global state"
        elif any(
            _dotted(a.func) in ("time.time", "time.time_ns", "os.getpid")
            for a in ast.walk(node)
            if isinstance(a, ast.Call) and a is not node and tail in ("default_rng", "seed")
        ):
            bad = f"{name}() seeded from the clock"
        if bad:
            yield Finding(task.id, "unseeded-randomness", "error", f"line {node.lineno}: {bad}")


def _solution_names(tree: ast.AST) -> dict[str, int]:
    """Attributes read from `sol`, and keyword names passed to calls on `sol`."""
    out: dict[str, int] = {}
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id in ("sol", "solution")
            and not _PLAIN.match(node.attr)
        ):
            out.setdefault(node.attr, node.lineno)
        if isinstance(node, ast.Call):
            on_sol = any(
                isinstance(n, ast.Name) and n.id in ("sol", "solution") for n in ast.walk(node.func)
            )
            if on_sol:
                for k in node.keywords:
                    if k.arg:
                        out.setdefault(k.arg, node.lineno)
    return out


def _expected_exceptions(tree: ast.AST) -> dict[str, int]:
    out: dict[str, int] = {}
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and getattr(node.func, "id", getattr(node.func, "attr", "")) == "raises"
            and node.args
        ):
            first = node.args[0]
            for e in first.elts if isinstance(first, ast.Tuple) else [first]:
                # Skip variables and exception classes that the grader itself defines and throws.
                if isinstance(e, ast.Name) and hasattr(builtins, e.id):
                    out.setdefault(e.id, node.lineno)
    return out


def _tolerances(tree: ast.AST) -> dict[float, int]:
    out: dict[float, int] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            for k in node.keywords:
                if (
                    k.arg in ("rtol", "atol")
                    and isinstance(k.value, ast.Constant)
                    and isinstance(k.value.value, float)
                    and k.value.value
                ):
                    out.setdefault(k.value.value, node.lineno)
    return out


def audit_task(task: Task, seeds: int = 10, repeats: int = 5) -> list[Finding]:
    return [*static_findings(task), *dynamic_findings(task, seeds, repeats)]


def audit_json(findings: dict[str, list[Finding]], seeds: int, repeats: int) -> dict[str, Any]:
    return {
        "seeds": seeds,
        "repeats": repeats,
        "tasks": {
            t: {
                "errors": sum(f.severity == "error" for f in fs),
                "warnings": sum(f.severity == "warning" for f in fs),
                "detectors": sorted({f.detector for f in fs if f.severity == "error"}),
                "findings": [asdict(f) for f in fs],
            }
            for t, fs in findings.items()
        },
    }


def audit_text(findings: dict[str, list[Finding]]) -> str:
    rows = []
    for t, fs in findings.items():
        errors = [f for f in fs if f.severity == "error"]
        rows.append(f"{t:<30}{'FLAWED' if errors else 'clean'}")
        rows.extend(f"    {f.severity:<8}{f.detector:<26}{f.evidence}" for f in fs)
    bad = sum(any(f.severity == "error" for f in fs) for fs in findings.values())
    rows.append(f"{bad} of {len(findings)} tasks flagged with at least one error")
    return "\n".join(rows)


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + "\n", encoding="utf-8")
