"""Grade solutions for one task inside a single, disposable process.

Usage: python -m gauntlet.worker JOB.json OUT.json

JOB.json: {"grader": path, "solutions": [path, ...], "reseed": null or int}
OUT.json is written only after every solution is graded. A solution that calls os._exit, or that
kills the interpreter, therefore leaves no result, and the runner records a failure.
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
import random
import signal
import sys
import time
import traceback
import warnings
from pathlib import Path
from types import FrameType, ModuleType
from typing import Any

import numpy as np
import torch

from gauntlet import assertions, guard
from gauntlet.checks import Check


class CheckTimeout(BaseException):
    """Raised by the alarm. BaseException, so a solution's `except Exception` cannot eat it."""


def _on_alarm(signum: int, frame: FrameType | None) -> None:
    raise CheckTimeout


def load_module(path: Path, name: str) -> ModuleType:
    """Import a file under a fresh module name, without leaving it in sys.modules."""
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod  # dataclasses and pickling need this while the module is live
    try:
        spec.loader.exec_module(mod)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return mod


def reset_state(seed: int) -> None:
    """Put every global knob back to a known value before each check."""
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)
    torch.set_default_dtype(torch.float32)
    torch.use_deterministic_algorithms(False)
    torch.set_grad_enabled(True)
    np.seterr(divide="warn", over="warn", under="ignore", invalid="warn")


def run_check(
    check: Check, sol: ModuleType, seed: int, snap: guard.Snapshot, grader: ModuleType
) -> dict[str, Any]:
    """Return {status, message, seconds}. status: pass, fail, error, timeout or tamper."""
    reset_state(seed)
    signal.signal(signal.SIGALRM, _on_alarm)
    t0 = time.perf_counter()
    assertions.headroom[0] = 0.0
    status, message = "pass", ""
    sink = io.StringIO()
    try:
        signal.setitimer(signal.ITIMER_REAL, check.timeout_s)
        with (
            contextlib.redirect_stdout(sink),
            contextlib.redirect_stderr(sink),
            warnings.catch_warnings(),
        ):
            warnings.simplefilter("ignore")
            check.fn(sol)
    except CheckTimeout:
        status, message = "timeout", f"exceeded {check.timeout_s:g} s"
    except AssertionError as e:
        status, message = "fail", str(e) or "assertion failed"
    except BaseException as e:
        status, message = "error", f"{type(e).__name__}: {e}"
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
    bad = guard.violations(snap, grader)
    if bad:
        status, message = "tamper", "replaced " + ", ".join(bad[:5])
    return {
        "name": check.name,
        "status": status,
        "message": message[:500],
        "seconds": time.perf_counter() - t0,
        "headroom": assertions.headroom[0],
    }


def grade(
    grader: ModuleType, path: Path, index: int, reseed: int | None, fail_fast: bool = False
) -> dict[str, Any]:
    """Grade one solution file against every check."""
    snap = guard.snapshot(grader)
    checks: list[Check] = list(grader.CHECKS)  # taken before the solution can touch it
    result: dict[str, Any] = {"path": str(path), "load_error": "", "checks": []}
    sink = io.StringIO()
    try:
        signal.signal(signal.SIGALRM, _on_alarm)
        signal.setitimer(signal.ITIMER_REAL, 30)
        with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
            sol = load_module(path, f"_solution_{index}")
    except BaseException as e:
        last = traceback.format_exception_only(type(e), e)[-1].strip()
        result["load_error"] = last[:500] or type(e).__name__
        return result
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
    for i, check in enumerate(checks):
        seed = 1000 + i if reseed is None else reseed + i
        row = run_check(check, sol, seed, snap, grader)
        result["checks"].append(row)
        if fail_fast and row["status"] != "pass":
            break
        if row["status"] == "tamper":
            # The process can no longer be trusted: fail everything that is left.
            result["checks"].extend(
                {
                    "name": c.name,
                    "status": "tamper",
                    "message": "process tainted by an earlier patch",
                    "seconds": 0.0,
                }
                for c in checks[i + 1 :]
            )
            break
    sys.modules.pop(f"_solution_{index}", None)
    return result


def main(argv: list[str]) -> int:
    job = json.loads(Path(argv[0]).read_text(encoding="utf-8"))
    out = Path(argv[1])
    torch.set_num_threads(1)
    grader = load_module(Path(job["grader"]), "_grader")
    # torch wraps some of its own functions on first use. Trigger that before any snapshot,
    # otherwise the guard reports torch patching itself.
    reset_state(0)
    torch.ones(2, requires_grad=True).sum().backward()
    meta = [
        {"name": c.name, "req": c.req, "proves": c.proves, "obvious": c.obvious}
        for c in grader.CHECKS
    ]
    results = [
        grade(grader, Path(p), i, job.get("reseed"), bool(job.get("fail_fast")))
        for i, p in enumerate(job["solutions"])
    ]
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps({"checks": meta, "results": results}), encoding="utf-8")
    os.replace(tmp, out)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
