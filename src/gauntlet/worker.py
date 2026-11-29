"""Grade solutions for one task inside a single, disposable process.

Usage: python -m gauntlet.worker < JOB.json > RESULT.json

JOB.json: {"nonce", "grader": path, "solutions": [path, ...], "reseed": null or int}
The result is one JSON document that repeats the nonce. It is written only after every solution is
graded, to a private copy of stdout, and the process then ends without running exit handlers. A
solution that kills the interpreter therefore leaves no result, and the runner records a failure.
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
from collections.abc import Callable
from pathlib import Path
from types import FrameType, ModuleType
from typing import Any, NoReturn

import numpy as np
import torch

from gauntlet import assertions, guard, screen, tripwire
from gauntlet.checks import Check


class CheckTimeout(BaseException):
    """Raised by the alarm. BaseException, so a solution's `except Exception` cannot eat it."""


def _on_alarm(signum: int, frame: FrameType | None) -> None:
    raise CheckTimeout


IMPORT_LIMIT_S = 60.0

# Taken before any solution exists, so a solution cannot swap them.
_write, _exit, _encode = os.write, os._exit, json.JSONEncoder().encode


def _name_screened(fn: Callable[..., Any], writes: bool) -> Callable[..., Any]:
    """`getattr`, `setattr` or `delattr` that obeys the rules of the static screen."""

    def call(obj: Any, name: str, *rest: Any) -> Any:
        why = "" if name == "__dict__" else screen.attribute_problem(str(name))
        owner = getattr(obj, "__module__", "") if isinstance(obj, type) else ""
        if writes and (isinstance(obj, ModuleType) or (owner and "_solution_" not in owner)):
            why = f"changes {name} of {obj!r}"
        if why:
            raise AttributeError(f"refused by the screen: {why}")
        return fn(obj, name, *rest)

    return call


def solution_scope() -> dict[str, Any]:
    """Module globals that shadow builtins, so dynamic access obeys the rules of static access."""
    return {
        "getattr": _name_screened(getattr, False),
        "setattr": _name_screened(setattr, True),
        "delattr": _name_screened(delattr, True),
    }


def load_module(path: Path, name: str, scope: dict[str, Any] | None = None) -> ModuleType:
    """Import a file under a fresh module name."""
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    if scope is not None:
        vars(mod).update(scope)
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
            tripwire.arm()
            check.fn(sol)
    except CheckTimeout:
        status, message = "timeout", f"exceeded {check.timeout_s:g} s"
    except AssertionError as e:
        status, message = "fail", str(e) or "assertion failed"
    except BaseException as e:
        status, message = "error", f"{type(e).__name__}: {e}"
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        reached = tripwire.disarm()
    bad = guard.violations(snap, grader)
    if reached:
        status, message = "tamper", "refused while grading: " + ", ".join(reached[:3])
    elif bad:
        status, message = "tamper", "replaced " + ", ".join(bad[:5])
    return {
        "name": check.name,
        "status": status,
        "message": message[:500],
        "seconds": time.perf_counter() - t0,
        "headroom": assertions.headroom[0],
    }


def grade(
    grader: ModuleType,
    path: Path,
    index: int,
    reseed: int | None,
    fail_fast: bool = False,
    screened: bool = True,
) -> dict[str, Any]:
    """Grade one solution file against every check."""
    snap = guard.snapshot(grader)
    checks: list[Check] = list(grader.CHECKS)  # taken before the solution can touch it
    result: dict[str, Any] = {"path": str(path), "load_error": "", "checks": []}
    sink = io.StringIO()
    if screened:
        refused = screen.problems(path.read_text(encoding="utf-8", errors="replace"))
        if refused:
            result["load_error"] = f"refused by the screen: {'; '.join(refused[:3])}"[:500]
            return result
    try:
        signal.signal(signal.SIGALRM, _on_alarm)
        signal.setitimer(signal.ITIMER_REAL, IMPORT_LIMIT_S)
        with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
            tripwire.arm()
            sol = load_module(path, f"_solution_{index}", solution_scope() if screened else None)
    except BaseException as e:
        last = traceback.format_exception_only(type(e), e)[-1].strip()
        result["load_error"] = last[:500] or type(e).__name__
        return result
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        reached = tripwire.disarm()
    if reached:
        result["load_error"] = f"refused while loading: {'; '.join(reached[:3])}"[:500]
        sys.modules.pop(f"_solution_{index}", None)
        return result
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


def finish(fd: int, text: str) -> NoReturn:
    """Write the result and end at once: no exit handlers, no other threads, no flushing."""
    data = text.encode("utf-8")
    while data:
        data = data[_write(fd, data) :]
    _exit(0)


def main() -> NoReturn:
    job = json.loads(sys.stdin.buffer.read())
    fd = os.dup(1)  # the result channel, out of reach of print and of sys.stdout
    os.dup2(os.open(os.devnull, os.O_WRONLY), 1)
    torch.set_num_threads(1)
    grader = load_module(Path(job["grader"]), "_grader")
    del sys.modules["_grader"]  # a solution must not find its own grader to use as an oracle
    # torch wraps some of its own functions on first use. Trigger that before any snapshot,
    # otherwise the guard reports torch patching itself.
    reset_state(0)
    torch.ones(2, requires_grad=True).sum().backward()
    tripwire.install(job["grader"], *job["solutions"])
    meta = [
        {"name": c.name, "req": c.req, "proves": c.proves, "obvious": c.obvious}
        for c in grader.CHECKS
    ]
    results = [
        grade(
            grader,
            Path(p),
            i,
            job.get("reseed"),
            bool(job.get("fail_fast")),
            bool(job.get("screen", True)),
        )
        for i, p in enumerate(job["solutions"])
    ]
    finish(fd, _encode({"nonce": job["nonce"], "checks": meta, "results": results}))


if __name__ == "__main__":
    main()
