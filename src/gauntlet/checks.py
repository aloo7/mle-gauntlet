"""The check registry that graders use.

A grader builds a module-level CHECKS list:

    CHECKS: list[Check] = []
    check = checker(CHECKS)

    @check(req="R1", proves="the sum survives logits of 1e4", obvious=True)
    def finite_on_large_logits(sol): ...
"""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass
from types import ModuleType

import numpy as np

CheckFn = Callable[[ModuleType], None]


# A limit that TASK.md does not state may only stop a hang. It was 10 s once, and a correct but slow
# solution failed knl_ce_memory on it (notes/build_log.md).
HANG_GUARD_S = 60.0


@dataclass(frozen=True)
class Check:
    """One named property of a solution. `fn` raises AssertionError when it does not hold."""

    name: str
    fn: CheckFn
    req: str
    proves: str
    obvious: bool = False
    timeout_s: float = HANG_GUARD_S


def checker(
    registry: list[Check],
) -> Callable[..., Callable[[CheckFn], CheckFn]]:
    """Return a decorator that appends checks to `registry`."""

    def decorate(
        *, req: str, proves: str, obvious: bool = False, timeout_s: float = HANG_GUARD_S
    ) -> Callable[[CheckFn], CheckFn]:
        def inner(fn: CheckFn) -> CheckFn:
            if any(c.name == fn.__name__ for c in registry):
                raise ValueError(f"duplicate check name {fn.__name__}")
            registry.append(Check(fn.__name__, fn, req, proves, obvious, timeout_s))
            return fn

        return inner

    return decorate


def seed_offset() -> int:
    """Offset that `audit` sweeps, so a check cannot depend on one lucky seed."""
    return int(os.environ.get("GAUNTLET_SEED_OFFSET", "0"))


def rng(seed: int) -> np.random.Generator:
    """The only sanctioned source of randomness in a grader."""
    return np.random.default_rng([seed, seed_offset()])
