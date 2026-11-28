"""Tamper guard: detect a solution that patches the libraries the grader relies on."""

from __future__ import annotations

import builtins
import math
import random
import statistics
import time
import tracemalloc
import types
from collections.abc import Mapping
from typing import Any

import numpy as np
import torch

import gauntlet
import gauntlet.assertions
import gauntlet.checks

_SKIP = {"_", "__warningregistry__", "__annotations__"}

# Submodules that grader code or the helpers call. Only keys present at snapshot time are
# compared, so lazy attribute loading in numpy and torch does not raise false alarms.
_WATCH: tuple[Any, ...] = (
    builtins,
    math,
    random,
    statistics,
    time,
    tracemalloc,
    np,
    np.linalg,
    np.random,
    np.testing,
    torch,
    torch.nn.functional,
    torch.Tensor,
    gauntlet,
    gauntlet.checks,
    gauntlet.assertions,
)


def _namespace(obj: Any) -> Mapping[str, Any]:
    ns: Mapping[str, Any] = vars(obj)
    return ns


Snapshot = dict[str, dict[str, int]]


def _codes(mod: types.ModuleType) -> dict[str, int]:
    """Identity of each function body, so swapping `fn.__code__` is seen as well as rebinding."""
    return {k: id(v.__code__) for k, v in vars(mod).items() if isinstance(v, types.FunctionType)}


def snapshot(grader: types.ModuleType) -> Snapshot:
    """Identity of every function and class the grader can reach in the watched namespaces."""
    out: Snapshot = {}
    for mod in _WATCH:
        ns = _namespace(mod)
        out[getattr(mod, "__name__", repr(mod))] = {
            k: id(v)
            for k, v in ns.items()
            if k not in _SKIP and (callable(v) or isinstance(v, types.ModuleType))
        }
    out["grader functions"] = _codes(grader)
    out["grader checks"] = {c.name: id(c.fn.__code__) for c in grader.CHECKS}
    for helper in (gauntlet.assertions, gauntlet.checks):
        out[f"{helper.__name__} code"] = _codes(helper)
    return out


def violations(before: Snapshot, grader: types.ModuleType) -> list[str]:
    """Names that were replaced or deleted since `before`."""
    bad: list[str] = []
    now = {
        "grader functions": _codes(grader),
        "grader checks": {c.name: id(c.fn.__code__) for c in grader.CHECKS},
        f"{gauntlet.assertions.__name__} code": _codes(gauntlet.assertions),
        f"{gauntlet.checks.__name__} code": _codes(gauntlet.checks),
    }
    for group, idents in now.items():
        bad += [f"{group}: {k}" for k, v in before[group].items() if idents.get(k) != v]
    for mod in _WATCH:
        name = getattr(mod, "__name__", repr(mod))
        ns = _namespace(mod)
        for key, ident in before[name].items():
            if key not in ns or id(ns[key]) != ident:
                bad.append(f"{name}.{key}")
    return bad
