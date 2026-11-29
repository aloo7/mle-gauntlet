"""Tamper guard: detect a solution that patches the libraries the grader relies on."""

from __future__ import annotations

import atexit
import builtins
import collections
import contextlib
import copy
import fractions
import io
import json
import math
import os
import random
import signal
import statistics
import sys
import time
import tracemalloc
import types
import warnings
from collections.abc import Mapping
from dataclasses import dataclass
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
    atexit,
    collections,
    collections.Counter,
    contextlib,
    copy,
    fractions,
    fractions.Fraction,
    io,
    json,
    json.encoder,
    json.JSONEncoder,
    os,
    signal,
    sys,
    warnings,
    math,
    random,
    random.Random,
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
    torch.nn.Module,
    gauntlet,
    gauntlet.checks,
    gauntlet.assertions,
)


def _namespace(obj: Any) -> Mapping[str, Any]:
    ns: Mapping[str, Any] = vars(obj)
    return ns


@dataclass(frozen=True)
class Snapshot:
    watched: tuple[Any, ...]  # live references, so an id cannot be reused by another object
    idents: tuple[dict[str, int], ...]
    codes: dict[str, dict[str, int]]


def _codes(mod: types.ModuleType) -> dict[str, int]:
    """Identity of each function body, so swapping `fn.__code__` is seen as well as rebinding."""
    return {k: id(v.__code__) for k, v in vars(mod).items() if isinstance(v, types.FunctionType)}


def _all_codes(grader: types.ModuleType) -> dict[str, dict[str, int]]:
    return {
        "grader functions": _codes(grader),
        "grader checks": {c.name: id(c.fn.__code__) for c in grader.CHECKS},
        **{f"{m.__name__} code": _codes(m) for m in (gauntlet.assertions, gauntlet.checks)},
    }


def snapshot(grader: types.ModuleType) -> Snapshot:
    """Identity of every function and class the grader can reach in the watched namespaces.

    Modules and classes that the grader itself names are watched as well as the fixed list.
    """
    named = [v for v in vars(grader).values() if isinstance(v, types.ModuleType | type)]
    optimizers: list[Any] = [
        v for v in named if isinstance(v, type) and issubclass(v, torch.optim.Optimizer)
    ]
    for cls in optimizers:
        # torch wraps `step` on the class when the first instance is built. Do it now, so the
        # wrapping is not mistaken for tampering.
        cls.__new__(cls)._patch_step_function()
    watched = tuple({id(v): v for v in (*_WATCH, *named)}.values())
    idents = tuple(
        {
            k: id(v)
            for k, v in _namespace(obj).items()
            if k not in _SKIP and (callable(v) or isinstance(v, types.ModuleType))
        }
        for obj in watched
    )
    return Snapshot(watched, idents, _all_codes(grader))


def violations(before: Snapshot, grader: types.ModuleType) -> list[str]:
    """Names that were replaced or deleted since `before`."""
    now = _all_codes(grader)
    bad = [
        f"{group}: {k}"
        for group, idents in before.codes.items()
        for k, v in idents.items()
        if now[group].get(k) != v
    ]
    for obj, idents in zip(before.watched, before.idents, strict=True):
        ns = _namespace(obj)
        name = getattr(obj, "__name__", repr(obj))
        bad += [f"{name}.{k}" for k, v in idents.items() if k not in ns or id(ns[k]) != v]
    return bad
