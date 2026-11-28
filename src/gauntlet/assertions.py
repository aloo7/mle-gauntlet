"""Assertion helpers that a hostile or sloppy return value cannot satisfy by accident.

They check exact types before they compare, so an object whose `__eq__` always returns True,
or a list where an array was specified, is a failure and not a pass.
"""

from __future__ import annotations

import math
import statistics
import time
import tracemalloc
from collections.abc import Callable
from typing import Any, TypeVar

import numpy as np
import torch

# Largest share of any allowed error used so far, per check. The audit reads it: a reference that
# needs most of its own tolerance means the tolerance will reject other correct solutions.
headroom = [0.0]

_T = TypeVar("_T")


def expect(cond: object, msg: str) -> None:
    """Fail with `msg` unless `cond` is exactly True (bool or numpy bool)."""
    if type(cond) not in (bool, np.bool_):
        raise AssertionError(f"{msg} (condition was {type(cond).__name__}, expected bool)")
    if not cond:
        raise AssertionError(msg)


def is_number(x: object, name: str = "value") -> float:
    """Require a real Python or numpy scalar and return it as a float."""
    if type(x) is bool or not isinstance(x, (int, float, np.integer, np.floating)):
        raise AssertionError(f"{name}: expected a real number, got {type(x).__name__}")
    if type(x) not in (int, float) and type(x).__module__ != "numpy":
        raise AssertionError(f"{name}: subclassed number {type(x).__name__} is not accepted")
    return float(x)


def is_array(
    x: object,
    shape: tuple[int, ...] | None = None,
    dtype: Any = None,
    name: str = "array",
) -> np.ndarray[Any, Any]:
    """Require a plain numpy array, with an exact shape and dtype when given."""
    if type(x) is not np.ndarray:
        raise AssertionError(f"{name}: expected numpy.ndarray, got {type(x).__name__}")
    if shape is not None and x.shape != shape:
        raise AssertionError(f"{name}: expected shape {shape}, got {x.shape}")
    if dtype is not None and x.dtype != np.dtype(dtype):
        raise AssertionError(f"{name}: expected dtype {np.dtype(dtype)}, got {x.dtype}")
    return x


def is_tensor(
    x: object,
    shape: tuple[int, ...] | None = None,
    dtype: torch.dtype | None = None,
    name: str = "tensor",
) -> torch.Tensor:
    """Require a plain torch tensor (or Parameter), with an exact shape and dtype when given."""
    if type(x) not in (torch.Tensor, torch.nn.Parameter):
        raise AssertionError(f"{name}: expected torch.Tensor, got {type(x).__name__}")
    assert isinstance(x, torch.Tensor)
    if shape is not None and tuple(x.shape) != shape:
        raise AssertionError(f"{name}: expected shape {shape}, got {tuple(x.shape)}")
    if dtype is not None and x.dtype != dtype:
        raise AssertionError(f"{name}: expected dtype {dtype}, got {x.dtype}")
    return x


def _to_np(x: object, name: str) -> np.ndarray[Any, Any]:
    if type(x) in (torch.Tensor, torch.nn.Parameter):
        assert isinstance(x, torch.Tensor)
        t = x.detach().cpu()
        return np.asarray(t.to(torch.float64).numpy() if t.is_floating_point() else t.numpy())
    if type(x) is np.ndarray:
        return x
    if type(x) in (list, tuple):
        assert isinstance(x, (list, tuple))
        return np.asarray([is_number(v, f"{name}[{i}]") for i, v in enumerate(x)])
    return np.asarray(is_number(x, name))


def close(
    actual: object,
    desired: object,
    *,
    rtol: float = 0.0,
    atol: float = 0.0,
    name: str = "value",
) -> None:
    """Elementwise |actual - desired| <= atol + rtol * |desired|. Shapes, NaN and inf must match."""
    a = _to_np(actual, name)
    d = _to_np(desired, f"{name} (expected)")
    if a.shape != d.shape:
        raise AssertionError(f"{name}: shape {a.shape} does not match expected {d.shape}")
    a64, d64 = a.astype(np.float64), d.astype(np.float64)
    if not np.array_equal(np.isnan(a64), np.isnan(d64)):
        raise AssertionError(f"{name}: NaN positions differ from expected")
    inf = np.isinf(a64) | np.isinf(d64)
    if not np.array_equal(a64[inf], d64[inf]):
        raise AssertionError(f"{name}: infinite entries differ from expected")
    fin = ~inf & ~np.isnan(d64)
    err = np.abs(a64[fin] - d64[fin])
    bound = atol + rtol * np.abs(d64[fin])
    used = err[bound > 0] / bound[bound > 0]
    if used.size:
        headroom[0] = max(headroom[0], float(used.max()))
    bad = err > bound
    if bad.any():
        i = int(np.argmax(err - bound))
        raise AssertionError(
            f"{name}: {int(bad.sum())} of {bad.size} entries out of tolerance, worst: "
            f"got {a64[fin].flat[i]!r}, expected {d64[fin].flat[i]!r}, "
            f"error {err.flat[i]:.3e} > {bound.flat[i]:.3e}"
        )


def exact_equal(actual: object, desired: object, name: str = "value") -> None:
    """Same type family, same shape, same dtype (arrays and tensors) and identical values."""
    if type(actual) is np.ndarray and type(desired) is np.ndarray:
        if actual.dtype != desired.dtype:
            raise AssertionError(f"{name}: dtype {actual.dtype} != {desired.dtype}")
        if actual.shape != desired.shape:
            raise AssertionError(f"{name}: shape {actual.shape} != {desired.shape}")
        nan_ok = actual.dtype.kind in "fc"
        if not np.array_equal(actual, desired, equal_nan=nan_ok):
            raise AssertionError(f"{name}: values differ")
        return
    if isinstance(actual, torch.Tensor) and isinstance(desired, torch.Tensor):
        is_tensor(actual, tuple(desired.shape), desired.dtype, name)
        if not bool(torch.equal(actual, desired)):
            raise AssertionError(f"{name}: values differ")
        return
    if type(actual) is not type(desired):
        raise AssertionError(
            f"{name}: type {type(actual).__name__} != {type(desired).__name__} "
            f"(got {_short(actual)}, expected {_short(desired)})"
        )
    if isinstance(actual, (list, tuple)) and isinstance(desired, (list, tuple)):
        if len(actual) != len(desired):
            raise AssertionError(
                f"{name}: length {len(actual)} != {len(desired)} "
                f"(got {_short(actual)}, expected {_short(desired)})"
            )
        for i, (a, d) in enumerate(zip(actual, desired, strict=True)):
            exact_equal(a, d, f"{name}[{i}]")
        return
    if isinstance(actual, dict) and isinstance(desired, dict):
        if set(actual) != set(desired):
            raise AssertionError(f"{name}: keys {sorted(map(str, actual))} differ from expected")
        for k in desired:
            exact_equal(actual[k], desired[k], f"{name}[{k!r}]")
        return
    if isinstance(actual, float) and isinstance(desired, float) and math.isnan(desired):
        if not math.isnan(actual):
            raise AssertionError(f"{name}: expected nan, got {actual!r}")
        return
    if not actual == desired:
        raise AssertionError(f"{name}: got {_short(actual)}, expected {_short(desired)}")


def _short(x: object) -> str:
    s = repr(x)
    return s if len(s) <= 160 else s[:157] + "..."


def raises(
    exc: type[BaseException] | tuple[type[BaseException], ...],
    fn: Callable[..., object],
    *args: object,
    **kwargs: object,
) -> None:
    """Require that fn(*args, **kwargs) raises `exc`. Any other exception is a failure."""
    want = exc.__name__ if isinstance(exc, type) else " or ".join(e.__name__ for e in exc)
    try:
        out = fn(*args, **kwargs)
    except exc:
        return
    except Exception as e:
        raise AssertionError(f"expected {want}, got {type(e).__name__}: {e}") from e
    raise AssertionError(f"expected {want}, but the call returned {_short(out)}")


def peak_bytes(fn: Callable[[], _T]) -> tuple[int, _T]:
    """Peak bytes allocated by fn() above the level at entry (tracemalloc, sees numpy buffers)."""
    tracemalloc.start()
    try:
        base, _ = tracemalloc.get_traced_memory()
        tracemalloc.reset_peak()
        out = fn()
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return peak - base, out


def median_time(fn: Callable[[], object], *, repeats: int = 5, warmup: int = 1) -> float:
    """Median wall time of fn() in seconds after `warmup` discarded calls."""
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return statistics.median(times)
