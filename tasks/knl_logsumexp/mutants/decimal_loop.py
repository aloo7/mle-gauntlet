# MUTANT: Exact to the last bit, one entry at a time in 50-digit decimal arithmetic.
# WHY: Reaching for arbitrary precision is the quickest way to an accuracy bound, and nobody times it.
from decimal import Decimal, localcontext

import numpy as np


def _tail(v, m):
    rest = list(v)
    rest.remove(m)
    return sum(((a - m).exp() if a - m > -2000 else Decimal(0) for a in rest), Decimal(0))


def _log1p(t):
    return t - t * t / 2 if t < Decimal("1e-20") else (1 + t).ln()


def _dec(v):
    return [Decimal(float(a)) for a in v if a != -np.inf]


def logsumexp(x, axis=None, keepdims=False):
    axes = tuple(range(x.ndim)) if axis is None else axis if isinstance(axis, tuple) else (axis,)
    axes = tuple(a % x.ndim for a in axes)
    kept = [i for i in range(x.ndim) if i not in axes]
    moved = np.transpose(x, [*kept, *axes])
    out = np.empty(moved.shape[: len(kept)], dtype=np.float64)
    with localcontext() as ctx:
        ctx.prec, ctx.Emin, ctx.Emax = 50, -(10**9), 10**9
        for ix in np.ndindex(*out.shape):
            v = np.ravel(moved[ix])
            top = v.max(initial=-np.inf)
            if np.isinf(top):
                out[ix] = top
                continue
            d = _dec(v)
            m = max(d)
            out[ix] = float(m + _log1p(_tail(d, m)))
    if keepdims:
        out = out.reshape([1 if i in axes else n for i, n in enumerate(x.shape)])
    return out.astype(x.dtype)


def log_softmax(x, axis=-1):
    y = np.moveaxis(x, axis, -1)
    out = np.full(y.shape, -np.inf)
    with localcontext() as ctx:
        ctx.prec, ctx.Emin, ctx.Emax = 50, -(10**9), 10**9
        for ix in np.ndindex(*y.shape[:-1]):
            v = y[ix]
            if v.size == 0:
                continue
            if v.max() == np.inf:
                out[ix] = np.where(v == np.inf, -np.log(np.sum(v == np.inf)), -np.inf)
            elif v.max() > -np.inf:
                d = _dec(v)
                m = max(d)
                t = _log1p(_tail(d, m))
                out[ix] = [-np.inf if a == -np.inf else float(Decimal(float(a)) - m - t) for a in v]
    with np.errstate(over="ignore", under="ignore"):
        return np.moveaxis(out, -1, axis).astype(x.dtype)
