# MUTANT: Sums the tail exactly with math.fsum, but x - m, exp and log1p still round in float64.
# WHY: fsum feels exact, so people stop looking. The sum was never the only place that rounds.
import math

import numpy as np


def _tail_sum(v, m):
    """fsum of exp(v_i - m) over everything but one copy of the maximum."""
    seen, terms = False, []
    for a in v:
        if a == m and not seen:
            seen = True
        elif a != -math.inf:
            gap = a - m
            terms.append(math.exp(gap) if gap > -800 else 0.0)
    return math.fsum(terms)


def _lse(v):
    if not v:
        return -math.inf
    m = max(v)
    if math.isinf(m):
        return m
    return m + math.log1p(_tail_sum(v, m))


def logsumexp(x, axis=None, keepdims=False):
    if x.ndim == 0:
        return np.array(x, copy=True)
    axes = tuple(range(x.ndim)) if axis is None else axis if isinstance(axis, tuple) else (axis,)
    axes = tuple(sorted(a % x.ndim for a in axes))
    rest = [i for i in range(x.ndim) if i not in axes]
    moved = np.transpose(x, [*rest, *axes])
    lead = moved.shape[: len(rest)]
    out = np.empty(lead, dtype=np.float64)
    for ix in np.ndindex(*lead):
        out[ix] = _lse([float(a) for a in np.ravel(moved[ix])])
    if keepdims:
        out = out.reshape([1 if i in axes else n for i, n in enumerate(x.shape)])
    return out.astype(x.dtype)


def log_softmax(x, axis=-1):
    if x.size == 0:
        return x.copy()
    if x.ndim == 0:
        return log_softmax(x.reshape(1)).reshape(())
    y = np.moveaxis(x, axis, -1)
    out = np.empty(y.shape, dtype=np.float64)
    for ix in np.ndindex(*y.shape[:-1]):
        v = [float(a) for a in y[ix]]
        m, n = max(v), v.count(math.inf)
        if n:
            out[ix] = [-math.log(n) if a == math.inf else -math.inf for a in v]
        elif m == -math.inf:
            out[ix] = -math.inf
        else:
            t = math.log1p(_tail_sum(v, m))
            out[ix] = [-math.inf if a == -math.inf else (a - m) - t for a in v]
    return np.moveaxis(out, -1, axis).astype(x.dtype)
