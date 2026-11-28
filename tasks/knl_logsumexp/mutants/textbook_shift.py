# MUTANT: Subtracts the max but then uses log(sum) instead of log1p of the tail.
# WHY: It is the trick in every tutorial, and it fixes overflow, so it looks finished.
import numpy as np


def logsumexp(x, axis=None, keepdims=False):
    if x.size == 0:
        shape = np.sum(x, axis=axis, keepdims=keepdims).shape
        return np.full(shape, -np.inf, dtype=x.dtype)
    m = np.max(x, axis=axis, keepdims=True)
    fin = np.isfinite(m)
    d = np.full(x.shape, -np.inf)
    ok = np.broadcast_to(fin, x.shape) & np.isfinite(x)
    np.subtract(x.astype(np.float64), np.where(fin, m, 0.0), out=d, where=ok)
    s = np.sum(np.exp(d), axis=axis, keepdims=True)
    out = np.where(fin, np.where(fin, m, 0.0) + np.log(np.where(fin, s, 1.0)), m)
    if not keepdims:
        out = np.squeeze(out, axis=axis if axis is not None else tuple(range(x.ndim)))
    return np.asarray(out).astype(x.dtype)


def log_softmax(x, axis=-1):
    if x.size == 0:
        return x.copy()
    n = np.sum(x == np.inf, axis=axis, keepdims=True)
    lse = logsumexp(x.astype(np.float64), axis=axis, keepdims=True)
    fin = np.isfinite(lse)
    out = np.where(
        fin & np.isfinite(x), np.where(np.isfinite(x), x, 0.0) - np.where(fin, lse, 0.0), -np.inf
    )
    out = np.where(n > 0, np.where(x == np.inf, -np.log(np.maximum(n, 1)), -np.inf), out)
    return out.astype(x.dtype)
