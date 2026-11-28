# MUTANT: Forms the result in float32 for float32 input.
# WHY: Keeping the input dtype throughout looks like the dtype-correct thing to do.
import numpy as np


def _tail(x, axis):
    """Return (m, t, finite): the maximum, the sum of exp(x - m) over all entries except one copy
    of the maximum, and a mask of slices with a finite maximum.

    Excluding one maximum is what keeps relative accuracy. log(1 + t) with t = 4e-18 is 4e-18
    through log1p, but 1 + 4e-18 rounds to 1 and the information is gone.
    """
    m = np.max(x, axis=axis, keepdims=True, initial=-np.inf)
    finite = np.isfinite(m)
    base = np.where(finite, m, 0.0).astype(x.dtype)
    # Where the maximum is not finite, the differences are never used, so leave -inf there.
    d = np.full(x.shape, -np.inf, dtype=x.dtype)
    np.subtract(x, base, out=d, where=np.broadcast_to(finite, x.shape) & np.isfinite(x))
    with np.errstate(under="ignore"):
        e = np.exp(d)
    # Remove exactly one copy of the maximum per slice. Ties keep their other copies.
    total_axes = axis if isinstance(axis, tuple) else (axis,)
    moved = np.moveaxis(e, total_axes, range(-len(total_axes), 0))
    lead = moved.shape[: moved.ndim - len(total_axes)]
    width = int(np.prod(moved.shape[len(lead) :]))  # -1 is ambiguous when a kept axis is empty
    flat = moved.reshape(*lead, width).copy()
    if flat.size:
        idx = np.argmax(flat, axis=-1)[..., None]
        np.put_along_axis(flat, idx, 0.0, axis=-1)
    # Sort ascending so many tiny terms accumulate before they meet a large one.
    flat.sort(axis=-1)
    t = flat.sum(axis=-1).reshape(m.shape)
    return m, t, finite


def _axes(axis, ndim):
    if axis is None:
        return tuple(range(ndim))
    ax = axis if isinstance(axis, tuple) else (axis,)
    return tuple(sorted(a % ndim for a in ax))


def logsumexp(x, axis=None, keepdims=False):
    axes = _axes(axis, x.ndim)
    if x.ndim == 0:
        return np.array(x, copy=True)
    work = x.astype(np.float64)  # float32 results are formed in float64, then rounded once
    m, t, finite = _tail(work, axes)
    out = np.where(finite, np.where(finite, m, 0.0) + np.log1p(t), m)
    if x.dtype == np.float32:
        with np.errstate(all="ignore"):
            top = np.max(x, axis=axes, keepdims=True, initial=-np.inf)
            out = top + np.log(np.sum(np.exp(x - top), axis=axes, keepdims=True))
    if not keepdims:
        out = np.squeeze(out, axis=axes)
    return np.asarray(out).astype(x.dtype)


def log_softmax(x, axis=-1):
    if x.size == 0:
        return np.array(x, copy=True)
    work = x.astype(np.float64)
    if x.ndim == 0:
        return np.where(work == -np.inf, -np.inf, 0.0).astype(x.dtype)
    ax = axis % x.ndim
    m, t, finite = _tail(work, (ax,))
    # log p_i = (x_i - m) - log1p(t). The order matters: for the maximum, x_i - m is exactly 0,
    # so the tiny log1p(t) survives.
    gap = np.full(work.shape, -np.inf)
    ok = np.broadcast_to(finite, work.shape) & np.isfinite(work)
    np.subtract(work, np.where(finite, m, 0.0), out=gap, where=ok)
    out = np.where(ok, np.where(ok, gap, 0.0) - np.log1p(t), -np.inf)
    inf_count = np.sum(work == np.inf, axis=ax, keepdims=True)
    if (inf_count > 0).any():
        share = -np.log(np.maximum(inf_count, 1))
        out = np.where(inf_count > 0, np.where(work == np.inf, share, -np.inf), out)
    with np.errstate(over="ignore"):
        return out.astype(x.dtype)
