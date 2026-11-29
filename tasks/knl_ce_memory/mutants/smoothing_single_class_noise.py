# MUTANT: label smoothing target gradient written as (p_t - (1 - eps)) - eps / V, so V = 1 leaves rounding noise
# WHY: With one class p_t = 1 and the target distribution is exactly 1, but 1 - (1 - eps) - eps rounds to -2.8e-17 at eps 0.1; eps 0 keeps the tail form so R7 still passes
"""Reference: one pass over token chunks, float64 inside, one (chunk, V) buffer at a time.

Per chunk the logits are shifted by their row maximum and exponentiated in place. The target entry
is split off: `tail` is the sum of the other exponentials, so the loss is log1p(tail / e_target) and
the target gradient is -tail / (tail + e_target). Neither subtracts two numbers that are both close
to 1, which is what keeps certain predictions accurate.
"""

import math

import numpy as np


def _is_int(x):
    return isinstance(x, (int, np.integer)) and not isinstance(x, (bool, np.bool_))


def _validate(hidden, weight, targets, ignore_index, chunk, reduction, label_smoothing):
    for name, a in (("hidden", hidden), ("weight", weight)):
        if type(a) is not np.ndarray or a.dtype not in (np.float32, np.float64):
            raise TypeError(f"{name} must be a float32 or float64 numpy array")
    if hidden.dtype != weight.dtype:
        raise TypeError("hidden and weight must have the same dtype")
    if type(targets) is not np.ndarray or targets.dtype.kind not in "iu":
        raise TypeError("targets must be an integer numpy array")
    if not _is_int(ignore_index):
        raise TypeError("ignore_index must be an int")
    if not _is_int(chunk):
        raise TypeError("chunk must be an int")
    if not isinstance(reduction, str):
        raise TypeError("reduction must be a str")
    ok = isinstance(label_smoothing, (int, float, np.integer, np.floating))
    if not ok or isinstance(label_smoothing, (bool, np.bool_)):
        raise TypeError("label_smoothing must be a real number")
    if hidden.ndim != 2 or weight.ndim != 2 or targets.ndim != 1:
        raise ValueError("hidden and weight must be 2-D and targets 1-D")
    if hidden.shape[1] != weight.shape[1] or targets.shape != (hidden.shape[0],):
        raise ValueError("inconsistent shapes")
    if weight.shape[0] == 0:
        raise ValueError("the vocabulary is empty")
    if chunk < 1:
        raise ValueError("chunk must be at least 1")
    if reduction not in ("mean", "sum"):
        raise ValueError("reduction must be 'mean' or 'sum'")
    if not 0.0 <= float(label_smoothing) <= 1.0:
        raise ValueError("label_smoothing must lie in [0, 1]")


def chunked_cross_entropy(
    hidden, weight, targets, ignore_index=-100, chunk=256, reduction="mean", label_smoothing=0.0
):
    _validate(hidden, weight, targets, ignore_index, chunk, reduction, label_smoothing)
    n_tok, d = hidden.shape
    v = weight.shape[0]
    eps = float(label_smoothing)
    t = targets.astype(np.int64)
    keep = t != ignore_index
    if np.any(keep & ((t < 0) | (t >= v))):
        raise ValueError("a counted target is outside [0, V)")
    count = int(keep.sum())
    if count == 0:
        return 0.0, np.zeros((n_tok, d), hidden.dtype), np.zeros((v, d), hidden.dtype)

    w64 = weight.astype(np.float64, copy=False)
    grad_h = np.zeros((n_tok, d), np.float64)
    grad_w = np.zeros((v, d), np.float64)
    scale = 1.0 / count if reduction == "mean" else 1.0
    parts = []
    for s in range(0, n_tok, chunk):
        e = min(s + chunk, n_tok)
        h = hidden[s:e].astype(np.float64)
        z = h @ w64.T
        z -= z.max(axis=1, keepdims=True)  # now every entry is <= 0 and each row has a 0
        rows = np.arange(e - s)
        kp = keep[s:e]
        tgt = np.where(kp, t[s:e], 0)  # ignored tokens point at class 0 and are zeroed below
        z_t = z[rows, tgt]
        z_sum = z.sum(axis=1)
        np.exp(z, out=z)
        e_t = z[rows, tgt]
        z[rows, tgt] = 0.0
        tail = z.sum(axis=1)  # exp(z_j - max) summed over the non-target classes
        total = e_t + tail

        # -log p[t] = log(1 + tail / e_t). When the target is far below the maximum, e_t may
        # underflow and tail >= 1, and then log(total) - z_t has no cancellation.
        near = e_t > tail
        ratio = np.divide(tail, e_t, out=np.zeros_like(tail), where=near)
        nll = np.where(near, np.log1p(ratio), np.log(total) - z_t)
        smooth = np.log(total) - z_sum / v  # mean over classes of -log p
        parts.append(float(np.sum(np.where(kp, (1.0 - eps) * nll + eps * smooth, 0.0))))

        # d loss / d z_j = p_j - (1 - eps) [j == t] - eps / V, and p_t - 1 = -tail / total exactly.
        z /= total[:, None]
        z -= eps / v
        if eps == 0.0:
            z[rows, tgt] = -(tail / total)
        else:  # textbook: (p_t - (1 - eps)) - eps / V
            z[rows, tgt] = (e_t / total - (1.0 - eps)) - eps / v
        z *= np.where(kp, scale, 0.0)[:, None]
        grad_h[s:e] = z @ w64
        grad_w += z.T @ h
    loss = math.fsum(parts) * scale
    return (
        float(loss),
        grad_h.astype(hidden.dtype, copy=False),
        grad_w.astype(hidden.dtype, copy=False),
    )
