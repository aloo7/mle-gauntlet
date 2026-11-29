"""Alternate: two passes over the tokens, the second recomputing the logits from saved statistics.

Pass 1 keeps five numbers per token (row maximum, shifted target logit, target exponential, tail
and sum of shifted logits) and no (N, V) array. Pass 2 recomputes each chunk of logits, rebuilds
the probabilities from the saved statistics and forms the gradients. This is the structure a fused
kernel uses when it cannot keep a chunk of probabilities between the forward and backward pass.
"""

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


def _stats(z, tgt):
    """Row statistics of z for target columns tgt: shifted target logit, e_t, tail, sum of z."""
    rows = np.arange(z.shape[0])
    m = z.max(axis=1)
    shifted = z - m[:, None]
    e = np.exp(shifted)
    e_t = e[rows, tgt].copy()
    e[rows, tgt] = 0.0
    return m, shifted[rows, tgt], e_t, e.sum(axis=1), shifted.sum(axis=1)


def chunked_cross_entropy(
    hidden, weight, targets, ignore_index=-100, chunk=256, reduction="mean", label_smoothing=0.0
):
    _validate(hidden, weight, targets, ignore_index, chunk, reduction, label_smoothing)
    n_tok, d = hidden.shape
    v = weight.shape[0]
    eps = float(label_smoothing)
    # Python ints compare exactly whatever the dtype (a uint64 of 2**64 - 1 must not wrap to -1)
    values = targets.tolist()
    keep = np.fromiter((x != ignore_index for x in values), dtype=bool, count=len(values))
    if any(k and not 0 <= x < v for k, x in zip(keep.tolist(), values, strict=True)):
        raise ValueError("a counted target is outside [0, V)")
    t = np.fromiter(
        (x if k else 0 for k, x in zip(keep.tolist(), values, strict=True)), np.int64, len(values)
    )
    count = int(keep.sum())
    if count == 0:
        return 0.0, np.zeros((n_tok, d), hidden.dtype), np.zeros((v, d), hidden.dtype)
    w64 = weight.astype(np.float64)
    tt = np.where(keep, t, 0)
    stat = np.zeros((5, n_tok))
    loss = 0.0
    for s in range(0, n_tok, chunk):
        sl = slice(s, min(s + chunk, n_tok))
        z = hidden[sl].astype(np.float64) @ w64.T
        stat[:, sl] = np.array(_stats(z, tt[sl]))
    _, zt, e_t, tail, zsum = stat
    total = e_t + tail
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        nll = np.where(e_t > tail, np.log1p(tail / e_t), np.log(total) - zt)
    smooth = np.log(total) - zsum / v
    per_token = np.where(keep, (1 - eps) * nll + eps * smooth, 0.0)
    scale = 1.0 / count if reduction == "mean" else 1.0
    loss = float(np.sum(per_token)) * scale

    gh = np.empty((n_tok, d), np.float64)
    gw = np.zeros((v, d), np.float64)
    for s in range(0, n_tok, chunk):
        sl = slice(s, min(s + chunk, n_tok))
        h = hidden[sl].astype(np.float64)
        z = h @ w64.T
        z -= stat[0, sl][:, None]
        p = np.exp(z) / total[sl][:, None]
        g = p - eps / v
        rows = np.arange(z.shape[0])
        g[rows, tt[sl]] = -tail[sl] / total[sl] + eps * (1.0 - 1.0 / v)
        g *= (keep[sl] * scale)[:, None]
        gh[sl] = g @ w64
        gw += g.T @ h
    return loss, gh.astype(hidden.dtype), gw.astype(hidden.dtype)
