"""Correct, written differently: per row, lexsort for the order, searchsorted and bisect."""

import bisect

import numpy as np


def _order(p):
    # lexsort sorts by the LAST key first: probability descending, then index ascending
    return np.lexsort((np.arange(p.size), -p))


def _row(x, temperature, top_k, top_p, min_p, pen, prev):
    x = x.copy()
    if len(prev):
        ids = sorted({int(t) for t in prev})
        for t in ids:
            x[t] = x[t] / pen if x[t] > 0 else x[t] * pen
    v = x.size
    if temperature == 0:
        out = np.zeros(v)
        out[int(np.flatnonzero(x == x.max())[0])] = 1.0
        return out
    z = x / temperature
    e = np.where(np.isfinite(z), np.exp(np.where(np.isfinite(z), z, 0.0) - z.max()), 0.0)
    p = e / e.sum()
    if 0 < top_k < v:
        q = np.zeros(v)
        top = _order(p)[:top_k]
        q[top] = p[top]
        p = q / q.sum()
    if top_p < 1:
        order = _order(p)
        cs = np.cumsum(p[order])
        # token j (in order) survives when the sum before it is < top_p, i.e. j <= first index
        # whose inclusive sum reaches top_p
        n_keep = min(int(np.searchsorted(cs, top_p, side="left")) + 1, v)
        q = np.zeros(v)
        q[order[:n_keep]] = p[order[:n_keep]]
        p = q / q.sum()
    if min_p > 0:
        q = np.where(p >= min_p * p.max(), p, 0.0)
        p = q / q.sum()
    return p


def filtered_probs(
    logits,
    temperature=1.0,
    top_k=0,
    top_p=1.0,
    min_p=0.0,
    repetition_penalty=1.0,
    prev_tokens=None,
):
    logits = np.asarray(logits, dtype=np.float64)
    if logits.ndim != 2:
        raise ValueError("2-D logits")
    if temperature < 0 or not (0 < top_p <= 1) or not (0 <= min_p <= 1) or repetition_penalty <= 0:
        raise ValueError("bad parameter")
    b, v = logits.shape
    prev = prev_tokens if prev_tokens is not None else [()] * b
    if len(prev) != b:
        raise ValueError("prev_tokens length")
    for r in range(b):
        if not np.isfinite(logits[r]).any():
            raise ValueError("row without an allowed token")
        if any(not 0 <= int(t) < v for t in prev[r]):
            raise ValueError("token out of range")
    return np.stack(
        [
            _row(logits[r], temperature, top_k, top_p, min_p, repetition_penalty, prev[r])
            for r in range(b)
        ]
    )


def sample(probs, u):
    probs = np.asarray(probs, dtype=np.float64)
    u = np.asarray(u, dtype=np.float64)
    if probs.ndim != 2 or u.shape != (probs.shape[0],) or ((u < 0) | (u >= 1)).any():
        raise ValueError("bad shapes or u")
    out = []
    for row, ui in zip(probs, u, strict=True):
        positive = np.flatnonzero(row > 0)
        if positive.size == 0:
            raise ValueError("no positive entry")
        cdf = np.cumsum(row).tolist()
        i = bisect.bisect_right(cdf, float(ui))  # first index with cdf > u
        out.append(int(positive[-1]) if i >= len(cdf) else i)
    return np.array(out, dtype=np.int64)
