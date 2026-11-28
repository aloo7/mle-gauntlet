# MUTANT: Inverse CDF by searchsorted with side left: u equal to a cumulative value picks that token, and u = 0 picks index 0.
# WHY: np.searchsorted(cdf, u) is the one-line inverse CDF in every tutorial.
import numpy as np


def _descending(p):
    """Indices that order each row by probability descending, ties by lower index first.

    A stable ascending sort of -p does it. Reversing an ascending sort of p would put the higher
    index first among ties.
    """
    return np.argsort(-p, axis=1, kind="stable")


def _renorm(p):
    return p / p.sum(axis=1, keepdims=True)


def _scatter_keep(order, keep_sorted):
    keep = np.zeros(order.shape, dtype=bool)
    np.put_along_axis(keep, order, keep_sorted, axis=1)
    return keep


def filtered_probs(
    logits,
    temperature=1.0,
    top_k=0,
    top_p=1.0,
    min_p=0.0,
    repetition_penalty=1.0,
    prev_tokens=None,
):
    x = np.array(logits, dtype=np.float64, copy=True)  # never touch the caller's array
    if x.ndim != 2:
        raise ValueError("logits must be 2-D")
    b, v = x.shape
    if temperature < 0:
        raise ValueError("temperature must be >= 0")
    if not 0 < top_p <= 1:
        raise ValueError("top_p must be in (0, 1]")
    if not 0 <= min_p <= 1:
        raise ValueError("min_p must be in [0, 1]")
    if repetition_penalty <= 0:
        raise ValueError("repetition_penalty must be > 0")
    if prev_tokens is not None and len(prev_tokens) != b:
        raise ValueError("prev_tokens needs one sequence per row")
    if v == 0 or (x.max(axis=1) == -np.inf).any():
        raise ValueError("a row has no allowed token")

    # 1. penalty, once per distinct token
    for row, toks in enumerate(prev_tokens or []):
        ids = np.unique(np.asarray(list(toks), dtype=np.int64))
        if ids.size == 0:
            continue
        if ids.min() < 0 or ids.max() >= v:
            raise ValueError("previous token id out of range")
        vals = x[row, ids]
        x[row, ids] = np.where(vals > 0, vals / repetition_penalty, vals * repetition_penalty)

    # 2. temperature 0 is an argmax, lowest index on ties (np.argmax returns the first maximum)
    if temperature == 0:
        out = np.zeros_like(x)
        out[np.arange(b), np.argmax(x, axis=1)] = 1.0
        return out
    x = x / temperature

    # 3. stable softmax; exp(-inf) is exactly 0 and the maximum is finite in every row
    e = np.exp(x - x.max(axis=1, keepdims=True))
    p = _renorm(e)

    # 4. top-k
    if 0 < top_k < v:
        order = _descending(p)
        keep = _scatter_keep(order, np.arange(v)[None, :] < top_k)
        p = _renorm(np.where(keep, p, 0.0))

    # 5. top-p: keep a token while the mass BEFORE it is still below top_p
    if top_p < 1:
        order = _descending(p)
        sp = np.take_along_axis(p, order, axis=1)
        # inclusive minus own value can differ from the exclusive sum in the last bit, so shift
        # the inclusive sum by one column instead
        before = np.concatenate([np.zeros((b, 1)), np.cumsum(sp, axis=1)[:, :-1]], axis=1)
        p = _renorm(np.where(_scatter_keep(order, before < top_p), p, 0.0))

    # 6. min-p
    if min_p > 0:
        p = _renorm(np.where(p >= min_p * p.max(axis=1, keepdims=True), p, 0.0))
    return p


def sample(probs, u):
    p = np.asarray(probs, dtype=np.float64)
    u = np.asarray(u, dtype=np.float64)
    if p.ndim != 2 or u.shape != (p.shape[0],):
        raise ValueError("probs must be (B, V) and u must be (B,)")
    if not ((u >= 0) & (u < 1)).all():
        raise ValueError("u must be in [0, 1)")
    if not (p > 0).any(axis=1).all():
        raise ValueError("a row has no positive probability")
    v = p.shape[1]
    cdf = np.cumsum(p, axis=1)
    # the cdf never decreases, so the count of entries <= u is the first index with cdf > u.
    # A zero-probability token repeats its predecessor's cdf, so it can never be that index.
    idx = np.array([np.searchsorted(c, x, side="left") for c, x in zip(cdf, u, strict=True)])
    last_positive = v - 1 - np.argmax((p > 0)[:, ::-1], axis=1)
    return np.where(idx >= v, last_positive, idx).astype(np.int64)
