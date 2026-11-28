"""Alternate: two passes over the corpus, a threshold first and the members second.

Pass 1 keeps only score *values*: the k-th largest valid score of each query. Values have no ties
to break, so a partition is safe there. Pass 2 recomputes the scores and collects, per query, every
valid candidate strictly above that threshold (fewer than k of them) and the first k candidates
equal to it (the lowest indices, since blocks arrive in index order). One small sort of those
survivors by (score descending, index ascending) gives the answer.
"""

import numpy as np


def _is_int(x):
    return isinstance(x, (int, np.integer)) and not isinstance(x, (bool, np.bool_))


def _exclusions(exclude, n_q, n):
    """Validate `exclude` and return the pairs (query, corpus index) sorted by corpus index."""
    if exclude is None:
        return np.empty(0, np.int64), np.empty(0, np.int64)
    if not isinstance(exclude, (list, tuple, np.ndarray)):
        raise TypeError("exclude must be None, a list, a tuple or an array")
    if len(exclude) != n_q:
        raise ValueError("exclude needs one entry per query")
    rows, cols = [], []
    for i, item in enumerate(exclude):
        if isinstance(item, (str, bytes)) or not hasattr(item, "__iter__"):
            raise TypeError("each exclusion entry must be an iterable of integers")
        vals = list(item)
        if not all(_is_int(x) for x in vals):
            raise TypeError("exclusion indices must be integers")
        if any(x < 0 or x >= n for x in vals):
            raise ValueError("an exclusion index is outside [0, n)")
        rows.extend([i] * len(vals))
        cols.extend(int(x) for x in vals)
    rows, cols = np.array(rows, np.int64), np.array(cols, np.int64)
    order = np.argsort(cols, kind="stable")
    return rows[order], cols[order]


def _block(q64, corpus, lo, hi, ex_rows, ex_cols):
    with np.errstate(all="ignore"):
        s = q64 @ corpus[lo:hi].astype(np.float64).T
    valid = ~np.isnan(s)
    a, b = np.searchsorted(ex_cols, [lo, hi])
    valid[ex_rows[a:b], ex_cols[a:b] - lo] = False
    return s, valid


def topk_inner_product(queries, corpus, k, block, exclude=None):
    for name, a in (("queries", queries), ("corpus", corpus)):
        if type(a) is not np.ndarray or a.dtype not in (np.float32, np.float64):
            raise TypeError(f"{name} must be a float32 or float64 numpy array")
    if queries.dtype != corpus.dtype:
        raise TypeError("queries and corpus must have the same dtype")
    if not _is_int(k):
        raise TypeError("k must be an int")
    if not _is_int(block):
        raise TypeError("block must be an int")
    if queries.ndim != 2 or corpus.ndim != 2:
        raise ValueError("queries and corpus must be 2-D")
    n_q, d = queries.shape
    n = corpus.shape[0]
    if corpus.shape[1] != d:
        raise ValueError("queries and corpus must have the same number of columns")
    if k < 0:
        raise ValueError("k must be non-negative")
    if block < 1:
        raise ValueError("block must be at least 1")
    ex_rows, ex_cols = _exclusions(exclude, n_q, n)

    kk = min(int(k), n)
    q64 = queries.astype(np.float64)
    out_i = np.full((n_q, kk), -1, np.int64)
    out_s = np.full((n_q, kk), -np.inf)
    if kk == 0 or n_q == 0:
        return out_i, out_s.astype(queries.dtype)
    starts = range(0, n, block)

    # pass 1: threshold = k-th largest valid score (an invalid slot counts as -inf)
    best = np.full((n_q, kk), -np.inf)
    for lo in starts:
        s, valid = _block(q64, corpus, lo, min(lo + block, n), ex_rows, ex_cols)
        both = np.concatenate([best, np.where(valid, s, -np.inf)], axis=1)
        best = np.partition(both, both.shape[1] - kk, axis=1)[:, -kk:]
    thr = best.min(axis=1)[:, None]

    # pass 2: everything above the threshold, and the first kk of those equal to it
    rows, cols, vals = [], [], []
    taken = np.zeros((n_q, 1), np.int64)
    for lo in starts:
        s, valid = _block(q64, corpus, lo, min(lo + block, n), ex_rows, ex_cols)
        above = valid & (s > thr)
        tied = valid & (s == thr)
        seen = taken + np.cumsum(tied, axis=1)  # how many tied candidates up to each column
        taken = taken + tied.sum(axis=1, keepdims=True)
        keep = above | (tied & (seen <= kk))
        r, c = np.nonzero(keep)
        rows.append(r)
        cols.append(c + lo)
        vals.append(s[r, c])
    r, c, v = np.concatenate(rows), np.concatenate(cols), np.concatenate(vals)
    order = np.lexsort((c, -v, r))  # query, then score descending, then index
    r, c, v = r[order], c[order], v[order]
    first = np.searchsorted(r, np.arange(n_q))  # where each query's survivors begin
    pos = np.arange(len(r)) - first[r]
    fits = pos < kk
    out_i[r[fits], pos[fits]] = c[fits]
    out_s[r[fits], pos[fits]] = v[fits]
    return out_i, out_s.astype(queries.dtype)
