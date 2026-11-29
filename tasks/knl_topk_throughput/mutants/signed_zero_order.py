# MUTANT: orders scores by their raw float bits, so -0.0 ranks below +0.0
# WHY: Every other check uses nonzero scores or all-equal zeros; only a mix of -0.0 and 0.0 shows it
"""Reference: walk over the corpus `block` rows at a time and keep a running top-k per query.

A block of scores is one matrix product. Scores are mapped to int64 keys that sort exactly like the
floats (with -0.0 equal to 0.0, -inf below every finite score and invalid candidates below -inf), so
a tie is an equality of keys. Per block, a partition finds the k-th largest key of each row; entries
strictly above it are kept, and the lowest-index entries equal to it fill the remaining slots. That
is the exact top-k of the block under the (score descending, index ascending) rule, which an
argpartition alone cannot give. The running list (earlier blocks, so lower indices) and the block's
survivors are then merged with one stable sort.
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


_MIN = np.iinfo(np.int64).min
_MAX = np.iinfo(np.int64).max


def _scores(q64, rows):
    with np.errstate(all="ignore"):  # inf * 0 and inf - inf are NaN scores, not errors
        c64 = rows.astype(np.float64)
        s = q64[:, :1] * c64[:, 0] if q64.shape[1] else np.zeros((len(q64), len(c64)))
        for j in range(1, q64.shape[1]):  # column by column: a BLAS may start from 0 and lose -0.0
            s += q64[:, j : j + 1] * c64[:, j]
        return s


def _keys(s, bad):
    """int64 keys, larger is better, with equal floats mapped to equal keys."""
    bits = s.view(np.int64)
    key = np.where(bits < 0, bits ^ _MAX, bits)  # reverse the order of the negative floats
    key[bad] = _MIN
    return key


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
    best_s = np.full((n_q, kk), -np.inf)
    best_i = np.full((n_q, kk), -1, np.int64)
    best_k = np.full((n_q, kk), _MIN, np.int64)
    if kk > 0:
        for lo in range(0, n, block):
            hi = min(lo + block, n)
            width = hi - lo
            s = _scores(q64, corpus[lo:hi])
            bad = np.isnan(s)
            a, b = np.searchsorted(ex_cols, [lo, hi])
            bad[ex_rows[a:b], ex_cols[a:b] - lo] = True
            key = _keys(s, bad)
            m = min(kk, width)
            if m < width:
                thr = np.partition(key, width - m, axis=1)[:, width - m][:, None]
                above, tied = key > thr, key == thr
                need = m - above.sum(axis=1)[:, None]
                keep = above | (tied & (np.cumsum(tied, axis=1) <= need))
                cols = np.nonzero(keep)[1].reshape(n_q, m)  # row-major: index order inside a row
            else:
                cols = np.broadcast_to(np.arange(width), (n_q, width))
            ck = np.concatenate([best_k, np.take_along_axis(key, cols, axis=1)], axis=1)
            cs = np.concatenate([best_s, np.take_along_axis(s, cols, axis=1)], axis=1)
            ci = np.concatenate([best_i, cols + lo], axis=1)
            order = np.argsort(~ck, axis=1, kind="stable")[:, :kk]  # ~key reverses the order
            best_k = np.take_along_axis(ck, order, axis=1)
            best_s = np.take_along_axis(cs, order, axis=1)
            best_i = np.take_along_axis(ci, order, axis=1)
    invalid = best_k == _MIN
    best_i[invalid] = -1
    best_s[invalid] = -np.inf
    return best_i, best_s.astype(queries.dtype)
