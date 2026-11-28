"""Reference: draft all tokens, one batched target call, then verify left to right.

Every token is produced by `_draw`, an inverse-CDF draw on a left to right float64 cumulative sum,
so the order and number of `rng.random()` calls is fixed by the spec and a scripted generator can
replay a step exactly.
"""

import numpy as np


def _draw(weights, t):
    """Smallest index with cumsum(weights)[i] > t, else (rounding) the last positive index."""
    c = np.cumsum(weights)
    i = int(np.searchsorted(c, t, side="right"))
    if i >= len(c):
        i = int(np.flatnonzero(weights > 0)[-1])
    return i


def speculative_step(target_fn, draft_fn, prefix, gamma, rng, stop_token=None):
    if gamma < 0:
        raise ValueError("gamma must be >= 0")
    base = [int(t) for t in prefix]

    drafts, q = [], []
    for _ in range(gamma):
        qi = np.asarray(draft_fn(base + drafts), dtype=np.float64)
        q.append(qi)
        drafts.append(_draw(qi, rng.random()))

    # One batched call: row i scores the context that holds the first i draft tokens.
    p = np.asarray(target_fn([base + drafts[:i] for i in range(gamma + 1)]), dtype=np.float64)

    out = []
    for i, x in enumerate(drafts):
        u = rng.random()
        if u * q[i][x] < p[i][x]:
            out.append(x)
            if stop_token is not None and x == stop_token:
                return out
            continue
        residual = np.maximum(p[i] - q[i], 0.0)
        total = float(np.cumsum(residual)[-1])
        u2 = rng.random()
        # total == 0 only through rounding: the target and draft rows then agree to the last bit.
        out.append(_draw(residual, u2 * total) if total > 0 else _draw(p[i], u2))
        return out

    out.append(_draw(p[gamma], rng.random()))
    return out
