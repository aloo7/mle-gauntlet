# MUTANT: residual is target
# WHY: The famous shortcut: after a rejection sample from p instead of max(p - q, 0). It passes every case where the two draws agree and is off by a few percent in distribution.
"""Mutant of the reference."""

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
        out.append(_draw(p[i], rng.random()))
        return out

    out.append(_draw(p[gamma], rng.random()))
    return out
