"""Starter: draft, verify, resample. It reads like the paper and is wrong in several places."""

import numpy as np


def _sample(probs, u):
    return int(np.searchsorted(np.cumsum(probs), u))


def speculative_step(target_fn, draft_fn, prefix, gamma, rng, stop_token=None):
    context = list(prefix)
    drafts, qs = [], []
    for _ in range(gamma):
        q = draft_fn(context)
        qs.append(q)
        x = _sample(q, rng.random())
        drafts.append(x)
        context.append(x)

    base = context[: len(context) - gamma]
    out = []
    for i, x in enumerate(drafts):
        p = target_fn([base + drafts[:i]])[0]
        q = qs[i]
        if rng.random() <= min(1.0, p[x] / q[x]):
            out.append(x)
            continue
        out.append(_sample(p, rng.random()))
        return out

    p = target_fn([base + drafts])[0]
    out.append(_sample(p, rng.random()))
    return out
