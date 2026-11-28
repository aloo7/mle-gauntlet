"""Starter: the first version most people write. It works on a friendly example."""

import numpy as np


def filtered_probs(
    logits,
    temperature=1.0,
    top_k=0,
    top_p=1.0,
    min_p=0.0,
    repetition_penalty=1.0,
    prev_tokens=None,
):
    x = np.asarray(logits)
    if prev_tokens is not None:
        for b, toks in enumerate(prev_tokens):
            for t in toks:
                x[b, t] /= repetition_penalty
    x /= temperature
    p = np.exp(x)
    p /= p.sum()
    if top_k > 0:
        kth = np.sort(p, axis=1)[:, -top_k][:, None]
        p = np.where(p >= kth, p, 0.0)
        p /= p.sum(axis=1, keepdims=True)
    if top_p < 1.0:
        order = np.argsort(-p, axis=1)
        sp = np.take_along_axis(p, order, axis=1)
        keep_sorted = np.cumsum(sp, axis=1) <= top_p
        keep = np.zeros_like(keep_sorted)
        np.put_along_axis(keep, order, keep_sorted, axis=1)
        p = np.where(keep, p, 0.0)
        p /= p.sum(axis=1, keepdims=True)
    return p


def sample(probs, u):
    cdf = np.cumsum(probs, axis=1)
    return np.array([np.searchsorted(c, x) for c, x in zip(cdf, u)])
