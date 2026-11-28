"""Use exact integer combinations and count each sampled problem's multiplicity."""

from fractions import Fraction
from math import comb

import numpy as np


def _score(n, c, k):
    if not (0 <= n <= 1_000_000 and 0 <= c <= n and 0 <= k <= n):
        raise ValueError("invalid counts or k")
    # Symmetry gives a smaller exact combination without computing a huge C(n, k).
    sample, successes = sorted((k, c))
    total = comb(n, sample)
    return Fraction(total - comb(n - successes, sample), total)


def pass_at_k(n, c, k):
    return float(_score(n, c, k))


def mean_pass_at_k(problems, k):
    if not problems:
        raise ValueError("no problems")
    return float(sum(_score(n, c, k) for n, c in problems) / len(problems))


def paired_bootstrap(a, b, k, *, seed, replicates=2000, confidence=0.95):
    if len(a) != len(b) or not a or replicates <= 0 or not 0 < confidence < 1:
        raise ValueError("invalid bootstrap design")
    m = len(a)
    changes = np.array([float(_score(*x, k) - _score(*y, k)) for x, y in zip(a, b, strict=True)])
    observed = float(changes.mean())
    draws = np.random.default_rng(seed).integers(0, m, size=(replicates, m))
    counts = np.zeros((replicates, m), dtype=np.int64)
    np.add.at(counts, (np.arange(replicates)[:, None], draws), 1)
    means = np.sort((counts * changes).sum(axis=1) / m)
    tail = (1 - confidence) / 2
    lo, hi = np.interp(np.array([tail, 1 - tail]) * (replicates - 1), np.arange(replicates), means)
    p = (1 + np.count_nonzero(np.abs(means - observed) + 1e-12 >= abs(observed))) / (replicates + 1)
    return observed, float(lo), float(hi), p
