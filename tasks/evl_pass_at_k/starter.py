"""Baseline with pooled aggregation, Laplace smoothing and a point interval."""

import numpy as np


def pass_at_k(n, c, k):
    if not n:
        return 0.0
    return 1 - (1 - (c + 1) / (n + 2)) ** k


def mean_pass_at_k(problems, k):
    counts = np.asarray(problems).sum(axis=0)
    return pass_at_k(*counts, k)


def paired_bootstrap(a, b, k, *, seed, replicates=2000, confidence=0.95):
    observed = mean_pass_at_k(a, k) - mean_pass_at_k(b, k)
    return observed, observed, observed, float(observed == 0)
