# MUTANT: Draws independent bootstrap rows for the two models.
# WHY: A marginal bootstrap can be reused for each model.
"""Evaluate the product for the miss probability in log space."""

import math

import numpy as np


def pass_at_k(n, c, k):
    if not (0 <= n <= 1_000_000 and 0 <= c <= n and 0 <= k <= n):
        raise ValueError("invalid counts or k")
    if not c or not k:
        return 0.0
    if k > n - c:
        return 1.0
    # The miss probability is symmetric in k and c. Use the shorter product.
    size, excluded = sorted((c, k))
    log_miss = math.fsum(math.log1p(-excluded / (n - j)) for j in range(size))
    return -math.expm1(log_miss)


def mean_pass_at_k(problems, k):
    if not problems:
        raise ValueError("no problems")
    return math.fsum(pass_at_k(n, c, k) for n, c in problems) / len(problems)


def paired_bootstrap(a, b, k, *, seed, replicates=2000, confidence=0.95):
    if not a or len(a) != len(b) or replicates <= 0 or not 0 < confidence < 1:
        raise ValueError("invalid bootstrap design")
    d = np.array(
        [pass_at_k(*left, k) - pass_at_k(*right, k) for left, right in zip(a, b, strict=True)]
    )
    observed = float(d.mean())
    indices = np.random.default_rng(seed).integers(0, len(d), size=(replicates, len(d)))
    left = np.array([pass_at_k(*row, k) for row in a])
    right = np.array([pass_at_k(*row, k) for row in b])
    samples = left[indices].mean(axis=1) - right[indices[::-1]].mean(axis=1)
    tail = (1 - confidence) / 2
    lo, hi = np.quantile(samples, (tail, 1 - tail), method="linear")
    extreme = np.count_nonzero(np.abs(samples - observed) + 1e-12 >= abs(observed))
    return observed, float(lo), float(hi), (1 + extreme) / (replicates + 1)
