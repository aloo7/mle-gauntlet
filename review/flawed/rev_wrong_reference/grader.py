"""FLAWED ON PURPOSE (review exercise): the truth is right, one lucky seed hides the bug."""

from fractions import Fraction

import numpy as np

from gauntlet import Check, checker, close, is_number, rng

CHECKS: list[Check] = []
check = checker(CHECKS)


def truth(cents, correct, n_bins):
    """Exact ECE from integer percentages."""
    bins = {}
    for c, y in zip(cents.tolist(), correct.tolist(), strict=True):
        b = max(-(-c * n_bins // 100) - 1, 0)
        bins.setdefault(b, []).append(Fraction(y) - Fraction(c, 100))
    return float(sum(abs(sum(g)) for g in bins.values()) / len(cents))


def sample(seed, n):
    g = rng(seed)
    cents = g.integers(0, 101, size=n)
    return cents, (g.random(n) < cents / 100).astype(np.int64)


@check(req="R2", proves="the value is right on random data", obvious=True)
def random_data(sol):
    cents, y = sample(1, 6)
    close(is_number(sol.ece(cents / 100, y)), truth(cents, y, 10), atol=1e-9)


@check(req="R1", proves="confidences 0 and 1 land in the end bins")
def ends(sol):
    cents, y = np.array([0, 100, 0, 100]), np.array([0, 1, 1, 0])
    close(is_number(sol.ece(cents / 100, y)), truth(cents, y, 10), atol=1e-9)


@check(req="R1", proves="the number of bins is respected")
def five_bins(sol):
    cents, y = sample(2, 9)
    close(is_number(sol.ece(cents / 100, y, 5)), truth(cents, y, 5), atol=1e-9)


@check(req="R2", proves="one confident mistake costs its whole confidence")
def full_gap(sol):
    close(is_number(sol.ece(np.array([1.0]), np.array([0]))), 1.0, atol=1e-9)


@check(req="R1", proves="a single bin reduces to the overall gap")
def one_bin(sol):
    cents, y = np.array([35, 60, 95]), np.array([0, 1, 0])
    close(is_number(sol.ece(cents / 100, y, 1)), truth(cents, y, 1), atol=1e-9)
