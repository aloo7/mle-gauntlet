"""FLAWED ON PURPOSE (review exercise): unseeded draws, and a threshold of about one sigma."""

import numpy as np

from gauntlet import Check, checker, exact_equal, expect

CHECKS: list[Check] = []
check = checker(CHECKS)


@check(req="R1", proves="the sample has the right size", obvious=True)
def right_size(sol):
    g = np.random.default_rng(0)
    exact_equal(len(sol.reservoir(iter(range(20)), 5, g)), 5)
    exact_equal(len(sol.reservoir(iter(range(3)), 5, g)), 3)


@check(req="R2", proves="the last item is sampled at the right rate")
def last_item_rate(sol):
    g = np.random.default_rng()
    hits = sum(9 in sol.reservoir(iter(range(10)), 3, g) for _ in range(200))
    # The standard deviation of the rate is sqrt(0.3 * 0.7 / 200) = 0.032.
    expect(abs(hits / 200 - 0.3) < 0.04, f"rate {hits / 200}")
