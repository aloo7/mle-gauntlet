"""FLAWED ON PURPOSE (review exercise): the tolerance is below float64 rounding error."""

import numpy as np

from gauntlet import Check, checker, close, is_number, rng

CHECKS: list[Check] = []
check = checker(CHECKS)


@check(req="R1", proves="the value is right", obvious=True)
def matches_numpy(sol):
    for s in range(6):
        x = rng(s).normal(3, 2, size=200)
        close(is_number(sol.variance(x)), np.var(x), rtol=1e-16)


@check(req="R2", proves="a large offset does not destroy the result")
def survives_shift(sol):
    x = rng(20).normal(0, 1, size=300)
    close(is_number(sol.variance(x + 1e6)), np.var(x), rtol=1e-6)


@check(req="R3", proves="one sample has no spread")
def one_sample(sol):
    close(is_number(sol.variance(np.array([4.5]))), 0.0)
