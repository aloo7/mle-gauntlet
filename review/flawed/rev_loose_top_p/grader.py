"""FLAWED ON PURPOSE (review exercise): no check looks at which tokens are kept."""

import numpy as np

from gauntlet import Check, checker, close, expect, is_array, rng

CHECKS: list[Check] = []
check = checker(CHECKS)


@check(req="R2", proves="the output is a distribution", obvious=True)
def sums_to_one(sol):
    for s in range(5):
        p = rng(s).dirichlet(np.ones(8))
        out = is_array(sol.nucleus(p, 0.7), (8,), np.float64)
        close(out.sum(), 1.0, atol=1e-12)


@check(req="R1", proves="the most likely token is always kept")
def keeps_the_best_token(sol):
    p = rng(9).dirichlet(np.ones(8))
    expect(sol.nucleus(p, 0.3)[p.argmax()] > 0, "the most likely token was dropped")
