"""FLAWED ON PURPOSE (review exercise): enforces an argument and an error the spec never states."""

import numpy as np

from gauntlet import Check, checker, exact_equal, expect, raises

CHECKS: list[Check] = []
check = checker(CHECKS)


@check(req="R1", proves="every index appears once", obvious=True)
def covers_every_index(sol):
    for n, b in ((10, 3), (12, 4), (1, 8), (7, 7)):
        out = sol.batches(n, b, 0)
        exact_equal(sorted(i for batch in out for i in batch), list(range(n)))
        expect(all(len(batch) == b for batch in out[:-1]), "a full batch has the wrong size")


@check(req="R2", proves="the seed, and only the seed, decides the order")
def deterministic(sol):
    np.random.seed(0)
    first = sol.batches(50, 8, 3)
    np.random.seed(1)
    exact_equal(sol.batches(50, 8, 3), first)
    expect(sol.batches(50, 8, 4) != first, "different seeds gave the same order")


@check(req="R1", proves="the short last batch can be dropped")
def drops_the_last_batch(sol):
    out = sol.batches(10, 3, 0, drop_last=True)
    exact_equal([len(b) for b in out], [3, 3, 3])


@check(req="R1", proves="bad sizes are rejected")
def rejects_bad_batch_size(sol):
    raises(ValueError, sol.batches, 10, 0, 0)
