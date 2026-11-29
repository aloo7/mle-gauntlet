"""Independent truth from combinatorial counts, exact fractions and a coverage experiment."""

from fractions import Fraction
from math import comb, floor

from gauntlet import Check, checker, close, exact_equal, expect, is_number, raises, rng
from gauntlet.checks import seed_offset

CHECKS: list[Check] = []
check = checker(CHECKS)


def truth(n, c, k):
    return Fraction(comb(n, k) - comb(n - c, k), comb(n, k))


def compare(got, want):
    close(is_number(got), float(want), atol=1e-12)


def interval(sol, a, b, k, seed, replicates, confidence):
    got = sol.paired_bootstrap(a, b, k, seed=seed, replicates=replicates, confidence=confidence)
    expect(type(got) is tuple and len(got) == 4, "expected four-value tuple")
    return tuple(is_number(component) for component in got)


def oracle(a, b, k, seed, replicates, confidence):
    deltas = [truth(*left, k) - truth(*right, k) for left, right in zip(a, b, strict=True)]
    m = len(deltas)
    observed = sum(deltas) / m
    draws = rng(seed).integers(0, m, size=(replicates, m))
    ordered = sorted(sum(deltas[i] for i in row) / m for row in draws)

    def percentile(q):
        index = (replicates - 1) * q
        lower = floor(index)
        upper = min(lower + 1, replicates - 1)
        return ordered[lower] + (index - lower) * (ordered[upper] - ordered[lower])

    tail = (1 - confidence) / 2
    count = sum(abs(v - observed) + Fraction(1, 10**12) >= abs(observed) for v in ordered)
    return observed, percentile(tail), percentile(1 - tail), Fraction(1 + count, replicates + 1)


@check(req="R1", proves="one draw has the empirical success probability", obvious=True)
def one_draw(sol):
    for n, c in [(4, 1), (10, 6), (7, 7)]:
        compare(sol.pass_at_k(n, c, 1), Fraction(c, n))


@check(req="R1", proves="distinct attempts give exact combinatorial probabilities")
def without_replacement(sol):
    for n, c, k in [(7, 2, 3), (12, 3, 8), (10**6, 1, 2), (10**6, 5, 100)]:
        compare(sol.pass_at_k(n, c, k), truth(n, c, k))


@check(req="R1", proves="empty and guaranteed samples have exact endpoints")
def endpoints(sol):
    for args, want in [((0, 0, 0), 0), ((8, 3, 0), 0), ((8, 0, 3), 0), ((8, 3, 6), 1)]:
        exact_equal(is_number(sol.pass_at_k(*args)), float(want))


@check(req="R2", proves="invalid counts and aggregate inputs raise even on shortcut paths")
def rejects_invalid_inputs(sol):
    for args in [(2, 0, 3), (2, -1, 0), (2, 3, 0), (2, 0, -1), (-1, 0, 0), (1000001, 0, 0)]:
        raises(ValueError, sol.pass_at_k, *args)
    raises(ValueError, sol.mean_pass_at_k, [], 0)
    raises(ValueError, sol.mean_pass_at_k, [(2, 0), (1, 0)], 2)
    a = [(1, 1)]
    for left, right, kwargs in [
        ([], [], {}),
        (a, [], {}),
        # Both sequences nonempty: a truncating zip would return a plausible tuple.
        (a * 2, a, {}),
        (a, a * 2, {}),
        (a, [(0, 0)], {}),
        (a, a, {"replicates": 0}),
        (a, a, {"replicates": -1}),
        (a, a, {"confidence": 0}),
        (a, a, {"confidence": 1}),
        (a, a, {"confidence": float("nan")}),
    ]:
        raises(ValueError, sol.paired_bootstrap, left, right, 1, seed=0, **kwargs)


@check(req="R3", proves="weights come from problems and the signed difference is A minus B")
def macro_weight(sol):
    a, b = [(1, 1), (10000, 0)], [(8, 1), (10, 1)]
    compare(sol.mean_pass_at_k(tuple(a), 1), Fraction(1, 2))
    compare(interval(sol, a, b, 1, 3, 5, 0.8)[0], Fraction(31, 80))


@check(req="R4", proves="paired indices preserve a constant pairwise improvement")
def joint_resampling(sol):
    a = [(10, 1), (10, 6), (10, 5), (10, 9)]
    b = [(10, 0), (10, 5), (10, 4), (10, 8)]
    close(interval(sol, a, b, 1, 76, 51, 0.95)[:3], (0.1, 0.1, 0.1), atol=1e-12)


@check(req="R4,R5", proves="seeded bootstrap agrees with an exact two-problem enumeration")
def enumerated_bootstrap(sol):
    seed = 52
    # For differences [0, 1], the four possible index rows produce [0, 1/2, 1/2, 1].
    a, b = [(1, 0), (1, 1)], [(1, 0), (1, 0)]
    outcomes = {(0, 0): 0.0, (0, 1): 0.5, (1, 0): 0.5, (1, 1): 1.0}
    draws = rng(seed).integers(0, 2, size=(23, 2))
    values = sorted(outcomes[tuple(row)] for row in draws)
    # At confidence 0.85, interpolate at indexes 1.65 and 20.35.
    lo = 0.35 * values[1] + 0.65 * values[2]
    hi = 0.65 * values[20] + 0.35 * values[21]
    want = (0.5, lo, hi, (1 + values.count(0.0) + values.count(1.0)) / 24)
    close(interval(sol, a, b, 1, [seed, seed_offset()], 23, 0.85), want, atol=1e-12)


@check(req="R4,R5", proves="interpolation and signed centered inference are deterministic")
def varied_percentiles(sol):
    source = rng(73)
    a = [(12, int(c)) for c in source.integers(1, 8, size=7)]
    b = [(17, int(c)) for c in source.integers(1, 8, size=7)]
    for seed, count, confidence in [(53, 26, 0.84), (67, 1, 0.38), (19, 43, 0.65)]:
        want = oracle(a, b, 3, seed, count, confidence)
        args = (a, b, 3, [seed, seed_offset()], count, confidence)
        got = interval(sol, *args)
        close(got, tuple(map(float, want)), atol=1e-12)
        exact_equal(interval(sol, *args), got)


@check(req="R5", proves="ties enter the null tail and zero tail gets the plus-one correction")
def p_value_extremes(sol):
    a, b = [(1, 1)] * 4, [(1, 0)] * 4
    compare(interval(sol, a, b, 1, 8, 17, 0.95)[3], Fraction(1, 18))
    compare(interval(sol, a, a, 1, 8, 17, 0.95)[3], 1)
    default = sol.paired_bootstrap(a, b, 1, seed=8)
    expect(type(default) is tuple and len(default) == 4, "expected four-value tuple")
    compare(default[3], Fraction(1, 2001))
    # A positive observed gap smaller than the cushion makes every zero centered draw count.
    a, b = [(1000000, 999998)], [(900000, 899998)]
    compare(interval(sol, a, b, 2, 8, 17, 0.95)[3], 1)


@check(req="R6", proves="percentile intervals cover an independent population mean")
def frequentist_coverage(sol):
    # One-sided Binomial(128, p) acceptance at 95 successes. Alpha < 0.001 at p >= .85,
    # and power > .98 at p <= .65. The discrete symmetric population has generous margin.
    source = rng(303)
    batches = source.integers(0, 2, size=(128, 32))
    seeds = source.integers(0, 2**32, size=128)
    covered = 0
    for batch, seed in zip(batches, seeds, strict=True):
        a = [(1, int(c)) for c in batch]
        b = [(1, 1 - c) for _, c in a]
        _, lo, hi, _ = interval(sol, a, b, 1, int(seed), 511, 0.95)
        covered += lo <= 1e-12 and hi >= -1e-12
    expect(covered >= 95, f"only {covered}/128 intervals covered zero")
