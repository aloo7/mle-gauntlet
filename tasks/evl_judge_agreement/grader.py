"""Exact disagreement probabilities and hand-decoded orientation pairs."""

from decimal import Decimal, localcontext
from fractions import Fraction
from math import comb

from gauntlet import Check, checker, close, exact_equal, expect, is_number, raises

CHECKS: list[Check] = []
check = checker(CHECKS)


def oracle(a, b, weighted):
    n = len(a)

    def cost(x, y):
        return (x - y) ** 2 if weighted else int(x != y)

    actual = Fraction(sum(cost(x, y) for x, y in zip(a, b, strict=True)), n)
    independent = Fraction(sum(cost(x, y) for x in a for y in b), n * n)
    return 1 - actual / independent if independent else Fraction(1)


def swap(sol, ab, ba):
    result = sol.swap_test(ab, ba)
    expect(type(result) is tuple and len(result) == 5, "expected the five-field tuple")
    counts, *values = result
    expect(type(counts) is tuple and len(counts) == 6, "expected six group counts")
    expect(all(type(c) is int and c >= 0 for c in counts), "expected nonnegative integer counts")
    return counts, *[is_number(v) for v in values]


@check(req="R1", proves="observed and expected disagreements use separate pairings", obvious=True)
def ordinary_kappa(sol):
    a, b = [0, 0, 1, 2, 3, 3, 4], [0, 1, 1, 3, 1, 2, 4]
    close(sol.cohen_kappa(a, b, 5), float(oracle(a, b, False)), atol=1e-12)


@check(req="R2", proves="squared distances preserve nonuniform gaps across unused labels")
def ordinal_distance(sol):
    a, b = (0, 0, 1, 1, 4, 6), (1, 4, 0, 6, 4, 6)
    close(sol.cohen_kappa(a, b, 8, weighted=True), float(oracle(a, b, True)), atol=1e-12)
    close(sol.cohen_kappa(b, a, 8, weighted=True), float(oracle(a, b, True)), atol=1e-12)


@check(req="R1,R2", proves="constant agreement and constant disagreement have distinct conventions")
def degenerate_kappa(sol):
    for weighted in (False, True):
        for level, label in ((1, 0), (5, 3)):
            exact_equal(is_number(sol.cohen_kappa([label], [label], level, weighted=weighted)), 1.0)
        close(sol.cohen_kappa([1] * 3, [2] * 3, 4, weighted=weighted), 0.0, atol=1e-12)


@check(req="R1,R2", proves="skewed marginals still give negative kappa for systematic disagreement")
def concentrated_marginals(sol):
    # There are only two off-diagonal observations, but independence predicts 2*49/50**2.
    a, b = [0] * 49 + [2], [2] + [0] * 49
    for weighted in (False, True):
        close(sol.cohen_kappa(a, b, 3, weighted=weighted), float(Fraction(-1, 49)), atol=1e-12)


@check(req="R3", proves="all six groups are decoded after reversing orientation")
def decode_pairs(sol):
    ab = (1, -1, 0, 1, 0, 1, 1, 1, 1, -1)
    ba = (-1, 1, 0, 0, 1, 1, 1, 1, 1, -1)
    exact_equal(swap(sol, ab, ba)[0], (1, 1, 1, 2, 4, 1))
    # Exact one-pair cases distinguish both directions of each tied and untied outcome.
    groups = [
        [(1, -1)],
        [(-1, 1)],
        [(0, 0)],
        [(1, 0), (-1, 0), (0, 1), (0, -1)],
        [(1, 1)],
        [(-1, -1)],
    ]
    for group, pairs in enumerate(groups):
        for first, second in pairs:
            exact_equal(swap(sol, [first], [second])[0], tuple(int(i == group) for i in range(6)))


@check(
    req="R5", proves="one tie contributes quarter credit while double ties and switches give half"
)
def corrected_tie_credit(sol):
    ab, ba = [1, 0, -1, 0, 1], [0, -1, 0, 0, 1]
    # Pair credits are 3/4, 3/4, 1/4, 1/2, 1/2, for a mean of 11/20.
    close(swap(sol, ab, ba)[1], float(Fraction(11, 20)), atol=1e-12)
    close(swap(sol, ba, ab)[1], float(Fraction(9, 20)), atol=1e-12)


@check(req="R4", proves="the exact two-sided tail is inclusive and ignores other outcomes")
def binomial_tail(sol):
    for f, s in ((4, 1), (1, 4), (2, 2), (0, 0), (3, 2), (6, 0)):
        position = [1] * f + [-1] * s
        a, b = [*position, 1, -1, 0, 1], [*position, -1, 1, 0, 0]
        # Enumerate the outcomes in both tails directly.
        n = f + s
        tail = sum(comb(n, i) for i in range(n + 1) if abs(2 * i - n) >= abs(f - s))
        close(swap(sol, a, b)[4], float(Fraction(tail, 2**n)), rtol=1e-12)


@check(
    req="R4", proves="a tiny exact p-value is preserved instead of approximated or rounded to zero"
)
def binomial_small_p(sol):
    a = [1] * 900
    close(swap(sol, a, a)[4], float(Fraction(1, 2**899)), rtol=1e-12)


def wilson_truth(credit, n):
    with localcontext() as ctx:
        ctx.prec = 40
        z = Decimal("1.959963984540054")
        win = Decimal(credit.numerator) / credit.denominator
        # Wilson is the interval of null probabilities that satisfy the score test.
        factor = n + z * z
        center = n * win + z * z / 2
        radius = z * (n * win * (1 - win) + z * z / 4).sqrt()
        return float((center - radius) / factor), float((center + radius) / factor)


@check(
    req="R6", proves="Wilson uses examples rather than verdict count and retains fractional credit"
)
def wilson_by_problem(sol):
    for a, b, credit in ((0, -1, Fraction(3, 4)), (1, -1, Fraction(1)), (-1, 1, Fraction(0))):
        for n in (1, 7):
            close(swap(sol, [a] * n, [b] * n)[2:4], wilson_truth(credit, n), atol=1e-12)


@check(req="R7", proves="invalid inputs raise before computing either statistic")
def rejects_bad_labels(sol):
    for a, b, levels in (
        ([], [], 2),
        ([0], [0, 0], 2),
        ([0], [0], 0),
        ([-1], [1], 2),
        ([0], [2], 2),
    ):
        raises(ValueError, sol.cohen_kappa, a, b, levels)
    for a, b in (([], []), ([0], [0, 0]), ([0], [2]), ([-2], [0])):
        raises(ValueError, sol.swap_test, a, b)
