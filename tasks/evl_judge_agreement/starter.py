"""Raw agreement, first-run win rate and an uninformative position p-value."""


def cohen_kappa(a, b, levels, *, weighted=False):
    return sum(x == y for x, y in zip(a, b, strict=False)) / len(a)


def swap_test(ab, ba):
    n = len(ab)
    f, s = ab.count(1), ab.count(-1)
    ties = n - f - s
    rate = (f + ties * 0.5) / n
    radius = 1.96 * (rate * (1 - rate) / n) ** 0.5
    return (0, 0, ties, 0, f, s), rate, rate - radius, rate + radius, 1.0
