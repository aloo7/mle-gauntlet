"""Count occupied contingency cells and use an exact orientation credit table."""

from collections import Counter
from fractions import Fraction
from math import sqrt


def cohen_kappa(a, b, levels, *, weighted=False):
    if not a or len(a) != len(b) or levels < 1:
        raise ValueError("invalid design")
    if any(x not in range(levels) for x in (*a, *b)):
        raise ValueError("invalid labels")
    cells = Counter(zip(a, b, strict=True))
    left, right = Counter(), Counter()
    observed = 0

    def distance(x, y):
        return (x - y) ** 2 if weighted else int(x != y)

    for (x, y), count in cells.items():
        left[x] += count
        right[y] += count
        observed += count * distance(x, y)
    expected = sum(left[x] * right[y] * distance(x, y) for x in left for y in right)
    return float(1 - Fraction(len(a) * observed, expected)) if expected else 1.0


TABLE = {
    (1, -1): (0, 4),
    (-1, 1): (1, 0),
    (0, 0): (2, 2),
    (1, 0): (3, 3),
    (0, -1): (3, 3),
    (-1, 0): (3, 1),
    (0, 1): (3, 1),
    (1, 1): (4, 2),
    (-1, -1): (5, 2),
}


def swap_test(ab, ba):
    if not ab or len(ab) != len(ba):
        raise ValueError("invalid design")
    counts = [0] * 6
    credit = 0
    for pair in zip(ab, ba, strict=True):
        if pair not in TABLE:
            raise ValueError("invalid verdict")
        group, points = TABLE[pair]
        counts[group] += 1
        credit += points
    f, s = counts[4:]
    total = f + s
    coefficient = mass = 1
    for k in range(min(f, s)):
        coefficient = coefficient * (total - k) // (k + 1)
        mass += coefficient
    p = float(min(Fraction(1), Fraction(mass * 2, 2**total)))

    n = len(ab)
    w = credit / (4 * n)
    z = 1.959963984540054
    scale = 1 + z**2 / n
    center = (w + z**2 / (2 * n)) / scale
    radius = z * sqrt((w * (1 - w) + z**2 / (4 * n)) / n) / scale
    return tuple(counts), w, center - radius, center + radius, p
