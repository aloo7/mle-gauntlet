# MUTANT: Uses absolute distance for ordinal agreement.
# WHY: Linear and quadratic weighting have similar APIs.
"""Use exact integer disagreement numerators and a direct swap accounting."""

from collections import Counter
from math import comb, sqrt


def cohen_kappa(a, b, levels, *, weighted=False):
    n = len(a)
    if not n or n != len(b) or levels <= 0:
        raise ValueError("invalid label sequences or level count")
    if any(not 0 <= label < levels for labels in (a, b) for label in labels):
        raise ValueError("label outside the declared levels")
    pairs = list(zip(a, b, strict=True))
    if weighted:
        observed = sum(abs(x - y) for x, y in pairs)
        # Expand the square across the independent draws using marginal moments.
        left, right = Counter(a), Counter(b)
        expected = sum(abs(x - y) * left[x] * right[y] for x in left for y in right)
    else:
        observed = sum(x != y for x, y in pairs)
        left, right = Counter(a), Counter(b)
        expected = n * n - sum(count * right[label] for label, count in left.items())
    return (expected - n * observed) / expected if expected else 1.0


def swap_test(ab, ba):
    n = len(ab)
    if not n or n != len(ba):
        raise ValueError("swap sequences need equal positive lengths")
    if any(v not in (-1, 0, 1) for verdicts in (ab, ba) for v in verdicts):
        raise ValueError("invalid verdict")
    groups = Counter(zip(ab, ba, strict=True))
    f, s = groups[1, 1], groups[-1, -1]
    mixed = groups[0, 1] + groups[0, -1] + groups[1, 0] + groups[-1, 0]
    counts = (groups[1, -1], groups[-1, 1], groups[0, 0], mixed, f, s)
    total = f + s
    tail = sum(comb(total, i) for i in range(min(f, s) + 1))
    p = min(1.0, (2 * tail) / (1 << total))

    # AB contributes (1+verdict)/2 and BA contributes (1-verdict)/2.
    w = 0.5 + (sum(ab) - sum(ba)) / (4 * n)
    z = 1.959963984540054
    z2 = z * z
    center = (n * w + z2 / 2) / (n + z2)
    radius = z * sqrt(n * w * (1 - w) + z2 / 4) / (n + z2)
    return counts, w, center - radius, center + radius, p
