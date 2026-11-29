"""Fraction binning and direct NLL on a dense temperature grid."""

from bisect import bisect_left
from fractions import Fraction
from itertools import groupby
from math import log
from operator import itemgetter

import numpy as np

from gauntlet import Check, checker, close, exact_equal, expect, is_number, raises, rng

CHECKS: list[Check] = []
check = checker(CHECKS)


def oracle(p, labels, bins, mode="width", classwise=False):
    rows = [[Fraction(float(x)) for x in row] for row in p]

    def bin_error(samples):
        n = len(samples)
        totals = [Fraction(0)] * bins
        edges = [Fraction(j / bins) for j in range(1, bins)]
        start = 0
        for score, group in groupby(sorted(samples), key=itemgetter(0)):
            entries = list(group)
            end = start + len(entries)
            if mode == "width":
                bin_index = bisect_left(edges, score)
            else:
                bin_index = int(Fraction(bins * (start + end), 2 * n))
            totals[bin_index] += sum(outcome - value for value, outcome in entries)
            start = end
        return sum(map(abs, totals)) / n

    if classwise:
        return sum(
            bin_error([(row[i], label == i) for row, label in zip(rows, labels, strict=True)])
            for i in range(len(rows[0]))
        ) / len(rows[0])
    samples = []
    for row, label in zip(rows, labels, strict=True):
        best = max(row)
        samples.append((best, row.index(best) == label))
    return bin_error(samples)


def compare(got, want):
    close(is_number(got), float(want), atol=1e-12)


def data(confidences):
    p = np.asarray(confidences, dtype=np.float64)
    return np.column_stack((p, 1 - p))


@check(req="R1,R2", proves="absolute residuals aggregate inside each occupied bin", obvious=True)
def ordinary_width(sol):
    p = data([0.62, 0.65, 0.8])
    y = np.array([1, 0, 0])
    compare(sol.ece(p, y), oracle(p, y, 15))


@check(req="R2,R4", proves="zero, one and both sides of a float64 edge are assigned correctly")
def width_edges(sol):
    p = data([0.5, np.nextafter(0.5, 1), 1.0, 1.0])
    y = np.array([0, 1, 1, 0])
    for classwise in (False, True):
        compare(sol.ece(p, y, 2, classwise=classwise), oracle(p, y, 2, classwise=classwise))
    p = data([0.67, 0.71, 1.0])
    y = np.array([0, 1, 1])
    compare(sol.ece(p, y, 4, classwise=True), oracle(p, y, 4, classwise=True))


@check(req="R2", proves="width edges j/b are exact for bin counts that are not powers of two")
def width_edges_any_count(sol):
    # p * b is inexact here, so ceil(p * b) - 1 or int(p * b) misplace the float64 edge j / b.
    # Each case pairs the edge value with a neighbour so a misplacement changes the pooled residual.
    third, two_thirds = 1 / 3, 2 / 3
    cases = [
        (3, [two_thirds, np.nextafter(two_thirds, 1), np.nextafter(two_thirds, 0), 0.6]),
        (10, [0.7, 0.65, 0.9, 0.85, 0.6]),
        (10, [0.7, np.nextafter(0.7, 1), np.nextafter(0.7, 0), 0.75]),
    ]
    for bins, confidences in cases:
        p = data(confidences)
        y = np.arange(len(p)) % 2
        for classwise in (False, True):
            compare(
                sol.ece(p, y, bins, classwise=classwise), oracle(p, y, bins, classwise=classwise)
            )
    # Classwise columns also carry 1 - p, which lands on the edges 1/3 and 3/10.
    for bins, edge in ((3, third), (10, 0.3)):
        p = np.array([[1 - edge, edge], [1 - edge, edge], [0.5, 0.5]])
        y = np.array([1, 0, 0])
        compare(sol.ece(p, y, bins, classwise=True), oracle(p, y, bins, classwise=True))


@check(req="R1", proves="the winner is the lowest index among classes tied at the maximum")
def argmax_ties(sol):
    p = np.array([[0.4, 0.4, 0.2], [0.25, 0.375, 0.375]], dtype=np.float32)
    y = np.array([0, 1])
    compare(sol.ece(p, y, 7), oracle(p, y, 7))


@check(req="R3", proves="a tie group straddling bucket boundaries stays whole at its midpoint")
def mass_ties(sol):
    p = data([0.55, 0.62, 0.62, 0.62, 0.62, 0.62, 0.83, 0.9, 0.91])
    y = np.array([0, 1, 0, 1, 0, 0, 1, 0, 1])
    for bins in (3, 5, 12):
        want = oracle(p, y, bins, "mass")
        for order in (np.arange(len(y)), rng(416).permutation(len(y))):
            compare(sol.ece(p[order], y[order], bins, binning="mass"), want)


@check(req="R3,R4", proves="columnwise bins include classes that never win or have labels")
def classwise_all_columns(sol):
    p = np.array([[0.61, 0.19, 0.1, 0.1], [0.2, 0.6, 0.2, 0], [0.55, 0.25, 0.2, 0]])
    y = np.array([0, 1, 2])
    for mode in ("width", "mass"):
        compare(sol.ece(p, y, 4, binning=mode, classwise=True), oracle(p, y, 4, mode, True))


def nll(beta, x, labels):
    # Express NLL as log sum exp of the gaps from the true class directly.
    gaps = x - x[np.arange(len(labels)), labels, None]
    with np.errstate(under="ignore"):
        return np.logaddexp.reduce(np.asarray(beta)[..., None, None] * gaps, axis=-1).mean(-1)


X = np.array([[3, 0, -1], [0, 4, 1], [4, 0, 0], [2, 0, -1], [1, 0, 3], [1, 1, 2.0]])
Y = np.array([0, 1, 1, 0, 2, 2])


def fit(sol, x, y):
    with np.errstate(over="raise", divide="raise", invalid="raise", under="ignore"):
        t = is_number(sol.fit_temperature(x, y))
    expect(0.05 <= t <= 20, "temperature outside the closed interval")
    return t


@check(req="R5", proves="an interior fit beats a dense NLL search and is stationary")
def interior_optimum(sol):
    t = fit(sol, X, Y)
    best = float(nll(np.linspace(0.05, 20, 4097), X, Y).min())
    value = float(nll(1 / t, X, Y))
    expect(value <= best + 2e-10, "fit missed the dense-search optimum")
    expect(value <= nll(1.0, X, Y) + 2e-10, "fit raised NLL")
    step = 1e-5
    derivative = (nll(1 / t + step, X, Y) - nll(1 / t - step, X, Y)) / (2 * step)
    close(derivative, 0.0, atol=2e-7)
    # Identical binary rows with three correct labels need odds 3:1.
    for gap in (0.075, 16.0):
        t = fit(sol, np.tile([gap, 0.0], (4, 1)), np.array([0, 0, 0, 1]))
        close(t, gap / log(3), rtol=2e-6, atol=3e-8)


@check(req="R5", proves="strongly separable and anti-aligned examples hit opposite exact bounds")
def boundary_optima(sol):
    x = np.array([[1000, 1000, 0], [0, 300, -300]], dtype=np.float64)
    exact_equal(fit(sol, x, np.array([1, 1])), 0.05)
    exact_equal(fit(sol, x, np.array([2, 2])), 20.0)
    # Odds 3:1 require an unconstrained temperature below 0.05 despite one mistake.
    exact_equal(fit(sol, np.tile([0.03, 0.0], (4, 1)), np.array([0, 0, 0, 1])), 0.05)


@check(
    req="R5", proves="flat likelihood has the canonical temperature even with row-dependent shifts"
)
def flat_likelihood(sol):
    exact_equal(fit(sol, np.array([[6.0], [-9.0]]), np.array([0, 0])), 1.0)
    exact_equal(fit(sol, np.array([[0.0, 0.0], [7.0, 7.0]]), np.array([0, 1])), 1.0)


@check(req="R5", proves="extreme logits may coexist with a finite interior optimum")
def extreme_logits(sol):
    x = np.array([[1e6, -1e6], [-1e6, 1e6], [0.5, 0], [0.5, 0], [2, 0]], dtype=np.float64)
    y = np.array([0, 1, 1, 0, 0])
    t = fit(sol, x, y)
    best = float(nll(np.linspace(0.05, 20, 4097), x, y).min())
    expect(nll(1 / t, x, y) <= best + 2e-10, "extreme rows shifted the interior optimum")


@check(req="R6", proves="per-row translations and rescaling preserve the fit algebraically")
def shift_and_scale(sol):
    t = fit(sol, X, Y)
    offsets = np.array([200000, -100000, 300000, 4, -20, 34])[:, None]
    close(fit(sol, (X + offsets).astype(np.float32), Y), t, rtol=2e-6, atol=3e-8)
    for factor in (0.375, 2.75):
        close(fit(sol, factor * X, Y), factor * t, rtol=2e-6, atol=3e-8)


@check(req="R7", proves="malformed inputs raise ValueError through both entry points")
def validation(sol):
    y = np.array([0])
    for x, labels in [
        (np.array([[0.5, 0.5]]), np.array([-1])),
        (np.array([[0.5, 0.5]]), np.array([2])),
        (np.array([[0.5, 0.5]]), np.array([[0]])),
        (np.array([[0.5, 0.5]]), np.array([0, 0])),
        (np.array([[np.nan, 0.5]]), y),
        (np.array([0.5, 0.5]), y),
        (np.empty((0, 2)), np.array([], dtype=int)),
        (np.empty((1, 0)), y),
    ]:
        raises(ValueError, sol.ece, x, labels)
        raises(ValueError, sol.fit_temperature, x, labels)
    for x in (np.array([[0.7, 0.4]]), np.array([[-0.1, 1.1]]), np.array([[1.0000005]])):
        raises(ValueError, sol.ece, x, y)
    # Row sums inside the 1e-6 tolerance are accepted, those just outside it are rejected.
    ece_ok = sol.ece(np.array([[0.5, 0.5000005]]), y)
    close(is_number(ece_ok), float(oracle(np.array([[0.5, 0.5000005]]), y, 15)), atol=1e-12)
    for x in (np.array([[0.5, 0.500005]]), np.array([[0.5, 0.499995]])):
        raises(ValueError, sol.ece, x, y)
    for kwargs in ({"bins": 0}, {"bins": -1}, {"binning": "other"}):
        raises(ValueError, sol.ece, np.array([[1.0]]), y, **kwargs)
    raises(ValueError, sol.fit_temperature, np.array([[1e6 + 1]]), y)
