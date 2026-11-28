"""Group sorted confidence records and fit with safeguarded Newton steps."""

from bisect import bisect_left
from itertools import groupby
from math import fsum

import numpy as np


def _validate(x, y):
    if x.ndim != 2 or not x.size or y.shape != x.shape[:1]:
        raise ValueError("incompatible shapes")
    a = x.astype(float)
    if not np.isfinite(a).all() or min(y) < 0 or max(y) >= a.shape[1]:
        raise ValueError("invalid matrix or labels")
    return a


def ece(probabilities, labels, bins=15, *, binning="width", classwise=False):
    a = _validate(probabilities, labels)
    if bins < 1 or binning not in {"width", "mass"}:
        raise ValueError("invalid binning")
    if a.min() < 0 or a.max() > 1 or max(abs(fsum(row) - 1) for row in a) > 1e-6:
        raise ValueError("invalid probabilities")
    edges = [j / bins for j in range(1, bins)]

    def grouped_error(records):
        residuals = [[] for _ in range(bins)]
        start = 0
        for p, group in groupby(sorted(records), key=lambda row: row[0]):
            deltas = [int(hit) - p for _, hit in group]
            stop = start + len(deltas)
            index = bisect_left(edges, p)
            if binning == "mass":
                index = (start + stop) * bins // (2 * len(records))
            residuals[index].extend(deltas)
            start = stop
        return fsum(abs(fsum(values)) for values in residuals) / len(records)

    if classwise:
        return (
            fsum(
                grouped_error(list(zip(column, labels == i, strict=True)))
                for i, column in enumerate(a.T)
            )
            / a.shape[1]
        )
    winners = [max(range(len(row)), key=row.__getitem__) for row in a]
    return grouped_error(
        [(row[w], w == label) for row, w, label in zip(a, winners, labels, strict=True)]
    )


def fit_temperature(logits, labels):
    a = _validate(logits, labels)
    if np.abs(a).max() > 1e6:
        raise ValueError("logit outside supported range")
    delta = a - a[np.arange(len(a)), labels, None]
    if not delta.any():
        return 1.0
    if delta.max() <= 0:
        return 0.05
    centered = delta - delta.max(axis=1, keepdims=True)

    def slope_and_curvature(beta):
        with np.errstate(under="ignore"):
            weights = np.exp(centered * beta)
            weights /= weights.sum(axis=1, keepdims=True)
            mean = (weights * delta).sum(axis=1)
            var = (weights * (delta - mean[:, None]) ** 2).sum(axis=1)
        return fsum(mean), fsum(var)

    left, right = 0.05, 20.0
    if slope_and_curvature(left)[0] >= 0:
        return 20.0
    if slope_and_curvature(right)[0] <= 0:
        return 0.05
    beta = 1.0
    for _ in range(120):
        slope, curvature = slope_and_curvature(beta)
        if slope > 0:
            right = beta
        else:
            left = beta
        span = right - left
        proposed = beta - slope / curvature if curvature else left
        if left + span / 4 < proposed < right - span / 4:
            beta = proposed
        else:
            beta = (left + right) / 2
    return 1 / beta
