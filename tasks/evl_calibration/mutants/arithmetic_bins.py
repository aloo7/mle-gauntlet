# MUTANT: Bins width buckets by ceil(p * b) - 1 instead of comparing against the float64 edges j / b.
# WHY: It is the textbook closed-right bin formula and is exact whenever b is a power of two.
"""Accumulate bin residuals and bisect the convex objective's derivative."""

import numpy as np


def _matrix(a, labels):
    if a.ndim != 2 or not all(a.shape) or labels.shape != (a.shape[0],):
        raise ValueError("incompatible shapes")
    if not np.isfinite(a).all() or np.any(labels < 0) or np.any(labels >= a.shape[1]):
        raise ValueError("nonfinite data or invalid labels")
    return a.astype(np.float64)


def _ece(confidence, target, bins, binning):
    if binning == "width":
        indices = np.clip(np.ceil(confidence * bins).astype(np.int64) - 1, 0, bins - 1)
    else:
        _, inverse, counts = np.unique(confidence, return_inverse=True, return_counts=True)
        twice_midpoint = 2 * np.cumsum(counts) - counts
        indices = (bins * twice_midpoint // (2 * len(confidence)))[inverse]
    residual = np.bincount(indices, weights=target - confidence)
    return float(np.abs(residual).sum() / len(confidence))


def ece(probabilities, labels, bins=15, *, binning="width", classwise=False):
    data = _matrix(probabilities, labels)
    if bins <= 0 or binning not in ("width", "mass"):
        raise ValueError("invalid binning")
    if np.any(data < 0) or np.any(data > 1) or np.any(np.abs(data.sum(axis=1) - 1) > 1e-6):
        raise ValueError("invalid probabilities")
    if classwise:
        return float(
            np.mean([_ece(data[:, i], labels == i, bins, binning) for i in range(data.shape[1])])
        )
    chosen = data.argmax(axis=1)
    return _ece(data[np.arange(len(data)), chosen], chosen == labels, bins, binning)


def fit_temperature(logits, labels):
    data = _matrix(logits, labels)
    if np.any(np.abs(data) > 1e6):
        raise ValueError("logit outside supported range")
    centered = data - data.max(axis=1, keepdims=True)
    if not centered.any():
        return 1.0
    target = centered[np.arange(len(data)), labels]
    cold, warm = 0.05, 20.0
    if not target.any():
        # Probability of any lower logit may underflow, but the objective is strictly decreasing.
        return cold
    gaps = centered - target[:, None]

    def derivative(beta):
        with np.errstate(under="ignore"):
            mass = np.exp(beta * centered)
            return ((mass * gaps).sum(axis=1) / mass.sum(axis=1)).sum()

    lower, upper = 1 / warm, 1 / cold
    small, large = lower, upper
    for _ in range(60):
        mid = (small + large) / 2
        if derivative(mid) > 0:
            large = mid
        else:
            small = mid
    # An unchanged bracket endpoint identifies an exact constrained boundary.
    if small == lower:
        return warm
    if large == upper:
        return cold
    return 2 / (small + large)
