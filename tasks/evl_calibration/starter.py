"""Baseline that pools residuals and reports the training temperature."""

import numpy as np


def ece(probabilities, labels, bins=15, *, binning="width", classwise=False):
    chosen = probabilities.argmax(axis=1)
    confidence = probabilities.max(axis=1)
    return float(np.abs((chosen == labels).mean() - confidence.mean()))


def fit_temperature(logits, labels):
    return 1.0
