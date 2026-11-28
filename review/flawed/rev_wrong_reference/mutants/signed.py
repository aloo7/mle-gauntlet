# MUTANT: no absolute value, so over and under confidence cancel.
# WHY: the abs was on the wrong side of the sum.
import numpy as np


def ece(conf, correct, n_bins=10):
    idx = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            total += m.mean() * (correct[m].mean() - conf[m].mean())
    return float(total)
