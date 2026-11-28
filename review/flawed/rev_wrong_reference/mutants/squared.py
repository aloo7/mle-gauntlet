# MUTANT: squared gap.
# WHY: mixes up ECE and the reliability term of the Brier score.
import numpy as np


def ece(conf, correct, n_bins=10):
    idx = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            total += m.mean() * (correct[m].mean() - conf[m].mean()) ** 2
    return float(total)
