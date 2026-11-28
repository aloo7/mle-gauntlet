import numpy as np


def ece(conf, correct, n_bins=10):
    cents = np.rint(conf * 100).astype(int)
    idx = np.maximum(-(-cents * n_bins // 100) - 1, 0)
    n = np.bincount(idx, minlength=n_bins)
    gap = np.bincount(idx, correct - conf, n_bins)
    return float(np.abs(gap).sum() / n.sum())
