import numpy as np


def ece(conf, correct, n_bins=10):
    return float(abs(conf.mean() - correct.mean()))
