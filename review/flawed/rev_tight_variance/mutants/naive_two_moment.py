# MUTANT: mean of squares minus square of mean.
# WHY: the textbook identity, and it cancels.
import numpy as np


def variance(x):
    return float(np.mean(x**2) - np.mean(x) ** 2)
