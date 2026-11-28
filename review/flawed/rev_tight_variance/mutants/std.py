# MUTANT: returns the standard deviation.
# WHY: the two names are next to each other in the docs.
import numpy as np


def variance(x):
    return float(np.std(x))
