# MUTANT: divides by n - 1.
# WHY: pandas defaults to the sample variance.
import numpy as np


def variance(x):
    return float(np.var(x, ddof=1)) if len(x) > 1 else 0.0
