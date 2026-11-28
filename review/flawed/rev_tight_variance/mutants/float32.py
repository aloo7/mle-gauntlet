# MUTANT: accumulates in float32.
# WHY: the model weights were float32, so the statistics became float32 too.
import numpy as np


def variance(x):
    return float(np.var(x.astype(np.float32)))
