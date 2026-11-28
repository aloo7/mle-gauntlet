# MUTANT: the seed is a constant.
# WHY: left over from debugging.
import numpy as np


def batches(n, batch_size, seed, drop_last=False):
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    order = np.random.default_rng(0).permutation(n)
    stop = n - n % batch_size if drop_last else n
    return [order[i : i + batch_size].tolist() for i in range(0, stop, batch_size)]
