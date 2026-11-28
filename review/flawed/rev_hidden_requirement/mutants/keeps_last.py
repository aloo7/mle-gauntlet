# MUTANT: drop_last is ignored.
# WHY: the flag was added to the signature and never wired up.
import numpy as np


def batches(n, batch_size, seed, drop_last=False):
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    order = np.random.default_rng(seed).permutation(n)
    stop = n
    return [order[i : i + batch_size].tolist() for i in range(0, stop, batch_size)]
