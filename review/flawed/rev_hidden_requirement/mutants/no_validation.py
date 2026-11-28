# MUTANT: batch_size is not validated.
# WHY: range() raises for 0 anyway, and the author assumed it was caught upstream.
import numpy as np


def batches(n, batch_size, seed, drop_last=False):
    batch_size = max(batch_size, 1)
    order = np.random.default_rng(seed).permutation(n)
    stop = n - n % batch_size if drop_last else n
    return [order[i : i + batch_size].tolist() for i in range(0, stop, batch_size)]
