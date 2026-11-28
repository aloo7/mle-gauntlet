# MUTANT: shuffles with the global NumPy state.
# WHY: np.random.permutation is shorter.
import numpy as np


def batches(n, batch_size, seed, drop_last=False):
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    order = np.random.permutation(n)
    stop = n - n % batch_size if drop_last else n
    return [order[i : i + batch_size].tolist() for i in range(0, stop, batch_size)]
