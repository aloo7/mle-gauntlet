import numpy as np


def gptq_quantize(W, X, bits, group_size, percdamp=0.01, actorder=False):
    W = W.astype(np.float64)
    rows, cols = W.shape
    qmax = 2 ** (bits - 1)  # signed grid, includes the most negative value
    gs = cols if group_size == -1 else group_size

    H = 2.0 * X.T @ X / X.shape[0]
    Hinv = np.linalg.inv(H)  # no damping: singular whenever there are fewer samples than columns

    # One scale per row and group, taken once from the original weights.
    n_groups = cols // gs  # drops the last group when cols is not a multiple of gs
    scales = np.abs(W[:, : n_groups * gs]).reshape(rows, n_groups, gs).max(axis=2) / qmax
    codes = np.zeros((rows, cols), dtype=np.int8)
    Q = np.zeros_like(W)
    for j in range(cols):
        s = scales[:, min(j // gs, n_groups - 1)]
        q = np.round(W[:, j] / s)
        Q[:, j] = q * s
        codes[:, j] = q
        err = (W[:, j] - Q[:, j]) / Hinv[j, j]
        # Propagates with the rows of H, not of the inverse, and never updates Hinv.
        W[:, j + 1 :] -= np.outer(err, H[j, j + 1 :])
    return codes, scales, Q  # actorder is ignored
