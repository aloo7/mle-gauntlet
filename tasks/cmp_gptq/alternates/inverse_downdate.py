"""Optimal Brain Surgeon with a running inverse: after each column the inverse of the remaining
block is obtained by a rank-one downdate of the current one, and no Cholesky factor is used."""

import numpy as np


def gptq_quantize(W, X, bits, group_size, percdamp=0.01, actorder=False):
    if type(W) is not np.ndarray or W.dtype not in (np.float32, np.float64):
        raise TypeError("W must be a float numpy array")
    if type(X) is not np.ndarray or X.dtype not in (np.float32, np.float64):
        raise TypeError("X must be a float numpy array")
    if type(bits) is not int or type(group_size) is not int or type(actorder) is not bool:
        raise TypeError("bits and group_size must be int, actorder bool")
    if isinstance(percdamp, bool) or not isinstance(percdamp, (int, float, np.floating)):
        raise TypeError("percdamp must be a real number")
    if W.ndim != 2 or X.ndim != 2 or W.size == 0 or X.shape[0] < 1 or X.shape[1] != W.shape[1]:
        raise ValueError("bad shapes")
    if not (np.isfinite(W).all() and np.isfinite(X).all()):
        raise ValueError("non-finite input")
    if not 2 <= bits <= 8 or group_size == 0 or group_size < -1:
        raise ValueError("bits or group_size out of range")
    if not (np.isfinite(percdamp) and percdamp > 0):
        raise ValueError("percdamp must be positive")

    work = W.astype(np.float64)
    x = X.astype(np.float64)
    rows, cols = work.shape
    qmax = 2 ** (bits - 1) - 1
    gs = cols if group_size == -1 else group_size
    H = 2.0 * (x.T @ x) / x.shape[0]
    key = np.diag(H).copy()
    for j in np.flatnonzero(key == 0):
        H[j, j] = 1.0
        work[:, j] = 0.0
    H += np.eye(cols) * (percdamp * np.diag(H).mean())

    order = list(np.argsort(-key, kind="stable")) if actorder else list(range(cols))
    inv = np.linalg.inv(H[np.ix_(order, order)])  # rows and columns in processing order
    pos = {c: p for p, c in enumerate(order)}
    group = np.arange(cols) // gs
    scales = np.ones((rows, -(-cols // gs)))
    fixed = set()
    codes = np.zeros((rows, cols), dtype=np.int8)
    Q = np.zeros((rows, cols))
    for p, c in enumerate(order):
        g = int(group[c])
        if g not in fixed:
            amax = np.abs(work[:, group == g]).max(axis=1)
            scales[:, g] = np.where(amax > 0, amax / qmax, 1.0)
            fixed.add(g)
        s = scales[:, g]
        q = np.clip(np.rint(work[:, c] / s), -qmax, qmax)
        e = work[:, c] - q * s
        codes[:, c] = q.astype(np.int8)
        Q[:, c] = q * s
        later = order[p + 1 :]
        if later:
            idx = [pos[j] for j in later]
            work[:, later] -= np.outer(e / inv[p, p], inv[p, idx])
        # Remove column p from the inverse: the Schur complement of the pivot.
        inv = inv - np.outer(inv[:, p], inv[p, :]) / inv[p, p]
    return codes, scales, Q
