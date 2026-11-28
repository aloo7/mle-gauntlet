"""Straight from the definition: at every step solve against the damped Hessian restricted to the
columns still to do, with no factorisation of the full matrix and no running update."""

import numpy as np


def gptq_quantize(W, X, bits, group_size, percdamp=0.01, actorder=False):
    ok = type(W) is np.ndarray and type(X) is np.ndarray
    if not ok or W.dtype not in (np.float32, np.float64) or X.dtype not in (np.float32, np.float64):
        raise TypeError("float numpy arrays expected")
    if type(bits) is not int or type(group_size) is not int or type(actorder) is not bool:
        raise TypeError("bits and group_size must be int, actorder bool")
    if isinstance(percdamp, bool) or not isinstance(percdamp, (int, float, np.floating)):
        raise TypeError("percdamp must be a real number")
    if W.ndim != 2 or X.ndim != 2 or 0 in W.shape or X.shape[0] < 1 or X.shape[1] != W.shape[1]:
        raise ValueError("bad shapes")
    if not (np.isfinite(W).all() and np.isfinite(X).all()):
        raise ValueError("non-finite input")
    if not 2 <= bits <= 8 or group_size == 0 or group_size < -1 or not 0 < percdamp < np.inf:
        raise ValueError("argument out of range")

    w = W.astype(np.float64)
    x = X.astype(np.float64)
    rows, cols = w.shape
    qmax = 2 ** (bits - 1) - 1
    gs = cols if group_size == -1 else group_size
    h = 2.0 / x.shape[0] * x.T @ x
    live = h.diagonal().copy()
    dead = live == 0
    h[dead, dead] = 1.0
    w[:, dead] = 0.0
    h = h + percdamp * h.diagonal().mean() * np.eye(cols)

    order = sorted(range(cols), key=lambda j: (-live[j], j)) if actorder else list(range(cols))
    codes = np.zeros((rows, cols), dtype=np.int8)
    Q = np.zeros((rows, cols))
    scales = np.ones((rows, -(-cols // gs)))
    done_groups = set()
    todo = list(order)
    while todo:
        c = todo.pop(0)
        g = c // gs
        if g not in done_groups:
            members = [j for j in range(cols) if j // gs == g]
            amax = np.abs(w[:, members]).max(axis=1)
            scales[:, g] = np.where(amax > 0, amax / qmax, 1.0)
            done_groups.add(g)
        s = scales[:, g]
        q = np.clip(np.rint(w[:, c] / s), -qmax, qmax)
        e = w[:, c] - q * s
        codes[:, c] = q.astype(np.int8)
        Q[:, c] = q * s
        if todo:
            rest = [c, *todo]
            block = h[np.ix_(rest, rest)]
            # Row of the inverse of the remaining block belonging to c: solve block y = e_c.
            y = np.linalg.solve(block, np.eye(len(rest))[:, 0])
            w[:, todo] -= np.outer(e / y[0], y[1:])
    return codes, scales, Q
