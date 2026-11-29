# MUTANT: The act-order sort key is the diagonal of H after the dead fix and the damping, so dead columns read 1 + damp and are not put last.
# WHY: Sorting np.diag(H) right before the Cholesky is the obvious place to take the key, and with no dead columns it equals the specified key.
"""Reference GPTQ-lite: upper Cholesky factor of the inverse Hessian, one column at a time."""

import numpy as np


def _check(W, X, bits, group_size, percdamp, actorder):
    for name, a in (("W", W), ("X", X)):
        if type(a) is not np.ndarray or a.dtype not in (np.float32, np.float64):
            raise TypeError(f"{name} must be a float32 or float64 numpy array")
        if a.ndim != 2:
            raise ValueError(f"{name} must be 2-D")
        if not np.isfinite(a).all():
            raise ValueError(f"{name} must be finite")
    if X.shape[1] != W.shape[1]:
        raise ValueError("X and W disagree on the number of columns")
    if X.shape[0] < 1:
        raise ValueError("X needs at least one sample")
    if W.shape[0] < 1 or W.shape[1] < 1:
        raise ValueError("W must not be empty")
    if type(bits) is not int:
        raise TypeError("bits must be an int")
    if not 2 <= bits <= 8:
        raise ValueError("bits must be in [2, 8]")
    if type(group_size) is not int:
        raise TypeError("group_size must be an int")
    if group_size == 0 or group_size < -1:
        raise ValueError("group_size must be -1 or positive")
    if isinstance(percdamp, bool) or not isinstance(
        percdamp, (int, float, np.integer, np.floating)
    ):
        raise TypeError("percdamp must be a real number")
    if not (np.isfinite(percdamp) and percdamp > 0):
        raise ValueError("percdamp must be positive and finite")
    if type(actorder) is not bool:
        raise TypeError("actorder must be a bool")


def gptq_quantize(W, X, bits, group_size, percdamp=0.01, actorder=False):
    _check(W, X, bits, group_size, percdamp, actorder)
    W = np.array(W, dtype=np.float64)  # a private working copy
    X = np.asarray(X, dtype=np.float64)
    rows, cols = W.shape
    qmax = 2 ** (bits - 1) - 1
    gs = cols if group_size == -1 else group_size
    n_groups = -(-cols // gs)
    group_of = np.arange(cols) // gs

    H = 2.0 * (X.T @ X) / X.shape[0]
    live_diag = np.diag(H).copy()  # the act-order key: dead columns are exactly 0 and go last
    dead = live_diag == 0
    H[dead, dead] = 1.0
    W[:, dead] = 0.0
    H[np.diag_indices(cols)] += percdamp * np.mean(np.diag(H))  # mean AFTER the dead fix

    # The key is read after the dead fix, so a dead column (now 1.0) is sorted among the live ones.
    key = np.diag(H)
    order = np.argsort(-key, kind="stable") if actorder else np.arange(cols)
    position = np.empty(cols, dtype=np.int64)
    position[order] = np.arange(cols)
    Hp = H[np.ix_(order, order)]
    U = np.linalg.cholesky(np.linalg.inv(Hp)).T  # upper, so that inv(H) = U.T @ U

    Wp = W[:, order]
    codes = np.zeros((rows, cols), dtype=np.int8)
    Q = np.zeros((rows, cols), dtype=np.float64)
    scales = np.ones((rows, n_groups), dtype=np.float64)
    seen = np.zeros(n_groups, dtype=bool)
    for p in range(cols):
        c = order[p]
        g = group_of[c]
        # The first processed member of a group fixes its scale from the current working weights.
        if not seen[g]:
            members = position[np.flatnonzero(group_of == g)]
            amax = np.abs(Wp[:, members]).max(axis=1)
            scales[:, g] = np.where(amax > 0, amax / qmax, 1.0)
            seen[g] = True
        s = scales[:, g]
        q = np.clip(np.rint(Wp[:, p] / s), -qmax, qmax)
        deq = q * s
        err = (Wp[:, p] - deq) / U[p, p]
        Wp[:, p + 1 :] -= np.outer(err, U[p, p + 1 :])
        codes[:, c] = q.astype(np.int8)
        Q[:, c] = deq
    return codes, scales, Q
