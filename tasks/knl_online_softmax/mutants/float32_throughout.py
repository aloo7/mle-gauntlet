# MUTANT: Does all the arithmetic in the input dtype, so float32 scores are formed in float32.
# WHY: Casting every tile to float64 looks wasteful, and float32 is what the model uses.
"""Reference: online softmax over key tiles. Float64 inside, one rounding on the way out."""

import numpy as np


def _validate(q, k, v, block_q, block_k, key_padding_mask):
    for a in (q, k, v):
        if type(a) is not np.ndarray or a.ndim != 4:
            raise ValueError("q, k and v must be 4-D numpy arrays")
    if not (q.dtype == k.dtype == v.dtype and q.dtype in (np.float32, np.float64)):
        raise TypeError("q, k and v must share one dtype, float32 or float64")
    if q.shape[:2] != k.shape[:2] or q.shape[:2] != v.shape[:2]:
        raise ValueError("B and H must agree")
    if q.shape[3] != k.shape[3]:
        raise ValueError("q and k must share D")
    if k.shape[2] != v.shape[2]:
        raise ValueError("k and v must share Nk")
    for blk in (block_q, block_k):
        if isinstance(blk, bool) or not isinstance(blk, (int, np.integer)) or blk < 1:
            raise ValueError("block sizes must be integers >= 1")
    if key_padding_mask is not None and (
        type(key_padding_mask) is not np.ndarray
        or key_padding_mask.dtype != np.bool_
        or key_padding_mask.shape != (q.shape[0], k.shape[2])
    ):
        raise ValueError("key_padding_mask must be a bool array of shape (B, Nk)")


def tiled_attention(q, k, v, block_q, block_k, causal=False, key_padding_mask=None, scale=None):
    _validate(q, k, v, block_q, block_k, key_padding_mask)
    nb, nh, nq, d = q.shape
    nk, dv = k.shape[2], v.shape[3]
    sc = d**-0.5 if scale is None else float(scale)
    offset = nk - nq  # query i may see key j <= i + offset
    out = np.zeros((nb, nh, nq, dv), dtype=q.dtype)

    for b in range(nb):
        for h in range(nh):
            for q0 in range(0, nq, block_q):
                q1 = min(q0 + block_q, nq)
                qt = q[b, h, q0:q1]
                rows = np.arange(q0, q1)[:, None]
                run_max = np.full(q1 - q0, -np.inf, dtype=q.dtype)
                run_sum = np.zeros(q1 - q0, dtype=q.dtype)
                acc = np.zeros((q1 - q0, dv), dtype=q.dtype)
                # The last row of this tile sees keys below q1 + offset, so later key tiles are
                # skipped outright instead of being computed and masked.
                stop = min(nk, q1 + offset) if causal else nk
                for k0 in range(0, stop, block_k):
                    k1 = min(k0 + block_k, stop)
                    kt = k[b, h, k0:k1]
                    vt = v[b, h, k0:k1]
                    allowed = np.ones((q1 - q0, k1 - k0), dtype=bool)
                    if key_padding_mask is not None:
                        live = key_padding_mask[b, k0:k1]
                        if not live.any():
                            continue
                        # Padding may hold NaN or inf. Zero it BEFORE the matmul: masking the
                        # scores afterwards is too late (NaN + -inf is NaN, and 0 * NaN is NaN).
                        kt = np.where(live[:, None], kt, 0.0).astype(q.dtype)
                        vt = np.where(live[:, None], vt, 0.0).astype(q.dtype)
                        allowed &= live[None, :]
                    if causal:
                        allowed &= np.arange(k0, k1)[None, :] <= rows + offset
                    s = np.where(allowed, (qt @ kt.T) * q.dtype.type(sc), q.dtype.type(-np.inf))

                    new_max = np.maximum(run_max, s.max(axis=1))
                    # A row that has seen no allowed key has new_max = -inf. Shifting by 0 there
                    # keeps every difference at -inf (exp gives 0) instead of -inf - -inf = NaN.
                    shift = np.where(np.isfinite(new_max), new_max, q.dtype.type(0))
                    alpha = np.exp(run_max - shift)  # old state rescaled to the new maximum
                    p = np.exp(s - shift[:, None])
                    run_sum = run_sum * alpha + p.sum(axis=1)
                    acc = acc * alpha[:, None] + p @ vt
                    run_max = new_max

                seen = run_sum > 0
                res = np.zeros_like(acc)
                np.divide(acc, run_sum[:, None], out=res, where=seen[:, None])
                out[b, h, q0:q1] = res
    return out
