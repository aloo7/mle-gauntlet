"""Correct, with no rescaling at all: pass 1 finds each row's true maximum over its allowed keys,
pass 2 accumulates exp(s - max) once. Costs the score matmul twice and avoids the running state."""

import numpy as np


def _tile(qt, rows, kb, vb, mb, k0, k1, sc, causal, offset):
    """Scores of one (query tile, key tile) with -inf where not allowed, and cleaned k, v."""
    kt = kb[k0:k1].astype(np.float64)
    vt = vb[k0:k1].astype(np.float64)
    ok = np.ones((len(rows), k1 - k0), dtype=bool)
    if mb is not None:
        live = mb[k0:k1]
        kt, vt = np.where(live[:, None], kt, 0.0), np.where(live[:, None], vt, 0.0)
        ok &= live[None, :]
    if causal:
        ok &= np.arange(k0, k1)[None, :] <= rows[:, None] + offset
    return np.where(ok, (qt @ kt.T) * sc, -np.inf), vt


def tiled_attention(q, k, v, block_q, block_k, causal=False, key_padding_mask=None, scale=None):
    for a in (q, k, v):
        if type(a) is not np.ndarray or a.ndim != 4:
            raise ValueError("4-D arrays required")
    if not (q.dtype == k.dtype == v.dtype and q.dtype in (np.float32, np.float64)):
        raise TypeError("one float dtype required")
    if q.shape[:2] != k.shape[:2] or q.shape[:2] != v.shape[:2] or q.shape[3] != k.shape[3]:
        raise ValueError("shape mismatch")
    if k.shape[2] != v.shape[2]:
        raise ValueError("shape mismatch")
    for blk in (block_q, block_k):
        if isinstance(blk, bool) or not isinstance(blk, (int, np.integer)) or blk < 1:
            raise ValueError("bad block size")
    m_ = key_padding_mask
    if m_ is not None and (
        type(m_) is not np.ndarray or m_.dtype != np.bool_ or m_.shape != (q.shape[0], k.shape[2])
    ):
        raise ValueError("bad mask")

    nb, nh, nq, d = q.shape
    nk, dv = k.shape[2], v.shape[3]
    sc = d**-0.5 if scale is None else float(scale)
    offset = nk - nq
    out = np.zeros((nb, nh, nq, dv), dtype=q.dtype)
    for b in range(nb):
        mb = None if m_ is None else m_[b]
        for h in range(nh):
            for q0 in range(0, nq, block_q):
                rows = np.arange(q0, min(q0 + block_q, nq))
                qt = q[b, h, rows[0] : rows[-1] + 1].astype(np.float64)
                stop = min(nk, rows[-1] + 1 + offset) if causal else nk
                tiles = [(k0, min(k0 + block_k, stop)) for k0 in range(0, stop, block_k)]
                top = np.full(len(rows), -np.inf)
                for k0, k1 in tiles:  # pass 1: the exact row maximum
                    s, _ = _tile(qt, rows, k[b, h], v[b, h], mb, k0, k1, sc, causal, offset)
                    top = np.maximum(top, s.max(axis=1))
                base = np.where(np.isfinite(top), top, 0.0)[:, None]
                den = np.zeros(len(rows))
                num = np.zeros((len(rows), dv))
                for k0, k1 in tiles:  # pass 2: every exponent is <= 0, nothing to rescale
                    s, vt = _tile(qt, rows, k[b, h], v[b, h], mb, k0, k1, sc, causal, offset)
                    p = np.exp(s - base)
                    den += p.sum(axis=1)
                    num += p @ vt
                nz = den > 0
                out[b, h, rows[0] : rows[-1] + 1] = np.where(
                    nz[:, None], num / np.where(nz, den, 1.0)[:, None], 0.0
                )
    return out
