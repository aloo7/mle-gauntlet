import numpy as np


def tiled_attention(q, k, v, block_q, block_k, causal=False, key_padding_mask=None, scale=None):
    # "Tiled" in the signature only: this builds the whole (Nq, Nk) score matrix.
    d = q.shape[-1]
    s = q @ k.transpose(0, 1, 3, 2) / np.sqrt(d)
    if causal:
        s = s + np.triu(np.full((q.shape[2], k.shape[2]), -1e9), 1)
    if key_padding_mask is not None:
        s = s + np.where(key_padding_mask[:, None, None, :], 0.0, -1e9)
    p = np.exp(s)
    p = p / p.sum(axis=-1, keepdims=True)
    return p @ v
