"""Starter: a KV cache that looks right on a single unpadded sequence and breaks elsewhere."""

import torch


class CachedAttention:
    def __init__(self, wq, wk, wv, wo, n_heads, window=None, rollback=0, rope_base=10000.0):
        self.wq, self.wk, self.wv, self.wo = wq, wk, wv, wo
        self.h = n_heads
        self.dh = wq.shape[0] // n_heads
        self.window = window
        self.freq = rope_base ** (-torch.arange(0, self.dh, 2, dtype=torch.float64) / self.dh)
        self.k = self.v = None  # (B, H, S, dh), keys already rotated

    def _rope(self, t, start):
        n = t.shape[2]
        ang = (start + torch.arange(n, dtype=torch.float64))[:, None] * self.freq  # (n, dh/2)
        c, s = ang.cos(), ang.sin()
        half = t.shape[-1] // 2
        a, b = t[..., :half], t[..., half:]
        return torch.cat([a * c - b * s, a * s + b * c], -1)

    def _split(self, t):
        b, n, _ = t.shape
        return t.reshape(b, n, self.h, self.dh).transpose(1, 2)

    def prefill(self, x, pad_mask):
        q = self._rope(self._split(x @ self.wq), 0)
        k = self._rope(self._split(x @ self.wk), 0)
        v = self._split(x @ self.wv)
        s = q @ k.transpose(-1, -2) / self.dh**0.5
        s = s.masked_fill(torch.triu(torch.ones_like(s, dtype=torch.bool), 1), float("-inf"))
        out = (torch.softmax(s, -1) @ v).transpose(1, 2).reshape(x.shape) @ self.wo
        self.k, self.v = k, v
        return out

    def decode(self, x_chunk):
        start = self.k.shape[2]
        q = self._rope(self._split(x_chunk @ self.wq), start)
        k = self._rope(self._split(x_chunk @ self.wk), start)
        v = self._split(x_chunk @ self.wv)
        self.k, self.v = torch.cat([self.k, k], 2), torch.cat([self.v, v], 2)
        s = q @ self.k.transpose(-1, -2) / self.dh**0.5
        out = (torch.softmax(s, -1) @ self.v).transpose(1, 2).reshape(x_chunk.shape)
        return out @ self.wo

    def truncate(self, n):
        self.k, self.v = self.k[:, :, :-n], self.v[:, :, :-n]

    def lengths(self):
        return [self.k.shape[2]] * self.k.shape[0]

    def cache_sizes(self):
        return self.lengths()
