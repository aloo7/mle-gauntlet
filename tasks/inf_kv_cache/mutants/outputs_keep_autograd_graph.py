# MUTANT: Outputs and cached keys are computed with autograd on, so they require grad whenever a weight or input does.
# WHY: Nobody thinks about autograd in inference code until a caller hands in trainable weights, as in a quick eval of a model mid training.
"""Reference. One padded key/value tensor with per-slot absolute positions.

The three ideas that matter: positions come from per-row real-token counts (never from the
column), masks are built from positions (so chunks, windows and padding share one rule), and a
cache that is shortened keeps `window + rollback` slots so a rejected draft can be undone.
"""

import torch


class CachedAttention:
    def __init__(self, wq, wk, wv, wo, n_heads, window=None, rollback=0, rope_base=10000.0):
        d = wq.shape[0]
        if n_heads < 1 or d % n_heads or (d // n_heads) % 2:
            raise ValueError("D must split into n_heads even-sized heads")
        if window is not None and window < 1:
            raise ValueError("window must be None or >= 1")
        if rollback < 0:
            raise ValueError("rollback must be >= 0")
        self.w = (wq, wk, wv, wo)
        self.d, self.h, self.dh = d, n_heads, d // n_heads
        self.window, self.rollback = window, rollback
        # theta_m = base ** (-2m / dh), one per rotated pair
        self.freq = rope_base ** (-torch.arange(0, self.dh, 2, dtype=torch.float64) / self.dh)
        self.cap = None if window is None else window + rollback
        self.state = None  # (K, V, pos, valid, lens) or None before the first prefill

    # -- helpers ------------------------------------------------------------------------------
    def _heads(self, t):
        b, n, _ = t.shape
        return t.reshape(b, n, self.h, self.dh).transpose(1, 2)  # (B, H, n, dh)

    def _rotate(self, t, pos):
        """t: (B, H, n, dh); pos: (B, n) integer positions."""
        ang = pos[:, None, :, None].to(torch.float64) * self.freq  # (B, 1, n, dh/2)
        c, s = ang.cos(), ang.sin()
        a, b = t[..., 0::2], t[..., 1::2]
        out = torch.empty_like(t)
        out[..., 0::2] = a * c - b * s
        out[..., 1::2] = a * s + b * c
        return out

    def _attend(self, q, qpos, qvalid, k, v, kpos, kvalid):
        """Masked attention from positions alone. Queries with no allowed key give zeros."""
        scores = (q @ k.transpose(-1, -2)) / self.dh**0.5  # (B, H, nq, nk)
        gap = qpos[:, :, None] - kpos[:, None, :]  # (B, nq, nk)
        ok = kvalid[:, None, :] & qvalid[:, :, None] & (gap >= 0)
        if self.window is not None:
            ok &= gap < self.window
        ok = ok[:, None]
        live = ok.any(-1, keepdim=True)
        p = torch.softmax(scores.masked_fill(~ok, float("-inf")).masked_fill(~live, 0.0), -1)
        p = p * ok  # a row with nothing allowed becomes exactly zero, not uniform
        out = (p @ v).transpose(1, 2).reshape(q.shape[0], q.shape[2], self.d)
        return out @ self.w[3]

    def _project(self, x, pos):
        q = self._rotate(self._heads(x @ self.w[0]), pos)
        k = self._rotate(self._heads(x @ self.w[1]), pos)
        return q, k, self._heads(x @ self.w[2])

    def _keep(self, k, v, pos, valid):
        """Evict to the last `cap` slots (all rows are right aligned, so slots are shared)."""
        if self.cap is not None and k.shape[2] > self.cap:
            k, v = k[:, :, -self.cap :], v[:, :, -self.cap :]
            pos, valid = pos[:, -self.cap :], valid[:, -self.cap :]
        return k, v, pos, valid

    # -- public -------------------------------------------------------------------------------
    def prefill(self, x, pad_mask):
        if pad_mask.shape != x.shape[:2] or pad_mask.dtype != torch.bool or x.ndim != 3:
            raise ValueError("pad_mask must be a bool tensor of shape (B, T)")
        if x.shape[2] != self.d:
            raise ValueError("feature size mismatch")
        # left padded means the mask never goes from True back to False
        if (pad_mask[:, 1:] < pad_mask[:, :-1]).any():
            raise ValueError("pad_mask must be left padded")
        n = pad_mask.sum(1)  # real tokens per row
        t = x.shape[1]
        pos = torch.arange(t)[None, :] - (t - n)[:, None]  # index among real tokens
        pos = torch.where(pad_mask, pos, torch.zeros_like(pos))
        q, k, v = self._project(x, pos)
        out = self._attend(q, pos, pad_mask, k, v, pos, pad_mask)
        out = out * pad_mask[:, :, None]  # exact zeros at padded positions
        self.state = (*self._keep(k, v, pos, pad_mask), n.clone())
        return out.clone()

    def decode(self, x_chunk):
        if self.state is None:
            raise RuntimeError("decode before prefill")
        k0, v0, pos0, valid0, lens = self.state
        if x_chunk.ndim != 3 or x_chunk.shape[0] != lens.shape[0] or x_chunk.shape[2] != self.d:
            raise ValueError("batch or feature size does not match the cache")
        n = x_chunk.shape[1]
        if n == 0:
            return torch.zeros(x_chunk.shape[0], 0, self.d, dtype=torch.float64)
        pos = lens[:, None] + torch.arange(n)[None, :]
        q, k, v = self._project(x_chunk, pos)
        allv = torch.ones(x_chunk.shape[0], n, dtype=torch.bool)
        kk, vv = torch.cat([k0, k], 2), torch.cat([v0, v], 2)
        pp, ok = torch.cat([pos0, pos], 1), torch.cat([valid0, allv], 1)
        out = self._attend(q, pos, allv, kk, vv, pp, ok)
        self.state = (*self._keep(kk, vv, pp, ok), lens + n)
        return out.clone()

    def truncate(self, n):
        if self.state is None:
            raise RuntimeError("truncate before prefill")
        k, v, pos, valid, lens = self.state
        sizes = valid.sum(1)
        if n < 0 or bool((lens < n).any()):
            raise ValueError("cannot remove that many tokens")
        if self.window is not None:
            need = torch.clamp(lens - n, max=self.window)
            if bool((sizes - n < need).any()):
                raise ValueError("would leave fewer keys than the window needs")
        if n == 0:
            return
        keep = k.shape[2] - n
        self.state = (k[:, :, :keep], v[:, :, :keep], pos[:, :keep], valid[:, :keep], lens - n)

    def lengths(self):
        return [] if self.state is None else [int(i) for i in self.state[4]]

    def cache_sizes(self):
        return [] if self.state is None else [int(i) for i in self.state[3].sum(1)]
