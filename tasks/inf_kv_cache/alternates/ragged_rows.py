"""Correct, written differently: one ragged cache per row, keys stored unrotated.

No padded cache tensor exists. Each row keeps its own lists of (position, key, value), rotation
happens when the keys are read, and truncation and eviction are plain list slicing.
"""

import math

import torch


class CachedAttention:
    def __init__(self, wq, wk, wv, wo, n_heads, window=None, rollback=0, rope_base=10000.0):
        d = wq.shape[0]
        if d % n_heads or (d // n_heads) % 2:
            raise ValueError("bad head layout")
        if (window is not None and window < 1) or rollback < 0:
            raise ValueError("bad window or rollback")
        self.wq, self.wk, self.wv, self.wo = wq, wk, wv, wo
        self.d, self.heads, self.dh = d, n_heads, d // n_heads
        self.window, self.rollback, self.base = window, rollback, rope_base
        self.rows = None  # list of dicts: {"k": [...], "v": [...], "pos": [...], "n": int}

    def _rot(self, t, p):
        """Rotate one (heads, dh) vector for position p, interleaved pairs."""
        t = t.reshape(self.heads, self.dh // 2, 2)
        m = torch.arange(self.dh // 2, dtype=torch.float64)
        ang = p * self.base ** (-2.0 * m / self.dh)
        c, s = torch.cos(ang), torch.sin(ang)
        a, b = t[..., 0], t[..., 1]
        return torch.stack([a * c - b * s, a * s + b * c], -1).reshape(self.heads, self.dh)

    def _row_attend(self, row, xs, positions):
        """Append xs to the row's cache, return outputs for xs. Eviction happens afterwards."""
        qs = [self._rot(x @ self.wq, p) for x, p in zip(xs, positions, strict=True)]
        for x, p in zip(xs, positions, strict=True):
            row["k"].append(x @ self.wk)  # unrotated
            row["v"].append((x @ self.wv).reshape(self.heads, self.dh))
            row["pos"].append(p)
        keys = torch.stack([self._rot(k, p) for k, p in zip(row["k"], row["pos"], strict=True)])
        vals = torch.stack(row["v"])  # (S, H, dh)
        pos = torch.tensor(row["pos"])
        outs = []
        for q, p in zip(qs, positions, strict=True):
            allowed = pos <= p
            if self.window is not None:
                allowed &= (p - pos) < self.window
            sc = torch.einsum("hd,shd->hs", q, keys) / math.sqrt(self.dh)
            sc = torch.where(allowed[None, :], sc, torch.full_like(sc, float("-inf")))
            w = torch.softmax(sc, -1)
            outs.append(torch.einsum("hs,shd->hd", w, vals).reshape(self.d) @ self.wo)
        return outs

    def _evict(self, row):
        if self.window is None:
            return
        cap = self.window + self.rollback
        for key in ("k", "v", "pos"):
            row[key] = row[key][-cap:] if len(row[key]) > cap else row[key]

    @torch.no_grad()
    def prefill(self, x, pad_mask):
        if x.ndim != 3 or pad_mask.shape != x.shape[:2] or x.shape[2] != self.d:
            raise ValueError("shape")
        rows = []
        out = torch.zeros(x.shape, dtype=torch.float64)
        for b in range(x.shape[0]):
            m = pad_mask[b].tolist()
            first = m.index(True) if True in m else len(m)
            if any(not v for v in m[first:]):
                raise ValueError("not left padded")
            row = {"k": [], "v": [], "pos": []}
            real = list(range(first, len(m)))
            if real:
                outs = self._row_attend(row, [x[b, t] for t in real], list(range(len(real))))
                out[b, first:] = torch.stack(outs)
            row["n"] = len(real)
            self._evict(row)
            rows.append(row)
        self.rows = rows
        return out

    @torch.no_grad()
    def decode(self, x_chunk):
        if self.rows is None:
            raise RuntimeError("no prefill")
        if x_chunk.ndim != 3 or x_chunk.shape[0] != len(self.rows) or x_chunk.shape[2] != self.d:
            raise ValueError("shape")
        n = x_chunk.shape[1]
        out = torch.zeros(x_chunk.shape, dtype=torch.float64)
        if n == 0:
            return out
        for b, row in enumerate(self.rows):
            start = row["n"]
            out[b] = torch.stack(
                self._row_attend(row, list(x_chunk[b]), list(range(start, start + n)))
            )
            row["n"] += n
            self._evict(row)
        return out

    def truncate(self, n):
        if self.rows is None:
            raise RuntimeError("no prefill")
        for row in self.rows:
            left = row["n"] - n
            if n < 0 or left < 0:
                raise ValueError("too many")
            if self.window is not None and len(row["pos"]) - n < min(self.window, left):
                raise ValueError("window would starve")
        if n == 0:
            return
        for row in self.rows:
            for key in ("k", "v", "pos"):
                row[key] = row[key][: len(row[key]) - n]
            row["n"] -= n

    def lengths(self):
        return [] if self.rows is None else [r["n"] for r in self.rows]

    def cache_sizes(self):
        return [] if self.rows is None else [len(r["pos"]) for r in self.rows]
