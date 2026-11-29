"""Same contract by a different route: torch.optim.Adam, SeedSequence seeds, a keyed sort for the
epoch order, and a length-prefixed CRC32 frame for the checkpoint."""

import io
import math
import random
import struct
import zlib

import numpy as np
import torch


def _words(*key):
    """Two 64-bit words that are a pure function of the key (stable across processes)."""
    a, b = np.random.SeedSequence([int(k) for k in key]).generate_state(2, dtype=np.uint64)
    return int(a), int(b)


class Run:
    def __init__(
        self,
        model,
        dataset,
        loss_fn,
        *,
        seed,
        batch_size,
        lr,
        warmup_steps=0,
        shuffle=True,
        num_workers=1,
    ):
        for ok, what in [
            (type(seed) is int and 0 <= seed < 2**63, "seed"),
            (type(batch_size) is int and batch_size >= 1, "batch_size"),
            (isinstance(lr, (int, float)) and math.isfinite(lr) and lr >= 0, "lr"),
            (type(warmup_steps) is int and warmup_steps >= 0, "warmup_steps"),
            (type(num_workers) is int and num_workers >= 1, "num_workers"),
            (len(dataset) > 0, "dataset"),
        ]:
            if not ok:
                raise ValueError(f"bad {what}")
        self.model, self.dataset, self.loss_fn = model, dataset, loss_fn
        self.seed, self.bs, self.lr, self.warm = seed, batch_size, float(lr), warmup_steps
        self.shuffle, self.n = bool(shuffle), len(dataset)
        self.per_epoch = -(-self.n // batch_size)
        self.step = 0
        self.params = [p for p in model.parameters() if p.requires_grad]
        self.opt = torch.optim.Adam(self.params, lr=self.lr, betas=(0.9, 0.999), eps=1e-8)

    def _order(self, epoch):
        if not self.shuffle:
            return range(self.n)
        # a keyed sort: every index gets a pseudo-random key from (seed, epoch, index)
        return sorted(range(self.n), key=lambda i: _words(self.seed, 1, epoch, i)[0])

    def advance(self, n):
        if type(n) is not int or n < 0:
            raise ValueError("n must be an int >= 0")
        saved = (random.getstate(), np.random.get_state(), torch.get_rng_state())
        try:
            self.model.train()
            out = []
            for _ in range(n):
                out.append(self._step())
            return out
        finally:
            random.setstate(saved[0])
            np.random.set_state(saved[1])
            torch.set_rng_state(saved[2])

    def _step(self):
        t = self.step
        epoch, b = divmod(t, self.per_epoch)
        order = list(self._order(epoch))[b * self.bs : (b + 1) * self.bs]
        items = []
        for i in order:
            a, c = _words(self.seed, 2, epoch, i)
            random.seed(a)
            np.random.seed(c % 2**32)
            torch.manual_seed(a)
            items.append(self.dataset[i])
        X = torch.stack([x for x, _ in items])
        Y = torch.stack([y for _, y in items])
        torch.manual_seed(_words(self.seed, 3, t)[0])
        s = t + 1
        lr_t = self.lr * min(1.0, s / self.warm) if self.warm > 0 else self.lr
        for g in self.opt.param_groups:
            g["lr"] = lr_t
        self.opt.zero_grad(set_to_none=True)
        loss = self.loss_fn(self.model(X), Y)
        try:
            loss.backward()
            self.opt.step()
        finally:
            self.opt.zero_grad(set_to_none=True)
        self.step = s
        return float(loss.item())

    def state_bytes(self):
        buf = io.BytesIO()
        torch.save(
            {
                "meta": [self.seed, self.step, self.bs, self.n, self.shuffle],
                "model": {k: v.detach().clone() for k, v in self.model.state_dict().items()},
                "opt": self.opt.state_dict(),
            },
            buf,
        )
        body = buf.getvalue()
        return b"CK2\n" + struct.pack("<QI", len(body), zlib.crc32(body)) + body

    def load_state_bytes(self, blob):
        try:
            self._load(blob)
        except ValueError:
            raise
        except Exception as e:
            raise ValueError(f"bad checkpoint: {e}") from e

    def _load(self, blob):
        if not isinstance(blob, (bytes, bytearray)) or len(blob) < 16 or blob[:4] != b"CK2\n":
            raise ValueError("not a checkpoint")
        size, crc = struct.unpack("<QI", bytes(blob[4:16]))
        body = bytes(blob[16:])
        if size != len(body) or zlib.crc32(body) != crc:
            raise ValueError("corrupt checkpoint")
        d = torch.load(io.BytesIO(body), weights_only=True, map_location="cpu")
        seed, step, bs, n, shuffle = d["meta"]
        if (bs, n, shuffle) != (self.bs, self.n, self.shuffle) or step < 0:
            raise ValueError("checkpoint belongs to another configuration")
        mine = self.model.state_dict()
        if list(d["model"]) != list(mine) or any(
            d["model"][k].shape != mine[k].shape or d["model"][k].dtype != mine[k].dtype
            for k in mine
        ):
            raise ValueError("model mismatch")
        # build the optimizer state on a scratch optimizer first, so a failure leaves self intact
        scratch = torch.optim.Adam(self.params, lr=self.lr)
        scratch.load_state_dict(d["opt"])
        # everything validated: commit
        with torch.no_grad():
            for k, t in mine.items():
                t.copy_(d["model"][k])
        self.opt.load_state_dict(d["opt"])
        self.step, self.seed = step, seed
