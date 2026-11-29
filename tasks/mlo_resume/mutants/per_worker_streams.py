# MUTANT: the noise seed of a sample also includes the id of the worker that would have loaded its batch
# WHY: Seeding each DataLoader worker as base_seed + worker_id is standard advice and makes the result depend on num_workers
"""Counter-based randomness: every random draw is a pure function of (seed, position).

Nothing is carried between steps except the step counter, so a checkpoint is small and a resume
cannot drift. The three global generators are reseeded from a hash wherever user code is about to
draw from them (one sample, one dropout pass) and restored to the caller's state on the way out.
"""

import hashlib
import io
import math
import random

import numpy as np
import torch

MAGIC = b"RUNCKPT1"
DIGEST = 32


def _h(*parts) -> int:
    """64-bit hash of the parts. blake2b, not hash(): it must not depend on PYTHONHASHSEED."""
    raw = "|".join(str(p) for p in parts).encode()
    return int.from_bytes(hashlib.blake2b(raw, digest_size=8).digest(), "little")


def _snapshot():
    return random.getstate(), np.random.get_state(), torch.get_rng_state()


def _restore(state) -> None:
    py, npy, th = state
    random.setstate(py)
    np.random.set_state(npy)
    torch.set_rng_state(th)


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
        if type(seed) is not int or not 0 <= seed < 2**63:
            raise ValueError("seed must be an int in [0, 2**63)")
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("batch_size must be a positive int")
        if not (isinstance(lr, (int, float)) and math.isfinite(lr) and lr >= 0):
            raise ValueError("lr must be finite and >= 0")
        if type(warmup_steps) is not int or warmup_steps < 0:
            raise ValueError("warmup_steps must be an int >= 0")
        if type(num_workers) is not int or num_workers < 1:
            raise ValueError("num_workers must be an int >= 1")
        if len(dataset) == 0:
            raise ValueError("empty dataset")
        self.model, self.dataset, self.loss_fn = model, dataset, loss_fn
        self.seed, self.batch_size, self.lr = seed, batch_size, float(lr)
        self.warmup_steps, self.shuffle = warmup_steps, bool(shuffle)
        self.n = len(dataset)
        self.steps_per_epoch = -(-self.n // batch_size)
        self.step = 0
        self.num_workers = num_workers
        self._train = [(k, p) for k, p in model.named_parameters() if p.requires_grad]
        self._m = {k: torch.zeros_like(p) for k, p in self._train}
        self._v = {k: torch.zeros_like(p) for k, p in self._train}
        self._order_cache = (-1, None)

    # ----------------------------------------------------------------- training

    def _order(self, epoch):
        if not self.shuffle:
            return list(range(self.n))
        if self._order_cache[0] != epoch or len(self._order_cache[1]) != self.n:
            rng = np.random.default_rng(_h(self.seed, "order", epoch))
            self._order_cache = (epoch, [int(i) for i in rng.permutation(self.n)])
        return self._order_cache[1]

    def _batch(self, t):
        epoch, b = divmod(t, self.steps_per_epoch)
        idx = self._order(epoch)[b * self.batch_size : (b + 1) * self.batch_size]
        xs, ys = [], []
        for i in idx:
            s = _h(
                self.seed, "x", epoch, i, b % self.num_workers
            )  # noise of sample i in this epoch, and only this
            random.seed(s)
            np.random.seed(s % 2**32)
            torch.manual_seed(s)
            x, y = self.dataset[i]
            xs.append(x)
            ys.append(y)
        return torch.stack(xs), torch.stack(ys)

    def _one_step(self):
        t = self.step
        X, Y = self._batch(t)
        torch.manual_seed(_h(self.seed, "drop", t))  # dropout masks of step t
        for _, p in self._train:
            p.grad = None
        try:
            loss = self.loss_fn(self.model(X), Y)
            loss.backward()
            value = float(loss.item())
            s = t + 1
            lr_t = self.lr * min(1.0, s / self.warmup_steps) if self.warmup_steps > 0 else self.lr
            bias1, bias2 = 1.0 - 0.9**s, 1.0 - 0.999**s
            with torch.no_grad():
                for k, p in self._train:
                    g = p.grad
                    m, v = self._m[k], self._v[k]
                    m.mul_(0.9).add_(g, alpha=0.1)
                    v.mul_(0.999).addcmul_(g, g, value=0.001)
                    denom = (v / bias2).sqrt_().add_(1e-8)
                    p.sub_((m / bias1).div_(denom).mul_(lr_t))
        finally:
            for _, p in self._train:
                p.grad = None
        self.step = t + 1
        return value

    def advance(self, n):
        if type(n) is not int or n < 0:
            raise ValueError("n must be an int >= 0")
        saved = _snapshot()
        try:
            self.model.train()
            return [self._one_step() for _ in range(n)]
        finally:
            _restore(saved)

    # --------------------------------------------------------------- checkpoints

    def state_bytes(self):
        payload = io.BytesIO()
        torch.save(
            {
                "seed": self.seed,
                "step": self.step,
                "batch_size": self.batch_size,
                "n": self.n,
                "shuffle": self.shuffle,
                "model": {k: v.detach().clone() for k, v in self.model.state_dict().items()},
                "m": {k: v.clone() for k, v in self._m.items()},
                "v": {k: v.clone() for k, v in self._v.items()},
            },
            payload,
        )
        body = payload.getvalue()
        return MAGIC + hashlib.sha256(body).digest() + body

    def _parse(self, blob):
        """Validate everything and return the decoded dict. Mutates nothing."""
        try:
            return self._parse_checked(blob)
        except ValueError:
            raise
        except Exception as e:  # a hostile but well-hashed blob must still be a ValueError
            raise ValueError(f"unusable checkpoint: {e}") from e

    def _parse_checked(self, blob):
        if not isinstance(blob, (bytes, bytearray)) or len(blob) <= len(MAGIC) + DIGEST:
            raise ValueError("not a checkpoint")
        blob = bytes(blob)
        body = blob[len(MAGIC) + DIGEST :]
        if (
            blob[: len(MAGIC)] != MAGIC
            or hashlib.sha256(body).digest() != blob[len(MAGIC) :][:DIGEST]
        ):
            raise ValueError("corrupt checkpoint")
        try:
            d = torch.load(io.BytesIO(body), weights_only=True, map_location="cpu")
            ok = (
                type(d["seed"]) is int
                and type(d["step"]) is int
                and d["step"] >= 0
                and 0 <= d["seed"] < 2**63
            )
            config = (d["batch_size"], d["n"], d["shuffle"])
            state, m, v = d["model"], d["m"], d["v"]
        except Exception as e:
            raise ValueError(f"unreadable checkpoint: {e}") from e
        if not ok or config != (self.batch_size, self.n, self.shuffle):
            raise ValueError("checkpoint was made for another batch_size, dataset or shuffle")
        mine = self.model.state_dict()
        if list(state) != list(mine) or any(
            state[k].shape != mine[k].shape or state[k].dtype != mine[k].dtype for k in mine
        ):
            raise ValueError("checkpoint model does not match this model")
        names = [k for k, _ in self._train]
        if list(m) != names or list(v) != names:
            raise ValueError("checkpoint optimizer state does not match this model")
        for k, p in self._train:
            if m[k].shape != p.shape or v[k].shape != p.shape:
                raise ValueError("checkpoint optimizer state does not match this model")
        return d

    def load_state_bytes(self, blob):
        d = self._parse(blob)  # every way to fail happens before the first assignment
        with torch.no_grad():
            for k, t in self.model.state_dict().items():
                t.copy_(d["model"][k])
            for k, _ in self._train:
                self._m[k].copy_(d["m"][k])
                self._v[k].copy_(d["v"][k])
        self.step, self.seed = d["step"], d["seed"]
        self._order_cache = (-1, None)
