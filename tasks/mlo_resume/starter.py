"""A first attempt. It trains, and it checkpoints, but it is wrong in several ways."""

import random

import numpy as np
import torch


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
        # make training reproducible: seed everything once, up front
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        self.model, self.dataset, self.loss_fn = model, dataset, loss_fn
        self.batch_size, self.lr, self.warmup_steps, self.shuffle = (
            batch_size,
            lr,
            warmup_steps,
            shuffle,
        )
        self.opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
        self.per_epoch = len(dataset) // batch_size  # whole batches only
        self.step = 0
        self._epoch, self._order = -1, None

    def advance(self, n):
        losses = []
        for _ in range(n):
            epoch, b = divmod(self.step, self.per_epoch)
            if epoch != self._epoch:
                self._order = (
                    torch.randperm(len(self.dataset)).tolist()
                    if self.shuffle
                    else list(range(len(self.dataset)))
                )
                self._epoch = epoch
            idx = self._order[b * self.batch_size : (b + 1) * self.batch_size]
            rows = [self.dataset[i] for i in idx]
            X = torch.stack([r[0] for r in rows])
            Y = torch.stack([r[1] for r in rows])
            lr = self.lr * min(1.0, self.step / self.warmup_steps) if self.warmup_steps else self.lr
            for g in self.opt.param_groups:
                g["lr"] = lr
            self.opt.zero_grad()
            loss = self.loss_fn(self.model(X), Y)
            loss.backward()
            self.opt.step()
            losses.append(loss.item())
            self.step += 1
        return losses

    def state_bytes(self):
        import io

        buf = io.BytesIO()
        torch.save(
            {
                "model": self.model.state_dict(),
                "step": self.step,
                "lr": self.lr,
                "warmup": self.warmup_steps,
            },
            buf,
        )
        return buf.getvalue()

    def load_state_bytes(self, blob):
        import io

        d = torch.load(io.BytesIO(blob), weights_only=True)
        self.model.load_state_dict(d["model"])
        self.step, self.lr, self.warmup_steps = d["step"], d["lr"], d["warmup"]
