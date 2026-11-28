"""A first attempt at a dynamic loss scaler. It runs and looks plausible; it has several bugs."""

import torch


class LossScaler:
    def __init__(
        self,
        init_scale=65536.0,
        growth_factor=2.0,
        backoff_factor=0.5,
        growth_interval=2000,
        min_scale=1.0,
        max_scale=16777216.0,
    ):
        self._scale = init_scale
        self.growth_factor = growth_factor
        self.backoff_factor = backoff_factor
        self.growth_interval = growth_interval
        self.min_scale = min_scale
        self.max_scale = max_scale
        self._good = 0
        self._found_inf = False

    def scale(self, loss):
        return loss * self._scale

    def get_scale(self):
        return self._scale

    def unscale_(self, optimizer):
        for group in optimizer.param_groups:
            for p in group["params"]:
                if p.grad is not None:
                    p.grad = p.grad / self._scale

    def step(self, optimizer, max_norm=None, scheduler=None):
        # TODO: clip, then unscale (clip_grad_norm_ is the usual tool)
        params = [p for g in optimizer.param_groups for p in g["params"] if p.grad is not None]
        if max_norm is not None:
            torch.nn.utils.clip_grad_norm_(params, max_norm)
        self.unscale_(optimizer)
        group = optimizer.param_groups[0]
        self._found_inf = any(
            not torch.isfinite(p.grad.sum()) for p in group["params"] if p.grad is not None
        )
        if self._found_inf:
            for p in params:
                p.grad.zero_()
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        return not self._found_inf, None

    def update(self):
        if self._found_inf:
            self._scale *= self.backoff_factor
            self._good = 0
        else:
            self._good += 1
            if self._good > self.growth_interval:
                self._scale *= self.growth_factor
                self._good = 0
        self._found_inf = False

    def state_dict(self):
        return {"scale": self._scale}

    def load_state_dict(self, state):
        self._scale = state["scale"]
