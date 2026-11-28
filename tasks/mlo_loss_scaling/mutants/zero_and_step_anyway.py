# MUTANT: On overflow the non-finite entries are replaced by zero and the optimiser steps anyway.
# WHY: Weights stay finite, but Adam's moments and step counter move on garbage gradients and the update is wrong.
"""Dynamic loss scaler. The state is two numbers; everything else is bookkeeping per iteration."""

import math

import torch


def _is_real(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _is_int(x):
    return isinstance(x, int) and not isinstance(x, bool)


def _validated(init_scale, growth_factor, backoff_factor, growth_interval, min_scale, max_scale):
    """Check the options (types first, then values) and return them as (floats..., int)."""
    floats = (init_scale, growth_factor, backoff_factor, min_scale, max_scale)
    names = ("init_scale", "growth_factor", "backoff_factor", "min_scale", "max_scale")
    for name, v in zip(names, floats, strict=True):
        if not _is_real(v):
            raise TypeError(f"{name} must be an int or float, got {type(v).__name__}")
    if not _is_int(growth_interval):
        raise TypeError("growth_interval must be an int")
    init_scale, growth_factor, backoff_factor, min_scale, max_scale = map(float, floats)
    if not all(
        math.isfinite(v) for v in (init_scale, growth_factor, backoff_factor, min_scale, max_scale)
    ):
        raise ValueError("every option must be finite")
    if not growth_factor > 1.0:
        raise ValueError("growth_factor must be greater than 1")
    if not 0.0 < backoff_factor < 1.0:
        raise ValueError("backoff_factor must be in (0, 1)")
    if growth_interval < 1:
        raise ValueError("growth_interval must be at least 1")
    if not 0.0 < min_scale <= init_scale <= max_scale:
        raise ValueError("need 0 < min_scale <= init_scale <= max_scale")
    return init_scale, growth_factor, backoff_factor, growth_interval, min_scale, max_scale


class _Record:
    """What happened to one optimiser in the current iteration."""

    def __init__(self, optimizer):
        self.optimizer = optimizer  # keeps the object alive so that id() stays unique
        self.unscaled = False
        self.stepped = False
        self.found_inf = False


def _grads(optimizer):
    groups = getattr(optimizer, "param_groups", None)
    if not isinstance(groups, (list, tuple)):
        raise TypeError("optimizer must have a param_groups list")
    return [p.grad for g in groups for p in g["params"] if p.grad is not None]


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
        cfg = _validated(
            init_scale, growth_factor, backoff_factor, growth_interval, min_scale, max_scale
        )
        self._scale = cfg[0]
        self._growth, self._backoff, self._interval, self._min, self._max = cfg[1:]
        self._tracker = 0
        self._records = {}

    # ------------------------------------------------------------------ scaling

    def scale(self, loss):
        if not (isinstance(loss, torch.Tensor) and loss.is_floating_point()):
            raise TypeError("loss must be a floating point tensor")
        return loss * self._scale

    def get_scale(self):
        return self._scale

    # ------------------------------------------------------------------ unscale and step

    def _unscale(self, optimizer):
        """Divide the gradients and record found_inf. The caller has already checked the state."""
        grads = _grads(optimizer)
        found_inf = False
        with torch.no_grad():
            for g in grads:
                g.div_(self._scale)
                # Decided on the stored result, one tensor at a time: a sum or a norm of a large
                # finite gradient would overflow and give a false alarm.
                if not bool(torch.isfinite(g).all()):
                    found_inf = True
        rec = self._records.setdefault(id(optimizer), _Record(optimizer))
        rec.unscaled = True
        rec.found_inf = found_inf

    def unscale_(self, optimizer):
        _grads(optimizer)  # validates the optimiser before anything changes
        rec = self._records.get(id(optimizer))
        if rec is not None and rec.stepped:
            raise RuntimeError("unscale_() is being called after step()")
        if rec is not None and rec.unscaled:
            raise RuntimeError("unscale_() has already been called on this optimizer")
        self._unscale(optimizer)

    def step(self, optimizer, max_norm=None, scheduler=None):
        _grads(optimizer)
        if max_norm is not None:
            if not _is_real(max_norm):
                raise TypeError("max_norm must be None or a real number")
            if not (math.isfinite(max_norm) and max_norm > 0):
                raise ValueError("max_norm must be finite and positive")
        if scheduler is not None and not callable(getattr(scheduler, "step", None)):
            raise TypeError("scheduler must have a step() method")
        rec = self._records.get(id(optimizer))
        if rec is not None and rec.stepped:
            raise RuntimeError("step() has already been called on this optimizer")
        if rec is None or not rec.unscaled:
            self._unscale(optimizer)
        rec = self._records[id(optimizer)]
        rec.stepped = True
        if rec.found_inf:
            with torch.no_grad():
                for g in _grads(optimizer):
                    g.nan_to_num_(nan=0.0, posinf=0.0, neginf=0.0)
            optimizer.step()
            return False, None
        norm = None
        if max_norm is not None:
            grads = _grads(optimizer)
            with torch.no_grad():
                sq = sum(float(torch.linalg.vector_norm(g.double())) ** 2 for g in grads)
                norm = math.sqrt(sq)
                coef = max_norm / (norm + 1e-6)
                if coef < 1.0:
                    for g in grads:
                        g.mul_(coef)
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        return True, norm

    # ------------------------------------------------------------------ the state machine

    def update(self):
        if not self._records:
            raise RuntimeError("update() needs at least one unscale_ or step in this iteration")
        if any(r.found_inf for r in self._records.values()):
            self._scale = max(self._scale * self._backoff, self._min)
            self._tracker = 0
        else:
            self._tracker += 1
            if self._tracker == self._interval:
                self._scale = min(self._scale * self._growth, self._max)
                self._tracker = 0
        self._records = {}

    # ------------------------------------------------------------------ checkpoints

    def state_dict(self):
        if self._records:
            raise RuntimeError("state_dict() is only valid between iterations")
        return {
            "scale": self._scale,
            "growth_tracker": self._tracker,
            "growth_factor": self._growth,
            "backoff_factor": self._backoff,
            "growth_interval": self._interval,
            "min_scale": self._min,
            "max_scale": self._max,
        }

    def load_state_dict(self, state):
        if not isinstance(state, dict):
            raise TypeError("state must be a dict")
        keys = {
            "scale",
            "growth_tracker",
            "growth_factor",
            "backoff_factor",
            "growth_interval",
            "min_scale",
            "max_scale",
        }
        if set(state) != keys:
            raise KeyError(f"expected keys {sorted(keys)}")
        tracker = state["growth_tracker"]
        if not _is_int(tracker):
            raise TypeError("growth_tracker must be an int")
        scale, growth, backoff, interval, lo, hi = _validated(
            state["scale"],
            state["growth_factor"],
            state["backoff_factor"],
            state["growth_interval"],
            state["min_scale"],
            state["max_scale"],
        )
        if not 0 <= tracker < interval:
            raise ValueError("growth_tracker must be in [0, growth_interval)")
        if self._records:
            raise RuntimeError("load_state_dict() is only valid between iterations")
        self._scale, self._growth, self._backoff = scale, growth, backoff
        self._interval, self._min, self._max, self._tracker = interval, lo, hi, tracker
