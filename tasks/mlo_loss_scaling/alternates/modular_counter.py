"""A different construction: table-driven options, a modular growth counter, multiplication by the
reciprocal, a float64 vector norm of per-tensor norms, and a ledger of optimisers kept as a list."""

import math

import torch

_FLOAT_OPTIONS = ("scale", "growth_factor", "backoff_factor", "min_scale", "max_scale")
_ORDER = (
    "scale",
    "growth_tracker",
    "growth_factor",
    "backoff_factor",
    "growth_interval",
    "min_scale",
    "max_scale",
)


def _num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _checked(opts):
    """opts: dict with the five float options and growth_interval. Returns a cleaned copy."""
    for key in _FLOAT_OPTIONS:
        if key in opts and not _num(opts[key]):
            raise TypeError(key)
    if isinstance(opts["growth_interval"], bool) or not isinstance(opts["growth_interval"], int):
        raise TypeError("growth_interval")
    out = {k: float(opts[k]) for k in _FLOAT_OPTIONS}
    out["growth_interval"] = opts["growth_interval"]
    rules = (
        all(math.isfinite(out[k]) for k in _FLOAT_OPTIONS),
        out["growth_factor"] > 1.0,
        0.0 < out["backoff_factor"] < 1.0,
        out["growth_interval"] >= 1,
        0.0 < out["min_scale"] <= out["scale"] <= out["max_scale"],
    )
    if not all(rules):
        raise ValueError("invalid scaler options")
    return out


def _optimizer_grads(optimizer):
    groups = getattr(optimizer, "param_groups", None)
    if type(groups) is not list and type(groups) is not tuple:
        raise TypeError("optimizer needs param_groups")
    found = []
    for group in groups:
        found.extend(p.grad for p in group["params"] if p.grad is not None)
    return found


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
        self._o = _checked({
            "scale": init_scale, "growth_factor": growth_factor, "backoff_factor": backoff_factor,
            "growth_interval": growth_interval, "min_scale": min_scale, "max_scale": max_scale,
        })  # fmt: skip
        self._count = 0
        self._ledger = []  # entries [optimizer, unscaled, stepped, found_inf]

    def scale(self, loss):
        if not isinstance(loss, torch.Tensor) or not torch.is_floating_point(loss):
            raise TypeError("loss must be a floating tensor")
        return torch.mul(loss, self._o["scale"])

    def get_scale(self):
        return self._o["scale"]

    def _entry(self, optimizer):
        for e in self._ledger:
            if e[0] is optimizer:
                return e
        return None

    def _divide(self, optimizer):
        inverse = 1.0 / self._o["scale"]
        bad = False
        with torch.no_grad():
            for g in _optimizer_grads(optimizer):
                g.mul_(inverse)
                bad = bad or bool((~torch.isfinite(g)).any())
        entry = self._entry(optimizer)
        if entry is None:
            entry = [optimizer, False, False, False]
            self._ledger.append(entry)
        entry[1], entry[3] = True, bad

    def unscale_(self, optimizer):
        _optimizer_grads(optimizer)
        entry = self._entry(optimizer)
        if entry is not None and entry[2]:
            raise RuntimeError("unscale_ after step")
        if entry is not None and entry[1]:
            raise RuntimeError("unscale_ twice")
        self._divide(optimizer)

    def step(self, optimizer, max_norm=None, scheduler=None):
        grads = _optimizer_grads(optimizer)
        if max_norm is not None:
            if not _num(max_norm):
                raise TypeError("max_norm")
            if not (0.0 < float(max_norm) < math.inf):
                raise ValueError("max_norm")
        if scheduler is not None and not hasattr(scheduler, "step"):
            raise TypeError("scheduler")
        if scheduler is not None and not callable(scheduler.step):
            raise TypeError("scheduler")
        entry = self._entry(optimizer)
        if entry is not None and entry[2]:
            raise RuntimeError("step twice")
        if entry is None or not entry[1]:
            self._divide(optimizer)
            entry = self._entry(optimizer)
        entry[2] = True
        if entry[3]:
            return (False, None)
        norm = None
        if max_norm is not None:
            per_tensor = [torch.linalg.vector_norm(g, dtype=torch.float64) for g in grads]
            norm = float(torch.linalg.vector_norm(torch.stack(per_tensor))) if per_tensor else 0.0
            factor = max_norm / (norm + 1e-6)
            if factor < 1.0:
                with torch.no_grad():
                    for g in grads:
                        g.mul_(factor)
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        return (True, norm)

    def update(self):
        if not self._ledger:
            raise RuntimeError("nothing recorded")
        o = self._o
        if any(e[3] for e in self._ledger):
            o["scale"] = max(o["scale"] * o["backoff_factor"], o["min_scale"])
            self._count = 0
        else:
            self._count = (self._count + 1) % o["growth_interval"]
            if self._count == 0:
                o["scale"] = min(o["scale"] * o["growth_factor"], o["max_scale"])
        self._ledger.clear()

    def state_dict(self):
        if self._ledger:
            raise RuntimeError("mid iteration")
        merged = {**self._o, "growth_tracker": self._count}
        return {k: merged[k] for k in _ORDER}

    def load_state_dict(self, state):
        if not isinstance(state, dict):
            raise TypeError("state")
        if set(state) != set(_ORDER):
            raise KeyError("keys")
        if isinstance(state["growth_tracker"], bool) or not isinstance(
            state["growth_tracker"], int
        ):
            raise TypeError("growth_tracker")
        cleaned = _checked({k: v for k, v in state.items() if k != "growth_tracker"})
        if not 0 <= state["growth_tracker"] < cleaned["growth_interval"]:
            raise ValueError("growth_tracker")
        if self._ledger:
            raise RuntimeError("mid iteration")
        self._o = cleaned
        self._count = state["growth_tracker"]
