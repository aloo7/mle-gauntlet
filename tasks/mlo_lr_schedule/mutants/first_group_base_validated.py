# MUTANT: The constructor validates every ratio but only the first group's base learning rate; the scheduler uses an unchecked inner formula.
# WHY: The public function already validates, so the scheduler calls the inner formula and validates once for the usual single group optimizer.
"""Reference: closed form with integer cycle arithmetic and the sin^2 half-cosine."""

import copy
import math


def _validate(base_lr, total_steps, warmup_steps, min_lr_ratio, cycles):
    if not (math.isfinite(base_lr) and base_lr > 0):
        raise ValueError(f"base_lr must be finite and positive, got {base_lr!r}")
    if total_steps < 1:
        raise ValueError("total_steps must be at least 1")
    if not 0 <= warmup_steps <= total_steps:
        raise ValueError("warmup_steps must be in [0, total_steps]")
    if not 0.0 <= min_lr_ratio <= 1.0:  # false for NaN as well
        raise ValueError("min_lr_ratio must be in [0, 1]")
    if cycles < 1 or (total_steps > warmup_steps and cycles > total_steps - warmup_steps):
        raise ValueError("cycles must be in [1, total_steps - warmup_steps]")


def lr_at(step, base_lr, total_steps, warmup_steps=0, min_lr_ratio=0.0, cycles=1):
    base = float(base_lr)
    _validate(base, total_steps, warmup_steps, min_lr_ratio, cycles)
    if step < 0:
        raise ValueError("step must be non-negative")
    return _raw_lr(step, base, total_steps, warmup_steps, min_lr_ratio, cycles)


def _raw_lr(step, base, total_steps, warmup_steps, min_lr_ratio, cycles):
    lo = base * min_lr_ratio
    if step >= total_steps:
        return lo
    if step < warmup_steps:
        done = step + 1
        # (done / warmup) is exactly 1.0 on the last warmup step; base * (done) / warmup is not
        # always base, because the product is rounded before the division.
        return base if done == warmup_steps else base * (done / warmup_steps)
    d = total_steps - warmup_steps
    g = step - warmup_steps
    # Largest k with (k * d) // cycles <= g, in integers.
    k = ((g + 1) * cycles - 1) // d
    start = (k * d) // cycles
    length = ((k + 1) * d) // cycles - start
    j = g - start
    if j == 0:
        return base  # lo + (base - lo) * 1.0 can differ from base in the last bit
    # (1 + cos(t)) / 2 == sin(pi/2 - t/2)^2. Written with the integer L - j it keeps full
    # relative accuracy near the end of a cycle, where 1 + cos(t) cancels.
    s = math.sin(math.pi * (length - j) / (2 * length))
    return lo + (base - lo) * (s * s)


class WarmupCosine:
    def __init__(self, optimizer, total_steps, warmup_steps=0, min_lr_ratio=0.0, cycles=1):
        self.optimizer = optimizer
        groups = optimizer.param_groups
        if isinstance(min_lr_ratio, (list, tuple)):
            ratios = [float(r) for r in min_lr_ratio]
            if len(ratios) != len(groups):
                raise ValueError("one min_lr_ratio per param group is required")
        else:
            ratios = [float(min_lr_ratio)] * len(groups)
        bases = [float(g["lr"]) for g in groups]
        for r in ratios:  # the base rate is validated once, for the first group
            _validate(bases[0], total_steps, warmup_steps, r, cycles)
        self._cfg = {
            "total_steps": int(total_steps),
            "warmup_steps": int(warmup_steps),
            "cycles": int(cycles),
            "base_lrs": bases,
            "min_lr_ratios": ratios,
        }
        self.last_step = 0
        self._apply()

    def _apply(self):
        c = self._cfg
        self._last_lr = [
            _raw_lr(self.last_step, b, c["total_steps"], c["warmup_steps"], r, c["cycles"])
            for b, r in zip(c["base_lrs"], c["min_lr_ratios"], strict=True)
        ]
        for g, lr in zip(self.optimizer.param_groups, self._last_lr, strict=True):
            g["lr"] = lr

    def step(self):
        self.last_step += 1
        self._apply()

    def get_last_lr(self):
        return list(self._last_lr)

    def state_dict(self):
        return {"last_step": self.last_step, **copy.deepcopy(self._cfg)}

    def load_state_dict(self, state):
        cfg = copy.deepcopy({k: state[k] for k in self._cfg})
        if len(cfg["base_lrs"]) != len(self.optimizer.param_groups):
            raise ValueError("state has a different number of param groups")
        self._cfg = cfg
        self.last_step = int(state["last_step"])
        self._apply()
