"""Correct, written differently: cycle located by bisect over explicit boundaries, rate built from
the reflected half angle, scheduler state kept in a dataclass."""

import bisect
import dataclasses
import math


def _check(base, total, warmup, ratio, cycles):
    problems = [
        not (math.isfinite(base) and base > 0),
        total < 1,
        warmup < 0 or warmup > total,
        not (0.0 <= ratio <= 1.0),
        cycles < 1,
        total > warmup and cycles > total - warmup,
    ]
    if any(problems):
        raise ValueError("invalid schedule arguments")


def lr_at(step, base_lr, total_steps, warmup_steps=0, min_lr_ratio=0.0, cycles=1):
    base = float(base_lr)
    _check(base, total_steps, warmup_steps, min_lr_ratio, cycles)
    if step < 0:
        raise ValueError("negative step")
    floor_lr = base * min_lr_ratio
    if step >= total_steps:
        return floor_lr
    if step < warmup_steps:
        frac = (step + 1) / warmup_steps  # 1.0 exactly on the last warmup step
        return base * frac
    span = total_steps - warmup_steps
    edges = [warmup_steps + (k * span) // cycles for k in range(cycles + 1)]
    k = bisect.bisect_right(edges, step) - 1
    j, length = step - edges[k], edges[k + 1] - edges[k]
    if j == 0:
        return base
    half = 0.5 * math.pi * ((length - j) / length)
    return floor_lr + (base - floor_lr) * math.sin(half) ** 2


@dataclasses.dataclass
class _State:
    last_step: int
    total_steps: int
    warmup_steps: int
    cycles: int
    base_lrs: list
    min_lr_ratios: list


class WarmupCosine:
    def __init__(self, optimizer, total_steps, warmup_steps=0, min_lr_ratio=0.0, cycles=1):
        self._opt = optimizer
        n = len(optimizer.param_groups)
        if isinstance(min_lr_ratio, (list, tuple)):
            if len(min_lr_ratio) != n:
                raise ValueError("ratio count")
            ratios = [float(x) for x in min_lr_ratio]
        else:
            ratios = [float(min_lr_ratio)] * n
        bases = [float(g["lr"]) for g in optimizer.param_groups]
        for b, r in zip(bases, ratios, strict=True):
            _check(b, total_steps, warmup_steps, r, cycles)
        self._s = _State(0, total_steps, warmup_steps, cycles, bases, ratios)
        self._write()

    @property
    def last_step(self):
        return self._s.last_step

    def _write(self):
        s = self._s
        self._rates = [
            lr_at(s.last_step, b, s.total_steps, s.warmup_steps, r, s.cycles)
            for b, r in zip(s.base_lrs, s.min_lr_ratios, strict=True)
        ]
        for group, rate in zip(self._opt.param_groups, self._rates, strict=True):
            group["lr"] = rate

    def step(self):
        self._s.last_step += 1
        self._write()

    def get_last_lr(self):
        return self._rates[:]

    def state_dict(self):
        d = dataclasses.asdict(self._s)  # asdict copies nested lists
        return d

    def load_state_dict(self, state):
        new = _State(**{k: state[k] for k in (f.name for f in dataclasses.fields(_State))})
        new = dataclasses.replace(
            new, base_lrs=list(new.base_lrs), min_lr_ratios=list(new.min_lr_ratios)
        )
        if len(new.base_lrs) != len(self._opt.param_groups):
            raise ValueError("group count differs")
        self._s = new
        self._write()
