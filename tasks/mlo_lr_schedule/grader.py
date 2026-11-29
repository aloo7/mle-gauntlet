"""Ground truth: 60-digit decimal arithmetic for the cosine, integer loops for the cycle boundaries.

Nothing here shares code or formulas with a reference: the cosine is a Taylor series in Decimal
and the cycle is found by scanning the boundaries, not by the closed-form index.
"""

import copy
import pickle
import struct
from decimal import Decimal, getcontext

from gauntlet import Check, checker, exact_equal, expect, is_number, raises, rng

CHECKS: list[Check] = []
check = checker(CHECKS)
getcontext().prec = 60
PI = Decimal("3.14159265358979323846264338327950288419716939937510582097494459")


def dec_cos(x: Decimal) -> Decimal:
    """Taylor series, 0 <= x <= pi. Terms stay below about 4, so 60 digits are plenty."""
    x2, term, total, n = x * x, Decimal(1), Decimal(1), 0
    while abs(term) > Decimal("1e-58"):
        n += 2
        term = -term * x2 / (n * (n - 1))
        total += term
    return total


def exact_lr(step, base, total, warmup, ratio, cycles) -> Decimal:
    b = Decimal(base)
    lo = Decimal(base * ratio)  # the spec defines lo as the double product
    if step >= total:
        return lo
    if step < warmup:
        return b * (step + 1) / warmup
    d = total - warmup
    bounds = [warmup + (k * d) // cycles for k in range(cycles + 1)]
    for k in range(cycles):
        if bounds[k] <= step < bounds[k + 1]:
            length, j = bounds[k + 1] - bounds[k], step - bounds[k]
            return lo + (b - lo) * (1 + dec_cos(PI * j / length)) / 2
    raise AssertionError("unreachable")


def bits(x: float) -> bytes:
    return struct.pack("<d", x)


def lr(sol, step, base, total, warmup=0, ratio=0.0, cycles=1) -> float:
    v = sol.lr_at(step, base, total, warmup_steps=warmup, min_lr_ratio=ratio, cycles=cycles)
    is_number(v, "lr_at result")
    expect(type(v).__name__ in ("float", "float64"), f"lr_at returned {type(v).__name__}")
    return float(v)


def same_bits(got: float, want: float, what: str) -> None:
    expect(bits(got) == bits(want), f"{what}: got {got!r}, expected exactly {want!r}")


def near(got: float, want: Decimal, rel: float, what: str) -> None:
    err = abs(Decimal(got) - want)
    expect(err <= Decimal(rel) * abs(want), f"{what}: got {got!r}, exact {float(want)!r}")


class FakeOptimizer:
    """The one thing the spec relies on: `param_groups`, a list of dicts with an "lr" key.

    A real torch optimizer is not used on purpose: constructing the first one costs several
    seconds of lazy imports, which would dominate the time budget of every check.
    """

    def __init__(self, params, lrs):
        self.params = params  # one float "weight" per group, updated by plain SGD
        self.param_groups = [{"params": [i], "lr": v} for i, v in enumerate(lrs)]

    def step(self):
        for g in self.param_groups:
            self.params[g["params"][0]] -= g["lr"]  # gradient fixed at 1.0


def sgd(lrs):
    """An optimizer whose param groups have the given learning rates."""
    return FakeOptimizer([0.0] * len(lrs), lrs)


def random_config(r, k):
    """Random valid (base, total, warmup, ratio, cycles) with every field exercised."""
    total = int(r.integers(30, 400))
    warmup = int(r.integers(0, total // 3 + 1))
    d = total - warmup
    return (
        float(10 ** r.uniform(-6, -1)),
        total,
        warmup,
        float(r.uniform(0.0, 0.6)) if k % 5 else 0.0,
        int(r.integers(1, min(5, d) + 1)),
    )


@check(req="R1", proves="warmup ramps as base*(step+1)/warmup, so step 0 is already nonzero")
def warmup_ramp(sol):
    for base, total, warm in [(3e-4, 200, 20), (0.1, 50, 7), (1.0, 10, 1), (2.5e-3, 90, 64)]:
        for s in range(warm):
            near(
                lr(sol, s, base, total, warm),
                exact_lr(s, base, total, warm, 0.0, 1),
                1e-12,
                f"s={s}",
            )
    expect(lr(sol, 0, 0.1, 50, 7) > 0.0, "the first update must not use a zero learning rate")


@check(req="R3", proves="the last warmup step returns base_lr bit for bit")
def last_warmup_step_is_base(sol):
    r = rng(2)
    for _ in range(300):
        base = float(10 ** r.uniform(-6, 0))
        warm = int(r.integers(3, 98))
        same_bits(lr(sol, warm - 1, base, warm + 50, warm), base, f"base={base!r} warmup={warm}")


@check(req="R2", proves="cosine decay matches the closed form on ordinary steps", obvious=True)
def cosine_matches_closed_form(sol):
    base, total, ratio = 0.01, 1000, 0.1
    for s in (1, 2, 10, 100, 250, 499, 500, 501, 750, 900):
        near(
            lr(sol, s, base, total, 0, ratio),
            exact_lr(s, base, total, 0, ratio, 1),
            1e-12,
            f"s={s}",
        )


@check(req="R2", proves="cosine progress is measured from the end of warmup to total_steps")
def cosine_offset_by_warmup(sol):
    base, total, warm, ratio = 2e-3, 300, 40, 0.05
    for s in (40, 41, 100, 169, 170, 171, 250, 298, 299):
        near(
            lr(sol, s, base, total, warm, ratio),
            exact_lr(s, base, total, warm, ratio, 1),
            1e-12,
            f"s={s}",
        )


@check(req="R2", proves="the tail of a cycle keeps relative accuracy when the floor is zero")
def tail_keeps_relative_accuracy(sol):
    # The last cycle length goes up to a million steps: at L = 1e6 an angle written as
    # pi/2 - pi*j/(2L) already carries a relative error near 1e-10 in its last step.
    for total, warm in [(5000, 0), (5100, 100), (400_000, 0), (1_000_123, 123)]:
        for back in (1, 2, 5, 50, 500):
            s = total - back
            near(
                lr(sol, s, 0.3, total, warm, 0.0),
                exact_lr(s, 0.3, total, warm, 0.0, 1),
                1e-12,
                f"s={s}",
            )
    # Same property in the last cycle of a restart schedule.
    s = 3999
    near(lr(sol, s, 1.0, 4000, 0, 0.0, 2), exact_lr(s, 1.0, 4000, 0, 0.0, 2), 1e-12, "restart tail")


@check(req="R3", proves="the first step of every cycle is base_lr bit for bit, whatever the floor")
def cycle_start_is_base(sol):
    r = rng(3)
    for k in range(300):
        base, total, warm, ratio, cycles = random_config(r, k)
        d = total - warm
        for c in range(cycles):
            s = warm + (c * d) // cycles
            same_bits(lr(sol, s, base, total, warm, ratio, cycles), base, f"cfg {k} cycle {c}")


@check(req="R4", proves="at and beyond total_steps the rate is exactly the floor and stays there")
def end_is_exact_floor(sol):
    r = rng(4)
    for k in range(60):
        base, total, warm, ratio, cycles = random_config(r, k)
        for s in (total, total + 1, total + 7919, 10**15):
            same_bits(lr(sol, s, base, total, warm, ratio, cycles), base * ratio, f"cfg {k} s={s}")
    # The last step is the last point of the cosine, not the floor.
    s = lr(sol, 99, 1.0, 100, 0, 0.0)
    near(s, exact_lr(99, 1.0, 100, 0, 0.0, 1), 1e-12, "step total-1")
    expect(s > 0.0, "step total-1 must still be above the floor")


@check(
    req="R5", proves="restart boundaries use floor(k*d/cycles) and every cycle restarts at base_lr"
)
def restart_boundaries(sol):
    for total, warm, cycles in [
        (10, 0, 4),
        (100, 7, 4),
        (107, 7, 7),
        (107, 0, 107),
        (13, 3, 5),
        (50, 2, 3),
    ]:
        base, ratio = 0.07, 0.2
        d = total - warm
        starts = {warm + (k * d) // cycles for k in range(cycles)}
        for s in range(total):
            got = lr(sol, s, base, total, warm, ratio, cycles)
            near(
                got,
                exact_lr(s, base, total, warm, ratio, cycles),
                1e-12,
                f"{(total, warm, cycles)} s={s}",
            )
            if s in starts:
                same_bits(got, base, f"restart at {s}")
        expect(lr(sol, total - 1, base, total, warm, ratio, cycles) >= base * ratio, "below floor")


@check(req="R6", proves="warmup-only, single-step, zero-warmup and constant schedules are handled")
def degenerate_shapes(sol):
    for s in range(6):  # whole schedule is warmup, cycles is ignored
        near(lr(sol, s, 0.5, 6, 6, 0.1, 3), exact_lr(s, 0.5, 6, 6, 0.1, 1), 1e-12, f"s={s}")
    same_bits(lr(sol, 5, 0.5, 6, 6, 0.1, 3), 0.5, "last of warmup-only")
    same_bits(lr(sol, 6, 0.5, 6, 6, 0.1, 3), 0.5 * 0.1, "after warmup-only")
    same_bits(lr(sol, 0, 0.3, 1), 0.3, "total_steps = 1")
    same_bits(lr(sol, 1, 0.3, 1, 0, 0.25), 0.3 * 0.25, "after total_steps = 1")
    same_bits(lr(sol, 4, 0.3, 5, 4, 0.0), 0.3, "one cosine step after warmup")
    for s in range(3):  # ratio 1 does not remove the ramp: R1 holds whatever the ratio
        near(lr(sol, s, 0.123, 40, 3, 1.0, 4), exact_lr(s, 0.123, 40, 3, 1.0, 4), 1e-12, f"{s}")
    for s in range(3, 40):  # ratio 1: constant after warmup, no rounding drift
        same_bits(lr(sol, s, 0.123, 40, 3, 1.0, 4), 0.123, f"ratio 1, s={s}")
    for s in range(40, 43):
        same_bits(lr(sol, s, 0.123, 40, 3, 1.0, 4), 0.123, f"ratio 1 end, s={s}")


@check(req="R6", proves="the documented defaults are no warmup, a zero floor and one cycle")
def defaults(sol):
    for s in (0, 1, 7, 19):
        near(sol.lr_at(s, 0.2, 20), exact_lr(s, 0.2, 20, 0, 0.0, 1), 1e-12, f"default s={s}")
    same_bits(is_number(sol.lr_at(20, 0.2, 20)), 0.0, "default floor")
    opt = sgd([0.2])
    sch = sol.WarmupCosine(opt, 20)
    for s in range(20):
        near(is_number(opt.param_groups[0]["lr"]), exact_lr(s, 0.2, 20, 0, 0.0, 1), 1e-12, f"{s}")
        sch.step()


@check(req="R7", proves="invalid arguments raise ValueError in the function and the constructor")
def invalid_arguments(sol):
    nan, inf = float("nan"), float("inf")
    # (step, base, total, warmup, ratio, cycles)
    bad = [
        (-1, 0.1, 10, 0, 0.0, 1),
        (0, 0.1, 0, 0, 0.0, 1),
        (0, 0.1, 10, -1, 0.0, 1),
        (0, 0.1, 10, 11, 0.0, 1),
        (0, 0.1, 10, 0, 0.0, 0),
        (0, 0.1, 10, 5, 0.0, 6),
        (0, 0.1, 10, 0, -0.1, 1),
        (0, 0.1, 10, 0, 1.5, 1),
        (0, 0.1, 10, 0, nan, 1),
        (0, 0.0, 10, 0, 0.0, 1),
        (0, -1.0, 10, 0, 0.0, 1),
        (0, nan, 10, 0, 0.0, 1),
        (0, inf, 10, 0, 0.0, 1),
    ]
    for step, base, total, warm, ratio, cycles in bad:
        raises(ValueError, lr, sol, step, base, total, warm, ratio, cycles)
        if step >= 0:  # the constructor has no step argument
            raises(ValueError, sol.WarmupCosine, sgd([base]), total, warm, ratio, cycles)
    raises(ValueError, sol.WarmupCosine, sgd([0.1, 0.2]), 10, 0, [0.0, 0.1, 0.2])
    raises(ValueError, sol.WarmupCosine, sgd([0.1, 0.2]), 10, 0, [0.0, 2.0])
    lr(sol, 0, 0.1, 10, 10, 0.0, 99)  # d == 0: cycles is ignored, no error
    # Every group counts, not just the first: a bad base rate or ratio later in the list.
    for later in (0.0, -1.0, nan, inf):
        raises(ValueError, sol.WarmupCosine, sgd([0.1, later]), 10, 0, 0.0, 1)
        raises(ValueError, sol.WarmupCosine, sgd([0.1, 0.3, later]), 10, 2, [0.0, 0.1, 0.2], 2)
    raises(ValueError, sol.WarmupCosine, sgd([0.1, 0.2]), 10, 0, [0.0, nan])
    raises(ValueError, sol.WarmupCosine, sgd([0.1, 0.2]), 10, 0, [0.0, -0.5])
    # d == 0 is valid for the constructor too, with any cycles (they are ignored)
    for cycles in (1, 3):
        o = sgd([0.5])
        sch = sol.WarmupCosine(o, 6, 6, 0.1, cycles)
        for k in range(9):
            want = lr(sol, k, 0.5, 6, 6, 0.1, cycles)
            same_bits(is_number(o.param_groups[0]["lr"]), want, f"d == 0 step {k}")
            sch.step()


@check(
    req="R8",
    proves="the scheduler writes exactly lr_at(last_step) to every group and copies the ratio list",
)
def scheduler_tracks_function(sol):
    bases, ratios = [0.1, 0.02, 0.005], [0.0, 0.1, 0.5]
    opt = sgd(bases)
    passed = list(ratios)
    sch = sol.WarmupCosine(opt, 40, 5, passed, 2)
    passed[:] = [0.99, 0.99, 0.99]  # the scheduler must have copied the caller's list
    passed.append(5.0)
    for i, (g, b, r) in enumerate(zip(opt.param_groups, bases, ratios, strict=True)):
        same_bits(is_number(g["lr"]), lr(sol, 0, b, 40, 5, r, 2), f"initial group {i}")
    expect(sch.last_step == 0, "last_step starts at 0")
    for k in range(1, 61):
        sch.step()
        expect(sch.last_step == k, f"last_step {sch.last_step} != {k}")
        got = sch.get_last_lr()
        expect(type(got) is list and len(got) == 3, "get_last_lr must return a list per group")
        for i, (g, b, r) in enumerate(zip(opt.param_groups, bases, ratios, strict=True)):
            want = lr(sol, k, b, 40, 5, r, 2)
            same_bits(is_number(g["lr"]), want, f"group {i} step {k}")
            same_bits(is_number(got[i]), want, f"get_last_lr {i} step {k}")
    got = sch.get_last_lr()
    got.append(99.0)
    got[0] = -1.0
    expect(len(sch.get_last_lr()) == 3 and sch.get_last_lr()[0] >= 0.0, "get_last_lr must copy")
    # A float ratio applies to every group, and a real update uses lr_at(0) first.
    o = sgd([0.5])
    sc = sol.WarmupCosine(o, 12, 3, 0.1)
    want_w = 0.0
    for i in range(12):
        o.step()
        sc.step()
        want_w -= lr(sol, i, 0.5, 12, 3, 0.1)
    near(o.params[0], Decimal(want_w), 1e-12, "weights after 12 updates")


@check(
    req="R9", proves="a loaded scheduler continues bit for bit, whatever the target optimizer held"
)
def resume_is_bitwise(sol):
    bases, ratios = [0.1, 0.03], [0.1, 0.0]
    args = {"total_steps": 50, "warmup_steps": 5, "cycles": 3}
    ref = sol.WarmupCosine(sgd(bases), min_lr_ratio=ratios, **args)
    traj = [ref.get_last_lr()]
    for _ in range(140):
        ref.step()
        traj.append(ref.get_last_lr())
    for k in (0, 3, 5, 17, 49, 50, 80):
        a = sol.WarmupCosine(sgd(bases), min_lr_ratio=ratios, **args)
        for _ in range(k):
            a.step()
        blob = pickle.dumps(a.state_dict())
        opt_b = sgd([7.0, 9.0])  # garbage rates, as in an optimizer restored from a checkpoint
        b = sol.WarmupCosine(opt_b, total_steps=11, warmup_steps=2, min_lr_ratio=0.9, cycles=1)
        b.load_state_dict(pickle.loads(blob))
        expect(b.last_step == k, f"last_step after load {b.last_step} != {k}")
        for i, g in enumerate(opt_b.param_groups):
            same_bits(is_number(g["lr"]), traj[k][i], f"k={k} group {i} right after load")
        for n in range(k, k + 60):
            for i, g in enumerate(opt_b.param_groups):
                same_bits(is_number(g["lr"]), traj[n][i], f"k={k} step {n} group {i}")
            same_bits(b.get_last_lr()[0], traj[n][0], f"k={k} get_last_lr at {n}")
            b.step()


@check(
    req="R9",
    proves="state_dict is a detached snapshot and load_state_dict neither aliases nor half-applies",
)
def state_is_a_snapshot(sol):
    a = sol.WarmupCosine(sgd([0.1, 0.2]), 30, 4, [0.0, 0.5], 2)
    for _ in range(9):
        a.step()
    sd = a.state_dict()
    expect(type(sd) is dict, "state_dict must be a plain dict")
    frozen = copy.deepcopy(sd)
    for _ in range(25):
        a.step()  # must not leak into sd
    exact_equal(sd, frozen, "state_dict after later steps")
    want = []
    ctl = sol.WarmupCosine(sgd([0.1, 0.2]), 30, 4, [0.0, 0.5], 2)
    for _ in range(9):
        ctl.step()
    for _ in range(40):
        want.append(ctl.get_last_lr())
        ctl.step()
    # A snapshot is detached both ways: editing it does not reach back into the scheduler.
    _scramble(a.state_dict())
    for n in range(34, 40):
        for x, y in zip(a.get_last_lr(), want[n - 9], strict=True):
            same_bits(is_number(x), y, f"step {n} after its own state_dict was edited")
        a.step()
    b = sol.WarmupCosine(sgd([1.0, 1.0]), 5, 0, 0.0, 1)
    b.load_state_dict(sd)
    _scramble(sd)  # b must have copied what it needs
    for n in range(40):
        for x, y in zip(b.get_last_lr(), want[n], strict=True):
            same_bits(is_number(x), y, f"step {n} after the source dict was mutated")
        b.step()
    # A rejected state changes nothing, seen through the steps that follow and not only the
    # cached rates. Every number of the target differs from the state's, so any field copied
    # before the group count was compared shows up as a different trajectory.
    opt_one, opt_ctl = sgd([0.4]), sgd([0.4])
    one_group = sol.WarmupCosine(opt_one, 50, 3, 0.3, 3)
    control = sol.WarmupCosine(opt_ctl, 50, 3, 0.3, 3)
    for _ in range(11):
        one_group.step()
        control.step()
    raises(ValueError, one_group.load_state_dict, frozen)
    expect(one_group.last_step == 11, "a rejected state must not move last_step")
    for n in range(70):
        same_bits(
            is_number(opt_one.param_groups[0]["lr"]), opt_ctl.param_groups[0]["lr"], f"opt {n}"
        )
        same_bits(is_number(one_group.get_last_lr()[0]), control.get_last_lr()[0], f"step {n}")
        one_group.step()
        control.step()


def _scramble(obj):
    """Overwrite every number in a nested dict/list in place."""
    items = obj.items() if isinstance(obj, dict) else enumerate(obj)
    for k, v in list(items):
        if isinstance(v, (dict, list)):
            _scramble(v)
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            obj[k] = -7.0 if isinstance(v, float) else 10**6
    return obj
