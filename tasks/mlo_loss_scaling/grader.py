"""Ground truth for the loss scaler, all of it written out here.

Three independent oracles, none of them taken from a solution:
* `Sim`, the state machine of R5 as a few lines of Python, cross-checked against a table that was
  worked out by hand (see `HAND_TABLE`);
* gradients known in closed form (integers over 16, so that scaling by a power of two is exact in
  float32 as well), so that "divided once, not twice" is a statement about numbers;
* `Adam`, written out below, and `np_adam`, its numpy twin, for the training loop. Because an
  optimiser that is skipped must not move at all (not its weights, not its moments, not its step
  counter), a single wrong skip shows up as a different trajectory.

Optimisers are `Stub` objects that expose only `param_groups` and `step()` and record what they
saw, so a solution that leans on anything else of the optimiser fails.
"""

import math

import numpy as np
import torch

from gauntlet import Check, checker, close, exact_equal, expect, is_tensor, raises, rng

CHECKS: list[Check] = []
check = checker(CHECKS)

F32, F64 = torch.float32, torch.float64
INF, NAN = float("inf"), float("nan")
BAD_VALUES = (INF, NAN, -INF)
DEFAULTS = {
    "scale": 65536.0,
    "growth_tracker": 0,
    "growth_factor": 2.0,
    "backoff_factor": 0.5,
    "growth_interval": 2000,
    "min_scale": 1.0,
    "max_scale": 16777216.0,
}


# ----------------------------------------------------------------------------- helpers


def tt(a, dtype=F64):
    """numpy float64 to a torch tensor of `dtype`."""
    return torch.from_numpy(np.ascontiguousarray(a, dtype=np.float64)).to(dtype)


def dyadic(g, shape):
    """Multiples of 1/16 in [-2, 2]; exact in float32, and so are their products with 2**k."""
    return g.integers(-32, 33, size=shape) / 16.0


def param(values, dtype=F64):
    return torch.nn.Parameter(tt(values, dtype))


class Stub:
    """The whole optimiser interface the spec promises: `param_groups` and `step()`."""

    def __init__(self, groups, log=None):
        self.param_groups = [{"params": list(g)} for g in groups]
        self.calls = 0
        self.seen = []  # per call, a copy of every gradient (None for a missing one)
        self.log = log

    def step(self):
        self.calls += 1
        self.seen.append(
            [
                None if p.grad is None else p.grad.detach().clone()
                for grp in self.param_groups
                for p in grp["params"]
            ]
        )
        if self.log is not None:
            self.log.append("opt")


class Sched:
    """Counts its steps and writes into the same log as a Stub."""

    def __init__(self, log):
        self.count, self.log = 0, log

    def step(self):
        self.count += 1
        self.log.append("sched")


def res(out, name="step()"):
    """Validate the (stepped, norm) pair and return it."""
    expect(isinstance(out, tuple) and len(out) == 2, f"{name} must return a tuple (stepped, norm)")
    ok, norm = out
    expect(type(ok) is bool, f"{name}: stepped must be a bool, got {type(ok).__name__}")
    if norm is not None:
        expect(
            type(norm) is float, f"{name}: norm must be a Python float, got {type(norm).__name__}"
        )
    return ok, norm


def scale_of(sc):
    s = sc.get_scale()
    expect(type(s) is float, f"get_scale() must return a Python float, got {type(s).__name__}")
    return s


def snapshot(sc):
    return sc.state_dict()


def poke(p, value, index=-1):
    """Put a non-finite value into a gradient, as an overflow in one micro-batch would."""
    p.grad.view(-1)[index] = value


def tol(dtype):
    return (1e-6, 1e-30) if dtype == F32 else (1e-14, 1e-30)


class Sim:
    """R5, from the spec: the only state is (scale, tracker)."""

    def __init__(self, init, growth, backoff, interval, lo, hi):
        self.scale, self.tracker = float(init), 0
        self.growth, self.backoff, self.interval, self.lo, self.hi = (
            growth,
            backoff,
            interval,
            lo,
            hi,
        )
        self.clamped_lo = self.clamped_hi = False

    def update(self, found_inf):
        if found_inf:
            s = self.scale * self.backoff
            self.clamped_lo |= s < self.lo
            self.scale, self.tracker = max(s, self.lo), 0
        else:
            self.tracker += 1
            if self.tracker == self.interval:
                s = self.scale * self.growth
                self.clamped_hi |= s > self.hi
                self.scale, self.tracker = min(s, self.hi), 0


GRADS = [0.5, -0.25, 1.0, 2.0]


def drive(sol, cfg, pattern):
    """One parameter, one optimiser, one iteration per entry of `pattern` (True means overflow)."""
    p = param(GRADS)
    opt = Stub([[p]])
    sc = sol.LossScaler(**cfg)
    out = []
    k = 0
    for bad in pattern:
        p.grad = tt(np.array(GRADS) * scale_of(sc))
        if bad:
            poke(p, BAD_VALUES[k % 3], k % 4)
            k += 1
        ok, _ = res(sc.step(opt))
        expect(ok is (not bad), "step() must report whether the optimiser stepped")
        sc.update()
        out.append((scale_of(sc), snapshot(sc)["growth_tracker"]))
    return out, opt.calls


# ----------------------------------------------------------------------------- checks


@check(
    req="R1",
    proves="scale() multiplies the loss, keeps dtype, shape and graph, rejects non-tensors",
    obvious=True,
)
def scale_multiplies_loss(sol):
    sc = sol.LossScaler()
    exact_equal(sc.state_dict(), DEFAULTS, "state of a default scaler")
    expect(scale_of(sc) == 65536.0, "the default scale is 65536")
    for dtype, s in ((F32, 4096.0), (F64, 1000.0)):
        sc = sol.LossScaler(init_scale=s)
        x = param([[1.5, -2.0, 0.25], [0.75, 1.0, -0.5]], dtype)
        loss = (x * x).sum()
        out = sc.scale(loss)
        is_tensor(out, (), dtype, "scaled loss")
        expect(out.requires_grad, "the scaled loss must stay in the autograd graph")
        exact_equal(out.detach(), (loss * s).detach(), "scaled loss")
        out.backward()
        rt, at = tol(dtype)
        close(
            x.grad,
            2 * x.detach().double() * s,
            rtol=rt,
            atol=at,
            name="gradient of the scaled loss",
        )
        vec = (x.detach() * 3).sum(1)
        is_tensor(sc.scale(vec), (2,), dtype, "scaling a vector loss")
        expect(scale_of(sc) == s, "scale() must not change the scale")
    for bad in (1.0, [loss], torch.ones(2, dtype=torch.int64), "x", None):
        raises(TypeError, sc.scale, bad)


@check(
    req="R2",
    proves="unscale_ divides every gradient of every group in place, ignores None",
)
def unscale_divides_in_place(sol):
    g = rng(21)
    for S in (8.0, 3.0):
        shapes = {"w1": ((3, 4), F32), "w2": ((5,), F32), "w3": ((2,), F32), "w4": ((2, 3), F64)}
        ps = {k: param(dyadic(g, s), d) for k, (s, d) in shapes.items()}
        true = {k: dyadic(g, s) for k, (s, d) in shapes.items()}
        for k in ("w1", "w2", "w4"):
            ps[k].grad = tt(true[k] * S, shapes[k][1])
        opt = Stub([[ps["w1"], ps["w2"]], [ps["w3"]], [ps["w4"]]])
        before = {k: (ps[k].grad, ps[k].grad.data_ptr()) for k in ("w1", "w2", "w4")}
        weights = {k: p.detach().clone() for k, p in ps.items()}
        sc = sol.LossScaler(init_scale=S)
        expect(sc.unscale_(opt) is None, "unscale_ returns None")
        for k, (grad, ptr) in before.items():
            p = ps[k]
            expect(
                p.grad is grad and p.grad.data_ptr() == ptr,
                f"{k}: the gradient must be divided in place",
            )
            is_tensor(p.grad, shapes[k][0], shapes[k][1], f"{k}.grad")
            rt, at = tol(shapes[k][1])
            close(p.grad, true[k], rtol=rt, atol=at, name=f"{k}.grad after unscale_")
        expect(ps["w3"].grad is None, "a parameter without a gradient must stay without one")
        expect(opt.calls == 0, "unscale_ must not call optimizer.step")
        for k, p in ps.items():
            expect(
                bool(torch.equal(p.detach(), weights[k])), "unscale_ must not touch the parameters"
            )
        expect(scale_of(sc) == S, "unscale_ must not change the scale")
    # Non-finite entries stay non-finite, the others are still divided.
    p = param(np.zeros(5), F32)
    p.grad = tt(np.array([2.0, INF, -INF, NAN, 4.0]), F32)
    sc = sol.LossScaler(init_scale=2.0)
    sc.unscale_(Stub([[p]]))
    close(p.grad, np.array([1.0, INF, -INF, NAN, 2.0]), rtol=1e-6, name="non-finite entries")


@check(
    req="R3",
    proves="unscale_ twice, unscale_ after step and step twice raise; no double division",
)
def unscale_once_per_iteration(sol):
    g = rng(22)
    true = dyadic(g, (6,))
    S = 8.0
    w = param(np.zeros(6))
    opt = Stub([[w]])
    sc = sol.LossScaler(init_scale=S, growth_interval=2)
    # Manual unscale_ then step: the optimiser sees the gradient divided exactly once.
    w.grad = tt(true * S)
    sc.unscale_(opt)
    once = w.grad.clone()
    raises(RuntimeError, sc.unscale_, opt)
    expect(bool(torch.equal(w.grad, once)), "a refused unscale_ must leave the gradient alone")
    ok, _ = res(sc.step(opt))
    expect(ok, "a finite gradient must be stepped")
    close(opt.seen[0][0], true, rtol=1e-14, name="gradient seen after unscale_ + step")
    raises(RuntimeError, sc.unscale_, opt)
    raises(RuntimeError, sc.step, opt)
    expect(opt.calls == 1, "a refused step must not reach the optimiser")
    sc.update()
    want = {**DEFAULTS, "scale": S, "growth_interval": 2, "growth_tracker": 1}
    exact_equal(sc.state_dict(), want, "state after the refused calls and one update")
    # The next iteration is fresh; step alone unscales, once.
    w.grad = tt(true * S)
    ok, _ = res(sc.step(opt))
    close(opt.seen[1][0], true, rtol=1e-14, name="gradient seen after step alone")
    sc.update()
    expect(
        scale_of(sc) == 2 * S and snapshot(sc)["growth_tracker"] == 0,
        "second good iteration must grow",
    )
    # Two optimisers in one iteration are tracked separately.
    w2 = param(np.zeros(6))
    opt2 = Stub([[w2]])
    w.grad, w2.grad = tt(true * 2 * S), tt(true * 2 * S)
    sc.unscale_(opt)
    sc.unscale_(opt2)
    sc.step(opt)
    sc.step(opt2)
    close(opt.seen[2][0], true, rtol=1e-14, name="first optimiser")
    close(opt2.seen[0][0], true, rtol=1e-14, name="second optimiser")
    sc.update()
    # A manual unscale_ that found an overflow makes step skip, and step does not unscale again.
    w.grad = tt(true * S)
    poke(w, INF, 1)
    sc.unscale_(opt)
    seen = w.grad.clone()
    ok, norm = res(sc.step(opt))
    expect(ok is False and norm is None, "unscale_ found an overflow, so step must skip")
    expect(bool(torch.equal(w.grad, seen)), "step must not unscale again")
    expect(opt.calls == 3, "a skipped step must not reach the optimiser")
    # A skipped step still counts as the step of this iteration: a second one is refused too.
    raises(RuntimeError, sc.step, opt)
    raises(RuntimeError, sc.unscale_, opt)
    expect(bool(torch.equal(w.grad, seen)), "refused calls after a skipped step change nothing")
    expect(opt.calls == 3, "a refused step after a skipped one must not reach the optimiser")


@check(
    req="R4",
    proves="a non-finite gradient skips the step, leaves the optimiser alone, backs off",
    obvious=True,
)
def skip_on_nonfinite_basic(sol):
    true = np.array(GRADS)
    for bad in BAD_VALUES:
        w = param(true)
        opt = Stub([[w]])
        sc = sol.LossScaler(init_scale=64.0)
        w.grad = tt(true * 64.0)
        poke(w, bad, 1)
        ok, norm = res(sc.step(opt))
        expect(ok is False and norm is None, f"{bad}: a skipped step returns (False, None)")
        expect(opt.calls == 0, f"{bad}: optimizer.step must not be called")
        want = true.copy()
        want[1] = bad
        close(w.grad, want, rtol=1e-14, name="gradient left after a skipped step")
        sc.update()
        expect(scale_of(sc) == 32.0, f"{bad}: the scale must be halved")
        expect(snapshot(sc)["growth_tracker"] == 0, "the tracker must restart")
        w.grad = tt(true * 32.0)
        ok, _ = res(sc.step(opt))
        expect(ok and opt.calls == 1, "the next finite iteration must step")


@check(
    req="R4",
    proves="overflow is found in any group and position, and judged after unscaling",
)
def skip_detects_every_position(sol):
    g = rng(24)
    shapes = {
        "a": ((2, 3), F32),
        "b": ((4,), F64),
        "c": ((3,), F32),
        "d": ((2,), F32),
        "e": ((5,), F32),
        "f": ((2, 2), F64),
    }
    true = {k: dyadic(g, s) for k, (s, d) in shapes.items()}
    for target in ("a", "b", "c", "e", "f"):
        for index in (0, -1):
            for bad in BAD_VALUES:
                ps = {k: param(true[k], d) for k, (s, d) in shapes.items()}
                for k in ps:
                    if k != "d":
                        ps[k].grad = tt(true[k] * 4.0, shapes[k][1])
                poke(ps[target], bad, index)
                opt = Stub([[ps["a"], ps["b"]], [ps["c"]], [ps["d"], ps["e"]], [ps["f"]]])
                sc = sol.LossScaler(init_scale=4.0)
                ok, norm = res(sc.step(opt))
                expect(
                    ok is False and norm is None and opt.calls == 0,
                    f"{bad} in {target}[{index}] must skip the step",
                )
                sc.update()
                expect(scale_of(sc) == 2.0, f"{bad} in {target}[{index}] must back the scale off")
    # Control: the same layout without a poison steps once with the unscaled gradients.
    ps = {k: param(true[k], d) for k, (s, d) in shapes.items()}
    for k in ps:
        if k != "d":
            ps[k].grad = tt(true[k] * 4.0, shapes[k][1])
    opt = Stub([[ps["a"], ps["b"]], [ps["c"]], [ps["d"], ps["e"]], [ps["f"]]])
    ok, _ = res(sol.LossScaler(init_scale=4.0).step(opt))
    expect(ok and opt.calls == 1, "a finite iteration must step")
    # A finite gradient that overflows when divided by a scale below one counts (R2).
    for raw, expect_skip in ((1e38, True), (8e37, False)):
        w = param([0.0, 0.0], F32)
        w.grad = torch.tensor([raw, 1.0], dtype=F32)
        opt = Stub([[w]])
        ok, _ = res(sol.LossScaler(init_scale=0.25, min_scale=0.125).step(opt))
        expect(
            ok is not expect_skip, f"raw gradient {raw} divided by 0.25: skip must be {expect_skip}"
        )


@check(
    req="R4",
    proves="huge finite float32 gradients are not skipped and are clipped without overflow",
)
def huge_finite_gradients_step_and_clip(sol):
    # A sum or a float32 norm of these overflows (600 * 1.5e38 > 3.4e38); each entry is finite.
    S = 2.0
    a_raw = np.full(600, 3.0e38)
    b_raw = np.full(400, -3.0e38)
    a, b = param(np.zeros(600), F32), param(np.zeros(400), F32)
    a.grad, b.grad = tt(a_raw, F32), tt(b_raw, F32)
    opt = Stub([[a], [b]])
    sc = sol.LossScaler(init_scale=S)
    u_a, u_b = a.grad.double().numpy() / S, b.grad.double().numpy() / S
    norm = math.sqrt(float((u_a**2).sum() + (u_b**2).sum()))
    max_norm = 1e30
    ok, got = res(sc.step(opt, max_norm=max_norm))
    expect(ok is True, "large finite gradients must not skip the step")
    close(got, norm, rtol=1e-12, name="norm of the unscaled gradients")
    coef = max_norm / (norm + 1e-6)
    close(opt.seen[0][0], u_a * coef, rtol=1e-6, name="clipped gradient of a")
    close(opt.seen[0][1], u_b * coef, rtol=1e-6, name="clipped gradient of b")
    sc.update()
    expect(snapshot(sc)["growth_tracker"] == 1, "a good iteration")
    a.grad, b.grad = tt(a_raw, F32), tt(b_raw, F32)
    ok, got = res(sc.step(opt))
    expect(ok and got is None, "without max_norm the second item is None")
    close(opt.seen[1][0], u_a, rtol=1e-6, name="unclipped gradient of a")


@check(
    req="R5",
    proves="growth and backoff match a hand table and a simulation, odd factors, both bounds",
)
def state_machine_table_and_random_configs(sol):
    cfg = {
        "init_scale": 8.0,
        "growth_factor": 2.0,
        "backoff_factor": 0.5,
        "growth_interval": 3,
        "min_scale": 1.0,
        "max_scale": 32.0,
    }
    bad_at = {5, 8, 9, 10, 11, 30}
    pattern = [i in bad_at for i in range(1, 31)]
    # Worked by hand: (scale, tracker) after each of the 30 iterations. Growth comes at the third
    # good iteration in a row (3, 14, 17, 20, 23, 26, 29), backoff halves down to the minimum 1 and
    # stays there (iteration 11 would give 0.5), iteration 29 would give 64 and is clamped to 32.
    hand = [
        (8, 1),
        (8, 2),
        (16, 0),
        (16, 1),
        (8, 0),
        (8, 1),
        (8, 2),
        (4, 0),
        (2, 0),
        (1, 0),
        (1, 0),
        (1, 1),
        (1, 2),
        (2, 0),
        (2, 1),
        (2, 2),
        (4, 0),
        (4, 1),
        (4, 2),
        (8, 0),
        (8, 1),
        (8, 2),
        (16, 0),
        (16, 1),
        (16, 2),
        (32, 0),
        (32, 1),
        (32, 2),
        (32, 0),
        (16, 0),
    ]
    sim = Sim(8.0, 2.0, 0.5, 3, 1.0, 32.0)
    mine = []
    for bad in pattern:
        sim.update(bad)
        mine.append((sim.scale, sim.tracker))
    expect(
        mine == [(float(s), t) for s, t in hand], "grader error: Sim disagrees with the hand table"
    )
    got, calls = drive(sol, cfg, pattern)
    for i, (want, have) in enumerate(zip(hand, got, strict=True)):
        expect(
            have == (float(want[0]), want[1]),
            f"iteration {i + 1}: expected (scale, tracker) = {want}, got {have}",
        )
    expect(calls == 24, "the optimiser must step on exactly the 24 good iterations")
    # Both bounds are clamps, not vetoes: here the scale is strictly inside the range and the
    # product passes the bound. Worked by hand for init 6, factors 2 and 0.5, interval 2, bounds
    # 4 and 10: 3 -> 4; 8 at the second good; 16 -> 10; 5; 2.5 -> 4.
    clamp_cfg = {
        "init_scale": 6.0,
        "growth_factor": 2.0,
        "backoff_factor": 0.5,
        "growth_interval": 2,
        "min_scale": 4.0,
        "max_scale": 10.0,
    }
    clamp_hand = [(4.0, 0), (4.0, 1), (8.0, 0), (8.0, 1), (10.0, 0), (5.0, 0), (4.0, 0)]
    got, _ = drive(sol, clamp_cfg, [True, False, False, False, False, True, True])
    expect(
        got == clamp_hand,
        f"clamping from inside the range: expected {clamp_hand}, got {got}",
    )
    # Random patterns against the simulation, in exact float arithmetic. Non-power-of-two factors
    # make the order of the multiplication and the clamp visible in the last bit.
    g = rng(25)
    configs = [
        (
            {
                "init_scale": 1.0,
                "growth_factor": 2.0,
                "backoff_factor": 0.5,
                "growth_interval": 1,
                "min_scale": 0.25,
                "max_scale": 8.0,
            },
            "lo",
            "hi",
        ),
        (
            {
                "init_scale": 1000.0,
                "growth_factor": 1.5,
                "backoff_factor": 0.3,
                "growth_interval": 4,
                "min_scale": 1.0,
                "max_scale": 5000.0,
            },
            None,
            None,
        ),
        (
            {
                "init_scale": 65536.0,
                "growth_factor": 2.0,
                "backoff_factor": 0.5,
                "growth_interval": 5,
                "min_scale": 1.0,
                "max_scale": 65536.0,
            },
            None,
            "hi",
        ),
        (
            {
                "init_scale": 1.0,
                "growth_factor": 4.0,
                "backoff_factor": 0.25,
                "growth_interval": 2,
                "min_scale": 1.0,
                "max_scale": 16.0,
            },
            "lo",
            None,
        ),
    ]
    for cfg, want_lo, want_hi in configs:
        # Enough good iterations to pass the maximum, then enough bad ones to pass the minimum.
        prefix = [False] * (cfg["growth_interval"] * 8) if want_hi else []
        prefix += [True] * 6 if want_lo else []
        pattern = prefix + [bool(x) for x in g.random(70) < 0.25]
        sim = Sim(
            cfg["init_scale"],
            cfg["growth_factor"],
            cfg["backoff_factor"],
            cfg["growth_interval"],
            cfg["min_scale"],
            cfg["max_scale"],
        )
        want = []
        for bad in pattern:
            sim.update(bad)
            want.append((sim.scale, sim.tracker))
        if (want_lo and not sim.clamped_lo) or (want_hi and not sim.clamped_hi):
            raise RuntimeError("grader error: a pattern did not reach the bound it was built for")
        got, calls = drive(sol, cfg, pattern)
        for i, (w, h) in enumerate(zip(want, got, strict=True)):
            expect(
                h == w, f"config {cfg}, iteration {i + 1}: expected (scale, tracker) = {w}, got {h}"
            )
        expect(
            calls == pattern.count(False), "the optimiser must step on exactly the good iterations"
        )


@check(
    req="R5",
    proves="optimisers skip on their own, back off once; update() needs an iteration",
)
def multiple_optimizers_and_update_errors(sol):
    g = rng(26)
    sc = sol.LossScaler(init_scale=64.0, growth_interval=3)
    raises(RuntimeError, sc.update)
    exact_equal(
        sc.state_dict(),
        {**DEFAULTS, "scale": 64.0, "growth_interval": 3},
        "state after a refused update",
    )
    a = param(np.zeros(3))
    b1, b2 = param(np.zeros(3), F32), param(np.zeros(2), F32)
    ta, tb1, tb2 = dyadic(g, 3), dyadic(g, 3), dyadic(g, 2)
    opt_a, opt_b, opt_c = Stub([[a]]), Stub([[b1], [b2]]), Stub([[param(np.zeros(1))]])

    def load(S, bad_a=False, bad_b=False):
        a.grad, b1.grad, b2.grad = tt(ta * S), tt(tb1 * S, F32), tt(tb2 * S, F32)
        if bad_a:
            poke(a, INF)
        if bad_b:
            poke(b2, NAN, 0)

    # A overflows, B and C are fine: A skips, B and C step, and the scale halves once.
    load(64.0, bad_a=True)
    expect(res(sc.step(opt_a))[0] is False, "A overflowed")
    expect(res(sc.step(opt_b))[0] is True, "B did not overflow")
    expect(res(sc.step(opt_c))[0] is True, "C has no gradients and no overflow")
    sc.update()
    expect(
        scale_of(sc) == 32.0 and snapshot(sc)["growth_tracker"] == 0,
        "one halving for one bad iteration",
    )
    expect(
        (opt_a.calls, opt_b.calls, opt_c.calls) == (0, 1, 1), "each optimiser decides on its own"
    )
    close(opt_b.seen[0][0], tb1, rtol=1e-6, name="B sees its own unscaled gradient")
    # Both overflow: still one halving. The order of the steps does not matter.
    load(32.0, bad_a=True, bad_b=True)
    expect(res(sc.step(opt_b))[0] is False and res(sc.step(opt_a))[0] is False, "both skip")
    sc.update()
    expect(scale_of(sc) == 16.0, "two overflowing optimisers still halve once")
    # Good iterations count once however many optimisers there are.
    for i in range(3):
        load(scale_of(sc))
        sc.step(opt_a)
        sc.step(opt_b)
        sc.update()
        if i < 2:
            expect(snapshot(sc)["growth_tracker"] == i + 1, "the tracker counts iterations")
    expect(scale_of(sc) == 32.0, "three good iterations in a row grow the scale")
    # An optimiser that was unscaled but never stepped still counts with its overflow.
    load(32.0, bad_b=True)
    sc.unscale_(opt_b)
    load(32.0)
    sc.step(opt_a)
    sc.update()
    expect(scale_of(sc) == 16.0, "an unscaled optimiser's overflow counts at update()")
    raises(RuntimeError, sc.update)


@check(
    req="R6",
    proves="clipping: global norm of unscaled gradients, 1e-6 term, never grows, in place",
)
def clip_after_unscale(sol):
    g = rng(27)
    S = 1024.0
    ta, tb = g.normal(size=(3, 4)), g.normal(size=4)
    tc = tt(g.normal(size=3), F32).double().numpy()  # float32 values, kept as float64 for the truth
    n = math.sqrt(float((ta**2).sum() + (tb**2).sum() + (tc**2).sum()))
    a, b, c, d = param(ta), param(tb), param(tc, F32), param(np.zeros(2))
    opt = Stub([[a, b], [c, d]])
    sc = sol.LossScaler(init_scale=S)

    def run(max_norm):
        a.grad, b.grad, c.grad = tt(ta * S), tt(tb * S), tt(tc * S, F32)
        d.grad = None
        ok, norm = res(sc.step(opt, max_norm=max_norm))
        sc.update()
        expect(ok, "a finite iteration must step")
        return norm, opt.seen[-1]

    for max_norm, name in (
        (0.5 * n, "norm halved"),
        (2.0 * n, "norm below the limit"),
        (n, "norm equal to the limit"),
        (1, "int limit"),
    ):
        norm, seen = run(max_norm)
        close(norm, n, rtol=1e-12, name=f"{name}: returned norm (before clipping)")
        coef = min(1.0, max_norm / (n + 1e-6))
        close(seen[0], ta * coef, rtol=1e-12, name=f"{name}: a")
        close(seen[1], tb * coef, rtol=1e-12, name=f"{name}: b")
        close(seen[2], tc * coef, rtol=2e-6, name=f"{name}: c (float32)")
        expect(seen[3] is None, "a parameter without a gradient stays without one")
        is_tensor(seen[2], (3,), F32, "c")
    norm, seen = run(None)
    expect(norm is None, "no clipping: the norm is None")
    close(seen[0], ta, rtol=1e-12, name="unclipped a")
    close(seen[2], tc, rtol=1e-6, name="unclipped c")


@check(
    req="R7",
    proves="the scheduler steps once after the optimiser, only when the step ran",
)
def scheduler_steps_only_after_a_real_step(sol):
    log = []
    w = param([0.0, 0.0])
    opt = Stub([[w]], log)
    sched = Sched(log)
    sc = sol.LossScaler(init_scale=16.0, growth_interval=50)
    pattern = [False, True, False, False, True, True, False]
    for i, bad in enumerate(pattern):
        before = len(log)
        w.grad = tt(np.array([1.0, 2.0]) * scale_of(sc))
        if bad:
            poke(w, INF if i % 2 else NAN, 0)
        ok, _ = res(sc.step(opt, scheduler=sched))
        sc.update()
        expect(ok is (not bad), "stepped flag")
        expect(
            log[before:] == ([] if bad else ["opt", "sched"]),
            f"iteration {i}: events were {log[before:]}",
        )
    expect(
        sched.count == 4 and opt.calls == 4, "four steps ran, so the scheduler stepped four times"
    )
    # No scheduler is fine, and a manual unscale_ does not change the rule.
    w.grad = tt(np.array([1.0, 2.0]) * scale_of(sc))
    sc.unscale_(opt)
    expect(res(sc.step(opt, scheduler=sched))[0], "step after unscale_")
    expect(sched.count == 5, "scheduler stepped after the manual unscale_ path as well")
    sc.update()
    w.grad = tt(np.array([1.0, 2.0]) * scale_of(sc))
    expect(res(sc.step(opt))[0] and sched.count == 5, "scheduler=None does nothing")


@check(
    req="R8",
    proves="accumulation windows with overflows match a hand simulation of the whole loop",
)
def accumulation_windows_match_simulation(sol):
    g = rng(28)
    K, M, ITERS = 3, 4, 26
    cfg = {
        "init_scale": 1024.0,
        "growth_factor": 2.0,
        "backoff_factor": 0.5,
        "growth_interval": 3,
        "min_scale": 4.0,
        "max_scale": 8192.0,
    }
    lrs = (0.05, 0.02)
    W0, b0, u0 = g.normal(size=(3, 4)) * 1.5, g.normal(size=3), g.normal(size=2)
    Wt, bt = g.normal(size=(3, 4)), g.normal(size=3)
    # Every third window has inputs ten times larger, so its gradient norm is about a hundred times
    # larger: those windows are clipped (the limit is half the first norm) and the others are not.
    amp = np.where(np.arange(ITERS) % 3 == 0, 3.0, 0.3)
    X = g.normal(size=(ITERS, K, M, 4)) * amp[:, None, None, None]
    Y = X @ Wt.T + bt + 0.1 * g.normal(size=(ITERS, K, M, 3))
    bad = {
        3: ("b", NAN),
        4: ("W", INF),
        9: ("W", NAN),
        10: ("b", INF),
        11: ("W", INF),
        12: ("W", -INF),
        13: ("b", NAN),
        14: ("b", NAN),
        15: ("W", INF),
        16: ("W", NAN),
        17: ("b", INF),
    }

    def window_grads(W, b, it):
        gW, gb = np.zeros_like(W), np.zeros_like(b)
        for j in range(K):
            R = X[it, j] @ W.T + b - Y[it, j]
            s = 2.0 / R.size / K
            gW, gb = gW + s * R.T @ X[it, j], gb + s * R.sum(0)
        return gW, gb

    first_norm = math.sqrt(float(sum((x**2).sum() for x in window_grads(W0, b0, 0))))
    max_norm = 0.5 * first_norm

    # --- the simulation: nothing of the solution in it
    W, b, u = W0.copy(), b0.copy(), u0.copy()
    mom = {k: [np.zeros_like(v), np.zeros_like(v), 0] for k, v in (("W", W), ("b", b))}
    sim = Sim(
        *(
            cfg[k]
            for k in (
                "init_scale",
                "growth_factor",
                "backoff_factor",
                "growth_interval",
                "min_scale",
                "max_scale",
            )
        )
    )
    want_flags, want_state, want_norms, sched_count = [], [], [], 0
    clipped = 0
    for it in range(ITERS):
        if it in bad:
            want_flags.append(False)
            want_norms.append(None)
        else:
            gW, gb = window_grads(W, b, it)
            norm = math.sqrt(float((gW**2).sum() + (gb**2).sum()))
            coef = max_norm / (norm + 1e-6)
            if coef < 1.0:
                gW, gb, clipped = gW * coef, gb * coef, clipped + 1
            for key, val, grad, lr0 in (("W", W, gW, lrs[0]), ("b", b, gb, lrs[1])):
                m, v, t = mom[key]
                t += 1
                m[...] = 0.9 * m + 0.1 * grad
                v[...] = 0.999 * v + 0.001 * grad * grad
                mom[key][2] = t
                val -= (
                    lr0
                    * 0.9**sched_count
                    * (m / (1 - 0.9**t))
                    / (np.sqrt(v / (1 - 0.999**t)) + 1e-8)
                )
            sched_count += 1
            want_flags.append(True)
            want_norms.append(norm)
        sim.update(it in bad)
        want_state.append((sim.scale, sim.tracker))
    if not (sim.clamped_lo and 0 < clipped < want_flags.count(True)):
        raise RuntimeError(
            "grader error: the scenario must reach the minimum scale and clip some steps only"
        )

    # --- the solution, driven by autograd, a real Adam and a decaying schedule
    Wp, bp, up = param(W0), param(b0), param(u0)
    opt = Adam([{"params": [Wp], "lr": lrs[0]}, {"params": [bp, up], "lr": lrs[1]}])
    sched = Decay(opt)
    sc = sol.LossScaler(**cfg)
    for it in range(ITERS):
        for j in range(K):
            xb, yb = tt(X[it, j]), tt(Y[it, j])
            loss = ((xb @ Wp.T + bp - yb) ** 2).mean() / K
            sc.scale(loss).backward()
            if it in bad and j == 1:
                name, value = bad[it]
                poke(Wp if name == "W" else bp, value, 2)
        ok, norm = res(sc.step(opt, max_norm=max_norm, scheduler=sched))
        sc.update()
        opt.zero_grad(set_to_none=True)
        expect(ok is want_flags[it], f"window {it}: stepped is {ok}, expected {want_flags[it]}")
        if ok:
            close(norm, want_norms[it], rtol=1e-8, name=f"window {it}: norm before clipping")
        have = (scale_of(sc), snapshot(sc)["growth_tracker"])
        expect(
            have == want_state[it],
            f"window {it}: (scale, tracker) is {have}, expected {want_state[it]}",
        )
    close(Wp, W, rtol=1e-7, atol=1e-9, name="W after training")
    close(bp, b, rtol=1e-7, atol=1e-9, name="b after training")
    close(up, u, name="the unused parameter")
    steps = want_flags.count(True)
    expect(
        opt.state[Wp]["t"] == steps and opt.state[bp]["t"] == steps,
        "Adam must step exactly on the good windows",
    )
    expect(up not in opt.state, "a parameter without gradients gets no optimiser state")
    expect(sched.count == steps, "the scheduler steps exactly on the good windows")


class Adam(torch.optim.Optimizer):
    """Adam written out: bias-corrected moments, per-parameter step counter, no weight decay."""

    def __init__(self, groups):
        super().__init__(groups, {"lr": 0.0, "betas": (0.9, 0.999), "eps": 1e-8})

    @torch.no_grad()
    def step(self):
        for grp in self.param_groups:
            b1, b2 = grp["betas"]
            for p in grp["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if not st:
                    st["t"], st["m"], st["v"] = 0, torch.zeros_like(p), torch.zeros_like(p)
                st["t"] += 1
                st["m"].mul_(b1).add_(p.grad, alpha=1 - b1)
                st["v"].mul_(b2).addcmul_(p.grad, p.grad, value=1 - b2)
                m_hat = st["m"] / (1 - b1 ** st["t"])
                v_hat = st["v"] / (1 - b2 ** st["t"])
                p.sub_(grp["lr"] * m_hat / (v_hat.sqrt() + grp["eps"]))


class Decay:
    """lr = base * 0.9 ** (number of steps), applied to every group."""

    def __init__(self, optimizer):
        self.opt, self.base, self.count = optimizer, [g["lr"] for g in optimizer.param_groups], 0

    def step(self):
        self.count += 1
        for grp, base in zip(self.opt.param_groups, self.base, strict=True):
            grp["lr"] = base * 0.9**self.count


@check(
    req="R9",
    proves="a mid-growth checkpoint restores scale, tracker, options; bad states refused",
)
def state_dict_round_trip_mid_growth(sol):
    cfg = {
        "init_scale": 16.0,
        "growth_factor": 2.0,
        "backoff_factor": 0.5,
        "growth_interval": 5,
        "min_scale": 1.0,
        "max_scale": 1024.0,
    }
    pattern = [True, False, False, False]
    sim = Sim(16.0, 2.0, 0.5, 5, 1.0, 1024.0)
    for bad in pattern:
        sim.update(bad)
    # Run the original through the same pattern, then checkpoint in the middle of a growth interval.
    w = param(GRADS)
    opt = Stub([[w]])
    sc = sol.LossScaler(**cfg)
    for bad in pattern:
        w.grad = tt(np.array(GRADS) * scale_of(sc))
        if bad:
            poke(w, INF, 0)
        sc.step(opt)
        sc.update()
    sd = sc.state_dict()
    want = {
        "scale": 8.0,
        "growth_tracker": 3,
        "growth_factor": 2.0,
        "backoff_factor": 0.5,
        "growth_interval": 5,
        "min_scale": 1.0,
        "max_scale": 1024.0,
    }
    exact_equal(sd, want, "state_dict")
    sd["scale"] = 12345.0
    expect(
        scale_of(sc) == 8.0 and sc.state_dict()["scale"] == 8.0,
        "state_dict() must return a new dict",
    )
    sd["scale"] = 8.0
    fresh = sol.LossScaler()
    fresh.load_state_dict(sd)
    exact_equal(fresh.state_dict(), want, "restored state")
    # Both carry on: two more good iterations reach the interval and grow, then an overflow halves.
    opt2 = Stub([[param(GRADS)]])
    for target, o in ((sc, opt), (fresh, opt2)):
        p = o.param_groups[0]["params"][0]
        for bad in (False, False, True):
            p.grad = tt(np.array(GRADS) * scale_of(target))
            if bad:
                poke(p, NAN, 1)
            target.step(o)
            target.update()
    sim.update(False)
    sim.update(False)
    sim.update(True)
    for t in (sc, fresh):
        expect(
            scale_of(t) == sim.scale == 8.0 and snapshot(t)["growth_tracker"] == 0,
            "growth after a restore",
        )
    # An int is accepted for a float option and comes back as a float.
    ints = {
        "scale": 8,
        "growth_tracker": 0,
        "growth_factor": 2,
        "backoff_factor": 0.5,
        "growth_interval": 7,
        "min_scale": 1,
        "max_scale": 64,
    }
    fresh.load_state_dict(ints)
    exact_equal(
        fresh.state_dict(),
        {**ints, "scale": 8.0, "growth_factor": 2.0, "min_scale": 1.0, "max_scale": 64.0},
        "ints become floats",
    )
    # Refused states leave everything as it was.
    good = sc.state_dict()
    cases = [
        (TypeError, [1, 2]),
        (TypeError, None),
        (KeyError, {k: v for k, v in good.items() if k != "growth_tracker"}),
        (KeyError, {**good, "extra": 1}),
        (TypeError, {**good, "scale": True}),
        (TypeError, {**good, "growth_tracker": 1.0}),
        (TypeError, {**good, "growth_interval": 5.0}),
        (TypeError, {**good, "backoff_factor": "x"}),
        (ValueError, {**good, "growth_tracker": 5}),
        (ValueError, {**good, "growth_tracker": -1}),
        (ValueError, {**good, "scale": 2048.0}),
        (ValueError, {**good, "scale": 0.5}),
        (ValueError, {**good, "growth_factor": 1.0}),
        (ValueError, {**good, "scale": NAN}),
        (ValueError, {**good, "backoff_factor": 1.0}),
        (ValueError, {**good, "growth_interval": 0}),
    ]
    for exc, bad_state in cases:
        raises(exc, sc.load_state_dict, bad_state)
        exact_equal(sc.state_dict(), good, f"state after refusing {bad_state!r}"[:80])
    # A checkpoint in the middle of an iteration would lose the overflow flags: refused.
    w.grad = tt(np.array(GRADS) * scale_of(sc))
    sc.unscale_(opt)
    raises(RuntimeError, sc.state_dict)
    raises(RuntimeError, sc.load_state_dict, good)
    sc.step(opt)
    sc.update()
    exact_equal(sc.state_dict()["growth_tracker"], 1, "state_dict works again after update()")


@check(
    req="R5",
    proves="None gradients are ignored; an iteration without gradients is a good one",
)
def none_gradients_are_ignored(sol):
    a, b, c = param([1.0, 2.0]), param([3.0]), param([4.0, 5.0, 6.0])
    opt = Stub([[a, b], [c]])
    sc = sol.LossScaler(init_scale=8.0, growth_interval=2)
    sc.unscale_(opt)
    expect(
        a.grad is None and b.grad is None and c.grad is None,
        "unscale_ must leave None gradients alone",
    )
    ok, norm = res(sc.step(opt, max_norm=1.0))
    expect(
        ok is True and norm == 0.0 and opt.calls == 1,
        "no gradients at all: the step runs with norm 0.0",
    )
    sc.update()
    expect(
        snapshot(sc)["growth_tracker"] == 1 and scale_of(sc) == 8.0,
        "an iteration without gradients is a good one",
    )
    ok, norm = res(sc.step(opt))
    expect(ok and norm is None and opt.calls == 2, "step without unscale_ and without gradients")
    sc.update()
    expect(scale_of(sc) == 16.0, "two good iterations grow the scale")
    # Only the middle of three groups has a gradient, and it overflows.
    c.grad = tt(np.array([1.0, INF, 2.0]) * 16.0)
    ok, _ = res(sc.step(opt))
    expect(ok is False and opt.calls == 2, "an overflow in the only gradient skips the optimiser")
    sc.update()
    expect(scale_of(sc) == 8.0, "and backs the scale off")
    c.grad = tt(np.array([1.0, 0.5, 2.0]) * 8.0)
    ok, norm = res(sc.step(opt, max_norm=100.0))
    close(norm, math.sqrt(1 + 0.25 + 4), rtol=1e-12, name="norm of the only gradient")
    close(opt.seen[2][2], np.array([1.0, 0.5, 2.0]), rtol=1e-14, name="gradient seen, unclipped")
    expect(opt.seen[2][0] is None and opt.seen[2][1] is None, "None gradients are still None")


@check(
    req="R10",
    proves="validation: types before values, argument errors before state errors, atomic",
)
def argument_validation(sol):
    L = sol.LossScaler
    for kw in (
        {"init_scale": "1"},
        {"init_scale": True},
        {"init_scale": None},
        {"init_scale": [1.0]},
        {"growth_factor": True},
        {"backoff_factor": "a"},
        {"growth_interval": 2.0},
        {"growth_interval": True},
        {"growth_interval": "2"},
        {"min_scale": None},
        {"max_scale": True},
        {"init_scale": -1.0, "growth_interval": 2.0},
    ):
        raises(TypeError, L, **kw)
    for kw in (
        {"init_scale": 0.0},
        {"init_scale": -1.0},
        {"init_scale": NAN},
        {"init_scale": INF},
        {"growth_factor": 1.0},
        {"growth_factor": 0.5},
        {"growth_factor": NAN},
        {"growth_factor": INF},
        {"backoff_factor": 0.0},
        {"backoff_factor": 1.0},
        {"backoff_factor": 1.5},
        {"backoff_factor": NAN},
        {"growth_interval": 0},
        {"growth_interval": -3},
        {"min_scale": 0.0},
        {"min_scale": -1.0},
        {"init_scale": 0.5},
        {"init_scale": 2.0**25},
        {"min_scale": 4.0, "init_scale": 8.0, "max_scale": 2.0},
        {"max_scale": INF},
    ):
        raises(ValueError, L, **kw)
    sc = L(
        init_scale=8,
        growth_factor=2,
        backoff_factor=0.5,
        growth_interval=3,
        min_scale=1,
        max_scale=64,
    )
    expect(scale_of(sc) == 8.0, "ints are accepted for the float options")
    # Optimisers and arguments of unscale_ and step.
    w = param([1.0, 2.0])
    w.grad = tt([8.0, 16.0])
    for bad_opt in (
        object(),
        type("O", (), {"param_groups": {"params": [w]}, "step": lambda self: None})(),
    ):
        raises(TypeError, sc.unscale_, bad_opt)
        raises(TypeError, sc.step, bad_opt)
    opt = Stub([[w]])
    for max_norm, exc in (
        ("1", TypeError),
        (True, TypeError),
        (0.0, ValueError),
        (-1.0, ValueError),
        (NAN, ValueError),
        (INF, ValueError),
    ):
        raises(exc, sc.step, opt, max_norm=max_norm)
    raises(TypeError, sc.step, opt, scheduler=object())
    bad_sched = type("S", (), {"step": 3})()
    raises(TypeError, sc.step, opt, scheduler=bad_sched)
    close(w.grad, [8.0, 16.0], name="refused calls must not touch the gradients")
    expect(opt.calls == 0, "refused calls must not reach the optimiser")
    raises(RuntimeError, sc.update)  # nothing was recorded by any refused call
    # Argument errors come before state errors.
    ok, _ = res(sc.step(opt))
    expect(ok, "a valid call steps")
    raises(ValueError, sc.step, opt, max_norm=-1.0)
    raises(TypeError, sc.step, opt, scheduler=object())
    raises(RuntimeError, sc.step, opt)
    sc.update()
    expect(snapshot(sc)["growth_tracker"] == 1, "the refused calls left the tracker alone")
