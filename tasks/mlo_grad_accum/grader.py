"""Ground truth: the whole step written as ONE padded batch in float64, with the loss spelled out
by log_softmax and gather (not F.cross_entropy) and plain autograd.

The toy model has causal mixing over time only (a running mean), so rows are independent and
right padding cannot change any earlier position. That makes "all micro-batches concatenated and
padded" exactly equal to the micro-batches taken one by one. Nothing here reads the reference.
"""

import math
import weakref

import torch
import torch.nn as nn

from gauntlet import Check, checker, expect, raises, rng

CHECKS: list[Check] = []
check = checker(CHECKS)

V, D = 11, 6


class Toy(nn.Module):
    """Embedding, tanh mixing, a causal running mean, a head, plus the two awkward parameters."""

    def __init__(self, dtype=torch.float64):
        super().__init__()
        self.emb = nn.Embedding(V, D)
        self.mix = nn.Linear(D, D)
        self.head = nn.Linear(D, V)
        self.frozen = nn.Parameter(torch.zeros(D), requires_grad=False)  # never trained
        self.spare = nn.Parameter(torch.zeros(3))  # trainable but never used by forward
        r = rng(7)
        with torch.no_grad():
            for p in self.parameters():
                p.copy_(torch.from_numpy(r.normal(0.0, 0.7, tuple(p.shape))))
        self.to(dtype)
        self.modes: list[bool] = []
        self.seen: list[torch.Tensor] = []  # the inputs of every forward call, in call order

    def forward(self, x):
        self.modes.append(self.training)
        self.seen.append(x)
        h = torch.tanh(self.mix(self.emb(x) + self.frozen))
        steps = torch.arange(1, x.shape[1] + 1, dtype=h.dtype).view(1, -1, 1)
        h = h + h.cumsum(dim=1) / steps  # causal: position t sees positions <= t of its own row
        return self.head(h)


class Momentum:
    """Heavy-ball SGD over the trainable parameters. Remembers what each step() call saw."""

    def __init__(self, model, lr=0.05, mu=0.9):
        self.params = [p for p in model.parameters() if p.requires_grad]
        self.vel = [torch.zeros_like(p) for p in self.params]
        self.lr, self.mu = lr, mu
        self.calls = 0
        self.seen: list = []

    def zero_grad(self, set_to_none=True):
        for p in self.params:
            if set_to_none or p.grad is None:
                p.grad = None
            else:
                p.grad.zero_()

    @torch.no_grad()
    def step(self):
        self.calls += 1
        self.seen = [None if p.grad is None else p.grad.detach().clone() for p in self.params]
        for p, v in zip(self.params, self.vel, strict=True):
            if p.grad is not None:
                v.mul_(self.mu).add_(p.grad)
                p.sub_(self.lr * v)


def make_pair(dtype=torch.float64):
    """A model under test and a float64 twin with identical starting values."""
    model = Toy(dtype)
    twin = Toy(torch.float64)
    twin.load_state_dict({k: v.double() for k, v in model.state_dict().items()})
    return model, twin


def make_batches(r, shapes, ignore_frac=0.0, ignore_index=-100):
    out = []
    for b, t in shapes:
        x = torch.from_numpy(r.integers(0, V, (b, t)))
        y = torch.from_numpy(r.integers(0, V, (b, t)))
        if ignore_frac:
            y = y.masked_fill(torch.from_numpy(r.random((b, t)) < ignore_frac), ignore_index)
        out.append((x, y))
    return out


def truth_step(model, batches, ignore_index, l2, max_norm):
    """Leaves the clipped gradient on `model`; returns (loss, pre-clip norm)."""
    t_max = max([x.shape[1] for x, _ in batches] + [1])
    xs, ys = [], []
    for x, y in batches:
        pad = t_max - x.shape[1]
        xs.append(torch.nn.functional.pad(x, (0, pad), value=0))
        ys.append(torch.nn.functional.pad(y, (0, pad), value=ignore_index))
    big_x, big_y = torch.cat(xs), torch.cat(ys)
    for p in model.parameters():
        p.grad = None
    logp = torch.log_softmax(model(big_x), dim=-1)
    keep = big_y != ignore_index
    n = int(keep.sum())
    # Labels at ignored positions may be out of range, so clamp only for indexing: they are masked.
    picked = logp.gather(-1, big_y.clamp(0, V - 1).unsqueeze(-1)).squeeze(-1)
    ce = -(picked * keep).sum()
    mean_ce = ce / n if n else ce * 0.0
    reg = l2 * sum((p * p).sum() for p in model.parameters() if p.requires_grad)
    (mean_ce + reg).backward()
    loss = float(mean_ce.detach()) + float(reg.detach())
    grads = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
    norm = math.sqrt(sum(float((g * g).sum()) for g in grads))
    if max_norm is not None:
        coef = max_norm / (norm + 1e-6)
        if coef < 1.0:
            for g in grads:
                g.mul_(coef)
    return loss, norm


def tol_of(dtype):
    return 1e-10 if dtype == torch.float64 else 1e-5


def same(got, want, tol, what):
    expect(
        type(got) is float and math.isfinite(got),
        f"{what}: expected a finite Python float, got {got!r}",
    )
    expect(abs(got - want) <= tol * max(1.0, abs(want)), f"{what}: got {got!r}, expected {want!r}")


def same_tensor(got, want, tol, what):
    got = torch.zeros_like(want) if got is None else got.detach().double()
    expect(bool(torch.isfinite(got).all()), f"{what}: not finite")
    err = float((got - want).abs().max()) if want.numel() else 0.0
    scale = max(1.0, float(want.abs().max())) if want.numel() else 1.0
    expect(err <= tol * scale, f"{what}: max abs error {err:.3e}")


def run_steps(
    sol,
    steps,
    *,
    dtype=torch.float64,
    ignore_index=-100,
    l2=0.0,
    max_norm=None,
    gen=False,
    stale=False,
    label="",
):
    """Run the solution and the truth side by side for every entry of `steps` (a batch list)."""
    model, twin = make_pair(dtype)
    opt, twin_opt = Momentum(model), Momentum(twin)
    tol = tol_of(dtype)
    for i, batches in enumerate(steps):
        if stale:
            for p in model.parameters():
                if p.requires_grad:
                    p.grad = torch.full_like(p, 123.0)
        feed = (b for b in batches) if gen else list(batches)
        out = sol.train_step(model, feed, opt, max_norm, ignore_index=ignore_index, l2=l2)
        expect(
            type(out) is tuple and len(out) == 2, f"{label} step {i}: expected a (loss, norm) tuple"
        )
        loss, norm = out
        want_loss, want_norm = truth_step(twin, batches, ignore_index, l2, max_norm)
        same(loss, want_loss, tol, f"{label} step {i} loss")
        same(norm, want_norm, tol, f"{label} step {i} grad_norm")
        for (name, p), q in zip(model.named_parameters(), twin.parameters(), strict=True):
            if p.requires_grad:
                same_tensor(
                    p.grad,
                    q.grad if q.grad is not None else torch.zeros_like(q),
                    tol,
                    f"{label} step {i} grad of {name}",
                )
        twin_opt.step()
        for (name, p), q in zip(model.named_parameters(), twin.parameters(), strict=True):
            same_tensor(p, q.detach(), tol, f"{label} step {i} weights {name}")
        expect(
            opt.calls == i + 1,
            f"{label} step {i}: optimizer.step called {opt.calls} times in total",
        )
    return model, opt


def data(seed, shapes, **kw):
    return make_batches(rng(seed), shapes, **kw)


EQUAL = [(6, 5)] * 4
UNEVEN = [(7, 4), (1, 9), (3, 2), (5, 6), (2, 1)]


@check(
    req="R1",
    proves="equal micro-batches reproduce the full-batch step: loss, norm, gradient, weights",
    obvious=True,
)
def equal_micro_batches(sol):
    run_steps(sol, [data(1, EQUAL), data(2, EQUAL)], label="equal")


@check(req="R1", proves="uneven micro-batches are weighted by tokens, not by micro-batch or row")
def uneven_micro_batches(sol):
    run_steps(sol, [data(3, UNEVEN), data(4, UNEVEN[::-1])], label="uneven")


@check(req="R2", proves="ignore_index is honoured for -100, -1 and for a valid label value")
def ignore_index_semantics(sol):
    for seed, ign in ((5, -100), (6, -1), (7, 3)):
        batches = data(seed, UNEVEN, ignore_frac=0.35, ignore_index=ign)
        run_steps(sol, [batches], ignore_index=ign, label=f"ignore_index={ign}")
    # A label equal to ignore_index that is also a legal class must really be dropped.
    batches = data(40, [(4, 6), (3, 5)])
    run_steps(sol, [batches], ignore_index=3, label="legal label ignored")


@check(req="R2", proves="empty and all-ignored micro-batches contribute exactly nothing and no NaN")
def empty_and_all_ignored(sol):
    r = rng(6)
    real = make_batches(r, [(5, 4), (3, 7)], ignore_frac=0.2)
    empty = make_batches(r, [(0, 4), (0, 1)])
    dead = make_batches(r, [(4, 3), (1, 6)], ignore_frac=1.0)
    one = make_batches(r, [(1, 1)])
    mixed = [empty[0], real[0], dead[0], one[0], empty[1], real[1], dead[1]]
    run_steps(sol, [mixed, mixed[::-1]], label="empty+dead")


@check(
    req="R4",
    proves="a step with no labelled token is still taken: loss, gradient and norm are defined",
)
def nothing_to_learn(sol):
    r = rng(8)
    nothing = make_batches(r, [(0, 3), (4, 5), (2, 2)], ignore_frac=1.0)
    for l2 in (0.0, 0.25):
        model, opt = run_steps(sol, [nothing], l2=l2, label=f"N=0 l2={l2}")
        expect(opt.calls == 1, "the optimizer step must still be taken once when N == 0")
        for name, p in model.named_parameters():
            expect(p.grad is None or bool(torch.isfinite(p.grad).all()), f"{name}: non-finite grad")
    model = make_pair()[0]
    batches = make_batches(rng(9), [(3, 3)], ignore_frac=1.0)
    loss, norm = sol.train_step(model, batches, Momentum(model), None, l2=0.0)
    same(loss, 0.0, 1e-12, "loss when N == 0 and l2 == 0")
    same(norm, 0.0, 1e-12, "norm when N == 0 and l2 == 0")


@check(
    req="R3",
    proves="the l2 term is added once, unscaled, to every trainable parameter and no other",
)
def regulariser_once(sol):
    run_steps(sol, [data(10, UNEVEN, ignore_frac=0.1), data(11, UNEVEN)], l2=0.05, label="l2")
    for l2 in (0.0, 0.2):
        model, twin = make_pair()
        sol.train_step(model, data(12, UNEVEN), Momentum(model), None, l2=l2)
        expect(model.frozen.grad is None, "a parameter with requires_grad False must get no grad")
        if l2 == 0.0:
            expect(model.spare.grad is None, "an unused parameter must keep grad None when l2 == 0")
        else:
            same_tensor(
                model.spare.grad, 2 * l2 * twin.spare.detach(), 1e-10, "spare grad is 2*l2*p"
            )


@check(
    req="R5",
    proves="one global clip, coefficient max_norm / (norm + 1e-6), pre-clip norm, no scale-up",
)
def clips_the_global_gradient(sol):
    steps = [data(13, UNEVEN), data(14, UNEVEN)]
    run_steps(sol, steps, max_norm=0.3, label="clip below the norm")
    run_steps(sol, steps, max_norm=1e3, label="clip far above the norm")
    run_steps(sol, steps, max_norm=0.6, l2=0.1, label="clip with l2")
    batches = data(15, UNEVEN)
    _, norm = truth_step(make_pair()[1], batches, -100, 0.0, None)
    # +0.5e-6: without the epsilon this looks unclipped, with it the coefficient is just below 1.
    # +2e-6 and +1e-3: the coefficient is above 1, so the gradient must stay untouched.
    for extra in (0.5e-6, 2e-6, 1e-3):
        run_steps(sol, [batches], max_norm=norm + extra, label=f"max_norm=norm+{extra:g}")


@check(
    req="R6,R7",
    proves="stale grads are dropped; the optimizer steps once on the final grad left in .grad",
)
def gradient_state_contract(sol):
    run_steps(sol, [data(16, UNEVEN)], stale=True, label="garbage grads")
    run_steps(sol, [data(17, UNEVEN), data(18, UNEVEN), data(19, UNEVEN)], label="three steps")
    model, twin = make_pair()
    opt = Momentum(model)
    batches = data(20, UNEVEN, ignore_frac=0.2)
    sol.train_step(model, batches, opt, 0.2, l2=0.01)
    expect(opt.calls == 1, f"optimizer.step called {opt.calls} times")
    truth_step(twin, batches, -100, 0.01, 0.2)
    for (name, p), seen in zip(
        [(n, p) for n, p in model.named_parameters() if p.requires_grad], opt.seen, strict=True
    ):
        expect(
            (p.grad is None) == (seen is None)
            and (seen is None or bool(torch.equal(p.grad, seen))),
            f"{name}: .grad after the call is not what optimizer.step consumed",
        )
    for (name, q), seen in zip(
        [(n, p) for n, p in twin.named_parameters() if p.requires_grad], opt.seen, strict=True
    ):
        same_tensor(
            seen, q.grad if q.grad is not None else torch.zeros_like(q), 1e-10, f"seen {name}"
        )


@check(req="R5,R6", proves="stale gradients are dropped on parameters the optimizer does not own")
def optimizer_owns_a_subset(sol):
    model, twin = make_pair()
    opt = Momentum(model)
    outside = [model.head.bias, model.spare, model.frozen]
    opt.params = [p for p in opt.params if not any(p is q for q in outside)]
    opt.vel = [torch.zeros_like(p) for p in opt.params]
    for p in model.parameters():
        p.grad = torch.full_like(p, 3.0)  # left over from an earlier call
    batches = data(21, UNEVEN, ignore_frac=0.2)
    loss, norm = sol.train_step(model, batches, opt, 0.2)
    want_loss, want_norm = truth_step(twin, batches, -100, 0.0, 0.2)
    same(loss, want_loss, 1e-10, "loss, optimizer over a subset")
    same(norm, want_norm, 1e-10, "grad_norm covers the whole model, optimizer over a subset")
    expect(model.frozen.grad is None, "a stale .grad of a frozen parameter survived")
    expect(model.spare.grad is None, "a stale .grad of an unused parameter survived")
    same_tensor(model.head.bias.grad, twin.head.bias.grad, 1e-10, "gradient outside the optimizer")


class _Box:
    """Wraps a saved tensor so that its lifetime can be tracked through a weak finalizer."""

    __slots__ = ("__weakref__", "t")

    def __init__(self, t):
        self.t = t


def peak_saved_bytes(sol, k):
    live = [0, 0]  # current and peak bytes of tensors saved for backward

    def release(n):
        live[0] -= n

    def pack(t):
        n = t.numel() * t.element_size()
        live[0] += n
        live[1] = max(live[1], live[0])
        box = _Box(t)
        weakref.finalize(box, release, n)
        return box

    model = Toy(torch.float64)
    batches = data(21, [(24, 10)] * k)
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda box: box.t):
        sol.train_step(model, batches, Momentum(model), 1.0, l2=0.01)
    return live[1]


@check(req="R8", proves="only one micro-batch graph is alive at a time", timeout_s=20.0)
def one_graph_alive_at_a_time(sol):
    one, eight = peak_saved_bytes(sol, 1), peak_saved_bytes(sol, 8)
    expect(one > 0, "no tensors were saved for backward: did the step run a forward pass?")
    expect(
        eight <= 1.5 * one,
        f"peak saved-for-backward bytes grew from {one} (1 batch) to {eight} (8 batches)",
    )


@check(req="R8", proves="a one-shot generator is consumed exactly once, in order")
def generator_consumed_once(sol):
    shapes = [(4, 5), (0, 5), (3, 3), (6, 2)]
    batches = data(22, shapes, ignore_frac=0.2)
    yielded = []

    def gen():
        for b in batches:
            yielded.append(b)
            yield b

    model, twin = make_pair()
    g = gen()
    loss, _ = sol.train_step(model, g, Momentum(model), None, l2=0.0)
    expect(len(yielded) == len(batches), "the generator must be consumed completely")
    expect(next(g, None) is None, "the generator must not be left with items")
    want, _ = truth_step(twin, batches, -100, 0.0, None)
    same(loss, want, 1e-10, "loss from a one-shot generator")
    # In order: the micro-batches have distinct shapes, so each forward call says which one it
    # was. The sum is order-blind to about 1e-16, so only the recorded calls can show a reversal.
    # A batch with nothing labelled may be skipped, so only the labelled ones must appear.
    index = {tuple(x.shape): i for i, (x, _) in enumerate(batches)}
    order = [index[tuple(x.shape)] for x in model.seen]
    expect(order == sorted(order), f"micro-batches were processed out of order: {order}")
    labelled = {i for i, (_, y) in enumerate(batches) if bool((y != -100).any())}
    expect(labelled <= set(order), f"labelled micro-batches {labelled} but forward saw {order}")
    run_steps(sol, [data(23, UNEVEN, ignore_frac=0.1)], gen=True, label="generator")


@check(req="R9", proves="the model is put in training mode and left there")
def training_mode(sol):
    model = Toy(torch.float64)
    model.eval()
    sol.train_step(model, data(24, [(3, 4), (2, 5)]), Momentum(model), None)
    expect(len(model.modes) > 0, "the model was never called")
    expect(all(model.modes), "forward ran while the model was in eval mode")
    expect(model.training is True, "the model must be left in training mode")


@check(req="R10", proves="float32 models stay float32, return Python floats and match to 1e-5")
def float32_model(sol):
    model = run_steps(
        sol,
        [data(25, UNEVEN, ignore_frac=0.15), data(26, UNEVEN)],
        dtype=torch.float32,
        l2=0.01,
        max_norm=0.5,
        label="float32",
    )[0]
    for name, p in model.named_parameters():
        expect(p.dtype == torch.float32, f"{name} changed dtype")
        expect(p.grad is None or p.grad.dtype == torch.float32, f"{name}.grad changed dtype")


@check(
    req="R1", proves="four steps with every feature on stay equal to the full-batch run to 1e-10"
)
def full_trajectory(sol):
    r = rng(27)
    steps = []
    for k in range(4):
        real = make_batches(r, [(5, 4 + k), (2, 3), (4, 6)], ignore_frac=0.25)
        junk = make_batches(r, [(0, 4), (3, 3)], ignore_frac=1.0)
        steps.append([real[0], junk[0], real[1], junk[1], real[2]])
    run_steps(sol, steps, l2=0.02, max_norm=0.4, gen=True, label="trajectory")


@check(req="R11", proves="invalid max_norm or l2 raises ValueError before anything is touched")
def invalid_arguments(sol):
    nan = float("nan")
    for kw in (
        {"max_norm": 0.0},
        {"max_norm": -1.0},
        {"max_norm": nan},
        {"l2": -0.1},
        {"l2": nan},
    ):
        model = Toy(torch.float64)
        model.eval()  # entering train mode counts as doing something before the check
        opt = Momentum(model)
        for p in model.parameters():
            if p.requires_grad:
                p.grad = torch.full_like(p, 5.0)
        args = {"max_norm": None, "l2": 0.0, **kw}
        raises(
            ValueError,
            sol.train_step,
            model,
            data(28, [(3, 3)]),
            opt,
            args["max_norm"],
            l2=args["l2"],
        )
        expect(opt.calls == 0 and not model.modes, f"{kw}: the optimizer or the model was used")
        expect(model.training is False, f"{kw}: the model mode was changed before validation")
        expect(
            all(bool((p.grad == 5.0).all()) for p in model.parameters() if p.requires_grad),
            f"{kw}: gradients were touched",
        )
