"""Ground truth: the specified weight written out in float64, and the layer compared with itself.

Two kinds of evidence are used and never mixed up. Accuracy is judged against float64 arithmetic
done here, from the exact values stored in the layer (so the A and B of a bfloat16 layer are the
bfloat16 numbers, not the float64 ones they were drawn as). Exactness is judged bit for bit and
needs no oracle: the weight of a merged set must equal the weight a fresh layer with the same data
gets when it merges that set in one call, and with nothing merged it must equal the original weight.
That is how history independence is tested without fixing a summation order.
"""

import numpy as np
import torch
import torch.nn.functional as F

from gauntlet import Check, checker, close, exact_equal, expect, is_tensor, raises, rng

CHECKS: list[Check] = []
check = checker(CHECKS)

IN, OUT = 12, 10
# scalings 2.0, 1.5, 0.75: alpha, 1/r, alpha/sqrt(r) and alpha // r all differ from alpha / r
# Creation order is not alphabetical, so a sorted `merged` is wrong.
ADAPTERS = (("b", 4, 8.0), ("a", 2, 3.0), ("c", 6, 4.5))
INT_OF = {torch.float32: torch.int32, torch.float64: torch.int64, torch.bfloat16: torch.int16}
F32, F64, BF16 = torch.float32, torch.float64, torch.bfloat16


# ----------------------------------------------------------------------------- ground truth


def tt(a, dtype):
    """numpy float64 to a torch tensor of `dtype` (the rounding to `dtype` happens here, once)."""
    return torch.from_numpy(np.ascontiguousarray(a, dtype=np.float64)).to(dtype)


def bits(t):
    """The bit pattern of a floating tensor as an integer array (so -0.0 and 0.0 differ)."""
    t = t.detach().contiguous()
    return t.view(INT_OF[t.dtype]).numpy().copy()


def bf16_ok(w, v, mag):
    """Is the bfloat16 tensor w the exact value v rounded to the nearest bfloat16?

    Two allowances, both far below the errors the checks are after. 1e-3 of a unit in the last
    place covers entries so near a tie that float32 accumulation may round the other way. And
    `mag`, the sum of the absolute values of the terms of v, scaled by 1e-6, covers the rounding
    error of the float32 sum itself, which matters when terms cancel and v is tiny. Losing an
    update costs at least half a unit on many entries, thousands of times more than either."""
    ulp = torch.exp2(torch.floor(torch.log2(v.abs())) - 7)  # bfloat16 has 8 significant bits
    return (w.double() - v).abs() <= (0.5 + 1e-3) * ulp + 1e-6 * mag


class Case:
    """A LoRALinear and the numbers it was built from, kept so that a twin can be rebuilt."""

    def __init__(
        self, sol, seed, dtype=F32, adapters=ADAPTERS, dropout=0.0, bias=True, w=None, ab_scale=0.5
    ):
        self.sol, self.dtype, self.dropout, self.bias = sol, dtype, dropout, bias
        self.g, self.ab_scale = rng(seed), ab_scale
        g = self.g
        self.w0 = tt(g.normal(0.0, 1.0, (OUT, IN)) if w is None else w, dtype)
        self.b0 = tt(g.normal(0.0, 1.0, OUT), dtype) if bias else None
        self.specs = []  # (name, r, alpha, A, B), A and B already rounded to dtype
        self.layer = self._new_layer()
        for name, r, alpha in adapters:
            self.add(name, r, alpha)

    def _new_layer(self):
        base = torch.nn.Linear(IN, OUT, bias=self.bias, dtype=self.dtype)
        with torch.no_grad():
            base.weight.copy_(self.w0)
            if self.bias:
                base.bias.copy_(self.b0)
        return self.sol.LoRALinear(base, dropout=self.dropout)

    @staticmethod
    def _set(layer, name, a, b):
        with torch.no_grad():
            layer.lora_A[name].copy_(a)
            layer.lora_B[name].copy_(b)

    def add(self, name, r, alpha):
        g = self.g
        a = tt(g.normal(0.0, self.ab_scale, (r, IN)), self.dtype)
        b = tt(g.normal(0.0, self.ab_scale, (OUT, r)), self.dtype)
        self.layer.add_adapter(name, r, alpha)
        self._set(self.layer, name, a, b)
        self.specs.append((name, r, alpha, a, b))

    def twin(self):
        """A new layer with the same weight and adapters, nothing merged."""
        layer = self._new_layer()
        for name, r, alpha, a, b in self.specs:
            layer.add_adapter(name, r, alpha)
            self._set(layer, name, a, b)
        return layer

    def set_weight(self, w):
        """The caller changes the unmerged weight in place."""
        with torch.no_grad():
            self.layer.base.weight.copy_(w)
        self.w0 = w.detach().clone()

    @property
    def names(self):
        return [s[0] for s in self.specs]

    def adapters64(self):
        return [(n, a.double(), b.double(), alpha / r) for n, r, alpha, a, b in self.specs]

    def weight64(self, merged):
        w = self.w0.double().clone()
        for n, a, b, s in self.adapters64():
            if n in merged:
                w = w + s * (b @ a)
        return w

    def mag64(self, merged):
        """Sum of the absolute values of the terms of weight64(merged), entry by entry."""
        m = self.w0.double().abs()
        for n, a, b, s in self.adapters64():
            if n in merged:
                m = m + s * (b.abs() @ a.abs())
        return m

    def bias64(self):
        return self.b0.double() if self.bias else None

    def full64(self, x):
        """The output of the whole model, whatever is merged: x W0^T + b + sum scaling x A^T B^T."""
        xd = x.double()
        y = F.linear(xd, self.w0.double(), self.bias64())
        for _, a, b, s in self.adapters64():
            y = y + s * F.linear(F.linear(xd, a), b)
        return y


def snap(layer):
    return bits(layer.base.weight), tuple(layer.merged)


def same_snap(layer, before, msg):
    exact_equal(bits(layer.base.weight), before[0], f"{msg}: weight bits changed")
    exact_equal(tuple(layer.merged), before[1], f"{msg}: merged set changed")


def verify(c, merged, tol):
    """The weight of `merged` is a function of the set: equal bits to a fresh one-call merge."""
    layer, order = c.layer, c.names
    exact_equal(layer.merged, tuple(n for n in order if n in merged), "merged")
    twin = c.twin()
    if merged:
        twin.merge([n for n in reversed(order) if n in merged])  # another order, one call
    exact_equal(
        bits(layer.base.weight),
        bits(twin.base.weight),
        f"weight with {sorted(merged)} merged is not the weight of a fresh merge of that set",
    )
    w, truth = layer.base.weight.detach(), c.weight64(merged)
    if c.dtype == BF16:
        expect(
            bool(bf16_ok(w, truth, c.mag64(merged)).all()),
            f"bfloat16 weight with {sorted(merged)} merged",
        )
    else:
        close(w, truth, rtol=1e-5, atol=tol, name=f"weight with {sorted(merged)} merged")


def replay(c, ops, tol):
    merged = set()
    for kind, arg in ops:
        names = {arg} if isinstance(arg, str) else set(arg)
        getattr(c.layer, kind)(arg)
        merged = merged | names if kind == "merge" else merged - names
        verify(c, merged, tol)


def random_ops(g, names, steps):
    merged, ops = set(), []
    for _ in range(steps):
        free = [n for n in names if n not in merged]
        if merged and (not free or g.random() < 0.5):
            pool, kind = sorted(merged), "unmerge"
        else:
            pool, kind = free, "merge"
        k = int(g.integers(1, len(pool) + 1))
        pick = [str(n) for n in g.permutation(pool)[:k]]
        ops.append((kind, tuple(pick) if g.random() < 0.5 else pick))
        merged = merged | set(pick) if kind == "merge" else merged - set(pick)
    return ops


SCRIPT = [  # includes unmerging in the order of merging, which a stack of snapshots cannot do
    ("merge", "a"),
    ("merge", "b"),
    ("unmerge", "a"),
    ("merge", ("c", "a")),
    ("unmerge", ["b"]),
    ("unmerge", "c"),
    ("merge", "b"),
    ("unmerge", ("a", "b")),
]


# ----------------------------------------------------------------------------- checks


@check(
    req="R1",
    proves="a new adapter is an exact no-op, the base is wrapped and frozen, only A and B train",
    obvious=True,
)
def construction_and_zero_init(sol):
    for dtype, bias in ((F32, True), (F64, False)):
        g = rng(11)
        base = torch.nn.Linear(IN, OUT, bias=bias, dtype=dtype)
        layer = sol.LoRALinear(base, dropout=0.5)
        expect(layer.base is base, "the layer must wrap the given module, not copy it")
        expect(base.weight.requires_grad is False, "base.weight must be frozen")
        if bias:
            expect(base.bias.requires_grad is False, "base.bias must be frozen")
        expect(isinstance(layer.lora_A, torch.nn.ParameterDict), "lora_A must be a ParameterDict")
        expect(isinstance(layer.lora_B, torch.nn.ParameterDict), "lora_B must be a ParameterDict")
        for name, r, alpha in ADAPTERS:
            layer.add_adapter(name, r, alpha)
        expect(layer.merged == (), "nothing is merged at the start")
        trainable = set()
        for name, r, _ in ADAPTERS:
            a, b = layer.lora_A[name], layer.lora_B[name]
            expect(type(a) is torch.nn.Parameter and type(b) is torch.nn.Parameter, "Parameters")
            is_tensor(a, (r, IN), dtype, "A")
            is_tensor(b, (OUT, r), dtype, "B")
            expect(a.requires_grad is True and b.requires_grad is True, "A and B must train")
            expect(int(torch.count_nonzero(b)) == 0, "B must start at exactly zero")
            expect(bool(torch.isfinite(a).all()), "A must be finite")
            expect(int(torch.count_nonzero(a)) > 0, "A must not start at zero")
            trainable |= {id(a), id(b)}
        expect(
            {id(p) for p in layer.parameters() if p.requires_grad} == trainable,
            "the trainable parameters must be exactly the A and B of the adapters",
        )
        x = tt(g.normal(size=(5, IN)), dtype)
        want = F.linear(x, base.weight, base.bias)
        layer.train()
        expect(bool(torch.equal(layer(x), want)), "training mode with B = 0 must equal the base")
        layer.eval()
        expect(bool(torch.equal(layer(x), want)), "evaluation mode with B = 0 must equal the base")


@check(
    req="R2",
    proves="scaling is alpha / r, the adapters add up, any leading shape, with and without bias",
    obvious=True,
)
def unmerged_forward_matches_float64(sol):
    cases = [
        (F32, True, ADAPTERS, 2e-5, 2e-5),
        (F64, False, ADAPTERS, 1e-12, 1e-12),
        (
            F64,
            True,
            (("z", 5, 2.5), ("y", 3, 7)),
            1e-12,
            1e-12,
        ),  # 2.5 / 5 and 7 / 3 are not integers
    ]
    for i, (dtype, bias, adapters, rtol, atol) in enumerate(cases):
        c = Case(sol, 20 + i, dtype, adapters, bias=bias)
        g = rng(30 + i)
        for shape in ((5, IN), (2, 3, IN), (IN,)):
            x = tt(g.normal(size=shape), dtype)
            for train in (True, False):  # dropout is 0, so both modes are the same function
                c.layer.train(train)
                y = c.layer(x)
                is_tensor(y, (*shape[:-1], OUT), dtype, "output")
                close(y, c.full64(x), rtol=rtol, atol=atol, name=f"{dtype} {shape} train={train}")


def autograd_truth(c, x, gy):
    """Float64 autograd of the full model on leaf copies of the layer's own numbers."""
    xs = x.detach().double().clone().requires_grad_()
    leaves = {
        n: (a.clone().requires_grad_(), b.clone().requires_grad_()) for n, a, b, _ in c.adapters64()
    }
    y = F.linear(xs, c.w0.double(), c.bias64())
    for n, _, _, s in c.adapters64():
        a, b = leaves[n]
        y = y + s * F.linear(F.linear(xs, a), b)
    (y * gy).sum().backward()
    return xs.grad, leaves


@check(
    req="R2",
    proves="gradients reach A and B of unmerged adapters only: not the base, not merged adapters",
)
def gradients_reach_adapters_only(sol):
    g = rng(40)
    x = tt(g.normal(size=(4, IN)), F64).requires_grad_()
    gy = tt(g.normal(size=(4, OUT)), F64)

    # a fresh layer: B is zero, so A has an exactly zero gradient and B a non-zero one
    base = torch.nn.Linear(IN, OUT, dtype=F64)
    layer = sol.LoRALinear(base)
    layer.add_adapter("a", 3, 6.0)
    (layer(x) * gy).sum().backward()
    expect(base.weight.grad is None and base.bias.grad is None, "the base got a gradient")
    a, b = layer.lora_A["a"], layer.lora_B["a"]
    expect(a.grad is not None and int(torch.count_nonzero(a.grad)) == 0, "A grad is 0 at B = 0")
    expect(b.grad is not None and int(torch.count_nonzero(b.grad)) > 0, "B must get a gradient")
    s = 6.0 / 3
    close(
        b.grad, s * gy.T @ F.linear(x.detach(), a.detach()), rtol=1e-10, atol=1e-10, name="B grad"
    )

    # random A and B, all unmerged, then with 'b' merged
    for merged in ((), ("b",)):
        c = Case(sol, 41, F64)
        if merged:
            c.layer.merge(list(merged))
        x.grad = None
        xs = x.detach().clone().requires_grad_()
        (c.layer(xs) * gy).sum().backward()
        want_x, leaves = autograd_truth(c, xs, gy)
        expect(c.layer.base.weight.grad is None, "the base weight got a gradient")
        expect(c.layer.base.bias.grad is None, "the base bias got a gradient")
        close(xs.grad, want_x, rtol=1e-10, atol=1e-10, name="input grad")
        for n in c.names:
            pa, pb = c.layer.lora_A[n], c.layer.lora_B[n]
            if n in merged:
                expect(pa.grad is None and pb.grad is None, f"merged adapter {n} got a gradient")
            else:
                close(pa.grad, leaves[n][0].grad, rtol=1e-10, atol=1e-10, name=f"A grad {n}")
                close(pb.grad, leaves[n][1].grad, rtol=1e-10, atol=1e-10, name=f"B grad {n}")


def dropout_truth(c, x, p, seed, merged=(), calls=1):
    """The forward of R3 written out: a mask per unmerged adapter, in creation order."""
    torch.manual_seed(seed)
    xd = x.double()
    outs = []
    for _ in range(calls):
        y = F.linear(xd, c.w0.double(), c.bias64())
        for n, a, b, s in c.adapters64():
            xa = xd if n in merged else F.dropout(xd, p, training=True)
            y = y + s * F.linear(F.linear(xa, a), b)
        outs.append(y)
    return outs, torch.get_rng_state()


def run_forward(layer, x, seed, calls=1):
    torch.manual_seed(seed)
    outs = [layer(x) for _ in range(calls)]
    return outs, torch.get_rng_state()


@check(
    req="R3",
    proves="one dropout call per unmerged adapter on the layer input, same stream, same count",
)
def dropout_masks_are_pinned(sol):
    g = rng(50)
    for p, shape in ((0.3, (6, IN)), (0.6, (2, 3, IN))):
        c = Case(sol, 51, F64, dropout=p)
        x = tt(g.normal(size=shape), F64)
        c.layer.train()
        for seed in (7, 8):
            got, st_got = run_forward(c.layer, x, seed, calls=2)
            want, st_want = dropout_truth(c, x, p, seed, calls=2)
            for k in range(2):
                close(got[k], want[k], rtol=1e-10, atol=1e-10, name=f"p={p} seed={seed} call {k}")
            expect(bool(torch.equal(st_got, st_want)), "the random numbers consumed differ")
        expect(
            float((got[0] - c.full64(x)).abs().max().detach()) > 0.05,
            "grader: dropout changed nothing",
        )
        expect(float((got[0] - got[1]).abs().max().detach()) > 0.05, "two calls must use two masks")

        # evaluation mode and p = 0: no dropout call, no random number
        quiet = Case(sol, 51, F64, dropout=0.0)
        for layer, label in ((c.layer.eval(), "eval"), (quiet.layer.train(), "p=0")):
            torch.manual_seed(5)
            before = torch.get_rng_state()
            y = layer(x)
            expect(bool(torch.equal(before, torch.get_rng_state())), f"{label} consumed randomness")
            close(y, c.full64(x), rtol=1e-10, atol=1e-10, name=label)


@check(
    req="R3",
    proves="a merged adapter takes no dropout and draws no random number, others still do",
)
def merged_adapters_skip_dropout(sol):
    g = rng(60)
    x = tt(g.normal(size=(5, IN)), F64)
    p = 0.5
    c = Case(sol, 61, F64, dropout=p)
    c.layer.train()
    c.layer.merge()
    torch.manual_seed(9)
    before = torch.get_rng_state()
    y1, y2 = c.layer(x), c.layer(x)
    expect(bool(torch.equal(before, torch.get_rng_state())), "a fully merged layer drew numbers")
    expect(bool(torch.equal(y1, y2)), "a fully merged layer must be deterministic in training")
    c.layer.eval()
    expect(bool(torch.equal(y1, c.layer(x))), "training and evaluation must agree when merged")
    close(y1, c.full64(x), rtol=1e-10, atol=1e-10, name="fully merged output")

    for merged in (("b",), ("a", "c")):
        c = Case(sol, 61, F64, dropout=p)
        c.layer.train()
        c.layer.merge(list(merged))
        got, st_got = run_forward(c.layer, x, 10)
        want, st_want = dropout_truth(c, x, p, 10, merged=merged)
        close(got[0], want[0], rtol=1e-10, atol=1e-10, name=f"merged {merged}")
        expect(
            bool(torch.equal(st_got, st_want)), f"merged {merged}: random numbers consumed differ"
        )


@check(
    req="R5",
    proves="any merged set gives the unmerged output, bias and dtype untouched, merged tuple right",
)
def merged_forward_equals_unmerged(sol):
    for dtype, rtol, atol, wtol in ((F32, 2e-5, 2e-5, 1e-6), (F64, 1e-10, 1e-10, 1e-12)):
        c = Case(sol, 70, dtype)
        g = rng(71)
        x = tt(g.normal(size=(2, 4, IN)), dtype)
        c.layer.eval()
        before = c.layer(x)
        bias_bits = bits(c.layer.base.bias)
        for merged in (("a",), ("b",), ("a", "b"), ("a", "b", "c"), ("c", "a")):
            c.layer.merge(list(merged))
            want = tuple(n for n in c.names if n in merged)
            exact_equal(c.layer.merged, want, "merged")
            y = c.layer(x)
            is_tensor(y, (2, 4, OUT), dtype, "output")
            close(y, c.full64(x), rtol=rtol, atol=atol, name=f"{dtype} merged {merged}")
            close(y, before, rtol=rtol, atol=atol, name=f"{dtype} merged {merged} vs unmerged")
            close(
                c.layer.base.weight,
                c.weight64(set(merged)),
                rtol=1e-5 if dtype == F32 else 1e-12,
                atol=wtol,
                name="weight",
            )
            is_tensor(c.layer.base.weight, (OUT, IN), dtype, "weight")
            exact_equal(bits(c.layer.base.bias), bias_bits, "bias bits")
            c.layer.unmerge(list(merged))
            close(c.layer(x), before, rtol=rtol, atol=atol, name=f"{dtype} unmerged {merged}")


@check(
    req="R4",
    proves="merge then unmerge returns every bit of the weight: all at once, one by one, in order",
)
def float32_cycles_restore_bitwise(sol):
    for dtype in (F32, F64):
        c = Case(sol, 80, dtype)
        layer, w0 = c.layer, bits(c.w0)
        # the grader's own sensitivity test: subtracting the delta must lose bits on this data
        d = sum(s * (b @ a) for _, a, b, s in c.adapters64())
        d = d.to(dtype)
        lost = int(((c.w0 + d) - d != c.w0).sum())
        expect(lost >= 5, f"grader: subtraction lost bits in only {lost} entries")
        for cycle in range(12):
            layer.merge()
            expect(not bool(torch.equal(layer.base.weight, c.w0)), "merging changed nothing")
            layer.unmerge()
            exact_equal(
                bits(layer.base.weight), w0, f"{dtype} merge() then unmerge(), cycle {cycle}"
            )
        for cycle in range(4):
            for n in c.names:
                layer.merge(n)
            for k, n in enumerate(c.names):  # unmerged in the order of merging
                layer.unmerge(n)
                verify(c, set(c.names[k + 1 :]), 1e-6 if dtype == F32 else 1e-12)
            exact_equal(bits(layer.base.weight), w0, f"{dtype} one by one, cycle {cycle}")
        for n in c.names * 4:
            layer.merge(n)
            layer.unmerge(n)
            exact_equal(bits(layer.base.weight), w0, f"{dtype} single adapter {n}")


@check(
    req="R4",
    proves="the weight depends on the merged set only: scripted and random orders, bit for bit",
)
def float32_any_order_history_independent(sol):
    for dtype, tol in ((F32, 1e-6), (F64, 1e-12)):
        c = Case(sol, 85, dtype)
        replay(c, SCRIPT, tol)
        for seed in (86, 87):
            c = Case(sol, seed, dtype)
            replay(c, random_ops(rng(seed + 10), c.names, 30), tol)


@check(
    req="R4",
    proves="bfloat16 sums are built in float32 and rounded once, so small updates are not lost",
)
def bfloat16_accumulates_in_float32(sol):
    names = (("a", 2, 2.0), ("b", 2, 2.0), ("c", 4, 4.0))
    for seed in range(100, 130):
        w = 1.05 + 0.85 * rng(seed).random((OUT, IN))  # all in [1, 2): one unit is 2**-7
        c = Case(sol, seed, BF16, names, w=w, ab_scale=0.04)
        # round after every merge, even with the delta computed in float32: what a loop of
        # in-place additions does. The draw must make that wrong on many entries.
        seq = c.w0.clone()
        for n in c.names:
            seq = (seq.float() + c.weight64({n}).float() - c.w0.float()).to(BF16)
        full = c.weight64(set(c.names))
        if int((~bf16_ok(seq, full, c.mag64(set(c.names)))).sum()) >= 10:
            break
    else:
        raise RuntimeError("grader: no draw where sequential rounding is wrong")
    layer = c.layer
    for k, n in enumerate(c.names):
        layer.merge(n)
        is_tensor(layer.base.weight, (OUT, IN), BF16, "weight")
        done = set(c.names[: k + 1])
        ok = bf16_ok(layer.base.weight, c.weight64(done), c.mag64(done))
        expect(bool(ok.all()), f"merged {sorted(done)}")
    twin = c.twin()
    twin.merge()
    exact_equal(bits(layer.base.weight), bits(twin.base.weight), "one by one vs all at once")
    x = tt(rng(seed + 1).normal(size=(3, IN)), BF16)
    is_tensor(layer(x), (3, OUT), BF16, "merged output")
    layer.unmerge()
    is_tensor(layer(x), (3, OUT), BF16, "unmerged output")
    exact_equal(bits(layer.base.weight), bits(c.w0), "unmerge all")


@check(
    req="R4",
    proves="bfloat16 merge and unmerge are exact inverses in any order, history does not matter",
)
def bfloat16_unmerge_is_bitwise(sol):
    c = Case(sol, 91, BF16)
    layer, w0 = c.layer, bits(c.w0)
    for cycle in range(8):
        layer.merge()
        layer.unmerge()
        exact_equal(bits(layer.base.weight), w0, f"bfloat16 cycle {cycle}")
    replay(c, SCRIPT, 0.0)
    replay(Case(sol, 92, BF16), random_ops(rng(93), c.names, 24), 0.0)


@check(
    req="R4",
    proves="every failing merge or unmerge raises the stated error and changes nothing",
)
def merge_errors_are_atomic(sol):
    c = Case(sol, 100)
    layer = c.layer
    layer.merge("a")
    state = snap(layer)

    def fails(exc, fn, *args, why):
        raises(exc, fn, *args)
        same_snap(layer, state, why)

    fails(RuntimeError, layer.merge, "a", why="merge of a merged adapter")
    fails(RuntimeError, layer.merge, ["b", "a"], why="merge ['b', 'a'] with a merged")
    fails(RuntimeError, layer.unmerge, "b", why="unmerge of an unmerged adapter")
    fails(RuntimeError, layer.unmerge, ["a", "c"], why="unmerge ['a', 'c'] with c unmerged")
    for call in (layer.merge, layer.unmerge):
        fails(KeyError, call, "zz", why="unknown name")
        fails(KeyError, call, ["a", "zz"], why="unknown name in a list")
        fails(ValueError, call, ["a", "a"], why="duplicate name")
        fails(ValueError, call, [], why="empty list")
        fails(ValueError, call, (), why="empty tuple")
        fails(TypeError, call, 3, why="int names")
        fails(TypeError, call, ["a", 3], why="int entry")
        fails(TypeError, call, {"a"}, why="set names")
    # With several faults the error is the first of TypeError, ValueError, KeyError, RuntimeError.
    # "a" is merged and "c" is not, so each list below also holds a RuntimeError for one of the
    # two calls; the first fault in the list order must not decide the error.
    for call in (layer.merge, layer.unmerge):
        fails(TypeError, call, ["a", 3, "a"], why="TypeError over a duplicate")
        fails(TypeError, call, ["a", 3, "zz"], why="TypeError over an unknown name")
        fails(ValueError, call, ["zz", "zz"], why="a duplicate over an unknown name")
        fails(KeyError, call, ["zz", "c"], why="unknown name first, then an unmerged adapter")
    fails(TypeError, layer.merge, ["a", 3], why="TypeError over merging a merged adapter")
    fails(TypeError, layer.unmerge, ["c", 3], why="TypeError over unmerging an unmerged one")
    fails(ValueError, layer.unmerge, ["c", "c"], why="a duplicate over unmerging an unmerged one")
    fails(KeyError, layer.merge, ["a", "zz"], why="merge: KeyError over RuntimeError")
    fails(KeyError, layer.unmerge, ["c", "zz"], why="unmerge: KeyError over RuntimeError")
    layer.merge()  # None: every adapter that is not merged
    exact_equal(layer.merged, ("b", "a", "c"), "merge() merges the rest")
    state = snap(layer)
    fails(RuntimeError, layer.merge, why="merge() with nothing left")
    layer.unmerge("c")
    state = snap(layer)
    fails(RuntimeError, layer.unmerge, "c", why="second unmerge")
    layer.unmerge()  # None: every merged adapter
    exact_equal(layer.merged, (), "unmerge() unmerges all")
    state = snap(layer)
    fails(RuntimeError, layer.unmerge, why="unmerge() with nothing merged")

    empty = Case(sol, 101, adapters=())
    raises(RuntimeError, empty.layer.merge)
    raises(RuntimeError, empty.layer.unmerge)


@check(
    req="R4",
    proves="merge works on the live weight object, snapshots at merge time, new adapters join late",
)
def weight_object_and_snapshot(sol):
    c = Case(sol, 120)
    layer, g = c.layer, rng(121)
    p0, b0 = layer.base.weight, layer.base.bias
    for ctx in (torch.enable_grad, torch.no_grad):
        with ctx():
            layer.merge()
            layer.unmerge("b")
            layer.merge("b")
            layer.unmerge()
        expect(layer.base.weight is p0 and layer.base.bias is b0, "the Parameter was replaced")
        expect(p0.requires_grad is False, "merge turned requires_grad on")
        expect(p0.grad_fn is None and p0.is_leaf, "merge attached a graph to the weight")
        exact_equal(bits(p0), bits(c.w0), "after the cycles")

    # the caller changes the weight in place while nothing is merged: the snapshot is taken at merge
    for k in range(2):
        c.set_weight(tt(g.normal(size=(OUT, IN)), F32))
        layer.merge("b")
        close(layer.base.weight, c.weight64({"b"}), rtol=1e-5, atol=1e-6, name="merge after edit")
        layer.unmerge("b")
        exact_equal(bits(layer.base.weight), bits(c.w0), f"unmerge restores the edited weight {k}")

    # an adapter added while another is merged: the weight does not move
    layer.merge("a")
    before = snap(layer)
    c.add("d", 3, 6.0)
    same_snap(layer, before, "add_adapter while merged")
    x = tt(g.normal(size=(4, IN)), F32)
    close(layer(x), c.full64(x), rtol=2e-5, atol=2e-5, name="forward with a late adapter")
    layer.merge("d")
    verify(c, {"a", "d"}, 1e-6)
    layer.unmerge("a")
    verify(c, {"d"}, 1e-6)
    layer.unmerge()
    verify(c, set(), 1e-6)
    exact_equal(bits(layer.base.weight), bits(c.w0), "late adapter, all unmerged")


def scaled(sd, k=2.0):
    return {key: v * k for key, v in sd.items()}


@check(
    req="R6",
    proves="state_dict while merged holds the pre-merge weight, exact keys, safe loads",
)
def state_dict_while_merged(sol):
    for bias in (True, False):
        c = Case(sol, 130, F32, bias=bias)
        layer = c.layer
        keys = {"base.weight"} | ({"base.bias"} if bias else set())
        for n in c.names:
            keys |= {f"lora_A.{n}", f"lora_B.{n}"}
        layer.merge(["a", "b"])
        sd = layer.state_dict()
        exact_equal(set(sd), keys, "state_dict keys")
        exact_equal(bits(sd["base.weight"]), bits(c.w0), "base.weight while merged")
        for n, _, _, a, b in c.specs:
            exact_equal(bits(sd[f"lora_A.{n}"]), bits(a), f"lora_A.{n}")
            exact_equal(bits(sd[f"lora_B.{n}"]), bits(b), f"lora_B.{n}")
        expect(not bool(torch.equal(layer.base.weight, c.w0)), "grader: the weight was not merged")
        seq = torch.nn.Sequential(layer)
        sd_nested = seq.state_dict()
        exact_equal(set(sd_nested), {f"0.{k}" for k in keys}, "nested state_dict keys")
        exact_equal(bits(sd_nested["0.base.weight"]), bits(c.w0), "nested base.weight")
        layer.unmerge()
        exact_equal(set(layer.state_dict()), keys, "state_dict keys, nothing merged")
        exact_equal(bits(layer.state_dict()["base.weight"]), bits(c.w0), "unmerged base.weight")
        layer.merge(["a", "b"])

        # a layer with other data loads it, ends unmerged, and merges to the same bits
        other = Case(sol, 131, F32, bias=bias)
        other.layer.load_state_dict(sd)
        exact_equal(other.layer.merged, (), "merged after load")
        exact_equal(bits(other.layer.base.weight), bits(c.w0), "loaded weight")
        x = tt(rng(132).normal(size=(3, IN)), F32)
        close(other.layer(x), c.full64(x), rtol=2e-5, atol=2e-5, name="forward after load")
        layer.merge("c")
        other.layer.merge()
        exact_equal(
            bits(other.layer.base.weight),
            bits(layer.base.weight),
            "merge after load: stale snapshot",
        )

        # loading into a merged layer raises and loads nothing, also nested
        for model, layer_under_test, payload in (
            (layer, layer, scaled(sd)),
            (seq, layer, scaled(sd_nested)),
        ):
            before = snap(layer_under_test)
            a_bits = bits(layer.lora_A["a"])
            raises(RuntimeError, model.load_state_dict, payload)
            same_snap(layer, before, "load_state_dict while merged")
            exact_equal(bits(layer.lora_A["a"]), a_bits, "A loaded while merged")


@check(
    req="R7",
    proves="wrong types and values raise the stated errors, and a failed call registers nothing",
)
def validation(sol):
    base = torch.nn.Linear(IN, OUT)
    for bad in ("x", None, torch.nn.Conv1d(2, 2, 1), torch.nn.Identity()):
        raises(TypeError, sol.LoRALinear, bad)
    for bad in ("0.1", None, True, [0.1]):
        raises(TypeError, sol.LoRALinear, base, bad)
    for bad in (-0.1, 1.0, 1.5, float("nan"), float("inf")):
        raises(ValueError, sol.LoRALinear, base, bad)
    sol.LoRALinear(base, 0)
    sol.LoRALinear(base, 0.99)

    layer = sol.LoRALinear(base)
    layer.add_adapter("keep", 2, 4.0)

    def untouched(why):
        exact_equal(list(layer.lora_A.keys()), ["keep"], f"{why}: lora_A")
        exact_equal(list(layer.lora_B.keys()), ["keep"], f"{why}: lora_B")

    for name in (5, None, b"a", ["a"]):
        raises(TypeError, layer.add_adapter, name, 2, 4.0)
    for name in ("", "a.b", ".", "keep"):
        raises(ValueError, layer.add_adapter, name, 2, 4.0)
    untouched("bad name")
    for r in (2.0, True, "4", None):
        raises(TypeError, layer.add_adapter, "n", r, 4.0)
    for r in (0, -1):
        raises(ValueError, layer.add_adapter, "n", r, 4.0)
    untouched("bad rank")
    for alpha in ("8", None, True, [1]):
        raises(TypeError, layer.add_adapter, "n", 2, alpha)
    for alpha in (0, 0.0, -2.5, float("nan"), float("inf"), -float("inf")):
        raises(ValueError, layer.add_adapter, "n", 2, alpha)
    untouched("bad alpha")

    layer.add_adapter("big", 20, 40)  # a rank above both dimensions is legal
    layer.add_adapter("frac", 3, 2.5)
    layer.add_adapter("int", 1, 1)
    exact_equal(list(layer.lora_A.keys()), ["keep", "big", "frac", "int"], "adapters")
    exact_equal(tuple(layer.lora_A["big"].shape), (20, IN), "big A")
