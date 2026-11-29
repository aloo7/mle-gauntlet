"""Ground truth: a float64 full recompute, row by row, with no cache, no padding and no batching.

For every call the grader keeps each row's real tokens. The expected output of a decode is the
model run over the whole surviving history, cut to the new tokens. Rotary uses complex numbers
here (the reference uses sin and cos on interleaved pairs), so a shared slip in the rotation
formula would show up as a mismatch.
"""

import math

import torch

from gauntlet import Check, checker, close, exact_equal, expect, is_tensor, raises, rng

CHECKS: list[Check] = []
check = checker(CHECKS)
TOL = 1e-10


class Model:
    """The spec's model, applied to a row's real tokens only."""

    def __init__(self, w, heads, window=None, rollback=0, base=10000.0):
        self.w, self.heads, self.window, self.rollback, self.base = w, heads, window, rollback, base
        self.cap = None if window is None else window + rollback
        self.toks: list[torch.Tensor] = []  # per row: (n, D)
        self.sizes: list[int] = []

    def row_out(self, xs):
        n, d = xs.shape
        h, dh = self.heads, d // self.heads
        if n == 0:
            return xs.clone()
        q, k, v = ((xs @ m).reshape(n, h, dh) for m in self.w[:3])
        # the harness makes float32 the default dtype, so every float tensor says float64 out loud
        theta = torch.tensor(
            [self.base ** (-2.0 * m / dh) for m in range(dh // 2)], dtype=torch.float64
        )
        ang = torch.arange(n, dtype=torch.float64)[:, None] * theta[None, :]
        rot = torch.polar(torch.ones_like(ang), ang)[:, None, :]  # (n, 1, dh/2)

        def rope(t):  # interleaved pairs are the (real, imag) parts of one complex number
            z = torch.view_as_complex(t.reshape(n, h, dh // 2, 2).contiguous())
            return torch.view_as_real(z * rot).reshape(n, h, dh)

        s = torch.einsum("ihd,jhd->hij", rope(q), rope(k)) / math.sqrt(dh)
        i, j = torch.arange(n)[:, None], torch.arange(n)[None, :]
        allowed = j <= i
        if self.window is not None:
            allowed = allowed & (i - j < self.window)
        p = torch.softmax(s.masked_fill(~allowed, float("-inf")), -1)
        return torch.einsum("hij,jhd->ihd", p, v).reshape(n, d) @ self.w[3]

    def prefill(self, x, mask):
        out = torch.zeros_like(x)
        self.toks = [x[b][mask[b]].clone() for b in range(x.shape[0])]
        for b, t in enumerate(self.toks):
            out[b][mask[b]] = self.row_out(t)
        cap = math.inf if self.cap is None else self.cap
        self.sizes = [int(min(t.shape[0], cap)) for t in self.toks]
        return out

    def decode(self, xc):
        cap = math.inf if self.cap is None else self.cap
        out = torch.zeros_like(xc)
        for b in range(xc.shape[0]):
            self.toks[b] = torch.cat([self.toks[b], xc[b].clone()])
            if xc.shape[1]:
                out[b] = self.row_out(self.toks[b])[-xc.shape[1] :]
            self.sizes[b] = int(min(self.sizes[b] + xc.shape[1], cap))
        return out

    def truncate(self, n):
        self.toks = [t[: t.shape[0] - n] for t in self.toks]
        self.sizes = [s - n for s in self.sizes]

    def lengths(self):
        return [int(t.shape[0]) for t in self.toks]


def weights(g, d):
    return [torch.from_numpy(g.normal(0, 1 / math.sqrt(d), (d, d))) for _ in range(4)]


def batch(g, pads, t, d, junk=40.0):
    """x with junk in the padded slots, and the matching left-padded mask."""
    x = torch.from_numpy(g.normal(0, 1, (len(pads), t, d)))
    mask = torch.ones(len(pads), t, dtype=torch.bool)
    for b, p in enumerate(pads):
        mask[b, :p] = False
        x[b, :p] = torch.from_numpy(g.normal(0, junk, (p, d)))
    return x, mask


def chunk(g, b, n, d):
    return torch.from_numpy(g.normal(0, 1, (b, n, d)))


class Run:
    """Drives a solution and the model in lockstep and compares after every call."""

    def __init__(
        self, sol, g, d=8, heads=2, window=None, rollback=0, base=10000.0, sizes=False, grad=False
    ):
        self.d, self.sizes, self.grad = d, sizes, grad
        self.w = weights(g, d)
        # With grad, the solution gets trainable weights and trainable inputs (a model mid training
        # run for a quick eval); the oracle always works on detached copies.
        plain = [w.clone() for w in self.w]
        if grad:
            for w in self.w:
                w.requires_grad_(True)
        kw = {"window": window, "rollback": rollback, "rope_base": base}
        self.obj = sol.CachedAttention(*self.w, heads, **kw)
        self.model = Model(plain, heads, window, rollback, base)

    def feed(self, x):
        """The tensor handed to the solution: trainable when this run is a grad run."""
        return x.clone().requires_grad_(True) if self.grad else x

    def compare_state(self):
        if self.sizes:
            exact_equal(self.obj.lengths(), self.model.lengths(), "lengths()")
            exact_equal(self.obj.cache_sizes(), self.model.sizes, "cache_sizes()")

    def prefill(self, x, mask, zero_pads=False):
        keep = x.detach().clone(), mask.clone()
        x = self.feed(x)
        got = is_tensor(self.obj.prefill(x, mask), tuple(x.shape), torch.float64, "prefill")
        expect(not got.requires_grad, "prefill output must not require grad")
        want = self.model.prefill(*keep)
        if zero_pads:  # asserted in the checks that are about it, so other checks stay informative
            expect(bool((got[~mask] == 0).all()), "padded positions must be exactly 0.0 (no NaN)")
        close(got[mask], want[mask], rtol=TOL, atol=TOL, name="prefill")
        self.compare_state()
        return got

    def decode(self, xc):
        keep = xc.detach().clone()
        n = xc.shape[1]
        xc = self.feed(xc)
        got = is_tensor(self.obj.decode(xc), (xc.shape[0], n, self.d), torch.float64, "decode")
        expect(not got.requires_grad, "decode output must not require grad")
        close(got, self.model.decode(keep), rtol=TOL, atol=TOL, name=f"decode of {n} tokens")
        self.compare_state()
        return got

    def truncate(self, n):
        self.obj.truncate(n)
        self.model.truncate(n)
        self.compare_state()


@check(
    req="R3",
    proves="plain prefill then one-token decode steps equal a full recompute",
    obvious=True,
)
def single_token_decode_without_padding(sol):
    g = rng(1)
    r = Run(sol, g)
    r.prefill(*batch(g, [0, 0], 5, 8))
    for _ in range(4):
        r.decode(chunk(g, 2, 1, 8))


@check(
    req="R1",
    proves="left padded rows give real outputs from real tokens only and exact zeros elsewhere",
)
def padded_prefill_values(sol):
    g = rng(2)
    for d, heads, pads, t in [(8, 2, [3, 0, 5, 1], 7), (12, 3, [0, 6], 6), (6, 1, [2, 2, 0], 4)]:
        r = Run(sol, g, d=d, heads=heads)
        x, mask = batch(g, pads, t, d, junk=1e3)
        out = r.prefill(x, mask, zero_pads=True)
        # junk must not matter at all: refill the padded slots and the real outputs are identical
        x2 = x.clone()
        x2[~mask] = torch.from_numpy(g.normal(0, 1e3, (int((~mask).sum()), d)))
        other = sol.CachedAttention(*r.w, heads).prefill(x2, mask)
        close(other[mask], out[mask], name="junk changed a real output")


@check(
    req="R2",
    proves="a row with no real tokens starts at position 0, rows pad differently",
)
def empty_row_then_decode(sol):
    g = rng(3)
    r = Run(sol, g, sizes=True)
    r.prefill(*batch(g, [4, 1, 2], 4, 8), zero_pads=True)
    r.decode(chunk(g, 3, 3, 8))
    r.decode(chunk(g, 3, 1, 8))


@check(
    req="R2",
    proves="decode positions continue each row's own real count, not the padded column count",
)
def positions_survive_padding_in_decode(sol):
    g = rng(4)
    r = Run(sol, g, d=8, heads=2, base=60.0, sizes=True)
    r.prefill(*batch(g, [0, 2, 6], 7, 8))
    for _ in range(5):
        r.decode(chunk(g, 3, 1, 8))


@check(req="R3", proves="any split into chunks, including empty ones, gives the one-piece outputs")
def chunked_decode_any_split(sol):
    g = rng(5)
    r = Run(sol, g, d=12, heads=3, sizes=True)
    r.prefill(*batch(g, [2, 0, 4], 5, 12))
    for n in (1, 3, 2, 0, 4, 1):
        r.decode(chunk(g, 3, n, 12))
    # the same tokens fed one at a time and all at once agree with each other as well
    x, mask = batch(g, [1, 0, 3], 4, 8)
    tail = chunk(g, 3, 8, 8)
    a, b = Run(sol, g, sizes=True), Run(sol, g, sizes=True)
    b.obj = sol.CachedAttention(*a.w, 2)
    b.model = Model(a.w, 2)
    a.prefill(x, mask)
    b.prefill(x, mask)
    one = torch.cat([a.decode(tail[:, i : i + 1]) for i in range(8)], 1)
    whole = b.decode(tail)
    close(one, whole, rtol=TOL, atol=TOL, name="one by one versus one piece")


@check(
    req="R4",
    proves="window attention keeps absolute positions: long chunks, and decode past many evictions",
)
def window_semantics(sol):
    g = rng(6)
    for window, rollback in [(3, 2), (1, 0), (4, 0)]:
        r = Run(sol, g, window=window, rollback=rollback, sizes=True)
        r.prefill(*batch(g, [0, 3, 1], 8, 8))
        for n in (1, 4, 2, 1, 5):  # 4 and 5 are longer than the window
            r.decode(chunk(g, 3, n, 8))
    # Thirty steps past a window of 4: positions are large and many evictions have happened.
    g = rng(7)
    r = Run(sol, g, window=4, rollback=0, base=50.0, sizes=True)
    r.prefill(*batch(g, [0, 2], 6, 8))
    for _ in range(30):
        r.decode(chunk(g, 2, 1, 8))


@check(
    req="R1",
    proves="a prefill longer than the window still computes every output from the full input",
)
def prefill_longer_than_window(sol):
    g = rng(8)
    r = Run(sol, g, window=2, rollback=0, sizes=True)
    r.prefill(*batch(g, [0, 4], 10, 8))
    r.decode(chunk(g, 2, 2, 8))


@check(
    req="R5",
    proves="sizes follow min(size + L, window + rollback) per row, no window no eviction",
)
def eviction_sizes(sol):
    g = rng(9)
    r = Run(sol, g, sizes=True)  # no window: sizes equal lengths
    r.prefill(*batch(g, [1, 0, 3], 5, 8))
    r.decode(chunk(g, 3, 6, 8))
    r = Run(sol, g, window=3, rollback=1, sizes=True)  # cap 4
    r.prefill(*batch(g, [0, 3, 5], 6, 8))  # real counts 6, 3, 1
    r.decode(chunk(g, 3, 1, 8))
    r.decode(chunk(g, 3, 5, 8))
    r.decode(chunk(g, 3, 0, 8))
    r.truncate(1)
    r.decode(chunk(g, 3, 1, 8))
    # rollback defaults to 0: the cache then keeps exactly the window
    obj = sol.CachedAttention(*weights(g, 8), 2, window=3)
    obj.prefill(chunk(g, 1, 5, 8), torch.ones(1, 5, dtype=torch.bool))
    exact_equal(obj.cache_sizes(), [3], "cache_sizes() with the default rollback")
    # rollback is independent of the window: with no window it must not cap or evict anything
    r = Run(sol, g, window=None, rollback=3, sizes=True)
    r.prefill(*batch(g, [1, 0, 3], 5, 8))
    r.decode(chunk(g, 3, 4, 8))
    r.truncate(2)
    r.decode(chunk(g, 3, 3, 8))


@check(
    req="R6",
    proves="truncate then append equals recompute over the surviving tokens, any number of times",
)
def truncate_then_append(sol):
    g = rng(10)
    r = Run(sol, g, sizes=True)
    r.prefill(*batch(g, [1, 0, 3], 6, 8))  # real counts 5, 6, 3
    r.decode(chunk(g, 3, 4, 8))
    r.truncate(3)
    r.decode(chunk(g, 3, 2, 8))
    r.truncate(0)
    r.decode(chunk(g, 3, 1, 8))
    r.truncate(2)
    r.decode(chunk(g, 3, 5, 8))
    for _ in range(4):
        r.truncate(1)
        r.decode(chunk(g, 3, 1, 8))
    r.truncate(r.model.lengths()[2])  # remove everything the shortest row has
    r.decode(chunk(g, 3, 2, 8))


@check(req="R6", proves="rollback after eviction works while the surplus lasts")
def truncate_with_window(sol):
    g = rng(11)
    r = Run(sol, g, window=3, rollback=2, base=80.0, sizes=True)  # cap 5
    r.prefill(*batch(g, [0, 2, 4], 7, 8))
    r.decode(chunk(g, 3, 3, 8))
    r.truncate(2)  # leaves 3 keys, enough for window 3
    r.decode(chunk(g, 3, 2, 8))
    r.truncate(2)
    r.decode(chunk(g, 3, 4, 8))
    r.truncate(1)
    r.decode(chunk(g, 3, 1, 8))


@check(req="R6", proves="an impossible truncate raises ValueError and leaves every row untouched")
def truncate_errors_leave_state(sol):
    g = rng(12)
    r = Run(sol, g, sizes=True)
    r.prefill(*batch(g, [4, 1, 3], 5, 8))  # real counts 1, 4, 2
    for bad in (-1, 2, 5):
        raises(ValueError, r.obj.truncate, bad)
    r.compare_state()
    r.decode(chunk(g, 3, 2, 8))
    r = Run(sol, g, window=3, rollback=1, sizes=True)  # cap 4
    r.prefill(*batch(g, [0, 0], 8, 8))
    raises(ValueError, r.obj.truncate, 2)  # would leave 2 keys, the window needs 3
    r.compare_state()
    r.truncate(1)
    raises(ValueError, r.obj.truncate, 1)  # a second one would leave 2
    r.compare_state()
    r.decode(chunk(g, 2, 3, 8))
    # the failing row must not be the first: a check of row 0 alone, or a loop that shortens
    # rows until it meets the bad one, would pass every case above
    r = Run(sol, g, sizes=True)
    r.prefill(*batch(g, [0, 3, 1], 5, 8))  # real counts 5, 2, 4
    raises(ValueError, r.obj.truncate, 3)  # row 0 and row 2 could give 3, row 1 cannot
    r.compare_state()
    r.decode(chunk(g, 3, 2, 8))
    r.truncate(2)  # now every row can
    r = Run(sol, g, window=3, rollback=1, sizes=True)  # cap 4
    r.prefill(*batch(g, [6, 0, 5], 8, 8))  # real counts 2, 8, 3; sizes 2, 4, 3
    raises(
        ValueError, r.obj.truncate, 2
    )  # row 1 would keep 2 keys but needs 3; rows 0 and 2 are fine
    r.compare_state()
    r.decode(chunk(g, 3, 2, 8))
    r.truncate(1)  # row 1 keeps 3 keys, which is enough
    r.decode(chunk(g, 3, 1, 8))


@check(req="R7", proves="constructor arguments are validated")
def constructor_validation(sol):
    g = rng(13)
    w = weights(g, 8)
    w6 = weights(g, 6)
    w10 = weights(g, 10)
    raises(ValueError, sol.CachedAttention, *w10, 4)  # 10 % 4 != 0
    raises(ValueError, sol.CachedAttention, *w6, 2)  # head size 3 is odd
    raises(ValueError, sol.CachedAttention, *w, 2, window=0)
    raises(ValueError, sol.CachedAttention, *w, 2, rollback=-1)
    sol.CachedAttention(*w, 4, window=1, rollback=0)  # valid


@check(
    req="R7",
    proves="prefill starts afresh, bad calls raise, and a call that raises changes nothing",
)
def state_validation_and_reset(sol):
    g = rng(14)
    r = Run(sol, g, window=3, rollback=1, sizes=True)
    raises(RuntimeError, r.obj.decode, chunk(g, 2, 1, 8))
    r.prefill(*batch(g, [1, 0], 4, 8))
    x, mask = batch(g, [1, 0], 4, 8)
    raises(ValueError, r.obj.prefill, x[:, :3], mask)  # shape mismatch
    bad = mask.clone()
    bad[0] = torch.tensor([True, False, True, True])  # a hole after a real token
    raises(ValueError, r.obj.prefill, x, bad)
    bad[0] = torch.tensor([True, True, True, False])  # right padded
    raises(ValueError, r.obj.prefill, x, bad)
    raises(ValueError, r.obj.decode, chunk(g, 3, 1, 8))  # wrong batch size
    raises(ValueError, r.obj.decode, chunk(g, 2, 1, 6))  # wrong feature size
    r.compare_state()
    r.decode(chunk(g, 2, 2, 8))  # the failures above changed nothing
    r.prefill(*batch(g, [0, 2, 1], 5, 8))  # new sequence, new batch size
    r.decode(chunk(g, 3, 2, 8))


@check(
    req="R7",
    proves="inputs and weights are never written, outputs are private, instances independent",
)
def isolation(sol):
    g = rng(15)
    a, b = Run(sol, g, sizes=True), Run(sol, g, window=2, rollback=1, sizes=True)
    keep = [w.clone() for w in a.w]
    xa, ma = batch(g, [2, 0], 5, 8)
    xb, mb = batch(g, [0, 3], 6, 8)
    xa0, xb0 = xa.clone(), xb.clone()
    oa, ob = a.prefill(xa, ma), b.prefill(xb, mb)
    expect(not oa.requires_grad and not ob.requires_grad, "outputs must not require grad")
    exact_equal(xa, xa0, "input of a")
    exact_equal(xb, xb0, "input of b")
    oa.zero_()  # scribbling on a returned tensor must not reach the cache
    ob.fill_(7.0)
    for _ in range(3):
        c1, c2 = chunk(g, 2, 2, 8), chunk(g, 2, 1, 8)
        keep1, keep2 = c1.clone(), c2.clone()
        a.decode(c1).zero_()
        b.decode(c2).fill_(3.0)
        exact_equal(c1, keep1, "chunk a")
        exact_equal(c2, keep2, "chunk b")
    for w, k in zip(a.w, keep, strict=True):
        exact_equal(w, k, "weight")
    # trainable weights and inputs: no output may carry a graph, whatever the caller left on
    c = Run(sol, g, window=2, rollback=1, sizes=True, grad=True)
    c.prefill(*batch(g, [1, 0], 5, 8))
    c.decode(chunk(g, 2, 2, 8))
    c.truncate(1)
    c.decode(chunk(g, 2, 1, 8))
