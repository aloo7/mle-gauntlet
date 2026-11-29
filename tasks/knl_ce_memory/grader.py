"""Ground truth: torch autograd in float64 where no token is saturated, 90 digit Decimal elsewhere.

torch computes the target gradient as p_t - 1, which has no correct digits for a certain prediction,
so every torch comparison asserts that the data it uses has no saturated token. The Decimal version
re-derives everything from the definition (softmax, label smoothing, ignore, reduction, chain rule),
shares no code with the reference, and agrees with torch to 1e-15 on ordinary data.
"""

from decimal import Decimal, localcontext

import numpy as np
import torch
import torch.nn.functional as F

from gauntlet import Check, checker, expect, is_array, is_number, peak_bytes, raises, rng

CHECKS: list[Check] = []
check = checker(CHECKS)

F64 = {"loss_rtol": 1e-11, "row_rtol": 1e-9}
F32 = {"loss_rtol": 1e-10, "row_rtol": 2e-7}


def quiet(fn, *a, **k):
    """Call under errstate raise: any overflow, divide or invalid warning becomes an error."""
    with np.errstate(all="raise", under="ignore"):
        return fn(*a, **k)


def tails(h, w, t):
    """tail_i = sum over j != t_i of exp(z_ij - z_it), for every row (t must be a valid class)."""
    z = h.astype(np.float64) @ w.astype(np.float64).T
    with np.errstate(over="ignore"):
        e = np.exp(z - z[np.arange(len(t)), t][:, None])
    e[np.arange(len(t)), t] = 0.0
    return e.sum(axis=1)


def torch_truth(h, w, t, ignore, red, eps):
    """(loss, grad_hidden, grad_weight) from torch float64 autograd; refuses saturated data."""
    t = np.asarray(t, dtype=np.int64)
    keep = t != ignore
    h64, w64 = h.astype(np.float64), w.astype(np.float64)
    if not keep.any():
        return 0.0, np.zeros(h.shape), np.zeros(w.shape)
    expect(
        bool((tails(h64[keep], w64, t[keep]) >= 1e-5).all()),
        "grader bug: torch truth used on data with a saturated token",
    )
    th = torch.from_numpy(h64.copy()).requires_grad_()
    tw = torch.from_numpy(w64.copy()).requires_grad_()
    loss = F.cross_entropy(
        th @ tw.T,
        torch.from_numpy(t.copy()),
        ignore_index=ignore,
        reduction=red,
        label_smoothing=eps,
    )
    loss.backward()
    return float(loss.detach()), th.grad.numpy(), tw.grad.numpy()


def to_np(rows, d):
    return np.array([[float(x) for x in r] for r in rows], dtype=np.float64).reshape(-1, d)


def exact_truth(h, w, t, ignore, red, eps, prec=90):
    """The same quantities in Decimal arithmetic, straight from the definitions."""
    n_tok, d = h.shape
    v = w.shape[0]
    with localcontext() as ctx:
        ctx.prec = prec
        hh = [[Decimal(float(x)) for x in row] for row in h]
        ww = [[Decimal(float(x)) for x in row] for row in w]
        e, one = Decimal(float(eps)), Decimal(1)
        keep = [int(x) != ignore for x in t]
        count = sum(keep)
        scale = (one / count if red == "mean" else one) if count else Decimal(0)
        loss = Decimal(0)
        gh = [[Decimal(0)] * d for _ in range(n_tok)]
        gw = [[Decimal(0)] * d for _ in range(v)]
        for i in range(n_tok):
            if not keep[i]:
                continue
            z = [sum((hh[i][k] * ww[j][k] for k in range(d)), Decimal(0)) for j in range(v)]
            m = max(z)
            ex = [(zj - m).exp() for zj in z]
            total = sum(ex, Decimal(0))
            tt = int(t[i])
            nll = total.ln() - (z[tt] - m)  # -log p[t]
            smooth = total.ln() - sum((zj - m for zj in z), Decimal(0)) / v  # mean of -log p
            loss += ((one - e) * nll + e * smooth) * scale
            # p_t - 1 is -tail / total. Written as a subtraction it would round to zero once the
            # tail drops below 10**-prec, however many digits are carried.
            tail = sum((ex[j] for j in range(v) if j != tt), Decimal(0))
            for j in range(v):
                if j == tt:
                    dz = (-tail / total + e * (one - one / v)) * scale
                else:
                    dz = (ex[j] / total - e / v) * scale
                for k in range(d):
                    gh[i][k] += dz * ww[j][k]
                    gw[j][k] += dz * hh[i][k]
        return float(loss), to_np(gh, d), to_np(gw, d)


def make(seed, n, v, d, *, dtype=np.float64, hs=1.0, ws=0.6, ignore=None, frac=0.0):
    g = rng(seed)
    h = (g.normal(size=(n, d)) * hs).astype(dtype)
    w = (g.normal(size=(v, d)) * ws).astype(dtype)
    t = g.integers(0, v, size=n)
    if ignore is not None and n:
        t = np.where(g.random(n) < frac, ignore, t)
    return h, w, t.astype(np.int64)


def call(sol, h, w, t, **kw):
    """Run the solution and validate the shape of what it returns."""
    out = sol.chunked_cross_entropy(h, w, t, **kw)
    expect(
        type(out) is tuple and len(out) == 3,
        "must return the tuple (loss, grad_hidden, grad_weight)",
    )
    loss, gh, gw = out
    is_number(loss, "loss")
    expect(isinstance(loss, float), "loss must be a Python float")
    is_array(gh, h.shape, h.dtype, "grad_hidden")
    is_array(gw, w.shape, w.dtype, "grad_weight")
    return float(loss), gh, gw


def rows_close(got, want, rtol, name):
    """Every row within rtol of its own largest exact entry (and 1e-300 of slack)."""
    if np.asarray(got).dtype == np.float32:
        # a float32 result is judged against the exact value rounded to float32: a row of tiny
        # gradients (a certain prediction at huge logits) underflows there, and so must the answer
        want = np.asarray(want, np.float64).astype(np.float32)
    got, want = np.asarray(got, np.float64), np.asarray(want, np.float64)
    expect(got.shape == want.shape, f"{name}: shape {got.shape}, expected {want.shape}")
    if want.size == 0:
        return
    err = np.abs(got - want).max(axis=1)
    bound = rtol * np.abs(want).max(axis=1) + 1e-300
    bad = ~(err <= bound)  # written so that NaN counts as bad
    if bad.any():
        i = int(np.argmax(np.where(bad, err / bound, 0)))
        raise AssertionError(
            f"{name}: {int(bad.sum())} of {len(bad)} rows off, worst row {i}: error "
            f"{err[i]:.3e} against a row maximum of {np.abs(want[i]).max():.3e}"
        )


def agree(got, want, *, loss_rtol, row_rtol, name=""):
    loss, gh, gw = got
    wl, wgh, wgw = want
    expect(abs(loss - wl) <= loss_rtol * abs(wl) + 1e-300, f"{name} loss {loss!r}, exact {wl!r}")
    rows_close(gh, wgh, row_rtol, f"{name} grad_hidden")
    rows_close(gw, wgw, row_rtol, f"{name} grad_weight")


@check(
    req="R1", proves="loss and both gradients match torch autograd on a plain batch", obvious=True
)
def matches_torch_autograd(sol):
    h, w, t = make(1, 48, 33, 7)
    for red in ("mean", "sum"):
        want = torch_truth(h, w, t, -100, red, 0.0)
        agree(call(sol, h, w, t, chunk=16, reduction=red), want, **F64, name=red)


@check(
    req="R1",
    proves="tiny shapes agree with an independent Decimal derivation, V = 1 and 2 included",
)
def decimal_small_cases(sol):
    g = rng(2)
    shapes = [(1, 2, 1), (3, 1, 2), (5, 3, 1), (4, 5, 3), (6, 2, 2)]
    for case, (n, v, d) in enumerate(shapes):
        for red in ("mean", "sum"):
            for eps in (0.0, 0.35):
                h = g.normal(size=(n, d))
                w = g.normal(size=(v, d))
                t = g.integers(0, v, size=n)
                if n > 3:
                    t[1] = -7  # one ignored token
                want = exact_truth(h, w, t, -7, red, eps)
                got = call(
                    sol, h, w, t, ignore_index=-7, chunk=2, reduction=red, label_smoothing=eps
                )
                agree(got, want, **F64, name=f"case {case} {red} eps={eps}")


@check(req="R2", proves="label smoothing follows torch: eps / V on every class, target included")
def label_smoothing_matches_torch(sol):
    h, w, t = make(3, 70, 19, 5)
    for eps in (0.05, 0.3, 0.9, 1.0):
        for red in ("mean", "sum"):
            want = torch_truth(h, w, t, -100, red, eps)
            got = call(sol, h, w, t, chunk=13, reduction=red, label_smoothing=eps)
            agree(got, want, **F64, name=f"eps={eps} {red}")
    # the two bounds are plain numbers: an int is a real number, 0 and 1 are inside
    agree(call(sol, h, w, t, label_smoothing=1), torch_truth(h, w, t, -100, "mean", 1.0), **F64)
    agree(call(sol, h, w, t, label_smoothing=0), torch_truth(h, w, t, -100, "mean", 0.0), **F64)


@check(req="R3", proves="ignored tokens vanish from the loss, its divisor and both gradients")
def ignored_tokens(sol):
    for ignore, seed in ((-100, 4), (3, 5), (0, 6)):
        h, w, t = make(seed, 61, 17, 6, ignore=ignore, frac=0.3)
        keep = t != ignore
        expect(bool(keep.any()) and not bool(keep.all()), "grader bug: need a mix of tokens")
        for red, eps in (("mean", 0.0), ("sum", 0.0), ("mean", 0.2)):
            want = torch_truth(h, w, t, ignore, red, eps)
            got = call(
                sol, h, w, t, ignore_index=ignore, chunk=8, reduction=red, label_smoothing=eps
            )
            agree(got, want, **F64, name=f"ignore={ignore} {red} eps={eps}")
            exact_zero = np.abs(got[1][~keep]).max(initial=0.0)
            expect(
                exact_zero == 0.0, f"ignore={ignore}: an ignored token has gradient {exact_zero}"
            )


@check(
    req="R3",
    proves="all ignored, N = 0, V = 1 and D = 0 give 0.0 or the exact value, with no warning",
)
def degenerate_inputs(sol):
    h, w, t = make(7, 9, 5, 4)
    for dtype in (np.float64, np.float32):
        hd, wd = h.astype(dtype), w.astype(dtype)
        for red in ("mean", "sum"):
            for eps in (0.0, 0.4):
                loss, gh, gw = quiet(
                    call, sol, hd, wd, np.full(9, -100), chunk=4, reduction=red, label_smoothing=eps
                )
                expect(loss == 0.0, f"all ignored: loss {loss!r}, expected 0.0")
                expect(not gh.any() and not gw.any(), "all ignored: the gradients must be zero")
                loss, gh, gw = quiet(
                    call,
                    sol,
                    hd[:0],
                    wd,
                    np.zeros(0, np.int64),
                    reduction=red,
                    label_smoothing=eps,
                )
                expect(loss == 0.0 and gh.shape == (0, 4) and not gw.any(), "N = 0")
        # One class: the distribution and the smoothed target are both a point mass, so the loss and
        # both gradients are exactly zero for every eps. Writing the target gradient as
        # (p_t - (1 - eps)) - eps / V leaves rounding noise (-2.8e-17 at eps = 0.1) that the R1
        # row tolerance, which has no absolute slack, does not allow.
        for red in ("mean", "sum"):
            for eps in (0.0, 0.1, 0.3, 0.4, 0.7, 0.9, 1.0):
                loss, gh, gw = quiet(
                    call, sol, hd, wd[:1], np.zeros(9, np.int64), reduction=red, label_smoothing=eps
                )
                expect(loss == 0.0, f"V = 1, eps = {eps}: loss {loss!r}, expected exactly 0.0")
                expect(
                    not gh.any() and not gw.any(),
                    f"V = 1, eps = {eps}: the gradients must be exactly zero",
                )
    # D = 0: every logit is 0, so the distribution is uniform and the loss is log V
    h0, w0 = np.zeros((6, 0)), np.zeros((7, 0))
    t0 = np.array([0, 1, 2, 6, 3, 3])
    for eps in (0.0, 0.5):
        loss, gh, gw = quiet(call, sol, h0, w0, t0, chunk=4, label_smoothing=eps)
        expect(abs(loss - np.log(7.0)) <= 1e-13, f"D = 0: loss {loss!r}, expected log 7")
        expect(gh.shape == (6, 0) and gw.shape == (7, 0), "D = 0: gradient shapes")
    one = call(sol, h[:1], w, t[:1], chunk=1000)
    agree(one, torch_truth(h[:1], w, t[:1], -100, "mean", 0.0), **F64, name="N = 1")


@check(
    req="R4", proves="the result is the same for every chunk size, dividing N or not, even beyond N"
)
def every_chunk_size(sol):
    h, w, t = make(8, 37, 11, 4, ignore=-100, frac=0.15)
    want = torch_truth(h, w, t, -100, "mean", 0.1)
    for chunk in (1, 2, 3, 5, 8, 36, 37, 38, 1000, 10**9, np.int64(7), np.int32(5)):
        got = call(sol, h, w, t, chunk=chunk, label_smoothing=0.1)
        agree(got, want, **F64, name=f"chunk={chunk!r}")


def chunked_truth(h, w, t, ignore, rows=512):
    """torch float64 truth for a batch too big to do at once, one block of tokens at a time."""
    w64 = torch.from_numpy(w.astype(np.float64)).requires_grad_()
    keep = t != ignore
    n = int(keep.sum())
    gh = np.zeros(h.shape)
    total = 0.0
    for s in range(0, len(t), rows):
        hb = torch.from_numpy(h[s : s + rows].astype(np.float64)).requires_grad_()
        tb = t[s : s + rows]
        expect(
            bool((tails(hb.detach().numpy()[tb != ignore], w, tb[tb != ignore]) >= 1e-5).all()),
            "grader bug",
        )
        loss = F.cross_entropy(
            hb @ w64.T, torch.from_numpy(tb.copy()), ignore_index=ignore, reduction="sum"
        )
        (loss / n).backward()
        total += float(loss.detach()) / n
        gh[s : s + rows] = hb.grad.numpy()
    return total, gh, w64.grad.numpy()


@check(
    req="R5", proves="the 4096 x 4096 logits are never materialised, and the answer is still right"
)
def memory_budget(sol):
    n, v, d, chunk = 4096, 4096, 16, 32
    h, w, t = make(9, n, v, d, dtype=np.float32, hs=0.5, ws=0.3, ignore=-100, frac=0.05)
    peak, out = peak_bytes(lambda: sol.chunked_cross_entropy(h, w, t, chunk=chunk))
    budget = 8 * chunk * v * 8 + 4 * (n + v) * d * 8 + 2**20
    expect(
        peak <= budget,
        f"peak {peak / 2**20:.2f} MiB exceeds the {budget / 2**20:.2f} MiB budget "
        f"(full float32 logits would be {n * v * 4 / 2**20:.0f} MiB)",
    )
    expect(type(out) is tuple and len(out) == 3, "must return a tuple")
    loss, gh, gw = out
    is_number(loss, "loss")
    is_array(gh, h.shape, np.float32, "grad_hidden")
    is_array(gw, w.shape, np.float32, "grad_weight")
    want = chunked_truth(h, w, t, -100)
    agree((float(loss), gh, gw), want, **F32, name="large batch")


@check(req="R6", proves="logits near 3e4 do not overflow or raise, in float64 and in float32")
def extreme_logits(sol):
    for dtype, peak, cfg in ((np.float64, 3e4, F64), (np.float32, 2e4, F32)):
        h, w, t = make(10, 10, 7, 4, dtype=dtype, hs=1.0, ws=1.0, ignore=-100, frac=0.1)
        # rescale so the largest |logit| is `peak` whatever the seed drew
        h = (h * (peak / np.abs(h.astype(np.float64) @ w.astype(np.float64).T).max())).astype(dtype)
        z = np.abs(h.astype(np.float64) @ w.astype(np.float64).T).max()
        expect(1e4 < z < 4e4, f"grader bug: logits reach {z:.0f}")
        for red, eps in (("mean", 0.0), ("sum", 0.25)):
            want = exact_truth(h, w, t, -100, red, eps)
            got = quiet(call, sol, h, w, t, chunk=3, reduction=red, label_smoothing=eps)
            agree(got, want, **cfg, name=f"{np.dtype(dtype).name} {red} eps={eps}")


def saturated_batch(seed, gaps):
    """One token per class; token i has its target logit `gaps[i]` above its nearest rival.

    The rows of w are near orthogonal, h_i is a multiple of w[t_i], and the multiple is chosen so
    that the smallest gap between the target logit and another logit is exactly gaps[i]. Then
    tail_i lies between exp(-gap) and (V - 1) exp(-gap).
    """
    g = rng(seed)
    v = len(gaps)
    w = np.eye(v) + 0.1 * g.normal(size=(v, v))
    t = np.arange(v)
    h = np.empty((v, v))
    for i, gap in enumerate(gaps):
        margin = min(w[i] @ (w[i] - w[j]) for j in range(v) if j != i)
        h[i] = gap / margin * w[i]
    return h, w, t


def mixed_batch():
    """Nine tokens over 9 classes: four saturated (gaps 42 to 70), five ordinary."""
    gaps = [42.0, 0.0, 50.0, 0.0, 60.0, 0.0, 0.0, 70.0, 0.0]
    h, w, t = saturated_batch(12, [g if g else 1.0 for g in gaps])
    for i, gap in enumerate(gaps):
        if gap == 0.0:
            h[i] *= 0.05  # a small multiple of w[t_i]: all logits are small, nothing saturates
    return h, w, t


@check(
    req="R7",
    proves="certain predictions keep their loss and gradient digits (log1p, not log of 1 + x)",
)
def saturated_tokens_keep_digits(sol):
    h, w, t = saturated_batch(11, [41.0, 45.0, 52.0, 58.0, 66.0, 75.0])
    tl = tails(h, w, t)
    expect(bool((tl >= 1e-35).all()) and bool((tl <= 1e-17).all()), f"grader bug: tails {tl}")
    for red in ("mean", "sum"):
        want = exact_truth(h, w, t, -100, red, 0.0)
        expect(0 < want[0] < 1e-15 * (1 + 5 * (red == "sum")), "grader bug: the loss is not tiny")
        got = call(sol, h, w, t, chunk=4, reduction=red)
        agree(got, want, loss_rtol=1e-8, row_rtol=1e-8, name=f"all saturated {red}")
    # a mixed batch: ordinary tokens dominate the loss, but the saturated rows must still be exact
    ho, wo, to = mixed_batch()
    want = exact_truth(ho, wo, to, -100, "mean", 0.0)
    got = call(sol, ho, wo, to, chunk=2)
    expect(abs(got[0] - want[0]) <= 1e-11 * want[0], "mixed batch: loss")
    tl = tails(ho, wo, to)
    sat = tl < 1e-14
    expect(int(sat.sum()) == 4 and bool((tl[sat] >= 1e-35).all()), "grader bug: saturated tokens")
    rows_close(got[1][sat], want[1][sat], 1e-8, "mixed batch, saturated grad_hidden rows")
    rows_close(got[1][~sat], want[1][~sat], 1e-9, "mixed batch, ordinary grad_hidden rows")
    rows_close(got[2], want[2], 1e-9, "mixed batch grad_weight")


@check(
    req="R8", proves="float32 inputs are computed in float64 and rounded once, across 1250 chunks"
)
def float32_contract(sol):
    # Float32 logits are off by ~1e-7 relative, which is 1e-7 in the loss against a 1e-10 bound.
    # Accumulating grad_weight in float32 over 1250 chunks drifts by about 1e-6 of the row maximum.
    h, w, t = make(13, 20000, 12, 6, dtype=np.float32, hs=3.0, ws=0.2, ignore=-100, frac=0.03)
    h += np.float32(2.0)
    want = torch_truth(h, w, t, -100, "mean", 0.0)
    got = call(sol, h, w, t, chunk=16)
    agree(got, want, **F32, name="float32")
    want = torch_truth(h, w, t, -100, "sum", 0.1)
    agree(
        call(sol, h, w, t, chunk=4096, reduction="sum", label_smoothing=0.1),
        want,
        **F32,
        name="sum",
    )


@check(
    req="R9",
    proves="strided and read-only inputs of any integer dtype, fresh outputs, nothing modified",
)
def inputs_and_outputs(sol):
    g = rng(14)
    hb = g.normal(size=(40, 12))
    wb = g.normal(size=(6, 9)) * 0.6
    tb = g.integers(0, 9, size=80)
    for arr in (hb, wb, tb):
        arr.setflags(write=False)
    h, w = hb[:, ::2], wb.T  # (40, 6) and (9, 6), neither contiguous
    expect(not h.flags.c_contiguous and not w.flags.c_contiguous, "grader bug")
    for name in ("int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64"):
        dt = np.dtype(name)
        ignore = 200 if name == "uint8" else (-100 if dt.kind == "i" else 100)
        planted = tb.copy()
        planted[::7] = ignore  # a few ignored tokens; every dtype here can hold `ignore`
        long = planted.astype(dt)
        long.setflags(write=False)
        tgt = long[::2]  # a strided, read-only view of 40 targets
        before = (hb.copy(), wb.copy(), long.copy())
        got = call(sol, h, w, tgt, ignore_index=ignore, chunk=6)
        want = torch_truth(h, w, tgt.astype(np.int64), ignore, "mean", 0.0)
        agree(got, want, **F64, name=name)
        expect(not np.shares_memory(got[1], got[2]), "the two gradients share memory")
        for out in (got[1], got[2]):
            expect(
                not (np.shares_memory(out, hb) or np.shares_memory(out, wb)),
                "a gradient shares memory with an input",
            )
        expect(
            all(np.array_equal(a, b) for a, b in zip(before, (hb, wb, long), strict=True)),
            "an input was modified",
        )
    # ignore_index is compared by value, never after a cast. One that no value of the dtype can
    # equal ignores nothing (-100 for uint8, 1000 for int8, 2**64 for uint64), and a uint64 target
    # of 2**64 - 1 is neither the ignore index -1 (wrapping to int64 would make it so) nor a class.
    top = 2**64 - 1
    for name, ignore in (("uint8", -100), ("uint8", 2**70), ("int8", 1000), ("uint64", -1)):
        tgt = tb[:40].astype(name)
        got = call(sol, h, w, tgt, ignore_index=ignore, chunk=6)
        # nothing is ignored, so the truth uses an ignore index torch can take (no target is -100)
        agree(got, torch_truth(h, w, tb[:40], -100, "mean", 0.0), **F64, name=f"{name} {ignore}")
    for name, big, ignore in (("uint64", top, top), ("uint64", 2**63, 2**63)):
        tgt = tb[:40].astype(name)
        tgt[::5] = big  # these tokens are ignored, the rest count
        stand_in = tb[:40].copy()
        stand_in[::5] = -7
        got = call(sol, h, w, tgt, ignore_index=ignore, chunk=6)
        want = torch_truth(h, w, stand_in, -7, "mean", 0.0)
        agree(got, want, **F64, name=f"{name} ignore={ignore}")
    for name, big, ignore in (("uint64", top, -1), ("uint64", 2**63, -(2**63))):
        tgt = tb[:40].astype(name)
        tgt[3] = big
        raises(ValueError, sol.chunked_cross_entropy, h, w, tgt, ignore_index=ignore)
    # float32 inputs, writable: the call must leave them byte for byte as they were
    h32 = np.ascontiguousarray(hb[:, ::2], dtype=np.float32)
    w32 = np.ascontiguousarray(wb.T, dtype=np.float32)
    t32 = tb[:40].astype(np.int64)
    copies = (h32.copy(), w32.copy(), t32.copy())
    call(sol, h32, w32, t32, chunk=7, label_smoothing=0.2)
    expect(
        all(np.array_equal(a, b) for a, b in zip(copies, (h32, w32, t32), strict=True)),
        "a float32 input was modified",
    )


@check(req="R10", proves="every malformed argument raises the documented TypeError or ValueError")
def rejects_bad_arguments(sol):
    h, w, t = make(15, 8, 5, 3)
    f = sol.chunked_cross_entropy

    def bad(exc, *args, **kw):
        raises(exc, f, *args, **kw)

    for a in ([[1.0]], h.astype(np.float16), h.astype(np.int64), h.tolist()):
        bad(TypeError, a, w, t)
    bad(TypeError, h, w.astype(np.float32), t)
    bad(TypeError, h.astype(np.float32), w, t)
    for a in (t.astype(np.float64), t.astype(bool), t.tolist(), t.astype(np.float32)):
        bad(TypeError, h, w, a)
    for ig in (True, 1.5, "x", None, -100.0):
        bad(TypeError, h, w, t, ignore_index=ig)
    for ch in (True, 2.5, "8", None, np.float64(4)):
        bad(TypeError, h, w, t, chunk=ch)
    for rd in (None, 1, b"mean"):
        bad(TypeError, h, w, t, reduction=rd)
    for ls in (True, "0.1", None):
        bad(TypeError, h, w, t, label_smoothing=ls)

    bad(ValueError, h[0], w, t)
    bad(ValueError, h, w[None], t)
    bad(ValueError, h, w, t[None])
    bad(ValueError, h, w[:, :2], t)
    bad(ValueError, h, w, t[:-1])
    bad(ValueError, h, w[:0], t)
    for ch in (0, -3):
        bad(ValueError, h, w, t, chunk=ch)
    for rd in ("none", "avg", "Mean", ""):
        bad(ValueError, h, w, t, reduction=rd)
    for ls in (-0.1, 1.5, float("nan"), float("inf")):
        bad(ValueError, h, w, t, label_smoothing=ls)
    for tgt in (5, -1, 10**6, -101):
        t2 = t.copy()
        t2[3] = tgt
        bad(ValueError, h, w, t2)
    # an out-of-range target is fine when it is the ignore index
    t3 = t.copy()
    t3[3] = 99
    is_number(call(sol, h, w, t3, ignore_index=99)[0])
    is_number(call(sol, h, w, t, ignore_index=np.int64(-5), chunk=np.int16(3))[0])
