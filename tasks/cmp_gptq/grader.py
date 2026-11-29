"""Ground truth: the specified procedure run in exact rational arithmetic, never the reference.

Every rounding decision of the exact run is checked to be at least 1e-6 away from a tie, so a
float64 solution (errors around 1e-12) must take the same decisions and gets bit-equal codes.
"""

import itertools
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from gauntlet import Check, checker, close, exact_equal, is_array, raises, rng

CHECKS: list[Check] = []
check = checker(CHECKS)


# ----------------------------------------------------------------------------- ground truth


def frac_inv(m):
    """Gauss-Jordan inverse over the rationals (the matrices here are positive definite)."""
    n = len(m)
    a = [list(r) + [Fraction(int(i == j)) for j in range(n)] for i, r in enumerate(m)]
    for c in range(n):
        piv = next(r for r in range(c, n) if a[r][c] != 0)
        a[c], a[piv] = a[piv], a[c]
        d = a[c][c]
        a[c] = [v / d for v in a[c]]
        for r in range(n):
            if r != c and a[r][c] != 0:
                f = a[r][c]
                a[r] = [x - f * y for x, y in zip(a[r], a[c], strict=True)]
    return [r[n:] for r in a]


@dataclass
class Truth:
    codes: np.ndarray  # int8
    scales: np.ndarray  # float64 (rows, n_groups)
    q: np.ndarray  # float64 (rows, cols)
    margin: float  # smallest distance of any rounding decision from a tie


def truth(w, x, bits, gs, percdamp, actorder, **flags):
    """The procedure of the task, exactly. `flags` switch on one wrong variant each, so that the
    grader can insist that a test case tells the right answer from that variant."""
    rows, cols = w.shape
    n = x.shape[0]
    qmax = 2 ** (bits - 1) - 1
    gs = cols if gs == -1 else gs
    xf = [[Fraction(float(v)) for v in r] for r in x]
    h = [
        [Fraction(2, n) * sum(xf[k][i] * xf[k][j] for k in range(n)) for j in range(cols)]
        for i in range(cols)
    ]
    live = [h[j][j] for j in range(cols)]
    wf = [[Fraction(float(v)) for v in r] for r in w]
    raw_mean = sum(live) / cols
    for j in range(cols):
        if live[j] == 0:
            h[j][j] = Fraction(1)
            if not flags.get("dead_kept"):
                for r in range(rows):
                    wf[r][j] = Fraction(0)
    after_fix = [h[j][j] for j in range(cols)]  # dead columns now read 1; damping adds one constant
    mean = raw_mean if flags.get("damp_raw") else sum(after_fix) / cols
    for j in range(cols):
        h[j][j] += Fraction(float(percdamp)) * mean
    if actorder:
        sign = -1 if flags.get("reverse_ties") else 1
        key = after_fix if flags.get("key_after_dead_fix") else live
        order = sorted(range(cols), key=lambda j: (-key[j], sign * j))
    else:
        order = list(range(cols))
    rank = {c: p for p, c in enumerate(order)}
    group_of = [(rank[j] if flags.get("permuted_groups") else j) // gs for j in range(cols)]
    ng = -(-cols // gs)
    start = [list(r) for r in wf]  # weights after the dead fix, before any feedback
    scales = [[None] * ng for _ in range(rows)]
    codes = [[0] * cols for _ in range(rows)]
    qm = [[Fraction(0)] * cols for _ in range(rows)]
    margin = Fraction(1)
    stale = (
        frac_inv([[h[a][b] for b in order] for a in order]) if flags.get("stale_inverse") else None
    )
    remaining = list(order)
    for c in order:
        if stale is None:
            hinv = frac_inv([[h[a][b] for b in remaining] for a in remaining])
            i = remaining.index(c)
        else:
            hinv, i = stale, rank[c]
        g = group_of[c]
        for r in range(rows):
            if scales[r][g] is None:
                members = [j for j in range(cols) if group_of[j] == g]
                src = start if flags.get("static_scales") else wf
                amax = max(abs(src[r][j]) for j in members)
                scales[r][g] = amax / qmax if amax > 0 else Fraction(1)
            s = scales[r][g]
            v = wf[r][c] / s
            code = round(v)  # a Fraction rounds half to even
            margin = min(margin, abs(abs(v - (v.numerator // v.denominator)) - Fraction(1, 2)))
            if not flags.get("no_clip"):
                code = max(-qmax, min(qmax, code))
            codes[r][c] = code
            qm[r][c] = code * s
            e = wf[r][c] - code * s
            for j in remaining:
                if j != c and not flags.get("no_feedback"):
                    k = remaining.index(j) if stale is None else rank[j]
                    wf[r][j] -= e * hinv[i][k] / hinv[i][i]
        remaining = [j for j in remaining if j != c]
    sc = np.array([[float(v) for v in r] for r in scales], dtype=np.float64)
    q = np.array([[float(v) for v in r] for r in qm], dtype=np.float64)
    return Truth(np.array(codes, dtype=np.int8), sc, q, float(margin))


def differs(a: Truth, b: Truth) -> bool:
    return not np.array_equal(a.codes, b.codes) or bool(np.abs(a.q - b.q).max() > 1e-6)


def find_case(seed, build, flags=(), tries=120, accept=None):
    """Draw cases until one has a safe margin and every wrong variant in `flags` gives another
    answer. Deterministic for a seed; a grader that cannot find one is a bug, not a solver fault."""
    g = rng(seed)
    for _ in range(tries):
        w, x, kw = build(g)
        if accept is not None and not accept(w, x):
            continue
        base = truth(w, x, **kw)
        if base.margin < 1e-4:
            continue
        if all(differs(base, truth(w, x, **kw, **{f: True})) for f in flags):
            return w, x, kw, base
    raise RuntimeError("grader could not build a sensitive case")


def corr_x(g, n, cols, dead=()):
    """Small dyadic calibration data with correlated neighbouring columns."""
    x = np.round(g.normal(size=(n, cols)) * 4) / 4
    for j in range(1, cols):
        if g.random() < 0.7:
            x[:, j] = x[:, j - 1] + np.round(g.normal(size=n) * 2) / 4
    x[:, list(dead)] = 0.0
    return x


def call(sol, w, x, bits, gs, p=0.01, act=False):
    out = sol.gptq_quantize(w.copy(), x.copy(), bits, gs, p, act)
    if type(out) is not tuple or len(out) != 3:
        raise AssertionError("gptq_quantize must return the tuple (codes, scales, Q)")
    rows, cols = w.shape
    ng = -(-cols // (cols if gs == -1 else gs))
    return (
        is_array(out[0], (rows, cols), np.int8, "codes"),
        is_array(out[1], (rows, ng), np.float64, "scales"),
        is_array(out[2], (rows, cols), np.float64, "Q"),
    )


def agree(got, want: Truth, label=""):
    codes, scales, q = got
    exact_equal(codes, want.codes, f"codes {label}")
    close(scales, want.scales, rtol=1e-9, name=f"scales {label}")
    close(q, want.q, rtol=1e-9, atol=1e-12, name=f"Q {label}")


# ----------------------------------------------------------------------------- the checks


@check(
    req="R3", proves="ordinary correlated data, one group per row, no dead columns", obvious=True
)
def basic_matches_exact_run(sol):
    def build(g):
        return (
            g.normal(size=(4, 5)),
            corr_x(g, 6, 5),
            {"bits": 4, "gs": -1, "percdamp": 0.01, "actorder": False},
        )

    # The instance must be one where the feedback changes the codes, or round to nearest would pass.
    w, x, kw, want = find_case(1, build, flags=("no_feedback",))
    agree(call(sol, w, x, kw["bits"], kw["gs"], kw["percdamp"]), want)


@check(req="R3", proves="the inverse is of the REMAINING columns at every step, over 8 columns")
def inverse_is_updated_at_every_step(sol):
    def build(g):
        return (
            g.normal(size=(3, 8)),
            corr_x(g, 5, 8),
            {"bits": 3, "gs": 4, "percdamp": 1 / 32, "actorder": False},
        )

    w, x, kw, want = find_case(2, build, flags=("stale_inverse",))
    agree(call(sol, w, x, kw["bits"], kw["gs"], kw["percdamp"]), want)


@check(req="R6", proves="a hand-checked 3-column problem, exact codes and values")
def hand_checkable_three_columns(sol):
    # n = 2, X = [[-2, -1, -1], [1, 1, 2]], so H = 2/2 * X^T X = [[5, 3, 4], [3, 2, 3], [4, 3, 5]].
    # mean diag = 12 / 3 = 4, percdamp 0.25 gives damp = 1, Hd = [[6, 3, 4], [3, 3, 3], [4, 3, 6]].
    # det Hd = 24 and Hd^-1 = 1/24 * [[9, -6, -3], [-6, 20, -6], [-3, -6, 9]].
    # W = [-2.375, 2.625, 3.0], bits = 3 (qmax 3), one group: scale = 3.0 / 3 = 1.
    # Column 0: code rint(-2.375) = -2, e = -0.375. Updates (Hinv[0, j] / Hinv[0, 0]):
    #           w1 -= e * (-6/9) -> 2.625 - 0.25 = 2.375, w2 -= e * (-3/9) -> 3.0 - 0.125 = 2.875.
    # Column 1: Hd restricted to {1, 2} = [[3, 3], [3, 6]], inverse 1/9 * [[6, -3], [-3, 3]].
    #           code rint(2.375) = 2, e = 0.375, w2 -= e * (-3/6) -> 2.875 + 0.1875 = 3.0625.
    # Column 2: code clip(rint(3.0625), -3, 3) = 3. Codes (-2, 2, 3); round to nearest: (-2, 3, 3).
    # Output error X (W - Q) = [0.125, 0.25], squared norm 0.078125 (round to nearest: 1.828125).
    x = np.array([[-2.0, -1.0, -1.0], [1.0, 1.0, 2.0]])
    w = np.array([[-2.375, 2.625, 3.0]])
    codes, scales, q = call(sol, w, x, 3, -1, 0.25, False)
    exact_equal(codes, np.array([[-2, 2, 3]], dtype=np.int8))
    close(scales, np.array([[1.0]]), rtol=1e-12, name="scales")
    close(q, np.array([[-2.0, 2.0, 3.0]]), atol=1e-12, name="Q")
    err = x @ (w - q).T
    close(float((err**2).sum()), 0.078125, rtol=1e-9, name="output error")


_BRUTE = [  # (X, W, percdamp): 3 columns, 2 rows, GPTQ is the unique grid optimum in every row
    ([[-2, 2, 2], [-1, 1, 0], [2, 0, -2]], [[3, -0.75, -1.5], [2.25, -0.5, 3]], 0.25),
    ([[-1, 0, 2], [-2, 2, 1], [1, 0, 1]], [[-2.125, 0.5, -3], [1.75, -0.625, -3]], 0.125),
    ([[2, -1, -1], [1, 2, 0]], [[-1.625, -3, 0.625], [0.125, 3, 1.5]], 0.5),
    ([[-2, -1, 0], [0, 1, -1], [-2, -1, 1]], [[2.375, 0.5, 3], [-3, -1.625, -0.5]], 0.25),
]


@check(req="R6", proves="four 3-column problems where the answer is the enumerated grid optimum")
def reaches_the_grid_optimum(sol):
    grid = np.array(list(itertools.product(range(-3, 4), repeat=3)), dtype=np.float64)
    for k, (xs, ws, p) in enumerate(_BRUTE):
        x, w = np.array(xs, dtype=np.float64), np.array(ws, dtype=np.float64)
        codes, scales, q = call(sol, w, x, 3, -1, p, False)
        for r in range(2):
            # Every row holds one entry of magnitude 3, so its scale is exactly 1 and the grid is Z.
            close(scales[r], np.array([1.0]), rtol=1e-12, name=f"scale of row {r}")
            d = w[r] - grid
            err = np.einsum("gk,gk->g", d @ (x.T @ x), d)
            best = int(np.argmin(err))
            assert np.sort(err)[1] - err[best] > 1e-9, "grader bug: the optimum is not unique"
            exact_equal(
                codes[r].astype(np.int64), grid[best].astype(np.int64), f"instance {k} row {r}"
            )
        close(q, codes.astype(np.float64), atol=1e-12, name="Q")


def _rtn(w, bits, gs):
    qmax = 2 ** (bits - 1) - 1
    q = np.empty_like(w)
    for a in range(0, w.shape[1], gs):
        blk = w[:, a : a + gs]
        s = np.abs(blk).max(axis=1, keepdims=True) / qmax
        q[:, a : a + gs] = np.clip(np.rint(blk / s), -qmax, qmax) * s
    return q


def _families(g, n=192, cols=48):
    out = {}
    out["lowrank"] = g.normal(size=(n, 4)) @ g.normal(size=(4, cols)) + 0.1 * g.normal(
        size=(n, cols)
    )
    e = g.normal(size=(n, cols))
    ar = np.zeros((n, cols))
    ar[:, 0] = e[:, 0]
    for j in range(1, cols):
        ar[:, j] = 0.95 * ar[:, j - 1] + np.sqrt(1 - 0.95**2) * e[:, j]
    out["ar1"] = ar
    out["blocks"] = np.repeat(g.normal(size=(n, cols // 8)), 8, axis=1) + 0.15 * g.normal(
        size=(n, cols)
    )
    z = g.normal(size=(n, cols))
    z[:, 1::2] = z[:, ::2] + 0.1 * g.normal(size=(n, cols // 2))
    out["pairs"] = z * np.exp(g.normal(size=cols))
    return out


@check(req="R5", proves="the output error beats round to nearest by a margin on correlated inputs")
def beats_round_to_nearest(sol):
    # Not a statistical test: the data are fixed by the seed. Over offsets 0 to 19 the reference
    # reaches at most 0.45 of the round-to-nearest error on the first three families (limit 0.55),
    # 0.89 on the fourth without act-order (limit 1.0) and 0.68 with it (limit 0.8). Half-right
    # versions (a wrong diagonal term, propagation with H) sit above those limits.
    g = rng(5)
    w = g.normal(size=(24, 48))
    for name, x in _families(g).items():
        base = float(np.linalg.norm(x @ (w - _rtn(w, 3, 16)).T))
        for act in (False, True):
            _, _, q = call(sol, w, x, 3, 16, 0.01, act)
            ratio = float(np.linalg.norm(x @ (w - q).T)) / base
            limit = 0.55 if name != "pairs" else (0.8 if act else 1.0)
            assert ratio < limit, (
                f"{name}, actorder={act}: error is {ratio:.3f} of round to nearest"
            )


@check(req="R1", proves="dead columns are zeroed and the damping mean includes their 1.0 entries")
def dead_columns_and_damping_mean(sol):
    def build(g):
        x = corr_x(g, 6, 7, dead=(0, 3, 6))
        return g.normal(size=(3, 7)), x, {"bits": 3, "gs": 3, "percdamp": 0.25, "actorder": False}

    w, x, kw, want = find_case(6, build, flags=("damp_raw", "dead_kept"))
    got = call(sol, w, x, kw["bits"], kw["gs"], kw["percdamp"])
    agree(got, want)
    for j in (0, 3, 6):
        assert (got[0][:, j] == 0).all(), f"dead column {j} has non-zero codes"
        assert (got[2][:, j] == 0).all(), f"dead column {j} has a non-zero dequantised value"


@check(
    req="R1", proves="fewer samples than columns, and X all zero, both run and match the exact run"
)
def rank_deficient_and_all_dead(sol):
    g = rng(7)
    x1 = np.round(g.normal(size=(1, 5)) * 4) / 4  # one sample: H has rank 1
    w1 = g.normal(size=(3, 5))
    want1 = truth(w1, x1, 4, 5, 1 / 16, False)
    assert want1.margin > 1e-4
    agree(call(sol, w1, x1, 4, 5, 1 / 16), want1, "one sample")
    x0, w0 = np.zeros((3, 4)), g.normal(size=(2, 4))
    codes, scales, q = call(sol, w0, x0, 3, 2, 0.01, False)
    assert (codes == 0).all()
    assert (q == 0).all()
    close(scales, np.ones((2, 2)), atol=0.0, name="scales of all-zero groups")


@check(req="R2", proves="group scales come from the error-updated weights, not the original ones")
def group_scales_use_updated_weights(sol):
    def build(g):
        return (
            g.normal(size=(4, 6)),
            corr_x(g, 6, 6),
            {"bits": 3, "gs": 2, "percdamp": 1 / 16, "actorder": False},
        )

    w, x, kw, want = find_case(8, build, flags=("static_scales",))
    agree(call(sol, w, x, kw["bits"], kw["gs"], kw["percdamp"]), want)


@check(
    req="R2", proves="ragged last group, group_size -1, larger than cols, and one column per group"
)
def group_sizes(sol):
    g = rng(9)
    x = corr_x(g, 6, 8)
    w = g.normal(size=(2, 8))
    for gs in (3, -1, 100, 1):
        want = truth(w, x, 3, gs, 1 / 16, False)
        for _ in range(40):  # redraw the weights until every decision is safe
            if want.margin > 1e-4:
                break
            w = g.normal(size=(2, 8))
            want = truth(w, x, 3, gs, 1 / 16, False)
        agree(call(sol, w, x, 3, gs, 1 / 16), want, f"group_size {gs}")
    # the smallest legal shapes: one row, one column, one sample
    for rows, cols, n in ((1, 3, 4), (2, 1, 4), (1, 1, 1)):
        for _ in range(40):
            w, x = g.normal(size=(rows, cols)), np.ones((n, cols)) + corr_x(g, n, cols)
            want = truth(w, x, 3, -1, 1 / 16, False)
            if want.margin > 1e-4:
                break
        agree(call(sol, w, x, 3, -1, 1 / 16), want, f"shape {rows, cols, n}")


@check(
    req="R4",
    proves="act-order: decreasing diagonal, groups by original index, output unpermuted",
)
def actorder_matches_exact_run(sol):
    def build(g):
        x = corr_x(g, 6, 7) * np.array([1, 0.5, 2, 4, 0.25, 2, 3.0])
        return g.normal(size=(3, 7)), x, {"bits": 3, "gs": 3, "percdamp": 1 / 16, "actorder": True}

    def well_separated(w, x):  # no two diagonal entries within float noise of each other
        d = np.sort(np.diag(x.T @ x))
        return bool((np.diff(d) > 1e-3 * d[1:]).all())

    w, x, kw, want = find_case(10, build, flags=("permuted_groups",), accept=well_separated)
    assert list(np.argsort(-np.diag(x.T @ x), kind="stable")) != list(range(7))
    agree(call(sol, w, x, kw["bits"], kw["gs"], kw["percdamp"], True), want)


@check(req="R4", proves="act-order keys come from H before the dead fix, so dead columns go last")
def actorder_with_dead_columns(sol):
    # Column scales are powers of two, so the data stay dyadic. Several live diagonals sit below 1,
    # which is where a key taken after the dead fix (dead columns read 1.0, and damping adds one
    # constant to every key) would put a dead column in front of them. A dead column has no
    # coupling, so it only matters through when its group's scale is fixed: groups of 2 make that
    # visible, and the exact run is required to tell the two orders apart.
    col_scale = np.array([0.25, 0.5, 2, 1, 0.5, 4, 0.25])
    dead = (0, 3, 6)

    def build(g):
        x = corr_x(g, 6, 7, dead=dead) * col_scale
        return g.normal(size=(3, 7)), x, {"bits": 3, "gs": 2, "percdamp": 1 / 16, "actorder": True}

    def well_separated(w, x):  # live diagonals apart from each other and from the dead fix value 1
        d = np.array([2 * (x[:, j] @ x[:, j]) / 6 for j in range(7) if j not in dead])
        s = np.sort(d)
        return bool((np.diff(s) > 1e-3 * s[1:]).all() and (np.abs(d - 1.0) > 1e-3).all())

    w, x, kw, want = find_case(21, build, flags=("key_after_dead_fix",), accept=well_separated)
    h_diag = 2 * np.diag(x.T @ x) / 6
    assert (h_diag[list(dead)] == 0).all()
    assert ((h_diag < 1) & (h_diag > 0)).any()
    got = call(sol, w, x, kw["bits"], kw["gs"], kw["percdamp"], True)
    agree(got, want)
    for j in dead:
        assert (got[0][:, j] == 0).all(), f"dead column {j} has non-zero codes"


@check(req="R4", proves="equal diagonal entries are processed in increasing index order")
def actorder_ties_keep_index_order(sol):
    # n = 8 and integer data make 2/n and every product exact, so the tied diagonal entries are
    # bit-identical however a solution orders the floating point operations.
    u = np.array([1.0, -2.0, 2.0, 0.0, 1.0, -1.0, 2.0, -1.0])  # sum of squares 16
    v = np.array([1.0, 1.0, -1.0, 1.0, -2.0, 0.0, 1.0, 0.0])  # sum of squares 9
    t = np.array([1.0, -1.0, 1.0, -1.0, 0.0, 0.0, 0.0, 0.0])  # sum of squares 4
    # 6 columns tie in two groups of three. 18 columns tie in three groups of six: NumPy's default
    # argsort is an insertion sort, which happens to be stable, up to 16 elements, and an unstable
    # introsort or SIMD sort beyond that, so only the larger case separates a missing kind="stable".
    for seed, n_cols, vecs in ((11, 6, (u, v)), (12, 18, (u, v, t))):

        def build(g, n_cols=n_cols, vecs=vecs):
            x = np.stack([g.permutation(vecs[j % len(vecs)]) for j in range(n_cols)], axis=1)
            rows = 3 if n_cols == 6 else 2
            return (
                g.normal(size=(rows, n_cols)),
                x,
                {
                    "bits": 3,
                    "gs": -1,
                    "percdamp": 1 / 16,
                    "actorder": True,
                },
            )

        w, x, kw, want = find_case(seed, build, flags=("reverse_ties",))
        d = np.diag(x.T @ x)
        for k in range(len(vecs)):  # columns k, k + len(vecs), ... tie bit for bit
            tied = d[k :: len(vecs)]
            assert (tied == tied[0]).all()
        assert len(set(d.tolist())) == len(vecs)
        agree(
            call(sol, w, x, kw["bits"], kw["gs"], kw["percdamp"], True), want, f"{n_cols} columns"
        )


@check(
    req="R2",
    proves="every bit width: codes on the symmetric grid, Q is exactly codes times scale; clipping",
)
def grid_and_clipping(sol):
    g = rng(12)
    x = corr_x(g, 30, 10)
    w = g.normal(size=(4, 10))
    for bits in range(2, 9):
        qmax = 2 ** (bits - 1) - 1
        codes, scales, q = call(sol, w, x, bits, 4, 0.01, bits % 2 == 0)
        assert int(codes.min()) >= -qmax, f"bits={bits}: code below the grid"
        assert int(codes.max()) <= qmax, f"bits={bits}: code above the grid"
        expanded = np.repeat(scales, 4, axis=1)[:, :10]
        exact_equal(q, codes.astype(np.float64) * expanded, f"Q for bits={bits}")

    def build(gen):
        return (
            gen.normal(size=(4, 6)),
            corr_x(gen, 8, 6),
            {"bits": 2, "gs": -1, "percdamp": 1 / 16, "actorder": False},
        )

    w, x, kw, want = find_case(13, build, flags=("no_clip",))
    agree(call(sol, w, x, kw["bits"], kw["gs"], kw["percdamp"]), want, "bits=2")


@check(req="R7", proves="bad types and values raise, inputs are untouched, float32 equals float64")
def validation_and_purity(sol):
    g = rng(14)
    w = g.normal(size=(3, 4))
    x = g.normal(size=(5, 4))
    f = sol.gptq_quantize
    raises(TypeError, f, w.tolist(), x, 4, 2)
    raises(TypeError, f, w, x.astype(np.int64), 4, 2)
    raises(TypeError, f, w, x, 4.0, 2)
    raises(TypeError, f, w, x, True, 2)  # a bool is not an int here: bits, group_size, percdamp
    raises(TypeError, f, w, x, 4, True)
    raises(TypeError, f, w, x, 4, 2, True)
    raises(TypeError, f, w, x, 4, 2.0)
    raises(TypeError, f, w, x, 4, 2, "0.01")
    raises(TypeError, f, w, x, 4, 2, 0.01, 1)
    for bad_bits in (1, 9, 0, -4):
        raises(ValueError, f, w, x, bad_bits, 2)
    for bad_gs in (0, -2):
        raises(ValueError, f, w, x, 4, bad_gs)
    for bad_p in (0.0, -0.01, float("nan"), float("inf")):
        raises(ValueError, f, w, x, 4, 2, bad_p)
    raises(ValueError, f, w[0], x, 4, 2)
    raises(ValueError, f, w, x[:, :3], 4, 2)
    raises(ValueError, f, w, x[:0], 4, 2)
    raises(ValueError, f, w[:0], x, 4, 2)
    bad = x.copy()
    bad[1, 1] = np.nan
    raises(ValueError, f, w, bad, 4, 2)
    bad = w.copy()
    bad[0, 0] = np.inf
    raises(ValueError, f, bad, x, 4, 2)
    w0, x0 = w.copy(), x.copy()
    for act in (False, True):
        sol.gptq_quantize(w, x, 4, 2, 0.01, act)
    exact_equal(w, w0, "W was modified")
    exact_equal(x, x0, "X was modified")
    w32, x32 = w.astype(np.float32), x.astype(np.float32)
    a = call(sol, w32, x32, 4, 2, 0.01, True)
    b = call(sol, w32.astype(np.float64), x32.astype(np.float64), 4, 2, 0.01, True)
    exact_equal(a[0], b[0])
    close(a[2], b[2], rtol=1e-9, atol=1e-12, name="float32 Q")
    assert w32.dtype == np.float32
    assert x32.dtype == np.float32
