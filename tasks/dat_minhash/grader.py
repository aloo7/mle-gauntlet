"""Ground truth for MinHash + LSH: everything is recomputed with Python integers and brute force.

The specification pins every number (blake2b hashes, the hash family, the banding rule), so the
whole pipeline is deterministic and one independent implementation, `t_*` below, is enough to say
exactly what a correct solution returns. It is written with plain loops and unbounded integers so
that it shares no arithmetic trick with any solution: no limbs, no sorting, no union-find tree.
"""

import random
import sys
import time
import unicodedata
from collections import Counter
from hashlib import blake2b
from math import inf, sqrt

import numpy as np

from gauntlet import Check, checker, exact_equal, expect, is_array, is_number, raises, rng

CHECKS: list[Check] = []
check = checker(CHECKS)

P = 2**61 - 1

# ------------------------------------------------------------------------ independent truth


def t_blake(text):
    return int.from_bytes(blake2b(text.encode("utf-8"), digest_size=8).digest(), "little")


def t_normalise(text):
    """NFKC, casefold, then split on whitespace by hand (not str.split) and join with one space."""
    s = unicodedata.normalize("NFKC", text).casefold()
    words, cur = [], []
    for ch in s:
        if ch.isspace():
            if cur:
                words.append("".join(cur))
                cur = []
        else:
            cur.append(ch)
    if cur:
        words.append("".join(cur))
    return " ".join(words)


def t_shingles(text, k):
    s = t_normalise(text)
    if not s:
        return []
    grams = {s} if len(s) < k else {s[i : i + k] for i in range(len(s) - k + 1)}
    return sorted({t_blake(g) % P for g in grams})


def t_params(m, seed):
    a = [1 + t_blake(f"a:{seed}:{j}") % (P - 1) for j in range(m)]
    b = [t_blake(f"b:{seed}:{j}") % P for j in range(m)]
    return a, b


def t_minhash(xs, a, b):
    xs = [int(x) for x in xs]
    return [
        min(((int(aj) * x + int(bj)) % P for x in xs), default=P)
        for aj, bj in zip(a, b, strict=True)
    ]


def t_choose(threshold, m):
    """Best (bands, rows) by brute force, and the gap to the runner-up (0.0 for an exact tie)."""
    scored = []
    for r in range(1, m + 1):
        for b in range(1, m // r + 1):
            if 4 * b * r >= 3 * m:
                scored.append((abs((1 / b) ** (1 / r) - threshold), -b * r, r, b))
    scored.sort()
    gap = scored[1][0] - scored[0][0] if len(scored) > 1 else inf
    return (scored[0][3], scored[0][2]), gap


def t_candidates(sigs, bands, rows):
    out = []
    for i in range(len(sigs)):
        for j in range(i + 1, len(sigs)):
            for t in range(bands):
                if sigs[i][t * rows : (t + 1) * rows] == sigs[j][t * rows : (t + 1) * rows]:
                    out.append((i, j))
                    break
    return out


def t_clusters(n, pairs):
    adj = {}
    for i, j, _ in pairs:
        adj.setdefault(i, []).append(j)
        adj.setdefault(j, []).append(i)
    seen, out = set(), []
    for start in range(n):
        if start in seen or start not in adj:
            continue
        stack, comp = [start], []
        seen.add(start)
        while stack:
            v = stack.pop()
            comp.append(v)
            for w in adj[v]:
                if w not in seen:
                    seen.add(w)
                    stack.append(w)
        out.append(sorted(comp))
    return sorted(out, key=lambda c: c[0])


def t_pipeline(docs, threshold, m, k, seed):
    """The expected near_duplicates result, and the intermediate facts a spy should see."""
    a, b = t_params(m, seed)
    kept, sets, sigs = [], [], []
    for i, d in enumerate(docs):
        s = t_shingles(d, k)
        if s:
            kept.append(i)
            sets.append(frozenset(s))
            sigs.append(t_minhash(s, a, b))
    (bands, rows), _ = t_choose(threshold, m)
    cands = t_candidates(sigs, bands, rows)
    pairs = []
    for u, v in cands:
        jac = len(sets[u] & sets[v]) / len(sets[u] | sets[v])
        if jac >= threshold:
            pairs.append((kept[u], kept[v], jac))
    pairs.sort()
    want = {"pairs": pairs, "clusters": t_clusters(len(docs), pairs), "n_candidates": len(cands)}
    return want, {"sets": sets, "sigs": sigs, "cands": cands, "bands": bands, "rows": rows}


# ------------------------------------------------------------------------------- fixtures

WORDS = [
    "river",
    "stone",
    "market",
    "lantern",
    "copper",
    "garden",
    "window",
    "ember",
    "harbor",
    "violin",
    "meadow",
    "quartz",
    "thunder",
    "basket",
    "orchid",
    "silver",
    "compass",
    "anchor",
    "velvet",
    "saddle",
    "pepper",
    "marble",
    "timber",
    "falcon",
    "cobalt",
    "ginger",
    "hollow",
    "island",
    "jigsaw",
    "kettle",
    "lagoon",
    "mosaic",
    "nettle",
    "oyster",
    "pillar",
    "quiver",
    "ribbon",
    "sparrow",
    "tunnel",
    "umber",
    "walnut",
    "yonder",
    "zephyr",
    "bramble",
    "cinder",
    "dagger",
    "fennel",
    "glacier",
]


def sentence(r, n_words=16):
    return " ".join(WORDS[i] for i in r.integers(0, len(WORDS), n_words))


def corpus(r):
    """Eight unrelated sentences plus planted relatives, empties and tiny documents, shuffled."""
    base = [sentence(r) for _ in range(8)]
    words = base[1].split()
    words[3] = "zebra"
    edited_one = " ".join(words)
    words = base[2].split()
    words[2], words[9] = "pelican", "quasar"
    edited_two = " ".join(words)
    words = base[5].split()
    shortened = " ".join(words[:10])
    docs = [
        *base,
        edited_one,
        edited_two,
        shortened,
        base[3],  # exact duplicate
        "  " + base[4].upper().replace(" ", " \t ") + "\n",  # same after normalisation
        "Straße of " + base[6],
        "STRASSE of " + base[6],
        "",
        "   \t",
        "ok",
        "Ｏｋ",  # fullwidth: the same as "ok" after NFKC
        "o",
    ]
    return [docs[i] for i in r.permutation(len(docs))]


def readonly(arr):
    out = np.array(arr, copy=True)
    out.setflags(write=False)
    return out


def u64(values):
    return np.array([int(v) for v in values], dtype=np.uint64)


def as_frozen(x):
    return frozenset(x.tolist()) if isinstance(x, np.ndarray) else frozenset(int(v) for v in x)


class Spy:
    """Record the calls near_duplicates makes to the module-level functions, then restore them."""

    def __init__(self, sol, candidates=None, jaccard=None):
        self.sol, self.cp_calls, self.ej_calls = sol, [], []
        self.fake_candidates, self.fake_jaccard = candidates, jaccard

    def __enter__(self):
        sol = self.sol
        self.orig = (sol.candidate_pairs, sol.exact_jaccard)

        def cp(sigs, bands, rows):
            self.cp_calls.append((np.array(sigs, copy=True), bands, rows))
            if self.fake_candidates is not None:
                return self.fake_candidates(len(sigs))
            return self.orig[0](sigs, bands, rows)

        def ej(x, y):
            self.ej_calls.append((as_frozen(x), as_frozen(y)))
            if self.fake_jaccard is not None:
                return self.fake_jaccard
            return self.orig[1](x, y)

        sol.candidate_pairs, sol.exact_jaccard = cp, ej
        return self

    def __exit__(self, *exc):
        self.sol.candidate_pairs, self.sol.exact_jaccard = self.orig


# ---------------------------------------------------------------------------------- R1


@check(
    req="R1",
    proves="ordinary text hashes to the blake2b shingle set, sorted and unique",
    obvious=True,
)
def plain_shingles_match_truth(sol):
    expect(
        type(sol.MERSENNE_P) is int and sol.MERSENNE_P == P, "MERSENNE_P must be the int 2**61 - 1"
    )
    for text, k in [
        ("the quick brown fox jumps", 3),
        ("the quick brown fox jumps", 5),
        ("abababab", 2),
        ("mississippi", 4),
        ("aaaa", 2),
    ]:
        got = is_array(sol.shingle_hashes(text, k), None, np.uint64, f"shingles({text!r}, {k})")
        expect(got.ndim == 1, "shingle_hashes must return a one-dimensional array")
        exact_equal(got, u64(t_shingles(text, k)), f"shingles({text!r}, {k})")


@check(
    req="R1", proves="NFKC, casefold, whitespace, short and empty documents follow the stated rules"
)
def normalisation_and_short_docs(sol):
    cases = [
        ("Ｈｅｌｌｏ　ＷＯＲＬＤ", "hello world"),
        ("ﬁnance", "finance"),
        ("Straße", "strasse"),
        ("STRASSE", "strasse"),
        ("ᴬBC", "abc"),  # NFKC gives "A", then casefold gives "a"; casefold first would leave "A"
        ("a\tb\n\n c", "a b c"),
        ("  lead and trail  ", "lead and trail"),
        ("x y z　w", "x y z w"),
        ("p\x85q\x1cr s", "p q r s"),
        ("éx", "éx"),  # a combining accent composes into one character
    ]
    for raw, canon in cases:
        expect(t_normalise(raw) == canon, f"grader self-check on {raw!r}")
        for k in (2, 3):
            exact_equal(sol.shingle_hashes(raw, k), u64(t_shingles(raw, k)), f"{raw!r}, k={k}")
    for text in ("ab", "é", "A  B", "x", "Ab\t", "\u200b", "abc"):
        for k in (3, 5, 50):  # at or below k characters: one shingle, the whole normalised string
            got = sol.shingle_hashes(text, k)
            exact_equal(got, u64(t_shingles(text, k)), f"short {text!r}, k={k}")
            expect(len(got) == 1, f"{text!r} with k={k} has exactly one shingle")
    for text in ("", " ", "\t\n", "　  "):
        got = is_array(sol.shingle_hashes(text, 3), (0,), np.uint64, f"empty {text!r}")
        expect(got.size == 0, "no shingles")
    # Characters, not UTF-16 units or bytes: three emoji and k=2 make one distinct shingle.
    exact_equal(sol.shingle_hashes("\U0001f600" * 3, 2), u64(t_shingles("\U0001f600" * 3, 2)))
    exact_equal(sol.shingle_hashes("a\U0001f600b", 2), u64(t_shingles("a\U0001f600b", 2)))
    exact_equal(sol.shingle_hashes("hello", 1), u64(t_shingles("hello", 1)))


# ---------------------------------------------------------------------------------- R2

SPECIAL = [0, 1, 2, 2**31, 2**32 - 1, 2**32, 2**32 + 1, 2**60, P - 2, P - 1]


@check(req="R2", proves="minhash is exact modulo 2**61 - 1 even where a*x overflows uint64")
def minhash_is_exact_mod_p(sol):
    r = rng(3)
    for trial in range(4):
        xs = [*SPECIAL, *r.integers(0, P, 30, dtype=np.uint64).tolist()]
        xs = [xs[i] for i in r.permutation(len(xs))] + xs[:8]  # unsorted, with repeats
        a = [*SPECIAL[1:], *r.integers(1, P, 11, dtype=np.uint64).tolist()]
        b = [*SPECIAL, *r.integers(0, P, 10, dtype=np.uint64).tolist()]
        want = u64(t_minhash(xs, a, b))
        got = is_array(sol.minhash(u64(xs), u64(a), u64(b)), (20,), np.uint64, f"trial {trial}")
        exact_equal(got, want, f"minhash trial {trial}")
        if trial == 0:  # other integer dtypes are accepted as input
            exact_equal(sol.minhash(np.array(xs, dtype=np.int64), u64(a), u64(b)), want, "int64 in")
            small = [x for x in xs if x < 2**32]
            exact_equal(
                sol.minhash(np.array(small, dtype=np.uint32), u64(a), u64(b)),
                u64(t_minhash(small, a, b)),
                "uint32 in",
            )
    # The value p itself is not a residue: a*1 + (p-1) = p must come out as 0.
    got = sol.minhash(u64([1]), u64([1, P - 1]), u64([P - 1, 1]))
    exact_equal(got, u64([0, 0]), "wrap to zero")
    exact_equal(
        sol.minhash(u64([P - 1]), u64([P - 1]), u64([P - 1])),
        u64(t_minhash([P - 1], [P - 1], [P - 1])),
    )
    for empty in (np.empty(0, dtype=np.uint64), np.empty(0, dtype=np.int64)):
        exact_equal(sol.minhash(empty, u64([5, 6, 7]), u64([1, 2, 3])), u64([P, P, P]), "empty set")


@check(
    req="R2", proves="make_params reproduces the stated blake2b formulas, with ranges and prefixes"
)
def params_follow_the_spec(sol):
    for m, seed in [(1, 0), (7, 3), (128, 0), (64, 2**40), (5, 2**62)]:
        a, b = sol.make_params(m, seed)
        is_array(a, (m,), np.uint64, "a")
        is_array(b, (m,), np.uint64, "b")
        wa, wb = t_params(m, seed)
        exact_equal(a, u64(wa), f"a for ({m}, {seed})")
        exact_equal(b, u64(wb), f"b for ({m}, {seed})")
        expect(bool(np.all(a >= 1)) and bool(np.all(a < P)) and bool(np.all(b < P)), "ranges")
    a9, b9 = sol.make_params(9, 4)
    a5, b5 = sol.make_params(5, 4)
    exact_equal(a9[:5], a5, "a is a prefix as num_perm grows")
    exact_equal(b9[:5], b5, "b is a prefix as num_perm grows")
    expect(not np.array_equal(sol.make_params(9, 5)[0], a9), "different seeds, different a")


# ---------------------------------------------------------------------------------- R3


@check(
    req="R3", proves="no argument is mutated, no output aliases state, no global generator moves"
)
def inputs_untouched_outputs_fresh(sol):
    py_state, np_state = random.getstate(), np.random.get_state()
    text = "some shared text for a cache to remember"
    first = sol.shingle_hashes(text, 4)
    keep = first.copy()
    first[:] = 0  # whatever the caller does to a result must not leak into the next call
    exact_equal(
        sol.shingle_hashes(text, 4), keep, "shingle_hashes after the caller zeroed a result"
    )
    a, b = sol.make_params(16, 5)
    ka, kb = a.copy(), b.copy()
    a[:] = 0
    b[:] = 0
    a, b = sol.make_params(16, 5)
    exact_equal(a, ka, "make_params after the caller zeroed a result")
    exact_equal(b, kb, "make_params after the caller zeroed a result")
    expect(not np.shares_memory(a, b), "a and b must not share memory")

    xs = u64([P - 1, 5, 9, 5, 2**40, 9, 0])  # unsorted, repeated, read-only
    h, ra, rb = readonly(xs), readonly(a), readonly(b)
    sig = sol.minhash(h, ra, rb)
    exact_equal(sig, u64(t_minhash(xs, ka, kb)), "minhash on read-only arrays")
    exact_equal(h, xs, "minhash left its input alone")
    expect(
        not np.shares_memory(sig, h) and not np.shares_memory(sig, ra), "minhash output is fresh"
    )
    exact_equal(
        sol.signature(text, 4, ra, rb), u64(t_minhash(t_shingles(text, 4), ka, kb)), "signature"
    )

    r = rng(5)
    sigs = r.integers(0, 3, (12, 8), dtype=np.uint64)
    ro = readonly(sigs)
    got = sol.candidate_pairs(ro, 4, 2)
    exact_equal(got, t_candidates(sigs.tolist(), 4, 2), "candidate_pairs on read-only input")
    exact_equal(ro, sigs, "candidate_pairs left its input alone")
    est = sol.estimate_jaccard(ro[0], ro[1])
    expect(est == float(np.count_nonzero(sigs[0] == sigs[1])) / 8, "estimate on read-only input")
    sx, sy, fz = {1, 2, 3}, {2, 3, 4}, frozenset({7})
    sol.exact_jaccard(sx, sy)
    sol.exact_jaccard(fz, sx)
    expect(
        sx == {1, 2, 3} and sy == {2, 3, 4} and fz == frozenset({7}), "exact_jaccard kept its sets"
    )
    arr = readonly(u64([4, 4, 2]))
    sol.exact_jaccard(arr, ro[0])
    exact_equal(arr, u64([4, 4, 2]), "exact_jaccard left its array alone")

    docs = ["alpha beta gamma delta epsilon", "alpha beta gamma delta epsilon!", "", "zeta eta"]
    docs_before = list(docs)
    one = sol.near_duplicates(docs, 0.6, num_perm=32, k=3, seed=2)
    two = sol.near_duplicates(docs, 0.6, num_perm=32, k=3, seed=2)
    expect(docs == docs_before, "near_duplicates changed the list it was given")
    exact_equal(two, one, "the same call twice")
    expect(one["clusters"] == [[0, 1]], "the planted pair is found")
    now = np.random.get_state()
    expect(random.getstate() == py_state, "Python's random module was used or reseeded")
    expect(
        now[0] == np_state[0] and now[2:] == np_state[2:] and np.array_equal(now[1], np_state[1]),
        "NumPy's global generator was used or reseeded",
    )


# ---------------------------------------------------------------------------------- R4


@check(
    req="R4",
    proves="estimate_jaccard is the match fraction, unbiased with independent hash functions",
)
def estimator_is_unbiased_and_independent(sol):
    sa = u64([1, 2, 3, 4, 5, 6, 7, 8])
    sb = u64([1, 0, 3, 0, 5, 0, 7, 8])
    got = sol.estimate_jaccard(sa, sb)
    expect(type(got) is float and got == 0.625, f"5 of 8 positions agree, got {got!r}")
    expect(sol.estimate_jaccard(sa, sa) == 1.0, "identical signatures estimate 1.0")
    big, other = u64([P - 1, P - 2, 2**53, 2**53 + 1]), u64([P - 2, P - 1, 2**53 + 1, 2**53])
    expect(sol.estimate_jaccard(big, other) == 0.0, "values that differ by one are different")
    expect(
        sol.estimate_jaccard(u64([5, 6, 7, 8, 9, 1, 2]), u64([5, 0, 7, 0, 9, 0, 2])) == 4 / 7,
        "4 of 7",
    )
    # Statistics. For fixed sets of true Jaccard J and random parameters, every position agrees
    # independently with probability J, so an estimate from m = 128 positions has mean J and
    # variance J(1-J)/m. Over T = 40 parameter sets the mean of the estimates is within
    # 5 standard errors of J (alpha about 6e-7 per J) and their sample standard deviation lies
    # within [0.5, 1.8] times sqrt(J(1-J)/m) (alpha below 1e-4). That second test is what catches
    # hash functions that are correlated with each other: their estimates are still unbiased on
    # average but far too spread out.
    m, trials = 128, 40
    r = rng(61)
    base_seed = int(r.integers(0, 10**9))
    for shared, only in ((4, 3), (12, 2)):  # small unions: correlated functions show clearly
        pool = r.choice(P, size=shared + 2 * only, replace=False).astype(np.uint64)
        set_a, set_b = pool[: shared + only], np.concatenate([pool[:shared], pool[shared + only :]])
        jac = shared / (shared + 2 * only)
        est = []
        for t in range(trials):
            a, b = sol.make_params(m, base_seed + t)
            est.append(sol.estimate_jaccard(sol.minhash(set_a, a, b), sol.minhash(set_b, a, b)))
        est = np.array(est)
        sd = sqrt(jac * (1 - jac) / m)
        expect(abs(est.mean() - jac) <= 5 * sd / sqrt(trials), f"mean {est.mean():.4f} for J={jac}")
        expect(
            0.5 * sd <= est.std(ddof=1) <= 1.8 * sd,
            f"spread {est.std(ddof=1):.4f}, want about {sd:.4f}",
        )


# ---------------------------------------------------------------------------------- R5

GRID_T = [0.1, 0.25, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.99, 1.0]
GRID_M = [1, 2, 3, 20, 64, 100, 127, 128, 200]


@check(
    req="R5", proves="choose_bands minimises the S-curve midpoint error over all b*r in [3m/4, m]"
)
def bands_follow_the_rule(sol):
    tested = 0
    for m in GRID_M:
        for threshold in GRID_T:
            want, gap = t_choose(threshold, m)
            if 0 < gap < 1e-9 or (gap == 0 and threshold != 1.0):
                continue  # a float near-tie: two correct implementations could round differently
            got = sol.choose_bands(threshold, m)
            ok = type(got) is tuple and len(got) == 2 and all(type(v) is int for v in got)
            expect(ok, f"choose_bands must return a tuple of two ints, got {got!r}")
            expect(got == want, f"choose_bands({threshold}, {m}) = {got}, expected {want}")
            tested += 1
    expect(tested > 90, "the grid should be almost fully informative")
    expect(sol.choose_bands(1.0, 128) == (1, 128), "threshold 1: all ties go to the largest b*r")
    expect(sol.choose_bands(1, 8) == (1, 8), "an int threshold of 1 is allowed")


@check(req="R5", proves="exact_jaccard handles duplicates, sets, empties and 61-bit values exactly")
def exact_jaccard_semantics(sol):
    cases = [
        (u64([3, 3, 5, 7, 7, 7]), u64([5, 7, 9, 9])),
        (np.array([2, 3, 4], dtype=np.int64), {1, 2, 3}),
        (frozenset({1, 2}), {2, 3}),
        (np.empty(0, dtype=np.uint64), set()),
        (np.empty(0, dtype=np.uint64), u64([1])),
        (u64([1, 2, 3]), u64([3, 2, 1])),
        (u64([P - 1, P - 2]), u64([P - 2, P - 3])),
        (u64([2**53, 2**53 + 1]), u64([2**53 + 1, 2**53 + 2])),
        ({1, 2, 3, 4}, {1, 2}),
        (u64([1, 2]), u64([3, 4])),
        (u64([9]), u64([9, 9, 9, 9])),
    ]
    for x, y in cases:
        sx = set(x.tolist()) if isinstance(x, np.ndarray) else set(x)
        sy = set(y.tolist()) if isinstance(y, np.ndarray) else set(y)
        want = len(sx & sy) / len(sx | sy) if sx | sy else 0.0
        for left, right in ((x, y), (y, x)):
            got = sol.exact_jaccard(left, right)
            expect(
                type(got) is float, f"exact_jaccard must return a float, got {type(got).__name__}"
            )
            expect(got == want, f"exact_jaccard({x!r}, {y!r}) = {got!r}, expected {want!r}")
    is_number(sol.exact_jaccard(set(), set()), "empty and empty")
    expect(sol.exact_jaccard(set(), set()) == 0.0, "two empty sets have similarity 0.0")


# ---------------------------------------------------------------------------------- R6

SMALL = [0, 1, 2]
# Values chosen to collapse under float64 (the first three, 2**53 and 2**53 + 1, 2**63 and
# 2**63 + 5, 2**64 - 1 and 2**64 - 2) and to use the top bit of uint64.
BIG = [P - 1, P - 2, P - 3, 2**53, 2**53 + 1, 2**63 + 5, 2**64 - 1, 2**64 - 2]
CONFIGS = [(3, 4, 13), (4, 2, 12), (12, 1, 12), (1, 12, 12), (2, 5, 13), (5, 2, 11)]


def planted_sigs(r, bands, rows, m, alphabet, n=24):
    """Random rows over a tiny alphabet, equal ignored columns, and band copies between rows."""
    al = np.array(alphabet, dtype=np.uint64)
    s = al[r.integers(0, len(al), size=(n, m))]
    s[:, bands * rows :] = al[0]  # the ignored tail is equal everywhere: it must not matter
    for _ in range(6):
        i, j = (int(v) for v in r.choice(n, 2, replace=False))
        src, dst = int(r.integers(bands)), int(r.integers(bands))  # dst != src is a cross-band copy
        s[j, dst * rows : (dst + 1) * rows] = s[i, src * rows : (src + 1) * rows]
    return s


@check(req="R6", proves="candidate_pairs is exactly banded equality: no band mixing, no lossy keys")
def candidates_match_brute_force(sol):
    r = rng(9)
    for alphabet in (SMALL, BIG):
        for bands, rows, m in CONFIGS:
            s = planted_sigs(r, bands, rows, m, alphabet)
            want = t_candidates(s.tolist(), bands, rows)
            got = sol.candidate_pairs(s, bands, rows)
            exact_equal(got, want, f"candidates, bands={bands} rows={rows} cols={m}")
            if alphabet is BIG and bands == 3:
                fortran = np.asfortranarray(s)
                exact_equal(sol.candidate_pairs(fortran, bands, rows), want, "Fortran order")
                wide = np.zeros((s.shape[0], 2 * m), dtype=np.uint64)
                wide[:, ::2] = s
                exact_equal(sol.candidate_pairs(wide[:, ::2], bands, rows), want, "strided view")
    same = np.full((40, 6), 7, dtype=np.uint64)
    exact_equal(
        sol.candidate_pairs(same, 3, 2), t_candidates(same.tolist(), 3, 2), "all rows equal"
    )
    exact_equal(sol.candidate_pairs(np.empty((0, 8), dtype=np.uint64), 2, 4), [], "no rows")
    exact_equal(sol.candidate_pairs(np.ones((1, 8), dtype=np.uint64), 2, 4), [], "one row")


@check(
    req="R6",
    proves="candidate_pairs does not compare all pairs: 10000 signatures cost a few Python passes",
    timeout_s=10.0,
)
def candidates_scale_past_all_pairs(sol):
    n, m, bands, rows = 10000, 128, 8, 16
    r = rng(11)
    s = r.integers(0, P, size=(n, m), dtype=np.uint64)
    order = r.permutation(n)[:120]
    want = []
    for q in range(60):  # disjoint planted pairs: whole-row copies and single-band copies
        i, j = int(order[2 * q]), int(order[2 * q + 1])
        if q % 2 == 0:
            s[j] = s[i]
        else:
            t = int(r.integers(bands))
            s[j, t * rows : (t + 1) * rows] = s[i, t * rows : (t + 1) * rows]
        want.append((min(i, j), max(i, j)))
    # The yardstick is machine speed itself: one plain Python pass that cuts every row into its
    # band tuples, the least work an honest dictionary-of-buckets solution does. A solution may
    # spend eight times that. The reference is well below one yardstick; comparing all pairs costs
    # about a hundred, however it is vectorised, so there is a factor of ten on either side.
    yardstick = inf
    for _ in range(2):  # best of two: a busy machine only ever makes a pass slower
        t0 = time.perf_counter()
        cut = [tuple(row[t * rows : (t + 1) * rows]) for row in s.tolist() for t in range(bands)]
        yardstick = min(yardstick, time.perf_counter() - t0)
    limit, times = 8 * yardstick + 0.05, []
    while len(times) < 3 and (not times or (min(times) >= limit and times[-1] < 30 * yardstick)):
        t0 = time.perf_counter()
        got = sol.candidate_pairs(s, bands, rows)  # a slow call is retried, a hopeless one is not
        times.append(time.perf_counter() - t0)
    exact_equal(got, sorted(want), "candidates among 10000 rows")
    expect(len(cut) == n * bands, "grader self-check")
    took = min(times)
    expect(
        took < limit,
        f"candidate_pairs took {took:.2f} s, {took / yardstick:.1f} times one Python pass over the "
        "bands: that is not sub-quadratic",
    )


# ---------------------------------------------------------------------------------- R7


@check(req="R7", proves="near_duplicates equals the independent brute-force pipeline, exactly")
def pipeline_equals_independent_truth(sol):
    r = rng(21)
    for threshold, m, k, seed in ((0.6, 64, 4, int(r.integers(0, 1000))), (0.9, 32, 3, 7)):
        docs = corpus(r)
        want, _ = t_pipeline(docs, threshold, m, k, seed)
        expect(len(want["pairs"]) >= 3 and bool(want["clusters"]), "grader self-check: pairs")
        got = sol.near_duplicates(docs, threshold, num_perm=m, k=k, seed=seed)
        exact_equal(got, want, f"near_duplicates(threshold={threshold}, num_perm={m}, k={k})")


@check(
    req="R7",
    proves="verification keeps J >= threshold, drops false candidates, skips empties, calls once",
)
def verification_and_call_discipline(sol):
    r = rng(31)
    docs, threshold, m, k, seed = corpus(r), 0.6, 64, 4, 3
    want, info = t_pipeline(docs, threshold, m, k, seed)
    with Spy(sol) as spy:
        got = sol.near_duplicates(docs, threshold, num_perm=m, k=k, seed=seed)
    exact_equal(got, want, "result on the spied run")
    expect(
        len(spy.cp_calls) == 1,
        f"candidate_pairs must be called once, was called {len(spy.cp_calls)} times",
    )
    sigs, bands, rows = spy.cp_calls[0]
    exact_equal(
        sigs, u64([v for row in info["sigs"] for v in row]).reshape(-1, m), "signature matrix"
    )
    expect((bands, rows) == (info["bands"], info["rows"]), f"bands and rows were {(bands, rows)}")
    seen = Counter(frozenset(c) for c in spy.ej_calls)
    asked = Counter(frozenset((info["sets"][u], info["sets"][v])) for u, v in info["cands"])
    expect(
        seen == asked,
        f"exact_jaccard ran on {sum(seen.values())} pairs, expected {len(info['cands'])}",
    )

    # Called with the keyword arguments left out, the documented 128, 5 and 0 apply.
    want_d, _ = t_pipeline(docs, threshold, 128, 5, 0)
    expect(
        want_d["pairs"] != t_pipeline(docs, threshold, 128, 6, 0)[0]["pairs"],
        "grader self-check: the shingle width shows in the result",
    )
    with Spy(sol) as spy:
        exact_equal(sol.near_duplicates(docs, threshold), want_d, "default keyword arguments")
    expect(spy.cp_calls[0][0].shape[1] == 128, "the default num_perm is 128")
    want_1, _ = t_pipeline(docs, threshold, 1, 5, 0)
    exact_equal(sol.near_duplicates(docs, threshold, num_perm=1), want_1, "num_perm=1")

    # J equal to the threshold counts: 4 / 8 = 0.5. Find a seed where the pair is a candidate.
    tied = ["abcd", "abcdefgh"]
    for s in range(400):
        want_tie, _ = t_pipeline(tied, 0.5, 64, 1, s)
        if want_tie["pairs"] == [(0, 1, 0.5)]:
            break
    else:
        raise AssertionError("grader self-check: no seed makes the tied pair a candidate")
    exact_equal(
        sol.near_duplicates(tied, 0.5, num_perm=64, k=1, seed=s), want_tie, "J == threshold"
    )
    # A candidate whose exact similarity is 5/15 must be verified away at threshold 0.5.
    apart = ["abcdefghij", "abcdexyzuv"]
    for s in range(400):
        want_fp, info_fp = t_pipeline(apart, 0.5, 64, 1, s)
        if info_fp["cands"] == [(0, 1)]:
            break
    else:
        raise AssertionError("grader self-check: no seed makes a false candidate")
    expect(want_fp["pairs"] == [] and want_fp["n_candidates"] == 1, "grader self-check")
    exact_equal(
        sol.near_duplicates(apart, 0.5, num_perm=64, k=1, seed=s), want_fp, "false candidate"
    )
    # Threshold 1: exact duplicates qualify (>=), and nothing else does.
    exact_equal(
        sol.near_duplicates(["same text here", "same text here", "other"], 1.0, num_perm=16, k=3),
        t_pipeline(["same text here", "same text here", "other"], 1.0, 16, 3, 0)[0],
        "threshold 1.0",
    )


@check(
    req="R7",
    proves="clusters survive a chain and a star of 600 documents without deep recursion",
    timeout_s=8.0,
)
def clusters_survive_long_chains(sol):
    n = 600
    docs = [f"document number {i}" for i in range(n)]
    layouts = {
        "chain": lambda size: [(i, i + 1) for i in range(size - 1)],
        "star": lambda size: [(i, size - 1) for i in range(size - 1)],
    }

    def depth():
        frame, d = sys._getframe(), 0
        while frame is not None:
            frame, d = frame.f_back, d + 1
        return d

    old_limit = sys.getrecursionlimit()
    try:
        # 100 frames are plenty for a recursive find with path compression, but a naive
        # recursive find on a path of six hundred nodes needs six hundred.
        sys.setrecursionlimit(depth() + 100)
        for name, make_pairs in layouts.items():
            with Spy(sol, candidates=make_pairs, jaccard=1.0) as spy:
                got = sol.near_duplicates(docs, 0.5, num_perm=16, k=3)
            expect(len(spy.cp_calls[0][0]) == n, "all documents reach candidate_pairs")
            exact_equal(got["clusters"], [list(range(n))], f"one cluster for the {name}")
            exact_equal(
                got["pairs"], [(i, j, 1.0) for i, j in make_pairs(n)], f"pairs of the {name}"
            )
            exact_equal(got["n_candidates"], n - 1, f"n_candidates of the {name}")
    finally:
        sys.setrecursionlimit(old_limit)


# ---------------------------------------------------------------------------------- R8


@check(
    req="R8", proves="invalid arguments raise the stated errors and empty inputs give empty results"
)
def errors_and_empty_inputs(sol):
    sigs = np.zeros((4, 8), dtype=np.uint64)
    ok1, ok_a, ok_b = u64([1, 2]), u64([3, 4]), u64([5, 6])
    ok_docs = ["abc def ghi", "abc def gh"]
    table = [
        (TypeError, lambda: sol.shingle_hashes(5, 3)),
        (TypeError, lambda: sol.shingle_hashes(b"abc", 3)),
        (ValueError, lambda: sol.shingle_hashes("abc", 0)),
        (ValueError, lambda: sol.shingle_hashes("abc", True)),
        (ValueError, lambda: sol.shingle_hashes("abc", 2.0)),
        (ValueError, lambda: sol.make_params(0, 0)),
        (ValueError, lambda: sol.make_params(4, -1)),
        (ValueError, lambda: sol.make_params(True, 0)),
        (ValueError, lambda: sol.make_params(4, 1.5)),
        (ValueError, lambda: sol.minhash(np.ones((2, 2), dtype=np.uint64), ok_a, ok_b)),
        (ValueError, lambda: sol.minhash(ok1, u64([1, 2, 3]), ok_b)),
        (
            ValueError,
            lambda: sol.minhash(ok1, np.empty(0, dtype=np.uint64), np.empty(0, dtype=np.uint64)),
        ),
        (
            ValueError,
            lambda: sol.minhash(
                ok_a, np.ones((2, 1), dtype=np.uint64), np.ones((2, 1), dtype=np.uint64)
            ),
        ),
        (ValueError, lambda: sol.minhash(u64([P]), ok_a, ok_b)),
        (ValueError, lambda: sol.minhash(u64([2**63 + 1]), ok_a, ok_b)),
        (ValueError, lambda: sol.minhash(np.array([5, -1], dtype=np.int64), ok_a, ok_b)),
        (ValueError, lambda: sol.estimate_jaccard(ok1, u64([1, 2, 3]))),
        (
            ValueError,
            lambda: sol.estimate_jaccard(
                np.empty(0, dtype=np.uint64), np.empty(0, dtype=np.uint64)
            ),
        ),
        (ValueError, lambda: sol.choose_bands(0, 64)),
        (ValueError, lambda: sol.choose_bands(1.5, 64)),
        (ValueError, lambda: sol.choose_bands(float("nan"), 64)),
        (ValueError, lambda: sol.choose_bands(True, 64)),
        (ValueError, lambda: sol.choose_bands(0.5, 0)),
        (ValueError, lambda: sol.candidate_pairs(sigs[0], 2, 4)),
        (ValueError, lambda: sol.candidate_pairs(sigs.astype(np.int64), 2, 4)),
        (ValueError, lambda: sol.candidate_pairs(sigs, 0, 4)),
        (ValueError, lambda: sol.candidate_pairs(sigs, 2, 0)),
        (ValueError, lambda: sol.candidate_pairs(sigs, 3, 3)),
        (TypeError, lambda: sol.near_duplicates(["abc", 3], 0.5)),
        (TypeError, lambda: sol.near_duplicates([b"abc"], 0.5)),
        (ValueError, lambda: sol.near_duplicates(ok_docs, 0)),
        (ValueError, lambda: sol.near_duplicates(ok_docs, 1.2)),
        (ValueError, lambda: sol.near_duplicates(ok_docs, "0.5")),
        (ValueError, lambda: sol.near_duplicates(ok_docs, 0.5, num_perm=0)),
        (ValueError, lambda: sol.near_duplicates(ok_docs, 0.5, k=0)),
        (ValueError, lambda: sol.near_duplicates(ok_docs, 0.5, seed=-1)),
        (ValueError, lambda: sol.near_duplicates(ok_docs, 0.5, num_perm=True)),
    ]
    for exc, call in table:
        raises(exc, call)
    nothing = {"pairs": [], "clusters": [], "n_candidates": 0}
    exact_equal(sol.near_duplicates([], 0.5), nothing, "no documents")
    exact_equal(
        sol.near_duplicates(["", "  \t"], 0.5, num_perm=16), nothing, "only empty documents"
    )
    exact_equal(
        sol.near_duplicates(["only one"], 1, num_perm=16), nothing, "one document, int threshold"
    )
    exact_equal(sol.candidate_pairs(sigs, 2, 4), t_candidates(sigs.tolist(), 2, 4), "zeros")
