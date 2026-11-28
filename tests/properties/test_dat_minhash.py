"""Hypothesis: the reference equals the grader's independent truth on inputs nobody planned."""

import numpy as np
from _support import reference
from hypothesis import given, settings
from hypothesis import strategies as st

from gauntlet.spec import repo_root
from gauntlet.worker import load_module

ref = reference("dat_minhash")
g = load_module(repo_root() / "tasks" / "dat_minhash" / "grader.py", "_grader_dat_minhash")
P = 2**61 - 1

texts = st.text(alphabet=st.sampled_from("abcAB \t\nßÅÅＡﬁ.é"), max_size=30)
residues = st.one_of(
    st.integers(0, P - 1), st.sampled_from([0, 1, 2**32 - 1, 2**32, 2**60, P - 2, P - 1])
)


@settings(deadline=None, max_examples=60)
@given(st.lists(residues, max_size=25), st.lists(residues, min_size=1, max_size=6), st.data())
def test_minhash_is_exact(xs, bs, data):
    a = [data.draw(st.integers(1, P - 1)) for _ in bs]
    got = ref.minhash(g.u64(xs), g.u64(a), g.u64(bs))
    assert got.tolist() == g.t_minhash(xs, a, bs)
    assert got.dtype == np.uint64


@settings(deadline=None, max_examples=80)
@given(texts, st.integers(1, 6))
def test_shingles_match_truth(text, k):
    got = ref.shingle_hashes(text, k)
    assert got.dtype == np.uint64
    assert got.tolist() == g.t_shingles(text, k)
    assert list(got) == sorted(set(got.tolist()))


@settings(deadline=None, max_examples=80)
@given(
    st.integers(1, 5),
    st.integers(1, 4),
    st.integers(0, 3),
    st.integers(0, 14),
    st.sampled_from([[0, 1], [0, 1, 2, 3], [2**63 + 5, 2**64 - 1, 7]]),
    st.integers(0, 2**32 - 1),
)
def test_candidates_match_brute_force(bands, rows, extra, n, alphabet, seed):
    m = bands * rows + extra
    r = np.random.default_rng(seed)
    sigs = np.array(alphabet, dtype=np.uint64)[r.integers(0, len(alphabet), (n, m))]
    got = ref.candidate_pairs(sigs, bands, rows)
    assert got == g.t_candidates(sigs.tolist(), bands, rows)
    assert all(type(i) is int and type(j) is int for i, j in got)


@settings(deadline=None, max_examples=60)
@given(st.floats(0.05, 1.0), st.integers(1, 90))
def test_choose_bands_obeys_the_rule(threshold, m):
    want, gap = g.t_choose(threshold, m)
    bands, rows = ref.choose_bands(threshold, m)
    assert bands >= 1
    assert rows >= 1
    assert bands * rows <= m
    assert 4 * bands * rows >= 3 * m
    if gap > 1e-9:
        assert (bands, rows) == want


@settings(deadline=None, max_examples=60)
@given(st.lists(st.integers(0, P - 1), max_size=12), st.lists(st.integers(0, P - 1), max_size=12))
def test_exact_jaccard_is_the_set_formula(x, y):
    sx, sy = set(x), set(y)
    want = len(sx & sy) / len(sx | sy) if sx | sy else 0.0
    assert ref.exact_jaccard(g.u64(x), g.u64(y)) == want
    assert ref.exact_jaccard(sx, frozenset(sy)) == want


@settings(deadline=None, max_examples=25)
@given(
    st.lists(texts, max_size=7),
    st.sampled_from([0.3, 0.5, 0.8, 1.0]),
    st.integers(1, 4),
    st.integers(0, 5),
)
def test_pipeline_equals_independent_truth(docs, threshold, k, seed):
    want, _ = g.t_pipeline(docs, threshold, 32, k, seed)
    got = ref.near_duplicates(docs, threshold, num_perm=32, k=k, seed=seed)
    assert got == want
