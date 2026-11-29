"""Hypothesis: a resumed run is the uninterrupted run, whatever the sizes, cuts and seeds."""

from _support import reference
from hypothesis import given, settings
from hypothesis import strategies as st

from gauntlet.spec import repo_root
from gauntlet.worker import load_module

ref = reference("mlo_resume")
g = load_module(repo_root() / "tasks" / "mlo_resume" / "grader.py", "_grader_mlo_resume")

sizes = st.tuples(st.integers(1, 9), st.integers(1, 5))  # (dataset length, batch size)


@settings(deadline=None, max_examples=40)
@given(
    sizes,
    st.booleans(),
    st.integers(0, 2**62),
    st.integers(0, 2**62),
    st.integers(0, 11),
    st.integers(0, 6),
)
def test_resume_is_the_uninterrupted_run(size, shuffle, seed_a, seed_b, cut, more):
    n, bs = size
    kw = {"n": n, "bs": bs, "shuffle": shuffle, "warmup": 3, "lr": 0.05}
    a, ma, _ = g.make(ref, seed=seed_a, **kw)
    a.advance(cut)
    blob = a.state_bytes()
    want = a.advance(more)
    b, mb, _ = g.make(ref, seed=seed_b, init=9, **kw)
    b.load_state_bytes(blob)
    assert b.step == cut
    assert b.advance(more) == want
    assert g.bits(mb) == g.bits(ma)


@settings(deadline=None, max_examples=40)
@given(sizes, st.integers(1, 3), st.integers(0, 2**62))
def test_every_epoch_is_a_permutation_and_the_last_batch_is_kept(size, epochs, seed):
    n, bs = size
    run, model, data = g.make(ref, seed=seed, n=n, bs=bs, noise=0.0, p=0.0)
    per_epoch = -(-n // bs)
    run.advance(epochs * per_epoch)
    for e in range(epochs):
        assert sorted(data.reads[e * n : (e + 1) * n]) == list(range(n))
    assert model.batch_sizes == [min(bs, n - b * bs) for b in range(per_epoch)] * epochs


@settings(deadline=None, max_examples=30)
@given(st.integers(0, 2**31), st.integers(0, 8), st.booleans())
def test_the_callers_generators_survive_any_call(pollution, steps, save):
    run, *_ = g.make(ref, seed=5)
    g.pollute(pollution)
    before = g.snap()
    run.advance(steps)
    if save:
        run.load_state_bytes(run.state_bytes())
    assert g.same_snap(before, g.snap())


@settings(deadline=None, max_examples=30)
@given(st.lists(st.integers(0, 4), min_size=1, max_size=4), st.integers(0, 2**62))
def test_saving_never_changes_the_run(chunks, seed):
    plain, mp, _ = g.make(ref, seed=seed)
    saved, ms, _ = g.make(ref, seed=seed)
    want, got = [], []
    for c in chunks:
        want += plain.advance(c)
        got += saved.advance(c)
        saved.state_bytes()
    assert want == got
    assert g.bits(mp) == g.bits(ms)


@settings(deadline=None, max_examples=60)
@given(st.integers(0, 10_000), st.integers(1, 255))
def test_any_single_byte_change_is_rejected(where, mask):
    run, *_ = g.make(ref, seed=2)
    run.advance(2)
    blob = run.state_bytes()
    p = where % len(blob)
    bad = blob[:p] + bytes([blob[p] ^ mask]) + blob[p + 1 :]
    other, *_ = g.make(ref, seed=3, init=4)
    g.reject("flip", other, bad)
    assert other.step == 0


@settings(deadline=None, max_examples=20)
@given(st.sampled_from([(3, 5), (4, 12), (5, 12)]), st.integers(0, 2**62))
def test_noise_of_a_sample_does_not_depend_on_the_batch_size(pair, seed):
    maps = []
    for bs in pair:
        run, _, data = g.make(ref, seed=seed, n=12, bs=bs, lr=0.01)
        run.advance(-(-12 // bs))
        maps.append(dict(data.draws))
    assert maps[0] == maps[1]
