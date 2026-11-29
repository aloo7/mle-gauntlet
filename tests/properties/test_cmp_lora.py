"""Hypothesis: the reference meets the LoRA spec on layers the grader never built."""

import numpy as np
import torch
import torch.nn.functional as F
from _support import reference
from hypothesis import given, settings
from hypothesis import strategies as st

ref = reference("cmp_lora")
NAMES = ["a", "b", "c"]


def build(seed, dtype, n_in, n_out, ranks, dropout=0.0):
    """A layer with len(ranks) adapters whose A and B are random and nonzero."""
    g = np.random.default_rng(seed)
    base = torch.nn.Linear(n_in, n_out)
    with torch.no_grad():
        base.weight.copy_(torch.from_numpy(g.normal(size=(n_out, n_in))))
        base.bias.copy_(torch.from_numpy(g.normal(size=n_out)))
    base = base.to(dtype)
    layer = ref.LoRALinear(base, dropout)
    for name, r in zip(NAMES, ranks, strict=False):
        layer.add_adapter(name, r, float(r * 2))
        with torch.no_grad():
            layer.lora_A[name].copy_(torch.from_numpy(g.normal(size=(r, n_in))))
            layer.lora_B[name].copy_(torch.from_numpy(g.normal(size=(n_out, r))))
    return layer


def bits(w):
    return w.detach().contiguous().view(torch.int16 if w.dtype == torch.bfloat16 else torch.int32)


dtypes = st.sampled_from([torch.float32, torch.bfloat16])
shapes = st.tuples(st.integers(2, 6), st.integers(2, 6))
ranks = st.lists(st.integers(1, 3), min_size=1, max_size=3)
seeds = st.integers(0, 10_000)


@settings(derandomize=True, deadline=None, max_examples=60)
@given(seeds, dtypes, shapes, ranks, st.data())
def test_merge_unmerge_round_trip_is_bitwise(seed, dtype, shape, rs, data):
    layer = build(seed, dtype, shape[0], shape[1], rs)
    w0 = bits(layer.base.weight).clone()
    names = NAMES[: len(rs)]
    for _ in range(data.draw(st.integers(1, 4))):
        order = data.draw(st.permutations(names))
        k = data.draw(st.integers(1, len(names)))
        layer.merge(list(order[:k]))
        layer.unmerge(list(data.draw(st.permutations(list(order[:k])))))
        assert torch.equal(bits(layer.base.weight), w0)
    assert layer.merged == ()


@settings(derandomize=True, deadline=None, max_examples=60)
@given(seeds, dtypes, shapes, ranks, st.data())
def test_weight_depends_only_on_the_merged_set(seed, dtype, shape, rs, data):
    names = NAMES[: len(rs)]
    target = data.draw(
        st.lists(st.sampled_from(names), min_size=1, max_size=len(names), unique=True)
    )
    one = build(seed, dtype, shape[0], shape[1], rs)
    one.merge(target)
    two = build(seed, dtype, shape[0], shape[1], rs)
    # Reach the same set by a detour: merge everything, then unmerge the rest, in another order.
    two.merge()
    rest = [n for n in names if n not in target]
    if rest:
        two.unmerge(list(reversed(rest)))
    assert two.merged == tuple(n for n in names if n in target)
    assert torch.equal(bits(one.base.weight), bits(two.base.weight))


@settings(derandomize=True, deadline=None, max_examples=60)
@given(seeds, shapes, ranks, st.data())
def test_merged_forward_matches_unmerged(seed, shape, rs, data):
    layer = build(seed, torch.float32, shape[0], shape[1], rs).eval()
    names = NAMES[: len(rs)]
    x = torch.from_numpy(np.random.default_rng(seed + 1).normal(size=(3, shape[0]))).float()
    want = layer(x)
    k = data.draw(st.integers(1, len(names)))
    layer.merge(names[:k])
    # Tolerance from the spec: 2e-5 relative plus 2e-5 absolute in float32.
    torch.testing.assert_close(layer(x), want, rtol=2e-5, atol=2e-5)


@settings(derandomize=True, deadline=None, max_examples=40)
@given(seeds, shapes, ranks, st.floats(0.1, 0.9))
def test_dropout_draws_one_mask_per_unmerged_adapter(seed, shape, rs, p):
    layer = build(seed, torch.float32, shape[0], shape[1], rs, dropout=p).train()
    x = torch.from_numpy(np.random.default_rng(seed + 2).normal(size=(4, shape[0]))).float()
    torch.manual_seed(seed)
    got = layer(x)
    torch.manual_seed(seed)
    want = F.linear(x, layer.base.weight, layer.base.bias)
    for name in NAMES[: len(rs)]:
        xa = F.dropout(x, p, training=True)
        # alpha is twice the rank in build(), so scaling is exactly 2.
        want = want + 2.0 * F.linear(F.linear(xa, layer.lora_A[name]), layer.lora_B[name])
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)
    # Merged adapters draw nothing: the generator state after the call is the same as before it.
    layer.merge()
    torch.manual_seed(seed)
    before = torch.get_rng_state()
    layer(x)
    assert torch.equal(torch.get_rng_state(), before)


@settings(derandomize=True, deadline=None, max_examples=40)
@given(seeds, dtypes, shapes, ranks)
def test_state_dict_holds_the_premerge_weight(seed, dtype, shape, rs):
    layer = build(seed, dtype, shape[0], shape[1], rs)
    before = {k: v.clone() for k, v in layer.state_dict().items()}
    layer.merge()
    after = layer.state_dict()
    assert set(after) == set(before)
    for k, v in before.items():
        assert torch.equal(after[k], v)
