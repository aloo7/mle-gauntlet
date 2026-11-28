"""Hypothesis: the reference keeps its own books straight under arbitrary operation sequences."""

import contextlib

from _support import reference
from hypothesis import given, settings
from hypothesis import strategies as st

ref = reference("inf_paged_kv")

ops = st.lists(
    st.tuples(
        st.sampled_from(["alloc", "append", "fork", "free"]),
        st.integers(0, 4),
        st.integers(0, 4),
        st.lists(st.integers(0, 2), max_size=7),
    ),
    max_size=60,
)
shapes = st.tuples(st.integers(1, 9), st.integers(1, 4))


def run(n, b, program):
    c = ref.PagedKVCache(n, b)
    live = set()
    for kind, x, y, toks in program:
        try:
            if kind == "alloc":
                c.allocate(x, toks)
                live.add(x)
            elif kind == "append":
                c.append(x, y % 3)
            elif kind == "fork":
                c.fork(x, y)
                live.add(y)
            else:
                c.free(x)
                live.discard(x)
        except (ref.OutOfBlocks, KeyError, ValueError):
            pass
    return c, live


@given(shapes, ops)
@settings(max_examples=150, deadline=None)
def test_books_balance_and_blocks_hold_the_tokens(shape, program):
    n, b = shape
    c, live = run(n, b, program)
    inv = c.invariants()  # raises AssertionError if the internal books disagree
    assert inv["free"] + inv["used"] == n
    assert inv["references"] == sum(len(c.block_table(s)) for s in live)
    assert sorted(c.free_blocks()) == c.free_blocks()
    for s in live:
        # the tokens of a sequence are exactly the contents of its blocks, in table order
        flat = [t for blk in c.block_table(s) for t in c.block_tokens(blk)]
        assert flat == c.tokens(s)
        assert len(c.block_table(s)) == -(-len(c.tokens(s)) // b)


@given(shapes, ops)
@settings(max_examples=150, deadline=None)
def test_freeing_everything_leaves_a_pristine_cache(shape, program):
    n, b = shape
    c, live = run(n, b, program)
    for s in sorted(live):
        c.free(s)
    assert c.free_blocks() == list(range(n))
    assert c.invariants() == {"free": n, "used": 0, "shared": 0, "references": 0, "indexed": 0}
    assert all(c.refcount(blk) == 0 and c.block_tokens(blk) == [] for blk in range(n))


@given(shapes, st.lists(st.integers(0, 2), max_size=12), st.integers(0, 2))
@settings(max_examples=150, deadline=None)
def test_fork_then_append_never_changes_the_parent(shape, prompt, token):
    n, b = shape
    c = ref.PagedKVCache(n + 8, b)
    try:
        c.allocate("p", prompt)
    except ref.OutOfBlocks:
        return
    before = (c.tokens("p"), c.block_table("p"))
    c.fork("p", "q")
    with contextlib.suppress(ref.OutOfBlocks):
        c.append("q", token)
    assert (c.tokens("p"), c.block_table("p")) == before
    assert c.tokens("q")[: len(prompt)] == prompt


@given(shapes, st.lists(st.integers(0, 2), max_size=12))
@settings(max_examples=150, deadline=None)
def test_the_same_prompt_twice_shares_every_full_block(shape, prompt):
    n, b = shape
    c = ref.PagedKVCache(16 + n, b)
    t1 = c.allocate("x", prompt)
    t2 = c.allocate("y", prompt)
    full = len(prompt) // b
    assert t1[:full] == t2[:full]
    assert all(c.refcount(blk) == 2 for blk in t1[:full])
    # a partial last block is never shared
    assert t1[full:] != t2[full:] or full == len(t1)
