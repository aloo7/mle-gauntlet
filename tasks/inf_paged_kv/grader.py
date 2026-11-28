"""Ground truth: a model that stores almost nothing and derives the rest.

The reference keeps refcounts, a heap of free blocks and a block-to-key table. The model here keeps
only the block tables, the token lists, the content of used blocks and the prefix index, and
derives everything else on demand: a refcount is a count over the tables, the free blocks are the
numbers that appear in no table, and a fresh block is the first of them. So a bookkeeping slip in
a solution (a stale counter, a forgotten release) shows up as a disagreement with a quantity the
model cannot get wrong in the same way.

Hand scenarios carry their expected values written out from the rules in TASK.md, so the model is
itself checked against arithmetic done by hand. The random state machine then compares solution
and model after every call, including the exception type of calls that must fail.
"""

from gauntlet import Check, checker, exact_equal, expect, raises, rng

CHECKS: list[Check] = []
check = checker(CHECKS)

ERRORS = {"key": KeyError, "value": ValueError, "index": IndexError}


class Fail(Exception):
    """The model says the call must raise this kind of error."""

    def __init__(self, kind):
        super().__init__(kind)
        self.kind = kind


class Model:
    def __init__(self, n, b):
        self.n, self.b = n, b
        self.tables = {}  # seq_id -> list of block numbers
        self.toks = {}  # seq_id -> list of tokens
        self.data = {}  # used block -> list of tokens
        self.index = {}  # prefix key -> block
        self.events = dict.fromkeys(("hit", "cow", "oob", "dup", "reg_append"), 0)

    # derived quantities ------------------------------------------------------
    def used(self):
        return {blk for t in self.tables.values() for blk in t}

    def refs(self, blk):
        return sum(t.count(blk) for t in self.tables.values())

    def free(self):
        used = self.used()
        return [i for i in range(self.n) if i not in used]

    def prune(self):
        used = self.used()
        self.index = {k: v for k, v in self.index.items() if v in used}
        self.data = {k: v for k, v in self.data.items() if k in used}

    def register(self, blk, seq_tokens):
        key = tuple(seq_tokens)
        if key in self.index:
            self.events["dup"] += 1
        else:
            self.index[key] = blk

    # operations --------------------------------------------------------------
    def allocate(self, sid, tokens):
        if sid in self.tables:
            raise Fail("value")
        toks, b = list(tokens), self.b
        full = len(toks) // b
        keys = [tuple(toks[: b * (i + 1)]) for i in range(full)]
        misses = sum(k not in self.index for k in keys)
        need = misses + (1 if len(toks) % b else 0)
        fresh = self.free()
        if need > len(fresh):
            self.events["oob"] += 1
            raise Fail("oob")
        fresh = iter(fresh)
        table = []
        for i, key in enumerate(keys):
            if key in self.index:
                self.events["hit"] += 1
                table.append(self.index[key])
            else:
                blk = next(fresh)
                self.data[blk] = toks[i * b : (i + 1) * b]
                self.index[key] = blk
                table.append(blk)
        if len(toks) % b:
            blk = next(fresh)
            self.data[blk] = toks[full * b :]
            table.append(blk)
        self.tables[sid], self.toks[sid] = table, toks
        return list(table)

    def append(self, sid, token):
        if sid not in self.tables:
            raise Fail("key")
        table, toks, b = self.tables[sid], self.toks[sid], self.b
        fresh = self.free()
        if len(toks) % b == 0:
            if not fresh:
                self.events["oob"] += 1
                raise Fail("oob")
            blk = fresh[0]
            self.data[blk] = [token]
            table.append(blk)
        elif self.refs(table[-1]) == 1:
            blk = table[-1]
            self.data[blk].append(token)
        else:
            if not fresh:
                self.events["oob"] += 1
                raise Fail("oob")
            self.events["cow"] += 1
            blk = fresh[0]
            self.data[blk] = self.data[table[-1]] + [token]
            table[-1] = blk
        toks.append(token)
        if len(self.data[blk]) == b:
            self.events["reg_append"] += 1
            self.register(blk, toks)
        return (blk, len(self.data[blk]) - 1)

    def fork(self, parent, child):
        if parent not in self.tables:
            raise Fail("key")
        if child in self.tables:
            raise Fail("value")
        self.tables[child] = list(self.tables[parent])
        self.toks[child] = list(self.toks[parent])
        return list(self.tables[child])

    def release(self, sid):
        if sid not in self.tables:
            raise Fail("key")
        before = self.used()
        del self.tables[sid], self.toks[sid]
        gone = sorted(before - self.used())
        self.prune()
        return gone

    def block_table(self, sid):
        if sid not in self.tables:
            raise Fail("key")
        return list(self.tables[sid])

    def tokens(self, sid):
        if sid not in self.toks:
            raise Fail("key")
        return list(self.toks[sid])

    def block_tokens(self, blk):
        if not 0 <= blk < self.n:
            raise Fail("index")
        return list(self.data.get(blk, []))

    def refcount(self, blk):
        if not 0 <= blk < self.n:
            raise Fail("index")
        return self.refs(blk)

    def free_blocks(self):
        return self.free()

    def invariants(self):
        used = self.used()
        counts = [self.refs(blk) for blk in used]
        return {
            "free": self.n - len(used),
            "used": len(used),
            "shared": sum(c >= 2 for c in counts),
            "references": sum(len(t) for t in self.tables.values()),
            "indexed": len(self.index),
        }


MODEL_NAME = {"free": "release"}


class Pair:
    """A solution cache and a model driven in lockstep. Every call is compared, then the state."""

    def __init__(self, sol, n, b, inv=False):
        self.sol, self.n, self.b, self.inv = sol, n, b, inv
        self.oob = oob_class(sol)
        self.c = sol.PagedKVCache(n, b)
        self.m = Model(n, b)
        self.seen = []

    def kind(self, e):
        if isinstance(e, self.oob):
            return "oob"
        for kind, cls in ERRORS.items():
            if isinstance(e, cls):
                return kind
        return type(e).__name__

    def do(self, op, *args):
        """Run `op` on both. Returns the solution's value, or the error kind as a string."""
        for a in args[:1]:
            if op in ("allocate", "fork", "append") and a not in self.seen:
                self.seen.append(a)
        if op == "fork" and args[1] not in self.seen:
            self.seen.append(args[1])
        try:
            want = ("ok", getattr(self.m, MODEL_NAME.get(op, op))(*args))
        except Fail as f:
            want = ("err", f.kind)
        try:
            got = ("ok", getattr(self.c, op)(*args))
        except Exception as e:  # any exception is a verdict, never a crash of the grader
            got = ("err", self.kind(e), e)
        shown = f"{op}{args}"
        if want[0] == "err":
            if got[0] != "err":
                raise AssertionError(f"{shown}: expected a {want[1]!r} error, returned {got[1]!r}")
            if got[1] != want[1]:
                raise AssertionError(
                    f"{shown}: expected a {want[1]!r} error, got {got[1]!r} ({got[2]})"
                )
        else:
            if got[0] == "err":
                raise AssertionError(f"{shown}: expected {want[1]!r}, raised {got[1]} ({got[2]})")
            exact_equal(got[1], want[1], shown)
        self.state(shown)
        return got[1]

    def state(self, after):
        c, m = self.c, self.m
        exact_equal(c.free_blocks(), m.free_blocks(), f"free_blocks() after {after}")
        for sid in self.seen:
            if sid in m.tables:
                exact_equal(
                    c.block_table(sid), m.tables[sid], f"block_table({sid!r}) after {after}"
                )
                exact_equal(c.tokens(sid), m.toks[sid], f"tokens({sid!r}) after {after}")
            else:
                raises(KeyError, c.block_table, sid)
                raises(KeyError, c.tokens, sid)
        for blk in range(self.n):
            exact_equal(c.refcount(blk), m.refs(blk), f"refcount({blk}) after {after}")
            exact_equal(
                c.block_tokens(blk), m.data.get(blk, []), f"block_tokens({blk}) after {after}"
            )
        if self.inv:
            exact_equal(c.invariants(), m.invariants(), f"invariants() after {after}")


def oob_class(sol):
    cls = getattr(sol, "OutOfBlocks", None)
    expect(
        isinstance(cls, type)
        and issubclass(cls, Exception)
        and cls not in (Exception, KeyError, ValueError, IndexError, LookupError),
        "OutOfBlocks must be its own Exception subclass",
    )
    return cls


# --------------------------------------------------------------------------- hand scenarios


@check(
    req="R1",
    proves="allocate and append lay tokens out in blocks with the offsets and lists of the spec",
    obvious=True,
)
def basic_allocate_append_free(sol):
    p = Pair(sol, 8, 4)  # 8 blocks of 4
    # 6 tokens need ceil(6/4) = 2 blocks: 0 holds 10..13, 1 holds 14, 15
    exact_equal(p.do("allocate", "a", [10, 11, 12, 13, 14, 15]), [0, 1], "table")
    exact_equal(p.c.block_tokens(1), [14, 15], "block 1")
    exact_equal(p.c.free_blocks(), [2, 3, 4, 5, 6, 7], "free")
    exact_equal(p.do("append", "a", 16), (1, 2), "offset 2 of block 1")
    exact_equal(p.do("append", "a", 17), (1, 3), "fills block 1")
    exact_equal(p.do("append", "a", 18), (2, 0), "starts block 2")
    exact_equal(p.c.tokens("a"), [10, 11, 12, 13, 14, 15, 16, 17, 18], "tokens")
    exact_equal(p.c.block_tokens(1), [14, 15, 16, 17], "block 1 full")
    exact_equal(p.do("allocate", "b", [1]), [3], "second sequence")
    exact_equal(p.do("free", "a"), [0, 1, 2], "blocks that became free")
    exact_equal(p.c.free_blocks(), [0, 1, 2, 4, 5, 6, 7], "free after")
    exact_equal(p.c.refcount(3), 1, "refcount of b's block")
    exact_equal(p.c.refcount(0), 0, "refcount of a freed block")
    exact_equal(p.c.block_tokens(0), [], "a free block holds nothing")


@check(
    req="R2",
    proves="every fresh block is the lowest free one, whatever order blocks were freed in",
)
def lowest_free_block_first(sol):
    p = Pair(sol, 6, 2)
    for i, name in enumerate(["s0", "s1", "s2", "s3"]):
        exact_equal(p.do("allocate", name, [2 * i + 1, 2 * i + 2]), [i], "fresh blocks 0..3")
    exact_equal(p.do("free", "s2"), [2], "free s2 first")
    exact_equal(p.do("free", "s0"), [0], "then s0")
    exact_equal(p.c.free_blocks(), [0, 2, 4, 5], "ascending whatever the order")
    exact_equal(p.do("allocate", "x", [9]), [0], "lowest free, not the last freed")
    # (9, 9) is a full block and takes 2, the partial (9) takes 4
    exact_equal(p.do("allocate", "y", [9, 9, 9]), [2, 4], "two fresh blocks in table order")
    exact_equal(p.c.free_blocks(), [5], "one left")
    p.do("fork", "x", "z")
    exact_equal(p.do("append", "z", 7), (5, 1), "the copy of copy on write is a fresh block too")
    p.do("free", "s3")
    exact_equal(p.c.free_blocks(), [3], "only 3 is free")
    exact_equal(p.do("free", "y"), [2, 4], "result of free is ascending")
    exact_equal(p.c.free_blocks(), [2, 3, 4], "free list is ascending")
    # a table that is not increasing: u gets 2, then v takes 3; 2 is freed, then u grows into 2
    p.do("free", "x")  # block 0 still used by z? z moved to 5, so 0 is free now
    exact_equal(p.c.free_blocks(), [0, 2, 3, 4], "x's block was free once z moved away")
    p.do("allocate", "v", [20, 21, 22])  # fresh 0 (full) and 2 (partial)
    exact_equal(p.c.block_table("v"), [0, 2], "v")
    p.do("allocate", "u", [30])  # fresh 3
    p.do("free", "v")  # frees 0 and 2
    exact_equal(p.do("append", "u", 31), (3, 1), "in place")
    exact_equal(p.do("append", "u", 32), (0, 0), "next fresh is 0, so the table is [3, 0]")
    exact_equal(p.do("free", "u"), [0, 3], "ascending although the table is [3, 0]")


@check(
    req="R1",
    proves="block boundaries: empty prompts, exact multiples of the block size, block size 1",
)
def block_boundaries(sol):
    p = Pair(sol, 4, 1)  # block size 1: every token is a block
    exact_equal(p.do("allocate", "e", []), [], "empty prompt has no blocks")
    exact_equal(p.c.free_blocks(), [0, 1, 2, 3], "nothing taken")
    exact_equal(p.do("append", "e", 5), (0, 0), "first token of an empty sequence")
    exact_equal(p.do("append", "e", 6), (1, 0), "block size 1 starts a block every time")
    # key (5,) and (5, 6) were registered, so a second prompt reuses both blocks
    exact_equal(p.do("allocate", "f", [5, 6]), [0, 1], "full blocks are reused")
    exact_equal(p.c.refcount(1), 2, "shared")
    q = Pair(sol, 8, 3)
    # 6 tokens are exactly two full blocks, with no spare third block
    exact_equal(q.do("allocate", "m", [1, 2, 3, 4, 5, 6]), [0, 1], "exact multiple")
    exact_equal(q.c.free_blocks(), [2, 3, 4, 5, 6, 7], "no extra block")
    exact_equal(q.do("append", "m", 7), (2, 0), "next token opens block 2")
    exact_equal(q.do("allocate", "n", [1, 2, 3, 4, 5, 6, 7]), [0, 1, 3], "2 reused, partial fresh")
    exact_equal(q.do("append", "m", 8), (2, 1), "fill")
    exact_equal(q.do("append", "m", 9), (2, 2), "fill to the end")
    exact_equal(q.do("append", "m", 10), (4, 0), "block 2 is full, so a new block")
    exact_equal(q.c.block_tokens(2), [7, 8, 9], "full block")
    q.do("allocate", "empty", [])
    exact_equal(q.c.block_table("empty"), [], "empty table")
    exact_equal(q.do("free", "empty"), [], "freeing an empty sequence frees nothing")


@check(
    req="R3",
    proves="fork shares every block without using one, and free releases only what reaches zero",
)
def fork_shares_everything(sol):
    p = Pair(sol, 8, 2)
    p.do("allocate", "a", [1, 2, 3])  # blocks 0 (1,2) and 1 (3)
    exact_equal(p.do("fork", "a", "b"), [0, 1], "child table")
    exact_equal(p.c.free_blocks(), [2, 3, 4, 5, 6, 7], "fork uses no block")
    exact_equal([p.c.refcount(0), p.c.refcount(1)], [2, 2], "refcounts")
    exact_equal(p.c.tokens("b"), [1, 2, 3], "child tokens")
    p.do("fork", "b", "c")
    exact_equal([p.c.refcount(0), p.c.refcount(1), p.c.refcount(2)], [3, 3, 0], "three owners")
    exact_equal(p.do("free", "b"), [], "b held nothing alone")
    exact_equal([p.c.refcount(0), p.c.refcount(1)], [2, 2], "two owners left")
    exact_equal(p.do("free", "a"), [], "a held nothing alone either")
    exact_equal(p.c.tokens("c"), [1, 2, 3], "c intact")
    exact_equal(p.do("free", "c"), [0, 1], "the last owner frees both")
    p.do("allocate", "e", [])
    exact_equal(p.do("fork", "e", "e2"), [], "forking an empty sequence")
    exact_equal(p.do("append", "e2", 4), (0, 0), "independent growth")
    exact_equal(p.c.tokens("e"), [], "parent unchanged")


@check(
    req="R3",
    proves="copy on write: the appender moves to a copy, the owner left behind writes in place",
)
def copy_on_write_partial_block(sol):
    p = Pair(sol, 8, 4)
    p.do("allocate", "a", [1, 2, 3, 4, 5, 6])  # blocks 0 and 1 (5, 6)
    p.do("fork", "a", "b")
    exact_equal(p.do("append", "a", 7), (2, 2), "copy goes to block 2, token at offset 2")
    exact_equal(p.c.block_table("a"), [0, 2], "a moved")
    exact_equal(p.c.block_tokens(2), [5, 6, 7], "copy plus the new token")
    exact_equal(p.c.block_table("b"), [0, 1], "b stays")
    exact_equal(p.c.block_tokens(1), [5, 6], "old block untouched")
    exact_equal([p.c.refcount(1), p.c.refcount(2)], [1, 1], "old block lost one owner")
    exact_equal(p.do("append", "b", 8), (1, 2), "b is now the only owner and writes in place")
    exact_equal(p.c.free_blocks(), [3, 4, 5, 6, 7], "no second copy was made")
    exact_equal(p.c.tokens("a"), [1, 2, 3, 4, 5, 6, 7], "a tokens")
    exact_equal(p.c.tokens("b"), [1, 2, 3, 4, 5, 6, 8], "b tokens")
    p.do("fork", "b", "c")
    exact_equal(p.do("append", "c", 9), (3, 3), "c copies [5, 6, 8] and adds 9")
    exact_equal(p.c.block_tokens(3), [5, 6, 8, 9], "full copy")
    exact_equal(p.c.refcount(0), 3, "the shared full block has three owners")
    # three owners of one partial block: each copy lowers the count, the last owner writes in place
    r = Pair(sol, 10, 4)
    r.do("allocate", "a", [1, 2])
    r.do("fork", "a", "a2")
    r.do("fork", "a", "a3")
    exact_equal(r.c.refcount(0), 3, "three owners")
    exact_equal(r.do("append", "a2", 7), (1, 2), "first copy")
    exact_equal(r.do("append", "a", 8), (2, 2), "second copy")
    exact_equal(r.c.refcount(0), 1, "one owner left")
    exact_equal(r.do("append", "a3", 9), (0, 2), "the last owner writes in place")
    exact_equal(r.c.free_blocks(), [3, 4, 5, 6, 7, 8, 9], "exactly two copies were made")


@check(
    req="R3",
    proves="a shared full block is never copied: appends open a fresh block and the sharing stays",
)
def full_blocks_are_never_copied(sol):
    p = Pair(sol, 8, 2)
    p.do("allocate", "a", [1, 2, 3, 4])  # two full blocks, 0 and 1
    p.do("fork", "a", "b")
    exact_equal(p.do("append", "a", 5), (2, 0), "a opens a fresh block")
    exact_equal([p.c.refcount(0), p.c.refcount(1)], [2, 2], "the full blocks stay shared")
    exact_equal(p.c.block_table("a"), [0, 1, 2], "a table")
    exact_equal(p.c.block_table("b"), [0, 1], "b table")
    exact_equal(p.do("append", "b", 6), (3, 0), "b opens its own fresh block")
    exact_equal(p.c.free_blocks(), [4, 5, 6, 7], "two blocks used in total")
    exact_equal(p.do("free", "a"), [2], "only a's own block reaches zero")
    exact_equal(p.do("free", "b"), [0, 1, 3], "then everything else")
    exact_equal(p.c.free_blocks(), [0, 1, 2, 3, 4, 5, 6, 7], "all free")


# --------------------------------------------------------------------------- prefix sharing


@check(
    req="R4",
    proves="a block is shared only when the whole prefix matches, never on equal block contents",
)
def prefix_sharing_needs_the_whole_prefix(sol):
    p = Pair(sol, 14, 2)
    exact_equal(p.do("allocate", "a", [1, 2, 3, 4]), [0, 1], "a")
    exact_equal(
        p.do("allocate", "b", [1, 2, 3, 4, 5]), [0, 1, 2], "full blocks reused, partial fresh"
    )
    exact_equal([p.c.refcount(0), p.c.refcount(1), p.c.refcount(2)], [2, 2, 1], "refcounts")
    # same block contents (3, 4) behind a different prefix: not shared
    exact_equal(p.do("allocate", "c", [9, 9, 3, 4]), [3, 4], "contents equal, prefix differs")
    exact_equal(p.do("allocate", "d", [5, 6, 1, 2]), [5, 6], "block (1, 2) behind another prefix")
    # the first block matches, the second block does not
    exact_equal(p.do("allocate", "e", [1, 2, 7, 8]), [0, 7], "share the first, fresh second")
    exact_equal(p.do("allocate", "f", [1, 2, 3]), [0, 8], "a partial last block is never shared")
    exact_equal(p.do("allocate", "g", [1, 2, 3]), [0, 9], "not even by identical partial content")
    exact_equal(p.c.refcount(8), 1, "f's partial block")
    # a prompt that is one block longer than a shared one, with the same start
    exact_equal(p.do("allocate", "h", [1, 2, 3, 4, 5, 6]), [0, 1, 10], "(5, 6) after (1, 2, 3, 4)")
    exact_equal(p.do("allocate", "i", [3, 4]), [11], "the block (3, 4) alone is a different key")
    exact_equal(p.c.refcount(0), 6, "block 0 is shared by a, b, e, f, g, h")


@check(
    req="R4",
    proves="the index follows live blocks: appends register, frees unregister, duplicates stay out",
)
def prefix_index_tracks_live_blocks(sol):
    # a freed block must not be found again, even when its number is taken by someone else
    p = Pair(sol, 12, 2)
    p.do("allocate", "a", [1, 2, 3, 4])  # 0, 1
    exact_equal(p.do("free", "a"), [0, 1], "all freed")
    exact_equal(p.do("allocate", "x", [8, 8]), [0], "block 0 is reused for other tokens")
    exact_equal(p.do("allocate", "y", [1, 2]), [1], "no stale hit on block 0")
    exact_equal(p.c.refcount(0), 1, "block 0 belongs to x alone")
    exact_equal(p.c.invariants()["indexed"], 2, "(8, 8) and (1, 2); the freed keys are gone")
    # a block that fills through append is registered
    p.do("allocate", "z", [5])
    exact_equal(p.do("append", "z", 6), (2, 1), "fills block 2")
    exact_equal(p.do("allocate", "zz", [5, 6, 7]), [2, 3], "the appended block is reused")
    # a block that fills through the copy of copy on write is registered too
    p.do("allocate", "p", [3, 4, 5])  # (3, 4) is block 4, partial (5) is block 5
    p.do("fork", "p", "q")
    exact_equal(p.do("append", "q", 6), (6, 1), "q copies [5] and fills it")
    exact_equal(p.do("allocate", "r", [3, 4, 5, 6]), [4, 6], "both full blocks are found")
    # a full block whose key is taken stays out of the index, even after the earlier block is freed
    p.do("allocate", "u", [7, 8])  # block 7 registered under (7, 8)
    p.do("allocate", "w", [7])  # block 8
    exact_equal(p.do("append", "w", 8), (8, 1), "duplicate of u's block")
    # the key still belongs to the earlier block: a prompt now finds u's block 7, not w's block 8
    exact_equal(p.do("allocate", "k", [7, 8]), [7], "the earlier block keeps the key")
    exact_equal(p.do("free", "k"), [], "k held nothing alone")
    p.do("append", "w", 9)
    exact_equal(p.do("append", "w", 10), (9, 1), "block 9 fills; key (7, 8, 9, 10) is new")
    exact_equal(p.do("free", "u"), [7], "u's block goes, with its entry")
    # block 0 of the prompt is a miss; block 1 is a hit on w's block 9. Lookups are independent.
    exact_equal(p.do("allocate", "v", [7, 8, 9, 10, 11]), [7, 9, 10], "miss then hit")
    exact_equal(p.c.refcount(9), 2, "w's block is shared with v")
    # v registered its own fresh block 7 under (7, 8): t finds that one, not w's duplicate block 8
    exact_equal(p.do("allocate", "t", [7, 8]), [7], "the block v registered")
    exact_equal(p.c.refcount(8), 1, "w's duplicate block is private")


# --------------------------------------------------------------------------- failure modes


@check(
    req="R5",
    proves="OutOfBlocks changes nothing, and counts only the fresh blocks an operation needs",
)
def out_of_blocks_is_atomic(sol):
    p = Pair(sol, 4, 2, inv=True)
    p.do("allocate", "a", [1, 2, 3, 4, 5])  # blocks 0, 1, 2; one free
    exact_equal(p.do("allocate", "b", [7, 8, 9, 10]), "oob", "needs 2 fresh blocks, 1 is free")
    exact_equal(p.c.free_blocks(), [3], "nothing was taken")
    # two blocks of this prompt are reused, two are not: the failure must not keep the references
    exact_equal(p.do("allocate", "c", [1, 2, 3, 4, 50, 51, 52, 53]), "oob", "needs 2 fresh blocks")
    exact_equal([p.c.refcount(0), p.c.refcount(1)], [1, 1], "no leaked reference to reused blocks")
    exact_equal(p.do("allocate", "b", [7, 8]), [3], "the cache still works after a failure")
    p.do("free", "b")
    # reused blocks cost nothing: this prompt needs 1 fresh block
    exact_equal(p.do("allocate", "d", [1, 2, 3, 4, 6]), [0, 1, 3], "fits with one free block")
    exact_equal(p.c.free_blocks(), [], "full")
    exact_equal(p.do("allocate", "e", [1, 2, 3, 4]), [0, 1], "needs no fresh block, none free")
    exact_equal(p.do("append", "a", 6), (2, 1), "in place needs no block")
    exact_equal(p.do("append", "a", 7), "oob", "a's block is full and nothing is free")
    exact_equal(p.c.tokens("a"), [1, 2, 3, 4, 5, 6], "a unchanged")
    p.do("fork", "d", "d2")
    exact_equal(p.do("append", "d2", 7), "oob", "copy on write needs a block")
    exact_equal(p.c.refcount(3), 2, "the shared block still has both owners")
    exact_equal(p.c.block_table("d2"), [0, 1, 3], "d2 has not moved")
    exact_equal(p.do("free", "a"), [2], "free a")
    exact_equal(p.do("append", "d2", 7), (2, 1), "now the copy fits")
    exact_equal(p.do("allocate", "d", [1] * 100), "value", "an existing id is a ValueError first")
    q = Pair(sol, 4, 2)
    exact_equal(q.do("allocate", "big", list(range(9))), "oob", "5 blocks never fit in 4")
    exact_equal(q.do("allocate", "fits", list(range(8))), [0, 1, 2, 3], "4 blocks fit exactly")


@check(
    req="R6",
    proves="error types for unknown or duplicate ids and bad block numbers, with no state change",
)
def errors_and_double_free(sol):
    p = Pair(sol, 5, 2)
    p.do("allocate", "a", [1, 2, 3])
    exact_equal(p.do("free", "a"), [0, 1], "free")
    exact_equal(p.do("free", "a"), "key", "double free")
    exact_equal(p.do("allocate", "a", [4]), [0], "an id can be reused after free")
    exact_equal(p.do("allocate", "a", [5, 6]), "value", "duplicate id")
    exact_equal(p.do("fork", "a", "a"), "value", "child id is the parent")
    p.do("fork", "a", "b")
    exact_equal(p.do("fork", "a", "b"), "value", "child exists")
    exact_equal(p.do("fork", "nope", "c"), "key", "unknown parent")
    exact_equal(p.do("fork", "nope", "a"), "key", "unknown parent wins over an existing child")
    exact_equal(p.do("append", "nope", 1), "key", "append to unknown id")
    exact_equal(p.do("block_table", "nope"), "key", "block_table")
    exact_equal(p.do("tokens", "nope"), "key", "tokens")
    for bad in (-1, 5, 99):
        exact_equal(p.do("block_tokens", bad), "index", f"block_tokens({bad})")
        exact_equal(p.do("refcount", bad), "index", f"refcount({bad})")
    for args in ((0, 4), (4, 0), (-3, 2), (3, -2), (0, 0)):
        raises(ValueError, sol.PagedKVCache, *args)
    sol.PagedKVCache(1, 1)  # the smallest legal cache


@check(
    req="R7",
    proves="invariants() reports free, used, shared, references and indexed, correct at every step",
)
def invariants_report(sol):
    p = Pair(sol, 8, 2, inv=True)
    exact_equal(
        p.c.invariants(),
        {"free": 8, "used": 0, "shared": 0, "references": 0, "indexed": 0},
        "empty cache",
    )
    p.do("allocate", "a", [1, 2, 3, 4, 5])  # 0 (1,2) 1 (3,4) 2 (5)
    exact_equal(
        p.c.invariants(),
        {"free": 5, "used": 3, "shared": 0, "references": 3, "indexed": 2},
        "after allocate",
    )
    p.do("fork", "a", "b")
    p.do("allocate", "c", [1, 2, 3, 4])
    # blocks 0 and 1 have 3 owners, block 2 has 2: used 3, shared 3, references 3 + 3 + 2 = 8
    exact_equal(
        p.c.invariants(),
        {"free": 5, "used": 3, "shared": 3, "references": 8, "indexed": 2},
        "after fork and a prefix hit",
    )
    p.do("append", "b", 6)  # copy of block 2 becomes block 3 and fills: registered
    # owners: 0:3, 1:3, 2:1, 3:1. used 4, shared 2, references a3 + b3 + c2 = 8, three entries
    exact_equal(
        p.c.invariants(),
        {"free": 4, "used": 4, "shared": 2, "references": 8, "indexed": 3},
        "after copy on write",
    )
    for name in ("a", "b", "c"):
        p.do("free", name)
    exact_equal(
        p.c.invariants(),
        {"free": 8, "used": 0, "shared": 0, "references": 0, "indexed": 0},
        "everything freed",
    )


@check(
    req="R8",
    proves="returned lists and the caller's prompt are copies, and instances share no state",
)
def returned_state_is_copied(sol):
    c = sol.PagedKVCache(6, 2)
    prompt = [1, 2, 3]
    table = c.allocate("a", prompt)
    table.append(99)
    table[0] = 77
    prompt.append(9)
    prompt[0] = 55
    exact_equal(c.block_table("a"), [0, 1], "allocate result is a copy")
    exact_equal(c.tokens("a"), [1, 2, 3], "the prompt is copied")
    c.block_table("a").append(5)
    c.tokens("a").append(5)
    c.tokens("a")[0] = 4
    c.block_tokens(0).append(5)
    c.block_tokens(0)[0] = 6
    c.free_blocks().append(1)
    c.free_blocks().clear()
    exact_equal(c.block_table("a"), [0, 1], "block_table is a copy")
    exact_equal(c.tokens("a"), [1, 2, 3], "tokens is a copy")
    exact_equal(c.block_tokens(0), [1, 2], "block_tokens is a copy")
    exact_equal(c.free_blocks(), [2, 3, 4, 5], "free_blocks is a copy")
    child = c.fork("a", "b")
    child.append(1)
    exact_equal(c.block_table("b"), [0, 1], "fork result is a copy")
    c.append("b", 8)  # copy on write: b moves to block 2
    exact_equal(c.tokens("a"), [1, 2, 3], "a untouched by b's append")
    freed = c.free("a")
    freed.append(42)
    exact_equal(c.free_blocks(), [1, 3, 4, 5], "free result is a copy")
    inv = c.invariants()
    inv["free"] = -1
    exact_equal(c.invariants()["free"], 4, "invariants dict is fresh")
    d1, d2 = sol.PagedKVCache(3, 2), sol.PagedKVCache(3, 2)
    d1.allocate("x", [1, 2, 3])
    exact_equal(d2.free_blocks(), [0, 1, 2], "second instance is empty")
    exact_equal(d2.allocate("x", [4]), [0], "the same id is free in the other instance")
    d3 = sol.PagedKVCache(3, 2)
    exact_equal(d3.free_blocks(), [0, 1, 2], "a new instance starts clean")
    exact_equal(d3.invariants()["indexed"], 0, "a new instance has an empty prefix index")


# --------------------------------------------------------------------------- state machine


def random_ops(pair, g, steps, alphabet):
    """Drive `steps` random operations on a Pair. Ids and tokens come from small pools so that
    duplicate ids, reused prefixes and equal blocks happen often, and capacity is small so that
    OutOfBlocks does too. Most targets are live sequences, so appends and forks do real work."""
    m = pair.m
    ids = list(range(6))

    def target():
        live = list(m.toks)
        if live and g.random() < 0.85:
            return live[int(g.integers(0, len(live)))]
        return int(g.choice(ids))

    for _ in range(steps):
        r = float(g.random())
        if r < 0.22:
            live = list(m.toks)
            toks = []
            if live and g.random() < 0.6:
                base = m.toks[live[int(g.integers(0, len(live)))]]
                toks = base[: int(g.integers(0, len(base) + 1))]
            toks = toks + [int(t) for t in g.integers(0, alphabet, int(g.integers(0, 2 * m.b + 2)))]
            pair.do("allocate", int(g.choice(ids)), toks)
        elif r < 0.56:
            pair.do("append", target(), int(g.integers(0, alphabet)))
        elif r < 0.72:
            pair.do("fork", target(), int(g.choice(ids)))
        elif r < 0.90:
            pair.do("free", target())
        elif r < 0.95:
            pair.do("block_table" if g.random() < 0.5 else "tokens", target())
        else:
            blk = int(g.integers(-1, m.n + 1))
            pair.do("refcount" if g.random() < 0.5 else "block_tokens", blk)


@check(
    req="R9",
    proves="820 random operations on five cache shapes agree with the model after every call",
)
def random_state_machine(sol):
    # (blocks, block size, seed, steps, alphabet). The alphabet is tiny so prefixes collide.
    shapes = [
        (12, 2, 101, 200, 2),
        (18, 3, 202, 200, 2),
        (8, 1, 303, 100, 2),
        (20, 4, 404, 120, 3),
        (9, 2, 505, 200, 2),
    ]
    totals = dict.fromkeys(("hit", "cow", "oob", "dup", "reg_append"), 0)
    for n, b, seed, steps, alphabet in shapes:
        p = Pair(sol, n, b, inv=True)
        random_ops(p, rng(seed), steps, alphabet)
        for k in totals:
            totals[k] += p.m.events[k]
    # the walk must actually reach the interesting situations, or the check proves little
    expect(all(v >= 2 for v in totals.values()), f"the random walk is too tame: {totals}")
