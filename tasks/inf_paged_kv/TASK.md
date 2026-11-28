# inf_paged_kv: a paged KV cache block manager with copy-on-write and prefix sharing

Camp: inference. Difficulty: frontier. Estimated expert time: 90 minutes.

Write `solution.py` in pure Python (standard library only). It manages the memory blocks of a paged KV cache, the way an LLM server does: it never stores keys or values, only which token ids live in which physical block. The starter is a typical first attempt and is wrong in several places.

```python
class OutOfBlocks(Exception): ...

class PagedKVCache:
    def __init__(self, num_blocks: int, block_size: int) -> None
    def allocate(self, seq_id, tokens) -> list[int]
    def append(self, seq_id, token) -> tuple[int, int]
    def fork(self, parent_id, child_id) -> list[int]
    def free(self, seq_id) -> list[int]
    def block_table(self, seq_id) -> list[int]
    def tokens(self, seq_id) -> list[int]
    def block_tokens(self, block) -> list[int]
    def refcount(self, block) -> int
    def free_blocks(self) -> list[int]
    def invariants(self) -> dict[str, int]
```

Sequence ids are any hashable values. Token ids are Python `int`. Every block id, offset, count and token in a return value is a Python `int` (not a NumPy integer), and every list is a `list`.

## The model

There are `num_blocks` physical blocks, numbered `0 .. num_blocks - 1`, each holding at most `block_size` token ids (call it `B`). A block is **used** when at least one sequence lists it in its block table, and **free** otherwise. `refcount(b)` is the number of sequences whose block table lists `b` (a table never lists a block twice). A free block has refcount 0 and `block_tokens(b) == []`.

A sequence with `n` tokens has a block table of `ceil(n / B)` blocks, in token order. All blocks but the last are full; the last holds `n - B * (len(table) - 1)` tokens. A sequence with no tokens has an empty table.

**Fresh blocks.** Whenever a new block is needed it is the free block with the lowest number. The order in which blocks were freed does not matter.

**Prefix index.** The cache keeps one map from a *key* to a block. The key of a full block is the tuple of all tokens of the sequence up to and including that block (`tokens[:B*(i+1)]` for block `i`), not just the tokens inside the block. A block is *registered* under its key at the moment it becomes full, unless that key is already in the map (then the new block is not registered, and the map keeps the earlier block). A partial block is never registered. When a block becomes free, its entry (if it has one) is removed.

## Operations

* `allocate(seq_id, tokens)` creates a sequence holding `tokens` (possibly empty) and returns a copy of its block table. For each full block `i` of the prompt, in order, independently of the others: if the map holds the key `tokens[:B*(i+1)]`, reuse that block (its refcount goes up by 1); otherwise take a fresh block, fill it, and register it. The last block, if partial, is always a fresh block and is not registered. A miss on block `i` does not stop the lookup for block `i + 1`. Fresh blocks are taken in table order.
* `append(seq_id, token)` adds one token and returns `(block, offset)`: the block it was written to and its position in that block.
  * If the sequence has no blocks, or its last block is full, take a fresh block and write at offset 0.
  * Otherwise, if the last block has refcount 1, write into it in place.
  * Otherwise (the last block is partial and shared) copy on write: take a fresh block, give it a copy of the old block's tokens plus the new one, put it in this sequence's table in place of the old block, and lower the old block's refcount by 1. The sequence that appends is the one that moves; the other sequences keep the old block, and a full block is never copied.
  * If the block the token went into is now full, register it as described above.
* `fork(parent_id, child_id)` creates `child_id` with the same tokens and the same block table as the parent, increases the refcount of every block in it by 1, takes no fresh block, and returns a copy of the child's table.
* `free(seq_id)` removes the sequence and lowers the refcount of each block in its table by 1. Blocks that reach 0 become free. It returns the list of blocks that became free, in ascending order.
* `block_table(seq_id)` and `tokens(seq_id)` return copies of the table and of all the tokens of the sequence.
* `block_tokens(b)`, `refcount(b)` describe block `b`. `free_blocks()` lists the free blocks in ascending order.
* `invariants()` checks the internal consistency of the cache (it raises `AssertionError` if some internal bookkeeping disagrees with the block tables; the grader reads only the return value) and returns a dict with exactly these keys: `"free"` (number of free blocks), `"used"` (number of used blocks), `"shared"` (used blocks with refcount at least 2), `"references"` (sum of all refcounts) and `"indexed"` (number of entries in the prefix index).

## Requirements

* **R1 (layout).** `allocate` and `append` produce the block tables, offsets, block contents and token lists described above: `ceil(n / B)` blocks (none for an empty prompt, none extra when `n` is a multiple of `B`), an append that fills a block and the next append that starts a new one, and block sizes down to `B = 1`.
* **R2 (order).** Every fresh block is the lowest numbered free block, however blocks were freed before, for `allocate`, for `append` and for the copy made by copy on write. `free_blocks()` and the result of `free` are ascending.
* **R3 (fork).** `fork` shares every block (refcounts and tables), uses no block, and leaves both sequences independent afterwards: an append to the shared partial last block copies it (see `append`), the other sequence still sees its own tokens, and after that the remaining owner writes in place. A shared full block is never copied, so the next append of either sequence takes a fresh block and the full block keeps its refcount. `free` of one sibling frees only the blocks that reach refcount 0.
* **R4 (prefix).** Prompts share a block only when the whole token prefix up to the end of that block is identical, never because the block's own tokens happen to be equal; a partial last block is never shared; blocks that become full through `append` are registered, so a later prompt can reuse them; a registered block is not reused after it has been freed, even if its number is taken by another sequence; a full block that finds its key already taken is not registered, and stays unregistered even if the earlier block with that key is freed later.
* **R5 (atomic).** `allocate` and `append` raise `OutOfBlocks` when they need more fresh blocks than there are free ones, and then change nothing at all: no sequence is created or extended, no refcount, block content, index entry or free block changes. The number needed counts only fresh blocks, so a prompt whose blocks are mostly reused still succeeds when few blocks are free, and an append that needs a copy on write fails with no free block. An allocation that can never fit also raises `OutOfBlocks`.
* **R6 (errors).** `allocate` or `fork` with an id that already exists raises `ValueError`, and this is checked before the capacity of `allocate`. `append`, `fork` (unknown parent), `free`, `block_table` and `tokens` with an unknown id raise `KeyError`; a second `free` of the same id is such a case. If `fork` has both an unknown parent and an existing child id, `KeyError` wins. `block_tokens` and `refcount` raise `IndexError` for a block outside `[0, num_blocks)`. The constructor raises `ValueError` when `num_blocks < 1` or `block_size < 1`. A call that raises changes no state.
* **R7 (report).** `invariants()` returns the five counts above and they are correct after every operation, including on an empty cache.
* **R8 (copies).** Mutating a list returned by the cache, or the list passed to `allocate` after the call, changes nothing inside the cache. Two `PagedKVCache` objects share no state.
* **R9 (model).** After any sequence of the operations above, in any order, every observable (free list, tables, tokens, block contents, refcounts, `invariants()`, and the result or the exception type of each call) equals what the model above gives.
