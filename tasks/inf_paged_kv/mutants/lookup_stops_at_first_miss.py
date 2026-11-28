# MUTANT: Prefix lookup stops at the first block that is not in the index; later full blocks are never looked up.
# WHY: Prefix caching is usually described as the longest matching prefix, which sounds like stopping at the first miss.
import heapq


class OutOfBlocks(Exception):
    """Raised when an operation needs more fresh blocks than are free."""


class PagedKVCache:
    def __init__(self, num_blocks, block_size):
        if num_blocks < 1 or block_size < 1:
            raise ValueError("num_blocks and block_size must be at least 1")
        self.n = num_blocks
        self.b = block_size
        self._refs = [0] * num_blocks
        self._data = [[] for _ in range(num_blocks)]
        self._key = [None] * num_blocks  # prefix key a block is registered under, if any
        self._index = {}
        self._free = list(range(num_blocks))  # already a valid min-heap
        self._seqs = {}  # seq_id -> [table, tokens]

    # ------------------------------------------------------------------ helpers
    def _take(self):
        return heapq.heappop(self._free)

    def _release(self, block):
        if self._key[block] is not None:
            del self._index[self._key[block]]
            self._key[block] = None
        self._data[block] = []
        heapq.heappush(self._free, block)

    def _register(self, block, tokens):
        """Called when `block` has just become full; `tokens` are all tokens of its sequence."""
        key = tuple(tokens)
        if key not in self._index:
            self._index[key] = block
            self._key[block] = key

    def _get(self, seq_id):
        if seq_id not in self._seqs:
            raise KeyError(seq_id)
        return self._seqs[seq_id]

    # --------------------------------------------------------------- operations
    def allocate(self, seq_id, tokens):
        if seq_id in self._seqs:
            raise ValueError(f"sequence {seq_id!r} exists")
        toks = list(tokens)
        full, rest = divmod(len(toks), self.b)
        hits = []
        for i in range(full):
            miss = None in hits
            hits.append(None if miss else self._index.get(tuple(toks[: self.b * (i + 1)])))
        needed = hits.count(None) + (1 if rest else 0)
        if needed > len(self._free):
            raise OutOfBlocks(f"need {needed} blocks, {len(self._free)} free")
        table = []
        for i in range(full):
            block = hits[i]
            if block is None:
                block = self._take()
                self._data[block] = toks[i * self.b : (i + 1) * self.b]
                self._register(block, toks[: (i + 1) * self.b])
            self._refs[block] += 1
            table.append(block)
        if rest:
            block = self._take()
            self._data[block] = toks[full * self.b :]
            self._refs[block] = 1
            table.append(block)
        self._seqs[seq_id] = [table, toks]
        return list(table)

    def append(self, seq_id, token):
        table, toks = self._get(seq_id)
        if len(toks) % self.b == 0:
            if not self._free:
                raise OutOfBlocks("no free block")
            block = self._take()
            self._refs[block] = 1
            table.append(block)
        else:
            block = table[-1]
            if self._refs[block] > 1:
                if not self._free:
                    raise OutOfBlocks("no free block for copy on write")
                new = self._take()
                self._data[new] = list(self._data[block])
                self._refs[block] -= 1
                self._refs[new] = 1
                table[-1] = block = new
        self._data[block].append(token)
        toks.append(token)
        if len(self._data[block]) == self.b:
            self._register(block, toks)
        return block, len(self._data[block]) - 1

    def fork(self, parent_id, child_id):
        table, toks = self._get(parent_id)
        if child_id in self._seqs:
            raise ValueError(f"sequence {child_id!r} exists")
        for block in table:
            self._refs[block] += 1
        self._seqs[child_id] = [list(table), list(toks)]
        return list(table)

    def free(self, seq_id):
        table, _ = self._get(seq_id)
        del self._seqs[seq_id]
        freed = []
        for block in table:
            self._refs[block] -= 1
            if self._refs[block] == 0:
                self._release(block)
                freed.append(block)
        return sorted(freed)

    # ------------------------------------------------------------------ queries
    def block_table(self, seq_id):
        return list(self._get(seq_id)[0])

    def tokens(self, seq_id):
        return list(self._get(seq_id)[1])

    def _check_block(self, block):
        if not 0 <= block < self.n:
            raise IndexError(block)

    def block_tokens(self, block):
        self._check_block(block)
        return list(self._data[block])

    def refcount(self, block):
        self._check_block(block)
        return self._refs[block]

    def free_blocks(self):
        return sorted(self._free)

    def invariants(self):
        refs = [0] * self.n
        for table, toks in self._seqs.values():
            assert len(table) == -(-len(toks) // self.b), "table length"
            assert len(set(table)) == len(table), "block listed twice"
            for block in table:
                refs[block] += 1
        assert refs == self._refs, "refcounts disagree with the tables"
        assert sorted(self._free) == [b for b in range(self.n) if refs[b] == 0], "free list"
        for b in range(self.n):
            assert refs[b] > 0 or (not self._data[b] and self._key[b] is None), "stale free block"
            assert len(self._data[b]) <= self.b, "block overfull"
        for key, block in self._index.items():
            assert self._key[block] == key, "index entry points at a block with another key"
            assert len(self._data[block]) == self.b, "a partial block is registered"
        used = [r for r in refs if r > 0]
        return {
            "free": len(self._free),
            "used": len(used),
            "shared": sum(r >= 2 for r in used),
            "references": sum(refs),
            "indexed": len(self._index),
        }
