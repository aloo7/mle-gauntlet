"""Alternate: no stored refcounts and no heap. Counts are derived from the block tables on demand.

Different from the reference in four ways: a refcount is a scan over every table, the free blocks
are the numbers missing from the tables, the lowest free block is `min` of that set, and the
prefix index records its entries in a plain dict that is rebuilt after every release instead of
being cleaned per block. Block contents live in one dict keyed by block number.
"""


class OutOfBlocks(RuntimeError):
    pass


class PagedKVCache:
    def __init__(self, num_blocks, block_size):
        if num_blocks < 1 or block_size < 1:
            raise ValueError("sizes must be positive")
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.tables = {}
        self.seq_tokens = {}
        self.content = {}
        self.index = {}

    # derived state -----------------------------------------------------------
    def _used(self):
        return {b for t in self.tables.values() for b in t}

    def _free_set(self):
        return set(range(self.num_blocks)) - self._used()

    def _count(self, block):
        return sum(t.count(block) for t in self.tables.values())

    def _fresh(self, k):
        return sorted(self._free_set())[:k]

    def _fill(self, block, seq_tokens):
        key = tuple(seq_tokens)
        if key not in self.index:
            self.index[key] = block

    # operations --------------------------------------------------------------
    def allocate(self, seq_id, tokens):
        if seq_id in self.tables:
            raise ValueError(seq_id)
        toks = list(tokens)
        size = self.block_size
        starts = range(0, len(toks), size)
        chunks = [toks[i : i + size] for i in starts]
        keys = [tuple(toks[: i + len(chunk)]) for i, chunk in zip(starts, chunks, strict=True)]
        # block number for a full block already in the index, None where a fresh block is needed
        plan = [
            self.index.get(key) if len(chunk) == size else None
            for chunk, key in zip(chunks, keys, strict=True)
        ]
        need = sum(p is None for p in plan)
        fresh = self._fresh(need)
        if len(fresh) < need:
            raise OutOfBlocks(seq_id)
        fresh = iter(fresh)
        table = []
        for chunk, key, hit in zip(chunks, keys, plan, strict=True):
            if hit is not None:
                table.append(hit)
                continue
            block = next(fresh)
            self.content[block] = list(chunk)
            if len(chunk) == size:
                self._fill(block, key)
            table.append(block)
        self.tables[seq_id] = table
        self.seq_tokens[seq_id] = toks
        return table[:]

    def append(self, seq_id, token):
        if seq_id not in self.tables:
            raise KeyError(seq_id)
        table, toks = self.tables[seq_id], self.seq_tokens[seq_id]
        size = self.block_size
        if len(toks) % size == 0:
            fresh = self._fresh(1)
            if not fresh:
                raise OutOfBlocks(seq_id)
            block = fresh[0]
            self.content[block] = []
            table.append(block)
        elif self._count(table[-1]) > 1:
            fresh = self._fresh(1)
            if not fresh:
                raise OutOfBlocks(seq_id)
            block = fresh[0]
            self.content[block] = self.content[table[-1]][:]
            table[-1] = block
        else:
            block = table[-1]
        self.content[block].append(token)
        toks.append(token)
        if len(self.content[block]) == size:
            self._fill(block, toks)
        return block, len(self.content[block]) - 1

    def fork(self, parent_id, child_id):
        if parent_id not in self.tables:
            raise KeyError(parent_id)
        if child_id in self.tables:
            raise ValueError(child_id)
        self.tables[child_id] = self.tables[parent_id][:]
        self.seq_tokens[child_id] = self.seq_tokens[parent_id][:]
        return self.tables[child_id][:]

    def free(self, seq_id):
        if seq_id not in self.tables:
            raise KeyError(seq_id)
        before = self._used()
        del self.tables[seq_id], self.seq_tokens[seq_id]
        gone = before - self._used()
        # rebuild the index without the entries whose block just went away
        self.index = {k: b for k, b in self.index.items() if b not in gone}
        for block in gone:
            del self.content[block]
        return sorted(gone)

    # queries -----------------------------------------------------------------
    def block_table(self, seq_id):
        return self.tables[seq_id][:]

    def tokens(self, seq_id):
        return self.seq_tokens[seq_id][:]

    def _valid(self, block):
        if not 0 <= block < self.num_blocks:
            raise IndexError(block)

    def block_tokens(self, block):
        self._valid(block)
        return self.content.get(block, [])[:]

    def refcount(self, block):
        self._valid(block)
        return self._count(block)

    def free_blocks(self):
        return sorted(self._free_set())

    def invariants(self):
        used = self._used()
        counts = [self._count(b) for b in used]
        assert sum(counts) == sum(len(t) for t in self.tables.values())
        assert set(self.content) == used
        assert all(b in used for b in self.index.values())
        return {
            "free": self.num_blocks - len(used),
            "used": len(used),
            "shared": sum(1 for c in counts if c > 1),
            "references": sum(counts),
            "indexed": len(self.index),
        }
