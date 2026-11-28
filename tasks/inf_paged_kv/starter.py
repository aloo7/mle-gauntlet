"""A first attempt at a paged KV cache manager.

It allocates and appends, and it looks fine on one sequence. Fork, sharing, failure handling and
the free list are not finished.
"""


class OutOfBlocks(Exception):
    pass


class PagedKVCache:
    def __init__(self, num_blocks, block_size):
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.free_list = list(range(num_blocks))[::-1]  # a stack: pop() gives the lowest block
        self.tables = {}
        self.blocks = {i: [] for i in range(num_blocks)}

    def _take(self):
        if not self.free_list:
            raise OutOfBlocks("no free block")
        return self.free_list.pop()

    def allocate(self, seq_id, tokens):
        if seq_id in self.tables:
            raise ValueError(seq_id)
        table = []
        for i in range(0, len(tokens), self.block_size):
            block = self._take()
            self.blocks[block] = list(tokens[i : i + self.block_size])
            table.append(block)
        self.tables[seq_id] = table
        return table

    def append(self, seq_id, token):
        table = self.tables[seq_id]
        if not table or len(self.blocks[table[-1]]) == self.block_size:
            table.append(self._take())
        block = table[-1]
        self.blocks[block].append(token)
        return block, len(self.blocks[block]) - 1

    def fork(self, parent_id, child_id):
        if child_id in self.tables:
            raise ValueError(child_id)
        self.tables[child_id] = list(self.tables[parent_id])
        return self.tables[child_id]

    def free(self, seq_id):
        freed = []
        for block in self.tables.pop(seq_id):
            self.free_list.append(block)
            freed.append(block)
        return freed

    def block_table(self, seq_id):
        return self.tables[seq_id]

    def tokens(self, seq_id):
        return [t for block in self.tables[seq_id] for t in self.blocks[block]]

    def block_tokens(self, block):
        return self.blocks[block]

    def refcount(self, block):
        return sum(block in table for table in self.tables.values())

    def free_blocks(self):
        return sorted(self.free_list)

    def invariants(self):
        used = len(self.num_blocks * [0]) - len(self.free_list)
        return {
            "free": len(self.free_list),
            "used": used,
            "shared": 0,
            "references": sum(len(t) for t in self.tables.values()),
            "indexed": 0,
        }
