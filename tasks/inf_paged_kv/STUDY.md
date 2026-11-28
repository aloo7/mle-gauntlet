# Study notes: inf_paged_kv

## The concept
A transformer server stores the keys and values of every token it has already processed (the KV cache). Giving each request one contiguous buffer wastes memory, because the final length is unknown. Paged attention cuts the cache into fixed size blocks and gives each request a block table, a list of physical block numbers, exactly like a page table in an operating system. The part that is hard to get right is the block manager that sits under it: who owns which block, when a block may be shared, and what happens when memory runs out. This task is that manager with the tensors left out. The tokens stand in for the keys and values, because two sequences have the same cached values for a block exactly when they have the same tokens up to the end of that block.

## Why the naive approach fails
* **A free list used as a stack or a queue.** The block you get depends on the history of frees. The spec says the lowest free number, so runs are reproducible and a test can say which block it expects. It takes a heap, a sorted set or a scan.
* **Sharing blocks after a fork without counting owners.** Without a refcount, the first `free` gives back blocks the sibling still uses.
* **Writing into a shared partial block.** The sibling then sees tokens it never produced. The appender must get a private copy, and only the appender, so that the other sequence can later write in place.
* **Copying too much.** A full block is never written again, so it is never copied. The old owner's refcount must also drop when its sibling moves away, or it will copy again for nothing.
* **Keying the prefix index by a block's own tokens.** Equal tokens behind a different prefix have different keys and values. The key is the whole prefix up to the end of the block.
* **A stale index.** When a block is freed its entry must go. Its number is reused by other tokens, and a later prompt that matches the old key would be handed a block that now holds something else.
* **Failing halfway.** If `allocate` takes three blocks and then finds the fourth is missing, nothing may have changed. Counting what is needed first, with reused blocks costing nothing, and only then acting, is the simple way.
* **Python indexing.** `refcount(-1)` silently answers for the last block unless the range is checked.

## What each check proves
* `basic_allocate_append_free`: the layout the spec gives: `ceil(n / B)` blocks, offsets returned by `append`, the freed blocks reported and an unused block holding nothing.
* `lowest_free_block_first`: every fresh block, including the copy of copy on write, is the lowest free one however blocks were freed, and `free` reports blocks in ascending order even when the table is not ascending.
* `block_boundaries`: empty prompts, exact multiples of the block size with no spare block, the append that opens a block, and block size 1.
* `fork_shares_everything`: a fork uses no block, refcounts follow the number of owners, and freeing a sibling releases only the blocks that reach zero.
* `copy_on_write_partial_block`: the appender moves to a copy that holds the old tokens plus the new one, the other owner is untouched and then writes in place, and three owners make exactly two copies.
* `full_blocks_are_never_copied`: after a fork on a block boundary the full blocks stay shared and appends open fresh blocks.
* `prefix_sharing_needs_the_whole_prefix`: equal block contents behind a different prefix are not shared, a partial last block is never shared, and a miss on one block does not hide a hit on the next.
* `prefix_index_tracks_live_blocks`: a freed block is not found again, blocks filled by append or by a copy are registered, a duplicate block stays out of the index, and lookups after a miss still hit.
* `out_of_blocks_is_atomic`: `OutOfBlocks` leaves everything as it was (including the refcounts of blocks the failed prompt would have reused), reused blocks cost nothing, a copy on write needs a free block, and an id error comes before a capacity error.
* `errors_and_double_free`: `KeyError`, `ValueError` and `IndexError` in the right places, a second `free` fails, negative block numbers are rejected, and the constructor validates its sizes.
* `invariants_report`: the five counts are right at every step of a scenario worked out by hand, including after a copy and a prefix hit.
* `returned_state_is_copied`: every list the cache returns, and the caller's prompt, are copies, and two caches share nothing.
* `random_state_machine`: 820 random operations on five cache shapes are compared with a model after every call, so interactions that no hand scenario covers show up (a fork of a fork, a prefix hit on a block another sequence filled, failure in the middle of a busy cache).

## Five likely questions
1. **Why is the prefix index key the whole prefix and not the block's tokens?** The cached keys and values of a block depend on every earlier token through attention. Two blocks with equal tokens behind different prefixes hold different values, so they cannot be shared.
2. **Why copy on write only for a shared partial block?** A full block is never written to again, so sharing it is safe forever. A partial block will be written by the next append, which is the moment two owners would collide.
3. **Why must `OutOfBlocks` be atomic, and how do you get it cheaply?** A server that catches the error and retries or preempts another request needs the cache to be exactly as before. Count the fresh blocks first (misses plus a partial block, or one for a copy), compare with the free count, and only then change anything.
4. **What goes wrong with a stale index entry?** After the block is freed and its number is given to other tokens, a prompt matching the old key gets that block. The model then reads another prompt's keys and values and produces wrong text with no error.
5. **How would you test a manager like this?** Write a small model that derives everything from the block tables, drive both with random operations from a small pool of ids and tokens so that collisions are common, and compare every observable after every call, including which exception was raised. The hand scenarios check the model itself.
