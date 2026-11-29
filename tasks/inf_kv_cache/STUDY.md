# Study notes: inf_kv_cache

## The concept
When a model generates text it must not recompute attention over the whole history at every step. It stores each token's key and value once, in a cache, and a new token only computes its own query. That is exact, not an approximation: the cached result must equal a full recompute. The work is in the bookkeeping that keeps it exact once real serving conditions appear: batches whose prompts have different lengths (left padding), new tokens arriving several at a time, a sliding window that frees old keys, and speculative decoding that has to take tokens back.

## Why the naive approach fails
The textbook cache is "concatenate the new key and value, attend to everything". It breaks in five ways.
1. **Positions.** Rotary embeddings rotate each key by its position. Rotation makes a score depend on the *difference* of positions, so a constant shift of a whole row changes nothing. That is why a position bug only shows up when two pieces disagree: keys stored from the prefill with one convention, a new query numbered with another (for example the column count of the padded tensor). Rows with different padding make the two conventions differ.
2. **Masks.** A decode chunk of length `L` against a cache of length `S` needs an `L` by `S + L` mask that is causal inside the chunk. One-token decode needs no mask inside the chunk, so the bug hides until a chunk longer than one.
3. **Padding.** A padded query has no key it may attend to. Softmax over a row of minus infinities is NaN, and zero times NaN is NaN, so one pad row can poison a later matrix product.
4. **Windows.** Evicting keys before the new chunk attends removes keys the chunk's first queries still need. Renumbering the survivors after an eviction breaks the rotary positions.
5. **Rollback.** Evict down to `window` keys and a rejected draft cannot be undone: the keys it pushed out are gone. The cache must keep `window + rollback` keys, and a truncate must refuse when it would leave a later query short of keys.

## What each check proves
* `single_token_decode_without_padding`: the test everyone writes. Prefill plus one-token decode steps equal a full recompute. It also pins the rotary pair layout (neighbours, not halves).
* `padded_prefill_values`: left padded rows give real outputs from the real tokens only, padded positions are exactly `0.0` rather than NaN, and replacing the junk in the padded slots changes nothing.
* `empty_row_then_decode`: a row with no real tokens starts at position 0, next to rows with other padding.
* `positions_survive_padding_in_decode`: decode positions continue each row's own count, with a rotary base small enough that a wrong position changes the answer.
* `chunked_decode_any_split`: chunks of 1, 3, 2, 0, 4, 1 tokens match the oracle, and eight tokens one by one match the same eight in one call.
* `window_semantics`: windows of 3, 1 and 4 with chunks longer than the window, using absolute positions, then thirty decode steps past a window of 4, so positions are large and many evictions have happened.
* `prefill_longer_than_window`: a prefill of 10 tokens with window 2 still computes all ten outputs from the full input, then decodes from the shortened cache.
* `eviction_sizes`: `cache_sizes()` follows `min(size + L, window + rollback)` per row, and equals `lengths()` without a window. A last case sets `rollback = 3` with no window: rollback is independent of the window, so nothing may be capped or evicted.
* `truncate_then_append`: rollback then new tokens equals a recompute over the surviving tokens, repeated, down to the shortest row's whole length.
* `truncate_with_window`: the same with eviction, using the rollback surplus.
* `truncate_errors_leave_state`: an impossible truncate raises `ValueError` and changes nothing, including the case where a naive "n at most rollback" rule would wrongly accept a second truncate. Two ragged batches (with and without a window) put the failing row after a row that could comply, so a check of row 0 alone, or a loop that shortens rows until it meets the bad one, is caught.
* `constructor_validation`: head count and head size, window, rollback.
* `state_validation_and_reset`: decode before prefill, bad masks and shapes, failed calls leave the state intact, a second prefill starts afresh with a new batch size.
* `isolation`: inputs and weights are not written, returned tensors are private, two instances do not share a cache. A last run hands the cache trainable weights and trainable inputs and requires every prefill and decode output to be free of autograd (`requires_grad` false), which a plain run with untracked tensors can never show.

## Five likely questions
1. **Why does a constant position shift not matter, and why does the cache still care?** A rotary score depends on `pos_q - pos_k` only. Shifting every position of one row by the same amount cancels. What breaks it is mixing conventions, such as keys rotated with real positions and a query numbered by column.
2. **Why must the cache hold `window + rollback` and not `window`?** A window of `w` needs `w` keys. To undo `r` tokens the cache must still have the `w` keys that precede the new end, which means `r` more than it would otherwise keep.
3. **Why is a padded query's output exactly zero rather than whatever falls out?** A row with no allowed key is a 0/0 in softmax. The defined answer is zero, and it must be produced without NaN because later products multiply by those rows.
4. **How is a chunk longer than the window handled?** Keys come from the cache plus the chunk itself and the mask is built from positions, so every query sees exactly its own last `w` tokens. Eviction runs after attention, never before.
5. **How is ground truth obtained?** Per row, no padding, no cache, no batching: recompute the whole surviving history in float64 and cut out the new tokens. Rotary is done with complex numbers in the grader and with sine and cosine in the reference, so a shared mistake in the formula would show as a mismatch. An early version of the grader built the rotary frequencies with `torch.tensor(list)`, which is float32 under the harness default dtype, and the reference failed at about `1e-9`.
