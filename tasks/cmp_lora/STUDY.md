# Study notes: cmp_lora

## The concept
LoRA freezes a weight `W` and learns a low-rank update `scaling * B @ A` with `scaling = alpha / r`. At serving time the update is folded into the weight (merge) so the layer costs one matrix product, and taken out again (unmerge) when a different adapter must be served. Everyone writes `W += s * B @ A` and `W -= s * B @ A`.

This task asks for the version that survives production: several named adapters, merged and unmerged in any order, in float32 and bfloat16, thousands of times, without the weight drifting. Floating point addition is not associative and subtraction does not undo an addition once a rounding happened in between. The only honest way to make merge and unmerge exact inverses is to remember the original weight and to recompute the merged weight from it every time, so the weight is a function of the set of merged adapters and never of the history.

## Why the naive approach fails
1. `W -= delta` does not restore `W`. In float32, `(W + d) - d` differs from `W` in the last bit for a good share of entries. After a few hundred cycles the weight has drifted and the "unmerged" layer is a different model.
2. Merging one adapter at a time in the weight dtype rounds once per adapter. In bfloat16 (8 bits of mantissa) an update smaller than half a unit of the weight vanishes every time, so ten small adapters add up to nothing even though their sum matters. The spec asks for one rounding at the end, with every term and the sum in at least float32.
3. Order matters in a naive implementation: merge a then b gives a different last bit than b then a. The spec says the weight is a function of the set.
4. A snapshot taken when the layer is built goes stale when the caller loads a checkpoint into the weight between merges. The snapshot must be taken at the moment a merge starts from the empty state.
5. A merged adapter must not be applied twice in the forward pass, and a merged adapter must not draw a dropout mask (it would shift every random number that follows). Dropout is `F.dropout(x, p, training=True)` once per unmerged adapter in creation order, on the layer input.
6. Replacing `base.weight` with a new `Parameter` breaks the optimiser and every other reference to it. The update has to be in place, without autograd noticing.
7. A merge that fails half way (the second name is already merged) must leave nothing changed. Checking while mutating produces a layer in a state nobody can describe.
8. A checkpoint written while adapters are merged must contain the original weight. Otherwise the saved file holds the merged weight and loading it into a fresh layer and merging again applies the update twice. Loading into a merged layer has no sensible meaning and must be refused.

## What each check proves
* `construction_and_zero_init` (the obvious one): the layer wraps the given module (no copy), freezes it, creates `A` and `B` with the right shapes, and the new adapter changes nothing because `B` starts at zero.
* `unmerged_forward_matches_float64`: the forward pass equals base plus `scaling * B(A(x))` against a float64 truth, for several adapters, ranks and leading dimensions.
* `gradients_reach_adapters_only`: `A` and `B` get exactly the gradients of the formula, the base weight and bias get none.
* `dropout_masks_are_pinned`: with a seeded global generator the masks are the ones `F.dropout` produces, one per adapter in creation order, on the layer input and not on a hidden activation.
* `merged_adapters_skip_dropout`: merged adapters, eval mode and `p = 0` consume no random numbers, checked by the state of the generator afterwards.
* `merged_forward_equals_unmerged`: any merged set gives the unmerged output within tolerance, in both dtypes. A forward that adds a merged adapter again fails here.
* `float32_cycles_restore_bitwise`: merge and unmerge in several orders, many cycles, and after every unmerge the weight is bit for bit what the exact set formula gives, down to the original weight. A subtracting implementation drifts.
* `float32_any_order_history_independent`: a fresh twin merging the same set in one call, in reverse order, gets the identical bits.
* `bfloat16_accumulates_in_float32`: updates below half a bfloat16 unit still show up in the sum. Adding in the weight dtype fails.
* `bfloat16_unmerge_is_bitwise`: the same exactness in bfloat16, where subtraction is hopeless.
* `merge_errors_are_atomic`: every error path (unknown name, already merged, not merged, duplicate name, empty list, no adapter) raises the specified type in the specified precedence and leaves the weight, the merged set and the generator untouched, bit for bit. The precedence TypeError, ValueError, KeyError, RuntimeError is tested pairwise on lists that hold two faults in an order that tempts a one-pass loop: `['a', 3, 'a']` (type over duplicate), `['a', 3, 'zz']`, `['zz', 'zz']` (duplicate over unknown name), `['zz', 'c']` and, for each of merge and unmerge, an unknown name after an adapter in the wrong state (KeyError over RuntimeError).
* `weight_object_and_snapshot`: the same `Parameter` object survives, it stays frozen with no graph, an edit of the weight between merges (a checkpoint load) is respected, and a late adapter can be added and merged while others are merged.
* `state_dict_while_merged`: the keys are exactly as specified, with the usual prefix when nested, `base.weight` is the pre-merge weight, a fresh layer loading it plus merging gives the same forward pass, and loading into a merged layer raises `RuntimeError` at any nesting depth.
* `validation`: the types and values of every argument and the order of the error classes.

## Five likely questions
1. **Why not just subtract the delta on unmerge?** Because `(W + d) - d` is not `W` in floating point. The first addition rounded, and subtraction cannot recover the bits that were lost. In bfloat16 the loss is large, in float32 it is a last-bit drift that accumulates over cycles. Keeping the original weight and recomputing the merged weight from it is exact by construction.
2. **What does "a function of the set" buy you?** Reproducibility and testability. Two replicas that served different request histories hold identical weights, so a bug report with "merged a, b, then unmerged a" can be replayed from the set `{b}` alone. It also means the order of a batched merge is irrelevant, which matters when a scheduler decides the order.
3. **Why accumulate in float32 for a bfloat16 weight?** A bfloat16 number has about 3 decimal digits. Adding a small delta in that format can round it to nothing, one adapter at a time. Summing all deltas in float32 and rounding once keeps updates that are individually below half a unit but jointly visible. The price is a temporary float32 copy of the weight.
4. **What does the checkpoint contain, and why?** The pre-merge weight and the adapter tensors. A checkpoint that stores merged weights cannot be unmerged after loading and double counts the update if the adapters are merged again. The file should not depend on a serving decision.
5. **How would you test merge exactness without trusting your own code?** Compute the expected weight independently in float64, round once to the weight dtype, and compare bit patterns. For history independence build a twin layer, merge the same set in one call in a different order, and compare bits. Both checks need no knowledge of how the implementation stores state.
