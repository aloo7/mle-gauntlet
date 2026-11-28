# Study notes: knl_online_softmax

## The concept
Attention is `softmax(scale * Q K^T) V`. Written directly it builds an `Nq x Nk` score matrix, which for a long sequence is far bigger than the inputs and the output together. FlashAttention avoids it by walking over the keys one tile at a time and keeping three small running values per query row: the largest score seen so far `m`, the denominator `l = sum exp(s - m)`, and the numerator `acc = sum exp(s - m) * v`. When a new tile has a larger maximum `m'`, everything already accumulated was measured against the wrong reference point, so both `l` and `acc` are multiplied by `exp(m - m')` before the new tile is added. At the end the answer is `acc / l`. Memory is the output plus a tile.

## Why the naive approach fails
* The textbook `exp(s)` overflows at a score of about 710. A running maximum fixes that, but only if the merge is right.
* Forgetting to rescale one of the two running values gives a result that is wrong only when the maximum moves between tiles, which is most of the time on random data but never when one tile holds the whole row.
* A row with nothing to attend to (padding, or the first rows of a causal rectangle) has a running maximum of `-inf`, and `exp(-inf - -inf)` is NaN. Replacing `-inf` by `-1e9` hides the NaN and turns the row into a uniform average of `v`. The spec wants exact zeros.
* Padding is often uninitialised memory. `score + (-inf)` is still NaN when the score is NaN, and `0 * NaN` in the weighted sum is NaN. The garbage has to be zeroed before the matmuls, not hidden after them.
* Causal masking with `Nq != Nk` is aligned to the end of the keys: `j <= i + Nk - Nq`. The square formula `j <= i` is wrong for a decoder that adds a few new tokens to a long cache.
* In float32, a dot product of length 8 with entries near 40 errs by about 3e-5, and the exponent turns that into an equal relative error in the weight. Staying in float32 misses the 1e-6 bound; accumulating in float64 inside and rounding once meets it.
* Building the `Nq x Nk` causal mask or one full row strip, even "just for the mask", breaks the memory bound.

## What each check proves
* `matches_full_attention`: the function is right on easy random data with awkward tile sizes (the test everyone writes).
* `decimal_hand_case`: the grader's own float64 truth, and a causal rectangular case, agree with 60-digit decimal arithmetic.
* `every_tile_size`: all 64 pairs of tile sizes from 1 to 1000, with causal and with a mask, give the same answer.
* `extreme_and_late_maximum`: scores near 1e4 do not overflow, and a maximum that moves to a later tile at every step (and one that never moves) is merged correctly.
* `causal_rectangular`: `Nq < Nk`, `Nq = Nk` and `Nq > Nk`, with tiles that straddle the diagonal.
* `padding_mask`: ragged masks, with whole key tiles masked at the start and in the middle.
* `empty_rows_are_zero`: rows with no allowed key are exactly 0.0, with no NaN, no warning, and `Nk = 0` and `Nq = 0` give the right shapes.
* `masked_garbage_is_ignored`: NaN and inf in `k` and `v` at masked positions do not leak.
* `peak_memory`: 1024 queries against 8192 keys fits in 2.5 MiB, which the score matrix (64 MiB), a row strip (8 MiB) and a prebuilt mask (8 MiB) all break; a sample of rows is also checked for value.
* `float32_contract`: float32 stays float32 and meets 1e-6 when the scores are large but close together.
* `inputs_untouched`: nothing is written to the inputs and the output is a fresh array on every call.
* `explicit_scale`: the default is `1/sqrt(D)`; zero gives uniform weights; negatives and other values are used as given.
* `rejects_bad_arguments`: the stated `ValueError` and `TypeError` cases.

## Five likely questions
1. **Why rescale the denominator and the numerator?** Both were built from `exp(s - m_old)`. A new maximum changes the reference point for every term already inside them, so both must be multiplied by `exp(m_old - m_new)`. If only one is, the ratio is wrong.
2. **Why zero the masked keys before the matmul instead of masking the scores?** A masked score of `-inf` only protects the softmax. The score itself came from a dot product with garbage, and the value matmul multiplies a weight of 0 by garbage. NaN times 0 is NaN. The garbage must never enter a product.
3. **Why is a row with every key masked 0 and not a uniform average?** A uniform average pretends the query attended to padding. Zero is what real kernels return, it is detectable, and it is the only answer that does not depend on what the padding holds.
4. **Why can a solution skip a causal tile entirely?** The last row of a query tile sees keys below `q1 + Nk - Nq`. Any key tile that starts at or after that is masked for every row of the tile, so it contributes nothing and need not be computed.
5. **Why does the memory budget count masks?** A boolean mask of `Nq x Nk` is as large as one eighth of the float64 score matrix. It is the easy way to write causal attention and exactly what the budget forbids. Build the mask for one tile at a time.
