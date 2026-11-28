# Study notes: knl_topk_throughput

## The concept
Retrieval, recommendation and nearest-neighbour search all reduce to one operation: for each query vector, find the `k` corpus vectors with the largest inner product. With millions of rows the `Q x n` score matrix does not fit in memory, so the corpus is scored in blocks. After each block a running top-k per query is merged with the block's best rows.

The block loop is the easy part. The hard part is getting the same answer as a plain sort for every block size, including when scores tie, contain NaN, or differ by one float32 rounding error.

## Why the naive approach fails
1. A Python loop with `np.dot` per pair and `sorted` is correct and about 40 times slower than a matrix product per block.
2. `np.argpartition` finds the `k` largest values but picks arbitrarily among equal scores at the boundary. With integer or quantised embeddings a tie group at rank `k` can hold dozens of rows, and which ones survive then depends on the partition, and on the block size.
3. Merging the new block before the running list lets later (higher index) rows win ties. A running list kept in ascending order and reversed does the same through the back door.
4. Float32 matrix products round every score by about `1e-7`, which is as large as the gap between neighbouring rows in a dense cluster. Ranking in float32 reorders them.
5. A NaN compares false with everything, so a sort that meets one puts it anywhere. It must be dropped before ranking, not replaced by `-inf`, because `-inf` is a real score that outranks padding.
6. Excluding a row after the top-k is taken leaves a hole. The next best row has to move up.
7. `block < k` breaks any solution that keeps only `block` candidates per step.

The reference maps each float64 score to an int64 key that sorts the same way (negative floats get their bits flipped, `-0.0` is first turned into `0.0`). A partition on the keys finds the threshold. Everything strictly above it is kept, and the first few entries equal to it, in index order, fill the rest. That is exact and tie aware. Running candidates are placed before the block's in a stable sort, so the lower index wins every tie.

## What each check proves
* `matches_brute_force`: random float data gives the right top-k (the test everyone writes). It also checks that the grader's two truths agree.
* `hand_cases`: scores worked out by hand, ties to the lowest index, `k` beyond `n`, exclusions that backfill, and signed zeros (`-0.0` equals `0.0`).
* `exact_ties`: dozens of equal scores at the boundary, at many `k` and block sizes, in float64 and float32, and the all-equal corpus.
* `every_block_size`: every block from 1 to beyond `n`, including blocks that do not divide `n` and blocks smaller and larger than `k`.
* `shape_edges`: `k = 0`, `k > n`, `n = 0`, `Q = 0`, `D = 0` return the right shapes and values.
* `nan_and_inf`: NaN rows, NaN queries, `inf * 0`, `+inf`, `-inf`, and padding at the end, with no warning.
* `exclusions`: lists, tuples, sets, ranges, int32 and int64 arrays and a rectangular array, with repeats, empty lists and everything excluded.
* `float32_ranking_and_scores`: rows that differ by one float32 rounding error need float64 products. Returned scores are the float64 value rounded once.
* `memory_budget`: a 256 x 20000 search in blocks of 500 never holds the full score matrix.
* `speed_floor`: at least 10 times faster than the Python loop, with the same answer.
* `inputs_and_outputs`: strided and read-only inputs, exclusion lists left unsorted, new output arrays, no warnings.
* `rejects_bad_arguments`: every malformed argument raises the documented `TypeError` or `ValueError`.

## Five likely questions
1. **Why does `argpartition` not give the right tie order?** It guarantees that the `k` smallest values come first, not which of several equal values are picked at the boundary. The fix is to take the threshold value from the partition, keep everything strictly better, and fill the remaining slots with the lowest indices among the equals.
2. **Why can float32 scores not be ranked in float32?** A float32 matrix product accumulates about `1e-7` relative error, and rows in a dense cluster are that close. The exact float64 product of float32 numbers is the stable definition, and it costs a dtype conversion per block.
3. **How much memory does a block loop need?** The `Q x block` scores plus the `Q x (block + k)` candidate buffers, independent of `n`. Pick the block so that this fits in cache or memory, not to make the loop short.
4. **Why drop NaN rather than treat it as `-inf`?** `-inf` is a valid score and must outrank padding. A NaN means the score is undefined, so the pair is not a candidate at all. Treating it as `-inf` returns a row that the caller cannot tell from a real bad match.
5. **How did you check the answer?** A Python sort of `(-score, index)` over scores from `einsum`, which does not use BLAS. Exact ties are only tested on small integer data where every order of summation gives the same bits, and random data is redrawn until the scores near the boundary are well separated.
