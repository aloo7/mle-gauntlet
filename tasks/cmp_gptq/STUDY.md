# Study notes: cmp_gptq

## The concept
Rounding every weight of a layer to a coarse grid is the cheapest quantiser, and it is also the worst one on the quantity that matters. The layer's output is `X @ W.T`, so an error in weight column `j` is harmless if the inputs `X[:, j]` carry little energy, and it can be cancelled by adjusting a different column whose input moves together with column `j`. GPTQ makes that precise. The loss is `||X (W - Q).T||_F^2`, a quadratic form in the weight error with Hessian `H = 2 X^T X / n`. Columns are quantised one at a time. After rounding column `c`, the Optimal Brain Surgeon formula says how the not yet quantised weights of the same row should move to minimise the loss: add `-e * Hinv[c, j] / Hinv[c, c]` to column `j`, where `e` is the rounding error and `Hinv` is the inverse Hessian of the columns still to do. Later columns absorb earlier errors, and only the very last column ever pays for its own rounding in full.

The fast form uses one Cholesky factor of the full inverse, in processing order: the rows of that factor are the rows of the shrinking inverses, up to a known factor. Real implementations add three details that this task fixes exactly. Dead input features (never active in the calibration data) get a unit Hessian diagonal and zero weights. A damping term, a fraction of the mean diagonal, keeps `H` invertible when there are fewer samples than features. And with `actorder` the columns are processed from the largest Hessian diagonal down, so the columns that matter most are rounded while most of the others can still compensate.

## Why the naive approach fails
Each step looks routine, and the task fails people through the interactions.

* Round to nearest, scaled per group, is a correct quantiser and loses badly on correlated inputs: the error must be fed forward.
* The update needs the inverse of `H`, not `H`. The two produce updates of the same shape and a plausible sign, and the wrong one makes the layer error several times larger than round to nearest.
* The inverse changes as columns are removed. Using the inverse of the full matrix at every step, or dividing by its fixed diagonal, is a different algorithm. It still improves on round to nearest, which is why the margin test alone does not catch it.
* The Cholesky form has a square root hidden in it: the divisor is `U[p, p]`, not `U[p, p]**2`.
* Dead columns have `H[j, j] = 0`. The fix is `1.0` on the diagonal and zero weights, and the damping mean is taken after that fix. Taking it before gives a smaller damping term, and the answer shifts by more than a tolerance.
* With groups, the scale of a group depends on the weights as they are when the group is reached, after the feedback from every earlier column. A scale computed up front from the original weights is the usual shortcut and gives different codes.
* With `actorder`, groups stay with the original column index. Grouping the permuted columns, as some libraries do, changes every scale. The output must also be returned in the original column order.
* A column can be pushed past the group maximum by feedback, so `clip` is part of the algorithm and not a safety net.
* Order ties must be broken by index. `argsort(d)[::-1]` is descending and reverses the ties.
* A grid `-qmax - 1 .. qmax` instead of `-qmax .. qmax` shifts every scale.

## What each check proves
* `basic_matches_exact_run`: the plain case, 5 columns and one group per row, against an exact rational run of the procedure, bit for bit in the codes. It also insists that round to nearest would give other codes on this instance.
* `inverse_is_updated_at_every_step`: 8 columns in two groups. The exact run is compared with a variant that keeps the first inverse, and the grader requires that they differ, so only an inverse that is updated for the shrinking column set passes.
* `hand_checkable_three_columns`: a 3 by 2 problem solved on paper in the grader's comments. Codes `(-2, 2, 3)`, scale 1, output error `0.078125`, against `1.828125` for round to nearest.
* `reaches_the_grid_optimum`: four 3-column, 2-row problems where the grader enumerates all 343 grid points per row and shows the best is unique and equals the GPTQ answer. A solution without feedback gives the nearest-grid answer, which is a worse point.
* `beats_round_to_nearest`: four families of calibration data (low rank, AR(1) with correlation 0.95, blocks of near-copies, near-duplicate pairs with very different scales), `24 x 48`, 3 bits, groups of 16, with and without `actorder`. The output error must be at most 0.55 of round to nearest on the first three. The margin has slack for the reference and rejects half-right versions.
* `dead_columns_and_damping_mean`: three dead columns (first, middle and last) with non-zero weights, a large `percdamp` so the damping mean matters, and exact comparison. The grader requires that skipping the zeroing and taking the mean before the fix both change the answer. Codes and values in dead columns must be 0.
* `rank_deficient_and_all_dead`: one calibration sample (rank-1 `H`, singular without damping), and `X` all zero (every column dead, every group scale 1.0).
* `group_scales_use_updated_weights`: groups of 2 over 6 columns, compared with a variant whose scales come from the original weights. The two must differ on the instance.
* `group_sizes`: a ragged last group (`group_size=3` on 8 columns), `-1`, a size larger than the matrix, and one column per group; shapes of `scales` included.
* `actorder_matches_exact_run`: columns scaled so that the processing order is far from the identity, groups of 3 over 7 columns, and a requirement that grouping the permuted order would give another answer. The output is compared in the original order.
* `actorder_ties_keep_index_order`: integer data with `n = 8`, so tied diagonals are bit-identical in any evaluation order. Three columns tie at one value and three at another, and reversing the ties changes the answer.
* `grid_and_clipping`: every bit width from 2 to 8, codes inside `-qmax..qmax`, `Q` bit for bit `codes * scales`, then a 2-bit problem where clipping changes the codes.
* `validation_and_purity`: wrong types and values for every argument, `X` and `W` untouched after the call, and float32 inputs giving the float64 answer.

## Five interview questions
1. Why does GPTQ divide the rounding error by `Hinv[c, c]` and spread it with `Hinv[c, j]`, and what would the update be if the inputs were uncorrelated? Because the loss increase from moving weight `j` is measured by `H`, and the cheapest way to cancel an error in `c` is along the column of `Hinv` belonging to `c`. With uncorrelated inputs `H` is diagonal, so is `Hinv`, and every off-diagonal factor is zero: GPTQ reduces to round to nearest.
2. What do the rows of the upper Cholesky factor of the inverse give you, and why is it enough to factor once? Row `p` is proportional to the first row of the inverse of the trailing block, so the shrinking inverses never have to be formed, and a single `O(cols^3)` factorisation serves all steps.
3. Why is damping relative to the mean diagonal and not a fixed epsilon? It makes the method invariant to the scale of `X`, and it sets the trust placed in directions the data hardly excites: a larger `percdamp` pulls the update towards round to nearest.
4. Why does act-order help, and what does it cost with groups? The first columns are rounded while the most columns remain to absorb their error, so large-diagonal columns should go first. With groups it forces a choice between grouping by original index (the grouping the kernel indexes with `g_idx`) and grouping the permuted columns, and this task takes the first.
5. GPTQ is greedy, so when is it not the best grid point, and how would you tell? Rounding the first column to the nearest point is not always part of the joint optimum, and a few columns can be enough to see it by enumeration. The grader's brute-force instances are chosen where the two agree, and a hundred columns have no such guarantee: the check there is the measured output error against round to nearest.
