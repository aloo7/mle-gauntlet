# Batch E builder log

## evl_pass_at_k
* Initial validation caught a dead `one_draw` check. The original starter and all hand-written mutants preserved single-draw accuracy within tolerance. The starter now uses a plausible Laplace-smoothed baseline that fails the empirical single-draw case.
* The first automatic mutation run caught a missing test of the default replicate count. The zero-tail case now exercises the default and checks p = 1/2001. The run also showed that the zero-count shortcut was redundant with the empty log product, so it was removed. The inclusive tail comparison now uses the explicit NumPy comparison operation.
* The final automatic run killed 52 of 54 edits. Changing zip's strict flag is equivalent after the length check. Replacing sorted with list is equivalent because the miss product is symmetric in k and c, although it can take more iterations.
* The three fresh temp-directory attacks failed on the guaranteed-success endpoint, the p-value cushion, and the two-sided tail respectively. Offsets 1 to 19 passed the seed sweep before the equivalent reference cleanup. Final validation, properties and filtered meta/cheat tests passed after the cleanup.

## evl_calibration
* The first automatic run killed 53 of 60 edits and found gaps around both reciprocal bounds and invalid probabilities just above one. Binary rows with odds 3:1 now give two exact interior temperatures and a nonseparable lower-bound case. A single-column probability of 1.0000005 isolates the upper probability limit from the row-sum test.
* Bisection brackets the constrained optimum and converges to the appropriate bound even for a monotone objective. The redundant derivative endpoint checks were removed. The inclusive versus strict row-sum threshold is equivalent here because the float64 difference from one around the threshold cannot equal the float64 value 1e-6. Taking the mean instead of the sum of the slopes preserves the sign used by the search.
* Validation rejected the first bisection cleanup. The monotone warm case returned 19.999999999999996 instead of 20.0. The fit now returns the exact temperature when the search never moves the corresponding bracket endpoint.
* The final automatic run killed 56 of 60 edits. Besides the row-sum threshold and outer slope averaging equivalents, using mean instead of sum in the softmax denominator scales every row's slope by the same positive class count. Removing the cold-bound return is also equivalent here. With the upper inverse-temperature endpoint unchanged, bisection reaches the adjacent float and the midpoint denominator rounds to 40, returning exactly 0.05.
* All three fresh attacks failed. Final validation, properties, filtered meta/cheat tests and offsets 1 to 19 passed.

## evl_judge_agreement
* Validation caught all eight hand-written mutants and all three fresh attacks failed. The automatic run killed 59 of 60 edits. The surviving strict zip flag is equivalent because the two label sequence lengths are checked before zipping.
* Properties, filtered meta/cheat tests and all 19 requested seed offsets passed.

## rag_rank_metrics
* The first automatic run killed 57 of 60 edits and found that the macro grader never used k=0. The macro check now requires a relevant query with k=0 to contribute four zeros while excluding an undefined query in the same batch.
* The macro zip strict flag is equivalent after its length check. Testing metric index 1 for NaN instead of index 0 is also equivalent because the per-query function returns either four NaNs or four finite values.
* The fresh attacks for an unbounded reciprocal rank, the wrong macro denominator, and fusion ties ordered by insertion all failed.
* Final validation, properties, filtered meta/cheat tests and offsets 1 to 19 passed. The final automatic run killed 58 of 60 edits, leaving the two equivalent edits above.

## rag_bm25
* Initial validation rejected the legacy IDF mutant because it failed every check. It was replaced with a plausible narrower bug that drops terms appearing in every live document. Lucene IDF remains positive for those terms.
* The automatic run killed 52 of 54 edits. Skipping the early k=0 return is equivalent since nsmallest with k=0 returns an empty list. Retaining an empty posting after removal is equivalent for scores and ranking because empty postings are skipped. The reference retains the cleanup to release unused entries.
* All three fresh attacks failed on the independent score or literal token checks.
* Final validation, properties, filtered meta/cheat tests and offsets 1 to 19 passed. A separate local spot check of the sparse workload measured 127.0x for the reference and 105.1x for the alternate versus the scan.

## Final confirmations
* Repeated offsets 1 to 19 against the final pass@k reference after its cleanup. All 19 passed again.
* Independently recomputed the pass@k coverage test's lower-tail alpha and power as 0.000501 and 0.983524.
