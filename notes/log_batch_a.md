# Batch A log (camp kernel): knl_online_softmax, knl_fp8_cast, knl_ce_memory, knl_topk_throughput

Each entry is a real case in which the harness, an alternate, a mutant, a property test or a seed sweep
caught an error in the builder's own work. Format: what was wrong, what caught it, the fix.

## knl_online_softmax

1. **Grader called the solution with a keyword it does not have.** The `run` helper passed `mask=`, and
   the first reference run raised a TypeError. Caught by: the reference run itself. Fix: the helper maps
   the grader's mask to the documented `key_padding_mask`.
2. **Garbage broadcast shape produced a shape error.** A check that fed an invalid broadcast shape failed
   with an error that was not the documented one. Caught by: the reference run. Fix: the case was
   corrected so that it matches the documented behaviour.
3. **A mutant was only weakly killed.** The `float32_throughout` mutant was caught by only a borderline
   case. Caught by: reading the mutant kill table. Fix: a shift parameter in the grader makes the float32
   error large and certain.
4. **Spec gap on `bool` block sizes.** Found in the attack phase (new wrong solutions written after the
   mutants): the behaviour for a `bool` block size was not stated in TASK.md. Fix: the requirement now
   states it.

## knl_fp8_cast

1. **`~saturate` on a Python bool.** The reference computed `~saturate`, which is `-2` for `True`, truthy by
   accident. It happened to behave correctly. Caught by: reading the code during mutant design. Fix:
   `not saturate`.
2. **The grader's decoder lost `-0.0`.** `Fraction` has no negative zero, so the exact-value helper turned
   `-0.0` into `+0.0`. Caught by: the reference failing `signed_zero`. Fix: `math.copysign`.
3. **A wrong hand constant.** `-2.5` was written as `0xC1`; the correct code is `0xC2`. Caught by: the
   reference failing its own hand check. Fix: the constant.
4. **A 0-d input returned a numpy scalar.** Both the reference and the first alternate returned a scalar,
   not an array. Caught by: the `layouts_and_types` check. Fix: `np.asarray` on the result.
5. **`neg_zero_lost` failed the obvious check.** The mutant included `0x80`, which the obvious check
   covers. Caught by: validate. Fix: the mutant was narrowed so that it passes the obvious check.
6. **Spec contradiction about the sign of a bf16 NaN (R4).** The wording of R4 contradicted what the
   grader enforces. Fix: the wording was corrected so that the spec states exactly what is enforced.
7. **Speed floor too close.** The starter took 0.56 s against a 0.5 s floor. Caught by: validate output.
   Fix: 3e6 elements, a pure-Python-loop starter, and a fast-fail pre-pass.
8. **Wrong error bound in a property test.** Hypothesis found the counterexample `x = 1.789351e6`
   against the bf16 error bound I had written. Caught by: Hypothesis. Fix: the bound was corrected.
9. **`mutates_input` was only partly detected.** Caught by: the kill table. Fix: comparisons with
   `saturate=True` and a read-only view.

## knl_ce_memory

1. **Saturated batch outside the stated range.** The tails fell outside the range TASK.md promises. Caught
   by: an assertion in the grader's own data builder. Fix: build each token with a target gap.
2. **`inputs_and_outputs` hit a length mismatch, then a D mismatch.** A strided view of the targets had the
   wrong length, and the float32 half used a hidden state of width 12 against a weight of width 6. Caught
   by: the reference run. Fix: a strided view plus `ascontiguousarray` for the float32 case.
3. **The starter passed the obvious check.** validate reported `matches_torch_autograd` as dead. Fix: the
   starter now forgets the `1/n` factor in `grad_weight`, which random data shows.
4. **Random logit scale in `extreme_logits` (seed sweep).** Seeds 3 to 19 reached logits of 61120, outside
   the range the spec allows. Caught by: seed sweep and `tests/test_meta.py` (seed 17). Fix: rescale to a
   fixed peak of 3e4 and 2e4.
5. **The decimal truth rounded the target gradient to zero (seed sweep).** `p_t - 1` rounds to `0` at 90
   digits for tails below `1e-90`, so float64 gradient rows of about `1e-109` failed on seeds 13 and 19.
   Caught by: the seed sweep. Fix: compute `-tail/total` from the exact tail, never `ex_t/total - 1`.
6. **A float32 gradient of about `1e-73` underflows to zero.** The float64 truth was nonzero while the
   float32 result must be zero (seeds 13, 14, 19). Caught by: the seed sweep. Fix: judge float32 results
   against the truth rounded to float32, and extend R8 to say so.

## knl_topk_throughput

1. **The first reference was too slow to give a 10x floor.** A stable lexsort merge was only 12x faster
   than the Python loop. Caught by: timing it while setting the floor in R8. Fix: int64 order-preserving
   keys plus a partition threshold with lowest-index tie fill, about 40x.
2. **Grader bug in the "all equal" tie case.** The gather of the scale term indexed the wrong corpus, so
   the reference failed `exact_ties`. Caught by: the reference run. Fix: separate `zq`, `zc` arrays.
3. **The starter passed the obvious check.** validate reported `matches_brute_force` as dead, because the
   first starter only got ties and exclusions wrong and random data has neither. Fix: the starter now
   keeps only the last block's top-k instead of merging, which random data shows.
4. **A mutant crashed instead of mis-ranking.** `float32_products` raised a `ValueError` from the int64
   key view on float32 scores, which looks like a kill but proves nothing about ranking. Caught by: reading
   the kill table messages. Fix: the mutant upcasts the float32 product to float64 so it mis-ranks.
5. **Signed zero was untested.** While designing mutants for the key mapping I found that no check mixed
   `-0.0` and `+0.0` scores, so a key that skips `+ 0.0` would not be noticed. Caught by: mutant design.
   Fix: a `-0.0` versus `+0.0` case in `hand_cases`; the mutant `signed_zero_order` now dies there only.
