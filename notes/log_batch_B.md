# Batch B build log (inference camp)

Only cases where the harness, an alternate, a mutant, a seed sweep, the property tests or a self-attack solution caught an error in my own work. Slips I fixed by rereading before any run are not listed.

## inf_kv_cache
* The grader built its rotary frequencies in the torch default dtype (float32). The reference failed its own grader at 1e-9 to 4e-9 in `validate`. Fix: explicit float64.
* `validate` reported the obvious check as dead: the starter passed it. A consistent permutation of the rotary dimensions is invisible to any output check, so the starter now uses split half pairing, which the check does see.
* An over broad "pads are zero" assertion made the starter and the NaN mutant fail every check with the same message. The mutant table showed the mutant dying everywhere instead of only on the careful check. Fix: the assertion is opt in (`zero_pads=True`).

## inf_sampling
* The reference failed `top_p_crossing_token`: a ragged list raised an inhomogeneous array error. Fix: rows padded to the same length.
* The reference failed `top_p_after_top_k`: my hand arithmetic was wrong. Fix: top_p 0.75 and expected [4/7, 3/7, 0, 0].
* `validate` reported `plain_softmax` (the obvious check) as passed by the starter. Fix: the starter now normalises with a global `p /= p.sum()`.
* `validate` reported `sample_equidistribution` as a dead check that nothing failed. Fix: the check and its requirement sentence were removed.

## inf_paged_kv
* The reference failed a hand scenario: I expected block 11 where the real answer is 7 (a block that registers its own fresh block). Fix: expectation [7].
* The first starter failed every check for the single reason of LIFO allocation, which made the starter useless as a diagnostic. Fix: the starter was reworked so it fails in several independent ways.
* The mutant `stale_prefix_index` first died only through the `indexed` count, not through the stale hit it is about. Fix: the hand scenario pairs `inv=False` with the stale hit assertion first.
* The self attack `duplicate_overrides_index` passed every hand scenario and was caught only by `random_state_machine`. Fix: a duplicate key scenario was added to `prefix_index_tracks_live_blocks`.
* Running the property test showed a capacity bug in my own strategy (2n + 2 blocks is too few). Fix: capacity 16 + n.

## inf_spec_decode
* The reference failed `exact_enumeration`: my midpoint grid assumed a residual ratio that is off grid (2/3) in a draft state no context can reach. Fix: the draft checks are restricted to states a draft context can end in.
* `validate` showed some mutants dying at the obvious check `basic_step`, which hides what they are about. Fix: one scenario with p2 = p1 so that they pass it.
* The first starter failed the obvious check only because it aliased the prefix. Fix: `list(prefix)` in the starter, so it fails on the target call count.
* `tests/test_meta.py` failed: requirement R6 (bonus) had no check tagged with it. Fix: a new check `bonus_row_and_no_bonus_after_rejection`.
* Self attack, eleven new wrong solutions graded in a temp directory. Four passed all 13 checks:
  * accept by `u < p / q` (rounding makes it differ from `u * q < p`),
  * normalised residual (`draw(r / s, u')` instead of `draw(r, u' * s)`),
  * zero residual falling back to the draft row `q` instead of `p`,
  * float32 cumulative sums in the draw.
  Each got a hand scenario with values found by search (checked in float arithmetic), and each is now a mutant. To stay within nine mutants, `accept_leq`, `draft_draw_side_left`, `no_zero_residual_guard` and `tail_draw_clipped` were retired as files; all four still fail the final grader when run alone.
  The other seven attacks (stop test before acceptance, bonus after a stop, one target call per position, negative gamma clipped, tail to the first positive token, prefix aliasing at the first context, prefix aliasing through `base + drafts`) were all caught, except the last, which is behaviourally the correct solution (the concatenation always makes a new list).

## Harness
No harness bug found.
