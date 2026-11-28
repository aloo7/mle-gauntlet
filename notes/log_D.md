# Batch D build log

Only real cases where the harness, an alternate, a mutant or my own attack caught an error in my own work.

## mlo_lr_schedule

1. **Dead obvious check (caught by `validate`).** The first version had `cosine_matches_closed_form` marked `obvious=True`, as the guide asks. Every mutant passes it by design and the starter also passed it, so `validate` reported "dead check ... fails no mutant and not the starter". Fix: the starter now treats `min_lr_ratio` as an absolute floor (`min_lr = min_lr_ratio`), a realistic confusion that the check sees at ordinary steps, while the mutants still pass it.
2. **A timing budget blown by a library import (caught by profiling each check).** `invalid_arguments` took 3.6 s. The cause was the first `torch.optim.SGD(...)` construction (about 2.5 to 3.7 s of lazy imports on this Mac), not any of my logic. Fix: the grader uses a 10-line `FakeOptimizer` with `param_groups` and a plain SGD step, and TASK.md R8 now states that only `param_groups` (a list of dicts with `"lr"`) may be assumed. The grader no longer imports torch, and all 13 checks together take about 0.02 s.
3. **Survivor: `angle_subtraction` (own-grader attack).** A solution using `sin(pi/2 - pi*j/(2L))` instead of `sin(pi*(L-j)/(2L))` passed every check. The tail check only went to cycle length 5000, where the cancellation error (about 6e-13 relative) is below the 1e-12 tolerance. Fix: the tail check now includes cycle lengths of 400000 and 1000000, where that variant is off by 1e-11 and above. The reference passes with a few ulps to spare. Kept as a mutant.
4. **Survivor and spec gap: `ratio_list_alias` (own-grader attack).** A scheduler that keeps the caller's `min_lr_ratio` list instead of copying it passed everything, because nothing mutated the list and the spec did not say whether copying was required. Fix: R8 now states that a ratio sequence is copied at construction, and `scheduler_tracks_function` mutates the caller's list after construction. Kept as a mutant.

## mlo_grad_accum

1. **Grader bug: negative seed (caught by the first run of the reference).** `ignore_index_semantics` derived its data seed as `5 + ignore_index`, which is negative for `-100` and made `rng` raise `ValueError: expected non-negative integer`. The reference "failed" its own check. Fix: explicit `(seed, ignore_index)` pairs.
2. **Dead check `training_mode` (caught by `validate`).** All mutants are derived from a reference that calls `model.train()`, and the first starter also called it, so the check failed nothing. Fix: the starter now omits `model.train()` (a realistic "the caller already did that" bug), which also keeps the starter honest on R9.
3. **Spec and grader out of step (caught by `tests/test_meta.py`).** R7 (optimizer stepped exactly once on the final gradient) had no check tagged with it, because the stepping assertions lived inside checks tagged R6 and R4. Fix: `gradient_state_contract` is now tagged `R6,R7`.
