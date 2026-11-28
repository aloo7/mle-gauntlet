# Reviews of five flawed tasks

Each task under `review/flawed/` was broken on purpose, one defect per task, in a way that looks fine on a quick read.
The audit has to find the defect without being told where it is. The reviews below are what I would send the author.

| task | planted defect | severity | found by |
|---|---|---|---|
| `rev_loose_top_p` | grader too loose | blocker | `surviving-mutant` |
| `rev_tight_variance` | tolerance fails correct solutions | blocker | `tolerance-below-precision`, `correct-solution-fails` |
| `rev_hidden_requirement` | requirements missing from the spec | blocker | `spec-mismatch` |
| `rev_flaky_reservoir` | grader is not deterministic | blocker | `unseeded-randomness`, `flaky-check` |
| `rev_wrong_reference` | the reference is wrong | blocker | `seed-sweep` |

Reproduce the detection: `python -m gauntlet audit --root review/flawed --out review_audit` (writes `results/review_audit.json` and `.txt`).
Reproduce every other number on this page: `python scripts/review_evidence.py` (writes `results/review_evidence.json`).

## 1. rev_loose_top_p: the grader never looks at the answer

**Severity: blocker.** A wrong solution is paid as a right one, so any pass rate measured on this task is meaningless.

**Evidence.** Three of the planted mutants survive: `drops_crossing_token`, `keeps_everything`, `threshold_not_cumulative`.
With probabilities (0.5, 0.3, 0.2) and `top_p` 0.7, R1 requires tokens 0 and 1, so the answer is (0.625, 0.375, 0).
`drops_crossing_token` returns (1, 0, 0) and passes every check.
`sums_to_one` tests R2 only, and `keeps_the_best_token` fails no mutant, so it is decoration. R1 is untested.

**Fix.**
1. Add a check on the exact kept set, using hand-written probabilities whose cumulative sum crosses `top_p` in the middle of a token.
2. Add a check for a threshold hit exactly (cumulative sum equal to `top_p`) with values that are exact in binary, such as 0.5 and 0.25.
3. Add a tie case, because R1 states a tie rule that nothing tests.
4. Compare the kept values with a `Fraction` computation instead of checking only that they sum to 1.
5. Delete `keeps_the_best_token`, or keep it only if it kills a mutant the new checks miss.

## 2. rev_tight_variance: the tolerance asks for more than float64 has

**Severity: blocker.** Correct solutions are rejected, and the only reliable way to pass is to call the function the grader calls.

**Evidence.** R1 asks for relative error 1e-16. The spacing of float64 around 1 is 2.2e-16, so the check is equality in disguise.
Two correct alternates fail: one built on `math.fsum`, one using Welford's update.
Over 1000 random arrays the Welford version disagrees with `np.var` by more than 1e-16 on 81.6 percent of them, and its largest relative error is 1.6e-15.
The truth is also not independent: `np.var` is one floating-point answer, not the exact value.

**Fix.**
1. Compute the truth with `fractions.Fraction` over the exact values of the input.
2. Set the tolerance from an error bound, not from taste. For 200 well-scaled values, relative 1e-12 accepts every correct algorithm here and still kills the naive formula on the shifted data of R2.
3. Keep both alternates in the repo so the validity run fails if anybody tightens the tolerance again.

## 3. rev_hidden_requirement: two rules the solver was never told

**Severity: blocker.** A solver who implements the whole spec fails. In a benchmark this shows up as false difficulty.

**Evidence.** The grader calls `batches(..., drop_last=True)` and expects `ValueError` for a batch size of 0. `TASK.md` mentions neither.
The alternate `stdlib_random`, written from the spec alone, fails with `TypeError: batches() got an unexpected keyword argument 'drop_last'`.
The same check carries the label R1, which says nothing about dropping a batch. The label hides the gap.

**Fix.** Choose one of two.
1. Publish the rules: add `drop_last=False` to the signature, add a requirement that defines it, and add a requirement that a batch size below 1 raises `ValueError`.
2. Delete both checks.
In either case each check must cite a requirement whose text covers what it tests.

## 4. rev_flaky_reservoir: the verdict changes between runs

**Severity: blocker.** The same submission passes or fails depending on when it is graded, so results cannot be reproduced or appealed.

**Evidence.** `last_item_rate` draws from `np.random.default_rng()` with no seed and uses 200 trials with a window of 0.04 around 0.3.
The standard deviation of the observed rate is 0.032, so the window is about 1.2 sigma.
Exact binomial arithmetic gives a false alarm rate of 21.8 percent on a correct solution.
The window is also too weak: the classic off-by-one, whose true rate is 1/3, is accepted 54.3 percent of the time.
Five repeated runs of the reference gave pass and fail, and the same holds for the `off_by_one` mutant.

**Fix.**
1. Seed the generator, so one submission always gets one verdict.
2. Choose the number of trials from a stated false alarm rate and a stated power, and write both in a comment. At 40,000 trials the standard deviation is 0.0023, so a window of 0.012 is more than five sigma for a correct solution and the off-by-one sits more than nine sigma outside the window.
3. Test every position, not only the last item. Sampling bugs usually show up as a tilt over positions.

## 5. rev_wrong_reference: the reference disagrees with its own spec

**Severity: blocker.** Every label derived from this reference is wrong in a way that depends on the data, and the task passes a normal validity run.

**Evidence.** R1 closes the bins on the right. The reference uses `floor(conf * n_bins)`, which closes them on the left.
For confidences 0.30 and 0.35 with labels 1 and 0, the spec gives 0.525. The reference puts both in one bin and returns 0.175.
The committed grader seed has no confidence on a bin edge that changes the total, so the bug is invisible with that seed.
Moving the seed makes the reference fail: `five_bins` fails at offsets 1, 5, 6 and 9, and `random_data` fails at offset 9.

**Fix.**
1. Bin with `ceil(conf * n_bins) - 1`, clipped at 0, on integers (hundredths) so the edge itself is exact.
2. Add a check built only from edge confidences, because random data reaches the edges rarely.
3. Make the seed sweep part of the merge gate. A reference that passes one seed is not validated.

## What the audit does not prove

The audit flags symptoms. A person still has to decide what the cause is, and the fifth review shows why: the seed sweep says the reference and the truth disagree, and only the spec says which one is right.
A grader whose truth shares the reference's misunderstanding would pass the sweep. That is why the task standard in `AUTHORING.md` requires a truth from an independent route and alternates written from the spec alone.
