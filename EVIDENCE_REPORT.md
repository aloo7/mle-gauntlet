# Evidence report

## Links

* Repository: https://github.com/aloo7/mle-gauntlet
* CI badge: https://github.com/aloo7/mle-gauntlet/actions/workflows/ci.yml/badge.svg
* Commit that the numbers below were produced from: `COMMIT_SHA`

## Headline numbers

Generated from `results/*.json` by `python scripts/render_docs.py`.

<!-- begin:headline -->
<!-- end:headline -->

The five hardest tasks for each agent (lowest pass@1, then longest median time). Every pass rate, interval and failed check is in [results/DIFFICULTY.md](results/DIFFICULTY.md). Reproduce with `python scripts/difficulty.py`.

<!-- begin:hardest -->
<!-- end:hardest -->

## Task inventory

<!-- begin:tasks -->
<!-- end:tasks -->

## Case studies

Full text in [CASE_STUDIES.md](CASE_STUDIES.md). Reproduce with `python scripts/case_evidence.py`.

1. **A perfect mutation score that proved nothing.** The first run of the first task killed every mutant while the reference failed. The tamper guard read a normal PyTorch wrapper as a patched library and failed everybody. A grader that fails everything has a perfect kill rate, so a kill now needs a named behavioural failure, and the reference and alternates must pass in the same run.
2. **The ground truth was wrong.** The logsumexp grader lost a tiny tail even at 60 decimal digits and expected exactly 0. No mutant could reveal that, because mutants are wrong anyway. A correct alternate written another way failed the check, which is why every task must ship one.
3. **Hand-written mutants were not enough.** All planted bugs were dead, yet automatic one-token edits of the reference survived. Reading the survivors gave real holes: a guard that swallowed a one-element input, a default axis nobody tested, an infinite slice. The same reading was later done for every task and closed five more holes.
4. **A check on a knife edge.** A sampling check compared values whose order depended on the last bit of `exp`. It passed on every seed on this machine and might have failed on another CPU. The threshold moved off the edge, and a copy with a one-ulp different `exp` is now an alternate that must pass.
5. **The seed sweep that swept nothing.** The runner overwrote the seed offset with its own default, so twenty seeds meant seed 0 twenty times. A builder agent found it by reading the harness. A meta-test now fails on the old code and a script runs the real sweep.

6. **The only failed agent attempt was our bug.** One Opus attempt failed a memory check after a run of passes. The solution was correct but slow, and a default time limit in the grader, never stated in the task, had killed it. The limit is now a hang guard with a meta-test, every saved solution was graded again, and the false failure was removed even though it was the only number that made the suite look hard.

7. **A forged pass.** A fresh reviewer, told to break the repository, got a full PASS from two solutions that solve nothing: one patched `json.dumps` inside the worker, one overwrote the result file from an exit handler. The existing attacks all aimed at the checks, and nobody had aimed at the channel that carries the verdict. Solutions are now screened before they run, the result travels on a private descriptor with a nonce, and the process ends before exit handlers. Every attack must fail with the screen on and with it off. A second reviewer then walked around the screen through `string.Formatter`, which led to an audit hook that watches events instead of names, and a third found an exemption in that hook.

## Review work

Five tasks under `review/flawed/` were broken on purpose, one defect each. Full reviews are in [review/REVIEWS.md](review/REVIEWS.md). Reproduce with `python -m gauntlet audit --root review/flawed --out review_audit`.

| task | what was wrong | how it was detected | fix |
|---|---|---|---|
| `rev_loose_top_p` | Checks only that probabilities sum to 1, so the kept set is never tested | Planted mutants survive (`surviving-mutant`) | Check the exact kept set, the exact-threshold case and the tie rule against Fraction arithmetic |
| `rev_tight_variance` | Asks for more precision than float64 has | `tolerance-below-precision`, and two correct alternates fail (`correct-solution-fails`) | Truth from exact fractions, tolerance from an error bound, alternates kept in the gate |
| `rev_hidden_requirement` | Tests an argument and an error the spec never mentions | Check labels do not match the spec (`spec-mismatch`), and a solution written from the spec fails | Publish the two rules or delete the two checks |
| `rev_flaky_reservoir` | Unseeded randomness with a window of about one sigma | `unseeded-randomness`, and repeated runs disagree (`flaky-check`) | Seed it, size the trials from a stated false alarm rate and power, test every position |
| `rev_wrong_reference` | The reference closes the bins on the wrong side | The reference fails when the seed moves (`seed-sweep`) | Integer bin edges, a check made only of edge values, the sweep in the merge gate |

## Tools actually used

| tool | used | where |
|---|---|---|
| PyTorch | yes | `tasks/cmp_lora`, `inf_kv_cache`, `mlo_grad_accum`, `mlo_loss_scaling`, `mlo_resume`, `knl_triton_softmax`; as a truth in the graders of `knl_ce_memory` and `knl_fp8_cast` |
| Triton | yes | `tasks/knl_triton_softmax` (runs in CI with the CPU interpreter, not on a GPU) |
| JAX | not used | |
| NumPy | yes | most tasks, for example `tasks/knl_logsumexp`, `tasks/dat_minhash` |
| SciPy | not used | |
| SGLang, vLLM, llama.cpp | not used | |
| tokenizers, transformers | not used | |
| Python | yes | everything, 3.11 and 3.12 |
| C, C++ | not used | |
| Other | yes | Hypothesis (`tests/properties`), pytest, ruff, mypy strict, GitHub Actions, macOS seatbelt sandbox and Claude Code and Codex command line tools (`src/gauntlet/agents.py`) |

## Camp evidence

**Inference and serving**
* `tasks/inf_kv_cache`: cache that equals a full recompute under left padding, sliding window, chunked decode and rollback.
* `tasks/inf_paged_kv`: paged block manager with copy on write, reference counts and prefix sharing.
* `tasks/inf_spec_decode`: speculative decoding step whose output distribution is proven by enumeration in exact fractions.
* `tasks/inf_sampling`: order and tie rules of penalty, temperature, top-k, top-p and min-p.

**Evaluation**
* `tasks/evl_pass_at_k`: unbiased pass@k and a paired bootstrap, checked by enumeration.
* `tasks/evl_judge_agreement`: weighted kappa and position bias of a judge with exact binomial tails.
* `tasks/evl_calibration`: calibration error and temperature fitting with stated optimality.
* `src/gauntlet/`: the harness itself (mutation runner, audit, automatic mutants, agent measurement).

**Data and feature engineering**
* `tasks/dat_minhash`: near-duplicate pipeline with exact modular hashing and LSH.
* `tasks/dat_leakage`: leakage audit with cross-fitted encoding.
* `tasks/dat_inr_converge`: Indian currency parsing reconciled over three independent paths.

**Retrieval, ranking and RAG**
* `tasks/rag_bm25`: incremental BM25 with sparse top-k.
* `tasks/rag_rank_metrics`: nDCG, recall and reciprocal rank fusion with exact ordering.
* `tasks/rag_eval_harness`: attribution of a wrong answer to retrieval or generation.

**MLOps**
* `tasks/mlo_resume`: bit-for-bit resumable training with hidden global randomness.
* `tasks/mlo_grad_accum` and `tasks/mlo_loss_scaling`: exact steps under uneven micro-batches and overflow.
* `tasks/mlo_lr_schedule`: the schedule as a function and as a resumable object.
* `.github/workflows/ci.yml`: lint, types, tests on two Python versions, audit and a Triton job.

**Model compression and optimization**
* `tasks/cmp_gptq`: error-feedback quantization with groups, damping, dead columns and act-order.
* `tasks/cmp_int8`: integer-only inference with fixed-point requantization.
* `tasks/cmp_lora`: adapters whose merge and unmerge restore every bit.

**GPU and kernel optimization**
* `tasks/knl_online_softmax`: tiled attention with the peak memory measured.
* `tasks/knl_ce_memory`: cross entropy and gradients without the full logits.
* `tasks/knl_logsumexp` and `tasks/knl_fp8_cast`: error bounds in ulp and bit-exact casts.
* `tasks/knl_triton_softmax`: a fused Triton kernel, checked on the CPU interpreter only.

## Interview defense

### knl_logsumexp
**In 20 seconds.** Log of a sum of exponentials is in every softmax. Subtracting the maximum stops overflow but still loses accuracy. My version carries the rounding error in a second float, so the answer is within 0.75 of the gap between neighbouring floats, and it does that on whole arrays.
1. *Why not just use log1p?* log1p fixes one source of error, the addition of a small number to 1. The sum of many small terms and the final addition of the maximum also round, and the budget allows about one rounding in total.
2. *How do you know the true answer?* Decimal arithmetic at 60 digits, with the small tail kept apart from the 1. My first grader did not keep it apart and was wrong, and a correct second solution exposed it.
3. *What breaks in production?* Compiler flags that reorder additions break the error trick, and float32 kernels on a GPU need different constants. I would use this to check a fast kernel, not inside one.

### inf_spec_decode
**In 20 seconds.** A small model guesses several tokens, the large model scores all of them in one pass, and an accept or reject rule keeps the output distribution exactly what the large model alone would produce.
1. *Why is it exact?* A token comes out either by acceptance, with probability the smaller of p and q, or by the resample after a rejection, with probability whatever p has above q. The two add up to p.
2. *How do you test it without trusting luck?* Replace the random source by a script, list every draw on a grid and compare the result with the target in exact fractions. One sized statistical test covers joints of several tokens.
3. *When is it not worth it?* When the draft is often rejected, or when the batch is already large enough to keep the hardware busy, because the extra draft work then buys nothing.

### inf_kv_cache
**In 20 seconds.** A cache stores keys and values so that each new token costs one step. The hard part is staying equal to a full recompute with padded batches, a sliding window, several tokens at once and rollback.
1. *Why store window plus rollback?* After undoing r tokens you still need the full window before the new end, so those r older keys must not have been thrown away.
2. *Where do rotary positions go wrong?* When a row is padded and the query is numbered by column while its keys were numbered by real position. A constant shift cancels, a mix does not.
3. *When do you evict?* After attention. If you evict first, a chunk longer than the window loses keys its early tokens need.

### cmp_gptq
**In 20 seconds.** Rounding weights one by one ignores that inputs are correlated. GPTQ quantizes one column at a time and pushes the error into the columns not done yet, using the inverse of the input second-moment matrix.
1. *Why one Cholesky factor?* Its rows give the inverses of all the shrinking sub-problems up to a known scale, so one factorization serves every step.
2. *What does damping do?* It keeps the matrix invertible when samples are few and controls how much the method trusts weak directions. More damping moves it toward plain rounding.
3. *Is it optimal?* No, it is greedy. Small cases can be enumerated to see where it misses, and on large ones I only claim the measured output error against plain rounding.

### evl_pass_at_k
**In 20 seconds.** From n attempts with c passes, the unbiased chance that k picks contain a pass is one minus the chance that all k are failures, without replacement. To compare two models you resample problems, the same problems for both.
1. *Why not 1 minus (1 minus p) to the k?* That formula is for drawing with replacement. Putting the estimate c over n into it is biased for small n.
2. *Why pair the models?* Easy and hard problems move both models together. Pairing removes that shared noise, and independent resampling throws the information away.
3. *How many attempts are enough?* Three per task gives a wide interval, which I print. To separate two close models I would add problems before attempts, because problems are the unit of uncertainty.

### dat_minhash
**In 20 seconds.** You cannot compare every pair in a web-scale corpus. MinHash makes a short signature whose matching fraction estimates set overlap, banding proposes pairs, and the exact overlap decides.
1. *Where does the arithmetic go wrong?* The product of two 61-bit numbers does not fit in 64 bits, and NumPy wraps silently. Splitting into 32-bit parts and folding fixes it.
2. *Why check the spread as well as the mean?* Correlated hash functions keep the mean right and make the spread far too large, so a mean test cannot see them.
3. *How would it scale to a billion documents?* Signatures in a map, buckets in a shuffle, verification in a reduce, with a cap on giant buckets such as a shared footer.

### mlo_resume
**In 20 seconds.** A resumed run should be the same run, bit for bit. That needs every random choice to be a function of the seed and the position, plus a checkpoint that holds step, weights, buffers, Adam moments and seed.
1. *Why seed per sample?* A batch seed makes the noise of a sample depend on its neighbours and the batch size. A sample seed does not, so worker count and batch size stop mattering.
2. *What must not be in the checkpoint?* Learning rate, warmup and worker count. They belong to the run doing the loading.
3. *How do you load safely?* Verify a checksum, then decode, then compare every name and shape, and only then assign. Nothing that can fail comes after the first assignment.

### rag_rank_metrics
**In 20 seconds.** Ranking metrics look simple and go wrong in the corners: duplicates, short lists, ungraded queries, ties in rank fusion. The task fixes each rule and checks with exact fractions.
1. *Why must the ideal ranking use documents that were not retrieved?* Otherwise a search that misses the best document can still look perfect.
2. *What do you do with queries that have no relevant document?* The metrics are undefined, so they are left out of the average. Counting them as zero multiplies every system by the share of answerable queries, so the same system scores differently on another query mix.
3. *Why exact fractions in rank fusion?* Two sums can be different and round to the same float, or be equal and differ by addition order. Sort on the exact value and round after.

## Honest limitations

* The tasks are not hard for the frontier agent that was measured. The table above says so, and every task is labelled "calibration: easy" where all attempts passed. The brief asked for hard tasks and this part was not reached.
* Few attempts per task, so the intervals are wide. The attempt counts are in the table and in `results/DIFFICULTY.md`. Codex covers part of the suite with one attempt each because it ran out of credits.
* One machine (Apple silicon CPU). No GPU result exists. The Triton task runs in the CPU interpreter in CI and is skipped on macOS.
* Claude models and Codex wrote most of the suite under my brief and were then measured on it. The sandbox keeps the repository and earlier sessions away from them, but they are not independent authors.
* Attempts lost to infrastructure (time-outs of the service, exhausted credits) and attempts made against an older version of a task are excluded and not counted as passes or failures.
* Transcripts are scrubbed by a program that removes anything that looks like an email address, a key or a home path. It also removed some matrix-multiply code that looked like an email address. The graded solutions are stored unscrubbed.
* Solutions share a process with the checks. The screen, the audit hook, the guard and the private result channel stop the attacks in `tests/test_cheats.py`. Three fresh reviewers in a row forged a pass, each after the fixes for the one before. They are not a security boundary against a determined attacker.
* The fixes made after the third review were tested by scripts and not by a fourth independent reviewer, because the project had reached its usage cap. So no review pass has yet come back empty.
* Automatic mutants cover small edits. They do not prove the absence of a wrong rule shared by the spec and the grader.

## Draft application text

<!-- begin:application -->
<!-- end:application -->
