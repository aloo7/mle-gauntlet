# Evidence report

## Links

* Repository: https://github.com/aloo7/mle-gauntlet
* CI badge: https://github.com/aloo7/mle-gauntlet/actions/workflows/ci.yml/badge.svg
* Agent runs, timing rows and automatic mutants were produced at commit `8e24cfb923ee3be8e241a944446f74b8a0dc9a49` on Apple silicon (macOS). The planted-bug validation in `results/validate.json` was regenerated at commit `4e7c24e` on Linux x86_64, with the Triton task on its CPU interpreter; the file records its machine.

## Headline numbers

Generated from `results/*.json` by `python scripts/render_docs.py`.

<!-- begin:headline -->
| result | value | command |
|---|---|---|
| Tasks | 26 in 7 camps | `python -m gauntlet list` |
| Planted bugs (hand-written mutants) killed by the graders | 295 of 295, on 26 of 26 tasks | `TRITON_INTERPRET=1 python -m gauntlet validate` |
| Planted bugs that get past every check marked obvious | 281 of 295: only a deeper check catches them | `TRITON_INTERPRET=1 python -m gauntlet validate` |
| Correct alternate solutions, written another way, accepted | 30 of 30 | `TRITON_INTERPRET=1 python -m gauntlet validate` |
| Machine for the rows above | Linux-6.18.44-fc-v880-x86_64-with-glibc2.39, Python 3.12.3, NumPy 2.5.5, torch 2.15.0+cu132 | `TRITON_INTERPRET=1 python -m gauntlet validate` |
| Hypothesis property tests (`@given`) in tests/properties | 110 | `awk '/^@given/ {n++} END {print n}' tests/properties/*.py` |
| Seeds swept per reference and alternate (25 CPU tasks), failures | 20 seeds, 0 failures | `python scripts/seed_sweep.py --write` |
| Automatic mutants killed (a seeded sample of up to 60 single edits per reference, on the 25 CPU tasks; the Triton kernel is not swept) | 1360 of 1464; each survivor is read, explained and categorised in results/automutate_triage.json | `python -m gauntlet automutate` |
| Flawed review tasks flagged by the audit | 5 of 5 | `python -m gauntlet audit --root review/flawed` |
| claude-haiku-5-5 (Claude Code, high effort): attempts passed | 46 of 48 (mean pass@1 0.96; tasks: 24 easy, 0 mixed, 1 hard) | `python scripts/difficulty.py` |
| claude-opus-5-5 (Claude Code, high effort): attempts passed | 75 of 75 (mean pass@1 1.00; tasks: 25 easy, 0 mixed, 0 hard) | `python scripts/difficulty.py` |
| gpt-6.2-sol (Codex, high effort): attempts passed | 8 of 8 (mean pass@1 1.00; tasks: 8 easy, 0 mixed, 0 hard) | `python scripts/difficulty.py` |
| Machine for the seed, automatic-mutant and agent rows | Apple silicon (macOS), committed at 8e24cfb | `git show --stat 8e24cfb -- results/` |
| Tiled attention, 2048 x 8192 scores: peak memory | 0.85 MiB against 384 MiB for full attention (450 times less), largest difference 7.5e-16 | `python scripts/performance.py` |
| Cross entropy and gradients, 4096 tokens x 4096 classes: peak memory | 3.55 MiB against 129 MiB with full logits (36 times less), losses differ by 6.6e-08 | `python scripts/performance.py` |
| float32 to FP8 E4M3 in NumPy: throughput | 135 million elements per second | `python scripts/performance.py` |
| logsumexp within 0.75 ulp, double-double arrays against a Decimal loop: time | 2.6 ms against 555 ms, 217 times faster | `python scripts/performance.py` |
| Exact blocked top-10, 32 queries x 4000 rows, against a Python loop: time | 1.30 ms against 50 ms, 39 times faster, same indices: True | `python scripts/performance.py` |
| LSH candidates at Jaccard threshold 0.8 (11 bands of 11), 400 pairs per point | recall 0.863 at 0.85, 0.988 at 0.90, 1.000 at 0.95; false positive rate 0.010 at 0.50, 0.040 at 0.60, 0.220 at 0.70; exact verification then drops every false positive | `python scripts/performance.py` |
| Machine for the timing rows | Darwin arm64, Python 3.11.15, NumPy 2.4.6 | `python scripts/performance.py` |
<!-- end:headline -->

The five hardest tasks for each agent (lowest pass@1, then longest median time). Every pass rate, interval and failed check is in [results/DIFFICULTY.md](results/DIFFICULTY.md). Reproduce with `python scripts/difficulty.py`.

<!-- begin:hardest -->
| agent | task | pass@1 | attempts | median seconds |
|---|---|---|---|---|
| claude-haiku-5-5 (Claude Code, high effort) | dat_inr_converge | 0.00 | 2 | 302 |
| claude-haiku-5-5 (Claude Code, high effort) | knl_logsumexp | 1.00 | 2 | 600 |
| claude-haiku-5-5 (Claude Code, high effort) | knl_topk_throughput | 1.00 | 2 | 511 |
| claude-haiku-5-5 (Claude Code, high effort) | mlo_resume | 1.00 | 2 | 324 |
| claude-haiku-5-5 (Claude Code, high effort) | knl_ce_memory | 1.00 | 2 | 299 |
| claude-opus-5-5 (Claude Code, high effort) | knl_ce_memory | 1.00 | 3 | 720 |
| claude-opus-5-5 (Claude Code, high effort) | knl_topk_throughput | 1.00 | 3 | 364 |
| claude-opus-5-5 (Claude Code, high effort) | evl_calibration | 1.00 | 3 | 245 |
| claude-opus-5-5 (Claude Code, high effort) | dat_inr_converge | 1.00 | 3 | 190 |
| claude-opus-5-5 (Claude Code, high effort) | knl_logsumexp | 1.00 | 3 | 177 |
| gpt-6.2-sol (Codex, high effort) | cmp_gptq | 1.00 | 1 | 884 |
| gpt-6.2-sol (Codex, high effort) | evl_calibration | 1.00 | 1 | 579 |
| gpt-6.2-sol (Codex, high effort) | dat_inr_converge | 1.00 | 1 | 404 |
| gpt-6.2-sol (Codex, high effort) | cmp_int8 | 1.00 | 1 | 382 |
| gpt-6.2-sol (Codex, high effort) | dat_leakage | 1.00 | 1 | 337 |
<!-- end:hardest -->

## Task inventory

<!-- begin:tasks -->
| task | camp | what makes it hard | a bug the grader catches | mutants killed | claude-haiku-5-5 pass@1 | claude-opus-5-5 pass@1 | gpt-6.2-sol pass@1 |
|---|---|---|---|---|---|---|---|
| [cmp_gptq](tasks/cmp_gptq/TASK.md) | compression | Error feedback through the Cholesky factor of the inverse Hessian, with groups, activation order and dead columns interacting | Group scales are taken from the original weights, before any error feedback has been added to them | 13/13 | 2/2 | 3/3 | 1/1 |
| [cmp_int8](tasks/cmp_int8/TASK.md) | compression | Integer-only inference: fixed-point multipliers, two saturation points and a tie rule, all exact | Requantisation multiplies the accumulator by the real multiplier in float64 and rounds half away | 10/10 | 2/2 | 3/3 | 1/1 |
| [cmp_lora](tasks/cmp_lora/TASK.md) | compression | Merge and unmerge must restore every bit for any order of several adapters | unmerge subtracts the delta from the merged weight instead of restoring the saved one | 13/13 | 2/2 | 3/3 | 1/1 |
| [dat_inr_converge](tasks/dat_inr_converge/TASK.md) | data | A grammar for Indian currency in figures, words and Devanagari digits, with exact paise and three independent paths | Strips commas without validating their grouping | 21/21 | 0/2 | 3/3 | 1/1 |
| [dat_leakage](tasks/dat_leakage/TASK.md) | data | Exact Jaccard cut-offs, cross-fitted target encoding and rank AUC with ties, with no in-sample leak in the detector itself | Computes target means from all rows, including the rows being scored | 12/12 | 2/2 | 3/3 | 1/1 |
| [dat_minhash](tasks/dat_minhash/TASK.md) | data | Exact modular hashing beyond uint64, banding that mixes nothing up, and a pipeline that never compares all pairs | The hash family a*x + b is computed directly in uint64, so every product above 2**64 wraps before the reduction mod p | 11/11 | 2/2 | 3/3 | not run |
| [evl_calibration](tasks/evl_calibration/TASK.md) | evaluation | Bin edges, tie groups and a temperature fit that must reach the true optimum or the stated bound | Partitions observations by rank even within a tie group | 11/11 | 2/2 | 3/3 | 1/1 |
| [evl_judge_agreement](tasks/evl_judge_agreement/TASK.md) | evaluation | Weighted kappa, position bias after label swap and exact binomial tails, with degenerate tables defined | Mistakes first position for A in both orientations | 8/8 | 2/2 | 3/3 | 1/1 |
| [evl_pass_at_k](tasks/evl_pass_at_k/TASK.md) | evaluation | Unbiased pass@k in exact form and a paired bootstrap whose quantiles and p-value are fully specified | Draws independent bootstrap rows for the two models | 8/8 | 2/2 | 3/3 | 1/1 |
| [inf_kv_cache](tasks/inf_kv_cache/TASK.md) | inference | Left padding, sliding window, rollback and chunked decode must all agree with a full forward pass | Decode shortens the cache to window + rollback slots before the new chunk attends | 11/11 | 2/2 | 3/3 | not run |
| [inf_paged_kv](tasks/inf_paged_kv/TASK.md) | inference | Copy on write, reference counts, prefix sharing and atomic failure in one allocator | The prefix index is keyed by the tokens inside one block, not by the whole prefix up to it | 9/9 | 2/2 | 3/3 | not run |
| [inf_sampling](tasks/inf_sampling/TASK.md) | inference | The order of penalty, temperature, top-k and top-p, with renormalisation and tie rules exact | Top-k zeroes the other tokens but does not renormalise before top-p reads its running sum | 10/10 | 2/2 | 3/3 | not run |
| [inf_spec_decode](tasks/inf_spec_decode/TASK.md) | inference | The output distribution must equal the target, proved by exact enumeration and a powered test | residual is target | 9/9 | 2/2 | 3/3 | not run |
| [knl_ce_memory](tasks/knl_ce_memory/TASK.md) | kernel | Loss and gradients to a few ulp with peak memory under a fixed budget and no logits matrix | takes log(total) - z_t for the loss and p_t - 1 for the target gradient | 11/11 | 2/2 | 3/3 | not run |
| [knl_fp8_cast](tasks/knl_fp8_cast/TASK.md) | kernel | Correct rounding for three formats, with NaN, overflow and layout rules, at a speed floor | Goes through float16 on the way to FP8, so a value is rounded twice | 10/10 | 2/2 | 3/3 | not run |
| [knl_logsumexp](tasks/knl_logsumexp/TASK.md) | kernel | Near the last bit of float64 under heavy cancellation, at array speed | Subtracts the max but then uses log(sum) instead of log1p of the tail | 17/17 | 2/2 | 3/3 | not run |
| [knl_online_softmax](tasks/knl_online_softmax/TASK.md) | kernel | Tiled attention with a running maximum, masks and constant memory, equal to full attention | Rescales the running numerator when the maximum moves but forgets the running denominator | 9/9 | 2/2 | 3/3 | not run |
| [knl_topk_throughput](tasks/knl_topk_throughput/TASK.md) | kernel | Exact ties, NaN and exclusions for blocked top-k inside a memory budget and a speed floor | keeps the block top-k with argpartition, which picks arbitrary rows among ties | 9/9 | 2/2 | 3/3 | not run |
| [knl_triton_softmax](tasks/knl_triton_softmax/TASK.md) | kernel | One fused Triton kernel for any width, stride and output view (GPU task, checked on the CPU interpreter) | Adds zero-valued logits in padded lanes | 11/11 | not run | not run | not run |
| [mlo_grad_accum](tasks/mlo_grad_accum/TASK.md) | mlops | Uneven micro-batches, regularisation, clipping and empty batches must equal one large batch | Each micro-batch contributes its own mean loss and the step averages the micro-batch means | 12/12 | 2/2 | 3/3 | not run |
| [mlo_loss_scaling](tasks/mlo_loss_scaling/TASK.md) | mlops | Overflow detection, unscale order, skipped steps and checkpointing of the scaler state | The gradient norm is taken and clipped on the scaled gradients, before they are divided by the scale | 9/9 | 2/2 | 3/3 | not run |
| [mlo_lr_schedule](tasks/mlo_lr_schedule/TASK.md) | mlops | Closed-form cosine cycles to the last bit, with restartable state and several parameter groups | The half angle is written pi/2 - pi*j/(2L) instead of pi*(L-j)/(2L) | 14/14 | 2/2 | 3/3 | not run |
| [mlo_resume](tasks/mlo_resume/TASK.md) | mlops | A resumed run must match the uninterrupted one bit for bit, for any worker count, without touching global state | the noise seed of a sample also includes the id of the worker that would have loaded its batch | 14/14 | 2/2 | 3/3 | not run |
| [rag_bm25](tasks/rag_bm25/TASK.md) | retrieval | Incremental statistics that match Decimal truth after any add or remove, with sparse search speed | Leaves the total token count unchanged after removal | 8/8 | 2/2 | 3/3 | not run |
| [rag_eval_harness](tasks/rag_eval_harness/TASK.md) | retrieval | Separates retrieval from generation with nested evidence, abstentions and a paired test | Counts nested evidence more than once | 13/13 | 1/1 | 3/3 | not run |
| [rag_rank_metrics](tasks/rag_rank_metrics/TASK.md) | retrieval | nDCG ideal over unseen documents, competition ranks and fusion order decided by exact rationals | Sorts fused scores after rounding contributions to float | 12/12 | 1/1 | 3/3 | not run |
<!-- end:tasks -->

## Case studies

Full text in [CASE_STUDIES.md](CASE_STUDIES.md). Reproduce with `python scripts/case_evidence.py`.

1. **A perfect mutation score that proved nothing.** The first run of the first task killed every mutant while the reference failed. The tamper guard read a normal PyTorch wrapper as a patched library and failed everybody. A grader that fails everything has a perfect kill rate, so a kill now needs a named behavioural failure, and the reference and alternates must pass in the same run.
2. **The ground truth was wrong.** The logsumexp grader lost a tiny tail even at 60 decimal digits and expected exactly 0. No mutant could reveal that, because mutants are wrong anyway. A correct alternate written another way failed the check, which is why every task must ship one.
3. **Hand-written mutants were not enough.** All planted bugs were dead, yet automatic one-token edits of the reference survived. Reading the survivors gave real holes: a guard that swallowed a one-element input, a default axis nobody tested, an infinite slice. The same reading was later done for every task and closed five more holes.
4. **A check on a knife edge.** A sampling check compared values whose order depended on the last bit of `exp`. It passed on every seed on this machine and might have failed on another CPU. The threshold moved off the edge, and a copy with a one-ulp different `exp` is now an alternate that must pass.
5. **The seed sweep that swept nothing.** The runner overwrote the seed offset with its own default, so twenty seeds meant seed 0 twenty times. A builder agent found it by reading the harness. A meta-test now fails on the old code and a script runs the real sweep.

6. **The only failed Opus attempt was our bug.** One Opus attempt failed a memory check after a run of passes. The solution was correct but slow, and a default time limit in the grader, never stated in the task, had killed it. The limit is now a hang guard with a meta-test, every saved solution was graded again, and the false failure was removed even though it was then the only number that made the suite look hard.

7. **A forged pass.** A fresh reviewer, told to break the repository, got a full PASS from two solutions that solve nothing: one patched `json.dumps` inside the worker, one overwrote the result file from an exit handler. The existing attacks all aimed at the checks, and nobody had aimed at the channel that carries the verdict. Solutions are now screened before they run, the result travels on a private descriptor with a nonce, and the process ends before exit handlers. Every attack in `tests/test_cheats.py` must fail with the screen on and with it off; one known route, a frame walk up to the worker's locals, is stopped only by the screen and is recorded as a strict expected failure (case study 7). A second reviewer then walked around the screen through `string.Formatter`, which led to an audit hook that watches events instead of names, and a third found an exemption in that hook.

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

## Questions a reviewer might ask

### knl_logsumexp
**In 20 seconds.** Log of a sum of exponentials is in every softmax. Subtracting the maximum stops overflow but still loses accuracy. The reference carries the rounding error in a second float, so the answer is within 0.75 of the gap between neighbouring floats, and it does that on whole arrays.
1. *Why not just use log1p?* log1p fixes one source of error, the addition of a small number to 1. The sum of many small terms and the final addition of the maximum also round, and the budget allows about one rounding in total.
2. *How do you know the true answer?* Decimal arithmetic at 60 digits, with the small tail kept apart from the 1. The first grader did not keep it apart and was wrong, and a correct second solution exposed it.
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
3. *Is it optimal?* No, it is greedy. Small cases can be enumerated to see where it misses, and on large ones the task only claims the measured output error against plain rounding.

### evl_pass_at_k
**In 20 seconds.** From n attempts with c passes, the unbiased chance that k picks contain a pass is one minus the chance that all k are failures, without replacement. To compare two models you resample problems, the same problems for both.
1. *Why not 1 minus (1 minus p) to the k?* That formula is for drawing with replacement. Putting the estimate c over n into it is biased for small n.
2. *Why pair the models?* Easy and hard problems move both models together. Pairing removes that shared noise, and independent resampling throws the information away.
3. *How many attempts are enough?* Three per task gives a wide interval, and the tables print it. To separate two close models I would add problems before attempts, because problems are the unit of uncertainty.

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
* Two machines: the agent runs and the timing rows on Apple silicon (macOS), the planted-bug validation on Linux x86_64. No GPU result exists; the Triton task is validated on its CPU interpreter.
* The agent and timing tables were measured on macOS at `8e24cfb`. The first Linux CI runs then found what one machine could not: a planted bug that only macOS arithmetic killed, a planted bug that corrupted memory, a runtime hook that refused Triton, and a test that read compiled files. All four were fixed after the measurements, with no change to any spec, reference solution or check. `validate` takes under a minute on the measured machine and about two on a GitHub runner.
* Claude models and Codex wrote most of the suite under my brief and were then measured on it. The sandbox keeps the repository and earlier sessions away from them, but they are not independent authors.
* Attempts lost to infrastructure (time-outs of the service, exhausted credits) and attempts made against an older version of a task are excluded and not counted as passes or failures.
* Transcripts are scrubbed by a program that removes anything that looks like an email address, a key or a home path. It also removed some matrix-multiply code that looked like an email address. The graded solutions are stored unscrubbed.
* Solutions share a process with the checks. The screen, the audit hook, the guard and the private result channel stop the attacks in `tests/test_cheats.py`. Three fresh reviewers in a row forged a pass, each after the fixes for the one before. They are not a security boundary against a determined attacker.
* The fixes made after the third review were tested by scripts and not by a fourth reviewer during the build, because the project had reached its usage cap. Later reviewer agents read the repository on 2026-11-29 while these documents were revised; one of them found the frame-walk route in case study 7, now kept as a strict expected-failure test. No review of the harness has yet come back empty.
* Automatic mutants cover small edits. They do not prove the absence of a wrong rule shared by the spec and the grader.

## One-paragraph summary

<!-- begin:application -->
```text
mle-gauntlet (https://github.com/aloo7/mle-gauntlet, MIT)

An open source suite of 26 ML engineering tasks in 7 camps: inference, evaluation, data, retrieval, MLOps, compression and GPU/kernel work. I designed it around one question: how do you know that a PASS means something?

Each task has a spec, a broken starter, a reference, at least one correct solution written another way, and planted bugs. The grader must accept every correct solution and kill every bug, and a check that catches nothing fails the build. Current result: 295 of 295 planted bugs killed, 30 of 30 alternates accepted. Truth comes from exact arithmetic, brute force or closed forms, never from the reference. Automatic one-token edits of the 25 CPU references (all but the Triton kernel) left 104 survivors, and each one has a written explanation.

Review work: five deliberately broken tasks (loose grader, impossible tolerance, hidden requirement, flaky check, wrong reference). The audit flags 5 of 5 without being told where to look, and REVIEWS.md has the fix for each.

Measurement, reported as measured: Claude Opus 5.5 passed 75 of 75 attempts and Claude Haiku 5.5 passed 46 of 48. So the tasks are labelled easy for Opus, and DIFFICULTY.md explains why fully specified tasks no longer separate frontier agents and what would.

How I work: I write the brief, the gates and the failure criteria, coding agents write most of the code, and scripts decide what is accepted. HOW_I_WORK.md says who did what, including the mistakes.
```
<!-- end:application -->
