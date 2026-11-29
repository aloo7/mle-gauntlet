# mle-gauntlet

[![ci](https://github.com/aloo7/mle-gauntlet/actions/workflows/ci.yml/badge.svg)](https://github.com/aloo7/mle-gauntlet/actions/workflows/ci.yml)
[![license: MIT](https://img.shields.io/badge/license-MIT-0F4C81.svg)](LICENSE)
[![python 3.11 | 3.12](https://img.shields.io/badge/python-3.11%20%7C%203.12-0F4C81.svg)](pyproject.toml)

ML engineering tasks whose graders must kill every planted bug, and accept correct solutions written another way, before any coding agent is measured on them.

<!-- begin:hero -->
**295 / 295** planted bugs killed · **30 / 30** correct alternates accepted · **26 tasks** in 7 camps · **1360 / 1464** automatic mutants killed on 25 CPU tasks · **75 / 75** attempts passed by Claude Opus 5.5
<!-- end:hero -->

### Start here in 60 seconds

```bash
git clone https://github.com/aloo7/mle-gauntlet && cd mle-gauntlet
pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU build; much smaller
pip install -e ".[dev]"
python -m gauntlet grade knl_logsumexp tasks/knl_logsumexp/reference.py                # PASS
python -m gauntlet grade knl_logsumexp tasks/knl_logsumexp/mutants/textbook_shift.py   # FAIL
python -m gauntlet validate knl_logsumexp   # check this grader against all its planted bugs
```

The second command grades the log-sum-exp "trick in every tutorial": it subtracts the maximum, so it never overflows and looks finished, but it loses most of its precision when the answer is close to zero. The grader names each check that caught it, the input, the exact value and the error in ulps.

### For reviewers: a 5-minute tour

1. **The verdict path** in [Architecture](#architecture), then `src/gauntlet/worker.py` and `src/gauntlet/runner.py`: how a PASS gets out of a process that also runs untrusted code.
2. **One task end to end:** [`tasks/knl_logsumexp/`](tasks/knl_logsumexp): `TASK.md` (the spec), `grader.py` (each check says what it catches), `mutants/` (each bug states why it is plausible), `STUDY.md`.
3. **[`MUTATION_REPORT.md`](MUTATION_REPORT.md):** which check kills which planted bug, for every task.
4. **[`CASE_STUDIES.md`](CASE_STUDIES.md):** seven bugs caught in this repository's own work, by the harness, by the builders and by reviewer agents, including four forged passes.
5. **[`review/REVIEWS.md`](review/REVIEWS.md)** and **[`results/DIFFICULTY.md`](results/DIFFICULTY.md):** reviews of five deliberately broken tasks, and the agent study with its intervals.

## Why it matters

A benchmark is only as good as its grader. A grader that accepts a wrong solution inflates every score measured with it, and one that rejects a correct solution sends the model or the engineer after a bug that does not exist. Most suites never test the grader. Here each grader must earn its place: it has to accept the reference and at least one correct solution written another way, reject a realistic broken starter, and kill every hand-planted bug; a check that kills nothing fails the build. Ground truth never comes from the reference: it is Decimal or Fraction arithmetic, PyTorch's own kernels, brute-force enumeration or a closed form.

## Architecture

**Task lifecycle.** Nothing reaches an agent until the validate gate passes, and CI runs the gate on every push.

```mermaid
flowchart TB
  spec["TASK.md<br/>numbered requirements"] --> grader["grader.py<br/>named checks; truth from<br/>exact arithmetic, never<br/>from the reference"]
  spec --> sols["solutions to judge<br/>reference.py, alternates/ (correct),<br/>starter.py, mutants/ (wrong)"]
  grader --> gate{"validate gate"}
  sols --> gate
  gate -- "reference and alternates pass;<br/>starter and every mutant fail;<br/>every check kills something" --> ok["task accepted"]
  gate -- "anything else" --> red["CI fails"]
  ok --> auto["automutate<br/>seeded single edits,<br/>every survivor explained"]
  ok --> agent["agent-eval<br/>TASK.md + starter.py only,<br/>leak probe, sandbox"]
  ok --> audit["audit<br/>seed sweeps, reruns,<br/>tolerance headroom"]
```

**The verdict path.** A solution runs in the same process as its checks, because the checks observe in-place mutation, RNG state, autograd and peak memory. So the result has to survive a solution that tries to forge it. Three reviewer agents that had not seen the build attacked it one after another, each after the fixes for the one before, and between them forged a PASS four times. `python scripts/case_evidence.py` grades each saved attack in [`review/exploits`](review/exploits) on the commit it attacked, where all four still get a full PASS (two of the files were edited afterwards in how they find the repository, and say so), and on the current tree, where the static screen refuses every one (`results/case_evidence.json`, key `forged_pass`). The three drawn below are also each stopped by a second layer when the screen is switched off; the fourth, through `typing.ForwardRef`, is stopped by the audit hook (case study 7). One route is stopped by the screen alone, and is recorded as a known gap.

```mermaid
flowchart TB
  sol["solution.py"] --> screen{"Static screen<br/>AST allowlist; refuses<br/>every saved attack"}
  screen -- "refused" --> lerr["load error: FAIL"]
  screen -- "accepted" --> proc["Disposable worker process<br/>stdout pointed at /dev/null"]
  proc --> hook["Audit hook<br/>file access, generated code,<br/>traceback frames, processes"]
  hook --> guard["Tamper guard<br/>library and grader identities<br/>checked after every check"]
  guard --> chan["Verdict channel<br/>private fd + secret nonce,<br/>encoder captured before load,<br/>os._exit skips exit handlers"]
  chan --> run["Runner accepts exactly one<br/>JSON document with the nonce"]
  run --> verdict["PASS or FAIL per check"]

  a3(["Attack 3: string.Formatter<br/>walks to a traceback frame"]) -. "screen off: refused here" .-> hook
  a1(["Attack 1: patch json.dumps<br/>while the verdict is encoded"]) -. "screen off: caught here" .-> guard
  a2(["Attack 2: exit handler<br/>rewrites the result file"]) -. "screen off: defeated here" .-> chan
  gap(["Known gap: sys._getframe walk<br/>to the worker's locals"]) -. "stopped only by the screen" .-> screen
```

Each attack is a file in [`review/exploits`](review/exploits) and a case in `tests/test_cheats.py`, run with the screen on and off. The known gap has two tests: one pins that the screen refuses it, and one is a strict expected failure that will fail loudly once a layer behind the screen closes it.

## Results

Every number below is written by a script into `results/` and copied here by `scripts/render_docs.py`; the charts are drawn from the same files by `scripts/make_figures.py`. CI fails if either is out of date.

<!-- begin:fig_mutants -->
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/mutants-dark.svg">
  <img alt="Bar chart of planted bugs per task for 26 tasks. All 295 of 295 are killed. 281 of them get past every check marked obvious and are caught only by a deeper check. The task with the most planted bugs is dat_inr_converge with 21." src="docs/figures/mutants-light.svg">
</picture>
<!-- end:fig_mutants -->

A check marked `obvious` is the test most people would write first. Most planted bugs survive it, which is the point of planting them: they are the mistakes that look finished.

<!-- begin:fig_automutate -->
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/automutate-dark.svg">
  <img alt="Bar chart: 1360 of 1464 automatic single-edit mutants of the 25 CPU references are killed. The 104 survivors, by reason: 40 a check that is repeated elsewhere; 22 exact at the precision in use; 18 a special case the general path already handles; 14 equivalent order, symmetry or placeholder; 9 changes cost or a safe default, not results; 1 outside what the spec tests." src="docs/figures/automutate-light.svg">
</picture>
<!-- end:fig_automutate -->

<!-- begin:fig_agents -->
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/agents-dark.svg">
  <img alt="Dot plot of pass@1 per task with 95% Wilson intervals. Attempts passed: claude-haiku-5-5 (Claude Code, high effort): 46 of 48; claude-opus-5-5 (Claude Code, high effort): 75 of 75; gpt-6.2-sol (Codex, high effort): 8 of 8. The agents differ only on dat_inr_converge; elsewhere every agent passed every attempt, and the intervals are wide because attempts are few." src="docs/figures/agents-light.svg">
</picture>
<!-- end:fig_agents -->

<!-- begin:fig_performance -->
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/performance-dark.svg">
  <img alt="Dot plot on a log scale of four reference solutions against naive baselines, measured on Darwin arm64, Python 3.11.15, NumPy 2.4.6. Tiled attention, 2048 x 8192 scores: peak memory: 0.85 MiB against 384 MiB for full attention (450 times less), largest difference 7.5e-16. Cross entropy and gradients, 4096 tokens x 4096 classes: peak memory: 3.55 MiB against 129 MiB with full logits (36 times less), losses differ by 6.6e-08. float32 to FP8 E4M3 in NumPy: throughput: 135 million elements per second. logsumexp within 0.75 ulp, double-double arrays against a Decimal loop: time: 2.6 ms against 555 ms, 217 times faster. Exact blocked top-10, 32 queries x 4000 rows, against a Python loop: time: 1.30 ms against 50 ms, 39 times faster, same indices: True." src="docs/figures/performance-light.svg">
</picture>
<!-- end:fig_performance -->

The baselines are deliberately naive (the full-attention baseline keeps three score-sized arrays alive, and the logsumexp baseline is a Decimal loop), so these show what each reference avoids, not a speedup over a careful implementation. Timings come from one machine and move with it. The peak memory figures are tracemalloc peaks and reproduce exactly; the largest-difference figures are floating-point rounding and can change on another machine (the attention row gives 9.7e-17 instead of 7.5e-16 on Linux x86_64 with Python 3.12.3, `python scripts/performance.py`), always far inside the tolerance.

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

### Which camp is this?

<!-- begin:camps -->
| camp | tasks | what they cover | planted bugs killed |
|---|---|---|---|
| Inference | [inf_kv_cache](tasks/inf_kv_cache/TASK.md), [inf_paged_kv](tasks/inf_paged_kv/TASK.md), [inf_sampling](tasks/inf_sampling/TASK.md), [inf_spec_decode](tasks/inf_spec_decode/TASK.md) | LLM inference | 39 of 39 |
| Evaluation | [evl_calibration](tasks/evl_calibration/TASK.md), [evl_judge_agreement](tasks/evl_judge_agreement/TASK.md), [evl_pass_at_k](tasks/evl_pass_at_k/TASK.md) | Calibration; Inter-rater agreement; Evaluation statistics | 27 of 27 |
| Data | [dat_inr_converge](tasks/dat_inr_converge/TASK.md), [dat_leakage](tasks/dat_leakage/TASK.md), [dat_minhash](tasks/dat_minhash/TASK.md) | Currency grammars, exact accounting and evidence agreement; Similarity, split integrity and held-out rank discrimination; Data engineering | 44 of 44 |
| Retrieval | [rag_bm25](tasks/rag_bm25/TASK.md), [rag_eval_harness](tasks/rag_eval_harness/TASK.md), [rag_rank_metrics](tasks/rag_rank_metrics/TASK.md) | Sparse retrieval; Character evidence, answer metrics and paired ablations; Ranking and fusion | 33 of 33 |
| MLOps | [mlo_grad_accum](tasks/mlo_grad_accum/TASK.md), [mlo_loss_scaling](tasks/mlo_loss_scaling/TASK.md), [mlo_lr_schedule](tasks/mlo_lr_schedule/TASK.md), [mlo_resume](tasks/mlo_resume/TASK.md) | Training infrastructure; Mixed-precision training | 49 of 49 |
| Compression | [cmp_gptq](tasks/cmp_gptq/TASK.md), [cmp_int8](tasks/cmp_int8/TASK.md), [cmp_lora](tasks/cmp_lora/TASK.md) | Quantisation; Parameter-efficient fine-tuning | 36 of 36 |
| GPU / kernel (checked on CPU) | [knl_ce_memory](tasks/knl_ce_memory/TASK.md), [knl_fp8_cast](tasks/knl_fp8_cast/TASK.md), [knl_logsumexp](tasks/knl_logsumexp/TASK.md), [knl_online_softmax](tasks/knl_online_softmax/TASK.md), [knl_topk_throughput](tasks/knl_topk_throughput/TASK.md), [knl_triton_softmax](tasks/knl_triton_softmax/TASK.md) | Memory efficient loss kernels; Low precision number formats; Numerical computing; Fused attention kernels; Blocked retrieval kernels; Triton tiling, stable reductions and strided layouts | 67 of 67 |
<!-- end:camps -->

### Findings

<!-- begin:findings -->
**Question.** Once a task is fully specified and its grader has killed every planted bug, does it still separate frontier coding agents?

**Method.** 26 tasks, graders checked on 295 planted bugs and 30 alternate solutions. Each agent got `TASK.md` and `starter.py` in a fresh sandbox, after a probe confirmed it could not read the reference, grader or mutants. Pass@1 per task with a 95% Wilson interval. Only valid attempts count: attempts that hit a network error or ran before the task last changed are excluded and listed in `results/DIFFICULTY.md` (each of those passed the grader of its day or gave no answer), and the one failed Opus attempt passed once a harness bug was fixed and it was graded again (case study 6).

| agent and model | tasks | attempts per task | attempts passed | tasks easy / mixed / hard |
|---|---|---|---|---|
| claude-haiku-5-5 (Claude Code, high effort) | 25 | 1 to 2 | 46 of 48 | 24 / 0 / 1 |
| claude-opus-5-5 (Claude Code, high effort) | 25 | 3 | 75 of 75 | 25 / 0 / 0 |
| gpt-6.2-sol (Codex, high effort) | 8 | 1 | 8 of 8 | 8 / 0 / 0 |

**Findings.** The tasks barely separate these agents: 1 of 25 tasks produced any difference. Every miss: claude-haiku-5-5 (Claude Code, high effort) on dat_inr_converge: 0 of 2, failing `rejects_ambiguity_and_extraneous_text`, `path_isolation`. The adversary that did separate was the harness itself: three fresh reviewer agents forged a PASS before the verdict channel was hardened (case study 7).

**Limitations.** With 3 attempts, a perfect score only bounds pass@1 to [0.44, 1.00]. The measured models also helped write the suite, so they are not independent of it. The agent runner uses the macOS sandbox. Difficulty labels in `task.toml` are the author's prior and were not recalibrated after measurement.
<!-- end:findings -->

<details>
<summary>Every task: what makes it hard, one bug its grader catches, and agent results</summary>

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

</details>

<details>
<summary>Full validate output, one row per task</summary>

<!-- begin:validate -->
```
$ TRITON_INTERPRET=1 python -m gauntlet validate
task                  camp         checks  reference starter  alternates mutants killed    sec  verdict
-------------------------------------------------------------------------------------------------------
cmp_gptq              compression      14  pass      fails    2/2 pass   13/13             8.1  OK
cmp_int8              compression      15  pass      fails    1/1 pass   10/10             5.3  OK
cmp_lora              compression      14  pass      fails    2/2 pass   13/13             7.0  OK
dat_inr_converge      data             10  pass      fails    1/1 pass   21/21             5.6  OK
dat_leakage           data             11  pass      fails    1/1 pass   12/12             5.3  OK
dat_minhash           data             14  pass      fails    1/1 pass   11/11            23.3  OK
evl_calibration       evaluation       12  pass      fails    1/1 pass   11/11             5.4  OK
evl_judge_agreement   evaluation       10  pass      fails    1/1 pass   8/8               4.7  OK
evl_pass_at_k         evaluation       10  pass      fails    1/1 pass   8/8               6.0  OK
inf_kv_cache          inference        14  pass      fails    1/1 pass   11/11             6.8  OK
inf_paged_kv          inference        13  pass      fails    1/1 pass   9/9               5.7  OK
inf_sampling          inference        14  pass      fails    2/2 pass   10/10             5.0  OK
inf_spec_decode       inference        14  pass      fails    1/1 pass   9/9               9.6  OK
knl_ce_memory         kernel           12  pass      fails    1/1 pass   11/11            14.7  OK
knl_fp8_cast          kernel           12  pass      fails    2/2 pass   10/10            29.7  OK
knl_logsumexp         kernel           17  pass      fails    1/1 pass   17/17            12.7  OK
knl_online_softmax    kernel           13  pass      fails    1/1 pass   9/9               8.6  OK
knl_topk_throughput   kernel           12  pass      fails    1/1 pass   9/9              12.7  OK
knl_triton_softmax    kernel           12  pass      fails    1/1 pass   11/11            38.8  OK
mlo_grad_accum        mlops            15  pass      fails    1/1 pass   12/12             7.1  OK
mlo_loss_scaling      mlops            14  pass      fails    1/1 pass   9/9               4.9  OK
mlo_lr_schedule       mlops            14  pass      fails    1/1 pass   14/14             5.0  OK
mlo_resume            mlops            14  pass      fails    1/1 pass   14/14            27.5  OK
rag_bm25              retrieval        10  pass      fails    1/1 pass   8/8               6.1  OK
rag_eval_harness      retrieval        10  pass      fails    1/1 pass   13/13             4.8  OK
rag_rank_metrics      retrieval         9  pass      fails    1/1 pass   12/12             5.6  OK
-------------------------------------------------------------------------------------------------------
26 validated, 0 skipped, 329 checks, 295/295 mutants killed, 0 invalid
```
<!-- end:validate -->

</details>

## Quick start

```bash
git clone https://github.com/aloo7/mle-gauntlet && cd mle-gauntlet
pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU PyTorch is enough
pip install -e ".[dev,gpu]"                 # the gpu extra adds Triton (Linux only)
python -m gauntlet list                     # tasks, camps and difficulty labels
python -m gauntlet validate --jobs 4        # check every CPU grader against its mutants
TRITON_INTERPRET=1 python -m gauntlet validate --jobs 4   # all tasks, Triton on its CPU interpreter
python -m gauntlet audit --root review/flawed   # find the planted flaws in five broken tasks
python -m gauntlet automutate knl_logsumexp     # seeded single edits of one reference
pytest -n 4                                 # meta-tests, attacks on the harness, property tests
python scripts/render_docs.py --check && python scripts/make_figures.py --check
```

Measuring an agent needs macOS (the runner uses the Seatbelt sandbox) and the Claude Code or Codex command line tool, signed in:

```bash
python -m gauntlet agent-eval knl_logsumexp --agent claude --model claude-opus-5-5 -k 3 --cap 10
python scripts/difficulty.py                # rebuild results/DIFFICULTY.md from results/agent_runs
```

## How it's verified

| CI job | what it checks |
|---|---|
| `lint` | ruff, formatting, `mypy --strict`, every generated block and chart matches `results/`, no en or em dashes anywhere |
| `test` (Python 3.11 and 3.12) | every CPU grader passes the validate gate; meta-tests on every task, attacks on the harness, Hypothesis property tests of every reference |
| `audit` | the real suite has no audit errors under seed sweeps and reruns (CI uses 4 seeds and 2 reruns to stay fast; the committed `results/audit_suite.json` used 10 and 5, and its warnings are listed in `results/audit_suite.txt`), and the five flawed review tasks are caught |
| `triton` | the Triton kernel task passes the gate on the CPU interpreter (correctness only, no speed numbers) |

Real mistakes in this repository's own work were caught by the harness, by the builders and by reviewer agents, each written up with the command that reproduces it in [`CASE_STUDIES.md`](CASE_STUDIES.md): a grader that reported "8/8 mutants killed" while the reference was failing; a wrong ground truth that a correct alternate solution exposed; 14 of 60 automatic mutants surviving a suite whose hand-written mutants were all dead; a check that might fail on another CPU; a seed sweep that swept nothing; the only failed Opus attempt, which was the harness's bug; and the forged passes above. [`AUTHORING.md`](AUTHORING.md) is the standard a new task must meet.

## How this was built

With coding agents, heavily, and every commit says so. I wrote the brief, the rules a grader must obey, the review format and the acceptance gates, and decided what was accepted. Claude Opus 5.5 in Claude Code built the harness, Claude Sonnet 5.5 subagents and Codex built the task batches from a shared specification, and reviewer agents that had not seen the build attacked it. [`HOW_I_WORK.md`](HOW_I_WORK.md) has who did what, including what went wrong. This README, the charts and the frame-walk tests were added later in the same way, with an agent drafting and the scripts deciding.

## Limitations

- **The tasks do not separate frontier agents.** The brief asked for tasks that are hard for frontier agents; the measurement says Opus passes all of them. The difficulty labels in `task.toml` are the author's prior and were not recalibrated. What this repository does show is the other half of the problem: that a PASS means something.
- **The agent study is small.** One to three attempts per task, and Codex ran on part of the suite only, so a perfect score still has a wide interval. The measured models also helped write the tasks, so they are not independent of them.
- **The sandbox is not a security boundary.** Checks and solution share a process. The layers stop every attack in the test suite, but one route (a frame walk to the worker's locals) is stopped by the static screen alone. Run untrusted code in a container too.
- **Some tolerances are not stated in the spec.** `AUTHORING.md` asks for a number for every tolerance, but the audit still warns about checks whose tolerance `TASK.md` does not state, and about one check where the reference uses most of its allowed error (`results/audit_suite.txt`).
- **macOS-only agent runner, one machine for timings.** `agent-eval` uses Seatbelt. Validate timings and speed rows come from the machines named above; there are no GPU speed numbers.

## License

[MIT](LICENSE). To cite, use [`CITATION.cff`](CITATION.cff) (GitHub shows a "Cite this repository" button). Contributions follow [`CONTRIBUTING.md`](CONTRIBUTING.md).

Ayush Tiwary, founder of KRISEVA AI (procurement software for India's defence and space sector). B.Tech in Computer Science from VIT, PG Diploma in AI-ML and Agentic AI Engineering at IIT Gandhinagar. [GitHub](https://github.com/aloo7), [LinkedIn](https://www.linkedin.com/in/ayushtiwary7/), [kriseva.in](https://kriseva.in).
