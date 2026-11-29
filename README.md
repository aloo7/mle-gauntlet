# mle-gauntlet

![ci](https://github.com/aloo7/mle-gauntlet/actions/workflows/ci.yml/badge.svg)

ML engineering tasks with graders that are proven against planted bugs, and measured against frontier
coding agents.

The brief asked for tasks that are hard for frontier agents. The measurement says that a frontier agent
solves nearly all of them, and that is what this repository reports. What it does prove is the other half of
the problem: that a PASS means something.

A benchmark task is only as good as its grader. Here every grader has to prove itself: it accepts a
reference and at least one correct solution with a different algorithm, it rejects a realistic broken
starter, and it kills every planted bug in `mutants/`. A check that kills nothing fails the build. The
ground truth never comes from the reference: it is Decimal or Fraction arithmetic, PyTorch's own kernels,
brute force enumeration or a closed form.

<!-- begin:validate -->
```
$ python -m gauntlet validate
task                  camp         checks  reference starter  alternates mutants killed    sec  verdict
-------------------------------------------------------------------------------------------------------
cmp_gptq              compression      14  pass      fails    2/2 pass   13/13             8.8  OK
cmp_int8              compression      15  pass      fails    1/1 pass   10/10             4.4  OK
cmp_lora              compression      14  pass      fails    2/2 pass   13/13             5.4  OK
dat_inr_converge      data             10  pass      fails    1/1 pass   21/21             4.7  OK
dat_leakage           data             11  pass      fails    1/1 pass   12/12             3.8  OK
dat_minhash           data             14  pass      fails    1/1 pass   11/11            16.3  OK
evl_calibration       evaluation       12  pass      fails    1/1 pass   11/11             4.0  OK
evl_judge_agreement   evaluation       10  pass      fails    1/1 pass   8/8               3.8  OK
evl_pass_at_k         evaluation       10  pass      fails    1/1 pass   8/8               3.4  OK
inf_kv_cache          inference        14  pass      fails    1/1 pass   11/11             4.7  OK
inf_paged_kv          inference        13  pass      fails    1/1 pass   9/9               4.2  OK
inf_sampling          inference        14  pass      fails    2/2 pass   10/10             4.1  OK
inf_spec_decode       inference        14  pass      fails    1/1 pass   9/9               8.5  OK
knl_ce_memory         kernel           12  pass      fails    1/1 pass   11/11            12.1  OK
knl_fp8_cast          kernel           12  pass      fails    2/2 pass   10/10            18.2  OK
knl_logsumexp         kernel           17  pass      fails    1/1 pass   17/17            15.0  OK
knl_online_softmax    kernel           13  pass      fails    1/1 pass   9/9               7.6  OK
knl_topk_throughput   kernel           12  pass      fails    1/1 pass   9/9               5.7  OK
knl_triton_softmax    kernel               SKIPPED (requires_gpu)
mlo_grad_accum        mlops            15  pass      fails    1/1 pass   12/12             4.9  OK
mlo_loss_scaling      mlops            14  pass      fails    1/1 pass   9/9               4.8  OK
mlo_lr_schedule       mlops            14  pass      fails    1/1 pass   14/14             5.1  OK
mlo_resume            mlops            14  pass      fails    1/1 pass   14/14            44.0  OK
rag_bm25              retrieval        10  pass      fails    1/1 pass   8/8               3.4  OK
rag_eval_harness      retrieval        10  pass      fails    1/1 pass   13/13             3.8  OK
rag_rank_metrics      retrieval         9  pass      fails    1/1 pass   12/12             3.7  OK
-------------------------------------------------------------------------------------------------------
25 validated, 1 skipped, 317 checks, 284/284 mutants killed, 0 invalid
```
<!-- end:validate -->

The full matrix of which check kills which bug is in [MUTATION_REPORT.md](MUTATION_REPORT.md)
(`python -m gauntlet validate --write`).

## Results

<!-- begin:headline -->
| result | value | command |
|---|---|---|
| Tasks | 26 in 7 camps | `python -m gauntlet list` |
| Planted mutants killed | 284 of 284 | `python -m gauntlet validate` |
| Planted mutants that pass the obvious check | 272 of 284 | `python -m gauntlet validate --write` |
| Correct alternate solutions accepted | 29 of 29 | `python -m gauntlet validate` |
| Property tests (Hypothesis) in tests/properties | 110 | `pytest tests/properties` |
| Seeds swept per reference and alternate, failures | 20 seeds, 0 failures | `python scripts/seed_sweep.py --write` |
| Automatic one-token mutants killed | 1360 of 1464, survivors read one by one in results/automutate_triage.json | `python -m gauntlet automutate` |
| Flawed review tasks flagged by the audit | 5 of 5 | `python -m gauntlet audit --root review/flawed` |
| claude claude-haiku-5-5 high: attempts passed | 46 of 48 (mean pass@1 0.96; tasks: 24 easy, 0 mixed, 1 hard) | `python scripts/difficulty.py` |
| claude claude-opus-5-5 high: attempts passed | 75 of 75 (mean pass@1 1.00; tasks: 25 easy, 0 mixed, 0 hard) | `python scripts/difficulty.py` |
| codex gpt-6.2-sol high: attempts passed | 8 of 8 (mean pass@1 1.00; tasks: 8 easy, 0 mixed, 0 hard) | `python scripts/difficulty.py` |
| Tiled attention, 2048 x 8192 scores: peak memory | 0.85 MiB against 384 MiB for full attention (450 times less), largest difference 7.5e-16 | `python scripts/performance.py` |
| Cross entropy and gradients, 4096 tokens x 4096 classes: peak memory | 3.55 MiB against 129 MiB with full logits (36 times less), losses differ by 6.6e-08 | `python scripts/performance.py` |
| float32 to FP8 E4M3 in NumPy: throughput | 135 million elements per second | `python scripts/performance.py` |
| logsumexp within 0.75 ulp, double-double arrays against a Decimal loop: time | 2.6 ms against 555 ms, 217 times faster | `python scripts/performance.py` |
| Exact blocked top-10, 32 queries x 4000 rows, against a Python loop: time | 1.30 ms against 50 ms, 39 times faster, same indices: True | `python scripts/performance.py` |
| LSH candidates at Jaccard threshold 0.8 (11 bands of 11), 400 pairs per point | recall 0.863 at 0.85, 0.988 at 0.90, 1.000 at 0.95; false positive rate 0.010 at 0.50, 0.040 at 0.60, 0.220 at 0.70; exact verification then drops every false positive | `python scripts/performance.py` |
| Machine for the rows above | Darwin arm64, Python 3.11.15, NumPy 2.4.6 | `python scripts/performance.py` |
<!-- end:headline -->

Agents get `TASK.md` and `starter.py` in a fresh sandbox and nothing else; a leak probe runs before every
attempt. Per-task pass rates with intervals, the checks agents fail most, and the reasons are in
[results/DIFFICULTY.md](results/DIFFICULTY.md). Tasks that agents solve every time are labelled
"calibration: easy", not hidden. Raw transcripts are in [results/agent_runs](results/agent_runs).

## Tasks

<!-- begin:tasks -->
| task | camp | what makes it hard | a bug the grader catches | mutants killed | claude claude-haiku-5-5 pass@1 | claude claude-opus-5-5 pass@1 | codex gpt-6.2-sol pass@1 |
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
| [knl_triton_softmax](tasks/knl_triton_softmax/TASK.md) | kernel | One fused Triton kernel for any width, stride and output view (GPU task, checked on the CPU interpreter) | Adds zero-valued logits in padded lanes | GPU or Linux only | not run | not run | not run |
| [mlo_grad_accum](tasks/mlo_grad_accum/TASK.md) | mlops | Uneven micro-batches, regularisation, clipping and empty batches must equal one large batch | Each micro-batch contributes its own mean loss and the step averages the micro-batch means | 12/12 | 2/2 | 3/3 | not run |
| [mlo_loss_scaling](tasks/mlo_loss_scaling/TASK.md) | mlops | Overflow detection, unscale order, skipped steps and checkpointing of the scaler state | The gradient norm is taken and clipped on the scaled gradients, before they are divided by the scale | 9/9 | 2/2 | 3/3 | not run |
| [mlo_lr_schedule](tasks/mlo_lr_schedule/TASK.md) | mlops | Closed-form cosine cycles to the last bit, with restartable state and several parameter groups | The half angle is written pi/2 - pi*j/(2L) instead of pi*(L-j)/(2L) | 14/14 | 2/2 | 3/3 | not run |
| [mlo_resume](tasks/mlo_resume/TASK.md) | mlops | A resumed run must match the uninterrupted one bit for bit, for any worker count, without touching global state | the noise seed of a sample also includes the id of the worker that would have loaded its batch | 14/14 | 2/2 | 3/3 | not run |
| [rag_bm25](tasks/rag_bm25/TASK.md) | retrieval | Incremental statistics that match Decimal truth after any add or remove, with sparse search speed | Leaves the total token count unchanged after removal | 8/8 | 2/2 | 3/3 | not run |
| [rag_eval_harness](tasks/rag_eval_harness/TASK.md) | retrieval | Separates retrieval from generation with nested evidence, abstentions and a paired test | Counts nested evidence more than once | 13/13 | 1/1 | 3/3 | not run |
| [rag_rank_metrics](tasks/rag_rank_metrics/TASK.md) | retrieval | nDCG ideal over unseen documents, competition ranks and fusion order decided by exact rationals | Sorts fused scores after rounding contributions to float | 12/12 | 1/1 | 3/3 | not run |
<!-- end:tasks -->

## Quick start

```bash
git clone https://github.com/aloo7/mle-gauntlet && cd mle-gauntlet
pip install -e ".[dev]"
python -m gauntlet validate                 # prove every grader against its mutants
python -m gauntlet grade knl_logsumexp tasks/knl_logsumexp/reference.py
python -m gauntlet audit --root review/flawed  # find the planted flaws in five broken tasks
python -m gauntlet automutate knl_logsumexp # one-token mutations of the reference
pytest                                      # meta-tests, cheats, property tests
```

Measuring an agent (needs the Claude Code or Codex command line tool, signed in):

```bash
python -m gauntlet agent-eval knl_logsumexp --agent claude --model claude-opus-5-5 -k 3 --cap 10
python scripts/difficulty.py                # rebuild results/DIFFICULTY.md from results/agent_runs
```

Every number in this repository is written by a script into `results/` and copied into the documents by
`scripts/render_docs.py`; CI fails when they disagree.

## Where to look

| file | what it is |
|---|---|
| [AUTHORING.md](AUTHORING.md) | how a task is designed and what it must prove before it is accepted |
| [review/REVIEWS.md](review/REVIEWS.md) | professional reviews of five deliberately flawed tasks |
| [CASE_STUDIES.md](CASE_STUDIES.md) | bugs the harness caught in this repository's own work |
| [HOW_I_WORK.md](HOW_I_WORK.md) | how coding agents were used, and what stopped them from being trusted |
| `tasks/*/STUDY.md` | the concept, why the naive version fails, what each check proves |
| [EVIDENCE_REPORT.md](EVIDENCE_REPORT.md) | the whole project on one page, with the command behind each number |

## About the author

Ayush Tiwary, founder of KRISEVA AI (defence procurement software). B.Tech in Computer Science from VIT, PG
Diploma in AI-ML and Agentic AI Engineering at IIT Gandhinagar.
[GitHub](https://github.com/aloo7), [LinkedIn](https://www.linkedin.com/in/ayushtiwary7/),
[kriseva.in](https://kriseva.in).

MIT licence.
