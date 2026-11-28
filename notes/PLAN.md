# Plan

Seed check: no folder or tarball named `mle-taskbench` was found (searched `~/Downloads`, `~/Desktop`, `~/Documents`, `~/work`, `~/archive` and the working tree). Everything here is built from scratch on the same architecture.

## Phase order
1. Core harness: `src/gauntlet`, the CLI, the worker, assertion helpers, the tamper guard, meta-tests, CI.
2. Tasks, in parallel batches (3 to 5 tasks per subagent, each batch validated before it reports).
3. Auto-mutation sweep over every reference, graders hardened on the survivors.
4. `audit` plus five deliberately flawed tasks in `review/`.
5. `agent-eval`, k = 3, with a spend cap and leakage control.
6. Docs rendered from `results/*.json`.
7. Fresh reviewer, fix, second fresh reviewer.
8. Publish (only after approval), CI green on GitHub, `EVIDENCE_REPORT.md`.

## File layout
```
src/gauntlet/            package: spec, checks, guard, worker, runner, report, audit, automutate, agent_eval, cli
tasks/<id>/              task.toml TASK.md starter.py reference.py grader.py STUDY.md mutants/*.py alternates/*.py
review/<id>/             five flawed tasks, same layout, plus flaw.toml (the answer key for `audit`)
tests/                   meta-tests, cheat tests, harness tests
tests/properties/        Hypothesis suites, one file per numeric task
scripts/                 every number in the docs comes from one of these
results/                 json outputs, agent transcripts
notes/                   PLAN.md, build_log.md
```

## Task contract
* `task.toml`: id, title, camp, topic, difficulty, expert_minutes, requires_gpu, numeric, exports.
* `TASK.md`: numbered requirements `R1`, `R2`, and so on. Every tolerance the grader uses is in the text.
* `grader.py`: `CHECKS`, built with `checker()`. Every check names the requirement it enforces (`req="R3"`).
  One check is `obvious=True`: the test most people would write first. Mutants should pass it.
* Grader randomness goes through `gauntlet.rng(seed)` so `audit` can sweep seeds. The grader never imports the reference.
* `mutants/`: at least 4. Line 1: `# MUTANT: <bug>`. Line 2: `# WHY: <why an engineer ships it>`.
  A mutant must load, must pass at least one check, and must fail at least one.
* `alternates/`: at least 1 correct solution written a different way. It must pass, which catches over-tight graders.
* No dead checks: every check must fail at least one mutant or the starter.

## Camps and tasks
The seven camps are `inference`, `evaluation`, `data`, `retrieval`, `mlops`, `compression`, `kernel`.

| id | camp | topic |
|---|---|---|
| knl_logsumexp | kernel | stable logsumexp and log_softmax with relative accuracy near zero |
| knl_online_softmax | kernel | FlashAttention-style tiled attention, O(tile) memory |
| knl_fp8_cast | kernel | float32 to FP8 E4M3 and bfloat16 casts, bit exact |
| knl_ce_memory | kernel | memory-bounded cross entropy with gradients |
| knl_topk_throughput | kernel | blocked top-k inner product search with a speedup floor |
| knl_triton_softmax | kernel | GPU-gated Triton fused softmax |
| mlo_loss_scaling | mlops | dynamic loss scaling with skip-step |
| mlo_grad_accum | mlops | exact gradient accumulation, uneven micro-batches |
| mlo_resume | mlops | bit-for-bit deterministic, resumable training |
| mlo_lr_schedule | mlops | warmup plus cosine against a closed form |
| inf_kv_cache | inference | prefill plus chunked decode with rotary offsets and left padding |
| inf_paged_kv | inference | block table, refcounts, copy on write |
| inf_spec_decode | inference | exact speculative sampling |
| inf_sampling | inference | temperature, top-k, top-p, min-p |
| cmp_int8 | compression | per-channel symmetric int8 linear |
| cmp_gptq | compression | GPTQ-lite with error feedback |
| cmp_lora | compression | LoRA merge and unmerge as exact inverses |
| evl_pass_at_k | evaluation | unbiased pass@k, paired bootstrap |
| evl_calibration | evaluation | ECE and temperature scaling |
| evl_judge_agreement | evaluation | kappa and the position-bias swap test |
| rag_rank_metrics | retrieval | recall, MRR, nDCG, RRF |
| rag_bm25 | retrieval | BM25 from the formula, with incremental updates |
| rag_eval_harness | retrieval | retrieval measured separately from generation |
| dat_minhash | data | MinHash LSH near-duplicate detection |
| dat_leakage | data | exact, near-duplicate, group and target leakage |
| dat_inr_converge | data | Indian currency parsing and three-path convergence |

## Agent-eval rules
* Spend cap 60 USD at list price, per-attempt cap 2 USD. Stop and ask before exceeding either.
* Agent runs outside the repo, in a directory holding only `TASK.md` and `starter.py`, with user config off,
  no web tools, and an OS sandbox that denies reads of the repo and of the author's other session logs.
* Numbers are published as measured, easy tasks included.
