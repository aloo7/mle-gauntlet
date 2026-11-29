## What these numbers say

The suite set out to be hard for frontier agents. Measured on two Claude models at high effort it is not: Opus 5.5 passed every attempt, and Haiku 5.5, a far smaller model, failed on one task only. See the tables. The label "calibration: easy" is applied by the script to every task where all attempts passed. One task was tightened because of a result: Opus passed the first version of `knl_logsumexp` in one attempt during a pilot, so it was made harder before the measured runs (`notes/build_log.md`, "knl_logsumexp made harder after the pilot"), and the attempts on the earlier version are kept but not counted (see "Attempts kept but not counted" above). Apart from that one, no task was dropped, tightened or reworded because of its result. The two other tasks that changed after an attempt (`knl_ce_memory` and `mlo_lr_schedule`, listed above) changed to remove a hidden time limit and to close a grader hole a reviewer found (`notes/build_log.md`). Grader fixes made after the first measurements closed holes, so every stored solution was graded again with the final graders (`python -m gauntlet agent-eval --regrade`).

With one to three attempts a task, a perfect score still leaves a wide interval, and the tables print it. Read the suite total, not one row.

## Why the agent passes

`python scripts/transcript_stats.py` counts what the agent did and writes `results/transcript_stats.json`.

* **It builds its own grader first.** Almost every attempt runs a self-check before finishing: a brute-force version, exact fractions, random comparisons or assertions. These tasks punish people who trust a demo. The agent does not trust the demo.
* **A fair specification removes the trap.** A grader is fair only if each thing it tests is written in `TASK.md`. Once a rule such as "evict after attention" or "ties go to the lower index" is written, a careful reader implements it. The bugs planted in `mutants/` are the ones people make when the rule is in nobody's head. Writing the rule down, which fairness demands, gives most of the difficulty away.
* **The scope is one file.** Most attempts need only a few tool calls. Nothing has to be discovered, remembered over hours or traded off against another requirement.
* **Numerical precision is the most expensive part, not the hardest.** The longest attempts are in the kernel camp (memory and throughput limits), where the agent has to measure and rewrite. It still converges.

## Failed checks

Two attempts failed, both Haiku 5.5 on `dat_inr_converge`. Both broke the order that R5 states (negative markers are validated before ranges and choices): inputs such as `-Rs -5 or 6` and `--5 to 6` were reported as ambiguous and are syntax errors. The second also accepted a tuple where R6 requires a plain list. Both solutions were read against `TASK.md`, and the grader is right. This is the one task in the suite whose difficulty is precedence between rules, not a single rule, which fits the last section.

One more attempt, by Opus 5.5, was first recorded as a failure: `knl_ce_memory`, third attempt, `memory_budget`. The cause was a time limit in the grader that the specification never stated. The grader was corrected, every saved solution was graded again, and the attempt passes ([CASE_STUDIES.md](../CASE_STUDIES.md), story 6).

An empty "checks failed" column means that no attempt failed. It is not evidence that the checks are idle: each check fails at least one planted bug or the starter (`MUTATION_REPORT.md`).

## What would make a task hard for this agent

This is a judgement drawn from the transcripts, not a measurement.

1. **Discovery instead of specification.** Give the agent a system that misbehaves and the symptoms only. The rule has to be found in data or logs. The grader stays fair because the truth is in the material, and the trap is no longer spelled out.
2. **Long horizon.** Several interacting files with state, where a local fix breaks a global property.
3. **Verifiers that are costly to rebuild.** The agent's main tool is a brute-force check on small inputs. Properties that appear only at scale, under concurrency or on specific hardware take that tool away.

## What was excluded

Attempts that failed for infrastructure reasons (exhausted credits, service errors) and attempts made against an earlier version of a task's specification or starter are kept on disk under another name or marked invalid, are not counted, and are listed in the table "Attempts kept but not counted" above. Codex covers part of the suite with one attempt each because it ran out of credits, so its rows are not comparable with the others. Haiku 5.5 was stopped after two attempts on most tasks and one on two tasks when the project's usage budget ended: the decision to stop did not look at results, and every attempt that finished is counted. The sentence about imports in the agent prompt was added before the Haiku run, so the Opus and Codex attempts predate it. None of their solutions is refused by the screen.
