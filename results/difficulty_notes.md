## What these numbers say

The suite set out to be hard for frontier agents. Measured on Claude Opus 5.5 at high effort it is not: see the first table. The label "calibration: easy" is applied by the script to every task where all attempts passed, and no task was dropped, reworded or tightened after its result was known in order to change that label. Grader fixes made after the first measurements closed holes, so every stored solution was graded again with the final graders (`python -m gauntlet agent-eval --regrade`).

With two or three attempts a task, a perfect score still leaves a wide interval, and the tables print it. Read the suite total, not one row.

## Why the agent passes

`python scripts/transcript_stats.py` counts what the agent did and writes `results/transcript_stats.json`.

* **It builds its own grader first.** Almost every attempt runs a self-check before finishing: a brute-force version, exact fractions, random comparisons or assertions. These tasks punish people who trust a demo. The agent does not trust the demo.
* **A fair specification removes the trap.** A grader is fair only if each thing it tests is written in `TASK.md`. Once a rule such as "evict after attention" or "ties go to the lower index" is written, a careful reader implements it. The bugs planted in `mutants/` are the ones people make when the rule is in nobody's head. Writing the rule down, which fairness demands, gives most of the difficulty away.
* **The scope is one file.** Most attempts need only a few tool calls. Nothing has to be discovered, remembered over hours or traded off against another requirement.
* **Numerical precision is the most expensive part, not the hardest.** The longest attempts are in the kernel camp (memory and throughput limits), where the agent has to measure and rewrite. It still converges.

## Failed checks

One attempt was first recorded as a failure: `knl_ce_memory`, third attempt, `memory_budget`. The cause was a time limit in the grader that the specification never stated. The grader was corrected, every saved solution was graded again, and the attempt passes ([CASE_STUDIES.md](../CASE_STUDIES.md), story 6).

The "checks failed" column is empty when no attempt failed. It is not hidden and it is not evidence that the checks are idle: each check fails at least one planted bug or the starter (`MUTATION_REPORT.md`).

## What would make a task hard for this agent

This is a judgement drawn from the transcripts, not a measurement.

1. **Discovery instead of specification.** Give the agent a system that misbehaves and the symptoms only. The rule has to be found in data or logs. The grader stays fair because the truth is in the material, and the trap is no longer spelled out.
2. **Long horizon.** Several interacting files with state, where a local fix breaks a global property.
3. **Verifiers that are costly to rebuild.** The agent's main tool is a brute-force check on small inputs. Properties that appear only at scale, under concurrency or on specific hardware take that tool away.

## What was excluded

Attempts that failed for infrastructure reasons (exhausted credits, service errors) and attempts made against an earlier version of a task's specification or starter are kept on disk under another name or marked invalid, and are in no table. Codex covers part of the suite with one attempt each because it ran out of credits, so its rows are not comparable with the others.
