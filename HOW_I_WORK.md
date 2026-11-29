# How I work

This repository was built with coding agents, heavily, and I want that to be plain. I wrote the brief: what to build, the rules a grader must obey, the review format and the acceptance gates. Agents wrote most of the code and text, including the per-task specifications in `notes/SPECS.md`. What I own is the brief, the gates, and what gets published under my name. The brief itself is not in this repository; `notes/PLAN.md` is the plan an agent wrote from it, and the build log and reviews record what the agents found and fixed rather than my decisions. The method is agent-first and verifier-first.

## Who did what

| part | done by |
|---|---|
| Harness (`src/gauntlet`), first task, review tasks, `AUTHORING.md` | Claude Opus 5.5 in Claude Code, working from my written brief |
| `notes/SPECS.md`, one paragraph per task | Claude Opus 5.5 from the brief |
| Task batches A to D | Claude Sonnet 5.5 subagents in Claude Code, one per batch, from `notes/SPECS.md` |
| Task batches E and F | Codex with gpt-6.2-sol, from the same specification |
| Agent measurements | Claude Code and Codex in an isolated sandbox, see `results/DIFFICULTY.md` |
| Final review | reviewer agents that had not seen the build, see `notes/FRESH_REVIEW.md` |

The batch of each task is in `notes/SPECS.md`. After the builders finished, Claude Opus 5.5 read every grader against its spec, ran the automatic mutants and repaired what they found. Codex wrote some tasks that Codex was later measured on, and Claude models wrote the rest and Claude was measured on them, so neither agent is independent of the suite. The measured runs cannot read the repository, earlier sessions or saved memories. Codex ran out of credits partway through, so its numbers cover only part of the suite with one attempt each. `results/DIFFICULTY.md` shows the coverage of each agent and does not fill the gap.

The build also overspent. Running builder, reviewer and fixer agents side by side used far more of a weekly usage limit than the job deserved. The measurement phase ran under a hard cost cap in the harness (`agent-eval --cap`), and verification moved from agents to scripts. That is the order I would start with next time.

## The rules I hold agents to

1. **The verifier comes first.** The harness, the meta-tests and the contract in `notes/PLAN.md` existed before the second task did. An agent's report is not evidence. The output of the gate is.
2. **Ground truth comes from somewhere else.** A grader never imports the reference. It uses exact arithmetic, brute force, closed forms, hand values or another library's kernel.
3. **Plant the bug before trusting the test.** A check that has never failed has proved nothing. Every check must fail at least one mutant or the starter, and every mutant must pass at least one check, so it is a real near miss.
4. **Let a correct stranger in.** Every task carries a correct solution written a different way. This is the only defence against a grader that rewards copying the author.
5. **Ask a machine for the bugs nobody thought of.** `python -m gauntlet automutate` edits the reference one token at a time. Each survivor is either a hole in the grader, redundant code, or an equivalent program, and someone has to say which.
6. **Change the seed.** A grader that passes on one seed has been tested once. The audit moves every seed and runs everything five times.
7. **Assume the solver cheats.** A static screen refuses solutions that reach for the interpreter, the rest run in a disposable process with a tamper guard, an audit hook and a private result channel, and `tests/test_cheats.py` attacks the suite with forged results, objects that compare equal to everything, monkeypatched libraries and patched graders, with the screen on and off. One known route, a frame walk to the worker's locals, is stopped only by the screen and is kept as a strict expected failure. Three fresh reviewers in a row still forged a pass, each after the fixes for the one before (case study 7), so I do not call it a security boundary.
8. **Write failures down as they happen.** `notes/build_log.md` is dated and records mistakes as they were found, written up by the agents that made or found them. `CASE_STUDIES.md` is drawn from it, and names its one exception, a gap found after the build.
9. **No number without a command.** Numbers in the documents come from `results/*.json`, written by a script in this repository.

## What agents were good and bad at here

They were fast at writing a first reference, a spec and plausible mutants. They were unreliable at noticing that their own ground truth was wrong, that a check could not fail, or that a spec left a rule unsaid. The harness exists because of that gap, and the build log shows it catching exactly those errors, including errors made by the agent that wrote the harness.
