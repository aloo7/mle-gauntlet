# Builder guide (read fully before writing a task)

**Assignment change (2026-11-29).** Batches E and F are being built by Codex agents. If you were started as `build:E` or `build:F` by the Claude workflow, create and edit nothing: return at once with every task marked BLOCKED and the note "taken by Codex". Batches A to D are unchanged.

Exemplar to copy in style and depth: `tasks/knl_logsumexp/` (every file) and `tests/properties/test_knl_logsumexp.py`.
Harness helpers: `src/gauntlet/assertions.py`, `src/gauntlet/checks.py`. Contract: `notes/PLAN.md`, `tests/test_meta.py`.

## You write only
`tasks/<your ids>/**`, `tests/properties/test_<your id>.py`, and `notes/log_<your batch>.md`. Touch nothing else. Do not run git.
If the harness has a bug, do not edit it: describe it in your log and final report.

## Order of work for each task
1. TASK.md first: exact signatures, numbered requirements (`* **R1 (word).** ...`), every tolerance, every edge case, error types.
   The second line block must contain exactly `Camp: <camp>. Difficulty: <difficulty>. Estimated expert time: <n> minutes.` matching task.toml.
   Tell the solver to write `solution.py`. A requirement the grader enforces and the spec does not state is a defect.
2. grader.py with independent ground truth (Decimal or Fraction, torch kernels, brute force enumeration, closed form, hand values with the arithmetic in a comment). It must never import or read the reference. Randomness only via `gauntlet.rng(seed)` (torch: build tensors from it with torch.from_numpy).
3. reference.py. 4. alternates/*.py: at least one correct solution using a genuinely different algorithm. 5. starter.py: realistic and broken in several ways, loads fine.
6. mutants/*.py: 5 to 9, each a full runnable file, line 1 `# MUTANT: ...`, line 2 `# WHY: ...`. Most should pass the check marked `obvious=True` and die only on a careful check.
7. STUDY.md with the exemplar's sections (concept, why naive fails, what each check proves naming EVERY check, five interview questions with crisp answers). Plain English.
8. tests/properties/test_<id>.py: at least 3 Hypothesis `@given` properties (set numeric = true for everything except knl_triton_softmax).

## Hard rules
* Frontier-hard but fair: difficulty comes from several precise, interacting requirements, numerics, memory or speed bounds, and edge cases that the spec states. Never from vagueness. Aim for 8 to 14 checks.
* No dead checks: each must fail at least one mutant or the starter.
* Return values are validated with is_array, is_tensor, is_number, exact_equal, close before use, so an always-equal object or None fails.
* All checks for one solution finish in under about 2 seconds in total. Timing floors need at least 3x headroom for the reference.
* Statistical checks state alpha and power in a comment and use a threshold that cannot flake: reference must pass for GAUNTLET_SEED_OFFSET 0 to 19.
* Must pass on Linux x86 and macOS arm64, Python 3.11 and 3.12, NumPy 1.26 and 2.x, CPU torch. No tolerance so tight that BLAS differences break it. No network, no files outside tmp, no extra dependencies.
* No em dash or en dash characters anywhere. No real tender, bidder or company data. Do not copy code from any other repository on this machine.
* Keep code readable: a senior reviewer at an AI lab will read it. Comment the non-obvious decision, not the obvious line.

## Before you report done, for each task (from /Users/aloo/work/mle-gauntlet)
```
.venv/bin/ruff format tasks/<id> tests/properties/test_<id>.py && .venv/bin/ruff check tasks/<id> tests/properties/test_<id>.py
.venv/bin/python -m gauntlet validate <id>
for i in $(seq 1 19); do GAUNTLET_SEED_OFFSET=$i .venv/bin/python -m gauntlet grade <id> tasks/<id>/reference.py | tail -1; done   # all PASS
.venv/bin/pytest -q tests/properties/test_<id>.py
.venv/bin/pytest -q tests/test_meta.py tests/test_cheats.py -k <id>
```
Memory on this Mac is limited: run one command at a time, never in parallel, never in the background.
Then attack your own grader: write at least 3 new plausible wrong solutions in a temp directory (not copies of your mutants), grade them, and if any passes, add a check and keep it as a mutant.

## Log (notes/log_<batch>.md)
Write down, as it happens, every real case where the harness, an alternate, a mutant or a seed sweep caught an error in YOUR OWN work (wrong ground truth, surviving mutant, flaky check, spec gap). State what was wrong, what caught it, and the fix. These become case studies, so they must be true. Do not invent any.
