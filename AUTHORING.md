# Task standard

A task in this repository is a measuring instrument. It is finished when it measures one thing, gives the same answer twice, accepts every correct solution and rejects every wrong one it claims to reject. This page is the contract. `tests/test_meta.py` and `python -m gauntlet audit` enforce the parts a machine can check.

## The five properties

1. **Objective.** The spec states a function signature, numbered requirements, and a number for every tolerance, budget and speed floor. Two experts who read it agree on whether a given output is correct. Every requirement has at least one check, every check cites a requirement, and no check enforces anything the spec does not say. The only unstated limit is a 60 second hang guard per check.
2. **Discriminative.** The starter fails. At least four mutants, each a bug that engineers really ship, all fail. Most of them pass the check marked `obvious`, because a bug that fails the obvious test proves nothing about the grader. Every check kills something: a check that fails no mutant and not the starter is removed.
3. **Reproducible.** Randomness comes only from `gauntlet.rng`. Verdicts are the same in five fresh processes and for ten seed offsets. Statistical checks state their false alarm rate and power in a comment. Timing floors leave the reference at least three times of headroom, and memory budgets are measured with `tracemalloc`.
4. **Fair.** Ground truth does not come from the reference: exact rational or decimal arithmetic, PyTorch's own kernels, brute force, a closed form, or a hand computation written out in a comment. At least one alternate, a correct solution that uses a different algorithm, must pass. If a correct alternate fails, the grader is wrong, not the alternate.
5. **Explained.** Each mutant says what the bug is and why someone ships it. `STUDY.md` explains the concept, why the naive version fails, and what each check proves.

## Files

| file | purpose |
|---|---|
| `task.toml` | id, title, camp, difficulty, expert minutes, exported names |
| `TASK.md` | the only text the solver sees, next to `starter.py` |
| `starter.py` | a realistic broken implementation, never an empty stub |
| `reference.py` | a correct solution, with comments on the decisions that are easy to get wrong |
| `alternates/*.py` | correct solutions by another algorithm |
| `grader.py` | a `CHECKS` list of small named checks with independent ground truth |
| `mutants/*.py` | plausible wrong solutions, `# MUTANT:` and `# WHY:` on the first two lines |
| `STUDY.md` | plain-language notes and interview questions |

## What the harness protects against

* A solution that returns objects whose comparison always succeeds: helpers check exact types first.
* A solution that patches NumPy, PyTorch, builtins, the helpers or the grader's own functions: the guard compares identities and code objects after every check. A patch fails every check that is left.
* A solution that calls `os._exit` or crashes the interpreter: results are written only at the end, so there is no result, and no result is a failure.
* A solution that loops forever or catches `Exception` broadly: each check runs under an alarm that raises a `BaseException`.

It does not protect against native code that rewrites process memory. Solutions are untrusted Python, not hostile binaries.

## Merge checklist

- [ ] `python -m gauntlet validate <id>` prints OK
- [ ] `python -m gauntlet audit <id>` prints clean, and every warning has been read
- [ ] `python -m gauntlet automutate <id>`: every survivor is either killed by a new check or explained as equivalent in `results/automutate_triage.json`
- [ ] Property tests pass (`pytest tests/properties/test_<id>.py`)
- [ ] A person who has not seen the reference read `TASK.md` and found no ambiguity
- [ ] At least one solution was written from the spec alone and graded
- [ ] Agent attempts are recorded, including when every attempt passes
- [ ] No em or en dashes, no real data, no network, no extra dependencies
