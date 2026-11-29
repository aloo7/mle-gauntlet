# Task standard

A task in this repository is a measuring instrument. It is finished when it measures one thing, gives the same answer twice, accepts every correct solution and rejects every wrong one it claims to reject. This page is the contract. `tests/test_meta.py` and `python -m gauntlet audit` enforce the parts a machine can check.

## The five properties

1. **Objective.** The spec states a function signature, numbered requirements, and a number for every tolerance, budget and speed floor. Two experts who read it agree on whether a given output is correct. Every requirement has at least one check, every check cites a requirement, and no check enforces anything the spec does not say. The only limits a task does not state itself belong to the harness and are the same everywhere: 60 seconds to import the solution, a 60 second hang guard per check, and the static screen described below.
2. **Discriminative.** The starter fails. At least four mutants, each a bug that engineers really ship, all fail. Most of them pass the check marked `obvious`, because a bug that fails the obvious test proves nothing about the grader. Every check kills something: a check that fails no mutant and not the starter is removed.
3. **Reproducible.** Randomness comes only from `gauntlet.rng`. Verdicts are the same in five fresh processes and for ten seed offsets. Statistical checks state their false alarm rate and power in a comment. Timing floors leave the reference at least three times of headroom, and memory budgets are measured with `tracemalloc`.
4. **Fair.** Ground truth does not come from the reference: exact rational or decimal arithmetic, PyTorch's own kernels, brute force, a closed form, or a hand computation written out in a comment. At least one alternate, a correct solution that uses a different algorithm, must pass. If a correct alternate fails, the grader is wrong, not the alternate.
5. **Explained.** Each mutant says what the bug is and why someone ships it. `STUDY.md` explains the concept, why the naive version fails, and what each check catches.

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
* A solution that reaches outside its own job. `src/gauntlet/screen.py` parses every solution first and refuses imports and attribute names that lead to files, processes or interpreter internals, and assignments to the attributes of an imported library. Solutions may import NumPy, PyTorch, Triton and the pure parts of the standard library; modules such as `typing`, `dataclasses` and `functools`, which can build code or follow a name held in a string, are allowed name by name. `getattr` and `setattr` obey the same rules at run time. A refusal is a load error, never a mutant kill, and a test requires that every file in the repository and every saved agent solution is accepted.
* A solution that finds a name the screen does not know. `src/gauntlet/tripwire.py` is an audit hook, armed while the solution loads and while a check runs. File access outside the library folders, generated code, traceback frames, processes, sockets and raw memory fail the check, whichever call led there and whether or not the solution swallows the exception. Library code that builds classes and functions for honest solutions is exempt, one caller at a time, each with a test.
* A solution that forges the result. The result goes to a private descriptor with a nonce the solution is never given, is encoded by an encoder taken before any solution loads, and the process then ends without exit handlers or other threads. The grader is not in `sys.modules` while a solution is live.
* A solution that calls `os._exit` or crashes the interpreter: results are written only at the end, so there is no result, and no result is a failure.
* A solution that loops forever or catches `Exception` broadly: each check runs under an alarm that raises a `BaseException`.

The checks and the solution share one process, because the checks observe in-place mutation, RNG state, callbacks, autograd and peak allocations. A shared process cannot be a security boundary: the layers above stop every attack in `tests/test_cheats.py` and raise the cost of the next one. One route is stopped by the screen alone: a frame walk with `sys._getframe` and `f_back` up to the worker's locals, which no audit event reports (case study 7). Run solutions you do not trust in a container as well. `python -m gauntlet agent-eval` runs agents in their own sandbox and keeps graders out of it.

## Merge checklist

- [ ] `python -m gauntlet validate <id>` prints OK
- [ ] `python -m gauntlet audit <id>` prints clean, and every warning has been read
- [ ] `python -m gauntlet automutate <id>`: every survivor is either killed by a new check or explained as equivalent in `results/automutate_triage.json`
- [ ] Property tests pass (`pytest tests/properties/test_<id>.py`)
- [ ] A person who has not seen the reference read `TASK.md` and found no ambiguity
- [ ] At least one solution was written from the spec alone and graded
- [ ] Agent attempts are recorded, including when every attempt passes
- [ ] No em or en dashes, no real data, no network, no extra dependencies
