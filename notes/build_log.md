# Build log

Dated, in order, written while it happened. CASE_STUDIES.md only uses entries from this file.

## 2026-11-29
* Seed search: no `mle-taskbench` on disk. Building from scratch.
* Agent-eval preflight: `claude -p` returned "OAuth session expired". Same failure with and without the sandbox and with the inherited environment, so the CLI login is the cause. Flagged to the author, build continues.
* Harness, first run on knl_logsumexp: the table said "8/8 mutants killed" while the reference also failed. Cause: torch replaces `torch.manual_seed` with a wrapper on its first call, the tamper guard saw that as a patch, and every solution (mutants included) was failed as TAMPER. The 8/8 was meaningless. Fix: warm torch up before the snapshot, and stop counting `tamper` as a kill. A kill now needs a check that failed on behaviour.
* knl_logsumexp ground truth bug, caught by the alternate solution (`sorted_scan`), not by any mutant: the 60-digit Decimal helper formed `s = 1 + exp(-700)` and then `t = s - 1`, which at 60 digits is 0. The grader expected exactly 0.0 where the answer is -2.19e-304. A correct solution failed. Fix: sum the tail without the dominant term, the same idea the task teaches.
* Harness name collision: `gauntlet.expect` was both a module and a function re-exported by the package, so the tamper guard was inspecting the function. mypy --strict reported it as an argument type error. Renamed the module to `assertions`.
* Agent-eval contamination: the first trial attempt (Codex, knl_logsumexp) passed, and its transcript showed it had read personal skills from the home directory and imported NumPy from a user site-packages, because agents run commands through a login shell. The result was discarded. Fix: the sandbox denies personal instructions, skills and shell profiles, ZDOTDIR points to a clean profile, and every attempt now records home paths named in the transcript.
