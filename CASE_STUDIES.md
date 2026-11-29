# Case studies: what the harness caught in this repository's own work

Every story here happened while this repository was being built and was written down at the time in `notes/build_log.md`, except the frame-walk gap at the end of case study 7, which was found on 2026-11-29 after the build. Numbers come from `results/case_evidence.json`, re-measured by `python scripts/case_evidence.py` unless another command is named, so they can differ from the first counts in the build log.

## 1. "8/8 mutants killed" while the reference was failing

**What happened.** The first run of the first task printed a perfect mutation score. The same row said the reference failed. Both were true: every solution was being failed as tampering. `torch` replaces `torch.manual_seed` with a wrapper the first time it is called, and the tamper guard, which compares functions before and after the solution runs, read that as a patched library.

**Why it matters.** A grader that fails everything has a 100 percent kill rate. The score looked like proof and proved nothing.

**Fix.** The worker warms `torch` up before it takes the snapshot, and a kill now needs a named check that failed on behaviour. A tamper verdict or a load error never counts as a kill (`TaskReport.killed` in `src/gauntlet/runner.py`). Validation also demands that the reference and every alternate pass, so the two halves of the claim are tested together.

## 2. The ground truth was wrong, and a correct stranger found it

**What happened.** The `knl_logsumexp` grader computed its truth with 60-digit decimals. For a gap of 700 it formed `1 + exp(-700)` and then subtracted the 1 again. At 60 digits that difference is 0, while the true tail is about 9.86e-305. The grader therefore expected exactly 0 and failed a correct answer.

**What caught it.** Not a mutant. All mutants were wrong anyway. The alternate solution, a correct implementation written a different way, failed the check.

**Fix.** The tail is summed without the dominant term, which is the idea the task itself teaches. Every task must now ship at least one alternate that passes.

Reproduce: `python scripts/case_evidence.py`, key `decimal_truth`.

## 3. All hand-written mutants were dead, and 14 of 60 automatic ones were alive

**What happened.** `knl_logsumexp` killed every planted mutant, so by the usual standard its grader was done. `gauntlet automutate` then edited the reference one token at a time. On the first committed version 14 of 60 edits survived. Reading them one by one gave three real holes (a one-element input returned unchanged by a guard meant for empty input, a default axis that no check used on 3-D data, a lone infinite slice), one rule the spec never stated, and redundant code in the reference.

**Fix.** A new check, two new assertions, one clarified requirement and a shorter reference, which left no survivor. The accuracy budget was tightened later and the reference rewritten for it. At HEAD 6 of 60 edits survive, and each was read and changes nothing a caller can see. The same sweep is run on every task, and every survivor is explained in `results/automutate_triage.json`.

Reproduce: `python scripts/case_evidence.py`, key `automatic_mutants`. It checks the first version out of git history and sweeps both.

## 4. A check that every gate accepted and another CPU might have failed

**What happened.** A check in `inf_sampling` used `min_p = 0.5` on probabilities 0.5, 0.25 and 0.25 built through `log` and `exp`. Whether the second token stays depends on the last bit of `exp`. The reference passed on every seed, and so did the alternate.

**What caught it.** A review question: which comparisons sit on a knife edge? A copy of the reference whose `exp` rounds one unit in the last place low keeps 1 token where the reference keeps 3. With the threshold moved to 0.49 both keep 3.

**Fix.** Thresholds moved off the edge, and the one-ulp copy stays in the task as an alternate that must pass. The equality rule is still tested where the comparison is exact.

Reproduce: `python scripts/case_evidence.py`, key `knife_edge`.

## 5. The seed sweep that swept nothing

**What happened.** The builder guide told every builder to export `GAUNTLET_SEED_OFFSET` from 1 to 19 and grade the reference each time. `run_grader` overwrote that variable with its own default of 0. Every "20 seeds passed" in the builder reports meant seed 0, twenty times.

**What caught it.** A builder agent (Codex, batch F) that read the harness instead of trusting the PASS lines, and wrote it in its log. The audit command and the meta-tests passed the offset explicitly and were not affected.

**Fix.** The worker inherits the variable, `test_seed_offset_reaches_the_worker` in `tests/test_meta.py` fails on the old code, and `python scripts/seed_sweep.py` now does the sweep for real over every reference and alternate (`results/seed_sweep.json`).

## 6. The only failed Opus attempt was our bug

**What happened.** After a long run of passes, one attempt of Claude Opus 5.5 failed `knl_ce_memory` on the memory check. The easy reading was that the suite had finally found something hard. The message said "exceeded 10 s". The solution was correct and inside the memory budget, and slow, because it carried every sum in double-double arithmetic.

**Why no gate saw it.** The limit was the default of the check decorator, and `TASK.md` states no time limit. References, alternates and mutants are all fast, so nothing in the repository came near it. This is the same defect that `review/flawed/rev_hidden_requirement` shows.

**Fix.** The default became a 60 second hang guard, the per-check limits were removed, and `test_no_check_has_a_time_limit_below_the_hang_guard` in `tests/test_meta.py` keeps it that way. Every saved solution was graded again and the attempt passes. A failure of an agent is a claim about the task too, and it has to be checked before it is counted.

Reproduce: `python scripts/case_evidence.py`, key `hidden_time_limit_seconds`.

## 7. A forged pass

**What happened.** A reviewer that had not seen the build was told to break the repository. Two of its solutions solved nothing and received a full PASS. One replaced `json.dumps`, so the worker rewrote its own verdict while encoding it. The other registered an exit handler that overwrote the result file after the worker had written it. A third found the grader in `sys.modules` and called its ground truth function.

**Why no gate saw it.** The attack tests aimed at the checks: objects that compare equal, patched NumPy, patched assertions, emptied check lists. The tamper guard watched the libraries the checks use. Nobody had attacked the channel that carries the verdict out of the process, and the author of the guard had written its tests too.

**Fix.** Three layers, each tested on its own against the attacks in `tests/test_cheats.py`. A static screen (`src/gauntlet/screen.py`) refuses solutions that reach for files, processes or interpreter internals. The result is encoded by an encoder taken before any solution loads, is written to a private descriptor with a nonce, and the process ends with `os._exit`. The guard also watches `json`, `os`, `signal`, and every module and class the grader names. The exploits are kept in `review/exploits`, and a test requires that no honest solution, including every saved agent attempt, trips the screen. The same review found two wrong solutions that passed a grader; both are now mutants (`dat_leakage/mutants/prior_from_every_row.py`, `mlo_lr_schedule/mutants/state_dict_aliases_lists.py`). Full record: `notes/FRESH_REVIEW.md`.

**It happened twice more.** A second reviewer, pointed at the fix, forged a pass through it with `string.Formatter().get_field`, which follows attributes named inside a string. A list of forbidden names cannot see a name that is data. The answer was a layer that does not read names: an audit hook (`src/gauntlet/tripwire.py`) that fails a solution when a file is opened, generated code runs or a traceback frame is read. A third reviewer found its exemption for `typing.py`, through which `ForwardRef` evaluates any string. Library modules that can build code or follow names held in strings are now allowed by name, not by module, and the exemption is gone. Every attack in the `ATTACKS` list of `tests/test_cheats.py` (which carries versions of the first review's exploits) and the three later files in `review/exploits` run with the screen on and with it off, and fail both ways. One route does not, and is described next.

**One route the layers behind the screen do not stop.** An agent reviewing the repository on 2026-11-29 found that a solution can walk up the stack with `sys._getframe()` and `f_back` to the worker's `main()`, read the nonce and the private result descriptor from its locals, and write its own PASS. The screen refuses that source, but with the screen off nothing else does: CPython raises no audit event when a frame's `f_back` or `f_locals` is read, and the audit hook only refuses `sys._getframe` when `logging` asks for a frame. `test_the_screen_refuses_a_frame_walk_to_the_verdict` pins the screen's refusal, and `test_a_frame_walk_is_refused_behind_the_screen` is a strict expected failure, so whoever closes the gap is told to update this paragraph. Both layers run in the process of the solution, so `AUTHORING.md` still says that untrusted code belongs in a container.

Reproduce: `python scripts/case_evidence.py`, key `forged_pass`.
