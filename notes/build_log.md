# Build log

Dated, in order, written while it happened. CASE_STUDIES.md only uses entries from this file and from the builders' own logs (`notes/log_*.md`).

## 2026-11-29
* Seed search: no `mle-taskbench` on disk. Building from scratch.
* Agent-eval preflight: `claude -p` returned "OAuth session expired". Same failure with and without the sandbox and with the inherited environment, so the CLI login is the cause. Flagged to the author, build continues.
* Harness, first run on knl_logsumexp: the table said "8/8 mutants killed" while the reference also failed. Cause: torch replaces `torch.manual_seed` with a wrapper on its first call, the tamper guard saw that as a patch, and every solution (mutants included) was failed as TAMPER. The 8/8 was meaningless. Fix: warm torch up before the snapshot, and stop counting `tamper` as a kill. A kill now needs a check that failed on behaviour.
* knl_logsumexp ground truth bug, caught by the alternate solution (`sorted_scan`), not by any mutant: the 60-digit Decimal helper formed `s = 1 + exp(-700)` and then `t = s - 1`, which at 60 digits is 0. The grader expected exactly 0.0 where the answer is -2.19e-304. A correct solution failed. Fix: sum the tail without the dominant term, the same idea the task teaches.
* Harness name collision: `gauntlet.expect` was both a module and a function re-exported by the package, so the tamper guard was inspecting the function. mypy --strict reported it as an argument type error. Renamed the module to `assertions`.
* Agent-eval contamination: the first trial attempt (Codex, knl_logsumexp) passed, and its transcript showed it had read personal skills from the home directory and imported NumPy from a user site-packages, because agents run commands through a login shell. The result was discarded. Fix: the sandbox denies personal instructions, skills and shell profiles, ZDOTDIR points to a clean profile, and every attempt now records home paths named in the transcript.
* Automatic mutants on knl_logsumexp, a task whose hand-written mutants were all dead: 9 of 40 one-token edits of the reference survived. Reading them one by one gave three real holes (a one-element input returned unchanged by a guard meant for empty ones, the default axis never tested on 3-D input, a lone +inf slice), one spec gap (0-d input, now excluded), and the rest were redundant code in the reference. After a new check, two new assertions and a shorter reference, 45 of 45 are killed. 8/8 hand-written mutants had looked complete.
* Fairness bug found by review of inf_sampling, not by any gate: `min_p_threshold` used min_p 0.5 on probabilities 0.5 and 0.25 built through log and exp, so keeping the second token depended on the last bit of `exp`. The reference, its alternate and all 20 seeds passed. A copy of the reference whose `exp` rounds one ulp low failed, and another CPU's vectorised `exp` could have failed the same way in CI. Fix: thresholds moved off the edge (0.49 and 0.51), `>=` is still tested where the comparison is exact (min_p 1), and the one-ulp copy is now an alternate that must pass. The same probe is applied to the other tasks.
* Automatic mutants on six more tasks (cmp_int8, inf_kv_cache, inf_sampling, knl_fp8_cast, knl_online_softmax, mlo_lr_schedule), all with every hand-written mutant dead: 42 of 360 one-token edits survived. Read one by one, most are equivalent or remove a guard whose input raises the same error anyway. Six groups were real holes: an int32 bias that is clipped only after the dot product is added, one-element scale or bias arrays that broadcast, a negative token id hidden behind a valid one, `top_p = 1` implemented as `cumsum < 1` (drops tokens below 1e-16) together with a one-token vocabulary, list inputs where arrays are required, and default arguments that no check ever used. Fixed, with two of them kept as planted mutants.
* Spec and grader disagreed in knl_online_softmax, found by reading: the spec promises logits up to 1e4 after scaling, the grader fed about 5e4, and 1e8 in a case named "1e4 logits". The grader now stays inside the stated range.
* The seed sweep in the builder guide did nothing. It exported GAUNTLET_SEED_OFFSET and called `gauntlet grade`, and `run_grader` overwrote the variable with its default of 0, so "20 seeds passed" meant seed 0 twenty times. The Codex builder of batch F noticed while reading the harness. `audit` and the meta-tests passed the offset explicitly and were not affected. Fix: the worker inherits the variable, a regression test covers it, and every task is swept again.

## knl_logsumexp made harder after the pilot
* Claude Opus 5.5 at high effort passed the first version of this task in one attempt, so it was too easy. The new version asks for 0.75 ulp and for real digits under cancellation, with a speed floor that excludes decimal loops.
* The mutant that takes the log of the pair `1 + t` survived twice. My first guess, that it loses tails below 1e-32, was wrong: a pair stores `1 + 1e-80` exactly. Measuring 5,800 gaps showed the real defect, 0.98 ulp at a gap of 36.75, where the Newton step cancels. A grid of 120 gaps around it now kills the mutant.
* The first speed floor (400 times naive) failed the alternate at 425 times on a loaded machine. The floor is now 1000 times; the decimal loop measured 7820 times.

## mlo_grad_accum: a hole found by reading spec against grader
* R6 says every stale `.grad` of the model is dropped. In the grader the optimizer always owned every trainable parameter, so plain `optimizer.zero_grad()` passed. New check with an optimizer over a subset, new mutant `optimizer_zero_grad`.

## knl_fp8_cast: a property test that contradicted the spec
* The full run of 04:31 failed `test_bfloat16_is_a_nearest_neighbour`. Hypothesis produced a negative NaN. The spec says every NaN becomes the one canonical code, so its sign is dropped, and the test demanded that the sign survive. Earlier runs had never drawn a negative NaN. The test was wrong, the reference was right. Fixed in the test.

## 2026-11-29: reading the survivors of the automatic mutants

111 of 1464 edits survived. Reading each one in context found five real holes: default arguments nobody
called with (`dat_minhash` k and num_perm, `inf_kv_cache` rollback, `mlo_resume` shuffle and
warmup_steps), a range check tested only on a one-element array, the smallest legal shapes in
`cmp_gptq`, and `num_perm=1` in `dat_minhash`. Assertions and five planted mutants added; no TASK.md
changed. The audit of the real suite flagged three tasks, all false alarms (a local variable named
`random`, a grader that seeds the global generators on purpose, exception names that are loop variables):
`audit.py` now tells them apart. The README quick start told readers to run the review audit on a folder
that holds no tasks, so it printed "0 of 0"; corrected.

## 2026-11-29: the only failed agent attempt was our own bug

Claude Opus 5.5, `knl_ce_memory`, attempt 3: `memory_budget` failed with "exceeded 10 s". The solution is
correct and inside the memory budget. It carries every sum in double-double arithmetic and is slow under
`tracemalloc`. The 10 s came from the default of the check decorator, and `TASK.md` states no time limit:
a hidden requirement, the flaw `rev_hidden_requirement` shows. No mutant could reveal it, because mutants
are fast and wrong. The default is now a 60 s hang guard, per-check limits are gone, a meta-test forbids
them, and all saved solutions were graded again. The false failure would have been the one number that made
the suite look hard.

## 2026-11-29: a fresh reviewer forged a PASS

Two wrong solutions passed by attacking the result channel (`json.dumps`, an exit handler), one reached the
grader through `sys.modules`. Added `src/gauntlet/screen.py`, a private result descriptor with a nonce, and a
wider guard. Two grader holes found in the same review became mutants: the R6 prior in `dat_leakage` and an
aliased `state_dict` in `mlo_lr_schedule`. Two limits that no document stated (30 s import, 240 s per job) are
now 60 s, stated, and a job limit that a solution inside the stated limits cannot reach, with a meta-test.
First version of the runtime layer replaced the solution's builtins, which would have hidden the `hash` patch
in the `mlo_resume` grader from solutions; it shadows three names in module globals instead.

## 2026-11-29: a second fresh reviewer walked around the screen

`string.Formatter` reads attributes that are named in a string, so no list of attribute names can stop it.
Adding names would have fixed the example and not the class. Added `src/gauntlet/tripwire.py`, an audit hook
that is armed while a solution loads and while a check runs, and fails the solution on file access, code
compilation, frame access and processes. The first version recursed (reading a frame is itself audited) and then
refused honest code: `torch.no_grad` builds functions, `namedtuple` calls `exec`, a traceback reads source lines.
Each exemption names one caller and has a test. Three grader gaps from the same review became four mutants.

## 2026-11-29: the third reviewer found the exemption

The audit hook let `typing.py` run generated code because `NamedTuple` seemed to need it. It does not, and
`ForwardRef` turns that exemption into `eval`. Removed, and the screen now allows modules that build code name by
name. The first version also refused every frame lookup, which failed a correct solution because a grader walks
frames itself; only the one in `logging`, which hands the frame to its caller, is refused. Two graders gained cases
where the order of inputs matters: adapters not in alphabetical order, the best reference not first.
