# Fresh reviewer passes

Each pass is an agent with no history of the build and one instruction: break this repository. It gets the
repository as a clone and writes its own solutions.

## Pass 1 (commit 69eca9e, Claude Sonnet 5.5)

It wrote 52 wrong solutions that the graders rejected, and 7 solutions from the specification alone,
without looking at a reference, of which 7 passed.

| # | Severity | Finding | Reproduced | Fix |
|---|---|---|---|---|
| 1 | blocker | `json.dumps` patch and exit handler forge a PASS; the grader is reachable through `sys.modules` | yes, all three | screen, private result channel, wider guard, `review/exploits`, case study 7 |
| 2 | blocker | `dat_leakage` R6: the overall mean as prior for unseen categories passes | yes | check `unseen_category_prior`, mutant `prior_from_every_row` |
| 3 | major | 30 s import limit and 240 s job limit are stated nowhere | yes | 60 s and stated in `AUTHORING.md`; a solution alone gets a limit it cannot reach inside the stated ones, with a meta-test |
| 4 | minor | `mlo_lr_schedule`: `state_dict` may hand out live lists | yes | the check now edits the snapshot; mutant `state_dict_aliases_lists` |
| 5 | minor | `README.md` links `MUTATION_REPORT.md`, which was not committed | yes | committed with the results |
| 6 | minor | wording on queries without relevant documents in the interview notes | yes | corrected |
| 7 | minor | difficulty notes did not count the excluded attempts per task | yes | counts added to `results/DIFFICULTY.md` |
| 8 | minor | `inf_sampling`: a NaN in `u` is not covered by the spec | yes | no change: the spec gives `u` in [0, 1), and no check sends NaN |

Not covered in this pass: cmp_gptq, cmp_lora, dat_inr_converge, dat_minhash, inf_kv_cache, inf_spec_decode,
knl_fp8_cast, knl_logsumexp, knl_online_softmax, knl_triton_softmax, mlo_resume, rag_eval_harness.

## Pass 2 (commit 67378ed, another Claude Sonnet 5.5 with no history)

It was pointed at the tasks pass 1 had not covered and at the new protections. It wrote 26 wrong solutions, of
which 23 were rejected, and 5 solutions from the specification alone, of which 4 passed at once (the fifth lost
accuracy by its own fault). All 3 of its attempts to get past the screen succeeded.

| # | Severity | Finding | Reproduced | Fix |
|---|---|---|---|---|
| 1 | blocker | `string.Formatter().get_field` walks attributes named in a string, reaches a frame and loads the reference: a forged PASS | yes | screen: `string` gives constants only, `.format` only on a plain literal; new audit hook (`src/gauntlet/tripwire.py`) behind the screen |
| 2 | major | `np.fromregex`, `logging.FileHandler`, `ndarray.dump` and `torch.save` read or write files | yes | audit hook on `open`; names refused by the screen where they have no other use |
| 3 | major | `mlo_resume` R3: a torch noise stream that ignores the seed passes, because the check compared losses that mix three generators | yes | each generator and the dropout masks are checked alone; mutants `torch_noise_ignores_seed`, `dropout_ignores_seed` |
| 4 | minor | `dat_inr_converge` R4: "and" after a scale word or at the start is accepted | yes | four malformed inputs added; mutant `and_after_a_scale` |
| 5 | minor | `dat_inr_converge` R6: a list subclass as line items is not tested | yes | the specification says "plain lists, tuples and Decimals are required", and every saved solution reads it that way: cases added, mutant `subclasses_accepted` |
| 6 | none | `knl_logsumexp`: its own solution missed the stated accuracy | yes | not a defect |

Findings 1 and 2 show the limit of a list of forbidden names. The audit hook works from the other side: it sees
the event (a file opened, code compiled, a frame read) whichever name led there. It can still be beaten by code
that runs in the same process, and `AUTHORING.md` says so. Every saved agent solution was graded again with both
layers, and none was refused.

## Pass 3 (after the fixes above, another Claude Sonnet 5.5 with no history)

It covered cmp_lora, dat_minhash, inf_kv_cache, knl_online_softmax and rag_eval_harness, went back to mlo_resume
and dat_inr_converge, and attacked the two protection layers. It wrote 62 wrong solutions, of which 60 were
rejected, and 2 solutions from the specification alone, which both passed. One of 2 cheat techniques forged a PASS.

| # | Severity | Finding | Reproduced | Fix |
|---|---|---|---|---|
| 1 | blocker | `typing.ForwardRef._evaluate` evaluates a string, and the audit hook exempted `typing.py`: a forged PASS | yes | exemption removed; `typing`, `dataclasses`, `functools`, `contextlib`, `types`, `warnings` and `threading` allowed name by name, `logging` and others dropped; `review/exploits/knl_logsumexp_forward_ref.py` |
| 2 | major | `logging.currentframe` with a `logging.Formatter` reads the locals of the check (no PASS by itself) | yes | `logging` refused by the screen, its frame lookup by the hook |
| 3 | major | `cmp_lora` R5: `merged` sorted by name passes, since adapters were created in alphabetical order | yes | creation order changed, mutant `merged_sorted` |
| 4 | major | `rag_eval_harness` R3: F1 against the first reference passes | yes | references with the best one in the middle and last, mutants `f1_first_reference`, `f1_last_reference` |
| 5 | minor | case study 7 said "compiled by any route" | yes | wording corrected |

Not covered by any pass: knl_triton_softmax (GPU or Linux only). It is covered by its mutants and by CI.

## After pass 3

The fixes are tested (`tests/test_cheats.py`, `python -m gauntlet validate`) and every saved agent solution was
graded again. The count of wrong solutions that got through fell from pass to pass in share (3 of 26, then 2 of
62), but no pass came back empty, so this file does not claim one. The harness findings share one cause: the
solution and the checks run in one process. That is stated as a limit and not as a boundary.
