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
