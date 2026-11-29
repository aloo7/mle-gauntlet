# Batch F builder log

## rag_eval_harness

* The first validation killed 8 of 9 mutants. The set-overlap mutant survived because each initial test repeated tokens on only one side of each scoring pair. Added a literal repeated-token match to require counting repeated tokens on both sides.
* Automatic mutation killed 57 of 60. The empty-mean fallback divisor changing from 1 to 2 is equivalent because the empty sum is exactly zero. Keeping zero-length evidence spans is equivalent because they add no size or intersection; they can only touch or merge into existing intervals without changing coverage. Advancing the retrieved interval first on tied endpoints is equivalent because neither remaining interval can overlap the other side's interval ending at that point.
* The listed CLI seed sweep prints PASS, but inspection showed that `run_grader` overwrites the inherited `GAUNTLET_SEED_OFFSET` with its default zero. Ran the actual offsets through the worker as a separate check. The shared harness is unchanged.
* The first scratch attack run gave the worker a relative grader path. Its temporary working directory made the grader unloadable. Re-ran with the absolute grader path so each attack reached the checks.

## dat_leakage

* The first automatic mutation run killed 45 of 60. It exposed three fixture gaps: candidate ordering was only exercised with small dense indices, default thresholds lacked boundary fixtures, and one categorical fixture preserved rankings when the held-fold positive counts were added instead of subtracted. Added sparse candidate indices, default Jaccard and AUC boundary cases, and an out-of-fold category whose rank reverses under the wrong numerator.
* Simplified the union-find by using iterative path halving without rank bookkeeping. The original automatic sweep could mutate bookkeeping without changing the graph output.
* The second automatic mutation run killed 55 of 60. The two strict zip flag edits are equivalent because each zip consumes sequences built from the same rows. The two edits to the no-complement prior change a constant shared by every member of the only fold, so all positive/negative pair scores remain ties. Replacing sorted component output with insertion order is equivalent because rows are visited in index order with train first, and each emitted component is first encountered at its distinct smallest train index.

## dat_inr_converge

* Initial validation passed the reference and alternate and killed all nine planted mutants. The first automatic sweep killed 55 of 60. Surviving edits exposed five gaps: bare hundreds, an unknown hundred coefficient, a malformed hyphen that became valid after splitting, the valid 12-digit fractional limit, and how to classify apparent alternatives inside malformed parentheses. Added explicit fixtures and stated the error precedence in the task.
* The final automatic sweep killed 60 of 60. The scratch attacks for per-line GST, suppressing credits, and rounding parsed fractions each failed a targeted check.

## knl_triton_softmax

* The Darwin host has neither CUDA nor Triton. Targeted validation skipped the task, and a direct grade passed the two host checks and failed at the first Triton call in each of the eight kernel checks. The CLI automutator also skips tasks marked requires_gpu before generating mutants. Native mutation counts and seed results remain unverified.
* Host Ruff and meta checks passed. The property suite passed its host check and skipped three backend properties. The benchmark wrote no file without CUDA. The Colab notebook JSON and code cells passed syntax checks.
* An initial temporary Torch-backed diagnostic installed its Triton stand-in before PyTorch initialization. PyTorch detected it as a real import and expected Triton types it did not provide. Moved the temporary stand-in setup after initialization. The rerun exercised both supplied implementations, the seven planted flaws, and three new scratch flaws in indexing and arithmetic. The diagnostic found failures for all three scratch flaws: tile-local denominators, assuming contiguous output, and ignoring a supplied empty output. This was a host diagnostic without Triton execution.

## Final CPU verification

* rag_eval_harness, dat_leakage and dat_inr_converge passed their scoped Ruff, validation, property, meta and cheat commands. The guide's CLI loop printed PASS for all 19 invocations per task. Because that loop uses seed zero, each reference was also graded directly at all 20 distinct offsets from 0 through 19 and passed.
* All three CPU references and alternates took less than two seconds per solution in the direct worker timing check. All three scratch attacks for each CPU task failed. The Batch F source scan found no prohibited dash characters.
* One early memory-index search extended outside the requested workspace scope and returned no matches.
* Reading the finished grader showed that it compared values only, so a solution that calls `torch.softmax` and launches no kernel would pass every check. `calls_torch_softmax` and `two_kernels` confirmed it: each passed all ten checks. The new check `one_fused_launch` counts `kernel[grid](...)` calls and kills both.
* The task was then run for real in a Linux container (Python 3.11, torch 2.15.0 CPU, Triton 3.9.0, `TRITON_INTERPRET=1`): reference and alternate pass, starter fails, 9 of 9 mutants killed, four property tests pass. No GPU was used, so no bandwidth figure exists.
