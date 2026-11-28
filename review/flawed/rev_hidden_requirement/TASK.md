# rev_hidden_requirement: shuffled batch sampler

Camp: mlops. Difficulty: medium. Estimated expert time: 20 minutes.

Write `batches(n, batch_size, seed)` in `solution.py`. It returns a list of lists of Python ints.

* **R1 (cover).** Every index in `range(n)` appears exactly once across the batches. Every batch except possibly the last has `batch_size` entries.
* **R2 (determinism).** The same `seed` gives the same batches, and global random state is neither read nor changed. Different seeds give different orders.
