# rev_wrong_reference: expected calibration error

Camp: evaluation. Difficulty: medium. Estimated expert time: 20 minutes.

Write `ece(conf, correct, n_bins=10)` in `solution.py`. `conf` is a float64 array in [0, 1] with two decimals, `correct` is a 0/1 array of the same length. Return a float.

* **R1 (bins).** Bin `b` (from 0) holds confidences in `(b / n_bins, (b + 1) / n_bins]`. Bins are closed on the right. A confidence of exactly 0 belongs to bin 0.
* **R2 (value).** ECE is the sum over non-empty bins of (share of samples) times the absolute gap between mean accuracy and mean confidence. Tolerance: absolute 1e-9.
