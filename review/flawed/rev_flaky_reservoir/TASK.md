# rev_flaky_reservoir: reservoir sampling

Camp: data. Difficulty: medium. Estimated expert time: 20 minutes.

Write `reservoir(stream, k, rng)` in `solution.py`. `stream` is an iterable that can be read once, `rng` is a `numpy.random.Generator`. Return a list.

* **R1 (size).** The result holds `min(k, length)` items of the stream.
* **R2 (uniform).** Every item of the stream is in the sample with probability `k / length`. The check compares the observed rate of the last item against this value.
