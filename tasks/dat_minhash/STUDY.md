# Study notes: dat_minhash

## The concept
Web-scale deduplication cannot compare every pair of documents. The standard pipeline shrinks each document to a set of shingles (overlapping character windows), shrinks each set to a short MinHash signature, and only compares documents whose signatures collide in a hash bucket. Then it verifies the few survivors with the exact Jaccard similarity.

MinHash rests on one fact. If `h` is a random permutation of the universe, the probability that two sets have the same minimum under `h` equals their Jaccard similarity `|A & B| / |A | B|`. A signature holds the minimum under `m` independent hash functions, so the fraction of equal positions is an unbiased estimate of the similarity with standard error `sqrt(J(1-J)/m)`. Banded LSH cuts the signature into `b` bands of `r` rows. Two documents become candidates when some whole band is equal, which happens with probability `1 - (1 - s^r)^b`. That S-curve rises steeply near `(1/b)^(1/r)`, so `choose_bands` picks `b` and `r` to put the steep part at the threshold.

## Why the naive approach fails
The obvious version runs and finds duplicates in a demo. It breaks in eight different places.

1. **Hashing.** Python's `hash` of a string changes in every process, so signatures computed on two machines (or two days) never match. The spec uses blake2b, which is stable. Using `str.lower()` and `split(" ")` instead of NFKC, casefold and `split()` makes "Straße" and "STRASSE" different documents. Casefolding before NFKC leaves a superscript capital in place.
2. **Overflow.** The hash family `(a*x + b) mod p` with `p = 2**61 - 1` multiplies two 61-bit numbers. The product needs 122 bits and `uint64` holds 64. NumPy wraps silently, so the answer is wrong with no error. The fix is to split each operand into 32-bit limbs and use `2**61 = 1 (mod p)` to fold the high parts back, or to use Python integers.
3. **Global state.** `np.random.seed` inside `make_params` makes the parameters depend on a global generator and resets the caller's random stream as a side effect. Sorting the input array in place, or caching a returned array, makes the second call depend on the first.
4. **Correlated hash functions.** A solution that derives every `a[j]` from one random number, say `a[j] = a0 * (j + 1)`, still gives unbiased estimates on average but with far too large a spread. A mean-only test cannot see this. The check on the sample standard deviation can.
5. **Bands.** Divisors of `m` only (`128` gives 8x16, never 9x14) and a bucket key without the band number (so a value in band 2 matches the same value in band 5) are two common mistakes. A bucket key built by hashing the band to a float loses the low bits of 61-bit numbers, so unequal bands collide.
6. **Quadratic comparison.** Comparing every pair of rows is correct and takes a day at a million documents. The check runs 10000 signatures against a yardstick measured on the grading machine, so a fast machine is not an excuse and a slow one is not a penalty.
7. **Verification.** Candidates are only candidates. Reporting the MinHash estimate instead of the exact similarity, skipping the threshold test, or using `>` instead of `>=` at an exact tie all return the wrong pairs. A pair at exactly the threshold has to be kept.
8. **Clusters.** A recursive union-find `find` on a chain of 600 documents recurses 600 deep. The grader lowers the recursion limit to 100 frames above the call, so the naive version dies with `RecursionError`. Iteration with path halving does not.

## What each check proves
* `plain_shingles_match_truth`: shingles are the blake2b set, sorted and unique, as `uint64`, on ordinary text.
* `normalisation_and_short_docs`: NFKC then casefold then whitespace, strings of at most `k` characters have one shingle, empty strings have none, characters are not bytes or UTF-16 units.
* `minhash_is_exact_mod_p`: exact modular arithmetic on special values (`2**32` boundaries, `p - 1`), unsorted repeated input, other integer dtypes, the empty set, and the wrap `p -> 0`.
* `params_follow_the_spec`: `a` and `b` equal the stated blake2b formulas, stay in range, and are a prefix of each other as `num_perm` grows.
* `inputs_untouched_outputs_fresh`: read-only inputs work and are not changed, results are fresh arrays, and neither Python's `random` nor NumPy's global state moves.
* `estimator_is_unbiased_and_independent`: the match fraction is exact on hand cases, and over 40 parameter sets its mean is within 5 standard errors of the truth and its spread is within a factor of 0.5 to 1.8 of `sqrt(J(1-J)/m)`.
* `bands_follow_the_rule`: `choose_bands` equals a brute-force search over a grid of 13 thresholds and 9 signature lengths, including the tie rules and the three-quarters constraint, and returns a tuple of two ints.
* `exact_jaccard_semantics`: repeats, sets, frozensets, empties, 61-bit values and values above `2**53` give the exact fraction as a float.
* `candidates_match_brute_force`: bands are compared whole and only with the same band, ignored columns do not matter, values that collapse under float64 stay different, Fortran-ordered and strided inputs work.
* `candidates_scale_past_all_pairs`: 10000 signatures finish within eight times one plain Python pass over the bands, and a planted pair is found.
* `pipeline_equals_independent_truth`: the whole result, including `n_candidates`, equals an independent Python-integer pipeline on corpora with planted near-duplicates, empty documents and Unicode.
* `verification_and_call_discipline`: `candidate_pairs` is called once on the right matrix, `exact_jaccard` is called exactly once per candidate and for no other pair, a pair at the threshold is kept, a false candidate is dropped, and threshold 1.0 keeps only exact duplicates.
* `clusters_survive_long_chains`: a chain and a star of 600 documents form one cluster under a recursion limit 100 frames above the call.
* `errors_and_empty_inputs`: a table of invalid calls raise the stated exception type (booleans and floats are not ints), and empty inputs return empty results.

## Five likely questions
1. **Why does the fraction of equal minima estimate the Jaccard similarity?** Under a random permutation, the minimum of `A | B` is equally likely to be any element of the union. The two sets share the same minimum exactly when that element lies in `A & B`, which has probability `|A & B| / |A | B|`.
2. **Why bands and rows, and how do you pick them?** One band of `r` rows is equal for two documents with probability `s^r`. Requiring it makes false matches rare. Using `b` bands gives `b` chances, so the match probability is `1 - (1 - s^r)^b`. The steep part sits near `(1/b)^(1/r)`. Raising `r` moves it right and sharpens the step, raising `b` moves it left. You choose the pair that puts it at the threshold and spends most of the signature.
3. **Why is the multiplication modulo `2**61 - 1` special?** Because `2**61 = 1 (mod p)`, so any high bits can be added back onto the low bits instead of divided. That makes reduction a mask, a shift and an add. It is the same trick a fast CRC or a Poly1305 implementation uses, and it is why the limb code needs no division.
4. **What breaks if two hash functions in a signature are correlated?** The estimate stays unbiased, because each position alone is correct. The variance is no longer `J(1-J)/m`: positions that agree together move together, so the effective number of independent samples is much smaller than `m` and a threshold decision flips far more often than the error bar suggests.
5. **How would you deploy this on a billion documents?** Compute signatures in a map step, key by (band, band values) in a shuffle, and verify buckets in a reduce step. A bucket that is huge (a boilerplate footer shared by millions) needs a cap or a second-level key, because it generates quadratically many pairs. Verification with the exact similarity is done only on the shingle sets of the survivors, and clusters come from distributed connected components rather than a single union-find.
