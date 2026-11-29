# Study notes: rag_rank_metrics

## The concept
Recall measures how much of the relevant set was found. Precision measures how many requested positions contain a relevant document. Reciprocal rank rewards the first hit. nDCG gives more credit to highly relevant documents and to earlier positions. Reciprocal rank fusion combines ranks across sources with different score scales.

## Why the naive approach fails
Duplicate IDs can hide a hit if the cutoff happens before deduplication. An ideal built from retrieved documents can make an incomplete search look perfect. Undefined queries distort an average when recorded as zeros. Fusion ranks need an explicit convention for ties, and rounding rational sums before sorting can change the order.

## What each check proves
* `ordinary_ranking` verifies mixed binary and graded metrics on a hand-ranked example.
* `cutoff_and_short_lists` checks the denominator, hits beyond the cutoff, and k=0.
* `duplicate_slots` checks that duplicates consume neither an extra rank nor another hit.
* `ideal_sees_unretrieved` checks global ideal grades, exponential gains, and that the largest allowed grade, 60, is accepted with its exact gain.
* `macro_abstentions` distinguishes undefined queries from valid queries returning no hits.
* `fusion_rank_gaps` checks competition ranks and absent document contributions.
* `fusion_best_duplicate` checks the per-list maximum score for repeated IDs, and that repeated IDs consume one rank slot, so documents below a repeated ID are not pushed down.
* `fusion_exact_order` covers exact ties with different addition orders and exact near ties with equal floats.
* `invalid_inputs` checks validation before empty-result shortcuts, including macro queries whose metrics are undefined, and rejects all three nonfinite scores: NaN, +inf and -inf.

## Five likely questions
1. **Why does precision divide by k for a short result?** Unfilled positions receive zero credit under this definition.
2. **Why does ideal DCG use missing documents?** It is the best ranking possible given all judgments, so it measures the cost of retrieval misses too.
3. **Does an unjudged query count as a miss?** With no positive relevance grade its metrics are undefined. The macro mean excludes it.
4. **What is competition rank?** Rank is one plus the number of documents strictly above the current score.
5. **Can float64 safely sort fused scores?** Unequal exact sums can be indistinguishable in float64, and addition order can break exact ties. Sort exact totals before rounding.
