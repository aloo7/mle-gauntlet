# Study notes for rag_eval_harness

## The concept

Retrieval measures whether the input supplied the evidence. Answer metrics measure what the model produced from that input. Oracle context and closed-book answers provide two interventions on the same questions. Compare each intervention to the baseline on the questions that actually received it.

## Why the naive approach fails

Summing pairwise gold-to-chunk overlaps can reward duplicate chunks and double-count gold characters. Retrieval may cover almost all the evidence while omitting the single span that changes the answer. Scoring token F1 alone can give a reordered or repeated answer full or partial credit without meeting the exact-match criterion. Pooling results across different ablation cohorts can turn a change in question mix into an apparent improvement.

## What each check proves

* `literal_hits` checks exact overlap, disjoint evidence and ordinary answer matches.
* `document_character_union` checks nested, repeated and overlapping spans across distinct documents using Unicode code point offsets.
* `empty_and_partial_evidence` checks empty denominators, zero-length spans and partial retrieval.
* `normalized_answers` checks Unicode normalization, punctuation boundaries, aliases (with the best one first, in the middle and last), token counts and empty normalized strings.
* `unicode_alphanumerics` checks that accented, CJK, Cyrillic, Greek and non-ASCII digit characters stay inside tokens, and that NFKC runs before casefold (U+210C and U+1D2C only reach lowercase in that order).
* `four_way_labels` checks both dimensions of failure on a four-case grid.
* `paired_ablations` checks signed, arm-specific deltas, the role of ties and the exact two-sided tail.
* `empty_and_macro_report` checks the empty report and equal weighting of cases with unequal evidence sizes.
* `span_validation` checks tuple shape, document identity and both offset types and bounds.
* `preserves_input` checks that sorting spans leaves the original inputs intact.

## Five likely questions

1. **Why use character unions?** They give each evidence position one vote independent of the chunking policy.
2. **How do you score precision when retrieval returns nothing?** Its empty denominator gives one by convention. Recall still exposes missing evidence.
3. **Can a case have F1 of one and fail EM?** Yes. A reordered list can have identical token counts and a different token sequence.
4. **How are equal outcomes handled in the paired test?** Every observed pair contributes to the mean deltas. Only discordant EM pairs enter the sign test.
5. **How can coverage be computed without building individual character sets?** Merge spans within each document and intersect the sorted disjoint results by advancing the interval that ends first.
