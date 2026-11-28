# Study notes: evl_judge_agreement

## The concept
Kappa adjusts agreement for the agreement expected from the two raters' marginal distributions. Quadratic weighted kappa accounts for how far apart ordinal ratings are. A swap experiment measures judge preference in both presentation orders and separates stable item preferences from stable position preferences.

## Why the naive approach fails
Raw agreement can be large when both raters mostly use the same label. Collapsing unused labels changes ordinal distances. The same verdict in two opposite orders selects different items, and a single tied verdict still carries some evidence about the preferred item. Counting both verdicts as separate observations makes the win-rate interval too narrow.

## What each check proves
* `ordinary_kappa` compares observed and independently paired disagreement.
* `ordinal_distance` checks quadratic distances on a scale with uneven gaps.
* `degenerate_kappa` distinguishes constant agreement and constant disagreement.
* `concentrated_marginals` checks negative agreement beyond chance when one label dominates.
* `decode_pairs` tests every combination of positional verdicts and all six count fields.
* `corrected_tie_credit` tests fractional credit and reversal of the item labels.
* `binomial_tail` enumerates both exact tails, ignoring pairs with no stable positional preference.
* `binomial_small_p` checks that an extremely small exact probability survives the calculation.
* `wilson_by_problem` checks paired sample size and fractional credit in the score interval.
* `rejects_bad_labels` checks ValueError for invalid lengths, levels, labels, and verdicts.

## Five likely questions
1. **Why use separate marginals?** The chance model draws each rater's label independently from that rater's own empirical distribution.
2. **Can kappa be negative?** Yes. Disagreement can exceed what independence predicts.
3. **What does a repeated first-position win show?** The preferred item changed with order, so that pair contributes a first-position vote.
4. **Why does a single tie get quarter credit?** Averaging 0.5 with a loss gives 0.25, and averaging it with a win gives 0.75.
5. **Why use the number of pairs in Wilson?** Each pair contributes one fractional score. Using two counts per pair treats dependent judgments as separate examples.
