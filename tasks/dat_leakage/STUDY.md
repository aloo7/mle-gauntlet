# Study notes for dat_leakage

## The concept

A train/test split can leak examples, relations, future information, or the target itself. Each form has a different unit of evidence: a text pair, a connected component, a timestamp, or a ranking signal. The report preserves those distinctions and the original row indices.

## Why the naive approach fails

Similarity can cross a threshold when rounded, and matching only direct keys misses paths through other train or test rows. An AUC below one-half can expose an inverted target proxy. Dropping missing values before analysis can hide a perfect signal. Target encoding with the scored row in the fit lets a unique identifier memorize its label. Pooled scores from held-out folds can also make unique identifiers look predictive because the training priors differ by fold.

## What each check proves

* `finds_literal_duplicate` checks an ordinary duplicate and a train timestamp after the split boundary.
* `normalized_duplicate_product` checks Unicode normalization and every pair for a repeated normalized value, including empty text, and that NFKC runs before casefold (U+210C and U+1D2C reach lowercase only in that order, in the exact and near paths).
* `exact_jaccard_boundary` checks Jaccard on sets of overlapping character shingles and moves the rational cutoff just above equality.
* `transitive_namespaced_groups` checks namespace isolation, empty and missing keys, and links through members of the same split.
* `temporal_cutoff` checks ties at the earliest known test time and behavior when the test side has no time.
* `numeric_auc_boundary` checks AUC polarity, half credit for ties, undefined complete-case AUC and the exact flag threshold.
* `exact_numeric_comparison` checks that numeric values are compared exactly: a float cast ties 2**53+1 with 2.0**53 and overflows on huge ints.
* `missingness_is_evidence` checks missingness independently of value ranking, including omitted keys and categorical features.
* `unseen_category_prior` separates the mean outside the fold from the mean of every row, which differ only when a fold holds a category that no other fold has.
* `categorical_crossfit` checks training on another fold, unseen values and weighting by comparable pairs.
* `clean_split_stays_clean` checks unique categories under unequal fold prevalences, empty splits and single-class cases.

## Five likely questions

1. **Why treat an inverted feature as leakage?** Reversing its sign changes AUC from zero to one, so the target was already recoverable.
2. **Why connect same-split rows?** A train row can share a household with another train row that shares a device with a test row. All three are in one component.
3. **Why compare only within folds?** Scores are fit on separate data pools and can inherit different priors. Within-fold pairs hold that background fixed.
4. **Why pool comparison points and counts?** A fold with more comparable pairs contributes more evidence. Averaging fold AUCs would weight both folds equally.
5. **Why report missingness separately?** Complete-case ranking discards the observation that a value was unavailable, and that observation can predict the target.
