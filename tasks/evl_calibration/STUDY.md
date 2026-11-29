# Study notes: evl_calibration

## The concept
Calibration measures whether confidence agrees with how often outcomes happen. Top-label calibration measures the predicted class. Classwise calibration examines each class as its own binary event. Temperature fitting minimizes held-out log loss over a single positive scale.

## Why the naive approach fails
Pooling residuals globally lets overconfidence and underconfidence cancel across bins. Width bins need a precise boundary convention. Quantile chunks can split identical scores, so arbitrary row order changes the result. Temperature optimization on raw logits can overflow, and separable data often puts the optimum at a boundary.

## What each check proves
* `ordinary_width` compares the ordinary default width calculation to exact sums.
* `width_edges` checks exact boundaries, neighboring floats, zero and one.
* `width_edges_any_count` places confidences exactly on, and one float either side of, the edges j/3 and j/10, where `ceil(p*b)-1` and `int(p*b)` pick the wrong bin.
* `argmax_ties` verifies lowest-index classification on tied maxima.
* `mass_ties` holds a large tie together even when it crosses quantile boundaries.
* `classwise_all_columns` gives every column a vote with independently computed bins.
* `interior_optimum` compares fitted NLL to a dense search and tests stationarity.
* `boundary_optima` checks exact bounds for separable and anti-aligned logits.
* `flat_likelihood` checks the canonical fit when logits contain no within-row differences.
* `extreme_logits` mixes large separable logits with rows that determine an interior optimum.
* `shift_and_scale` checks the corresponding transformations of softmax and temperature.
* `validation` checks ValueError with malformed shapes, labels, probability rows and binning, and pins the row-sum tolerance: sums off by 5e-6 raise, a sum off by 5e-7 is accepted.

## Five likely questions
1. **Why take the absolute value after summing each bin?** Calibration compares expected and observed event rates within a group.
2. **Why keep ties together?** Identical confidences carry identical information for bin assignment. A tie split can change ECE when the input is reordered.
3. **What is the slope in inverse temperature?** It is the mean of the expected logit minus the observed label logit.
4. **Why is bisection valid?** The second derivative in inverse temperature is the mean softmax variance of the logits, so the slope is monotone.
5. **What does temperature leave unchanged?** Positive rescaling preserves the ordering of logits within each row, including argmax ties.
