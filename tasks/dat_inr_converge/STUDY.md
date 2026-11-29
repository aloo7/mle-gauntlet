# Study notes for dat_inr_converge

## The concept

Indian rupee amounts may reach a system as figures, written amounts, and line items with tax. Parse each path under its own rules, compute exact amounts in paise, and report their agreement. A malformed path has no vote. A disagreement preserves all the usable values for review.

## Why the naive approach fails

Removing commas can make a malformed amount look valid. Scaling or rounding before the entire phrase is understood can drop part of a mixed amount. Decimal arithmetic can still round early when it runs under a caller's low-precision context. Per-line rounding and subtotal tax rounding have different rules and cannot be collapsed into one final rounding. Accepting a repeated figure in the words field gives a single kind of evidence two votes.

## What each check proves

* `literal_amounts` checks ordinary prefixes, a terminal slash-dash suffix and exact Decimal values.
* `grouping_and_digit_limits` checks Indian and Western comma placement, number length limits and malformed literals.
* `mixed_magnitudes` checks decreasing scale order, nonfinal integral coefficients and fractional-paise rejection, the plural figure scales lakhs, lacs and crores, and that thousand is not a figure scale.
* `signed_and_devanagari` checks Devanagari digits, the legality of negative markers in several positions, and every kind of Python whitespace (tab, newline, NBSP, wide spaces, runs, edges) in figure, word and signed amounts.
* `words_and_paise` checks local hundreds, compound words, descending scales and paise groups, every number word from zero to ninety-nine with hyphen or space joins, and that cr is not a written scale.
* `rejects_ambiguity_and_extraneous_text` checks the two typed error classes and complete consumption of the input: unspaced and spaced hyphen ranges, choices in written amounts, near misses that are plain syntax errors (separators inside words, a hyphen not between digits, a sign error before a choice, an "and" that does not follow hundreds), and whitespace-only text.
* `rounds_in_accounting_order` checks line-first half-up rounding and a separate tax on the rounded subtotal, including negative ties.
* `hostile_decimal_context` checks exact parsing and recomputation under a caller context that traps rounding, including GST at 18 and at 12.5 (an exact half-paise tie) on a subtotal above 2**53.
* `path_isolation` checks whole-path invalidation (including integer quantity, price or GST, a line with three fields, and subclasses of list, tuple or Decimal, which are not plain) and rejects numeric evidence in the words field and vice versa.
* `agreement_states` checks quorum, unequal amounts, ties and the identity of a unique dissenting path.

## Five likely questions

1. **Why can a parser reject some comma placements after reading the digits?** Placement is part of the amount's format. Stripping separators first loses evidence of a typo.
2. **How do you represent paise exactly?** Use integer paise for rounded monetary values and exact rationals or sufficient-precision Decimals for intermediate products.
3. **Where is tax rounded?** Round each line to paise, add the rounded lines, and round the tax computed on that subtotal.
4. **When can two usable values yield convergence?** They must agree exactly. If all three paths are usable and the third differs, report the dissent.
5. **Why distinguish a syntax error from ambiguity?** Syntax cannot describe a valid amount in the grammar. Explicit ambiguity presents competing amounts or units that require review.
