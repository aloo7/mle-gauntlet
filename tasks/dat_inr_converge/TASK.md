# dat_inr_converge: normalize rupee amounts and independently reconcile three paths

Camp: data. Difficulty: frontier. Estimated expert time: 110 minutes.

Implement in `solution.py` using the Python standard library. Do all monetary arithmetic without floats and independently of the caller's decimal context.

```python
from decimal import Decimal


class INRParseError(ValueError): ...


class AmbiguousINRError(INRParseError): ...


def parse_inr(text: str) -> Decimal: ...
def converge(
    figure: str | None,
    words: str | None,
    line_items: list[tuple[Decimal, Decimal]] | None,
    gst: Decimal | None,
) -> dict: ...
```

* **R1 (surface form).** Apply Python Unicode casefold and collapse runs of Python whitespace to one space, trimming both ends. Convert Devanagari digits to ASCII. Accept one leading minus before or after the currency prefix, or surrounding parentheses for a negative amount. Spaces inside parentheses and around the minus are allowed. A negative marker cannot be combined with another negative marker. Figures may have a prefix of Rs, Rs., INR, or ₹, and may end with /-. A figure prefix may touch a digit or minus, and the /- may touch the amount. Word amounts may have a prefix Rupee or Rupees followed by whitespace or a minus, and a separate suffix Only. These prefixes and suffixes are optional.
* **R2 (figures).** A number contains ASCII digits after R1, with optional commas in the integer part and an optional decimal point followed by at least one digit. A comma-free integer may start with zero. A grouped integer must start with a nonzero digit and follow Western grouping (first group one to three digits, all following groups three) or Indian grouping (first group one or two digits, middle groups two, final group three). Each number has at most 30 integer digits and 12 fractional digits. Numeric scientific notation is invalid.
* **R3 (magnitudes).** A figure can be bare or marked with lakh/lakhs/lac/lacs (100,000) or crore/crores/cr (10,000,000). A scale may touch its numeric coefficient. A mixed figure has components separated by whitespace, in order of strictly decreasing multipliers, ending optionally with an unmarked amount. Each nonfinal coefficient must be mathematically integral. Add the exact scaled amounts, and reject a result that is fractional in paise. Parsing never rounds.
* **R4 (words).** Use English number words zero through nineteen and the tens twenty through ninety, optionally followed by a unit one through nine. Between English words a single hyphen without surrounding whitespace is equivalent to a space. Hundreds are one through nine followed by hundred, optionally followed by a positive remainder under 100 with or without a preceding and. A positive group of at most 999 may precede a scale word crore, lakh, lac, or thousand, including plural spellings. Scaled groups must decrease strictly by scale, and may be followed by one unscaled positive group. Zero may stand alone. Paise or paisa can be preceded by a group from zero to ninety-nine. To append paise to a rupee phrase, separate it with and. A paise-only phrase has no Rupee or Rupees prefix. No digits may appear in words mode.
* **R5 (errors).** Validate negative-marker structure first, so misplaced parentheses or combined negative markers are syntax errors. For an explicit choice or range, raise AmbiguousINRError. These separators are a standalone or or to, a slash other than a single terminal /-, or a hyphen between digits with optional spaces. A Rupee or Rupees prefix with valid paise words and no rupee part or and is also ambiguous. For other invalid input, including non-strings and blank strings, raise INRParseError without using its ambiguity subclass. Never recover a value by discarding the rest of the input.
* **R6 (line recomputation).** Each line is a tuple (quantity, unit_price) of finite Decimal values. The list must be nonempty. Quantity is nonnegative and unit price may be negative for a credit. GST is a finite Decimal percentage between 0 and 100 inclusive. Round each product to paise, add those rounded amounts, then compute GST on that subtotal and round the tax once to paise. Return subtotal plus tax as the items path. Every rounding operation is nearest with exact halves away from zero (ROUND_HALF_UP). Any invalid line or GST makes the entire items path unusable. Plain lists, tuples and Decimals are required. Do not mutate the inputs.
* **R7 (independent paths).** The figure path accepts only R2/R3 figures, and the words path only R4 word amounts. Apply R1 and R5 in either path. A missing, invalid, ambiguous or wrong-form string makes only its own path unusable. Each path in the report is a plain Decimal in rupees or None; the Decimal exponent is immaterial.
* **R8 (agreement).** With fewer than two usable paths, return ABSTAIN. When at least two paths are usable and all usable amounts agree exactly, return CONVERGED with that amount. Otherwise return DISAGREE. Set odd_path to the unique dissenting path name only when three paths are usable and exactly two agree. Return the exact structure below with plain dicts, strings, Decimals and None. amount is None unless the status is CONVERGED.

```text
{
  "status": "CONVERGED" | "DISAGREE" | "ABSTAIN",
  "amount": Decimal | None,
  "odd_path": "figure" | "words" | "items" | None,
  "paths": {"figure": Decimal | None, "words": Decimal | None, "items": Decimal | None}
}
```
