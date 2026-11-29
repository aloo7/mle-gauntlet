"""Known-value rendering and independent integer rounding properties."""

from decimal import Decimal

from _support import reference
from hypothesis import given
from hypothesis import strategies as st

ref = reference("dat_inr_converge")
WORD = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]


def indian(integer):
    digits = str(integer)
    last = digits[-3:]
    head = digits[:-3]
    while head:
        last = head[-2:] + "," + last
        head = head[:-2]
    return last


@given(st.integers(0, 10**24), st.integers(0, 99), st.booleans())
def test_grouping_and_glyphs_preserve_signed_value(whole, pennies, negative):
    digits = str.maketrans("0123456789", "०१२३४५६७८९")
    expected = Decimal(f"{whole}.{pennies:02d}")
    if negative:
        expected = expected.copy_negate()
    figures = [f"₹{indian(whole)}.{pennies:02d}", f"Rs. {whole:,}.{pennies:02d}/-"]
    for figure in figures:
        signed = f"( {figure} )" if negative else figure
        assert ref.parse_inr(signed) == expected
        assert ref.parse_inr(signed.translate(digits)) == expected


@given(*(st.integers(1, 9) for _ in range(5)))
def test_word_components_roundtrip(crore, lakh, thousand, rupee, paise):
    text = (
        f"Rupees {WORD[crore]} crore {WORD[lakh]} lakh {WORD[thousand]} thousand "
        f"{WORD[rupee]} and {WORD[paise]} paise only"
    )
    integer = crore * 10**7 + lakh * 10**5 + thousand * 1000 + rupee
    assert ref.parse_inr(text) == Decimal(f"{integer}.{paise:02d}")


def nearest(num, den):
    units = (2 * abs(num) + den) // (2 * den)
    return -units if num < 0 else units


@given(st.lists(st.integers(-2000, 5000), min_size=1, max_size=12), st.integers(0, 100))
def test_line_rounding_and_tax_equal_integer_oracle(mills, percent):
    lines = [(Decimal(1), Decimal(cents).scaleb(-3)) for cents in mills]
    subtotal = sum(nearest(amount, 10) for amount in mills)
    cents = subtotal + nearest(subtotal * percent, 100)
    expected = Decimal(cents).scaleb(-2)
    result = ref.converge(str(expected), None, lines, Decimal(percent))
    assert result["status"] == "CONVERGED"
    assert result["paths"]["items"] == expected
    assert result["amount"] == expected
