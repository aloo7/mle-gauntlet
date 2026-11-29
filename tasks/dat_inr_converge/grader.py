"""Independent examples and synthetic formats of known monetary values."""

from copy import deepcopy
from decimal import Decimal, Inexact, Rounded, localcontext
from fractions import Fraction

from gauntlet import Check, checker, exact_equal, expect, raises, rng

CHECKS: list[Check] = []
check = checker(CHECKS)


def amount(sol, text, want):
    exact_equal(sol.parse_inr(text), Decimal(want), repr(text))


def invalid(sol, texts, *, ambiguous=False):
    error = sol.INRParseError
    ambiguity = sol.AmbiguousINRError
    expect(issubclass(error, ValueError), "INRParseError must inherit ValueError")
    expect(issubclass(ambiguity, error) and ambiguity is not error, "invalid ambiguity type")
    for text in texts:
        if ambiguous:
            raises(ambiguity, sol.parse_inr, text)
        else:
            try:
                sol.parse_inr(text)
            except ambiguity as exc:
                raise AssertionError(f"syntax error misclassified as ambiguity: {text!r}") from exc
            except error:
                pass
            else:
                raise AssertionError(f"expected a parse error: {text!r}")


def report(sol, figure, words, lines, gst, paths, status, agreed=None, odd=None):
    saved = deepcopy(lines)
    out = sol.converge(figure, words, lines, gst)
    expect(type(out) is dict, "report must be a plain dict")
    expect(all(type(key) is str for key in out), "report keys must be strings")
    if "paths" in out:
        expect(type(out["paths"]) is dict, "paths must be a plain dict")
        expect(all(type(key) is str for key in out["paths"]), "path keys must be strings")
    want = {name: None if val is None else Decimal(val) for name, val in paths.items()}
    exact_equal(
        out,
        {
            "status": status,
            "amount": Decimal(agreed) if agreed is not None else None,
            "odd_path": odd,
            "paths": want,
        },
        "convergence report",
    )
    # A non-finite value can only appear on an invalid path and need not equal its own copy.
    if type(saved) is list and all(
        type(line) is tuple and all(type(v) is Decimal and v.is_finite() for v in line)
        for line in saved
    ):
        exact_equal(lines, saved, "caller-owned lines")


def paths(figure=None, words=None, items=None):
    return {"figure": figure, "words": words, "items": items}


def half_up(value):
    """Nearest integer to an exact Fraction, with halves away from zero."""
    return int(value + Fraction(1, 2)) if value >= 0 else -int(-value + Fraction(1, 2))


def items_total(lines, gst):
    """Independent recomputation in integer paise: round each line, then the tax once."""
    subtotal = sum(half_up(100 * Fraction(q) * Fraction(p)) for q, p in lines)
    total = subtotal + half_up(Fraction(subtotal) * Fraction(gst) / 100)
    return f"{total // 100}.{total % 100:02d}"


ONES = [
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
]
TENS = ["twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]


def number_word(n, joiner):
    """English words for 0 to 99, written from the vocabulary above and not from the reference."""
    if n < 20:
        return ONES[n]
    tens, unit = divmod(n, 10)
    return TENS[tens - 2] + (joiner + ONES[unit] if unit else "")


# Every kind of Python whitespace that str.split() collapses, as single characters and as runs.
BLANKS = (" ", "\t", "\n", "\r", "\f", "\v", "\u00a0", "\u2003", "\u3000", "  ", " \t\u00a0\n")


def respaced(text, shift):
    """Replace each single space of `text` by a different whitespace kind, cycling from `shift`."""
    first, *rest = text.split(" ")
    return first + "".join(BLANKS[(shift + i) % len(BLANKS)] + part for i, part in enumerate(rest))


@check(req="R1,R2", proves="ordinary prefixed amounts have exact Decimal values", obvious=True)
def literal_amounts(sol):
    for text, want in [
        ("Rs. 15.25", "15.25"),
        ("INR 25", "25"),
        ("₹42", "42"),
        ("Rs 100/-", "100"),
        ("000001.2500", "1.25"),
        ("0", "0"),
    ]:
        amount(sol, text, want)


@check(req="R2", proves="both comma grammars accept valid grouping and reject malformed patterns")
def grouping_and_digit_limits(sol):
    for text, want in [
        ("1,23,45,678.50", "12345678.50"),
        ("12,345,678.50", "12345678.50"),
        ("10,01,234", "1001234"),
        ("123,456", "123456"),
        ("1.010000000000", "1.01"),
        ("123456789012345678901234567890", "123456789012345678901234567890"),
    ]:
        amount(sol, text, want)
    invalid(
        sol,
        [
            "1,234,56",
            "1,23",
            "123,45,678",
            "1,,000",
            "01,234",
            "12,,",
            "1234567890123456789012345678901",
            "12.",
            "1e3",
            "1.0000000000000",
            "1.23,000",
        ],
    )


@check(
    req="R3", proves="strictly decreasing scales, no fractional nonfinal coefficient, exact paise"
)
def mixed_magnitudes(sol):
    for text, want in [
        ("Rs 1 crore 25 lakh", "12500000"),
        ("1Cr 2lac 35.50", "10200035.50"),
        ("1.0 crore 25.5 lakh", "12550000"),
        ("1.25 lakh", "125000"),
        ("0.000000001 Cr", "0.01"),
        # Plural spellings, touching and spaced, in every position.
        ("5 lakhs", "500000"),
        ("5lacs", "500000"),
        ("2 crores", "20000000"),
        ("2crores", "20000000"),
        ("1.5 lakhs", "150000"),
        ("1 crores 25 lakhs", "12500000"),
        ("3Crores 2lacs 7", "30200007"),
    ]:
        amount(sol, text, want)
    invalid(
        sol,
        [
            "1 lakhs 2 lacs",
            "1 lacs 2 crores",
            # Thousand is a word-mode scale only; a figure cannot use it.
            "5 thousand",
            "5 thousands",
            "2 lakh 5 thousand",
            "1 lakh 2 crore",
            "1 crore 2 Cr",
            "1.5 crore 1 lakh",
            "0.00000001 lakh",
            "1.001",
            "1 lakh2",
            "100 200",
            "0.0000000001 Cr",
            "0.000000000001 Cr",
        ],
    )


@check(
    req="R1",
    proves="Devanagari digits, one negative marker, and every kind of Python whitespace",
)
def signed_and_devanagari(sol):
    digits = str.maketrans("0123456789", "०१२३४५६७८९")
    random = rng(83)
    for _ in range(8):
        crores, tail, paise = (
            int(random.integers(1, 20)),
            int(random.integers(0, 10**7)),
            int(random.integers(0, 100)),
        )
        integer = crores * 10**7 + tail
        amount(
            sol, f"( Rs. {integer:,}.{paise:02d}/- )".translate(digits), f"-{integer}.{paise:02d}"
        )
    for text, want in [("Rs.-10", "-10"), ("- ₹ २.०१", "-2.01"), ("- Rupees One", "-1")]:
        amount(sol, text, want)
    invalid(sol, ["(-5)", "(-Rs 5)", "-Rs -5", "(₹ -5)", "(₹ 5", "₹ 5)", "--5"])
    # Whitespace is anything str.split() collapses: tabs, newlines, NBSP, wide spaces, and runs.
    spaced = [
        ("Rs. 15.25", "15.25"),
        ("( Rs. 5 )", "-5"),
        ("- ₹ 2.01", "-2.01"),
        ("1 crore 25 lakh", "12500000"),
        ("Rs 1 crores 2 lacs 35.50", "10200035.50"),
        ("Rupees Twelve Lakh Fifty Thousand and Fifty Paise Only", "1250000.50"),
        ("one hundred and eight", "108"),
        ("Two and thirty-five paise", "2.35"),
    ]
    for shift in range(len(BLANKS)):
        for text, want in spaced:
            amount(sol, respaced(text, shift), want)
    for blank in BLANKS:
        amount(sol, f"{blank}Rs 5{blank}", "5")
        amount(sol, f"{blank}one hundred{blank}", "100")
        amount(sol, f"({blank}\u2003Rs 5{blank})", "-5")


@check(req="R4", proves="word scales, local hundreds, token joins and a separate paise group")
def words_and_paise(sol):
    known = [
        ("Rupees Twelve Lakh Fifty Thousand and Fifty Paise Only", "1250000.50"),
        ("Two Crore Three Lac Four Thousand Five Hundred and Six and Seven Paise", "20304506.07"),
        ("Two Crores Three Lacs Four Thousands", "20304000"),
        ("Twenty-One paisa only", "0.21"),
        ("Rupee zero and nine paise", "0.09"),
        ("one hundred and eight", "108"),
        ("one hundred eight", "108"),
        ("one hundred", "100"),
        ("zero", "0"),
        ("(Thirty-Five Paise)", "-0.35"),
        ("five lakhs", "500000"),
        ("Two Lakhs Five Thousand", "205000"),
        ("one lac", "100000"),
        ("Rupees nine crores only", "90000000"),
    ]
    for text, want in known:
        amount(sol, text, want)
    # The whole vocabulary 0 to 99, joined by hyphens or spaces, with the optional affixes.
    for n in range(100):
        word = number_word(n, "-" if n % 2 else " ")
        text = ("", "Rupees ", "rupee ")[n % 3] + word + ("", " Only")[n // 3 % 2]
        amount(sol, text.upper() if n % 4 == 0 else text, str(n))
        unit = ("paise", "paisa")[n % 2]
        amount(sol, f"{word} {unit}", f"{n // 100}.{n % 100:02d}")
        amount(sol, f"One and {word} {unit}", f"1.{n:02d}")
    invalid(
        sol,
        [
            "hundred",
            "ten hundred",
            "eleventy hundred",
            "zero lakh",
            "one hundred and",
            "one hundred zero",
            "one thousand zero",
            "one thousand two lakhs",
            "one lakh two lac",
            "Rupees One and One Hundred Paise",
            "twenty two three",
            "only",
            "one lakh fifty paise",
            "one lakh 50",
            "one--two",
            "twenty--one",
            "Rupees Paise",
            "one and paise",
            # Cr is a figure magnitude; the written scales are crore, lakh, lac and thousand.
            "five cr",
            "one crore two cr",
            "Rupees two cr",
        ],
    )


@check(
    req="R5",
    proves="explicit ambiguity has its own exception, and malformed syntax stays a failure",
)
def rejects_ambiguity_and_extraneous_text(sol):
    invalid(
        sol,
        [
            "Rs 10 or 20",
            "5 to 7 lakh",
            "₹1/2",
            "₹1 - 2",
            "Rupees Fifty Paise",
            # A hyphen between digits is a range whatever the spacing, in any figure.
            "10-20",
            "10 -20",
            "10- 20",
            "Rs 1,000-2,000",
            "Rs 1 lakh to 2 lakh",
            "(10 to 20)",
            # Written amounts can offer a choice or a range as well.
            "one or two",
            "twenty to thirty",
            "Rupees One or Two",
            "five/six",
        ],
        ambiguous=True,
    )
    # Near misses are plain syntax errors: the separator is inside a word, or a hyphen is not
    # between digits, or a sign error comes first.
    invalid(
        sol,
        [
            "Rs 5 tomorrow",
            "Rs 5 order",
            "1 lakh - 2",
            "1-lakh 2",
            "one-two",
            "twenty tomorrow",
            "-Rs -5 or 6",
            "--5 to 6",
            "(-5 or 6)",
            "(5 or 6",
            "5 or 6)",
        ],
    )
    invalid(
        sol,
        [
            "",
            None,
            100,
            "about 65",
            "65 rupees",
            "INR",
            "Rs One",
            "Rupees 5",
            "Two/-",
            "Rs 1 (or 2",
            # "and" joins a remainder to hundreds, or paise to rupees, and nothing else.
            "one crore and five lakh",
            "one lakh and five",
            "and five lakh",
            "five lakh and",
            # Whitespace-only text is blank, not an ambiguous or an empty amount.
            " ",
            "\t\n",
            "\u00a0",
            "\u2003\u3000",
            "( )",
            "(\n)",
        ],
    )


@check(req="R6,R7", proves="round each line and then the tax, including negative halves")
def rounds_in_accounting_order(sol):
    half, cent = Decimal(".5"), Decimal(".01")
    # .005 -> .01 for each line; 25% of .02 is .005, which rounds to .01.
    report(
        sol,
        "0.03",
        "three paise",
        [(half, cent)] * 2,
        Decimal(25),
        paths("0.03", "0.03", "0.03"),
        "CONVERGED",
        "0.03",
    )
    # A -.005 credit and then -.005 tax both round away from zero.
    report(
        sol,
        "-0.02",
        None,
        [(half, -cent)],
        Decimal(50),
        paths("-0.02", None, "-0.02"),
        "CONVERGED",
        "-0.02",
    )
    report(
        sol,
        "2",
        "Two",
        [(Decimal(1), Decimal(1))],
        Decimal(100),
        paths("2", "2", "2"),
        "CONVERGED",
        "2",
    )
    report(
        sol,
        "0",
        "zero",
        [(Decimal(0), Decimal("4.35"))],
        Decimal(0),
        paths("0", "0", "0"),
        "CONVERGED",
        "0",
    )


@check(
    req="R6,R7",
    proves="neither binary float conversion nor the ambient Decimal context loses paise",
)
def hostile_decimal_context(sol):
    # This integer part is above the last consecutive integer representable in binary64.
    want = "9007199254740993.02"
    # A subtotal above 2**53 paise with GST rates that are not dyadic (18) or that land on an
    # exact half-paise tie (12.5, since the subtotal is 4 mod 8).
    big = [
        (Decimal("3"), Decimal("3002399751580331.01")),
        (Decimal("0.5"), Decimal("-1.98")),
    ]
    taxed = [(rate, items_total(big, Decimal(rate))) for rate in ("18", "12.5")]
    with localcontext() as context:
        context.prec = 4
        context.traps[Inexact] = True
        context.traps[Rounded] = True
        amount(sol, "9,007,199,254,740,993.02", want)
        report(
            sol,
            f"INR {want}",
            None,
            [(Decimal("1"), Decimal("9007199254740993.015"))],
            Decimal(0),
            paths(want, None, want),
            "CONVERGED",
            want,
        )
        for rate, total in taxed:
            report(
                sol, total, None, big, Decimal(rate), paths(total, None, total), "CONVERGED", total
            )


class _List(list):
    """Not a plain list."""


class _Tuple(tuple):
    """Not a plain tuple."""


class _Decimal(Decimal):
    """Not a plain Decimal."""


@check(req="R6,R7", proves="a malformed items path or wrong-form text disables just that path")
def path_isolation(sol):
    one = Decimal(1)
    for bad_lines, bad_tax in [
        (None, one),
        ([], one),
        ([(one, one)], None),
        ([(one, one)], Decimal(101)),
        ([(one, one)], Decimal("-0.01")),
        ([(one, one)], Decimal("NaN")),
        ([(one, one)], 0.0),
        ([(one, one), (one, 1.0)], Decimal(0)),
        ([(Decimal(-1), one)], Decimal(0)),
        ([(one, Decimal("Inf"))], Decimal(0)),
        ([[one, one]], Decimal(0)),
        (((one, one),), Decimal(0)),
        ([(one,)], Decimal(0)),
        # Only Decimal quantities, prices and GST are accepted, and a line has exactly two fields.
        ([(one, one)], 0),
        ([(one, one)], 18),
        ([(1, one)], Decimal(0)),
        ([(one, 1)], Decimal(0)),
        ([(one, one, one)], Decimal(0)),
        ([(one, one), (one, one, one)], Decimal(0)),
        # "Plain lists, tuples and Decimals are required": a subclass of any of them is not plain.
        (_List([(one, one)]), Decimal(0)),
        ([_Tuple((one, one))], Decimal(0)),
        ([(_Decimal(1), one)], Decimal(0)),
        ([(one, _Decimal(1))], Decimal(0)),
        ([(one, one)], _Decimal(0)),
    ]:
        report(sol, "1", "one", bad_lines, bad_tax, paths("1", "1"), "CONVERGED", "1")
    lines = [(one, one)]
    report(sol, "one", "Rupees One", lines, Decimal(0), paths(None, "1", "1"), "CONVERGED", "1")
    report(sol, "Rs 1", "1", lines, Decimal(0), paths("1", None, "1"), "CONVERGED", "1")
    report(sol, "1 or 2", "RuPeEs one", lines, Decimal(0), paths(None, "1", "1"), "CONVERGED", "1")


@check(req="R8", proves="quorum, ties, distinct amounts and all three odd-path positions")
def agreement_states(sol):
    for figure, words, price, status, agreed, odd, raw in [
        ("2", "one", "1", "DISAGREE", None, "figure", paths("2", "1", "1")),
        ("1", "two", "1", "DISAGREE", None, "words", paths("1", "2", "1")),
        ("1", "one", "2", "DISAGREE", None, "items", paths("1", "1", "2")),
        ("1.01", "one", "2", "DISAGREE", None, None, paths("1.01", "1", "2")),
        ("1.01", "one", None, "DISAGREE", None, None, paths("1.01", "1")),
        ("1", "one", "1", "CONVERGED", "1", None, paths("1", "1", "1")),
        ("1", None, None, "ABSTAIN", None, None, paths("1")),
        (None, None, None, "ABSTAIN", None, None, paths()),
    ]:
        lines = [] if price is None else [(Decimal(1), Decimal(price))]
        report(sol, figure, words, lines, Decimal(0), raw, status, agreed, odd)
