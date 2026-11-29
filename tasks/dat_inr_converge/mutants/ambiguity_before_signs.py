# MUTANT: Looks for choices and ranges after the parentheses check but before combined negative markers.
# WHY: A choice is the first thing a reader notices, so it is rejected before the sign structure is counted.
"""Separate lexical modes and integer paise accounting with exact rational intermediates."""

import re
from collections import Counter
from decimal import Decimal
from fractions import Fraction


class INRParseError(ValueError):
    """An amount that fails the INR grammar."""


class AmbiguousINRError(INRParseError):
    """Competing amounts or denominations."""


_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")
_MARKER = re.compile(r"^(₹|rs\.?|inr|rupees?)(?= |[0-9-]|$)")
_ALTERNATIVES = re.compile(r"\b(?:or|to)\b|/|[0-9] *- *[0-9]")
_GROUPING = re.compile(r"(?:[1-9][0-9]{0,2}(?:,[0-9]{3})+|[1-9][0-9]?(?:,[0-9]{2})+,[0-9]{3})")
_TERM = re.compile(r"([0-9][0-9,]*(?:\.[0-9]+)?)(?: *(crores?|cr|lakhs?|lacs?))?")
_LAKHS = ("lakh", "lakhs", "lac", "lacs")
_CRORES = ("crore", "crores")
_SCALE = {
    **dict.fromkeys(_LAKHS, 100_000),
    **dict.fromkeys(_CRORES, 10_000_000),
    "thousand": 1_000,
    "thousands": 1_000,
}
_SMALL = {
    word: value
    for value, word in enumerate(
        [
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
    )
}
_TENS = {
    word: value * 10
    for value, word in enumerate(
        ["twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"], 2
    )
}


def _surface(text):
    if type(text) is not str:
        raise INRParseError("expected a string")
    body = " ".join(text.translate(_DIGITS).casefold().split())
    parenthesized = body.startswith("(") and body.endswith(")")
    if parenthesized:
        body = body[1:-1].strip()
    if "(" in body or ")" in body:
        raise INRParseError("misplaced parentheses")

    leading = body.startswith("-")
    body = body.removeprefix("-").lstrip()
    match = _MARKER.match(body)
    marker = match[0] if match else ""
    body = body.removeprefix(marker).lstrip()
    after_marker = body.startswith("-")
    body = body.removeprefix("-").lstrip()
    if _ALTERNATIVES.search(body.removesuffix("/-").rstrip()):
        raise AmbiguousINRError("choice or range")
    if sum((leading, after_marker, parenthesized)) > 1:
        raise INRParseError("multiple negative markers")

    suffix = body.endswith("/-")
    body = body.removesuffix("/-").rstrip()
    if _ALTERNATIVES.search(body):
        raise AmbiguousINRError("choice or range")
    if not body:
        raise INRParseError("no amount")
    return body, marker, suffix, any((leading, after_marker, parenthesized))


def _coefficient(text):
    whole, _, fractional = text.partition(".")
    if "," in whole and not _GROUPING.fullmatch(whole):
        raise INRParseError("bad grouping")
    digits = whole.replace(",", "")
    if len(digits) > 30 or len(fractional) > 12:
        raise INRParseError("too many digits")
    return Fraction(text.replace(",", ""))


def _figure(body):
    used = 0
    last_scale = None
    total = Fraction(0)
    for match in _TERM.finditer(body):
        if body[used : match.start()] != (" " if used else ""):
            raise INRParseError("invalid figure separator")
        coefficient = _coefficient(match[1])
        unit = match[2]
        scale = 10_000_000 if unit == "cr" else _SCALE.get(unit, 1)
        if last_scale is not None and scale >= last_scale:
            raise INRParseError("scales must decrease")
        used = match.end()
        if used < len(body) and coefficient.denominator != 1:
            raise INRParseError("fraction is only allowed in the last component")
        total += coefficient * scale
        last_scale = scale

    if used != len(body):
        raise INRParseError("invalid end of figure")
    paise = total * 100
    if paise.denominator != 1:
        raise INRParseError("fractional paise")
    return paise.numerator


def _under_hundred(words):
    if len(words) == 1:
        value = _SMALL.get(words[0], _TENS.get(words[0]))
        if value is not None:
            return value
    if len(words) == 2 and words[0] in _TENS:
        unit = _SMALL.get(words[1], 0)
        if 1 <= unit <= 9:
            return _TENS[words[0]] + unit
    raise INRParseError("expected a group below one hundred")


def _group(words):
    if len(words) >= 2 and words[1] == "hundred":
        head = _SMALL.get(words[0], 0)
        if not 1 <= head <= 9:
            raise INRParseError("hundred requires a positive unit")
        rest = words[2:]
        if rest[:1] == ["and"]:
            rest = rest[1:]
            if not rest:
                raise INRParseError("missing remainder after and")
        remainder = _under_hundred(rest) if rest else 0
        if rest and not remainder:
            raise INRParseError("hundreds require a positive remainder")
        return 100 * head + remainder
    return _under_hundred(words)


def _integer_words(tokens):
    last_scale = None
    group = []
    total = 0
    for word in tokens:
        if word not in _SCALE:
            group.append(word)
            continue
        scale = _SCALE[word]
        if last_scale is not None and scale >= last_scale:
            raise INRParseError("word scales must decrease")
        part = _group(group)
        if not part:
            raise INRParseError("a scaled group must be positive")
        total += part * scale
        last_scale = scale
        group = []

    if group:
        part = _group(group)
        if last_scale is not None and not part:
            raise INRParseError("zero must stand alone")
        total += part
    elif last_scale is None:
        raise INRParseError("missing rupee words")
    return total


def _words(body, marker):
    body = body.removesuffix(" only")
    if not re.fullmatch(r"[a-z]+(?:[ -][a-z]+)*", body):
        raise INRParseError("invalid word characters")
    tokens = body.replace("-", " ").split()
    if tokens[-1] not in {"paise", "paisa"}:
        return _integer_words(tokens) * 100

    head, separator, tail = " ".join(tokens[:-1]).rpartition(" and ")
    if separator:
        return 100 * _integer_words(head.split()) + _under_hundred(tail.split())
    paise = _under_hundred(tokens[:-1])
    if marker:
        raise AmbiguousINRError("rupee prefix with only paise words")
    return paise


def _money(paise):
    # Decimal quantize and scaleb both use the ambient context. Tuple creation is exact.
    sign, digits, _ = Decimal(paise).as_tuple()
    return Decimal((sign, digits, -2))


def _parse(text):
    body, marker, suffix, negative = _surface(text)
    if body[0] in "0123456789":
        if marker not in {"", "₹", "rs", "rs.", "inr"}:
            raise INRParseError("invalid figure prefix")
        paise, channel = _figure(body), "figure"
    else:
        if suffix or marker not in {"", "rupee", "rupees"}:
            raise INRParseError("invalid words affix")
        paise, channel = _words(body, marker), "words"
    return _money(-paise if negative else paise), channel


def parse_inr(text):
    return _parse(text)[0]


def _path(text, channel):
    try:
        amount, parsed_as = _parse(text)
    except INRParseError:
        return None
    return amount if parsed_as == channel else None


def _round_paise(value):
    units, remainder = divmod(abs(value.numerator), value.denominator)
    rounded = units + (2 * remainder >= value.denominator)
    return -rounded if value < 0 else rounded


def _finite(value):
    return type(value) is Decimal and value.is_finite()


def _items(line_items, gst):
    if type(line_items) is not list or not line_items:
        return None
    if not _finite(gst) or not 0 <= gst <= 100:
        return None
    subtotal = 0
    for line in line_items:
        if type(line) is not tuple or len(line) != 2:
            return None
        quantity, unit_price = line
        if not _finite(quantity) or not _finite(unit_price) or quantity < 0:
            return None
        subtotal += _round_paise(100 * Fraction(quantity) * Fraction(unit_price))
    tax = _round_paise(subtotal * Fraction(gst) / 100)
    return _money(subtotal + tax)


def converge(figure, words, line_items, gst):
    paths = {
        "figure": _path(figure, "figure"),
        "words": _path(words, "words"),
        "items": _items(line_items, gst),
    }
    usable = {name: amount for name, amount in paths.items() if amount is not None}
    counts = Counter(usable.values())
    status, amount, odd_path = "ABSTAIN", None, None
    if len(usable) >= 2:
        if len(counts) == 1:
            status, amount = "CONVERGED", next(iter(counts))
        else:
            status = "DISAGREE"
            if len(usable) == 3 and len(counts) == 2:
                odd_path = next(name for name, value in usable.items() if counts[value] == 1)
    return {"status": status, "amount": amount, "odd_path": odd_path, "paths": paths}
