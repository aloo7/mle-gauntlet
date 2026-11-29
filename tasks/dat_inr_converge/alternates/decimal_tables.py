"""Tokenize the figure, look up complete word groups, and use an isolated Decimal context."""

import re
from decimal import ROUND_HALF_UP, Context, Decimal, localcontext


class INRParseError(ValueError):
    """An amount outside the accepted grammar."""


class AmbiguousINRError(INRParseError):
    """Multiple explicit candidate amounts or denominations."""


_CENT = Decimal(".01")
_LAKH, _CRORE = 100_000, 10_000_000
_MAGNITUDES = {
    "lakh": _LAKH,
    "lakhs": _LAKH,
    "lac": _LAKH,
    "lacs": _LAKH,
    "crore": _CRORE,
    "crores": _CRORE,
    "cr": _CRORE,
}
_WORD_SCALES = {key: value for key, value in _MAGNITUDES.items() if key != "cr"}
_WORD_SCALES.update({"thousand": 1000, "thousands": 1000})
_PREFIXES = ("rupees", "rupee", "inr", "rs.", "rs", "₹")


def tables():
    low = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen"
    low += " fifteen sixteen seventeen eighteen nineteen"
    under_hundred = {word: index for index, word in enumerate(low.split())}
    units = low.split()[1:10]
    tens = "twenty thirty forty fifty sixty seventy eighty ninety"
    for base, word in enumerate(tens.split(), 2):
        under_hundred[word] = 10 * base
        for unit, tail in enumerate(units, 1):
            under_hundred[f"{word} {tail}"] = 10 * base + unit
    grouped = under_hundred.copy()
    for digit, unit in enumerate(units, 1):
        hundred = f"{unit} hundred"
        grouped[hundred] = 100 * digit
        for phrase, rest in under_hundred.items():
            if rest:
                grouped[f"{hundred} {phrase}"] = 100 * digit + rest
                grouped[f"{hundred} and {phrase}"] = 100 * digit + rest
    return under_hundred, grouped


_LOW, _GROUPS = tables()


def _normalized(text):
    if type(text) is not str:
        raise INRParseError("expected text")
    translator = str.maketrans("०१२३४५६७८९", "0123456789")
    raw = " ".join(text.translate(translator).casefold().split())
    parens = re.fullmatch(r"\(([^()]*)\)", raw)
    body = parens[1].strip() if parens else raw
    if "(" in body or ")" in body:
        raise INRParseError("parentheses must enclose the amount")
    minus = []
    if body.startswith("-"):
        minus.append("-")
        body = body[1:].lstrip()
    prefix = ""
    for candidate in _PREFIXES:
        rest = body[len(candidate) :]
        if body.startswith(candidate) and (not rest or rest[0] in " -0123456789"):
            prefix = candidate
            body = rest.lstrip()
            break
    if body.startswith("-"):
        minus.append("-")
        body = body[1:].lstrip()
    if len(minus) + bool(parens) > 1:
        raise INRParseError("more than one negative marker")
    suffix = body.endswith("/-")
    if suffix:
        body = body[:-2].rstrip()
    if re.search(r"\b(?:or|to)\b|/|[0-9] *- *[0-9]", body):
        raise AmbiguousINRError("multiple amounts")
    if not body:
        raise INRParseError("an amount is required")
    return body, prefix, suffix, bool(minus or parens)


def _checked_number(raw):
    whole, _, decimal = raw.partition(".")
    parts = whole.split(",")
    sizes = [len(part) for part in parts]
    if len(parts) != 1:
        western = sizes[0] <= 3 and all(size == 3 for size in sizes[1:])
        indian = sizes[0] <= 2 and sizes[-1] == 3 and all(size == 2 for size in sizes[1:-1])
        if whole[0] == "0" or 0 in sizes or not (western or indian):
            raise INRParseError("invalid comma grouping")
    if sum(sizes) > 30 or len(decimal) > 12:
        raise INRParseError("too many digits")
    return Decimal(raw.replace(",", ""))


def _decimal_figure(text):
    chunks = text.split()
    with localcontext(Context(prec=len(text) + 24)):
        result = Decimal(0)
        previous = _CRORE + 1
        pos = 0
        while pos < len(chunks):
            field = re.fullmatch(r"([0-9][0-9,]*(?:\.[0-9]+)?)([a-z]+)?", chunks[pos])
            if field is None:
                raise INRParseError("invalid number token")
            pos += 1
            number, attached = field.groups()
            if attached is None and pos < len(chunks) and chunks[pos] in _MAGNITUDES:
                attached = chunks[pos]
                pos += 1
            if attached is None:
                scale = 1
            else:
                try:
                    scale = _MAGNITUDES[attached]
                except KeyError as exc:
                    raise INRParseError("unknown scale") from exc
            value = _checked_number(number)
            if scale >= previous or (pos < len(chunks) and value != value.to_integral_value()):
                raise INRParseError("invalid order or nonfinal fraction")
            result += value * scale
            previous = scale
        if result.quantize(_CENT) != result:
            raise INRParseError("fractional paise")
    return result


def _integer_words(text):
    components = re.split(r"\b(crores?|lakhs?|lacs?|thousands?)\b", text)
    total, prior = 0, _CRORE + 1
    for phrase, scale_word in zip(components[:-1:2], components[1::2], strict=True):
        coefficient = _GROUPS.get(phrase.strip())
        scale = _WORD_SCALES[scale_word]
        if coefficient is None or coefficient == 0 or scale >= prior:
            raise INRParseError("invalid scaled word group")
        total += coefficient * scale
        prior = scale
    if final := components[-1].strip():
        coefficient = _GROUPS.get(final)
        if coefficient is None or (coefficient == 0 and total):
            raise INRParseError("invalid final word group")
        return total + coefficient
    if not total:
        raise INRParseError("missing word group")
    return total


def _decimal_words(text, prefix):
    if text.endswith(" only"):
        text = text[:-5]
    if re.fullmatch(r"[a-z]+(?:[ -][a-z]+)*", text) is None:
        raise INRParseError("invalid word phrase")
    phrase = text.replace("-", " ")
    suffix = re.search(r" (?:paise|paisa)$", phrase)
    if suffix is None:
        return Decimal(_integer_words(phrase))
    parts = phrase[: suffix.start()].rsplit(" and ", 1)
    if parts[-1] not in _LOW:
        raise INRParseError("invalid paise group")
    if len(parts) == 1 and prefix:
        raise AmbiguousINRError("ambiguous rupee prefix")
    with localcontext(Context(prec=32)):
        whole = _integer_words(parts[0]) if len(parts) == 2 else 0
        return Decimal(whole) + Decimal(_LOW[parts[-1]]) / 100


def _parse(text, mode=None):
    body, prefix, suffix, negative = _normalized(text)
    figure = body[0].isascii() and body[0].isdigit()
    if mode is not None and mode != figure:
        raise INRParseError("wrong amount format")
    if figure:
        if prefix in {"rupee", "rupees"}:
            raise INRParseError("invalid prefix for a figure")
        amount = _decimal_figure(body)
    else:
        if suffix or prefix not in {"", "rupee", "rupees"}:
            raise INRParseError("invalid words affix")
        amount = _decimal_words(body, prefix)
    return amount.copy_negate() if negative else amount


def parse_inr(text):
    return _parse(text)


def _read(text, is_figure):
    try:
        return _parse(text, mode=is_figure)
    except INRParseError:
        return None


def _recompute(lines, gst):
    def finite(value):
        return type(value) is Decimal and value.is_finite()

    if not finite(gst) or not 0 <= gst <= 100 or type(lines) is not list or not lines:
        return None
    numbers = [gst]
    for item in lines:
        if type(item) is not tuple or len(item) != 2:
            return None
        qty, price = item
        if not finite(qty) or not finite(price) or qty < 0:
            return None
        numbers.extend((qty, price))

    # Leave room for both products and the alignment of their decimal exponents.
    span = max(len(n.as_tuple().digits) + abs(n.as_tuple().exponent) for n in numbers)
    with localcontext(Context(prec=6 * span + len(str(len(lines))) + 32, rounding=ROUND_HALF_UP)):
        subtotal = sum(((q * p).quantize(_CENT) for q, p in lines), Decimal(0))
        return subtotal + (subtotal * gst / 100).quantize(_CENT)


def converge(figure, words, line_items, gst):
    paths = {
        "figure": _read(figure, True),
        "words": _read(words, False),
        "items": _recompute(line_items, gst),
    }
    usable = [(name, amount) for name, amount in paths.items() if amount is not None]
    result = {"status": "ABSTAIN", "amount": None, "odd_path": None, "paths": paths}
    if len(usable) < 2:
        return result
    chosen = usable[0][1]
    if all(value == chosen for _, value in usable):
        result.update(status="CONVERGED", amount=chosen)
        return result
    result["status"] = "DISAGREE"
    if len(usable) == 3:
        for index in range(3):
            current, others = usable[index], [v for i, (_, v) in enumerate(usable) if i != index]
            if others[0] == others[1]:
                result["odd_path"] = current[0]
                break
    return result
