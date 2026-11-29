import re
from decimal import Decimal, InvalidOperation


class INRParseError(ValueError):
    pass


class AmbiguousINRError(INRParseError):
    pass


def parse_inr(text):
    if not isinstance(text, str):
        raise INRParseError("amount must be text")
    text = re.sub(r"^(rs|inr|₹)\s*", "", text.lower().strip())
    text = text.replace(",", "").removesuffix("/-").strip()
    multiplier = Decimal(1)
    for suffix, scale in (("lakh", 100_000), ("crore", 10_000_000)):
        if text.endswith(suffix):
            multiplier = Decimal(scale)
            text = text.removesuffix(suffix).strip()
    try:
        return (Decimal(text) * multiplier).quantize(Decimal("0.01"))
    except InvalidOperation as exc:
        raise INRParseError("invalid amount") from exc


def converge(figure, words, line_items, gst):
    def parse(text):
        try:
            return parse_inr(text)
        except INRParseError:
            return None

    paths = {"figure": parse(figure), "words": parse(words), "items": None}
    if line_items and gst is not None:
        subtotal = sum(quantity * price for quantity, price in line_items)
        paths["items"] = (subtotal * (1 + gst / 100)).quantize(Decimal("0.01"))
    amount = paths["figure"]
    agreed = amount is not None and amount == paths["items"]
    return {
        "status": "CONVERGED" if agreed else "ABSTAIN",
        "amount": amount if agreed else None,
        "odd_path": None,
        "paths": paths,
    }
