"""mle-gauntlet: ML engineering tasks whose graders are proven against planted bugs."""

from gauntlet.assertions import (
    close,
    exact_equal,
    expect,
    is_array,
    is_number,
    is_tensor,
    median_time,
    peak_bytes,
    raises,
)
from gauntlet.checks import Check, checker, rng, seed_offset

__all__ = [
    "Check",
    "checker",
    "close",
    "exact_equal",
    "expect",
    "is_array",
    "is_number",
    "is_tensor",
    "median_time",
    "peak_bytes",
    "raises",
    "rng",
    "seed_offset",
]

__version__ = "0.1.0"
