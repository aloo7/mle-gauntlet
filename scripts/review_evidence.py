"""Compute the numbers quoted in review/REVIEWS.md and write results/review_evidence.json.

Usage: python scripts/review_evidence.py
"""

from __future__ import annotations

import math

import numpy as np

from gauntlet.report import write_json
from gauntlet.spec import repo_root
from gauntlet.worker import load_module


def accept_rate(p: float, n: int = 200, centre: float = 0.3, tol: float = 0.04) -> float:
    """Exact probability that a Binomial(n, p) rate lands inside the flawed check's window."""
    return sum(
        math.comb(n, x) * p**x * (1 - p) ** (n - x)
        for x in range(n + 1)
        if abs(x / n - centre) < tol
    )


def main() -> None:
    root = repo_root()
    flawed = root / "review" / "flawed"
    ece = load_module(flawed / "rev_wrong_reference" / "reference.py", "_ref").ece
    alt = load_module(flawed / "rev_wrong_reference" / "alternates" / "searchsorted.py", "_alt").ece
    conf, correct = np.array([0.30, 0.35]), np.array([1, 0])

    nuc = load_module(flawed / "rev_loose_top_p" / "reference.py", "_nuc").nucleus
    drop = load_module(
        flawed / "rev_loose_top_p" / "mutants" / "drops_crossing_token.py", "_drop"
    ).nucleus
    probs = np.array([0.5, 0.3, 0.2])

    var = load_module(flawed / "rev_tight_variance" / "reference.py", "_var").variance
    wel = load_module(flawed / "rev_tight_variance" / "alternates" / "welford.py", "_wel").variance
    errors = []
    for s in range(1000):
        x = np.random.default_rng(s).normal(3, 2, size=200)
        errors.append(abs(wel(x) - var(x)) / var(x))

    sd, sd_off = math.sqrt(0.21 / 40000), math.sqrt(2 / 9 / 40000)
    data = {
        "wrong_reference": {
            "conf": conf.tolist(),
            "correct": correct.tolist(),
            "reference_returns": ece(conf, correct),
            "spec_value": alt(conf, correct),
        },
        "loose_top_p": {
            "probs": probs.tolist(),
            "top_p": 0.7,
            "spec_value": nuc(probs, 0.7).tolist(),
            "surviving_mutant_returns": drop(probs, 0.7).tolist(),
        },
        "tight_variance": {
            "correct_solution": "welford",
            "arrays": 1000,
            "share_rejected_at_1e-16": float(np.mean(np.array(errors) > 1e-16)),
            "largest_relative_error": float(max(errors)),
        },
        "flaky_reservoir": {
            "false_alarm_rate_on_a_correct_solution": 1 - accept_rate(0.3),
            "off_by_one_true_rate": 1 / 3,
            "off_by_one_accept_rate": accept_rate(1 / 3),
            "trial_sd_at_200": math.sqrt(0.21 / 200),
            "trial_sd_at_40000": sd,
            "window_0.012_in_sd_at_40000": 0.012 / sd,
            "off_by_one_sd_outside_that_window": (1 / 3 - 0.3 - 0.012) / sd_off,
        },
    }
    write_json(root / "results" / "review_evidence.json", data)
    print((root / "results" / "review_evidence.json").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
