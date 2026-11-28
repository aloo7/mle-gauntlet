"""The audit must flag every deliberately broken task, for the right reason."""

from __future__ import annotations

import pytest

from gauntlet.audit import audit_task
from gauntlet.spec import discover, repo_root

EXPECTED = {
    "rev_loose_top_p": {"surviving-mutant"},
    "rev_tight_variance": {"correct-solution-fails", "tolerance-below-precision"},
    "rev_hidden_requirement": {"spec-mismatch", "correct-solution-fails"},
    "rev_flaky_reservoir": {"unseeded-randomness"},
    "rev_wrong_reference": {"seed-sweep"},
}
FLAWED = discover(repo_root() / "review" / "flawed")


def test_the_list_is_complete():
    assert {t.id for t in FLAWED} == set(EXPECTED)


@pytest.mark.parametrize("task", FLAWED, ids=lambda t: t.id)
def test_flaw_is_detected(task):
    found = {f.detector for f in audit_task(task) if f.severity == "error"}
    assert EXPECTED[task.id] <= found
