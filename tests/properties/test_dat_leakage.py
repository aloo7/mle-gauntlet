"""Properties of exact similarity and fold-local leakage evidence."""

from fractions import Fraction

from _support import reference
from hypothesis import given
from hypothesis import strategies as st

ref = reference("dat_leakage")


def row(text="", target=0, fold=0, **features):
    return {
        "text": text,
        "keys": {},
        "time": None,
        "target": target,
        "fold": fold,
        "features": features,
    }


@given(st.text("abc", max_size=12), st.text("abc", max_size=12), st.integers(1, 4))
def test_shingle_boundary_is_exact(a, b, k):
    left = {a[i : i + k] for i in range(len(a) - k + 1)}
    right = {b[i : i + k] for i in range(len(b) - k + 1)}
    if a != b and left & right:
        score = Fraction(len(left & right), len(left | right))
        out = ref.audit_leakage([row(a)], [row(b)], shingle_size=k, similarity=score)
        assert out["near"] == [(0, 0, score)]
        if score < 1:
            strict = (1 + score) / 2
            assert (
                ref.audit_leakage([row(a)], [row(b)], shingle_size=k, similarity=strict)["near"]
                == []
            )


@given(st.lists(st.tuples(st.integers(-4, 4), st.booleans()), max_size=24))
def test_unique_categories_never_rank_within_fold(flags):
    train = [
        row(str(i), int(label), fold, serial=f"serial-{i}") for i, (fold, label) in enumerate(flags)
    ]
    assert ref.audit_leakage(train, [], categorical=("serial",))["targets"] == []


@given(st.lists(st.tuples(st.integers(-6, 6), st.booleans()), min_size=2, max_size=24))
def test_numeric_inversion_reflects_raw_auc(values):
    train = [row(target=int(label), value=value, inverse=-value) for value, label in values]
    flags = ref.audit_leakage(
        train, [], numeric=("value", "inverse"), target_auc=Fraction(501, 1000)
    )["targets"]
    if flags:
        assert [name for name, _, _ in flags] == ["inverse", "value"]
        assert flags[0][2] + flags[1][2] == 1
