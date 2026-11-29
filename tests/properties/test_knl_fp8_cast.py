"""Hypothesis: the reference meets the spec on arrays the grader never saw."""

import numpy as np
from _support import reference
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp

ref = reference("knl_fp8_cast")
CODES = np.array([c for c in range(256) if c & 0x7F != 0x7F], dtype=np.uint8)
VALUES = ref.fp8_e4m3_to_float32(CODES).astype(np.float64)

in_range = st.floats(-448, 448, allow_nan=False, width=32)
vectors = hnp.arrays(np.float32, st.integers(1, 40), elements=in_range)
any_float = hnp.arrays(np.float32, st.integers(1, 40), elements=st.floats(width=32))


@given(vectors)
def test_encoding_picks_a_nearest_value(x):
    got = ref.fp8_e4m3_to_float32(ref.float32_to_fp8_e4m3(x)).astype(np.float64)
    best = np.abs(x.astype(np.float64)[:, None] - VALUES[None, :]).min(axis=1)
    assert (np.abs(x.astype(np.float64) - got) == best).all()


@given(vectors, vectors)
def test_encoding_is_monotonic(a, b):
    n = min(len(a), len(b))
    lo, hi = np.minimum(a[:n], b[:n]), np.maximum(a[:n], b[:n])
    dlo = ref.fp8_e4m3_to_float32(ref.float32_to_fp8_e4m3(lo))
    dhi = ref.fp8_e4m3_to_float32(ref.float32_to_fp8_e4m3(hi))
    assert (dlo <= dhi).all()


@given(any_float, st.booleans())
def test_encoding_is_idempotent_and_odd(x, saturate):
    codes = ref.float32_to_fp8_e4m3(x, saturate)
    ok = codes & 0x7F != 0x7F  # NaN carries no sign and no value
    again = ref.float32_to_fp8_e4m3(ref.fp8_e4m3_to_float32(codes), saturate)
    assert (again[ok] == codes[ok]).all()
    neg = ref.float32_to_fp8_e4m3(-x, saturate)
    assert ((neg ^ 0x80)[ok] == codes[ok]).all()
    assert (codes[~ok] == 0x7F).all()
    if saturate:
        assert ok[~np.isnan(x)].all()  # only a NaN input gives the NaN code


@given(any_float)
def test_bfloat16_is_a_nearest_neighbour(x):
    bits = ref.float32_to_bfloat16_bits(x)
    back = ref.bfloat16_bits_to_float32(bits)
    nan = np.isnan(x)
    assert (bits[nan] == 0x7FC0).all()
    assert np.isnan(back[nan]).all()
    fin = ~nan & np.isfinite(x) & np.isfinite(back)  # a finite value may round up to infinity
    err = np.abs(back[fin].astype(np.float64) - x[fin].astype(np.float64))
    # error is at most half a step: 2^(e-8) <= |x| * 2^-8 for normals, 2^-134 for subnormals
    bound = np.maximum(np.abs(x[fin].astype(np.float64)) * 2.0**-8, 2.0**-134)
    assert (err <= bound).all()
    assert (
        np.signbit(back[~nan]) == np.signbit(x[~nan])
    ).all()  # NaN is canonical, its sign is dropped


@given(hnp.arrays(np.uint16, st.integers(1, 60), elements=st.integers(0, 65535)))
def test_bfloat16_round_trip_is_identity(bits):
    f = ref.bfloat16_bits_to_float32(bits)
    again = ref.float32_to_bfloat16_bits(f)
    nan = np.isnan(f)
    assert (again[~nan] == bits[~nan]).all()
    assert (again[nan] == 0x7FC0).all()
