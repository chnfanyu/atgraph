"""The compiled probabilities (``atgraph.engine.compiled.probs``): the plain functions' bits for every block they
cover -- at every width around NumPy's summing steps (8, 128, the halves) and up to 8,192 columns, with pads, zeros,
infinities and NaN --, the plain functions' own answer and errors for the rest."""

import numpy as np
import pandas as pd
import pytest

from atgraph.engine import logit, speed
from atgraph.engine.compiled import probs

WIDTHS = [1, 2, 7, 8, 9, 15, 16, 17, 64, 127, 128, 129, 130, 136, 255, 256, 257, 300, 1000, 1023, 2049, 4097, 5922]


def _bits(a):
    return np.ascontiguousarray(a).view(np.int64)


def blocks(seed):
    """Blocks of utilities of many shapes and kinds, each (name, array)."""
    rng = np.random.default_rng(seed)
    for m in WIDTHS + [8191, 8192]:
        n = 1 if m > 5000 else int(rng.integers(1, 6))
        u = rng.normal(size=(n, m)) * 3
        yield f"normal {n}x{m}", u
        v = u.copy()
        v[:, rng.random(m) < 0.3] = -999.0  # a padded sample's cells, unavailable alternatives
        yield f"pads {n}x{m}", v
        w = u * 200  # shifts of hundreds: exponentials at and below the floor, sums of one term
        yield f"wide {n}x{m}", w
    yield "one cell", np.array([[0.25]])
    yield "equal", np.zeros((3, 11))
    yield "zeros of both signs", np.array([[0.0, -0.0, -0.0], [-0.0, -0.0, 0.0]])
    yield "a NaN", np.array([[0.5, np.nan, 1.0], [1.0, 2.0, 3.0]])
    yield "minus infinity", np.array([[-np.inf, 0.5, 1.0], [1.0, -np.inf, 3.0]])
    yield "all minus infinity", np.array([[-np.inf, -np.inf], [0.0, 1.0]])
    yield "plus infinity", np.array([[np.inf, 0.5, 1.0], [1.0, 2.0, 3.0]])
    yield "tiny and huge", np.array([[-745.0, -700.0, 0.0, 5e-324], [700.0, 709.0, -709.0, 1e308]])


@pytest.mark.parametrize("seed", range(3))
def test_the_probabilities_are_the_plain_functions_bits(seed):
    for name, u in blocks(seed):
        before = u.copy()
        with np.errstate(all="ignore"):
            want = logit.utils_to_probs.plain(u)
        got = probs.utils_to_probs(u)
        assert got is not u and np.array_equal(_bits(u), _bits(before)), name  # a new array; the block as it was
        assert got.dtype == want.dtype and got.flags.c_contiguous and np.array_equal(_bits(got), _bits(want)), name
        with np.errstate(all="ignore"):
            want, wsums = logit.utils_to_probs_logsums.plain(u)
        got, gsums = probs.utils_to_probs_logsums(u)
        assert np.array_equal(_bits(got), _bits(want)) and np.array_equal(_bits(gsums), _bits(wsums)), name


@pytest.mark.parametrize("seed", range(3))
def test_with_zero_probabilities_allowed_there_is_no_shift_and_a_zero_row_stays(seed):
    for name, u in blocks(seed):
        u = np.where(np.isposinf(u), 3.0, np.minimum(u, 600.0))  # no infinite sum: that case is the next test's
        u[0] = -999.0 if u.shape[1] > 1 else u[0]  # a row whose exponentials are all zero
        with np.errstate(all="ignore"):
            want = logit.utils_to_probs.plain(u, allow_zero_probs=True)
            want2, wsums = logit.utils_to_probs_logsums.plain(u, allow_zero_probs=True)
        got = probs.utils_to_probs(u, allow_zero_probs=True)
        got2, gsums = probs.utils_to_probs_logsums(u, allow_zero_probs=True)
        assert np.array_equal(_bits(got), _bits(want)), name
        assert np.array_equal(_bits(got2), _bits(want2)) and np.array_equal(_bits(gsums), _bits(wsums)), name
        # the overflow protection is off with zero probabilities allowed, whatever is asked
        again = probs.utils_to_probs(u, allow_zero_probs=True, overflow_protection=False)
        assert np.array_equal(_bits(again), _bits(want)), name


@pytest.mark.parametrize("seed", range(2))
def test_any_width_and_scale_is_the_plain_functions_bits(seed):
    rng = np.random.default_rng(100 + seed)
    for _ in range(150):
        m = int(rng.integers(1, 8193)) if rng.random() < 0.3 else int(rng.integers(1, 700))
        n = int(rng.integers(1, 4))
        u = rng.normal(size=(n, m)) * float(rng.choice([0.01, 1.0, 5.0, 60.0])) + float(rng.normal() * 10)
        if rng.random() < 0.5:
            u[:, rng.random(m) < rng.random()] = -999.0
        zeros = bool(rng.random() < 0.5)
        with np.errstate(all="ignore"):
            want, wsums = logit.utils_to_probs_logsums.plain(u, allow_zero_probs=zeros)
            want1 = logit.utils_to_probs.plain(u, allow_zero_probs=zeros)
        got, gsums = probs.utils_to_probs_logsums(u, allow_zero_probs=zeros)
        assert np.array_equal(_bits(got), _bits(want)) and np.array_equal(_bits(gsums), _bits(wsums)), (n, m, zeros)
        assert np.array_equal(_bits(probs.utils_to_probs(u, allow_zero_probs=zeros)), _bits(want1)), (n, m, zeros)


def test_what_the_plain_function_refuses_is_refused_in_its_words():
    zero = np.array([[-999.0, -999.0], [0.0, 1.0], [-999.0, -999.0]])
    with pytest.raises(ValueError, match="2 choosers have all probabilities zero"):
        probs.utils_to_probs(zero, allow_zero_probs=False, overflow_protection=False)
    nan = np.array([[np.nan, -np.inf], [0.0, 1.0]])  # with the shift a row cannot sum to zero; without it, as above
    assert np.array_equal(_bits(probs.utils_to_probs(nan)), _bits(logit.utils_to_probs.plain(nan)))
    huge = np.array([[0.0, 1.0], [800.0, 1.0]])
    for call in (probs.utils_to_probs, probs.utils_to_probs_logsums):
        with np.errstate(all="ignore"), pytest.raises(ValueError, match="1 choosers have infinite exponentiated"):
            call(huge, allow_zero_probs=True)
    with np.errstate(all="ignore"), pytest.raises(ValueError, match="1 choosers have infinite exponentiated"):
        logit.utils_to_probs.plain(huge, allow_zero_probs=True)


def test_blocks_the_loop_does_not_cover_are_the_plain_functions():
    rng = np.random.default_rng(5)
    u = rng.normal(size=(4, 9))
    cases = [
        np.asfortranarray(u),  # the row sums go another way through a column-ordered array
        u.astype(np.float32),
        u[:, ::2],  # not contiguous
        pd.DataFrame(u),
        pd.DataFrame(np.asfortranarray(u)),
        rng.normal(size=(1, probs.WIDEST + 1)),  # NumPy sums a longer row in pieces
        np.zeros((0, 3)),
    ]
    for a in cases:
        with np.errstate(all="ignore"):
            want = logit.utils_to_probs.plain(a)
        got = probs.utils_to_probs(a)
        assert got.dtype == want.dtype and np.array_equal(_bits(got), _bits(want))
    e = np.exp(u)  # exponentiated already: no shift goes with it
    want = logit.utils_to_probs.plain(e, exponentiated=True, overflow_protection=False)
    got = probs.utils_to_probs(e, exponentiated=True, overflow_protection=False)
    assert np.array_equal(_bits(got), _bits(want))
    plain = logit.utils_to_probs.plain(u, overflow_protection=False)
    assert np.array_equal(_bits(probs.utils_to_probs(u, overflow_protection=False)), _bits(plain))
    assert not probs._covered(u.tolist(), False, False, True) and probs._covered(u, False, False, True)


def test_the_twins_are_declared_and_the_switch_takes_the_plain_code():
    pairs = {(plain, twin) for _mechanism, plain, twin in speed.pairs()}
    assert ("atgraph.engine.logit.utils_to_probs", "atgraph.engine.compiled.probs.utils_to_probs") in pairs
    assert (
        "atgraph.engine.logit.utils_to_probs_logsums",
        "atgraph.engine.compiled.probs.utils_to_probs_logsums",
    ) in pairs
    u = np.random.default_rng(1).normal(size=(3, 300))
    with speed.switched("on"):
        fast = logit.utils_to_probs(u)
    with speed.switched("off"):
        slow = logit.utils_to_probs(u)
    assert np.array_equal(_bits(fast), _bits(slow))
