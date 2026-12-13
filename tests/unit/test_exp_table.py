"""``exp_table`` (the exponential of Stage 6's per configuration kernel) and ``tour_rows._p28f`` (#28's
softmax with it): within an ulp of the C library's exponential, the library's own bits outside (-700, 700) and at
NaN and the infinities; the table 2^(i/128) correctly rounded; the softmax within a few ulps of ``_p28u``'s, its zeros
and NaNs ``_p28u``'s; no fused multiply-add in the compiled softmax."""

import math
from decimal import Decimal, localcontext

import numba as nb
import numpy as np
import pytest

from atgraph.expect import exp_table as EX
from atgraph.expect import tour_rows as R


@nb.njit
def _table(x):
    out = np.empty_like(x)
    for i in range(x.shape[0]):
        out[i] = EX.exp_any(x[i])
    return out


@nb.njit
def _library(x):
    out = np.empty_like(x)
    for i in range(x.shape[0]):
        out[i] = math.exp(x[i])
    return out


def test_the_table_is_two_to_i_over_128_correctly_rounded():
    with localcontext() as ctx:
        ctx.prec = 60
        for i in range(EX.N):
            v = Decimal(2) ** (Decimal(i) / EX.N)
            assert EX.H[i] == float(v)
            assert abs(float((v - Decimal(EX.H[i])) / v) - EX.T[i]) < 1e-30
    assert EX.HI * 2**17 == float(Decimal(EX.HI) * 2**17)  # k * HI exact for |k| < 2**17


def test_within_an_ulp_of_the_library():
    rng = np.random.default_rng(0)
    x = np.concatenate(
        [
            np.linspace(-699.999, 699.999, 400_001),
            rng.uniform(-700, 0, 400_000),
            rng.uniform(-1, 1, 200_000),
            -np.abs(rng.normal(size=100_000) * 1e-8),
        ]
    )
    a, b = _table(x), _library(x)
    assert (np.abs(a - b) <= np.spacing(np.abs(b))).all()
    assert (a > 0).all() and np.isfinite(a).all()


@pytest.mark.parametrize(
    "x",
    [
        0.0,
        -0.0,
        1e-300,
        -1e-300,
        5e-324,
        -700.0,
        -700.0000001,
        700.0,
        712.3,
        -708.4,
        -745.2,
        -746.0,
        np.inf,
        -np.inf,
        np.nan,
    ],
)
def test_edges_and_outside_the_range_are_the_library_s_bits(x):
    a, b = _table(np.array([x])), _library(np.array([x]))
    if -700 < x < 700 and x != 0.0:
        assert abs(a[0] - b[0]) <= np.spacing(abs(b[0]))
    else:
        assert a.view(np.int64)[0] == b.view(np.int64)[0]


@pytest.mark.parametrize("seed", range(4))
def test_the_softmax_is_p28u_s_within_a_few_ulps_with_its_zeros_and_nans(seed):
    rng = np.random.default_rng(seed)
    for t in range(400):
        A = int(rng.choice([1, 2, 5, 13, 40, 300, 1128]))
        U = rng.normal(size=A) * rng.choice([0.5, 5, 400])  # 400: rows with arguments below -700
        U[rng.random(A) < 0.2] = -np.inf
        if t % 50 == 0:
            U[0] = np.nan
        if t % 77 == 0:
            U[-1] = np.inf
        c = rng.normal(size=A) * 0.1
        f = rng.random((int(rng.integers(1, 4)), int(rng.integers(1, 4)))) * 40
        P1, P2 = R._p28u(U, c, f, 3.0), R._p28f(U, c, f, 3.0)
        assert np.array_equal(P1 == 0, P2 == 0) and np.array_equal(np.isnan(P1), np.isnan(P2))
        m = (P1 != 0) & ~np.isnan(P1)
        assert (np.abs(P1[m] - P2[m]) <= 8 * np.spacing(P1[m])).all()


def test_no_fused_multiply_add_in_the_compiled_softmax():
    # a dispatcher of its own: code loaded from the cache cannot be inspected
    fresh = nb.njit(nogil=True)(R._p28f.py_func)
    U, c, f = np.zeros(3), np.zeros(3), np.zeros((1, 1))
    fresh(U, c, f, 0.0)
    asm = "\n".join(fresh.inspect_asm().values()).lower()
    assert len(asm) > 10_000 and "mul" in asm
    assert not any(op in asm for op in ("vfmadd", "vfmsub", "vfnmadd", "vfnmsub"))


def test_the_head_takes_the_table_only_when_asked():
    rng = np.random.default_rng(5)
    A = 9
    U, c = rng.normal(size=A) * 3, rng.normal(size=A) * 0.1
    fft = rng.random((6, 6)) * 40
    zL, zF = np.array([0, 2]), np.array([1, 3])
    iL, iF = np.array([0, 1]), np.array([0, 1])
    W1u, W2u = rng.random(2), rng.random(2)
    Prec = np.full(A, 1.0 / A)
    d = rng.integers(0, 10, A)
    period_of = np.ascontiguousarray(np.arange(48) // 2, dtype=np.int64)
    args = (U, c, fft, zL, zF, 3.0, -1, -1, Prec, W1u, W2u, iL, iF, 2, True, d, d, 10, 40, 2, 2, period_of)
    f = fft[zL[:, None], zF[None, :]].astype(np.float64)
    assert np.array_equal(R._head(*args, False)[0].view(np.int64), R._p28u(U, c, f, 3.0).view(np.int64))
    assert np.array_equal(R._head(*args, True)[0].view(np.int64), R._p28f(U, c, f, 3.0).view(np.int64))
