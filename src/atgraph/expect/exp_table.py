"""An exponential in plain IEEE double operations, for the kernel of Stage 6's per configuration call: no
library call, no fused multiply-add, the same bits at every vector width; within an ulp or so of the C library's.

exp(x) = 2^(k/N) exp(r) with N = 128, k = round(x N / ln 2) and r = x - k ln2 / N (ln2 / N in two parts, the first
of 36 bits, so that k times it is exact), exp(r) - 1 by its Taylor terms to r^5 (|r| <= ln2/256: the next term is
below 6e-19), 2^(i/N) from a table of 128 doubles with their relative tails, 2^(k div N) put into the exponent field
by an integer addition.  The table is made with Python's decimal arithmetic at 80 digits when the module is loaded,
the same numbers on every machine.  For -700 < x < 700 only (the result a normal number); every other argument,
NaN included, is the C library's (``math.exp``), as the plain code's.
"""

from __future__ import annotations

import math
from decimal import Decimal, localcontext

import numba as nb
import numpy as np

N = 128
with localcontext() as _ctx:
    _ctx.prec = 80
    _LN2 = Decimal(2).ln()
    INV = float(Decimal(N) / _LN2)
    _hi = _LN2 / N
    _m, _e = math.frexp(float(_hi))
    HI = math.ldexp(math.floor(_m * 2**36), _e - 36)  # ln2/N to 36 significant bits: k * HI is exact for |k| < 2**17
    LO = float(_hi - Decimal(HI))
    H = np.empty(N)
    T = np.empty(N)
    for _i in range(N):
        _v = Decimal(2) ** (Decimal(_i) / N)
        H[_i] = float(_v)
        T[_i] = float((_v - Decimal(float(_v))) / Decimal(float(_v)))
HB = H.view(np.int64).copy()  # the table's values as their bits: a power of two goes into the exponent field
C2, C3, C4, C5 = 0.5, 1.0 / 6.0, 1.0 / 24.0, 1.0 / 120.0
SHIFT = 6755399441055744.0  # 1.5 * 2**52: adding and subtracting it rounds to the nearest integer (ties to even)
LIMIT = 700.0


@nb.njit(nogil=True, cache=True, inline="always")
def exp_in_range(x):
    """exp(x) for -700 < x < 700, by the table; no test (the caller has made it)."""
    z = x * INV
    kd = (z + SHIFT) - SHIFT
    k = np.int64(kd)
    r = (x - kd * HI) - kd * LO
    i = k & 127
    e = k >> 7
    r2 = r * r
    tmp = T[i] + r + r2 * (C2 + r * C3) + r2 * r2 * (C4 + r * C5)
    s = np.int64(HB[i] + (e << 52)).view(np.float64)
    return s + s * tmp


@nb.njit(nogil=True, cache=True, inline="always")
def exp_any(x):
    """exp(x): by the table for -700 < x < 700, else the C library's (NaN, infinities, results outside the normals)."""
    if x > -LIMIT and x < LIMIT:
        return exp_in_range(x)
    return math.exp(x)
