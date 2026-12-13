"""``logit.utils_to_probs`` and ``logit.utils_to_probs_logsums`` in one compiled pass per row.

The plain functions take a block of utilities through some ten NumPy passes: a copy, each row's maximum, the
subtraction, the exponentials, the values at or below EXP_UTIL_MIN zeroed, each row's sum, the division, NaN to
PROB_MIN, the clip. Here the same steps row by row in one loop, on the same values in the same order: the exponential
and the logarithm are the C library's, as NumPy's are for float64 (NumPy's own vector code for them is switched off:
``atgraph._env``); a row's maximum is NumPy's value (a NaN wins; where +0.0 and -0.0 are both the greatest the sign
taken may differ, and it leaves every result's bits as they are: a zero less a zero is a zero, whose exponential is 1,
and any other value less a zero is itself); a row's sum is NumPy's -- from 0.0, its pairwise sum over the row, which
for a row of a C-ordered array of at most 8,192 columns is one pass of ``DOUBLE_pairwise_sum`` (below 8 values in
order; to 128 eight accumulators; above, the halves at a multiple of 8, walked here without recursion). The
probabilities and logsums are the plain functions' bit for bit.

Covered: a float64 array of two dimensions in C order with 1 to 8,192 columns, utilities not yet exponentiated,
with the overflow protection or with zero probabilities allowed.  Anything else, and every block the plain function
would refuse (a row of all zeros where they are not allowed, an infinite sum), goes to the plain function, which
raises its own error.
"""

from __future__ import annotations

import math

import numba as nb
import numpy as np

from .. import logit as _logit

_MIN_EXP = float(_logit.EXP_UTIL_MIN)
_PMIN, _PMAX = float(_logit.PROB_MIN), float(_logit.PROB_MAX)
WIDEST = 8192  # NumPy reduces a longer row in pieces of its buffer's size


@nb.njit(nogil=True, cache=True)
def _block(a, r, lo, n):
    """NumPy's ``DOUBLE_pairwise_sum`` of a[r, lo:lo + n] for n <= 128: one loop from 0 below 8 values, else eight
    accumulators, combined ((0 + 1) + (2 + 3)) + ((4 + 5) + (6 + 7)), then the rest one by one."""
    if n < 8:
        res = 0.0
        for i in range(n):
            res += a[r, lo + i]
        return res
    r0 = a[r, lo]
    r1 = a[r, lo + 1]
    r2 = a[r, lo + 2]
    r3 = a[r, lo + 3]
    r4 = a[r, lo + 4]
    r5 = a[r, lo + 5]
    r6 = a[r, lo + 6]
    r7 = a[r, lo + 7]
    i = 8
    stop = n - (n % 8)
    while i < stop:
        r0 += a[r, lo + i]
        r1 += a[r, lo + i + 1]
        r2 += a[r, lo + i + 2]
        r3 += a[r, lo + i + 3]
        r4 += a[r, lo + i + 4]
        r5 += a[r, lo + i + 5]
        r6 += a[r, lo + i + 6]
        r7 += a[r, lo + i + 7]
        i += 8
    res = ((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7))
    while i < n:
        res += a[r, lo + i]
        i += 1
    return res


@nb.njit(nogil=True, cache=True)
def _pairwise(a, r, n, st_lo, st_n, st_join, vals):
    """NumPy's ``DOUBLE_pairwise_sum`` of the row a[r, :n]: above 128 values the two halves (the first rounded down to
    a multiple of 8) summed apart and added, left + right; the recursion kept on an explicit stack, in its order
    (``st_*``, ``vals``: the caller's scratch)."""
    if n <= 128:
        return _block(a, r, 0, n)
    sp = 1
    vp = 0
    st_lo[0] = 0
    st_n[0] = n
    st_join[0] = 0
    while sp > 0:
        sp -= 1
        at = st_lo[sp]
        m = st_n[sp]
        if st_join[sp] == 1:
            vals[vp - 2] = vals[vp - 2] + vals[vp - 1]
            vp -= 1
        elif m <= 128:
            vals[vp] = _block(a, r, at, m)
            vp += 1
        else:
            n2 = m // 2
            n2 -= n2 % 8
            st_lo[sp] = at
            st_n[sp] = m
            st_join[sp] = 1
            st_lo[sp + 1] = at + n2
            st_n[sp + 1] = m - n2
            st_join[sp + 1] = 0
            st_lo[sp + 2] = at
            st_n[sp + 2] = n2
            st_join[sp + 2] = 0
            sp += 3
    return vals[0]


@nb.njit(nogil=True, cache=True, error_model="numpy")  # a division by zero gives NaN or infinity, as NumPy's does
def _probs(U, shift, zeros, min_exp, pmin, pmax, out, logsums, want):
    """The probabilities of every row of U into ``out`` (and the logsums, with ``want``).  ``shift``: each row's
    maximum subtracted first (the overflow protection); ``zeros``: a row whose sum is zero is allowed.  False where
    the plain function raises (a zero sum not allowed, an infinite sum): the caller hands the block to it."""
    n, m = U.shape
    st_lo = np.empty(128, np.int64)
    st_n = np.empty(128, np.int64)
    st_join = np.empty(128, np.int64)
    vals = np.empty(128)
    for r in range(n):
        mx = 0.0
        if shift:
            # the row's maximum in four lanes (the greatest value is the same in any order), a NaN noted apart
            m0 = -np.inf
            m1 = -np.inf
            m2 = -np.inf
            m3 = -np.inf
            nan = False
            j = 0
            stop = m - (m % 4)
            while j < stop:
                v0 = U[r, j]
                v1 = U[r, j + 1]
                v2 = U[r, j + 2]
                v3 = U[r, j + 3]
                nan = nan or (v0 != v0) or (v1 != v1) or (v2 != v2) or (v3 != v3)
                m0 = v0 if v0 > m0 else m0
                m1 = v1 if v1 > m1 else m1
                m2 = v2 if v2 > m2 else m2
                m3 = v3 if v3 > m3 else m3
                j += 4
            while j < m:
                v0 = U[r, j]
                nan = nan or (v0 != v0)
                m0 = v0 if v0 > m0 else m0
                j += 1
            m0 = m1 if m1 > m0 else m0
            m2 = m3 if m3 > m2 else m2
            mx = np.nan if nan else (m2 if m2 > m0 else m0)
            for j in range(m):
                e = math.exp(U[r, j] - mx)
                if e <= min_exp:
                    e = 0.0
                out[r, j] = e
        else:
            for j in range(m):
                e = math.exp(U[r, j])
                if e <= min_exp:
                    e = 0.0
                out[r, j] = e
        s = 0.0 + _pairwise(out, r, m, st_lo, st_n, st_join, vals)
        if (s == 0.0 and not zeros) or s == np.inf or s == -np.inf:
            return False
        if want:
            ls = -np.inf if s == 0.0 else math.log(s)
            if shift:
                ls = ls + mx
            logsums[r] = ls
        for j in range(m):
            p = out[r, j] / s
            if p != p:
                p = pmin
            if not (p > pmin):
                p = pmin
            if not (p < pmax):
                p = pmax
            out[r, j] = p
    return True


def _covered(arr, exponentiated, allow_zero_probs, overflow_protection):
    return (
        type(arr) is np.ndarray
        and arr.ndim == 2
        and arr.dtype == np.float64
        and arr.flags.c_contiguous
        and arr.flags.aligned
        and arr.shape[0] > 0
        and 0 < arr.shape[1] <= WIDEST
        and not exponentiated
        and (allow_zero_probs or overflow_protection)
    )


def utils_to_probs(utils, exponentiated=False, allow_zero_probs=False, overflow_protection=True):
    """The twin of ``logit.utils_to_probs``."""
    arr = utils.values if hasattr(utils, "values") and not isinstance(utils, np.ndarray) else np.asarray(utils)
    if _covered(arr, exponentiated, allow_zero_probs, overflow_protection):
        out = np.empty(arr.shape)
        none = np.empty(0)
        if _probs(arr, not allow_zero_probs, bool(allow_zero_probs), _MIN_EXP, _PMIN, _PMAX, out, none, False):
            return out
    return _logit.utils_to_probs.plain(utils, exponentiated, allow_zero_probs, overflow_protection)


def utils_to_probs_logsums(utils, allow_zero_probs=False):
    """The twin of ``logit.utils_to_probs_logsums``."""
    arr = utils.values if hasattr(utils, "values") and not isinstance(utils, np.ndarray) else np.asarray(utils)
    if _covered(arr, False, allow_zero_probs, True):
        out = np.empty(arr.shape)
        logsums = np.empty(arr.shape[0])
        if _probs(arr, not allow_zero_probs, bool(allow_zero_probs), _MIN_EXP, _PMIN, _PMAX, out, logsums, True):
            return out, logsums
    return _logit.utils_to_probs_logsums.plain(utils, allow_zero_probs)
