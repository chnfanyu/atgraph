"""The pattern laws of trip departure choice (#29) in one compiled pass per row.

``Law29.patterns_vec_batch`` makes, per group of keys (m side trips, leg duration D), each row's utilities in
ActivitySim's pattern order (``_pick``: U0, or Upen past the row's reference duration; two side trips summed), pads
them to the row's width with -999 and runs ``_probs_in_place`` (the row's maximum subtracted, the floor, the
exponentials, those at or below EXP_UTIL_MIN zeroed, the row's sum, the division, NaN to PROB_MIN, the clip) over
blocks of rows.  Here the same steps row by row in one compiled loop, on the same values in the same order: the row's
sum is NumPy's (``0 +`` its pairwise sum over the padded row, walked without recursion), the maximum NumPy's (a NaN
propagates; the sign of a zero maximum leaves every result's bits as they are).  The laws are the batch's bit for
bit.
"""

from __future__ import annotations

import numba as nb
import numpy as np

from atgraph.engine import logit as _logit

from . import base as B

_FLOOR = float(B._EXP_FLOOR)
_MIN_EXP = float(_logit.EXP_UTIL_MIN)
_PMIN, _PMAX = float(_logit.PROB_MIN), float(_logit.PROB_MAX)
_PAD = float(B.PAD)


@nb.njit(cache=True)
def _leaf(a, lo, n, nz):
    """NumPy's pairwise sum of a[lo:lo + n] for n <= 128 (``DOUBLE_pairwise_sum``: below 8 in order; else eight
    accumulators, combined in pairs, the rest in order), the elements from ``nz`` on +0.0 (not read: the caller does
    not write them): adding +0.0 leaves every partial sum as it is (each is >= +0.0), so those additions are skipped
    and the accumulators they would start hold +0.0."""
    if lo >= nz:
        return 0.0
    stop = nz - lo
    if n < 8:
        res = 0.0
        for i in range(min(n, stop)):
            res += a[lo + i]
        return res
    r0 = a[lo] if 0 < stop else 0.0
    r1 = a[lo + 1] if 1 < stop else 0.0
    r2 = a[lo + 2] if 2 < stop else 0.0
    r3 = a[lo + 3] if 3 < stop else 0.0
    r4 = a[lo + 4] if 4 < stop else 0.0
    r5 = a[lo + 5] if 5 < stop else 0.0
    r6 = a[lo + 6] if 6 < stop else 0.0
    r7 = a[lo + 7] if 7 < stop else 0.0
    i = 8
    m = n - (n % 8)
    while i < m and i + 8 <= stop:
        r0 += a[lo + i]
        r1 += a[lo + i + 1]
        r2 += a[lo + i + 2]
        r3 += a[lo + i + 3]
        r4 += a[lo + i + 4]
        r5 += a[lo + i + 5]
        r6 += a[lo + i + 6]
        r7 += a[lo + i + 7]
        i += 8
    if i < m and i < stop:  # a block of 8 that ``nz`` cuts: its elements past nz add +0.0
        k = stop - i
        r0 += a[lo + i]
        if k > 1:
            r1 += a[lo + i + 1]
        if k > 2:
            r2 += a[lo + i + 2]
        if k > 3:
            r3 += a[lo + i + 3]
        if k > 4:
            r4 += a[lo + i + 4]
        if k > 5:
            r5 += a[lo + i + 5]
        if k > 6:
            r6 += a[lo + i + 6]
    res = ((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7))
    i = m
    while i < n and i < stop:
        res += a[lo + i]
        i += 1
    return res


@nb.njit(cache=True)
def _pairwise(a, lo, n, nz, st_lo, st_n, st_s, vals):
    """NumPy's pairwise sum of a[lo:lo + n] (a[nz:] +0.0): above 128 the halves at a multiple of 8, left + right --
    the recursion walked with an explicit stack (``st_*``, ``vals``: the caller's scratch; a recursive njit function
    loaded from numba's cache in another process calls a stale address).  A half wholly past ``nz`` sums to +0.0 and
    adding it leaves the other half's sum as it is."""
    if n <= 128:
        return _leaf(a, lo, n, nz)
    st_lo[0] = lo
    st_n[0] = n
    st_s[0] = 0
    sp = 1
    vp = 0
    while sp > 0:
        k = sp - 1
        cl = st_lo[k]
        cn = st_n[k]
        if cn <= 128 or cl >= nz:
            vals[vp] = _leaf(a, cl, cn, nz) if cl < nz else 0.0
            vp += 1
            sp -= 1
            continue
        n2 = cn // 2
        n2 -= n2 % 8
        s = st_s[k]
        if s == 0:
            st_s[k] = 1
            st_lo[sp] = cl
            st_n[sp] = n2
            st_s[sp] = 0
            sp += 1
        elif s == 1:
            st_s[k] = 2
            st_lo[sp] = cl + n2
            st_n[sp] = cn - n2
            st_s[sp] = 0
            sp += 1
        else:
            vals[vp - 2] = vals[vp - 2] + vals[vp - 1]
            vp -= 1
            sp -= 1
    return vals[0]


@nb.njit(cache=True)
def _laws(U0, Upen, width, rows, firsts, refs, widths, a, b, two, order, floor, min_exp, pmin, pmax, pad, W, err):
    R = rows.shape[0]
    n = a.shape[0]
    wmax = n
    for r in range(R):
        if widths[r] > wmax:
            wmax = widths[r]
    buf = np.empty(wmax)
    st_lo = np.empty(128, np.int64)
    st_n = np.empty(128, np.int64)
    st_s = np.empty(128, np.int64)
    vals = np.empty(128)
    for r in range(R):
        wd = widths[r]
        ref = refs[r]
        base = rows[r] * width
        for j in range(n):
            c = a[j]
            if two:
                fb = firsts[r] * width
                u1 = Upen[fb + c] if c > ref else U0[fb + c]
                c2 = b[j]
                u2 = Upen[base + c2] if c2 > ref else U0[base + c2]
                buf[j] = u1 + u2
            else:
                buf[j] = Upen[base + c] if c > ref else U0[base + c]
        mx = buf[0]
        nan = mx != mx
        for j in range(1, n):
            v = buf[j]
            if v != v:
                nan = True
            elif v > mx:
                mx = v
        if wd > n and pad > mx:
            mx = pad  # the padding: the row's maximum when every utility is below it
        if nan:
            mx = np.nan
        for j in range(n):
            v = buf[j] - mx
            if v < floor:
                v = 0.0  # exp(floor) <= EXP_UTIL_MIN: zeroed as the batch zeroes it
            else:
                v = np.exp(v)
                if v <= min_exp:
                    v = 0.0
            buf[j] = v
        nz = n
        if wd > n:
            v = pad - mx
            if v < floor or v != v:
                pv = 0.0 if v == v else v
            else:
                pv = np.exp(v)
                if pv <= min_exp:
                    pv = 0.0
            if pv != 0.0:
                for j in range(n, wd):
                    buf[j] = pv
                nz = wd
        s = 0.0 + _pairwise(buf, 0, wd, nz, st_lo, st_n, st_s, vals)
        if s == 0.0:
            err[0] += 1
        if np.isinf(s):
            err[1] += 1
        for j in range(n):
            p = buf[j] / s
            if p != p:
                p = pmin
            if p < pmin:
                p = pmin
            if p > pmax:
                p = pmax
            W[r, order[j]] = p


def patterns_vec_batch(self, sh, requests):
    """``Law29.patterns_vec_batch`` (its groups, rows, references and widths as it makes them) with ``_laws``."""
    U0, Upen, width = self._flat(sh)
    if U0.dtype != np.float64 or Upen.dtype != np.float64:
        return B.Law29.patterns_vec_batch.plain(self, sh, requests)
    out = [[None] * len(r.keys) for r in requests]
    groups = {}
    for i, r in enumerate(requests):
        last = np.asarray(r.last_rows, dtype=np.int64)
        m = len(r.mid_rows) + 1
        if m > 2:
            raise ValueError("#29: a leg with more than two side trips")
        leg = int(sh.leg_row[last[0]])
        first = int(r.mid_rows[0]) if m == 2 else -1
        for j, (D, ref) in enumerate(r.keys):
            groups.setdefault((m, int(D)), []).append((i, j, last, first, int(ref), leg))
    for (m, D), members in groups.items():
        names, pats, order = self._activitysim_order(D, m)
        n = len(names)
        sizes = np.array([len(x[2]) for x in members], dtype=np.int64)
        rows = np.ascontiguousarray(np.concatenate([x[2] for x in members]), dtype=np.int64)
        refs = np.repeat(np.array([x[4] for x in members], dtype=np.int64), sizes)
        firsts = (
            np.repeat(np.array([x[3] for x in members], dtype=np.int64), sizes) if m == 2 else np.zeros(1, np.int64)
        )
        legs = np.array([x[5] for x in members], dtype=np.int64)
        widths = np.ascontiguousarray(np.repeat(np.maximum(self.width_others[legs], n), sizes), dtype=np.int64)
        a = np.ascontiguousarray(pats[order, 0], dtype=np.int64)
        b = np.ascontiguousarray(pats[order, 1], dtype=np.int64) if m == 2 else a
        W = np.empty((len(rows), n))
        err = np.zeros(2, np.int64)
        _laws(
            U0,
            Upen,
            int(width),
            rows,
            firsts,
            refs,
            widths,
            a,
            b,
            m == 2,
            np.ascontiguousarray(order, dtype=np.int64),
            _FLOOR,
            _MIN_EXP,
            _PMIN,
            _PMAX,
            _PAD,
            W,
            err,
        )
        if err[0]:
            raise ValueError(f"{int(err[0])} choosers have all probabilities zero")
        if err[1]:
            raise ValueError(f"{int(err[1])} choosers have infinite exponentiated utilities")
        at = np.r_[0, np.cumsum(sizes)]
        for k, x in enumerate(members):
            out[x[0]][x[1]] = (pats, W[at[k] : at[k + 1]])
    return out
