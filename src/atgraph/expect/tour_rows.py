"""A tour's rows of the expected tables in three compiled calls: the faster twins of ``laststop.tour_expansion_fast_g``
(stage 3: each leg's last stop over its candidates) and ``twostop.tour_expansion_paths_g`` (stage 4: a two-stop leg
over its paths).  Those two functions are the plain code and say what the rows are; this module computes the same
rows, bit for bit, with less work per tour.  Stage 6's ``joint.tour_joint_g`` (every #24 configuration of a tour in
one expansion) makes, per configuration, the lines of the stage 4 expansion up to the inbound first trip: its twin
here (``tour_joint_g``) makes each configuration in one compiled call (``_config_x``: ``_head``, both legs' keys and
sums by law, the inbound first trip's rows) from the same kernels, the leg variants' arrays made once per tour.

The plain code makes a tour's rows with some fifty small NumPy operations -- #28's probabilities for every pair of the
candidate zones the legs read, the weights Q1 and Q2 of #28's alternatives, the alternatives with any mass, and then,
trip by trip, the period marginals summed over the candidates and turned into rows -- and with tours of a few trips
those calls, not the arithmetic, take the time.  Here a tour takes:

    _head   #28 per pair of zones (``_p28u``), the drawn pair given the step's own probabilities; Q1 and Q2; the
            alternatives with any mass (idx); each kept alternative's periods of the outbound last and the inbound
            first trip (the cells where the legs meet)
    (the legs' laws and marginals: the plain code's own functions, ``laststop._leg_vec_prepare`` / ``_leg_vec_finish``
    / ``_leg_contracted``, called with the same arguments; their laws are asked for through the generator, as the
    plain code asks)
    _rows   every trip's rows in the plain code's order: the trips in turn, within a trip the candidates (or the paths)
            in turn, within a candidate the cells row-major

The same bits.  Every sum runs in the order of the NumPy operation it replaces, each product and sum rounded on its
own (numba without fastmath: no fused multiply-add, no reassociation):
  * ``e.sum(axis=2)`` in #28's softmax: NumPy's pairwise sum (``_pairwise``; eight accumulators up to 128 values,
    halves above, the reduction's buffer of 8192 values a block);
  * the einsums over candidates or zones (Q1, Q2, a trip's marginals over the candidates): from 0, the terms in index
    order -- NumPy's loop for these operands, the summed axis outside the contiguous one;
  * ``np.add.at`` (the cells of the pair where the legs meet, stage 3): from 0, the terms in order;
  * ``np.add.reduceat`` (``laststop._cell_sums``, stage 4): per cell its first term plus the pairwise sum of the rest;
  * ``np.bincount`` with weights and the products of weights: as NumPy computes them, or by NumPy itself.
Two cases NumPy computes otherwise go to NumPy: a tour whose #28 has one alternative (the einsums then sum along the
contiguous axis, in an unrolled order of their own) goes to the plain code whole; the one einsum whose operand NumPy
hands over in column order (stage 4's inbound first trip that does not move but carries parking) is computed by NumPy
from the same arrays, and so are Stage 6's rows of an inbound first trip that does not move, carries parking and has
one kept alternative over more than one path.  The tests compare the twins with the plain code on the 36-zone
example.
"""

from __future__ import annotations

import dataclasses
import math

import numba as nb
import numpy as np

from atgraph.engine import speed

from . import dp as DP
from . import exp_table as EX
from . import inputs as I
from . import laststop as L
from . import twostop as TS

_PERIOD_OF = np.ascontiguousarray(np.asarray(I._PERIOD_OF), dtype=np.int64)
_ONE = np.ones(1)
_NONE = np.zeros(0, dtype=np.int64)


# ---------------------------------------------------------------- the stable order of integer codes


@nb.njit(nogil=True, cache=True)
def _order(code):
    """The stable ascending order of int64 codes, ``np.argsort(code, kind="mergesort")``'s -- there is one such order,
    however it is found: up to 16 codes by insertion (a code moves before the greater ones only); else by counting
    passes over the digits of code - min from the lowest, each pass keeping the order it is given among equal digits
    (a digit of about log2(n) bits, 4 to 11); the sort itself where that would take more than four passes."""
    n = code.shape[0]
    if n <= 16:
        order = np.empty(n, np.int64)
        for i in range(n):
            x = code[i]
            j = i
            while j > 0 and code[order[j - 1]] > x:
                order[j] = order[j - 1]
                j -= 1
            order[j] = i
        return order
    lo = code[0]
    hi = code[0]
    for i in range(1, n):
        x = code[i]
        if x < lo:
            lo = x
        if x > hi:
            hi = x
    span = hi - lo
    if span < 0:  # wider than an int64 holds
        return np.argsort(code, kind="mergesort")
    bits = 0
    while bits < 63 and (span >> bits) > 0:
        bits += 1
    b = 4
    while b < 11 and (1 << b) < n:
        b += 1
    passes = (bits + b - 1) // b
    if passes > 4:
        return np.argsort(code, kind="mergesort")
    order = np.empty(n, np.int64)
    for i in range(n):
        order[i] = i
    other = np.empty(n, np.int64)
    size = 1 << b
    mask = size - 1
    count = np.empty(size + 1, np.int64)
    shift = 0
    for _ in range(passes):
        for d in range(size + 1):
            count[d] = 0
        for i in range(n):
            count[(((code[i] - lo) >> shift) & mask) + 1] += 1
        for d in range(size):
            count[d + 1] += count[d]
        for j in range(n):
            i = order[j]
            d = ((code[i] - lo) >> shift) & mask
            other[count[d]] = i
            count[d] += 1
        order, other = other, order
        shift += b
    return order


# ---------------------------------------------------------------- NumPy's pairwise sum and #28's probabilities


@nb.njit(nogil=True, cache=True)
def _block(a, lo, n):
    """NumPy's ``DOUBLE_pairwise_sum`` of a[lo:lo + n] for n <= 128: one loop from 0 below 8 values, else eight
    accumulators, combined ((0 + 1) + (2 + 3)) + ((4 + 5) + (6 + 7)), then the rest one by one."""
    if n < 8:
        res = 0.0
        for i in range(n):
            res += a[lo + i]
        return res
    r0 = a[lo]
    r1 = a[lo + 1]
    r2 = a[lo + 2]
    r3 = a[lo + 3]
    r4 = a[lo + 4]
    r5 = a[lo + 5]
    r6 = a[lo + 6]
    r7 = a[lo + 7]
    i = 8
    stop = n - (n % 8)
    while i < stop:
        r0 += a[lo + i]
        r1 += a[lo + i + 1]
        r2 += a[lo + i + 2]
        r3 += a[lo + i + 3]
        r4 += a[lo + i + 4]
        r5 += a[lo + i + 5]
        r6 += a[lo + i + 6]
        r7 += a[lo + i + 7]
        i += 8
    res = ((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7))
    while i < n:
        res += a[lo + i]
        i += 1
    return res


@nb.njit(nogil=True, cache=True)
def _pairwise(a, lo, n):
    """NumPy's ``DOUBLE_pairwise_sum`` of a[lo:lo + n]: above 128 values the two halves (the first rounded down to a
    multiple of 8) summed apart and added, left + right; the recursion kept on an explicit stack, in its order."""
    if n <= 128:
        return _block(a, lo, n)
    st_lo = np.empty(128, np.int64)
    st_n = np.empty(128, np.int64)
    st_join = np.empty(128, np.int64)
    vals = np.empty(128)
    sp = 1
    vp = 0
    st_lo[0] = lo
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
            vals[vp] = _block(a, at, m)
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


@nb.njit(nogil=True, cache=True)
def _p28u(U, c, f, f0):
    """#28's probabilities for every pair of zones (zl, m): the softmax over the alternatives of
    U[a] + c[a] * (f[zl, m] - f0), as the plain code's NumPy lines compute it -- the maximum (NaN wins), libm's exp,
    the sum from 0 in NumPy's pairwise order a block of 8192 values at a time, the division."""
    nl, nf = f.shape
    na = U.shape[0]
    out = np.empty((nl, nf, na))
    row = np.empty(na)
    e = np.empty(na)
    for zl in range(nl):
        for m in range(nf):
            d = f[zl, m] - f0
            for a in range(na):
                row[a] = U[a] + c[a] * d
            mx = row[0]
            for a in range(1, na):
                v = row[a]
                if mx == mx and (v > mx or v != v):
                    mx = v
            for a in range(na):
                e[a] = math.exp(row[a] - mx)
            s = 0.0
            for lo in range(0, na, 8192):
                s = s + _pairwise(e, lo, min(8192, na - lo))
            for a in range(na):
                out[zl, m, a] = e[a] / s
    return out


@nb.njit(nogil=True, cache=True)
def _p28f(U, c, f, f0):
    """``_p28u`` with the exponentials of ``exp_table`` (Stage 6's per configuration kernel): the same row, the
    same maximum (NaN wins), the same pairwise sums a block of 8192 values at a time, the same division.  A row whose
    every argument (a utility less the row's maximum) is above -700 takes the table's exponential with no test in its
    loop; any other row takes it argument by argument, the C library's outside (-700, 700) -- NaN and the infinities as
    the plain code's.  Each probability within a few ulps of ``_p28u``'s; its zeros are ``_p28u``'s (the table's
    results are normal numbers, the library makes the rest)."""
    nl, nf = f.shape
    na = U.shape[0]
    out = np.empty((nl, nf, na))
    row = np.empty(na)
    e = np.empty(na)
    for zl in range(nl):
        for m in range(nf):
            d = f[zl, m] - f0
            for a in range(na):
                row[a] = U[a] + c[a] * d
            mx = row[0]
            for a in range(1, na):
                v = row[a]
                if mx == mx and (v > mx or v != v):
                    mx = v
            inside = True
            for a in range(na):
                x = row[a] - mx
                row[a] = x
                if not (x > -EX.LIMIT):
                    inside = False
            if inside:
                for a in range(na):
                    e[a] = EX.exp_in_range(row[a])
            else:
                for a in range(na):
                    e[a] = EX.exp_any(row[a])
            s = 0.0
            for lo in range(0, na, 8192):
                s = s + _pairwise(e, lo, min(8192, na - lo))
            for a in range(na):
                out[zl, m, a] = e[a] / s
    return out


# ---------------------------------------------------------------- per tour: #28, Q1, Q2, the alternatives kept


@nb.njit(nogil=True, cache=True)
def _head(
    U, c, fft, zL, zF, f0, hl, hf, Prec, W1u, W2u, iL, iF, X2, dep, d_ob, d_ib, start, end, n_o, n_i, period_of, fast
):
    """#28 for every pair (zl, m) of the zones the legs read (zL outbound, zF inbound: rows of the skims), the drawn
    pair (hl, hf; -1: none) set to the step's own probabilities ``Prec``; Q1 and Q2.  With ``dep`` (the inbound zone
    moves too): R1[zl, a] = sum over m of P[zl, m, a] W2u[m] and R2[m, a] = sum over zl of P[zl, m, a] W1u[zl], each
    sum from 0 in index order (NumPy's einsums "lfa,f->la" and "lfa,l->fa"), and Q1 = R1[iL], Q2 = R2[iF]; without:
    Q1 = P[iL, 0] and every row of Q2 the sum over zl of P[zl, 0, a] W1u[zl] ("la,l->a").  Returns (P, Q2, idx -- the
    alternatives where Q1 or Q2 has mass --, Q1 and Q2 on them, and each kept alternative's periods of the outbound
    last and the inbound first trip, as ``laststop._cross_labels`` makes them)."""
    nday = period_of.shape[0]  # the model's periods in a day: the period table has one entry per period
    nL, nF, A = zL.shape[0], zF.shape[0], U.shape[0]
    f = np.empty((nL, nF))
    for zl in range(nL):
        for m in range(nF):
            f[zl, m] = fft[zL[zl], zF[m]]
    P = _p28f(U, c, f, f0) if fast else _p28u(U, c, f, f0)  # fast: Stage 6's per configuration kernel only
    if hl >= 0 and hf >= 0:
        for a in range(A):
            P[hl, hf, a] = Prec[a]
    X1 = iL.shape[0]
    Q1 = np.empty((X1, A))
    Q2 = np.empty((X2, A))
    if dep:
        R1 = np.zeros((nL, A))
        R2 = np.zeros((nF, A))
        for zl in range(nL):
            for m in range(nF):
                w1 = W1u[zl]
                w2 = W2u[m]
                for a in range(A):
                    p = P[zl, m, a]
                    R1[zl, a] += p * w2
                    R2[m, a] += p * w1
        for x in range(X1):
            for a in range(A):
                Q1[x, a] = R1[iL[x], a]
        for y in range(X2):
            for a in range(A):
                Q2[y, a] = R2[iF[y], a]
    else:
        r2 = np.zeros(A)
        for zl in range(nL):
            w1 = W1u[zl]
            for a in range(A):
                r2[a] += P[zl, 0, a] * w1
        for x in range(X1):
            for a in range(A):
                Q1[x, a] = P[iL[x], 0, a]
        for y in range(X2):
            for a in range(A):
                Q2[y, a] = r2[a]
    # the alternatives with any mass (every term is >= 0: a sum is 0 only if all its terms are)
    keep = np.empty(A, np.int64)
    nk = 0
    for a in range(A):
        hit = False
        for x in range(X1):
            if Q1[x, a] > 0.0:
                hit = True
                break
        if not hit:
            for y in range(X2):
                if Q2[y, a] > 0.0:
                    hit = True
                    break
        if hit:
            keep[nk] = a
            nk += 1
    idx = keep[:nk].copy()
    q1 = np.empty((X1, nk))
    q2 = np.empty((X2, nk))
    c0 = np.empty(nk, np.int64)
    c1 = np.empty(nk, np.int64)
    for j in range(nk):
        a = idx[j]
        for x in range(X1):
            q1[x, j] = Q1[x, a]
        for y in range(X2):
            q2[y, j] = Q2[y, a]
        t0 = start + d_ob[a] if n_o > 1 else start
        t1 = end - d_ib[a] if n_i > 1 else end
        c0[j] = period_of[((t0 % nday) + nday) % nday]
        c1[j] = period_of[((t1 % nday) + nday) % nday]
    return P, Q2, idx, q1, q2, c0, c1


# ---------------------------------------------------------------- per tour: the rows, trip by trip


@nb.njit(nogil=True, cache=True)
def _used(o_pos, o_prev, o_j, o_k, o_v, m):
    """The first m rows of the output buffers as arrays of their own.  A slice would keep its whole buffer alive, and
    the rows of every tour of a world are held until ``expansion`` joins them: the buffers are sized for the most a
    tour can emit, often many times what it does (with slices, a full region's shards ran out of memory)."""
    return o_pos[:m].copy(), o_prev[:m].copy(), o_j[:m].copy(), o_k[:m].copy(), o_v[:m].copy()


@nb.njit(nogil=True, cache=True)
def _put(o_pos, o_prev, o_j, o_k, o_v, n, me, prev, j, k, v):
    o_pos[n] = me
    o_prev[n] = prev
    o_j[n] = j
    o_k[n] = k
    o_v[n] = v
    return n + 1


@nb.njit(nogil=True, cache=True)
def _cells_of(q, cell, ncell, out):
    """``laststop._cell_sums`` of one row: out[cell] = the first term of the cell plus NumPy's pairwise sum of its
    other terms, the terms in their order (``np.add.reduceat``); cells without a term stay 0."""
    A = q.shape[0]
    buf = np.empty(A)
    for cc in range(ncell):
        out[cc] = 0.0
    seen = np.zeros(ncell, np.bool_)
    for a in range(A):
        cc = cell[a]
        if seen[cc]:
            continue
        seen[cc] = True
        n = 0
        for b in range(a + 1, A):
            if cell[b] == cc:
                buf[n] = q[b]
                n += 1
        out[cc] = q[a] + _pairwise(buf, 0, n) if n else q[a]


@nb.njit(nogil=True, cache=True)
def _rows_fast(
    pos,
    n_o,
    n_i,
    has1,
    has2,
    dep2,
    vin1,
    vout1,
    vin2,
    vout2,
    W1,
    W2,
    MOs,
    MOp,
    MIs,
    MIp,
    P,
    idx,
    c0,
    c1,
    q2,
    has_park,
    npark,
    K,
):
    """``laststop.tour_expansion_fast_g``'s emission (its batched paths, the plain code's order): the inbound first trip
    over every (r1, r2) when the outbound last trip has parking options; a trip that does not move, its marginals
    summed over the leg's candidates; a trip that moves (into or out of a leg's last stop), each candidate's."""
    n = n_o + n_i
    KK = K * K
    X1, X2, nk = W1.shape[0], W2.shape[0], idx.shape[0]
    size = 0  # the most each trip can emit: X1 x X2 pairs of cells for the inbound first trip over every (r1, r2)
    for i in range(n):
        if i == n_o and n_o >= 2 and has1 and has_park[pos[n_o - 1]]:
            size += X1 * X2 * KK
        else:
            size += (X1 if i < n_o else X2) * KK + K
    o_pos = np.empty(size, np.int64)
    o_prev = np.empty(size, np.int64)
    o_j = np.empty(size, np.int64)
    o_k = np.empty(size, np.int64)
    o_v = np.empty(size)
    m = 0
    single = np.empty(K)
    pair = np.empty(KK)
    pp = np.empty(KK)
    for i in range(n):
        ob = i < n_o
        li = i if ob else i - n_o
        if i == n_o and n_o >= 2 and has1 and has_park[pos[n_o - 1]]:
            for x1 in range(X1):
                pv = vout1[x1]
                for x2 in range(X2):
                    me = vin2[x2] if (has2 and n_i == 2) else pos[i]
                    col = x2 if dep2 else 0
                    for cc in range(KK):
                        pair[cc] = 0.0
                    for jj in range(nk):
                        pair[c0[jj] * K + c1[jj]] += P[x1, col, idx[jj]]
                    w = W1[x1] * W2[x2]
                    for cc in range(KK):
                        if pair[cc] > 0:
                            m = _put(o_pos, o_prev, o_j, o_k, o_v, m, me, pv, cc // K, cc % K, pair[cc] * w)
            continue
        X = X1 if ob else X2
        W = W1 if ob else W2
        Ms = MOs if ob else MIs
        Mp = MOp if ob else MIp
        has = has1 if ob else has2
        nl = n_o if ob else n_i
        lo = 0 if ob else n_o
        kind = 0  # 0: the trip does not move; 1: into the leg's last stop; 2: out of it
        if has and i == lo + nl - 2:
            kind = 1
        elif has and i == lo + nl - 1:
            kind = 2
        if kind == 0:
            r = pos[i]
            carry = i > 0 and has_park[r - 1] and npark[r - 1] > 0
            for k in range(K):
                s = 0.0
                for x in range(X):
                    s += W[x] * Ms[x, li, k]
                single[k] = s
            if carry and i == n_o:
                for cc in range(KK):
                    pair[cc] = 0.0
                for x in range(X):
                    for cc in range(KK):
                        pp[cc] = 0.0
                    for jj in range(nk):
                        pp[c0[jj] * K + c1[jj]] += q2[x, jj]
                    w = W[x]
                    for cc in range(KK):
                        pair[cc] = pair[cc] + w * pp[cc]
            elif carry:
                for cc in range(KK):
                    s = 0.0
                    for x in range(X):
                        s += W[x] * Mp[x, li, cc // K, cc % K]
                    pair[cc] = s
            if carry:
                for cc in range(KK):
                    if pair[cc] > 0:
                        m = _put(o_pos, o_prev, o_j, o_k, o_v, m, r, r - 1, cc // K, cc % K, pair[cc])
            else:
                prev = r - 1 if i > 0 else -1
                for k in range(K):
                    if single[k] > 0:
                        m = _put(o_pos, o_prev, o_j, o_k, o_v, m, r, prev, -1, k, single[k])
            continue
        vin = vin1 if ob else vin2
        vout = vout1 if ob else vout2
        for x in range(X):
            me = vin[x] if kind == 1 else vout[x]
            if kind == 2:
                pv = vin[x]
            else:
                pv = pos[i - 1] if i > 0 else -1
            carry = pv >= 0 and i > 0 and has_park[pv] and npark[pv] > 0
            w = W[x]
            if carry:
                if i == n_o:
                    for cc in range(KK):
                        pair[cc] = 0.0
                    for jj in range(nk):
                        pair[c0[jj] * K + c1[jj]] += q2[x, jj]
                else:
                    for cc in range(KK):
                        pair[cc] = Mp[x, li, cc // K, cc % K]
                for cc in range(KK):
                    if pair[cc] > 0:
                        m = _put(o_pos, o_prev, o_j, o_k, o_v, m, me, pv, cc // K, cc % K, pair[cc] * w)
            else:
                for k in range(K):
                    v = Ms[x, li, k]
                    if v > 0:
                        m = _put(o_pos, o_prev, o_j, o_k, o_v, m, me, pv, -1, k, v * w)
    return _used(o_pos, o_prev, o_j, o_k, o_v, m)


@nb.njit(nogil=True, cache=True)
def _rows_paths(
    pos,
    n_o,
    n_i,
    rows_o,
    col_o,
    rows_i,
    col_i,
    W1,
    W2,
    MOs,
    MOp,
    MIs,
    MIp,
    P,
    iL,
    iF,
    dep,
    idx,
    c0,
    c1,
    q2,
    branch_a,
    pair_first,
    has_pair_first,
    has_park,
    npark,
    K,
):
    """``twostop.tour_expansion_paths_g``'s emission, the plain code's order: the inbound first trip over every
    (outbound path, inbound path) when the outbound leg reads a moving stop and its last trip has parking options
    (#28's cells summed per pair of zones, ``laststop._cell_sums``); a trip that does not move, its marginals summed
    over the leg's paths (``pair_first``: that sum for the inbound first trip with parking, made by NumPy); a trip that
    moves, each path's.  ``rows_*`` (paths x moving trips) and ``col_*`` (the tour's trips: the column of a moving
    trip, else -1) are ``twostop.Paths``' rows and keys."""
    n = n_o + n_i
    KK = K * K
    X1, X2, nk = W1.shape[0], W2.shape[0], idx.shape[0]
    nL, nF = P.shape[0], P.shape[1]
    size = 0  # the most each trip can emit: X1 x X2 pairs of cells for the inbound first trip under branch a
    for i in range(n):
        if i == n_o and branch_a:
            size += X1 * X2 * KK
        else:
            size += (X1 if i < n_o else X2) * KK + K
    o_pos = np.empty(size, np.int64)
    o_prev = np.empty(size, np.int64)
    o_j = np.empty(size, np.int64)
    o_k = np.empty(size, np.int64)
    o_v = np.empty(size)
    m = 0
    cell = np.empty(nk, np.int64)
    for jj in range(nk):
        cell[jj] = c0[jj] * K + c1[jj]
    single = np.empty(K)
    pair = np.empty(KK)
    qrow = np.empty(nk)
    for i in range(n):
        ob = i < n_o
        li = i if ob else i - n_o
        if i == n_o and branch_a:
            PPu = np.empty((nL, nF, KK))
            for zl in range(nL):
                for mm in range(nF):
                    for jj in range(nk):
                        qrow[jj] = P[zl, mm, idx[jj]]
                    _cells_of(qrow, cell, KK, PPu[zl, mm])
            for x1 in range(X1):
                c = col_o[n_o - 1]
                pv = rows_o[x1, c] if c >= 0 else pos[n_o - 1]
                for x2 in range(X2):
                    c = col_i[i]
                    me = rows_i[x2, c] if c >= 0 else pos[i]
                    w = W1[x1] * W2[x2]
                    row = PPu[iL[x1], iF[x2] if dep else 0]
                    for cc in range(KK):
                        if row[cc] > 0:
                            m = _put(o_pos, o_prev, o_j, o_k, o_v, m, me, pv, cc // K, cc % K, row[cc] * w)
            continue
        X = X1 if ob else X2
        W = W1 if ob else W2
        Ms = MOs if ob else MIs
        Mp = MOp if ob else MIp
        rows = rows_o if ob else rows_i
        col = col_o if ob else col_i
        if col[i] < 0:
            r = pos[i]
            carry = i > 0 and has_park[r - 1] and npark[r - 1] > 0
            for k in range(K):
                s = 0.0
                for x in range(X):
                    s += W[x] * Ms[x, li, k]
                single[k] = s
            if carry and i == n_o:
                if not has_pair_first:
                    raise ValueError("tour_rows: the inbound first trip's pair was not made")
                for cc in range(KK):
                    pair[cc] = pair_first[cc]
            elif carry:
                for cc in range(KK):
                    s = 0.0
                    for x in range(X):
                        s += W[x] * Mp[x, li, cc // K, cc % K]
                    pair[cc] = s
            if carry:
                for cc in range(KK):
                    if pair[cc] > 0:
                        m = _put(o_pos, o_prev, o_j, o_k, o_v, m, r, r - 1, cc // K, cc % K, pair[cc])
            else:
                prev = r - 1 if i > 0 else -1
                for k in range(K):
                    if single[k] > 0:
                        m = _put(o_pos, o_prev, o_j, o_k, o_v, m, r, prev, -1, k, single[k])
            continue
        for x in range(X):
            me = rows[x, col[i]]
            if i > 0 and col[i - 1] >= 0:
                pv = rows[x, col[i - 1]]
            else:
                pv = pos[i - 1] if i > 0 else -1
            carry = pv >= 0 and i > 0 and has_park[pv] and npark[pv] > 0
            w = W[x]
            if carry:
                if i == n_o:
                    for jj in range(nk):
                        qrow[jj] = q2[x, jj]
                    _cells_of(qrow, cell, KK, pair)
                else:
                    for cc in range(KK):
                        pair[cc] = Mp[x, li, cc // K, cc % K]
                for cc in range(KK):
                    if pair[cc] > 0:
                        m = _put(o_pos, o_prev, o_j, o_k, o_v, m, me, pv, cc // K, cc % K, pair[cc] * w)
            else:
                for k in range(K):
                    v = Ms[x, li, k]
                    if v > 0:
                        m = _put(o_pos, o_prev, o_j, o_k, o_v, m, me, pv, -1, k, v * w)
    return _used(o_pos, o_prev, o_j, o_k, o_v, m)


@nb.njit(nogil=True, cache=True)
def _distinct(kmat):
    """``laststop._unique_rows`` for keys of small integers: (the distinct rows in lexicographic order, each row's
    index among them, fitted) -- the rows packed eight bits a column and sorted stably; not fitted where a value is
    outside 0..255 (the caller then takes the plain function)."""
    n, k = kmat.shape
    code = np.empty(n, np.int64)
    for j in range(n):
        x = 0
        for col in range(k):
            v = kmat[j, col]
            if v < 0 or v > 255:
                return np.zeros((0, k), np.int64), np.zeros(0, np.int64), False
            x = (x << 8) | v
        code[j] = x
    order = _order(code)
    inverse = np.empty(n, np.int64)
    firsts = np.empty(n, np.int64)
    u = -1
    for jj in range(n):
        j = order[jj]
        if jj == 0 or code[j] != code[order[jj - 1]]:
            u += 1
            firsts[u] = j
        inverse[j] = u
    keys = np.empty((u + 1, k), np.int64)
    for v in range(u + 1):
        for col in range(k):
            keys[v, col] = kmat[firsts[v], col]
    return keys, inverse, True


@nb.njit(nogil=True, cache=True)
def _leg_simple(q, d_ob, d_ib, idx, outbound, n, start, end, period_of, K):
    """``laststop._leg_contracted`` for a leg of one or two trips, whose law in an alternative is one pattern of
    weight 1 (no middle trip): the law keys of the kept alternatives (outbound d_ob; inbound (min(d_ob, d_ib), d_ib))
    distinct in their lexicographic order; q summed by key, the alternatives in order; each key's periods of the leg's
    first and last trip; S and P added as ``laststop._finish_loop`` adds them, key after key.  Returns (fitted, S, P);
    not fitted where a key does not fit eight bits a column or no alternative is kept (the caller then takes the plain
    function)."""
    nday = period_of.shape[0]  # the model's periods in a day: the period table has one entry per period
    X, nk = q.shape
    ncol = 1 if outbound else 2
    kmat = np.empty((nk, ncol), np.int64)
    for j in range(nk):
        a = idx[j]
        if outbound:
            kmat[j, 0] = d_ob[a]
        else:
            kmat[j, 0] = min(d_ob[a], d_ib[a])
            kmat[j, 1] = d_ib[a]
    keys, inverse, ok = _distinct(kmat)
    S = np.zeros((X, n, K))
    P = np.zeros((X, n, K, K))
    if not ok or nk == 0:
        return False, S, P
    nlaw = keys.shape[0]
    Qu = np.zeros((X, nlaw))
    for j in range(nk):
        u = inverse[j]
        for x in range(X):
            Qu[x, u] += q[x, j]
    lab0 = np.empty(nlaw, np.int64)
    lab1 = np.empty(nlaw, np.int64)
    for u in range(nlaw):
        if outbound:
            dv = keys[u, 0]
            first = start
            last = start + dv if n > 1 else start
        else:
            dv = keys[u, 1]
            first = end - dv if n > 1 else end
            last = end
        lab0[u] = period_of[first % nday]
        lab1[u] = period_of[last % nday]
    for x in range(X):
        for u in range(nlaw):
            w = Qu[x, u]
            S[x, 0, lab0[u]] += w
            if n > 1:
                S[x, 1, lab1[u]] += w
                P[x, 1, lab0[u], lab1[u]] += w
    return True, S, P


@nb.njit(nogil=True, cache=True)
def _marg_simple(d_ob, d_ib, q, n_o, n_i, start, end, period_of, K):
    """``dp.tour_marginals`` for a tour whose legs have one or two trips each (each leg's law one pattern of weight
    1), the alternatives those with q > 0 in their order (``laststop._alts``): per alternative its weight added to
    each trip's period and to each pair of consecutive trips' periods (``np.add.at``, one term at a time), the outbound
    trips, the inbound trips, then the pair where the legs meet."""
    nday = period_of.shape[0]  # the model's periods in a day: the period table has one entry per period
    n = n_o + n_i
    single = np.zeros((n, K))
    pair = np.zeros((n, K, K))
    lo = np.empty(2, np.int64)
    li = np.empty(2, np.int64)
    for a in range(q.shape[0]):
        p = q[a]
        if not p > 0:
            continue
        last_ob = start + d_ob[a] if n_o > 1 else start
        first_ib = end - d_ib[a] if n_i > 1 else end
        lo[0] = period_of[start % nday]
        lo[n_o - 1] = period_of[last_ob % nday]
        li[0] = period_of[first_ib % nday]
        li[n_i - 1] = period_of[end % nday]
        for i in range(n_o):
            single[i, lo[i]] += p
            if i:
                pair[i, lo[i - 1], lo[i]] += p
        for i in range(n_i):
            single[n_o + i, li[i]] += p
            if i:
                pair[n_o + i, li[i - 1], li[i]] += p
        pair[n_o, lo[n_o - 1], li[0]] += p
    return single, pair


@nb.njit(nogil=True, cache=True)
def _rows_exact(
    pos,
    n_o,
    n_i,
    has1,
    has2,
    vin1,
    vout1,
    vin2,
    vout2,
    w1,
    w2,
    so,
    po,
    si,
    pi_,
    P,
    d_ob,
    d_ib,
    start,
    end,
    branch_a,
    has_park,
    npark,
    period_of,
    K,
):
    """``laststop.tour_expansion_exact``'s emission for a tour whose candidate sets are point masses (or absent): the
    inbound first trip over the pair (r1, r2) when the outbound last trip has parking options (#28's alternatives
    added into their cells, then times w1 w2); every other trip its marginals -- the outbound trips the outbound
    candidate's (so, po), the inbound trips the inbound one's (si, pi_) -- times the leg's weight."""
    nday = period_of.shape[0]  # the model's periods in a day: the period table has one entry per period
    n = n_o + n_i
    KK = K * K
    o_pos = np.empty(n * (KK + K), np.int64)
    o_prev = np.empty(n * (KK + K), np.int64)
    o_j = np.empty(n * (KK + K), np.int64)
    o_k = np.empty(n * (KK + K), np.int64)
    o_v = np.empty(n * (KK + K))
    m = 0
    pair = np.empty(KK)
    for i in range(n):
        ob = i < n_o
        if i == n_o and branch_a:
            for cc in range(KK):
                pair[cc] = 0.0
            for a in range(P.shape[0]):
                if P[a] > 0:
                    lo_ = period_of[(start + d_ob[a]) % nday]
                    li_ = period_of[((end - d_ib[a]) if n_i > 1 else end) % nday]
                    pair[lo_ * K + li_] += P[a]
            me = vin2 if (has2 and n_i == 2) else pos[i]
            w = w1 * w2
            for cc in range(KK):
                if pair[cc] > 0:
                    m = _put(o_pos, o_prev, o_j, o_k, o_v, m, me, vout1, cc // K, cc % K, pair[cc] * w)
            continue
        has = has1 if ob else has2
        nl = n_o if ob else n_i
        lo = 0 if ob else n_o
        S = so if ob else si
        Pp = po if ob else pi_
        w = w1 if ob else w2
        kind = 0
        if has and i == lo + nl - 2:
            kind = 1
        elif has and i == lo + nl - 1:
            kind = 2
        if kind == 0:
            me = pos[i]
            pv = pos[i] - 1 if i > 0 else -1
        else:
            vin = vin1 if ob else vin2
            vout = vout1 if ob else vout2
            me = vin if kind == 1 else vout
            if kind == 2:
                pv = vin
            else:
                pv = pos[i - 1] if i > 0 else -1
        carry = i > 0 and pv >= 0 and has_park[pv] and npark[pv] > 0
        if carry:
            for j in range(K):
                for k in range(K):
                    v = Pp[i, j, k]
                    if v > 0:
                        m = _put(o_pos, o_prev, o_j, o_k, o_v, m, me, pv, j, k, v * w)
        else:
            for k in range(K):
                v = S[i, k]
                if v > 0:
                    m = _put(o_pos, o_prev, o_j, o_k, o_v, m, me, pv, -1, k, v * w)
    return _used(o_pos, o_prev, o_j, o_k, o_v, m)


# ---------------------------------------------------------------- the twins


_START_END = {}  # id(tours table) -> (the table, {tour id: (start, end)})


def _start_end(sh, t):
    """(start, end) of tour t from one dict per shard's tours table (the plain code reads ``tours.at`` twice)."""
    tours = sh.tours
    got = _START_END.get(id(tours))
    if got is None or got[0] is not tours:
        if len(_START_END) > 8:
            _START_END.clear()
        starts = tours["start"].to_numpy()
        ends = tours["end"].to_numpy()
        got = _START_END[id(tours)] = (tours, dict(zip(tours.index.tolist(), zip(starts.tolist(), ends.tolist()))))
    s, e = got[1][t]
    return int(s), int(e)


def _legs(sh, d29, t, start, end, n_o, n_i, t28, idx, q1, q2, mid, u0_ob, u0_ib, cache):
    """The legs' marginals as the plain code makes them: a generator that asks for the laws of the legs whose law
    moves with the candidates and returns (MOs, MOp, MIs, MIp).  A leg whose law moves and a leg with a middle trip
    take the plain code's functions with its arguments; a leg of one or two trips whose law does not move,
    ``_leg_simple`` (the same sums)."""
    d_ob, d_ib = _ints(t28[0]), _ints(t28[2])
    law = L._Law(sh, d29, None, mid[True], mid[False], cache)
    vec = {}
    if u0_ob is not None:
        vec[True] = L._leg_vec_prepare(sh, start, end, n_o, n_i, t28, idx, True, mid[True][:-1], u0_ob)
    if u0_ib is not None:
        vec[False] = L._leg_vec_prepare(sh, start, end, n_o, n_i, t28, idx, False, mid[False][:-1], u0_ib)
    laws = dict(zip(vec, (yield [r for r, _ in vec.values()]))) if vec else {}
    out = []
    for outbound, u0, q, n in ((True, u0_ob, q1, n_o), (False, u0_ib, q2, n_i)):
        if u0 is not None:
            out.append(L._leg_vec_finish(vec[outbound][1], laws[outbound], q))
            continue
        if n <= 2:
            ok, S, P = _leg_simple(q, d_ob, d_ib, idx, outbound, n, start, end, _PERIOD_OF, DP.NPER)
            if ok:
                out.append((S, P))
                continue
        out.append(L._leg_contracted(law, t, outbound, start, end, n_o, n_i, t28, idx, q))
    (MOs, MOp), (MIs, MIp) = out
    c = np.ascontiguousarray
    return c(MOs, dtype=np.float64), c(MOp, dtype=np.float64), c(MIs, dtype=np.float64), c(MIp, dtype=np.float64)


def _ints(a):
    return np.ascontiguousarray(a, dtype=np.int64)


def _floats(a):
    return np.ascontiguousarray(a, dtype=np.float64)


def tour_expansion_fast_g(s3, d29, t, pos, mutation=None, cache=None):
    """The twin of ``laststop.tour_expansion_fast_g``: its rows, bit for bit (module docstring)."""
    t28 = s3.p28[t]
    if mutation is not None or len(t28[3]) < 2:
        return (yield from L.tour_expansion_fast_g.plain(s3, d29, t, pos, mutation, cache))
    d_ob_a, main_a, d_ib_a, U, Prec = t28
    sh = s3.sh
    K = DP.NPER
    start, end = _start_end(sh, t)
    pos = _ints(pos)
    n_o = int(sh.outbound[pos].sum())
    n_i = len(pos) - n_o
    k1 = s3.stop_of.get(int(pos[n_o - 2])) if n_o >= 2 else None
    k2 = s3.stop_of.get(int(pos[n_o + n_i - 2])) if n_i >= 2 else None
    W1 = _floats(s3.w[k1]) if k1 is not None else _ONE
    W2 = _floats(s3.w[k2]) if k2 is not None else _ONE
    dep2 = k2 is not None and n_i == 2
    L0, F0 = int(sh.origin[pos[n_o - 1]]), int(sh.dest[pos[n_o]])
    Ls = _ints(s3.ids[k1]) if k1 is not None else np.array([L0], dtype=np.int64)
    Fs = _ints(s3.ids[k2]) if dep2 else np.array([F0], dtype=np.int64)
    z = s3.zindex
    P, _Q2, idx, q1, q2, c0, c1 = _head(
        _floats(U),
        _floats(s3.coef * np.asarray(main_a).astype(np.float64)),
        s3.fft,
        _ints(z[Ls]),
        _ints(z[Fs]),
        float(s3.fft[z[L0], z[F0]]),
        int(s3.drawn[k1]) if k1 is not None else 0,
        int(s3.drawn[k2]) if dep2 else 0,
        _floats(Prec),
        W1,
        W2,
        np.arange(len(Ls), dtype=np.int64),
        np.arange(len(Fs), dtype=np.int64),
        len(W2),
        dep2,
        _ints(d_ob_a),
        _ints(d_ib_a),
        start,
        end,
        n_o,
        n_i,
        _PERIOD_OF,
        False,
    )
    mid = L._mid(s3, t)
    u0_ob = s3.vrow[k1] if k1 is not None else None
    u0_ib = s3.vrow[k2] if k2 is not None else None
    MOs, MOp, MIs, MIp = yield from _legs(sh, d29, t, start, end, n_o, n_i, t28, idx, q1, q2, mid, u0_ob, u0_ib, cache)
    rows = _rows_fast(
        pos,
        n_o,
        n_i,
        k1 is not None,
        k2 is not None,
        dep2,
        _ints(s3.vin[k1]) if k1 is not None else _NONE,
        _ints(s3.vout[k1]) if k1 is not None else _NONE,
        _ints(s3.vin[k2]) if k2 is not None else _NONE,
        _ints(s3.vout[k2]) if k2 is not None else _NONE,
        W1,
        W2,
        MOs,
        MOp,
        MIs,
        MIp,
        P,
        idx,
        c0,
        c1,
        q2,
        sh.has_park,
        _ints(s3.npark),
        K,
    )
    return [rows]


def _columns(paths, lo, n_all):
    """A leg's paths as the compiled emission reads them: the rows (paths x moving trips) and, per trip of the tour,
    the column of its row (-1: the trip does not move with this leg's path)."""
    col = np.full(n_all, -1, dtype=np.int64)
    for c, i in enumerate(paths.keys):
        col[i] = c
    rows = paths.rows if len(paths.keys) else np.zeros((len(paths.W), 0), dtype=np.int64)
    return _ints(rows), col


def tour_expansion_paths_g(s4, d29, t, pos, mutation=None, cache=None):
    """The twin of ``twostop.tour_expansion_paths_g``: its rows, bit for bit (module docstring)."""
    s3, sh = s4.s3, s4.sh
    t28 = s3.p28[t]
    if mutation is not None or len(t28[3]) < 2:
        return (yield from TS.tour_expansion_paths_g.plain(s4, d29, t, pos, mutation, cache))
    d_ob_a, main_a, d_ib_a, U, Prec = t28
    cache = {} if cache is None else cache
    K = DP.NPER
    start, end = _start_end(sh, t)
    pos = _ints(pos)
    n_o = int(sh.outbound[pos].sum())
    n_i = len(pos) - n_o
    po = TS.leg_paths(s4, pos, 0, n_o, True)
    pi = TS.leg_paths(s4, pos, n_o, n_i, False)
    dep_ib = pi.z28 is not None
    L0, F0 = int(sh.origin[pos[n_o - 1]]), int(sh.dest[pos[n_o]])
    Ls = po.z28 if po.z28 is not None else np.array([L0])
    Fs = pi.z28 if dep_ib else np.array([F0])
    Lu, iL = np.unique(Ls, return_inverse=True)
    Fu, iF = np.unique(Fs, return_inverse=True)
    iL, iF = _ints(iL.reshape(-1)), _ints(iF.reshape(-1))
    hl, hf = np.flatnonzero(Lu == L0), np.flatnonzero(Fu == F0)
    both = len(hl) and len(hf)
    W1a, W2a = _floats(po.W), _floats(pi.W)
    W1u = np.bincount(iL, weights=W1a, minlength=len(Lu))
    W2u = np.bincount(iF, weights=W2a, minlength=len(Fu)) if dep_ib else _ONE
    z = s3.zindex
    P, Q2, idx, q1, q2, c0, c1 = _head(
        _floats(U),
        _floats(s3.coef * np.asarray(main_a).astype(np.float64)),
        s3.fft,
        _ints(z[Lu]),
        _ints(z[Fu]),
        float(s3.fft[z[L0], z[F0]]),
        int(hl[0]) if both else -1,
        int(hf[0]) if both else -1,
        _floats(Prec),
        _floats(W1u),
        _floats(W2u),
        iL,
        iF,
        len(W2a),
        dep_ib,
        _ints(d_ob_a),
        _ints(d_ib_a),
        start,
        end,
        n_o,
        n_i,
        _PERIOD_OF,
        False,
    )
    mid = L._mid(s3, t)
    MOs, MOp, MIs, MIp = yield from _legs(sh, d29, t, start, end, n_o, n_i, t28, idx, q1, q2, mid, po.u0, pi.u0, cache)
    npark = s4.npark
    branch_a = bool(n_o >= 2 and po.z28 is not None and sh.has_park[pos[n_o - 1]])
    # the inbound first trip that does not move and carries parking: its pair over the alternatives, made by NumPy
    # from the same arrays (the einsum's operand is in column order there: NumPy sums it in an order of its own)
    pair_first, has_first = np.zeros(K * K), False
    r = int(pos[n_o]) if n_i else -1
    if not branch_a and n_i and n_o not in pi.keys and n_o > 0 and sh.has_park[r - 1] and npark[r - 1] > 0:
        ccell = c0 * K + c1
        pair_first = L._cell_sums(np.einsum("x,xa->a", W2a, Q2[:, idx]), ccell, K * K)
        has_first = True
    rows_o, col_o = _columns(po, 0, len(pos))
    rows_i, col_i = _columns(pi, n_o, len(pos))
    rows = _rows_paths(
        pos,
        n_o,
        n_i,
        rows_o,
        col_o,
        rows_i,
        col_i,
        W1a,
        W2a,
        MOs,
        MOp,
        MIs,
        MIp,
        P,
        iL,
        iF,
        dep_ib,
        idx,
        c0,
        c1,
        q2,
        branch_a,
        _floats(pair_first),
        has_first,
        sh.has_park,
        _ints(npark),
        K,
    )
    return [rows]


def tour_expansion_exact(s3, d29, t, pos, mutation=None, cache=None):
    """The twin of ``laststop.tour_expansion_exact`` for a tour whose legs have one or two trips and whose
    candidate sets are point masses on the drawn stops (or absent): its rows, bit for bit.  Another tour goes to the
    plain code."""
    plain = L.tour_expansion_exact.plain
    sh = s3.sh
    pos = _ints(pos)
    n_o = int(sh.outbound[pos].sum())
    n_i = len(pos) - n_o
    if mutation is not None or n_o > 2 or n_i > 2:
        return plain(s3, d29, t, pos, mutation, cache)
    k1 = s3.stop_of.get(int(pos[n_o - 2])) if n_o >= 2 else None
    k2 = s3.stop_of.get(int(pos[n_o + n_i - 2])) if n_i >= 2 else None
    if (k1 is not None and len(s3.ids[k1]) != 1) or (k2 is not None and len(s3.ids[k2]) != 1):
        return plain(s3, d29, t, pos, mutation, cache)
    K = DP.NPER
    start, end = _start_end(sh, t)
    npark = _ints(s3.npark)
    if t not in s3.p28:  # one alternative, (0, end - start, 0) with weight 1; every trip at its own row
        zero = np.zeros(1, dtype=np.int64)
        single, pair = _marg_simple(zero, zero, _ONE, n_o, n_i, start, end, _PERIOD_OF, K)
        return [
            _rows_exact(
                pos,
                n_o,
                n_i,
                False,
                False,
                -1,
                -1,
                -1,
                -1,
                1.0,
                1.0,
                single,
                pair,
                single,
                pair,
                _ONE,
                zero,
                zero,
                start,
                end,
                False,
                sh.has_park,
                npark,
                _PERIOD_OF,
                K,
            )
        ]
    d_ob, _main, d_ib, _U, P = s3.p28[t]
    dep2 = k2 is not None and n_i == 2
    if (k1 is not None and int(s3.drawn[k1]) != 0) or (dep2 and int(s3.drawn[k2]) != 0):
        return plain(s3, d29, t, pos, mutation, cache)  # a point mass that is not the drawn stop: #28 moves
    P = _floats(P)
    w1 = float(s3.w[k1][0]) if k1 is not None else 1.0
    w2 = float(s3.w[k2][0]) if k2 is not None else 1.0
    # the alternatives' weights as the plain code sums them over the (one) candidate of the other leg
    q_ob = (np.zeros(len(P)) + np.float64(w2) * P) if dep2 else P
    q_ib = np.zeros(len(P)) + np.float64(w1) * P
    d_ob, d_ib = _ints(d_ob), _ints(d_ib)
    so, po = _marg_simple(d_ob, d_ib, q_ob, n_o, n_i, start, end, _PERIOD_OF, K)
    si, pi_ = _marg_simple(d_ob, d_ib, q_ib, n_o, n_i, start, end, _PERIOD_OF, K)
    branch_a = bool(n_o >= 2 and k1 is not None and sh.has_park[pos[n_o - 1]])
    vin1 = int(s3.vin[k1][0]) if k1 is not None else -1
    vout1 = int(s3.vout[k1][0]) if k1 is not None else -1
    vin2 = int(s3.vin[k2][0]) if k2 is not None else -1
    vout2 = int(s3.vout[k2][0]) if k2 is not None else -1
    if branch_a:
        assert sh.has_park[vout1] and npark[vout1] > 0, f"tour {t}: the outbound last trip lost its parking"
    return [
        _rows_exact(
            pos,
            n_o,
            n_i,
            k1 is not None,
            k2 is not None,
            vin1,
            vout1,
            vin2,
            vout2,
            w1,
            w2,
            so,
            po,
            si,
            pi_,
            P,
            d_ob,
            d_ib,
            start,
            end,
            branch_a,
            sh.has_park,
            npark,
            _PERIOD_OF,
            K,
        )
    ]


# ---------------------------------------------------------------- Stage 6: every configuration of a tour at once


@nb.njit(nogil=True, cache=True)
def _pair_cells(P, idx, cell, ncell):
    """``laststop._cell_sums(P[:, :, idx], cell, ncell)``: for every pair (zl, m), the kept alternatives' #28
    probabilities summed by cell (``_cells_of``: np.add.reduceat's order)."""
    nL, nF, nk = P.shape[0], P.shape[1], idx.shape[0]
    out = np.empty((nL, nF, ncell))
    qrow = np.empty(nk)
    for zl in range(nL):
        for m in range(nF):
            for j in range(nk):
                qrow[j] = P[zl, m, idx[j]]
            _cells_of(qrow, cell, ncell, out[zl, m])
    return out


@nb.njit(nogil=True, cache=True)
def _row_cells(q, cell, ncell):
    """``laststop._cell_sums(q, cell, ncell)`` for q (rows, kept alternatives): each row by ``_cells_of``."""
    X, nk = q.shape
    out = np.empty((X, ncell))
    qrow = np.empty(nk)
    for x in range(X):
        for j in range(nk):
            qrow[j] = q[x, j]
        _cells_of(qrow, cell, ncell, out[x])
    return out


def _leg_add(leg, start, end, n_o, n_i, t28, idx, qw):
    """``joint._Leg.add``: the same keys (a vector leg's as ``laststop._leg_vec_prepare`` makes them, without the law
    request it builds and the method drops), the same sums by law, the same columns."""
    d_ob, d_ib = _ints(t28[0])[idx], _ints(t28[2])[idx]
    if leg.vec:
        A = len(idx)
        if leg.outbound:
            D = d_ob
            first = np.full(A, start, dtype=np.int64)
            last = start + d_ob if n_o > 1 else np.full(A, start, dtype=np.int64)
        else:
            D = d_ib
            first = end - d_ib if n_i > 1 else np.full(A, end, dtype=np.int64)
            last = np.full(A, end, dtype=np.int64)
        k = np.stack([D, np.minimum(d_ob, D), first, last], axis=1)
    else:
        k = d_ob[:, None] if leg.outbound else np.stack([np.minimum(d_ob, d_ib), d_ib], axis=1)
    values, inverse = L._unique_rows(k)
    keys = [tuple(v) for v in np.asarray(values).tolist()]
    Qu = L._by_law(np.asarray(qw, dtype=np.float64), np.asarray(inverse, dtype=np.int64).reshape(-1), len(keys))
    col = leg.col
    leg.parts.append((np.array([col.setdefault(kk, len(col)) for kk in keys], dtype=np.int64), Qu))
    leg.keys = list(col)


def _joint_entry(s4, legs, variants, out, key, pos, w, start, end):
    """``joint._entry`` with #28 per pair of zones, Q1, Q2, the alternatives with mass and each kept alternative's
    periods where the legs meet in one ``_head`` call, the inbound first trip's cells by ``_cells_of``, and a leg
    variant's paths, distinct zones and weights made once per tour (``variants``; the plain code makes them per
    configuration, the same arrays: an inbound leg's paths differ between outbound counts only in their indices,
    which are positions in the configuration).  A configuration whose #28 has one alternative and whose legs read
    more than one pair of zones takes ``joint._entry`` (NumPy's einsums then run along the contiguous axis, in an
    order of their own; with one pair every sum has one term)."""
    from . import joint as J

    s3, sh, npark = s4.s3, s4.sh, s4.npark
    t28 = J._t28(s3, key, start, end)
    d_ob_a, main_a, d_ib_a, U, Prec = t28
    n_o = int(sh.outbound[pos].sum())
    n_i = len(pos) - n_o
    ko = (True, tuple(pos[:n_o].tolist()))
    vo = variants.get(ko)
    if vo is None:
        po = TS.leg_paths(s4, pos, 0, n_o, True)
        L0 = int(sh.origin[pos[n_o - 1]])
        Lu, iL = np.unique(po.z28 if po.z28 is not None else np.array([L0]), return_inverse=True)
        iL = _ints(iL.reshape(-1))
        W1a = _floats(po.W)
        hl = np.flatnonzero(Lu == L0)
        W1u = _floats(np.bincount(iL, weights=W1a, minlength=len(Lu)))
        vo = variants[ko] = (po, L0, Lu, iL, W1a, W1u, int(hl[0]) if len(hl) else -1)
    ki = (False, tuple(pos[n_o:].tolist()))
    vi = variants.get(ki)
    if vi is None:
        pi = TS.leg_paths(s4, pos, n_o, n_i, False)
        dep_ib = pi.z28 is not None
        F0 = int(sh.dest[pos[n_o]])
        Fu, iF = np.unique(pi.z28 if dep_ib else np.array([F0]), return_inverse=True)
        iF = _ints(iF.reshape(-1))
        W2a = _floats(pi.W)
        hf = np.flatnonzero(Fu == F0)
        W2u = _floats(np.bincount(iF, weights=W2a, minlength=len(Fu))) if dep_ib else _ONE
        vi = variants[ki] = (pi, n_o, F0, Fu, iF, W2a, W2u, int(hf[0]) if len(hf) else -1, dep_ib, {n_o: pi})
    po, L0, Lu, iL, W1a, W1u, hl = vo
    pi0, lo0, F0, Fu, iF, W2a, W2u, hf, dep_ib, shifted = vi
    pi = shifted.get(n_o)
    if pi is None:  # the same paths, their indices moved to this configuration's inbound leg
        pi = shifted[n_o] = dataclasses.replace(pi0, keys=tuple(k - lo0 + n_o for k in pi0.keys))
    if len(U) < 2 and (len(Lu) > 1 or len(Fu) > 1):
        return J._entry(s4, legs, out, key, pos, w, start, end)
    K = DP.NPER
    both = hl >= 0 and hf >= 0
    z = s3.zindex
    P, Q2, idx, q1, q2, c0, c1 = _head(
        _floats(U),
        _floats(s3.coef * np.asarray(main_a).astype(np.float64)),
        s3.fft,
        _ints(z[Lu]),
        _ints(z[Fu]),
        float(s3.fft[z[L0], z[F0]]),
        hl if both else -1,
        hf if both else -1,
        _floats(Prec),
        W1u,
        W2u,
        iL,
        iF,
        len(W2a),
        dep_ib,
        _ints(d_ob_a),
        _ints(d_ib_a),
        start,
        end,
        n_o,
        n_i,
        _PERIOD_OF,
        False,
    )
    mid = L._mid(s3, key)
    for outbound, paths, n, lo, q, mrows in ((True, po, n_o, 0, q1, mid[True]), (False, pi, n_i, n_o, q2, mid[False])):
        lk = (outbound, tuple(pos[lo : lo + n].tolist()))
        leg = legs.get(lk)
        if leg is None:
            leg = legs[lk] = J._Leg(paths, outbound, n, lo, pos[lo : lo + n], np.asarray(mrows, dtype=np.int64))
        elif len(leg.P.W) != len(paths.W) or not np.array_equal(np.asarray(leg.P.W), np.asarray(paths.W)):
            raise ValueError("stage6: one leg variant with different paths in two configurations")
        _leg_add(leg, start, end, n_o, n_i, t28, idx, q * w)
    ccell = c0 * K + c1
    i = n_o
    X1, X2 = len(W1a), len(W2a)
    if n_o >= 2 and po.z28 is not None and sh.has_park[pos[n_o - 1]]:
        PPu = _pair_cells(P, idx, ccell, K * K)
        PP = PPu[iL][:, iF if dep_ib else np.zeros(X2, dtype=np.int64)]
        col = po.column(n_o - 1)
        pv = np.full(X1, int(pos[n_o - 1]), dtype=np.int64) if col is None else col.astype(np.int64)
        col = pi.column(i)
        me = np.full(X2, int(pos[i]), dtype=np.int64) if col is None else col.astype(np.int64)
        ww = (W1a[:, None] * W2a[None, :]).reshape(-1) * w
        L._emit_many(
            out,
            np.tile(me, X1),
            np.repeat(pv, X2),
            np.zeros((X1 * X2, K)),
            PP.reshape(X1 * X2, K * K),
            np.ones(X1 * X2, dtype=bool),
            ww,
        )
        return
    single_c = _row_cells(q2, c1, K)
    if i not in pi.keys:
        r = int(pos[i])
        q = int(pos[i - 1])
        carry = bool(sh.has_park[q] and npark[q] > 0)
        single = np.einsum("r,rk->k", W2a, single_c)
        # the plain code's einsum on the same arrays (its operand Q2[:, idx], as the plain code makes it)
        pair = L._cell_sums(np.einsum("x,xa->a", W2a, Q2[:, idx]), ccell, K * K).reshape(K, K) if carry else None
        L._emit(out, r, q, single, pair, carry, w)
        return
    me = pi.column(i).astype(np.int64)
    pv = np.full(X2, int(pos[i - 1]), dtype=np.int64)
    ok = pv >= 0
    safe = np.where(ok, pv, 0)
    carry = ok & sh.has_park[safe] & (npark[safe] > 0)
    pairs = np.zeros((X2, K * K))
    if carry.any():
        pairs = np.where(carry[:, None], _row_cells(q2, ccell, K * K), pairs)
    L._emit_many(out, me, pv, single_c, pairs, carry, W2a * w)


@nb.njit(nogil=True, cache=True)
def _leg_keys(d_ob, d_ib, idx, vec, outbound, start, end, n_o, n_i):
    """``_leg_add``'s keys of the kept alternatives ``idx``, one row each: a vector leg's (D, min(d_ob, D), first,
    last) as ``laststop._leg_vec_prepare`` makes them, else (d_ob,) outbound and (min(d_ob, d_ib), d_ib) inbound."""
    A = idx.shape[0]
    c = 4 if vec else (1 if outbound else 2)
    k = np.empty((A, c), np.int64)
    for j in range(A):
        a = idx[j]
        o = d_ob[a]
        i = d_ib[a]
        if vec:
            if outbound:
                D = o
                first = start
                last = start + o if n_o > 1 else start
            else:
                D = i
                first = end - i if n_i > 1 else end
                last = end
            k[j, 0] = D
            k[j, 1] = min(o, D)
            k[j, 2] = first
            k[j, 3] = last
        elif outbound:
            k[j, 0] = o
        else:
            k[j, 0] = min(o, i)
            k[j, 1] = i
    return k


@nb.njit(nogil=True, cache=True)
def _leg_sums(k, q, w):
    """One leg's part of a configuration (``_leg_add``): the distinct keys in their lexicographic order
    (``unique_rows``) and, per key, its alternatives' q x w summed from 0 in ascending order (``by_law``), as (keys,
    U x paths, fitted)."""
    first, inverse, fitted = _unique_kernel(k)
    X, A = q.shape
    if not fitted:
        return np.zeros((0, k.shape[1]), np.int64), np.zeros((0, X)), False
    qw = np.empty((X, A))
    for x in range(X):
        for a in range(A):
            qw[x, a] = q[x, a] * w
    U = first.shape[0]
    keys = np.empty((U, k.shape[1]), np.int64)
    for u in range(U):
        for j in range(k.shape[1]):
            keys[u, j] = k[first[u], j]
    return keys, _by_law_sum(qw, inverse, U), True


@nb.njit(nogil=True, cache=True)
def _config_x(
    U,
    cm,
    fft,
    zL,
    zF,
    f0,
    hl,
    hf,
    Prec,
    W1u,
    W2u,
    iL,
    iF,
    W1a,
    W2a,
    dep,
    d_ob,
    d_ib,
    start,
    end,
    n_o,
    n_i,
    period_of,
    w,
    vec_o,
    vec_i,
    branch,
    pv_a,
    me,
    r,
    q,
    carry,
    K,
):
    """One configuration of a tour in one call (``_joint_entry``'s lines): ``_head``; each leg's keys and sums by law
    (``_leg_add``); the rows of the inbound first trip, in ``branch``: 0 the pair where the legs meet (the outbound
    last trip's paths x the inbound first trip's), 1 the inbound first trip fixed (its row r after the outbound last
    trip q), 2 the inbound first trip moving with its paths (``me``) after q.  Returns (status, the outbound leg's
    keys and sums, the inbound leg's, the rows (pos, prev, j, k, v), q2, c0, c1): status 0 done; 1 nothing done (a key
    outside ``unique_rows``' packing, or no alternative with mass: the caller takes the per-step code); 2 the legs
    done and the rows left to NumPy (branch 1 carrying parking where NumPy's einsum runs along the contiguous axis:
    one kept alternative over more than one path, or one period of the day)."""
    X1 = W1a.shape[0]
    X2 = W2a.shape[0]
    P, Q2, idx, q1, q2, c0, c1 = _head(
        U,
        cm,
        fft,
        zL,
        zF,
        f0,
        hl,
        hf,
        Prec,
        W1u,
        W2u,
        iL,
        iF,
        X2,
        dep,
        d_ob,
        d_ib,
        start,
        end,
        n_o,
        n_i,
        period_of,
        True,
    )
    nk = idx.shape[0]
    no_k = np.zeros((0, 1), np.int64)
    no_q = np.zeros((0, 0))
    no_i = np.zeros(0, np.int64)
    no_f = np.zeros(0)
    if nk == 0:
        return 1, no_k, no_q, no_k, no_q, no_i, no_i, no_i, no_i, no_f, q2, c0, c1
    ko, so, fit_o = _leg_sums(_leg_keys(d_ob, d_ib, idx, vec_o, True, start, end, n_o, n_i), q1, w)
    ki, si, fit_i = _leg_sums(_leg_keys(d_ob, d_ib, idx, vec_i, False, start, end, n_o, n_i), q2, w)
    if not (fit_o and fit_i):
        return 1, no_k, no_q, no_k, no_q, no_i, no_i, no_i, no_i, no_f, q2, c0, c1
    KK = K * K
    ccell = np.empty(nk, np.int64)
    for j in range(nk):
        ccell[j] = c0[j] * K + c1[j]
    if branch == 0:
        nmax = X1 * X2 * KK
    elif branch == 1:
        nmax = KK if carry else K
    else:
        nmax = X2 * (KK if carry else K)
    o_pos = np.empty(nmax, np.int64)
    o_prev = np.empty(nmax, np.int64)
    o_j = np.empty(nmax, np.int64)
    o_k = np.empty(nmax, np.int64)
    o_v = np.empty(nmax, np.float64)
    n = 0
    if branch == 0:
        PPu = _pair_cells(P, idx, ccell, KK)
        for x1 in range(X1):
            for x2 in range(X2):
                f = iF[x2] if dep else 0
                ww = W1a[x1] * W2a[x2] * w
                for cc in range(KK):
                    p = PPu[iL[x1], f, cc]
                    if p > 0:
                        n = _put(o_pos, o_prev, o_j, o_k, o_v, n, me[x2], pv_a[x1], cc // K, cc % K, p * ww)
    elif branch == 1:
        if (carry and nk == 1 and X2 > 1) or (K < 2 and X2 > 1):
            return 2, ko, so, ki, si, no_i, no_i, no_i, no_i, no_f, q2, c0, c1
        single_c = _row_cells(q2, c1, K)
        if carry:
            v = np.zeros(nk)
            for x2 in range(X2):
                for j in range(nk):
                    v[j] += W2a[x2] * q2[x2, j]
            pair = np.empty(KK)
            _cells_of(v, ccell, KK, pair)
            for cc in range(KK):
                if pair[cc] > 0:
                    n = _put(o_pos, o_prev, o_j, o_k, o_v, n, r, q, cc // K, cc % K, pair[cc] * w)
        else:
            single = np.zeros(K)
            for x2 in range(X2):
                for kk in range(K):
                    single[kk] += W2a[x2] * single_c[x2, kk]
            for kk in range(K):
                if single[kk] > 0:
                    n = _put(o_pos, o_prev, o_j, o_k, o_v, n, r, q, -1, kk, single[kk] * w)
    else:
        single_c = _row_cells(q2, c1, K)
        pairs = _row_cells(q2, ccell, KK) if carry else np.zeros((X2, KK))
        for x2 in range(X2):
            wx = W2a[x2] * w
            if carry:
                for cc in range(KK):
                    p = pairs[x2, cc]
                    if p > 0:
                        n = _put(o_pos, o_prev, o_j, o_k, o_v, n, me[x2], q, cc // K, cc % K, p * wx)
            else:
                for kk in range(K):
                    s = single_c[x2, kk]
                    if s > 0:
                        n = _put(o_pos, o_prev, o_j, o_k, o_v, n, me[x2], q, -1, kk, s * wx)
    o_pos, o_prev, o_j, o_k, o_v = _used(o_pos, o_prev, o_j, o_k, o_v, n)
    return 0, ko, so, ki, si, o_pos, o_prev, o_j, o_k, o_v, q2, c0, c1


@nb.njit(nogil=True, cache=True)
def _unique_kernel1(a):
    n = a.shape[0]
    order = _order(a)
    u = np.empty(n, np.int64)
    inverse = np.empty(n, np.int64)
    m = 0
    for j in range(n):
        i = order[j]
        v = a[i]
        if m == 0 or v != u[m - 1]:
            u[m] = v
            m += 1
        inverse[i] = m - 1
    return u[:m].copy(), inverse


def _unique_inverse(a):
    """``np.unique(a, return_inverse=True)`` for a 1-d int64 array (a leg variant's zones): the distinct values in
    order and each element's place among them, in one compiled pass -- the same arrays (neither depends on how the
    sort orders equal values); anything else by np.unique itself."""
    a = np.asarray(a)
    if a.ndim == 1 and a.dtype == np.int64 and a.shape[0]:
        return _unique_kernel1(np.ascontiguousarray(a))
    return np.unique(a, return_inverse=True)


def _moved(paths, keys):
    """``dataclasses.replace(paths, keys=keys)``: the same paths, their local indices moved to another configuration's
    inbound leg (``TS.Paths``' fields given in order, without replace's walk over the fields)."""
    if type(paths) is TS.Paths:
        return TS.Paths(paths.W, paths.rows, paths.u0, paths.z28, paths.drawn, paths.two, keys)
    return dataclasses.replace(paths, keys=keys)


def _joint_entry_x(J, s4, legs, vx, variants, out, key, pos, w, start, end):
    """``_joint_entry`` with the configuration's arithmetic in one compiled call (``_config_x``): ``_head``, both legs'
    keys and sums by law, the inbound first trip's rows.  A leg variant's paths, distinct zones, weights, skim rows and
    the outbound last trip's rows over its paths are made once per tour (``vx``: the same arrays ``_joint_entry`` makes
    in ``variants``, which it keeps for the configurations it is given).  The legs' columns are given here, in the
    order the keys come (``_Leg.add``'s dictionary).  The cases ``_config_x`` leaves take the per-step twin
    (status 1: ``_joint_entry``) or NumPy (status 2: the rows); a configuration whose #28 has one alternative and whose
    legs read more than one pair of zones takes ``joint._entry``, as in ``_joint_entry``."""
    s3, sh, npark = s4.s3, s4.sh, s4.npark
    t28 = J._t28(s3, key, start, end)
    d_ob_a, main_a, d_ib_a, U, Prec = t28
    n_o = int(sh.outbound[pos].sum())
    n_i = len(pos) - n_o
    ko = (True, tuple(pos[:n_o].tolist()))
    vo = vx.get(ko)
    if vo is None:
        po = TS.leg_paths(s4, pos, 0, n_o, True)
        L0 = int(sh.origin[pos[n_o - 1]])
        Lu, iL = _unique_inverse(po.z28 if po.z28 is not None else np.array([L0]))
        iL = _ints(iL.reshape(-1))
        W1a = _floats(po.W)
        hl = np.flatnonzero(Lu == L0)
        W1u = _floats(np.bincount(iL, weights=W1a, minlength=len(Lu)))
        col = po.column(n_o - 1)
        pv_last = np.full(len(W1a), int(pos[n_o - 1]), dtype=np.int64) if col is None else col.astype(np.int64)
        vo = vx[ko] = (po, L0, Lu, iL, W1a, W1u, int(hl[0]) if len(hl) else -1, _ints(s3.zindex[Lu]), pv_last)
    ki = (False, tuple(pos[n_o:].tolist()))
    vi = vx.get(ki)
    if vi is None:
        pi = TS.leg_paths(s4, pos, n_o, n_i, False)
        dep = pi.z28 is not None
        F0 = int(sh.dest[pos[n_o]])
        Fu, iF = _unique_inverse(pi.z28 if dep else np.array([F0]))
        iF = _ints(iF.reshape(-1))
        W2a = _floats(pi.W)
        hf = np.flatnonzero(Fu == F0)
        W2u = _floats(np.bincount(iF, weights=W2a, minlength=len(Fu))) if dep else _ONE
        vi = vx[ki] = (
            pi,
            n_o,
            F0,
            Fu,
            iF,
            W2a,
            W2u,
            int(hf[0]) if len(hf) else -1,
            dep,
            {n_o: pi},
            _ints(s3.zindex[Fu]),
        )
    po, L0, Lu, iL, W1a, W1u, hl, zL, pv_last = vo
    pi0, lo0, F0, Fu, iF, W2a, W2u, hf, dep_ib, shifted, zF = vi
    if len(U) < 2 and (len(Lu) > 1 or len(Fu) > 1):
        return J._entry(s4, legs, out, key, pos, w, start, end)
    pi = shifted.get(n_o)
    if pi is None:  # the same paths, their indices moved to this configuration's inbound leg
        pi = shifted[n_o] = _moved(pi0, tuple(k - lo0 + n_o for k in pi0.keys))
    K = DP.NPER
    both = hl >= 0 and hf >= 0
    i = n_o
    if n_o >= 2 and po.z28 is not None and sh.has_park[pos[n_o - 1]]:
        branch, q, carry = 0, -1, True
        col = pi.column(i)
        me = np.full(len(W2a), int(pos[i]), dtype=np.int64) if col is None else col.astype(np.int64)
    else:
        q = int(pos[i - 1])
        carry = bool(sh.has_park[q] and npark[q] > 0)
        if i not in pi.keys:
            branch, me = 1, _NONE
        else:
            branch, me = 2, pi.column(i).astype(np.int64)
    res = _config_x(
        _floats(U),
        _floats(s3.coef * np.asarray(main_a).astype(np.float64)),
        s3.fft,
        zL,
        zF,
        float(s3.fft[s3.zindex[L0], s3.zindex[F0]]),
        hl if both else -1,
        hf if both else -1,
        _floats(Prec),
        W1u,
        W2u,
        iL,
        iF,
        W1a,
        W2a,
        dep_ib,
        _ints(d_ob_a),
        _ints(d_ib_a),
        start,
        end,
        n_o,
        n_i,
        _PERIOD_OF,
        float(w),
        po.u0 is not None,
        pi.u0 is not None,
        branch,
        pv_last,
        me,
        int(pos[i]),
        q,
        carry,
        K,
    )
    status = res[0]
    if status == 1:
        return _joint_entry(s4, legs, variants, out, key, pos, w, start, end)
    for lk, paths, n, lo, keys, sums in ((ko, po, n_o, 0, res[1], res[2]), (ki, pi, n_i, n_o, res[3], res[4])):
        leg = legs.get(lk)
        if leg is None:
            mrows = L._mid(s3, key)[lk[0]]
            leg = legs[lk] = J._Leg(paths, lk[0], n, lo, pos[lo : lo + n], np.asarray(mrows, dtype=np.int64))
        elif (
            leg.P is not paths
            and leg.P.W is not paths.W  # an inbound leg's paths moved to another configuration keep their arrays
            and (len(leg.P.W) != len(paths.W) or not np.array_equal(np.asarray(leg.P.W), np.asarray(paths.W)))
        ):
            raise ValueError("stage6: one leg variant with different paths in two configurations")
        # the keys' columns in the order the keys come (``_Leg.add``'s dictionary, which only grows); a leg's keys are
        # most often its previous configuration's here, in the same order (the variant's other configurations), and
        # then their columns are those again and no key is new
        kb = keys.tobytes()
        last = getattr(leg, "_x_last", None)
        if last is not None and last[0] == kb and last[1] == keys.shape:
            cols = last[2]
        else:
            col = leg.col
            before = len(col)
            cols = np.array([col.setdefault(kk, len(col)) for kk in map(tuple, keys.tolist())], dtype=np.int64)
            leg._x_last = (kb, keys.shape, cols)
            if len(col) != before or len(leg.keys) != len(col):
                leg.keys = list(col)
        leg.parts.append((cols, sums.T))
    if status == 2:  # NumPy's einsum on the same arrays, as the per-step twin
        q2, c0, c1 = res[10], res[11], res[12]
        single = np.einsum("r,rk->k", W2a, _row_cells(q2, c1, K))
        pair = L._cell_sums(np.einsum("x,xa->a", W2a, q2), c0 * K + c1, K * K).reshape(K, K) if carry else None
        L._emit(out, int(pos[i]), q, single, pair, carry, w)
        return
    if len(res[5]):
        out.append(res[5:10])


def _short_leg_marginals(leg, start, end):
    """``joint._Leg.marginals`` of a leg of one or two trips with the compiled finish on (``laststop._finish``): every
    law one pattern of weight 1, the arguments ``_finish`` makes for ``laststop._finish_loop`` made at once."""
    Q = leg.total()
    U = len(leg.keys)
    n = leg.n
    keys = np.asarray(leg.keys, dtype=np.int64).reshape(U, -1)
    if leg.outbound:
        first = np.full(U, start, dtype=np.int64)
        last = start + keys[:, 0] if n > 1 else np.full(U, start, dtype=np.int64)
    else:
        first = end - keys[:, 1] if n > 1 else np.full(U, end, dtype=np.int64)
        last = np.full(U, end, dtype=np.int64)
    every = np.arange(U, dtype=np.int64)
    return L._finish_loop(
        np.ascontiguousarray(Q, dtype=np.float64),
        every,
        U,
        every,
        first,
        last,
        np.zeros((U, 0), dtype=np.int64),
        np.ones((1, U)),
        int(n),
        DP.NPER,
        I._PERIOD_OF.astype(np.int64),
    )


@nb.njit(nogil=True, cache=True)
def _leg_rows(W, Ms, Mp, positions, outbound, lo, col, prev_col, rows, has_park, npark):
    """``joint._emit_leg`` in one call: the rows of a leg variant's trips (the inbound first trip apart), trip by trip
    in order -- a trip that does not move: its marginals summed over the paths from 0 in path order (NumPy's einsums
    "r,rk->k" and "r,rjk->jk" for these operands), the pair's nonzero cells row-major where it carries parking, else
    the single's; a trip that moves with its paths (``col``: its column of ``rows``, -1 none): each path's cells
    times its weight (``laststop._emit_many``), the trip before it from its own column (``prev_col``) or fixed."""
    X, n, K = Ms.shape
    KK = K * K
    nmax = n * X * KK
    o_pos = np.empty(nmax, np.int64)
    o_prev = np.empty(nmax, np.int64)
    o_j = np.empty(nmax, np.int64)
    o_k = np.empty(nmax, np.int64)
    o_v = np.empty(nmax, np.float64)
    m = 0
    single = np.empty(K)
    pair = np.empty(KK)
    for li in range(n):
        if not outbound and li == 0:
            continue
        i = lo + li
        if col[li] < 0:
            r = positions[li]
            first = outbound and li == 0
            carry = (not first) and has_park[r - 1] and npark[r - 1] > 0
            prev = -1 if first else r - 1
            if carry:
                for c in range(KK):
                    pair[c] = 0.0
                for x in range(X):
                    w = W[x]
                    for jj in range(K):
                        for kk in range(K):
                            pair[jj * K + kk] += w * Mp[x, li, jj, kk]
                for c in range(KK):
                    if pair[c] > 0:
                        m = _put(o_pos, o_prev, o_j, o_k, o_v, m, r, prev, c // K, c % K, pair[c])
            else:
                for kk in range(K):
                    single[kk] = 0.0
                for x in range(X):
                    w = W[x]
                    for kk in range(K):
                        single[kk] += w * Ms[x, li, kk]
                for kk in range(K):
                    if single[kk] > 0:
                        m = _put(o_pos, o_prev, o_j, o_k, o_v, m, r, prev, -1, kk, single[kk])
            continue
        for x in range(X):
            me = rows[x, col[li]]
            if prev_col[li] >= 0:
                pv = rows[x, prev_col[li]]
            else:
                pv = positions[li - 1] if li > 0 else -1
            ok = pv >= 0
            safe = pv if ok else 0
            carry = ok and has_park[safe] and npark[safe] > 0 and i > 0
            w = W[x]
            if carry:
                for jj in range(K):
                    for kk in range(K):
                        p = Mp[x, li, jj, kk]
                        if p > 0:
                            m = _put(o_pos, o_prev, o_j, o_k, o_v, m, me, pv, jj, kk, p * w)
            else:
                for kk in range(K):
                    sv = Ms[x, li, kk]
                    if sv > 0:
                        m = _put(o_pos, o_prev, o_j, o_k, o_v, m, me, pv, -1, kk, sv * w)
    return _used(o_pos, o_prev, o_j, o_k, o_v, m)


def _emit_leg_x(out, leg, Ms, Mp, sh, npark):
    """``joint._emit_leg`` by ``_leg_rows`` (the same rows, in the same order, as one part); a model of one period
    a day with more than one path (NumPy's einsums would then sum along the contiguous axis) by the plain code."""
    from . import joint as J

    P, n, lo = leg.P, leg.n, leg.lo
    W = _floats(P.W)
    Ms = _floats(Ms)
    Mp = _floats(Mp)
    K = Ms.shape[2] if Ms.ndim == 3 else 0
    if Ms.ndim != 3 or Mp.ndim != 4 or Ms.shape[0] != len(W) or Ms.shape[1] < n or (K < 2 and len(W) > 1):
        return J._emit_leg(out, leg, Ms, Mp, sh, npark)
    keys = P.keys
    col = np.array([keys.index(lo + li) if (lo + li) in keys else -1 for li in range(n)], dtype=np.int64)
    prev_col = np.array([keys.index(lo + li - 1) if (lo + li - 1) in keys else -1 for li in range(n)], dtype=np.int64)
    rows = _ints(P.rows) if (col >= 0).any() else _NONE.reshape(0, 0)
    part = _leg_rows(W, Ms, Mp, leg.positions, bool(leg.outbound), int(lo), col, prev_col, rows, sh.has_park, npark)
    if len(part[0]):
        out.append(part)


def _joint_legs_rows(s4, d29, t, legs, out, start, end, cache):
    """``joint._legs_rows`` with the legs of one or two trips' marginals by ``_short_leg_marginals`` (when the batch
    mechanism is on, as the plain code's ``laststop._finish`` is) and each leg's rows in one call (``_emit_leg_x``);
    the other legs' marginals the plain code's."""
    sh, npark = s4.sh, s4.npark
    vec = [leg for leg in legs.values() if leg.vec]
    laws = (yield [leg.request(sh) for leg in vec]) if vec else []
    got = dict(zip([id(leg) for leg in vec], laws))
    short = speed.on("batch")
    for leg in legs.values():
        if short and not leg.vec and leg.n <= 2 and len(leg.keys):
            Ms, Mp = _short_leg_marginals(leg, start, end)
        else:
            Ms, Mp = leg.marginals(sh, d29, t, start, end, got.get(id(leg)), cache)
        _emit_leg_x(out, leg, Ms, Mp, sh, npark)
    return out


def tour_joint_g(s4, d29, t, entries, cache=None):
    """The twin of ``joint.tour_joint_g``: its rows, bit for bit -- each configuration by ``_joint_entry_x`` (one
    compiled call), the tour's start and end from one dict per tours table, the legs by ``_joint_legs_rows``."""
    from . import joint as J

    sh = s4.sh
    cache = {} if cache is None else cache
    out, legs, variants, vx = [], {}, {}, {}
    start = end = None
    for key, _lab, pos, w in entries:
        pos = _ints(pos)
        s0, e0 = _start_end(sh, key)
        if start is None:
            start, end = s0, e0
        elif (s0, e0) != (start, end):
            raise ValueError("stage6: the configurations of a tour with different start or end")
        _joint_entry_x(J, s4, legs, vx, variants, out, key, pos, w, start, end)
    return (yield from _joint_legs_rows(s4, d29, t, legs, out, start, end, cache))


# ---------------------------------------------------------------- the helpers every level's per-tour code calls
#
# laststop's ``_by_law``, ``_emit_many`` and ``_unique_rows`` (Stage 5's and Stage 6's) and the joint pass's #28 per
# pair of zones (``joint.p28_pairs``), compiled: the same numbers, bit for bit (on 36 zones every table file has the
# same bytes with and without them).  Inputs outside a kernel's case go to the plain code (``.plain``).


@nb.njit(nogil=True, cache=True)
def _by_law_sum(q, inverse, U):
    X, A = q.shape
    out = np.zeros((U, X))
    for a in range(A):
        u = inverse[a]
        for x in range(X):
            out[u, x] += q[x, a]
    return out


def by_law(q, inverse, U):
    """``laststop._by_law``: every out[u, x] from 0.0 adds q[x, a] for the alternatives a of law u in ascending order
    (np.add.at's order), and the same transposed view of a C-ordered (U, X) array."""
    if not (
        isinstance(q, np.ndarray)
        and isinstance(inverse, np.ndarray)
        and q.dtype == np.float64
        and q.ndim == 2
        and inverse.dtype == np.int64
        and inverse.ndim == 1
        and len(inverse) == q.shape[1]
        and isinstance(U, (int, np.integer))
        and U > 0
        and q.shape[0] > 0
        and q.shape[1] > 0
        and int(inverse.min()) >= 0
        and int(inverse.max()) < U
    ):
        return L._by_law.plain(q, inverse, U)
    return _by_law_sum(q, inverse, int(U)).T


@nb.njit(nogil=True, cache=True)
def _emit_rows(me, pv, singles, pairs, carry, w):
    X, K = singles.shape
    KK = K * K
    n = 0
    for x in range(X):
        if carry[x]:
            for c in range(KK):
                if pairs[x, c] > 0:
                    n += 1
        else:
            for c in range(K):
                if singles[x, c] > 0:
                    n += 1
    o_me = np.empty(n, me.dtype)
    o_pv = np.empty(n, pv.dtype)
    o_j = np.empty(n, np.int64)
    o_k = np.empty(n, np.int64)
    o_v = np.empty(n, np.float64)
    i = 0
    for x in range(X):
        if carry[x]:
            for c in range(KK):
                p = pairs[x, c]
                if p > 0:
                    o_me[i], o_pv[i], o_j[i], o_k[i], o_v[i] = me[x], pv[x], c // K, c % K, p * w[x]
                    i += 1
        else:
            for c in range(K):
                s = singles[x, c]
                if s > 0:
                    o_me[i], o_pv[i], o_j[i], o_k[i], o_v[i] = me[x], pv[x], -1, c, s * w[x]
                    i += 1
    return o_me, o_pv, o_j, o_k, o_v


def emit_many(out, me, pv, singles, pairs, carry, w):
    """``laststop._emit_many`` in two compiled passes over the paths (count, fill), in the same order: the same rows,
    the same products (cell x w[x], one multiplication), the same dtypes."""
    X = len(me)
    ok = (
        isinstance(me, np.ndarray)
        and isinstance(pv, np.ndarray)
        and isinstance(singles, np.ndarray)
        and isinstance(pairs, np.ndarray)
        and isinstance(carry, np.ndarray)
        and isinstance(w, np.ndarray)
        and me.dtype == np.int64
        and pv.dtype == np.int64
        and singles.dtype == np.float64
        and pairs.dtype == np.float64
        and carry.dtype == np.bool_
        and w.dtype == np.float64
        and me.ndim == 1
        and pv.ndim == 1
        and carry.ndim == 1
        and w.ndim == 1
        and singles.ndim == 2
        and pairs.ndim == 2
        and len(pv) == X
        and len(carry) == X
        and len(w) == X
        and singles.shape[0] == X
        and pairs.shape[0] == X
        and pairs.shape[1] == singles.shape[1] ** 2
    )
    if not ok:
        return L._emit_many.plain(out, me, pv, singles, pairs, carry, w)
    out.append(_emit_rows(me, pv, singles, pairs, carry, w))


@nb.njit(nogil=True, cache=True)
def _unique_kernel(k):
    """(the first index of each distinct row in the rows' lexicographic order, each row's distinct index, fitted)."""
    n, c = k.shape
    lo = k[0].copy()
    hi = k[0].copy()
    for i in range(1, n):
        for j in range(c):
            v = k[i, j]
            if v < lo[j]:
                lo[j] = v
            if v > hi[j]:
                hi[j] = v
    bits = np.zeros(c, np.int64)
    total = 0
    for j in range(c):
        span = hi[j] - lo[j]
        if span < 0:
            return np.zeros(0, np.int64), np.zeros(0, np.int64), False
        b = 0
        while b < 63 and (span >> b) > 0:
            b += 1
        bits[j] = b
        total += b
    if total > 62:
        return np.zeros(0, np.int64), np.zeros(0, np.int64), False
    code = np.zeros(n, np.int64)
    for i in range(n):
        x = 0
        for j in range(c):
            x = (x << bits[j]) | (k[i, j] - lo[j])
        code[i] = x
    order = _order(code)
    first = np.empty(n, np.int64)
    inverse = np.empty(n, np.int64)
    u = -1
    for jj in range(n):
        i = order[jj]
        if jj == 0 or code[i] != code[order[jj - 1]]:
            u += 1
            first[u] = i
        inverse[i] = u
    return first[: u + 1], inverse, True


def unique_rows(keys):
    """``laststop._unique_rows`` in one compiled call: the rows packed into one integer each (order-preserving),
    sorted stably, the first row of each run kept -- np.unique's rows and inverse."""
    keys = np.asarray(keys)
    if keys.ndim != 2 or keys.dtype.kind not in "iu" or not len(keys) or not keys.shape[1]:
        return L._unique_rows.plain(keys)
    first, inverse, fitted = _unique_kernel(np.ascontiguousarray(keys.astype(np.int64, copy=False)))
    if not fitted:
        return L._unique_rows.plain(keys)
    return keys[first], inverse


def p28_pairs(U, c, f, f0):
    """``joint.p28_pairs`` by ``_p28u`` (#28's softmax per pair of zones, the plain code's NumPy lines' numbers)."""
    U = np.ascontiguousarray(U, dtype=np.float64)
    c = np.ascontiguousarray(c, dtype=np.float64).reshape(-1)
    f = np.ascontiguousarray(f, dtype=np.float64)
    if U.ndim != 1 or len(c) != len(U) or f.ndim != 2 or len(U) == 0:
        from . import joint as J

        return J.p28_pairs.plain(U, c, f, f0)
    return _p28u(U, c, f, float(f0))


@nb.njit(nogil=True, cache=True)
def _counting(key, kmax):
    n = key.shape[0]
    counts = np.zeros(kmax + 2, np.int64)
    for i in range(n):
        counts[key[i] + 1] += 1
    for v in range(1, kmax + 2):
        counts[v] += counts[v - 1]
    order = np.empty(n, np.int64)
    for i in range(n):
        v = key[i]
        order[counts[v]] = i
        counts[v] += 1
    return order


def stable_order(key):
    """``cells._stable_order`` by counting: the keys are small non-negative integers (a trip's
    position x the periods + its period), and a stable sort's permutation is unique (keys ascending, equal keys in
    their input order), so the counting sort gives the same one.  Keys outside [0, 2**26) go to the plain code."""
    if isinstance(key, np.ndarray) and key.dtype == np.int64 and key.ndim == 1 and len(key):
        lo, hi = int(key.min()), int(key.max())
        if lo >= 0 and hi < 2**26:
            return _counting(key, hi)
    from . import cells as C

    return C._stable_order.plain(key)
