"""The expected tables' cells with one look-up for a block's auto modes: the faster twin of ``cells._cells``.

``cells._accumulate`` keeps one sum per cell -- (table, origin, destination), a table being a mode and a period --
and looks the cell up in its hash for every term.  A block of rows (one trip position and skim period) adds, for
every auto mode that has a probability there, at the same pairs of zones: each origin option by each destination
option.  Here the auto modes' hash is by (table period, origin, destination), and a slot holds the sums of all the
auto modes side by side, so one look-up serves every auto mode of the block.  The other modes add at one pair of
zones a block; their hash stays by cell, a slot's key and sum side by side.

The same cells with the same bits: a cell's sum gets the terms the plain kernel gives it, each the same product,
in the same order from 0.0.  For one cell that order is the blocks', then the origin options', then the destination
options'; the plain loops and these visit *different* cells in another order, never the terms of one cell.  A slot
marks which auto modes have a cell at its pair (a zero term still makes its cell, and a mode without a probability
in every block that reaches the pair has none), and ``cells`` sorts the cells by key as the plain function does, so
nothing depends on a slot's place or on the hashes' sizes.

A hash is doubled where it is, never filled again: ``_fill`` stops before a block whose pairs or cells might take
a hash past half full, ``cells`` moves every slot to a hash of the size needed and calls it again from that block.
The loops themselves never see a hash change (a compiled loop that may replace its arrays pays for it at every
look-up).

Two things beside the look-ups, both of them only where the same bits are kept: a hash's memory is made so that
the system may hand it out in large pages (``_hash``: a table's look-ups land all over it), and the cells are put
in the order of their keys by counting passes (``_in_order``) -- the keys are all different, so there is one order.
"""

from __future__ import annotations

import numba as nb
import numpy as np

from . import cells as C

MODES = 62  # the auto modes a slot's mark has a bit for; a model with more keeps the plain kernel
_FIBONACCI = np.uint64(11400714819323198485)
_LAST = [0, 0]  # the last table's pairs (auto modes) and cells (other modes) in this process: the next sizes


@nb.njit(cache=True)
def _find(ri, key1, shift, mask, width):
    """The slot that holds ``key1`` (a key plus one; 0 marks a free slot), or the free slot where it goes: open
    addressing with linear probing, Fibonacci hashing (the product's high bits).  A slot is ``width`` values."""
    h = np.int64((np.uint64(key1) * _FIBONACCI) >> np.uint64(shift))
    while True:
        k = ri[h * width]
        if k == key1 or k == 0:
            return h
        h = (h + 1) & mask


def _hash(slots, width):
    """An empty hash of ``slots`` slots: zeros.  Made with ``np.empty`` and filled, not with ``np.zeros``: for an
    array of 4 MB and more NumPy then asks the system for large pages (where the system gives them on request),
    and a table's look-ups land all over its hash -- with ordinary pages nearly each one waits for the page's
    address to be found.  The zeros are the same bits either way."""
    rf = np.empty(slots * width, np.float64)
    rf.fill(0.0)
    return rf


@nb.njit(cache=True)
def _move(ri, ri2, width, bits):
    """Every slot in use of ``ri`` put at its place in ``ri2`` (2 ** ``bits`` slots, all free), its values as they
    are."""
    mask = (np.int64(1) << bits) - 1
    shift = 64 - bits
    for h in range(ri.shape[0] // width):
        key1 = ri[h * width]
        if key1 != 0:
            b2 = _find(ri2, key1, shift, mask, width) * width
            for i in range(width):
                ri2[b2 + i] = ri[h * width + i]


def _grown(rf, width, bits):
    """A hash of 2 ** ``bits`` slots that holds ``rf``'s slots."""
    rf2 = _hash(1 << bits, width)
    _move(rf.view(np.int64), rf2.view(np.int64), width, bits)
    return rf2


@nb.njit(cache=True)
def _fill(
    order,
    starts,
    pos,
    prev,
    jj,
    kk,
    w,
    P30,
    origin,
    dest,
    part,
    has_park,
    park_ptr,
    park_zone,
    park_p,
    is_auto,
    in_matrix,
    occ,
    covers,
    z,
    fa,
    bits_a,
    npairs,
    fc,
    bits_c,
    ncells,
    g0,
):
    """``cells._accumulate``'s terms from block ``g0`` on, added into the two hashes.

    The hashes are float64 arrays read as int64 too where a slot holds integers.  The auto modes' (``fa``, 2 **
    bits_a slots holding ``npairs`` keys): a slot is (key + 1, a mark, one sum for each auto mode with tables), key =
    tp * z * z + o * z + d; the mark's bit c is set when the c-th such mode has a cell at the pair.  The other
    modes' (``fc``, 2 ** bits_c slots holding ``ncells`` keys): a slot is (key + 1, the sum), key as the plain
    kernel's.

    Returns (g, npairs, ncells, bad, pairs, cells).  g is the number of blocks when all are done; else the block it
    stopped before, having added nothing of it, because that block may make ``pairs`` new pairs and ``cells`` new
    cells and one of the hashes would pass half full -- so a slot is always free for the probing to end at.
    ``bad``: the non-finite probabilities met in the blocks done in this call."""
    ia = fa.view(np.int64)
    ic = fc.view(np.int64)
    ncols = P30.shape[2]
    ntp = covers.shape[0]
    nblocks = starts.shape[0] - 1
    auto_cols = np.flatnonzero(is_auto)
    nauto = auto_cols.shape[0]
    zz64 = np.int64(z) * np.int64(z)
    place = np.full(ncols, -1, np.int64)  # a column's place among the auto modes with tables
    K = 0
    for col in range(ncols):
        if is_auto[col] and in_matrix[col]:
            place[col] = K
            K += 1
    wa = K + 2
    cap_a = np.int64(1) << bits_a
    mask_a = cap_a - 1
    shift_a = 64 - bits_a
    cap_c = np.int64(1) << bits_c
    mask_c = cap_c - 1
    shift_c = 64 - bits_c
    counted = np.zeros(covers.shape[1], np.int64)  # the table periods that count a skim period
    for tp in range(ntp):
        for k in range(covers.shape[1]):
            if covers[tp, k]:
                counted[k] += 1
    bad = 0
    A = np.zeros(z, np.float64)
    mark = np.zeros(z, np.int64)
    touched = np.empty(z, np.int64)
    act = np.empty(K, np.int64)  # the block's auto modes with a probability: their places, and s
    act_s = np.empty(K, np.float64)
    av = np.empty(K, np.float64)
    oth = np.empty(ncols, np.int64)  # the block's other modes with a probability: their columns, and s
    oth_s = np.empty(ncols, np.float64)
    for g in range(g0, nblocks):
        a, b = starts[g], starts[g + 1]
        r0 = order[a]
        p = pos[r0]
        k = kk[r0]
        o_trip = origin[p]
        epoch = g + 1
        nt = 0
        wsum = 0.0
        bad_g = 0
        for i in range(a, b):
            r = order[i]
            wr = w[r]
            wsum += wr
            if jj[r] >= 0:
                q0 = prev[r]
                j = jj[r]
                pa = 0.0
                for c in range(nauto):
                    x = P30[q0, j, auto_cols[c]]
                    if not np.isfinite(x):
                        bad_g += 1
                    pa = x if c == 0 else pa + x
                s0, s1 = park_ptr[q0], park_ptr[q0 + 1]
                tot = 0.0
                for t in range(s0, s1):
                    tot = tot + pa * park_p[t]
                rest = 1.0 - tot
                matched = False
                for t in range(s0, s1):
                    zo = park_zone[t]
                    q = pa * park_p[t]
                    if zo == o_trip and rest != 0.0:
                        q = q + rest
                        matched = True
                    if mark[zo] != epoch:
                        mark[zo] = epoch
                        A[zo] = 0.0
                        touched[nt] = zo
                        nt += 1
                    A[zo] += wr * q
                if rest != 0.0 and not matched:
                    if mark[o_trip] != epoch:
                        mark[o_trip] = epoch
                        A[o_trip] = 0.0
                        touched[nt] = o_trip
                        nt += 1
                    A[o_trip] += wr * rest
            else:
                if mark[o_trip] != epoch:
                    mark[o_trip] = epoch
                    A[o_trip] = 0.0
                    touched[nt] = o_trip
                    nt += 1
                A[o_trip] += wr
        d0, d1 = park_ptr[p], park_ptr[p + 1]
        na = 0
        no = 0
        marks = np.int64(0)
        for col in range(ncols):
            if not in_matrix[col]:
                continue
            pe = P30[p, k, col]
            if not np.isfinite(pe):
                bad_g += 1
                continue
            if not (pe > 0):
                continue
            fv = part[p] / occ[col] if occ[col] > 0 else part[p] * 1.0
            s = pe * fv
            if is_auto[col]:
                act[na] = place[col]
                act_s[na] = s
                na += 1
                marks |= np.int64(1) << place[col]
            else:
                oth[no] = col
                oth_s[no] = s
                no += 1
        # the most this block can add; a hash that might pass half full is grown first (by ``cells``)
        pairs = 0
        if na > 0:
            pairs = counted[k] * nt * (d1 - d0 if has_park[p] else 1)
        new = counted[k] * no
        if (npairs + pairs) * 2 > cap_a or (ncells + new) * 2 > cap_c:
            return g, npairs, ncells, bad, pairs, new
        bad += bad_g
        for tp in range(ntp):
            if not covers[tp, k]:
                continue
            if na > 0:
                tbase = np.int64(tp) * zz64 + 1
                for ti in range(nt):
                    oz = touched[ti]
                    for i in range(na):
                        av[i] = act_s[i] * A[oz]
                    orow = tbase + np.int64(oz) * z
                    if has_park[p]:
                        for t in range(d0, d1):
                            key1 = orow + park_zone[t]
                            sb = _find(ia, key1, shift_a, mask_a, wa) * wa
                            if ia[sb] == 0:
                                ia[sb] = key1
                                npairs += 1
                            ia[sb + 1] |= marks
                            pp = park_p[t]
                            for i in range(na):
                                fa[sb + 2 + act[i]] += av[i] * pp
                    else:
                        key1 = orow + dest[p]
                        sb = _find(ia, key1, shift_a, mask_a, wa) * wa
                        if ia[sb] == 0:
                            ia[sb] = key1
                            npairs += 1
                        ia[sb + 1] |= marks
                        for i in range(na):
                            fa[sb + 2 + act[i]] += av[i]
            for i in range(no):
                key1 = np.int64(oth[i] * ntp + tp) * zz64 + np.int64(o_trip) * z + dest[p] + 1
                sb = _find(ic, key1, shift_c, mask_c, 2) * 2
                if ic[sb] == 0:
                    ic[sb] = key1
                    ncells += 1
                fc[sb + 1] += oth_s[i] * wsum
    return nblocks, npairs, ncells, bad, 0, 0


@nb.njit(cache=True)
def _emitted(fa, fc, is_auto, in_matrix, ntp, z):
    """The cells of the two hashes, in no order: (keys, sums), the keys as the plain kernel's."""
    ia = fa.view(np.int64)
    ic = fc.view(np.int64)
    K = 0
    for col in range(is_auto.shape[0]):
        if is_auto[col] and in_matrix[col]:
            K += 1
    cols = np.empty(K, np.int64)  # the column of each place
    K = 0
    for col in range(is_auto.shape[0]):
        if is_auto[col] and in_matrix[col]:
            cols[K] = col
            K += 1
    wa = K + 2
    slots_a = ia.shape[0] // wa
    slots_c = ic.shape[0] // 2
    n = 0
    for h in range(slots_a):
        m = ia[h * wa + 1]
        while m != 0:
            n += 1
            m &= m - 1
    for h in range(slots_c):
        if ic[h * 2] != 0:
            n += 1
    keys = np.empty(n, np.int64)
    vals = np.empty(n, np.float64)
    n = 0
    per = np.int64(ntp) * np.int64(z) * np.int64(z)
    for h in range(slots_a):
        sb = h * wa
        if ia[sb] != 0:
            m = ia[sb + 1]
            for c in range(K):
                if (m >> c) & 1:
                    keys[n] = cols[c] * per + (ia[sb] - 1)
                    vals[n] = fa[sb + 2 + c]
                    n += 1
    for h in range(slots_c):
        if ic[h * 2] != 0:
            keys[n] = ic[h * 2] - 1
            vals[n] = fc[h * 2 + 1]
            n += 1
    return keys, vals


@nb.njit(cache=True)
def _pass(k_in, v_in, k_out, v_out, shift, count):
    """One counting pass: the keys (less their minimum) and their sums from one pair of arrays to the other, by the
    11 bits of the key at ``shift``, equal digits in the order they come in."""
    n = k_in.shape[0]
    count[:] = 0
    for i in range(n):
        count[((k_in[i] >> shift) & 2047) + 1] += 1
    for d in range(2048):
        count[d + 1] += count[d]
    for i in range(n):
        d = (k_in[i] >> shift) & 2047
        j = count[d]
        count[d] = j + 1
        k_out[j] = k_in[i]
        v_out[j] = v_in[i]


@nb.njit(cache=True)
def _in_order(keys, vals):
    """(the keys ascending, their sums, True): what ``np.argsort(keys)`` gives for keys that are all different, by
    counting passes over the 11-bit digits of key - min from the lowest -- a pass keeps the order of equal digits,
    so the last one leaves the keys in order.  The passes go from one pair of arrays to the other and back (no
    array changes its name in a loop).  A negative key (the kernel makes none) gives (keys, vals, False): the
    caller sorts."""
    n = keys.shape[0]
    if n == 0:
        return keys, vals, True
    lo = keys[0]
    hi = keys[0]
    for i in range(1, n):
        if keys[i] < lo:
            lo = keys[i]
        if keys[i] > hi:
            hi = keys[i]
    if lo < 0:
        return keys, vals, False
    span = hi - lo
    passes = 0
    while passes < 6 and (span >> (11 * passes)) > 0:
        passes += 1
    ka = np.empty(n, np.int64)
    va = np.empty(n, np.float64)
    for i in range(n):
        ka[i] = keys[i] - lo
        va[i] = vals[i]
    kb = np.empty(n, np.int64)
    vb = np.empty(n, np.float64)
    count = np.empty(2049, np.int64)
    for p in range(passes):
        if p % 2 == 0:
            _pass(ka, va, kb, vb, 11 * p, count)
        else:
            _pass(kb, vb, ka, va, 11 * p, count)
    if passes % 2 == 1:
        for i in range(n):
            kb[i] += lo
        return kb, vb, True
    for i in range(n):
        ka[i] += lo
    return ka, va, True


def cells(
    order,
    starts,
    pos,
    prev,
    jj,
    kk,
    w,
    P30,
    origin,
    dest,
    part,
    has_park,
    park_ptr,
    park_zone,
    park_p,
    is_auto,
    in_matrix,
    occ,
    covers,
    z,
    cap_bits=None,
):
    """``cells._cells`` with one look-up for a block's auto modes: the same keys in order, the same sums by bits.
    ``cap_bits``: both hashes start with 2 ** cap_bits slots (the tests'); else each is sized to 2.5 times what the
    process's last table put in it, 2^12 slots at least."""
    is_auto = np.asarray(is_auto)
    in_matrix = np.asarray(in_matrix)
    width = int(np.count_nonzero(is_auto & in_matrix)) + 2
    if width - 2 > MODES:
        return C._cells.plain(
            order, starts, pos, prev, jj, kk, w, P30, origin, dest, part, has_park, park_ptr, park_zone, park_p,
            is_auto, in_matrix, occ, covers, z, cap_bits,
        )  # fmt: skip
    if cap_bits is None:
        bits_a = max(12, int(2.5 * _LAST[0]).bit_length())
        bits_c = max(12, int(2.5 * _LAST[1]).bit_length())
    else:
        bits_a = bits_c = int(cap_bits)
    fa = _hash(1 << bits_a, width)
    fc = _hash(1 << bits_c, 2)
    blocks = len(starts) - 1
    g = npairs = ncells = bad = 0
    while True:
        g, npairs, ncells, more, pairs, new = _fill(
            order, starts, pos, prev, jj, kk, w, P30, origin, dest, part, has_park, park_ptr, park_zone, park_p,
            is_auto, in_matrix, occ, covers, z, fa, bits_a, npairs, fc, bits_c, ncells, g,
        )  # fmt: skip
        bad += int(more)
        if g >= blocks:
            break
        grown = bits_a
        while (npairs + pairs) * 2 > (1 << grown):
            grown += 1
        if grown > bits_a:
            fa, bits_a = _grown(fa, width, grown), grown
        grown = bits_c
        while (ncells + new) * 2 > (1 << grown):
            grown += 1
        if grown > bits_c:
            fc, bits_c = _grown(fc, 2, grown), grown
    _LAST[0], _LAST[1] = int(npairs), int(ncells)
    keys, vals = _emitted(fa, fc, is_auto, in_matrix, covers.shape[0], z)
    k, v, ordered = _in_order(keys, vals)
    if not ordered:
        o = np.argsort(keys)
        k, v = keys[o], vals[o]
    return k, v, bad
