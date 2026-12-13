"""Expected tables from expansion rows, by (trip position, period) aggregates.

An expansion row (pos, prev, j, k, w) is a trip departing in skim period k with weight w; when j >= 0 its
predecessor ``prev`` departs in period j and carries parking options.  For every matrix mode m with
P30[pos, k, m] > 0, with s = P30[pos, k, m] * fv(pos, m) (fv: the tour's participants, divided by the mode's
occupancy constant where it has one, ``leaf.OCC``), the row adds to every table period counting skim period k
(``leaf.covers``):
  * an auto mode: s * w * oq(o) * dq(d) at every origin option o and destination option d; the destination options
    are the trip's parking distribution (or its destination), the origin options the predecessor's parking zones
    with q = p_auto(prev | j) * P_park (the rest, 1 - sum q, on the trip's origin) when the row carries parking, else
    the trip's origin;
  * another mode: s * w at (origin, destination).
The rows of one (pos, k) share s and the destination options, so their sum is s * outer(A, dq) with A the sum over
the rows of w * oq, a distribution over origin zones: one block per (pos, k) instead of one per row.  A zero term
still makes its cell.  The cells come from a hash of (table, origin, destination) in numba; each cell's terms are
added in (pos, k) order, the rows of a block in their input order, so equal rows in equal order give equal bits (the
degenerate checks).  The faster twin (``cell_pairs``) looks a block's pair of zones up once for all its auto modes;
a cell's terms and their order are the same.

Zones are positions here: a zone's place in the land use (``Shard.zones``, the order of the matrices #34 writes),
whatever its id; the tables' origins and destinations are those positions.
"""

from __future__ import annotations

import numba as nb
import numpy as np

from atgraph.engine import speed


def _kept_zone_positions():
    """``zone_positions`` kept by the identity of its two arrays: a shard's trips' origins,
    destinations and parking zones are looked up again for every batch of tours of a pass, the same arrays of the same
    shard.  The arrays are held while kept, so an identity is never reused while it is a key; at most three pairs (a
    pass's origins, destinations and parking zones), a fourth empties the store."""
    kept = {}

    def zone_positions_kept(zones, ids):
        key = (id(zones), id(ids))
        hit = kept.get(key)
        if hit is not None and hit[0] is zones and hit[1] is ids:
            return hit[2]
        pos = zone_positions.plain(zones, ids)
        if len(kept) >= 3:
            kept.clear()
        kept[key] = (zones, ids, pos)
        return pos

    return zone_positions_kept


@speed.faster("share", _kept_zone_positions)
def zone_positions(zones, ids):
    """Each zone id's position in ``zones`` (the land use's ids, in its order)."""
    zones = np.asarray(zones, dtype=np.int64)
    ids = np.asarray(ids, dtype=np.int64)
    if len(ids) == 0:
        return np.zeros(0, np.int64)
    order = np.argsort(zones, kind="stable")
    pos = order[np.minimum(np.searchsorted(zones, ids, sorter=order), len(zones) - 1)]
    if not (zones[pos] == ids).all():
        raise ValueError("a zone that the land use does not list")
    return pos.astype(np.int64)


@nb.njit(cache=True)
def _slot(keys, used, key, shift, mask):
    """Open addressing with linear probing; Fibonacci hashing (the product's high bits)."""
    h = np.int64((np.uint64(key) * np.uint64(11400714819323198485)) >> np.uint64(shift))
    while used[h] and keys[h] != key:
        h = (h + 1) & mask
    return h


@nb.njit(cache=True)
def _accumulate(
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
    cap_bits,
):
    """Every table's cells: key = (col * n_tab_periods + p) * z * z + o * z + d, with ``origin``, ``dest`` and
    ``park_zone`` zone positions (0 .. z - 1).  Returns the hash (keys, sums, used), the number of cells (-1: a new
    cell would take the hash past half full, call again larger -- tested before every new cell, so a slot is always
    free for the probing to end at) and the count of non-finite probabilities met (#30 at a reachable period, or a
    carried predecessor's)."""
    cap = np.int64(1) << cap_bits
    mask = cap - 1
    shift = 64 - cap_bits
    keys = np.zeros(cap, np.int64)
    vals = np.zeros(cap, np.float64)
    used = np.zeros(cap, np.bool_)
    nused = 0
    bad = 0
    A = np.zeros(z, np.float64)
    mark = np.zeros(z, np.int64)
    touched = np.empty(z, np.int64)
    ncols = P30.shape[2]
    ntp = covers.shape[0]
    auto_cols = np.flatnonzero(is_auto)
    nauto = auto_cols.shape[0]
    zz64 = np.int64(z) * np.int64(z)
    for g in range(starts.shape[0] - 1):
        a, b = starts[g], starts[g + 1]
        r0 = order[a]
        p = pos[r0]
        k = kk[r0]
        o_trip = origin[p]
        epoch = g + 1
        nt = 0
        wsum = 0.0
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
                        bad += 1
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
        for col in range(ncols):
            if not in_matrix[col]:
                continue
            pe = P30[p, k, col]
            if not np.isfinite(pe):
                bad += 1
                continue
            if not (pe > 0):
                continue
            fv = part[p] / occ[col] if occ[col] > 0 else part[p] * 1.0
            s = pe * fv
            for tp in range(ntp):
                if not covers[tp, k]:
                    continue
                base = np.int64(col * ntp + tp) * zz64
                if is_auto[col]:
                    for ti in range(nt):
                        oz = touched[ti]
                        av = s * A[oz]
                        orow = base + np.int64(oz) * z
                        if has_park[p]:
                            for t in range(d0, d1):
                                key = orow + park_zone[t]
                                h = _slot(keys, used, key, shift, mask)
                                if not used[h]:
                                    if (nused + 1) * 2 > cap:
                                        return keys, vals, used, -1, bad
                                    used[h] = True
                                    keys[h] = key
                                    nused += 1
                                vals[h] += av * park_p[t]
                        else:
                            key = orow + dest[p]
                            h = _slot(keys, used, key, shift, mask)
                            if not used[h]:
                                if (nused + 1) * 2 > cap:
                                    return keys, vals, used, -1, bad
                                used[h] = True
                                keys[h] = key
                                nused += 1
                            vals[h] += av
                else:
                    key = base + np.int64(o_trip) * z + dest[p]
                    h = _slot(keys, used, key, shift, mask)
                    if not used[h]:
                        if (nused + 1) * 2 > cap:
                            return keys, vals, used, -1, bad
                        used[h] = True
                        keys[h] = key
                        nused += 1
                    vals[h] += s * wsum
    return keys, vals, used, nused, bad


_LAST_CELLS = [0]  # the last table's cell count in this process (the next hash's first size)


def _by_pair():
    from . import cell_pairs

    return cell_pairs.cells


@speed.faster("batch", _by_pair)
def _cells(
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
    """Every table's cells in the order of their keys: (keys, sums, the count of non-finite probabilities met) --
    the kernel's hash (``_accumulate``), its cells in use, sorted.  ``cap_bits``: the hash starts with
    2 ** cap_bits slots (the tests'); else it is sized to the cells (2.5 times the process's last count, a
    first call 2^22).  A hash that a new cell would take past half full is filled again from the start with twice
    the slots.  The cells, their sums and their order do not depend on the size."""
    if cap_bits is None:
        last = _LAST_CELLS[0]
        cap_bits = max(18, int(2.5 * last).bit_length()) if last else 22
    while True:
        keys, vals, used, nused, bad = _accumulate(
            order, starts, pos, prev, jj, kk, w, P30, origin, dest, part, has_park, park_ptr, park_zone, park_p,
            is_auto, in_matrix, occ, covers, z, int(cap_bits),
        )  # fmt: skip
        if nused >= 0:
            break
        cap_bits += 1
    _LAST_CELLS[0] = int(nused)
    k, v = keys[used], vals[used]
    o = np.argsort(k)
    return k[o], v[o], bad


def _compiled_stable_order():
    from . import tour_rows

    return tour_rows.stable_order


@speed.faster("compile", _compiled_stable_order)
def _stable_order(key):
    """The rows' order by ``key`` (int64), equal keys in their input order: ``np.argsort(key, kind="stable")``."""
    return np.argsort(key, kind="stable").astype(np.int64)


def tables(sh, leaf, rows, skim_labels=("EA", "AM", "MD", "PM", "EV"), cap_bits=None, tour_weights=None):
    """{table name: (o, d, v)} (zone positions in ``sh.zones``, before #34's division by the sample rate) of expansion
    rows (pos, prev, j, k, w); tables in #30's mode order, then the leaf's periods; a table without cells is left
    out.  ``tour_weights`` (Stage 5, a world's tables): a weight for every tour id of ``sh.tour``, by which each row
    of the tour's trips is multiplied."""
    pos, prev, jj, kk, w = (np.asarray(x) for x in rows)
    pos = pos.astype(np.int64)
    prev = prev.astype(np.int64)
    jj = jj.astype(np.int64)
    kk = kk.astype(np.int64)
    w = w.astype(np.float64)
    if tour_weights is not None:
        by_position = tour_weights.reindex(np.asarray(sh.tour, dtype=np.int64)).to_numpy(np.float64)
        if np.isnan(by_position).any():
            raise ValueError("a trip of a tour that has no weight in the world")
        w = w * by_position[pos]
    carry = jj >= 0
    npark = np.diff(sh.park_ptr)
    if carry.any() and not (npark[prev[carry]] > 0).all():
        raise AssertionError("a row carries parking from a predecessor without parking options")
    key = pos * len(skim_labels) + kk
    order = _stable_order(key)
    ks = key[order]
    starts = np.r_[0, np.flatnonzero(ks[1:] != ks[:-1]) + 1, len(ks)].astype(np.int64)
    alts = list(sh.alternatives)
    is_auto = np.array([m in leaf.AUTO for m in alts])
    in_matrix = np.array([m in leaf.MATRIX_MODES for m in alts])
    occ = np.array([float(leaf.OCC.get(m, 0.0)) for m in alts])
    covers = leaf.covers_matrix(list(skim_labels))
    part = np.asarray(sh.participants, dtype=np.int64)
    if sh.zones is None:
        raise ValueError("the shard names no zones (the land use's ids, in its order)")
    z = len(sh.zones)
    origin, dest, park = (zone_positions(sh.zones, x) for x in (sh.origin, sh.dest, sh.park_zone))
    k_, v_, bad = _cells(
        order, starts, pos, prev, jj, kk, w, sh.P30, origin, dest, part, sh.has_park, sh.park_ptr, park, sh.park_p,
        is_auto, in_matrix, occ, covers, z, cap_bits,
    )  # fmt: skip
    if bad:
        raise AssertionError(f"{bad} probabilities of #30 missing at a reachable period")
    zz = z * z
    tab = k_ // zz
    cell = k_ - tab * zz
    bounds = np.searchsorted(tab, np.arange(len(alts) * covers.shape[0] + 1))
    out = {}
    for col, mode in enumerate(alts):
        for tp, per in enumerate(leaf.PERIODS):
            t = col * covers.shape[0] + tp
            lo, hi = bounds[t], bounds[t + 1]
            if hi > lo:
                c = cell[lo:hi]
                out[f"{mode}_{per}"] = (c // z, c % z, v_[lo:hi])
    return out
