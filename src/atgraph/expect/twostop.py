"""Stage 4: the first stop of every leg with two stops integrated too, on top of stage 3.

    E[tables] = sum_tour sum_(p_ob, p_ib) W(p_ob) W(p_ib) E_28-31[tables | the legs' stops on the paths p_ob, p_ib]

A leg's path fixes the stops that move:
  * a leg with two stops and stage 4 inputs: (z1, z2), W = w1(z1) w2(z2 | z1); w1 is #26's probabilities on the first
    stop's drawn sample, w2(. | z1) the last stop's sample and probabilities had the first stop been z1
    (``base.EngineBase.p26_counterfactual``; at the drawn z1 they are stage 3's candidates bit for bit);
  * another leg with stops: stage 3's candidates of its last stop (the earlier stops of a three-stop leg as drawn);
  * a leg without stops: one path, weight 1.
Given the paths the legs are stage 3's: the trips into and out of the moving stops are virtual rows (stage 3's for
the drawn first stop; for another z1: trip 1 into z1, trip 2 from z1 to each z2, and trip 3 out of each z2 that is
not in the drawn sample, the others shared with stage 3), with #30 and #31 evaluated for them
(``base.stage4_inputs``) and trip 2's #29 row computed again for (z1, z2), as stage 3 does for the trip into the last
stop.  #28 reads LAST_OB_STOP (an outbound leg's last stop) and FIRST_IB_STOP (an inbound leg's first stop: z1 when
it has two stops, the stop when it has one).

The tour's rows follow stage 3's fast path with paths for candidates (``tour_expansion_paths``): the legs' laws per
alternative weighted by Q1(a | p_ob) = sum W(p_ib) P28(a | p_ob, p_ib) and Q2 symmetric; the pair where the legs meet
(the inbound first trip after an outbound last trip with parking options) over (p_ob, p_ib).  A tour whose first
stops are all point masses on their drawn zones is stage 3's (``laststop.tour_expansion``): with every first stop a
point mass (``first_point_mass``) the tables are stage 3's, bit for bit: the degenerate check.

A leg whose trip 2 would fail at another first stop (an empty sample or a row of zeros) stays at stage 3
(``base.stage4_inputs``).

Mutations are deliberately wrong variants that verification must reject: ``last_drawn_sample`` (the last stop keeps
its drawn sample at every z1), ``p29_drawn`` (trip 2's #29 row at the drawn first stop), ``p30_drawn`` (trips 1 and 2
with the drawn first stop's #30), ``p28_first_drawn`` (#28 with the drawn inbound first stop) and ``carry_drawn``
(trip 2 carries the parking of trip 1 into the drawn first stop).
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd

from atgraph.engine import speed

from . import cells as C
from . import dp as DP
from . import inputs as I
from . import laststop as L

MUTATIONS = ("last_drawn_sample", "p29_drawn", "p30_drawn", "p28_first_drawn", "carry_drawn")


@dataclasses.dataclass
class Leg2:
    p1: int
    p2: int
    p3: int
    k: int  # trip positions; stage 3's index of the last stop
    ids1: np.ndarray
    w1: np.ndarray
    d1: int  # the first stop's candidates, #26 probabilities, drawn rank
    ids2: list
    w2: list  # per rank r: the last stop's candidates and probabilities at z1
    r1: np.ndarray  # per r: row of trip 1 (into z1)
    r2: list
    r3: list
    u0: list  # per r: per rank s of z2, rows of trip 2, trip 3 and trip 2's U0 row


@dataclasses.dataclass
class Stage4:
    s3: object  # stage 3 (``laststop.Stage3``) on the shard with the stage 4 rows appended (``sh``)
    sh: object  # the shard with stage 3's and stage 4's virtual rows
    legs: dict  # trip 2's position -> Leg2
    npark: np.ndarray
    checks: dict


def load_from(s3, stops, cf, p30, p31, alts31, u_rows, mutation=None):
    """Stage 3's shard ``s3`` with the two-stop legs' paths appended: ``stops`` (#26's first and last stops: trip_id,
    kind, ids, P), ``cf`` (trip 2 at every candidate z1: trip_id, origin, ids, P), ``p30`` / ``p31`` / ``alts31`` (#30
    and #31 of the new rows: leg, kind, z1, z2[, period], P) and ``u_rows`` (trip 2's #29 rows at (z1, z2): trip ids,
    origins, destinations -> (U0 rows, Upen rows or None)).

    The new rows, in their order: per leg (``cf``'s order) and per first stop r other than the drawn one, trip 1 into
    z1; then per candidate s of the last stop at z1, trip 2 from z1 to z2 and -- the first time the leg meets a z2 that
    is not in the drawn first stop's sample -- trip 3 out of z2 (a z2 in that sample continues on stage 3's row)."""
    sh3 = s3.sh
    trips = sh3.trips
    n = s3.n
    first = stops[stops.kind == "first"].set_index("trip_id")
    tid_pos = pd.Series(np.arange(n), index=trips.index)
    kper = pd.Index(I.PERIODS).get_indexer(p30.period)
    keys30 = pd.MultiIndex.from_arrays([np.asarray(p30[c], dtype=np.int64) for c in ("leg", "kind", "z1", "z2")])
    base = len(sh3.origin)
    legs = {}
    blocks = []  # per leg and first stop r other than the drawn one: (trip 2's position, r, z1, the sample at z1)
    checks = dict(legs=0, legs_point_first=0, drawn_sample_vs_stage3_bit_identical=0, virtual_rows=0)
    for t2, (origins, c_ids, c_p) in _by_trip(cf):
        p2 = int(tid_pos[t2])
        p1, p3 = p2 - 1, p2 + 1
        t1 = int(trips.index[p1])
        k = s3.stop_of[p2]
        ids1 = np.asarray(first.at[t1, "ids"], dtype=np.int64)
        w1 = np.asarray(first.at[t1, "P"], dtype=np.float64)
        z1d = int(sh3.dest[p1])
        d1 = int(np.flatnonzero(ids1 == z1d)[0])
        at = {
            int(o): (np.asarray(i, dtype=np.int64), np.asarray(P, dtype=np.float64))
            for o, i, P in zip(origins, c_ids, c_p)
        }
        same = np.array_equal(at[z1d][0], s3.ids[k]) and np.array_equal(
            at[z1d][1].view(np.int64), s3.w[k].view(np.int64)
        )
        checks["drawn_sample_vs_stage3_bit_identical"] += int(same)
        ids2, w2, r2, r3, u0 = [], [], [], [], []
        for r, z1 in enumerate(ids1.tolist()):
            if r == d1 or mutation == "last_drawn_sample":  # control: every z1 continues as the drawn first stop
                ids2.append(s3.ids[k])
                w2.append(s3.w[k])  # (its sample, weights, #30/#31 rows and U0 rows)
                r2.append(s3.vin[k])
                r3.append(s3.vout[k])
                u0.append(s3.vrow[k])
                if r != d1:
                    blocks.append((p2, r, z1, None))
                continue
            a, P = at[int(z1)]
            ids2.append(a)
            w2.append(P)
            r2.append(None)
            r3.append(None)
            u0.append(None)  # the rows' numbers once all rows are known
            blocks.append((p2, r, z1, a))
        r1 = np.full(len(ids1), p1, dtype=np.int64)
        legs[p2] = Leg2(p1=p1, p2=p2, p3=p3, k=k, ids1=ids1, w1=w1, d1=d1, ids2=ids2, w2=w2, r1=r1, r2=r2, r3=r3, u0=u0)
        checks["legs"] += 1
        checks["legs_point_first"] += int(len(ids1) == 1)
    rows = _new_rows(s3, legs, blocks, base)
    m = len(rows["src"])
    N = base + m
    origin = np.r_[sh3.origin, rows["o"].astype(sh3.origin.dtype)]
    dest = np.r_[sh3.dest, rows["d"].astype(sh3.dest.dtype)]
    P30 = np.full((N,) + sh3.P30.shape[1:], np.nan)
    P30[:base] = sh3.P30
    _fill_p30(P30, base, rows["key"], keys30, kper, p30.P)
    if mutation == "p30_drawn":  # control: trips 1 and 2 with the drawn first stop's #30
        for L2 in legs.values():
            for r in range(len(L2.ids1)):
                if r == L2.d1:
                    continue
                P30[L2.r1[r]] = sh3.P30[L2.p1]
                for s, row in enumerate(L2.r2[r]):
                    z2 = int(L2.ids2[r][s])
                    hit = np.flatnonzero(L2.ids2[L2.d1] == z2)
                    P30[row] = P30[L2.r2[L2.d1][hit[0]]] if len(hit) else sh3.P30[L2.p2]
    has_park, ptr, zone, prob = _parking(sh3, base, rows["key"], p31, alts31)
    # #29: trip 2's row for each (z1, z2) of another first stop (as stage 3's vrow), the rows in the triples' order
    side = sh3.side
    row_of = pd.Series(side.row.to_numpy(), index=side.index)
    U0, Upen, leg_row = sh3.U0, sh3.Upen, sh3.leg_row
    if len(rows["t_p2"]):
        tids = trips.index.to_numpy(np.int64)[rows["t_p2"]]
        U0x, Upx = u_rows(tids, rows["t_z1"], rows["t_z2"])
        base_u = len(U0)
        U0 = np.vstack([U0, U0x])
        if Upen is not None:
            Upen = np.vstack([Upen, Upx])
        if leg_row is not None:
            leg_row = np.r_[leg_row, sh3.leg_row[row_of.loc[tids].to_numpy()]]
        for (p2, r, _z1, a), lo in zip(blocks, rows["t_start"].tolist()):
            if a is not None and len(a):
                legs[p2].u0[r] = base_u + np.arange(lo, lo + len(a), dtype=np.int64)
    if mutation == "p29_drawn":  # control: trip 2's #29 row at the drawn first stop
        for L2 in legs.values():
            for r in range(len(L2.ids1)):
                if r != L2.d1:
                    L2.u0[r][:] = s3.vrow[L2.k][s3.drawn[L2.k]]
    src = rows["src"]
    aug = dataclasses.replace(
        sh3,
        origin=origin,
        dest=dest,
        P30=P30,
        has_park=has_park,
        park_ptr=ptr,
        park_zone=zone,
        park_p=prob,
        participants=np.r_[sh3.participants, sh3.participants[src]],
        tour=np.r_[sh3.tour, sh3.tour[src]],
        U0=U0,
        Upen=Upen,
        leg_row=leg_row,
        outbound=np.r_[sh3.outbound, sh3.outbound[src]],
        trip_num=np.r_[sh3.trip_num, sh3.trip_num[src]],
        trip_count=np.r_[sh3.trip_count, sh3.trip_count[src]],
    )
    checks["virtual_rows"] = int(m)
    npark = np.diff(ptr)
    # stage 3 on the augmented shard: its rows keep their positions (stage 4's are appended), so its code runs as is
    s3a = dataclasses.replace(s3, sh=aug, npark=npark)
    return Stage4(s3=s3a, sh=aug, legs=legs, npark=npark, checks=checks)


def _by_trip(cf):
    """``cf``'s rows by trip 2: (trip id, (origins, samples, probabilities)), the trips in the order of their first
    row and each trip's rows in theirs (``cf.groupby("trip_id", sort=False)``), from one stable sort."""
    if not len(cf):
        return []
    tid = cf["trip_id"].to_numpy(np.int64)
    trips, first, inverse = np.unique(tid, return_index=True, return_inverse=True)
    by_first = np.argsort(first, kind="stable")
    rank = np.empty(len(trips), dtype=np.int64)
    rank[by_first] = np.arange(len(trips))
    key = rank[inverse.reshape(-1)]
    order = np.argsort(key, kind="stable")
    cuts = np.cumsum(np.bincount(key, minlength=len(trips)))[:-1]
    cols = [np.split(cf[c].to_numpy()[order], cuts) for c in ("origin", "ids", "P")]
    return [(int(t), (cols[0][i], cols[1][i], cols[2][i])) for i, t in enumerate(trips[by_first].tolist())]


def _new_rows(s3, legs, blocks, base):
    """The new rows of the legs' paths, numbered from ``base`` in the order of ``load_from``'s docstring, with each
    leg's r1, r2 and r3 filled in: {src, o, d (per new row: the stage-3 row it copies, its origin and destination),
    key (per new row: its #30/#31 key (trip 2's id, trip 1 2 or 3, z1, z2) as four arrays), t_p2, t_z1, t_z2 (per
    triple (leg, r, s), in order: the #29 rows to make), t_start (per block: its first triple)}."""
    sh3 = s3.sh
    tid_of = sh3.trips.index.to_numpy(np.int64)
    nb = len(blocks)
    b_p2 = np.array([b[0] for b in blocks], dtype=np.int64)
    b_z1 = np.array([b[2] for b in blocks], dtype=np.int64)
    sizes = np.array([0 if b[3] is None else len(b[3]) for b in blocks], dtype=np.int64)
    t_start = np.r_[0, np.cumsum(sizes)[:-1]].astype(np.int64) if nb else np.zeros(0, dtype=np.int64)
    parts = [b[3] for b in blocks if b[3] is not None and len(b[3])]
    z2 = np.concatenate(parts).astype(np.int64) if parts else np.zeros(0, dtype=np.int64)
    tb = np.repeat(np.arange(nb, dtype=np.int64), sizes)  # each triple's block
    t_p2 = b_p2[tb]
    # a z2 in the drawn first stop's sample continues on stage 3's row out of it (the last rank of a zone there)
    zm = int(max([int(z2.max()) if len(z2) else 0] + [int(np.max(s3.ids[L2.k])) for L2 in legs.values()])) + 1
    c_key, c_vout = [], []
    for p2, L2 in legs.items():
        c_key.append(p2 * zm + np.asarray(s3.ids[L2.k], dtype=np.int64))
        c_vout.append(np.asarray(s3.vout[L2.k], dtype=np.int64))
    c_key = np.concatenate(c_key) if c_key else np.zeros(0, dtype=np.int64)
    c_vout = np.concatenate(c_vout) if c_vout else np.zeros(0, dtype=np.int64)
    keys, last_rev = np.unique(c_key[::-1], return_index=True)
    last = len(c_key) - 1 - last_rev
    t_key = t_p2 * zm + z2
    at = np.searchsorted(keys, t_key)
    in_drawn = (
        (at < len(keys)) & (keys[np.minimum(at, max(len(keys) - 1, 0))] == t_key)
        if len(keys)
        else np.zeros(len(z2), dtype=bool)
    )
    # trip 3 once per leg and z2 outside that sample: at the first triple that meets it
    other = np.flatnonzero(~in_drawn)
    _, first_other, inverse_other = np.unique(t_key[other], return_index=True, return_inverse=True)
    new3 = np.zeros(len(z2), dtype=bool)
    new3[other[first_other]] = True
    # numbering: a block is trip 1 then, per triple, trip 2 (and trip 3 where new)
    per = 1 + new3.astype(np.int64)
    bsize = 1 + np.bincount(tb, weights=per, minlength=nb).astype(np.int64) if nb else np.zeros(0, dtype=np.int64)
    bstart = np.r_[0, np.cumsum(bsize)[:-1]].astype(np.int64) if nb else np.zeros(0, dtype=np.int64)
    before = np.cumsum(per) - per  # trips 2 and 3 of the triples before, over all blocks
    within = before - before[t_start[tb]] if len(z2) else before
    row2 = bstart[tb] + 1 + within  # numbers from 0: the new row's index
    row3 = row2 + 1
    r3 = np.empty(len(z2), dtype=np.int64)
    r3[in_drawn] = c_vout[last[at[in_drawn]]]
    r3[other] = base + row3[other[first_other]][inverse_other.reshape(-1)]
    m = int(bsize.sum()) if nb else 0
    src = np.empty(m, dtype=np.int64)
    o = np.empty(m, dtype=np.int64)
    d = np.empty(m, dtype=np.int64)
    key = [np.empty(m, dtype=np.int64) for _ in range(4)]
    b_t2 = tid_of[b_p2]
    # trip 1 into z1
    src[bstart] = b_p2 - 1
    o[bstart] = sh3.origin[b_p2 - 1]
    d[bstart] = b_z1
    for col, v in zip(key, (b_t2, 1, b_z1, -1)):
        col[bstart] = v
    # trip 2 from z1 to z2
    src[row2] = t_p2
    o[row2] = b_z1[tb]
    d[row2] = z2
    for col, v in zip(key, (b_t2[tb], 2, b_z1[tb], z2)):
        col[row2] = v
    # trip 3 out of a new z2, to the leg's end
    e3 = row3[new3]
    src[e3] = t_p2[new3] + 1
    o[e3] = z2[new3]
    d[e3] = sh3.dest[t_p2[new3] + 1]
    for col, v in zip(key, (b_t2[tb][new3], 3, -1, z2[new3])):
        col[e3] = v
    for bi, (p2, r, _z1, a) in enumerate(blocks):
        L2 = legs[p2]
        L2.r1[r] = base + bstart[bi]
        if a is not None:
            lo, hi = t_start[bi], t_start[bi] + sizes[bi]
            L2.r2[r] = base + row2[lo:hi]
            L2.r3[r] = r3[lo:hi]
    return dict(src=src, o=o, d=d, key=key, t_p2=t_p2, t_z1=b_z1[tb], t_z2=z2, t_start=t_start)


def _parking(sh3, base, key, p31, alts31):
    """The parking CSR of the augmented shard: stage 3's rows' options as they are, then each new row's -- #31 of its
    key (the alternatives with probability > 0; a key twice in ``p31``: its last row), none where ``p31`` has no row
    for it.  (has_park, ptr, zone, prob)."""
    m = len(key[0])
    hit = np.full(m, -1, dtype=np.int64)
    if len(p31) and m:
        k31 = pd.MultiIndex.from_arrays([np.asarray(p31[c], dtype=np.int64) for c in ("leg", "kind", "z1", "z2")])
        last = np.flatnonzero(~k31.duplicated(keep="last"))
        hit = k31[last].get_indexer(pd.MultiIndex.from_arrays(key))
        hit = np.where(hit >= 0, last[np.maximum(hit, 0)], -1)
    has_new = hit >= 0
    count_new = np.zeros(m, dtype=np.int64)
    zone_new, prob_new = np.zeros(0, dtype=np.int64), np.zeros(0)
    if has_new.any():
        P = np.stack([np.asarray(p, dtype=np.float64) for p in p31.P.to_numpy()[hit[has_new]]])
        mask = P > 0
        count_new[has_new] = mask.sum(axis=1)
        zone_new = np.asarray(alts31)[np.nonzero(mask)[1]]
        prob_new = P[mask]
    old_count = np.diff(sh3.park_ptr[: base + 1])
    seg = np.repeat(sh3.has_park[:base], old_count)
    count = np.r_[np.where(sh3.has_park[:base], old_count, 0), count_new]
    ptr = np.zeros(base + m + 1, dtype=np.int64)
    np.cumsum(count, out=ptr[1:])
    end = sh3.park_ptr[base]
    zone = np.r_[sh3.park_zone[sh3.park_ptr[0] : end][seg], zone_new].astype(np.int64)
    prob = np.r_[sh3.park_p[sh3.park_ptr[0] : end][seg], prob_new].astype(np.float64)
    return np.r_[sh3.has_park[:base].astype(bool), has_new], ptr, zone, prob


def _fill_p30(P30, base, new_keys, keys30, kper, P, chunk=200_000):
    """#30 of the virtual rows: ``P30[base + i, k] = P`` for each row of ``p30`` whose (leg, kind, z1, z2) is the key
    of the i-th new row (``new_keys``: four arrays, each key once) at its period k, rows in ``p30``'s order (as the loop
    over the rows of each key did: the same values copied).  A new row with no #30 row is an error."""
    m = len(new_keys[0])
    if not m:
        return
    keys = pd.MultiIndex.from_arrays(new_keys)
    if not keys.is_unique:
        raise ValueError("stage 4: a virtual row's #30 key twice")
    at = keys.get_indexer(keys30)
    found = np.zeros(m, dtype=bool)
    found[at[at >= 0]] = True
    if not found.all():
        i = int(np.flatnonzero(~found)[0])
        raise KeyError(f"stage 4 #30 rows missing for {tuple(int(c[i]) for c in new_keys)}")
    values = P.to_numpy()
    for a in range(0, len(at), chunk):
        sel = np.flatnonzero(at[a : a + chunk] >= 0) + a
        if len(sel):
            P30[base + at[sel], kper[sel]] = np.stack(values[sel]).astype(np.float64, copy=False)


def first_point_mass(s4):
    """Every first stop a point mass on its drawn zone (stage 3's law)."""
    legs = {}
    for p2, L2 in s4.legs.items():
        d = L2.d1
        legs[p2] = dataclasses.replace(
            L2,
            ids1=L2.ids1[[d]],
            w1=np.ones(1),
            d1=0,
            ids2=[L2.ids2[d]],
            w2=[L2.w2[d]],
            r1=L2.r1[[d]],
            r2=[L2.r2[d]],
            r3=[L2.r3[d]],
            u0=[L2.u0[d]],
        )
    return dataclasses.replace(s4, legs=legs)


# ---------------------------------------------------------------- the paths of a tour's legs


@dataclasses.dataclass
class Paths:
    W: np.ndarray  # weights
    rows: np.ndarray  # (paths, len(keys)): each path's row for each local index of ``keys``
    u0: object  # per path: U0 row of the leg's moving middle trip (None: no middle trip moves)
    z28: object  # per path: the zone #28 reads (None: #28 reads none of this leg's stops)
    drawn: int  # the drawn path
    two: bool  # a two-stop leg with stage 4 paths
    keys: tuple = ()  # the local indices in the tour (trip positions) whose rows move with the path

    def column(self, i):
        """The rows of local index ``i`` over the paths, or None when ``i`` does not move."""
        return self.rows[:, self.keys.index(i)] if i in self.keys else None


def leg_paths(s4, pos, lo, n, outbound):
    """The paths of the leg at ``pos[lo:lo + n]``."""
    s3 = s4.s3
    none = np.zeros((1, 0), dtype=np.int64)
    if n == 1:
        return Paths(np.ones(1), none, None, None, 0, False)
    p_in = int(pos[lo + n - 2])
    L2 = s4.legs.get(p_in) if n == 3 else None
    if L2 is not None and len(L2.ids1) > 1:
        # paths r (first stop) then s (last stop at that first stop), r outer: the products w1[r] * w2[r][s] (as
        # arrays per first stop instead of one element at a time; the same values in the same order)
        lens = np.array([len(a) for a in L2.ids2], dtype=np.int64)
        W = np.concatenate([np.asarray(L2.w2[r], dtype=np.float64) * L2.w1[r] for r in range(len(L2.ids1))])
        rows = np.stack(
            [
                np.repeat(np.asarray(L2.r1, dtype=np.int64), lens),
                np.concatenate([np.asarray(a, dtype=np.int64) for a in L2.r2]),
                np.concatenate([np.asarray(a, dtype=np.int64) for a in L2.r3]),
            ],
            axis=1,
        )
        if any(a is None for a in L2.u0):
            moving_u0 = None
        else:
            moving_u0 = np.concatenate([np.asarray(a, dtype=np.int64) for a in L2.u0])
        if outbound:
            z28 = np.concatenate([np.asarray(a, dtype=np.int64) for a in L2.ids2])
        else:
            z28 = np.repeat(np.asarray(L2.ids1, dtype=np.int64), lens)
        drawn = int(lens[: L2.d1].sum()) + int(s3.drawn[L2.k])
        return Paths(W, rows, moving_u0, z28, drawn, True, (lo, lo + 1, lo + 2))
    k = s3.stop_of.get(p_in)
    if k is None:
        return Paths(np.ones(1), none, None, None, 0, False)
    rows = np.stack([np.asarray(s3.vin[k], dtype=np.int64), np.asarray(s3.vout[k], dtype=np.int64)], axis=1)
    u0 = None if s3.vrow[k] is None else np.asarray(s3.vrow[k], dtype=np.int64)
    z28 = np.asarray(s3.ids[k], dtype=np.int64) if (outbound or n == 2) else None
    return Paths(
        np.asarray(s3.w[k], dtype=np.float64), rows, u0, z28, int(s3.drawn[k]), False, (lo + n - 2, lo + n - 1)
    )


def tour_expansion(s4, d29, t, pos, mutation=None, cache=None):
    """A tour's rows: stage 3's when no leg has a stage 4 path set with more than one first stop, else the paths."""
    return L.drive_one(tour_expansion_g(s4, d29, t, pos, mutation, cache), d29)


def tour_expansion_g(s4, d29, t, pos, mutation=None, cache=None):
    """``tour_expansion`` as a generator that yields its law requests (``laststop.drive_many``)."""
    sh = s4.sh
    n_o = int(sh.outbound[pos].sum())
    n_i = len(pos) - n_o
    two = any(
        s4.legs.get(int(pos[lo + n - 2])) is not None and len(s4.legs[int(pos[lo + n - 2])].ids1) > 1
        for lo, n in ((0, n_o), (n_o, n_i))
        if n == 3
    )
    if not two:
        return L.tour_expansion_g(s4.s3, d29, t, pos, None, cache)
    return tour_expansion_paths_g(s4, d29, t, pos, mutation, cache)


def tour_expansion_paths(s4, d29, t, pos, mutation=None, cache=None):
    """``tour_expansion_paths_g`` for one tour."""
    return L.drive_one(tour_expansion_paths_g(s4, d29, t, pos, mutation, cache), d29)


def _compiled_tour_expansion_paths_g():
    from . import tour_rows

    return tour_rows.tour_expansion_paths_g


@speed.faster("compile", _compiled_tour_expansion_paths_g)
def tour_expansion_paths_g(s4, d29, t, pos, mutation=None, cache=None):
    """Stage 3's fast path (``laststop.tour_expansion_fast``) with each leg's paths for its candidates.  #28 depends on
    a path only through the zone it reads (LAST_OB_STOP, FIRST_IB_STOP), so it is computed per pair of zones; where both
    are the recorded zones it is the step's own probabilities.  The paths of a trip are emitted at once
    (``laststop._emit_many``), in path order."""
    s3, sh, npark = s4.s3, s4.sh, s4.npark
    cache = {} if cache is None else cache
    K = DP.NPER
    start, end = int(sh.tours.at[t, "start"]), int(sh.tours.at[t, "end"])
    n_o = int(sh.outbound[pos].sum())
    n_i = len(pos) - n_o
    po = leg_paths(s4, pos, 0, n_o, True)
    pi = leg_paths(s4, pos, n_o, n_i, False)
    mid = L._mid(s3, t)
    t28 = s3.p28[t]
    d_ob_a, main_a, d_ib_a, U, Prec = t28
    dep_ib = pi.z28 is not None
    L0, F0 = int(sh.origin[pos[n_o - 1]]), int(sh.dest[pos[n_o]])
    Ls = po.z28 if po.z28 is not None else np.array([L0])
    Fs = pi.z28 if dep_ib else np.array([F0])
    if mutation == "p28_first_drawn" and pi.two:  # control: #28 with the recorded inbound first stop
        Fs = np.full(len(Fs), F0)
    Lu, iL = np.unique(Ls, return_inverse=True)
    Fu, iF = np.unique(Fs, return_inverse=True)
    z = s3.zindex
    f = s3.fft[z[Lu][:, None], z[Fu][None, :]].astype(np.float64)
    f0 = float(s3.fft[z[L0], z[F0]])
    Ua = U[None, None, :] + s3.coef * main_a.astype(np.float64)[None, None, :] * (f - f0)[:, :, None]
    e = np.exp(Ua - Ua.max(axis=2, keepdims=True))
    P28u = e / e.sum(axis=2, keepdims=True)
    hl, hf = np.flatnonzero(Lu == L0), np.flatnonzero(Fu == F0)
    if len(hl) and len(hf):
        P28u[hl[0], hf[0]] = Prec  # the recorded stops: the step's probabilities
    W1a, W2a = po.W, pi.W
    W1u = np.bincount(iL, weights=W1a, minlength=len(Lu))
    if dep_ib:
        W2u = np.bincount(iF, weights=W2a, minlength=len(Fu))
        Q1 = np.einsum("lfa,f->la", P28u, W2u)[iL]
        Q2 = np.einsum("lfa,l->fa", P28u, W1u)[iF]
    else:
        Q1 = P28u[:, 0, :][iL]
        Q2 = np.repeat(np.einsum("la,l->a", P28u[:, 0, :], W1u)[None, :], len(W2a), axis=0)
    idx = np.flatnonzero((Q1 > 0).any(axis=0) | (Q2 > 0).any(axis=0))
    q1, q2 = Q1[:, idx], Q2[:, idx]
    law = L._Law(sh, d29, None, mid[True], mid[False], cache)
    vec = {}  # the legs whose law moves with the path: their laws asked for (``laststop.drive_many``), then contracted
    if po.u0 is not None:
        vec[True] = L._leg_vec_prepare(sh, start, end, n_o, n_i, t28, idx, True, mid[True][:-1], po.u0)
    if pi.u0 is not None:
        vec[False] = L._leg_vec_prepare(sh, start, end, n_o, n_i, t28, idx, False, mid[False][:-1], pi.u0)
    laws = dict(zip(vec, (yield [r for r, _ in vec.values()]))) if vec else {}
    if po.u0 is not None:
        MOs, MOp = L._leg_vec_finish(vec[True][1], laws[True], q1)
    else:
        MOs, MOp = L._leg_contracted(law, t, True, start, end, n_o, n_i, t28, idx, q1)
    if pi.u0 is not None:
        MIs, MIp = L._leg_vec_finish(vec[False][1], laws[False], q2)
    else:
        MIs, MIp = L._leg_contracted(law, t, False, start, end, n_o, n_i, t28, idx, q2)
    cross = L._cross_labels(t28, idx, start, end, n_o, n_i)
    ccell = cross[:, 0] * K + cross[:, 1]
    out = []
    for i in range(len(pos)):
        is_ob = i < n_o
        P_, W, Ms, Mp = (po, W1a, MOs, MOp) if is_ob else (pi, W2a, MIs, MIp)
        li = i if is_ob else i - n_o
        if i == n_o and n_o >= 2 and po.z28 is not None and sh.has_park[pos[n_o - 1]]:
            # the inbound first trip after the outbound last trip (with parking): every (outbound, inbound) path pair
            PPu = L._cell_sums(P28u[:, :, idx], ccell, K * K)  # (Lu, Fu, K*K)
            PP = PPu[iL][:, iF if dep_ib else np.zeros(len(W2a), dtype=np.int64)]
            col = po.column(n_o - 1)
            pv = np.full(len(W1a), int(pos[n_o - 1]), dtype=np.int64) if col is None else col.astype(np.int64)
            col = pi.column(i)
            me = np.full(len(W2a), int(pos[i]), dtype=np.int64) if col is None else col.astype(np.int64)
            X1, X2 = len(W1a), len(W2a)
            ww = (W1a[:, None] * W2a[None, :]).reshape(-1)
            L._emit_many(
                out,
                np.tile(me, X1),
                np.repeat(pv, X2),
                np.zeros((X1 * X2, K)),
                PP.reshape(X1 * X2, K * K),
                np.ones(X1 * X2, dtype=bool),
                ww,
            )
            continue
        moves = i in P_.keys
        if not moves:
            r = pos[i]
            carry = bool(i and sh.has_park[r - 1] and npark[r - 1] > 0)
            single = np.einsum("r,rk->k", W, Ms[:, li])
            if carry and i == n_o:
                qq = Q2[:, idx] if not is_ob else Q1[:, idx]
                pair = L._cell_sums(np.einsum("x,xa->a", W, qq), ccell, K * K).reshape(K, K)
            else:
                pair = np.einsum("r,rjk->jk", W, Mp[:, li]) if carry else None
            L._emit(out, r, r - 1 if i else None, single, pair, carry, 1.0)
            continue
        X = len(W)
        me = P_.column(i).astype(np.int64)
        prev_col = P_.column(i - 1)
        if prev_col is not None:
            pv = prev_col.astype(np.int64)
            if mutation == "carry_drawn" and P_.two and i == min(P_.keys) + 1:
                pv = np.full(
                    X, prev_col[P_.drawn], dtype=np.int64
                )  # control: trip 2 carries the drawn first stop's parking
        else:
            pv = np.full(X, int(pos[i - 1]) if i else -1, dtype=np.int64)
        ok = pv >= 0
        safe = np.where(ok, pv, 0)
        carry = ok & sh.has_park[safe] & (npark[safe] > 0) & (i > 0)
        pairs = Mp[:, li].reshape(X, K * K)
        if i == n_o and carry.any():
            pairs = np.where(carry[:, None], L._cell_sums(Q2[:, idx], ccell, K * K), pairs)
        L._emit_many(out, me, pv, Ms[:, li], pairs, carry, np.asarray(W, dtype=np.float64))
    return out


def expansion(s4, d29, mutation=None, tours=None):
    """All tours' rows (pos, prev, j, k, w), tours in table order."""
    sh = s4.sh
    n = s4.s3.n
    tid = sh.tour[:n]
    first = np.flatnonzero(np.r_[True, tid[1:] != tid[:-1]])
    last = np.r_[first[1:], n]
    want = None if tours is None else set(int(x) for x in tours)
    gens = (
        tour_expansion_g(s4, d29, int(tid[b]), np.arange(b, e), mutation, {})
        for b, e in zip(first.tolist(), last.tolist())
        if want is None or int(tid[b]) in want
    )
    parts = [row for rows in L.drive_many(gens, d29) for row in rows]
    cat = lambda k, dt: np.concatenate([p[k] for p in parts]).astype(dt) if parts else np.zeros(0, dt)
    return cat(0, np.int64), cat(1, np.int64), cat(2, np.int64), cat(3, np.int64), cat(4, np.float64)


def expected_tables(s4, d29, leaf, mutation=None, tours=None):
    """The tables of the rows (``cells.tables``)."""
    return C.tables(s4.sh, leaf, expansion(s4, d29, mutation, tours))
