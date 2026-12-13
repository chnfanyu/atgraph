"""Stage 3: the last stop of each tour leg integrated over the sample step 26 drew for it, steps 28-31 behind it.

    E[tables] = sum_tour sum_(r1, r2) w1(r1) w2(r2) E_28-31[tables | the two last stops at candidates r1, r2]

The candidates of a last stop are the zones of the sample #26 drew for the trip into it, and w is the step's
probabilities on that sample (``base.stage3_inputs``).  A last stop at candidate j moves these, and only these:
  * #28 through main_leg_fft, the free-flow time from LAST_OB_STOP to FIRST_IB_STOP:
        U(a | j1, j2) = U(a) + c * main(a) * (fft(j1, j2) - fft at the drawn stops)
    with c the coefficient of the one spec row that reads it (``base.coef_28``); LAST_OB_STOP = j1 when the outbound
    leg has stops, FIRST_IB_STOP = j2 when the inbound leg has one stop;
  * #29 through the trip into the stop when it is a middle trip: its utility row is computed again for the candidate
    (``base.engine_rows``);
  * #30 of the trip into the stop (destination j) and of the trip out of it (origin j);
  * #31 of the same two: the trip into the stop when j has parking options, the trip out of it when the leg's end
    has them (the parking utility reads the distance from the trip's origin), and the carry of the first's
    parking to the second's auto origin.
Given the rest the two stops are independent (own samples, own draws).

Factorization (no tour is computed again per pair of candidates): an outbound trip sees j2 only through #28, so its
marginals use the alternatives' weights Q1(a | r1) = sum_r2 w2(r2) P28(a | r1, r2); inbound trips are symmetric with
Q2(a | r2).  The one row set that needs (r1, r2) jointly is the inbound first trip when its predecessor (the outbound
last trip, origin j1) carries parking options: a sum over (r1, r2) and the alternatives.  The candidates' trips are
virtual rows appended to the shard's arrays (the drawn candidate keeps the trip's own row); rows of a trip that does
not move are merged over candidates (weights summed in rank order).  ``dp.expected_tables`` turns the rows into cells
with an explicit predecessor per row.  With every candidate set a point mass on the drawn stop (``point_mass``) the
rows, their order and their weights are stage 2's, so the tables are bit-identical: the degenerate check.

The formula for #28 is the example model's specification: ``main_leg_fft`` is the SOV_FREE_TIME skim at MD, and one
spec row multiplies it by the main leg's duration.  ``base.coef_28`` refuses a specification without that row.

Mutations are deliberately wrong variants that verification must reject: ``p28_fixed`` (#28 as drawn for every
candidate), ``p30_drawn`` (the two trips' #30 at the drawn stop), ``p28_legs_separate`` (each leg's #28 with the other
leg's stop at its drawn value: the joint dropped), ``parking_out_drawn`` (the trip out of the stop parks as from the
drawn stop) and ``carry_drawn`` (the carry from the drawn stop's parking).
"""

from __future__ import annotations

import collections
import dataclasses
import itertools
import json
from pathlib import Path

import numba as nb
import numpy as np
import pandas as pd

from atgraph.engine import speed

from . import dp as DP
from . import inputs as I
from . import timing as T

MUTATIONS = ("p28_fixed", "p30_drawn", "p28_legs_separate", "parking_out_drawn", "carry_drawn")


@dataclasses.dataclass
class Stage3:
    sh: object  # the augmented shard (stage-2 Shard with the candidates' virtual rows appended)
    n: int  # real trips
    stop_pos: np.ndarray  # per last stop: position of the trip into it
    out_pos: np.ndarray  # per last stop: position of the trip out of it
    ids: list  # per stop: candidate zones
    w: list  # per stop: #26 probabilities
    drawn: np.ndarray  # per stop: rank of the drawn stop
    vin: list  # per stop: position of the trip into the stop for each rank (drawn: the real row)
    vout: list
    vrow: list  # per stop: U0 row of the trip into the stop for each rank (None: not a middle trip)
    stop_of: dict  # into-stop position -> stop index
    p28: dict  # tour -> (d_ob, main, d_ib, U, P) arrays in the records' order
    fft: object
    zindex: object
    coef: float
    checks: dict
    npark: np.ndarray = None  # parking options per row (``np.diff(park_ptr)``, once)


def _fft(m, zindex, o, d):
    """SOV_FREE_TIME MD cells (float32 store -> float64, as ActivitySim's row reads); ``zindex``: zone id -> row
    (array)."""
    if isinstance(zindex, pd.Series):
        zindex = _zone_rows(zindex)
    return m[
        zindex[np.atleast_1d(np.asarray(o, dtype=np.int64))], zindex[np.atleast_1d(np.asarray(d, dtype=np.int64))]
    ].astype(np.float64)


def _zone_rows(zindex):
    z = np.full(int(zindex.index.max()) + 1, -1, dtype=np.int64)
    z[zindex.index.to_numpy()] = zindex.to_numpy()
    return z


def _stack_rows(values):
    """``np.stack(values).astype(np.float64)`` for a column of 1-d arrays of one length by one concatenation: the same
    values in the same rows, without np.stack's view per element made in Python (a column of #30's results per
    candidate trip has hundreds of thousands); anything else by np.stack itself."""
    n = len(values)
    if n and type(values[0]) is np.ndarray and values[0].ndim == 1:
        k = values[0].shape[0]
        if (np.fromiter(map(len, values), dtype=np.int64, count=n) == k).all():
            try:
                flat = np.concatenate(list(values))
            except ValueError:  # an element of another number of dimensions: np.stack says so
                flat = None
            if flat is not None and flat.ndim == 1 and flat.shape[0] == n * k:
                return flat.reshape(n, k).astype(np.float64)
    return np.stack(values).astype(np.float64)


def load_from(sh, cand, p30c, p31c, alts31, joint, u_rows, coef, skims, mutation=None):
    """The stage-2 shard ``sh`` with each last stop's candidates appended: ``cand`` (trip_id, ids, P: #26's drawn
    sample and probabilities of the trip into each last stop), ``p30c`` / ``p31c`` / ``alts31`` (#30 and #31 of the
    candidates' trips), ``joint`` (#28's alternatives with U and P), ``u_rows`` (the #29 rows of side trips at other
    stops: trip ids, origins, destinations -> (U0 rows, Upen rows or None)), ``coef`` (#28's main_leg_fft
    coefficient) and the skim store (#28's fft)."""
    skims = Path(skims)
    n = len(sh.tour)
    trips = sh.trips
    cand = cand.set_index("trip_id")
    meta = json.loads(next(skims.glob("*.json")).read_text())
    Z = meta["Z"]
    zindex = pd.Series(np.arange(Z), index=np.asarray(meta["labels"]))
    fft = np.memmap(skims / "SOV_FREE_TIME__MD.f32", dtype=np.float32, mode="r", shape=(Z, Z))
    pos_of = pd.Series(np.arange(n), index=trips.index)
    ob, num, cnt, tour = sh.outbound, sh.trip_num, sh.trip_count, sh.tour
    is_last = (cnt >= 2) & (num == cnt - 1)
    stop_pos = np.flatnonzero(is_last)
    out_pos = stop_pos + 1  # trips are in table order inside a tour leg
    assert (
        (tour[out_pos] == tour[stop_pos]).all()
        and (ob[out_pos] == ob[stop_pos]).all()
        and (num[out_pos] == cnt[stop_pos]).all()
    ), "the trip out of a last stop is not the next row"
    c = cand.reindex(trips.index[stop_pos])
    ids, w, drawn = [], [], []
    dest_of = trips["destination"].to_numpy(np.int64)[stop_pos].tolist()
    for tid, j0, c_ids, c_p in zip(trips.index[stop_pos], dest_of, c["ids"], c["P"]):
        if isinstance(c_ids, (list, np.ndarray)) and len(c_ids):
            a = np.asarray(c_ids, dtype=np.int64)
            p = np.asarray(c_p, dtype=np.float64)
        else:  # no #26 sample (re-chosen by #27): the drawn stop as a point mass
            a = np.array([j0], dtype=np.int64)
            p = np.ones(1)
        r0 = np.flatnonzero(a == j0)
        assert len(r0) == 1, f"stop {tid}: drawn zone {j0} not once among its candidates"
        ids.append(a)
        w.append(p)
        drawn.append(int(r0[0]))
    drawn = np.asarray(drawn, dtype=np.int64)
    # virtual rows: per stop, per rank != drawn, the trip into the stop and the trip out of it, the stops and the
    # ranks in order -- the candidates of all stops in one array (``offs``: where each stop's begin)
    lens = np.array([len(a) for a in ids], dtype=np.int64)
    offs = np.r_[0, np.cumsum(lens)]
    stop_k = np.repeat(np.arange(len(ids), dtype=np.int64), lens)
    flat_ids = np.concatenate(ids) if ids else np.zeros(0, dtype=np.int64)
    virtual = np.arange(len(flat_ids)) - offs[stop_k] != drawn[stop_k]
    nv = int(virtual.sum())
    at = n + 2 * (np.cumsum(virtual) - 1)
    flat_vin = np.where(virtual, at, stop_pos[stop_k])
    flat_vout = np.where(virtual, at + 1, out_pos[stop_k])
    vin = np.split(flat_vin, offs[1:-1]) if ids else []
    vout = np.split(flat_vout, offs[1:-1]) if ids else []
    src = np.empty(2 * nv, dtype=np.int64)
    src[0::2] = stop_pos[stop_k[virtual]]
    src[1::2] = out_pos[stop_k[virtual]]
    jv = np.repeat(flat_ids[virtual], 2)
    N = n + 2 * nv
    origin = np.r_[sh.origin, sh.origin[src]]
    dest = np.r_[sh.dest, sh.dest[src]]
    dest[n::2] = jv[0::2]  # the trip into the stop goes to j
    origin[n + 1 :: 2] = jv[1::2]  # the trip out of it leaves from j
    P30 = np.full((N,) + sh.P30.shape[1:], np.nan)
    P30[:n] = sh.P30
    checks = dict(stops=int(len(stop_pos)), virtual_rows=int(2 * nv), candidates=int(sum(len(a) for a in ids)))
    # #30 of the virtual rows (and the drawn ranks against the shard's own rows); none when no stop has candidates
    checks["p30_drawn_vs_shard_max_abs"] = 0.0
    if len(p30c):
        kper = pd.Index(I.PERIODS).get_indexer(p30c.period)
        st = pos_of.reindex(p30c.stop).to_numpy()
        kstop = pd.Series(np.arange(len(stop_pos)), index=stop_pos).reindex(st).to_numpy()
        rank = p30c["rank"].to_numpy()
        side_in = (p30c.side == "in").to_numpy()
        Pc = _stack_rows(p30c.P.to_numpy())
        at_c = offs[kstop] + rank
        target = np.where(side_in, flat_vin[at_c], flat_vout[at_c])
        is_drawn = rank == drawn[kstop]
        dmax = np.abs(Pc[is_drawn] - P30[target[is_drawn], kper[is_drawn]])
        checks["p30_drawn_vs_shard_max_abs"] = float(np.nanmax(dmax)) if dmax.size else 0.0
        P30[target[~is_drawn], kper[~is_drawn]] = Pc[~is_drawn]
    if mutation == "p30_drawn":  # control: the candidates' trips with the drawn stop's #30
        P30[n:] = sh.P30[src]
    # parking: CSR over all rows
    opts = [None] * N
    for i in range(n):
        if sh.has_park[i]:
            a_, b_ = sh.park_ptr[i], sh.park_ptr[i + 1]
            opts[i] = (sh.park_zone[a_:b_], sh.park_p[a_:b_])
    st = pos_of.reindex(p31c.stop).to_numpy()
    kstop = pd.Series(np.arange(len(stop_pos)), index=stop_pos).reindex(st).to_numpy()
    same = 0
    compared = 0
    for k, r, s, P in zip(kstop, p31c["rank"].to_numpy(), (p31c.side == "in").to_numpy(), p31c.P):
        P = np.asarray(P, dtype=np.float64)
        z, p = alts31[P > 0], P[P > 0]
        t = (vin if s else vout)[k][r]
        if r == drawn[k]:
            compared += 1
            o = opts[t]
            ok = o is not None and np.array_equal(o[0], z) and np.array_equal(o[1], p)
            same += int(ok)
        else:
            opts[t] = (z, p)
    if mutation == "parking_out_drawn":  # control: the trip out of the stop parks as from the drawn stop
        for k in range(len(stop_pos)):
            for r in range(len(ids[k])):
                if r != drawn[k]:
                    opts[vout[k][r]] = opts[out_pos[k]]
    checks.update(p31_drawn_compared=compared, p31_drawn_bit_identical=same)
    has_park = np.array([o is not None for o in opts])
    count = np.array([0 if o is None else len(o[0]) for o in opts], dtype=np.int64)
    ptr = np.zeros(N + 1, dtype=np.int64)
    np.cumsum(count, out=ptr[1:])
    zone = np.concatenate([o[0] for o in opts if o is not None] or [np.zeros(0, np.int64)]).astype(np.int64)
    prob = np.concatenate([o[1] for o in opts if o is not None] or [np.zeros(0)]).astype(np.float64)
    # #29: the trip into the stop, when a middle trip, gets its row for each candidate
    side = sh.side
    row_of = pd.Series(side.row.to_numpy(), index=side.index)
    vrow = [None] * len(stop_pos)
    extra = []
    base_rows = len(sh.U0)
    for k in range(len(stop_pos)):
        tid = trips.index[stop_pos[k]]
        if tid not in row_of.index:
            continue
        rr = np.empty(len(ids[k]), dtype=np.int64)
        for r in range(len(ids[k])):
            if r == drawn[k]:
                rr[r] = row_of[tid]
            else:
                rr[r] = base_rows + len(extra)
                extra.append((tid, k, r))
        vrow[k] = rr
    U0, Upen, leg_row = sh.U0, sh.Upen, sh.leg_row
    if extra:
        tids = np.array([e[0] for e in extra], dtype=np.int64)
        origins = side["origin"].reindex(tids).to_numpy(np.int64)
        U0x, Upx = u_rows(tids, origins, np.array([ids[e[1]][e[2]] for e in extra], dtype=np.int64))
        U0 = np.vstack([sh.U0, U0x])
        if Upen is not None:
            Upen = np.vstack([sh.Upen, Upx])
        if leg_row is not None:
            leg_row = np.r_[sh.leg_row, sh.leg_row[row_of.reindex(tids).to_numpy()]]
    # the drawn rows recomputed the same way (a check of the reconstruction)
    sel = [k for k in range(len(stop_pos)) if vrow[k] is not None][:2000]
    if sel:
        tids = [trips.index[stop_pos[k]] for k in sel]
        U0d, Upd = u_rows(
            tids, [int(side.at[t, "origin"]) for t in tids], [int(side.at[t, "destination"]) for t in tids]
        )
        at = [row_of[t] for t in tids]
        checks["u0_drawn_rows_bit_identical"] = bool(
            np.array_equal(U0d, sh.U0[at]) and (Upd is None or np.array_equal(Upd, sh.Upen[at]))
        )
    part = np.r_[sh.participants, sh.participants[src]]
    tour_a = np.r_[sh.tour, sh.tour[src]]
    aug = dataclasses.replace(
        sh,
        origin=origin,
        dest=dest,
        P30=P30,
        has_park=has_park,
        park_ptr=ptr,
        park_zone=zone,
        park_p=prob,
        participants=part,
        tour=tour_a,
        U0=U0,
        Upen=Upen,
        leg_row=leg_row,
        outbound=np.r_[sh.outbound, sh.outbound[src]],
        trip_num=np.r_[sh.trip_num, sh.trip_num[src]],
        trip_count=np.r_[sh.trip_count, sh.trip_count[src]],
    )
    p28 = _p28_by_tour(joint)
    # the records' P (P > 0) are stage 2's alternatives, in the same order
    checks["p28_records_softmax_max_abs"] = float(
        max(
            (np.abs(np.exp(U - U.max()) / np.exp(U - U.max()).sum() - P).max() for _, _, _, U, P in p28.values()),
            default=0.0,
        )
    )
    return Stage3(
        sh=aug,
        n=n,
        stop_pos=stop_pos,
        out_pos=out_pos,
        ids=ids,
        w=w,
        drawn=drawn,
        vin=vin,
        vout=vout,
        vrow=vrow,
        stop_of={int(p): k for k, p in enumerate(stop_pos)},
        p28=p28,
        fft=fft,
        zindex=_zone_rows(zindex),
        coef=coef,
        checks=checks,
        npark=np.diff(ptr),
    )


def _p28_by_tour(joint):
    """#28's records by tour: {tour id: (outbound, main leg and inbound durations, U, P)}, the tours in the order of
    their first record and each tour's records in theirs (what ``joint.groupby("tour_id", sort=False)`` gives), from
    one stable sort of the table and splits; each tour's arrays are its own."""
    if not len(joint):
        return {}
    tid = joint["tour_id"].to_numpy(np.int64)
    tours, first, inverse = np.unique(tid, return_index=True, return_inverse=True)
    by_first = np.argsort(first, kind="stable")
    rank = np.empty(len(tours), dtype=np.int64)
    rank[by_first] = np.arange(len(tours))
    key = rank[inverse.reshape(-1)]
    order = np.argsort(key, kind="stable")
    cuts = np.cumsum(np.bincount(key, minlength=len(tours)))[:-1]
    columns = (
        ("outbound_duration", np.int64),
        ("main_leg_duration", np.int64),
        ("inbound_duration", np.int64),
        ("U", np.float64),
        ("P", np.float64),
    )
    parts = [np.split(joint[c].to_numpy(dt)[order], cuts) for c, dt in columns]
    return {int(t): tuple(p[i].copy() for p in parts) for i, t in enumerate(tours[by_first].tolist())}


def _mid(s3, t):
    """The tour's middle trips' U0 rows per leg, sorted by trip number: the side table sorted once by (tour, leg,
    trip number) and cut where the leg changes (made once per shard, then lookups).  Two middle trips of a leg with
    one trip number are an error (their order would be the sort's)."""
    m = getattr(s3, "_mid_cache", None)
    if m is None:
        side = s3.sh.side
        tid = side["tour_id"].to_numpy(np.int64)
        ob = side["outbound"].to_numpy(bool)
        num = side["trip_num"].to_numpy(np.int64)
        row = side["row"].to_numpy()
        order = np.lexsort((num, ob, tid))
        tid, ob, num, row = tid[order], ob[order], num[order], row[order]
        new = np.r_[True, (tid[1:] != tid[:-1]) | (ob[1:] != ob[:-1])] if len(tid) else np.zeros(0, dtype=bool)
        if len(num) and np.any((num[1:] == num[:-1]) & ~new[1:]):
            raise ValueError("stage 3: two middle trips of a leg with one trip number")
        starts = np.flatnonzero(new)
        ends = np.r_[starts[1:], len(tid)]
        m = {(int(tid[a]), bool(ob[a])): row[a:b] for a, b in zip(starts.tolist(), ends.tolist())}
        object.__setattr__(s3, "_mid_cache", m)
    e = np.zeros(0, dtype=np.int64)
    return {True: m.get((int(t), True), e), False: m.get((int(t), False), e)}


class _Law:
    """Given alternatives (d_ob, main, d_ib, q) and the legs' middle rows, the interface ``dp.tour_marginals`` reads."""

    def __init__(self, sh, d29, alts, rows_ob, rows_ib, cache):
        self.sh, self.d29, self.alts, self.rows, self.cache = sh, d29, alts, {True: rows_ob, False: rows_ib}, cache

    def alternatives(self, tour_id, start, end):
        return self.alts

    def leg(self, tour_id, outbound, d_ob, D):
        """The leg's law once per (rows, direction, min(d_ob, D), D): #29's availability compares stop durations, at
        most D, with d_ob, so a d_ob above D gives the utilities, hence the law, of d_ob = D bit for bit."""
        rows = self.rows[outbound]
        e = min(int(d_ob), int(D))
        key = (tuple(rows.tolist()), outbound, e, D)
        if key not in self.cache:
            pats, W = T.leg_patterns(self.sh, self.d29, rows, D, e, "outbound" if outbound else "inbound")
            self.cache[key] = (np.asarray(pats, dtype=np.int64).reshape(len(pats), len(rows)), np.asarray(W))
        return self.cache[key]


def tour_p28(s3, t, pos, n_o, n_i, r1, r2, k1, k2, mutation=None):
    """P28 over the tour's alternatives (records' order) with the stops at ranks r1, r2 (None: no stop on that leg)."""
    d_ob, main, d_ib, U, P = s3.p28[t]
    if mutation == "p28_fixed":
        return P
    drawn1 = k1 is None or r1 == s3.drawn[k1]
    drawn2 = k2 is None or n_i != 2 or r2 == s3.drawn[k2]
    if drawn1 and drawn2:
        return P
    sh = s3.sh
    last_ob_trip, first_ib = pos[n_o - 1], pos[n_o]
    L0 = int(sh.origin[last_ob_trip])
    F0 = int(sh.dest[first_ib])
    L = int(s3.ids[k1][r1]) if k1 is not None else L0
    F = int(s3.ids[k2][r2]) if (k2 is not None and n_i == 2) else F0
    f1 = _fft(s3.fft, s3.zindex, [L, L0], [F, F0])
    Ua = U + s3.coef * main.astype(np.float64) * (f1[0] - f1[1])
    e = np.exp(Ua - Ua.max())
    return e / e.sum()


def _alts(t28, q):
    d_ob, main, d_ib = t28[0], t28[1], t28[2]
    keep = np.flatnonzero(q > 0)
    return [(int(d_ob[a]), int(main[a]), int(d_ib[a]), float(q[a])) for a in keep]


def _emit(out, pos, prev, single, pair, carry, w):
    """Stage 2's rows of one trip (``dp.expansion``): the pair's nonzero cells row-major, else the single's."""
    if carry:
        jj, kk = np.nonzero(pair > 0)
        out.append(
            (np.full(len(jj), pos), np.full(len(jj), prev), jj, kk, pair[jj, kk] * w if w != 1.0 else pair[jj, kk])
        )
    else:
        kk = np.flatnonzero(single > 0)
        out.append(
            (
                np.full(len(kk), pos),
                np.full(len(kk), -1 if prev is None else prev),
                np.full(len(kk), -1),
                kk,
                single[kk] * w if w != 1.0 else single[kk],
            )
        )


def _cell_sums(X, cells, ncell):
    """X (..., A) summed over its last axis by ``cells`` (A,) into (..., ncell): the alternatives of each cell in
    their order (``np.add.reduceat``; no matrix product)."""
    order = np.argsort(cells, kind="stable")
    c = np.asarray(cells)[order]
    starts = np.r_[0, np.flatnonzero(c[1:] != c[:-1]) + 1]
    out = np.zeros(X.shape[:-1] + (ncell,))
    if len(c):
        out[..., c[starts]] = np.add.reduceat(X[..., order], starts, axis=-1)
    return out


@nb.njit(cache=True)
def _pairs_at(X, cells, ncell):
    """For each row of X (rows, A): np.zeros(ncell), then np.add.at(row_out, cells, X[row]) -- the alternatives added
    into their cells one after the other, in order (the same bits as the per-row np.add.at it replaces)."""
    rows, A = X.shape
    out = np.zeros((rows, ncell))
    for r in range(rows):
        for a in range(A):
            out[r, cells[a]] += X[r, a]
    return out


def _compiled_emit_many():
    from . import tour_rows

    return tour_rows.emit_many


@speed.faster("compile", _compiled_emit_many)
def _emit_many(out, me, pv, singles, pairs, carry, w):
    """``_emit`` for paths x = 0..X-1 of one trip at once, in path order: a path that carries parking emits its pair's
    nonzero cells (row-major), another its single's; values times the path's weight.  ``pv`` -1: no predecessor."""
    K = singles.shape[1]
    KK = K * K
    mask = np.zeros((len(me), KK + K), dtype=bool)
    mask[:, :KK] = carry[:, None] & (pairs > 0)
    mask[:, KK:] = (~carry)[:, None] & (singles > 0)
    xs, cs = np.nonzero(mask)
    isp = cs < KK
    j = np.where(isp, cs // K, -1)
    k = np.where(isp, cs % K, cs - KK)
    v = np.where(isp, pairs[xs, np.minimum(cs, KK - 1)], singles[xs, np.maximum(cs - KK, 0)]) * w[xs]
    out.append((me[xs], pv[xs], j, k, v))


def _compiled_tour_expansion_exact():
    from . import tour_rows

    return tour_rows.tour_expansion_exact


@speed.faster("compile", _compiled_tour_expansion_exact)
def tour_expansion_exact(s3, d29, t, pos, mutation=None, cache=None):
    """Rows (pos, prev, j, k, w) of one tour in table order through ``dp.tour_marginals`` per candidate (stage 2's
    arithmetic: with point masses the rows are mode 28-31's bit for bit)."""
    sh = s3.sh
    cache = {} if cache is None else cache
    start, end = int(sh.tours.at[t, "start"]), int(sh.tours.at[t, "end"])
    ob = sh.outbound[pos]
    n_o = int(ob.sum())
    n_i = len(pos) - n_o
    k1 = s3.stop_of.get(int(pos[n_o - 2])) if n_o >= 2 else None
    k2 = s3.stop_of.get(int(pos[n_o + n_i - 2])) if n_i >= 2 else None
    R1 = list(range(len(s3.ids[k1]))) if k1 is not None else [None]
    R2 = list(range(len(s3.ids[k2]))) if k2 is not None else [None]
    W1 = s3.w[k1] if k1 is not None else np.ones(1)
    W2 = s3.w[k2] if k2 is not None else np.ones(1)
    mid = _mid(s3, t)
    rows_ob = lambda r1: mid[True] if (k1 is None or s3.vrow[k1] is None) else np.r_[mid[True][:-1], s3.vrow[k1][r1]]
    rows_ib = lambda r2: mid[False] if (k2 is None or s3.vrow[k2] is None) else np.r_[mid[False][:-1], s3.vrow[k2][r2]]
    direct = t not in s3.p28
    if direct:
        law = _Law(sh, d29, [(0, end - start, 0, 1.0)], mid[True], mid[False], cache)
        single, pair = DP.tour_marginals(law, t, start, end, n_o, n_i)
        out = []
        for i, r in enumerate(pos.tolist()):
            carry = bool(i and sh.has_park[r - 1] and s3.npark[r - 1] > 0)
            _emit(out, r, r - 1 if i else None, single[i], pair[i], carry, 1.0)
        return out
    t28 = s3.p28[t]
    dep2 = k2 is not None and n_i == 2  # #28 sees the inbound stop
    sep = mutation == "p28_legs_separate"
    d1 = s3.drawn[k1] if k1 is not None else None
    d2 = s3.drawn[k2] if k2 is not None else None
    P28 = {}
    for r1 in R1:
        for r2 in R2 if dep2 else [d2]:
            P28[(r1, r2)] = tour_p28(s3, t, pos, n_o, n_i, r1, r2, k1, k2, mutation)

    def p28(r1, r2):
        return P28[(r1, r2 if dep2 else d2)]

    # outbound trips: per r1, alternatives weighted by Q1(a | r1)
    mo = {}
    for r1 in R1:
        if sep or not dep2:
            q = p28(r1, d2)
        else:
            q = np.zeros(len(t28[4]))
            for r2, w in zip(R2, W2):
                q = q + w * p28(r1, r2)
        law = _Law(sh, d29, _alts(t28, q), rows_ob(r1), mid[False], cache)
        mo[r1] = DP.tour_marginals(law, t, start, end, n_o, n_i)
    mi = {}
    for r2 in R2:
        if sep:
            q = p28(d1, r2)
        else:
            q = np.zeros(len(t28[4]))
            for r1, w in zip(R1, W1):
                q = q + w * p28(r1, r2)
        law = _Law(sh, d29, _alts(t28, q), mid[True], rows_ib(r2), cache)
        mi[r2] = DP.tour_marginals(law, t, start, end, n_o, n_i)
    pin = lambda k, r, i: s3.vin[k][r] if (k is not None and r is not None) else pos[i]
    pout = lambda k, r, i: s3.vout[k][r] if (k is not None and r is not None) else pos[i]
    out = []
    for i in range(len(pos)):
        if i < n_o:
            k, R, W, M = k1, R1, W1, mo
            adj_in, adj_out = (n_o - 2, n_o - 1) if k1 is not None else (-9, -9)
        else:
            k, R, W, M = k2, R2, W2, mi
            adj_in, adj_out = (n_o + n_i - 2, n_o + n_i - 1) if k2 is not None else (-9, -9)
        if i == n_o and n_o >= 2 and k1 is not None and sh.has_park[pos[n_o - 1]]:
            # the inbound first trip carries the outbound last trip's parking (origin j1): rows over (r1, r2)
            d_ob, d_ib = t28[0], t28[2]
            for r1, w1 in zip(R1, W1):
                pv = pos[n_o - 1] if mutation == "carry_drawn" else s3.vout[k1][r1]
                assert sh.has_park[pv] and s3.npark[pv] > 0, f"tour {t}: the outbound last trip lost its parking"
                for r2, w2 in zip(R2, W2):
                    pr = p28(r1, d2) if sep else p28(r1, r2)
                    pair = np.zeros((DP.NPER, DP.NPER))
                    for a_ in np.flatnonzero(pr > 0):
                        lo = I.period_index(np.array([start + int(d_ob[a_])]))[0]
                        li = I.period_index(np.array([end - int(d_ib[a_]) if n_i > 1 else end]))[0]
                        pair[lo, li] += pr[a_]
                    me = pin(k2, r2, i) if i == adj_in else pos[i]
                    _emit(out, me, pv, None, pair, True, float(w1 * w2))
            continue
        moves = i in (adj_in, adj_out)
        prev_moves = (i - 1) == adj_in and i == adj_out
        if not moves and not prev_moves:
            r = pos[i]
            carry = bool(i and sh.has_park[r - 1] and s3.npark[r - 1] > 0)
            if len(R) == 1:
                single, pair = M[R[0]][0][i], M[R[0]][1][i]
                wgt = float(W[0])
                _emit(out, r, r - 1 if i else None, single, pair, carry, wgt)
            else:
                single = np.zeros(DP.NPER)
                pair = np.zeros((DP.NPER, DP.NPER))
                for rr, w in zip(R, W):
                    single = single + w * M[rr][0][i]
                    pair = pair + w * M[rr][1][i]
                _emit(out, r, r - 1 if i else None, single, pair, carry, 1.0)
            continue
        for rr, w in zip(R, W):
            me = pin(k, rr, i) if i == adj_in else pout(k, rr, i)
            if i == adj_out:
                pv = pos[i - 1] if mutation == "carry_drawn" else pin(k, rr, i - 1)
            else:
                pv = pos[i - 1] if i else None
            carry = bool(i and sh.has_park[pv] and s3.npark[pv] > 0)
            _emit(out, me, pv, M[rr][0][i], M[rr][1][i], carry, float(w))
    return out


# ---------------------------------------------------------------- the fast path (candidate sets of 2 or more)


def _unit_legs(sh, d29, t, start, end, n_o, n_i, t28, idx, rows_ob, rows_ib, cache, legs=(True, False)):
    """Per alternative a (in ``idx``) with weight 1, the trips' period marginals of the legs asked for: S_ob (A,
    n_o, K), P_ob (A, n_o, K, K), S_ib (A, n_i, K), P_ib (A, n_i, K, K) (None for a leg not asked) and the cross
    labels (A, 2) (the outbound last and the inbound first trip's periods, a point per alternative)."""
    K = DP.NPER
    d_ob_a, d_ib_a = t28[0], t28[2]
    A = len(idx)
    do_ob, do_ib = True in legs, False in legs
    S_ob = np.zeros((A, n_o, K)) if do_ob else None
    P_ob = np.zeros((A, n_o, K, K)) if do_ob else None
    S_ib = np.zeros((A, n_i, K)) if do_ib else None
    P_ib = np.zeros((A, n_i, K, K)) if do_ib else None
    law = _Law(sh, d29, None, rows_ob, rows_ib, cache)
    one = np.ones(1)
    d_ob = np.asarray(d_ob_a, dtype=np.int64)[np.asarray(idx, dtype=np.int64)]
    d_ib = np.asarray(d_ib_a, dtype=np.int64)[np.asarray(idx, dtype=np.int64)]
    last_ob = start + d_ob if n_o > 1 else np.full(A, start, dtype=np.int64)
    first_ib = end - d_ib if n_i > 1 else np.full(A, end, dtype=np.int64)
    # each leg's marginals once per distinct law and end points (the outbound leg reads d_ob only; the inbound leg
    # min(d_ob, d_ib) and d_ib), the same arithmetic as alternative by alternative, copied to every alternative
    if do_ob:
        values, inverse = np.unique(d_ob, return_inverse=True)
        for q, dv in enumerate(values.tolist()):
            So, Wo = law.leg(t, True, dv, dv) if n_o > 2 else (None, one)
            Lo = DP.leg_labels(start, start + dv if n_o > 1 else start, n_o, So)
            Sq, Pq = np.zeros((n_o, K)), np.zeros((n_o, K, K))
            for i in range(n_o):
                np.add.at(Sq[i], Lo[:, i], Wo)
                if i:
                    np.add.at(Pq[i], (Lo[:, i - 1], Lo[:, i]), Wo)
            sel = inverse == q
            S_ob[sel], P_ob[sel] = Sq, Pq
    if do_ib:
        pairs = np.stack([np.minimum(d_ob, d_ib), d_ib], axis=1)
        values, inverse = np.unique(pairs, axis=0, return_inverse=True)
        inverse = inverse.reshape(-1)
        for q, (ev, dv) in enumerate(values.tolist()):
            Si, Wi = law.leg(t, False, ev, dv) if n_i > 2 else (None, one)
            Li = DP.leg_labels(end - dv if n_i > 1 else end, end, n_i, Si)
            Sq, Pq = np.zeros((n_i, K)), np.zeros((n_i, K, K))
            for i in range(n_i):
                np.add.at(Sq[i], Li[:, i], Wi)
                if i:
                    np.add.at(Pq[i], (Li[:, i - 1], Li[:, i]), Wi)
            sel = inverse == q
            S_ib[sel], P_ib[sel] = Sq, Pq
    cross = np.stack([I.period_index(last_ob), I.period_index(first_ib)], axis=1).astype(np.int64)
    return S_ob, P_ob, S_ib, P_ib, cross


def _bins(W, labels, nb):
    """(R, nb): W's columns summed by label (numpy's sums, the same whatever the BLAS: no matrix product)."""
    out = np.zeros((W.shape[0], nb))
    for c in np.unique(labels):
        out[:, c] = W[:, labels == c].sum(axis=1)
    return out


def _leg_vec_law(sh, d29, n_o, n_i, outbound, mid_rows, last_rows, D, d_ob, first, last, cache):
    """One leg's law for every candidate row of its last side trip: (patterns, W, labels), once per (D, the outbound
    duration where it can bind, first and last departures): the availability row compares stop durations (at most D)
    with d_ob, so d_ob above D acts as D."""
    key = (int(D), min(int(d_ob), int(D)), int(first), int(last))
    hit = cache.get(key)
    if hit is None:
        n = n_o if outbound else n_i
        pats, W = d29.patterns_vec(sh, mid_rows, last_rows, D, d_ob, "outbound" if outbound else "inbound")
        hit = cache[key] = (pats, W, DP.leg_labels(first, last, n, pats))
    return hit


def _unit_leg_vec(sh, t, start, end, n_o, n_i, t28, idx, outbound, mid_rows, last_rows, d29):
    """One leg's unit marginals for every candidate at once, where the trip into the stop is the leg's last middle
    trip (its #29 row ``last_rows[r]`` per candidate): the base's #29 law on all candidates' rows together
    (``d29.patterns_vec``), patterns in ``timing.leg_patterns``' order, summed into period bins (``_bins``).  Returns
    S (R, A, n, K) and P (R, A, n, K, K) for the leg's trips."""
    K = DP.NPER
    d_ob_a, d_ib_a = t28[0], t28[2]
    n = n_o if outbound else n_i
    R, A = len(last_rows), len(idx)
    S = np.zeros((R, A, n, K))
    P = np.zeros((R, A, n, K, K))
    laws, marg = {}, {}
    for x, a in enumerate(idx):
        d_ob, d_ib = int(d_ob_a[a]), int(d_ib_a[a])
        D = d_ob if outbound else d_ib
        first = start if outbound else (end - d_ib if n_i > 1 else end)
        last = (start + d_ob if n_o > 1 else start) if outbound else end
        key = (D, min(d_ob, D), first, last)
        hit = marg.get(key)
        if hit is None:
            pats, W, L = _leg_vec_law(sh, d29, n_o, n_i, outbound, mid_rows, last_rows, D, d_ob, first, last, laws)
            Sx = np.zeros((R, n, K))
            Px = np.zeros((R, n, K, K))
            for i in range(n):
                Sx[:, i, :] = _bins(W, L[:, i], K)
                if i:
                    Px[:, i] = _bins(W, L[:, i - 1] * K + L[:, i], K * K).reshape(R, K, K)
            hit = marg[key] = (Sx, Px)
        S[:, x], P[:, x] = hit
    return S, P


@nb.njit(cache=True)
def _accumulate_loop(Mw, L, K):
    X, Pn = Mw.shape
    n = L.shape[1]
    S = np.zeros((X, n, K))
    P = np.zeros((X, n, K, K))
    for x in range(X):
        for p in range(Pn):
            w = Mw[x, p]
            for i in range(n):
                S[x, i, L[p, i]] += w
                if i > 0:
                    P[x, i, L[p, i - 1], L[p, i]] += w
    return S, P


def _accumulate(Mw, L, K):
    """Patterns weighted per row into period marginals: ``Mw`` (X, Pn) the weights of Pn patterns for X rows, ``L``
    (Pn, n) each pattern's period label per trip of the leg.  S (X, n, K): S[x, i, c] = the sum of Mw[x, p] over the
    patterns with L[p, i] = c; P (X, n, K, K): the same over (L[p, i - 1], L[p, i]) for i >= 1.  A compiled loop:
    every cell starts at 0 and adds its terms in pattern order, the order of the np.bincount it replaces, so the
    sums are the same bits."""
    Mw = np.ascontiguousarray(Mw, dtype=np.float64)
    L = np.ascontiguousarray(L, dtype=np.int64)
    if Mw.shape[0] == 0 or Mw.shape[1] == 0:
        return np.zeros((Mw.shape[0], L.shape[1], K)), np.zeros((Mw.shape[0], L.shape[1], K, K))
    return _accumulate_loop(Mw, L, int(K))


@nb.njit(cache=True)
def _finish_loop(q, inverse, nlaw, law_of, fv, lv, pats, W, n, K, period_of):
    """``_leg_vec_finish``'s arithmetic in one compiled pass: Qu[x, u] = the sum of q[x, a] over the
    alternatives a of law u, a in order (``_by_law``'s np.add.at order); each pattern's period labels as
    ``dp.leg_labels`` makes them (first, first + the cumulative stop durations, last; ``inputs.period_index`` of the
    integers); then every cell of S and P adds Qu[x, u] * W[x, p] (W with one row: that row for every x) for the
    patterns p in order, as ``_accumulate_loop`` adds the products it is given: the same products, added in the
    same order, so the same bits.  With 4 rows or more the rows go innermost: a pattern's products for every row,
    added into strips of cells that lie side by side in memory (the compiler makes vector instructions of them);
    every cell still gets its products one by one in the patterns' order, from 0.0 -- only the order in which
    different cells are visited changes."""
    nday = period_of.shape[0]  # the model's periods in a day: the period table has one entry per period
    X, A = q.shape
    Qu = np.zeros((X, nlaw))
    for x in range(X):  # each Qu[x, u] adds q[x, a] over the alternatives of law u in a's order
        for a in range(A):
            Qu[x, inverse[a]] += q[x, a]
    Ptot = law_of.shape[0]
    lab = np.empty((Ptot, n), np.int64)
    for p in range(Ptot):
        u = law_of[p]
        dep = fv[u]
        lab[p, 0] = period_of[dep % nday]
        if n > 1:
            for i in range(1, n - 1):
                dep += pats[p, i - 1]
                lab[p, i] = period_of[dep % nday]
            lab[p, n - 1] = period_of[lv[u] % nday]
    S = np.zeros((X, n, K))
    P = np.zeros((X, n, K, K))
    one = W.shape[0] == 1
    if X < 4:
        for x in range(X):
            wx = 0 if one else x
            for p in range(Ptot):
                w = Qu[x, law_of[p]] * W[wx, p]
                for i in range(n):
                    S[x, i, lab[p, i]] += w
                    if i > 0:
                        P[x, i, lab[p, i - 1], lab[p, i]] += w
        return S, P
    St = np.zeros((n, K, X))
    Pt = np.zeros((n, K, K, X))
    w = np.empty(X)
    for p in range(Ptot):
        u = law_of[p]
        if one:
            wp = W[0, p]
            for x in range(X):
                w[x] = Qu[x, u] * wp
        else:
            for x in range(X):
                w[x] = Qu[x, u] * W[x, p]
        for i in range(n):
            k = lab[p, i]
            for x in range(X):
                St[i, k, x] += w[x]
            if i > 0:
                k0 = lab[p, i - 1]
                for x in range(X):
                    Pt[i, k0, k, x] += w[x]
    for x in range(X):
        for i in range(n):
            for k in range(K):
                S[x, i, k] = St[i, k, x]
                for k2 in range(K):
                    P[x, i, k, k2] = Pt[i, k, k2, x]
    return S, P


def _finish(q, inverse, firsts, lasts, n, blocks):
    """The compiled finish of a leg: ``blocks`` [(patterns (P_u, n - 2) or None, W (rows, P_u))] per law u in order,
    ``firsts`` / ``lasts`` the laws' first and last departures.  None where the shapes are not the compiled loop's
    (the caller then takes the reference path)."""
    pats, Ws, sizes = [], [], []
    rows = None
    for S, W in blocks:
        W = np.asarray(W, dtype=np.float64)
        if W.ndim == 1:
            W = W[None, :]
        k = W.shape[1]
        if rows is None:
            rows = W.shape[0]
        if W.shape[0] != rows:
            return None
        if S is None:
            if k != 1 or n > 2:
                return None
            S = np.zeros((1, max(n - 2, 0)), dtype=np.int64)
        S = np.asarray(S)
        if S.dtype.kind not in "iu" or S.shape != (k, max(n - 2, 0)):
            return None
        if n == 1 and k != 1:
            return None
        pats.append(S.astype(np.int64, copy=False))
        Ws.append(W)
        sizes.append(k)
    if not blocks or (np.shape(q)[0] != rows and rows != 1):
        return None
    law_of = np.repeat(np.arange(len(sizes), dtype=np.int64), sizes)
    return _finish_loop(
        np.ascontiguousarray(q, dtype=np.float64),
        np.asarray(inverse, dtype=np.int64),
        len(sizes),
        law_of,
        np.asarray(firsts, dtype=np.int64),
        np.asarray(lasts, dtype=np.int64),
        np.ascontiguousarray(np.concatenate(pats, axis=0)),
        np.ascontiguousarray(np.concatenate(Ws, axis=1)),
        int(n),
        DP.NPER,
        I._PERIOD_OF.astype(np.int64),
    )


def _compiled_unique_rows():
    from . import tour_rows

    return tour_rows.unique_rows


@speed.faster("compile", _compiled_unique_rows)
def _unique_rows(keys):
    """``np.unique(keys, axis=0, return_inverse=True)`` for small integer rows: the rows packed into one int64
    each (every column offset by its minimum and given its own bits, so the codes sort as the rows sort
    lexicographically), np.unique of the codes, the unique rows taken back from ``keys``: the same rows in the same
    order and the same inverse.  Columns too wide to pack take np.unique's own path."""
    keys = np.asarray(keys)
    if keys.ndim != 2 or keys.dtype.kind not in "iu" or not len(keys):
        values, inverse = np.unique(keys, axis=0, return_inverse=True)
        return values, inverse.reshape(-1)
    k = keys.astype(np.int64, copy=False)
    lo = k.min(axis=0)
    span = k.max(axis=0) - lo + 1
    bits = [int(v).bit_length() for v in span.tolist()]
    if sum(bits) > 62:
        values, inverse = np.unique(keys, axis=0, return_inverse=True)
        return values, inverse.reshape(-1)
    code = np.zeros(len(k), dtype=np.int64)
    for c, b in enumerate(bits):
        code = (code << b) | (k[:, c] - lo[c])
    _, first, inverse = np.unique(code, return_index=True, return_inverse=True)
    return keys[first], inverse.reshape(-1)


def _compiled_by_law():
    from . import tour_rows

    return tour_rows.by_law


@speed.faster("compile", _compiled_by_law)
def _by_law(q, inverse, U):
    """(X, U): the columns of ``q`` (alternatives) summed by their law (``inverse``: each alternative's)."""
    out = np.zeros((U, q.shape[0]))
    np.add.at(out, inverse, q.T)
    return out.T


def _cross_labels(t28, idx, start, end, n_o, n_i):
    """(A, 2): the periods of the outbound last trip and of the inbound first trip in each alternative (a point)."""
    idx = np.asarray(idx, dtype=np.int64)
    d_ob, d_ib = np.asarray(t28[0], dtype=np.int64)[idx], np.asarray(t28[2], dtype=np.int64)[idx]
    last_ob = start + d_ob if n_o > 1 else np.full(len(idx), start, dtype=np.int64)
    first_ib = end - d_ib if n_i > 1 else np.full(len(idx), end, dtype=np.int64)
    return np.stack([I.period_index(last_ob), I.period_index(first_ib)], axis=1).astype(np.int64)


def _leg_contracted(law, t, outbound, start, end, n_o, n_i, t28, idx, q):
    """sum_a q[x, a] x (the leg's unit marginals in alternative a) for each row x of ``q`` (X, A): (S (X, n, K),
    P (X, n, K, K)), the leg's law not moving with the rows.  The outbound leg reads d_ob, the inbound leg
    (min(d_ob, d_ib), d_ib) (``_Law.leg``): each distinct law once, its patterns weighted by the rows' q summed over
    its alternatives (``_by_law``), all accumulated at once (``_accumulate``).  The sums run in another order than
    alternative by alternative: equal to ``_unit_legs`` and an einsum over the alternatives to the last bits."""
    K = DP.NPER
    idx = np.asarray(idx, dtype=np.int64)
    d_ob, d_ib = np.asarray(t28[0], dtype=np.int64)[idx], np.asarray(t28[2], dtype=np.int64)[idx]
    keys = d_ob[:, None] if outbound else np.stack([np.minimum(d_ob, d_ib), d_ib], axis=1)
    values, inverse = _unique_rows(keys)
    inverse = inverse.reshape(-1)
    one = np.ones(1)
    if speed.on("batch"):
        blocks, firsts, lasts = [], [], []
        for key in values.tolist():
            if outbound:
                dv = key[0]
                blocks.append(law.leg(t, True, dv, dv) if n_o > 2 else (None, one))
                firsts.append(start)
                lasts.append(start + dv if n_o > 1 else start)
            else:
                ev, dv = key
                blocks.append(law.leg(t, False, ev, dv) if n_i > 2 else (None, one))
                firsts.append(end - dv if n_i > 1 else end)
                lasts.append(end)
        blocks = [(Sx, np.asarray(Wx, dtype=np.float64).reshape(1, -1)) for Sx, Wx in blocks]
        done = _finish(q, inverse, firsts, lasts, n_o if outbound else n_i, blocks)
        if done is not None:
            return done
    Ws, Ls, cols = [], [], []
    for u, key in enumerate(values.tolist()):
        if outbound:
            dv = key[0]
            Sx, Wx = law.leg(t, True, dv, dv) if n_o > 2 else (None, one)
            Lx = DP.leg_labels(start, start + dv if n_o > 1 else start, n_o, Sx)
        else:
            ev, dv = key
            Sx, Wx = law.leg(t, False, ev, dv) if n_i > 2 else (None, one)
            Lx = DP.leg_labels(end - dv if n_i > 1 else end, end, n_i, Sx)
        Wx = np.asarray(Wx, dtype=np.float64).reshape(-1)
        Ws.append(Wx)
        Ls.append(Lx)
        cols.append(np.full(len(Wx), u, dtype=np.int64))
    Qu = _by_law(np.asarray(q, dtype=np.float64), inverse, len(values))
    col = np.concatenate(cols)
    return _accumulate(Qu[:, col] * np.concatenate(Ws)[None, :], np.concatenate(Ls, axis=0), K)


LawRequest = collections.namedtuple("LawRequest", "sh mid_rows last_rows keys outbound")
LawRequest.__doc__ = """One leg's #29 laws for every candidate row of its last side trip: ``keys`` [(D, ref)], the
rows of the shard ``sh`` (``Law29.patterns_vec_many``'s arguments; ``outbound`` for a law without it)."""


def _leg_vec_prepare(sh, start, end, n_o, n_i, t28, idx, outbound, mid_rows, last_rows):
    """``_leg_vec_contracted`` up to its laws: (the request of the leg's distinct laws (D, min(d_ob, D)), the state
    ``_leg_vec_finish`` needs: the distinct (D, min(d_ob, D), first, last), each alternative's, the leg's trips)."""
    idx = np.asarray(idx, dtype=np.int64)
    A = len(idx)
    d_ob, d_ib = np.asarray(t28[0], dtype=np.int64)[idx], np.asarray(t28[2], dtype=np.int64)[idx]
    D = d_ob if outbound else d_ib
    if outbound:
        first = np.full(A, start, dtype=np.int64)
        last = start + d_ob if n_o > 1 else np.full(A, start, dtype=np.int64)
    else:
        first = end - d_ib if n_i > 1 else np.full(A, end, dtype=np.int64)
        last = np.full(A, end, dtype=np.int64)
    keys = np.stack([D, np.minimum(d_ob, D), first, last], axis=1)
    values, inverse = _unique_rows(keys)
    inverse = inverse.reshape(-1)
    values = values.tolist()
    request = LawRequest(sh, mid_rows, last_rows, [(Dv, ev) for Dv, ev, _f, _l in values], outbound)
    return request, (values, inverse, n_o if outbound else n_i)


def _leg_vec_finish(state, laws, q):
    """``_leg_vec_contracted`` from its laws on: each distinct law's patterns weighted by ``q`` summed over its
    alternatives, accumulated at once."""
    K = DP.NPER
    values, inverse, n = state
    if speed.on("batch"):
        done = _finish(q, inverse, [v[2] for v in values], [v[3] for v in values], n, list(laws))
        if done is not None:
            return done
    Ws, Ls, cols = [], [], []
    for u, ((_Dv, _ev, fv, lv), (pats, W)) in enumerate(zip(values, laws)):
        Ws.append(W)
        Ls.append(DP.leg_labels(fv, lv, n, pats))
        cols.append(np.full(W.shape[1], u, dtype=np.int64))
    Qu = _by_law(np.asarray(q, dtype=np.float64), inverse, len(values))
    col = np.concatenate(cols)
    return _accumulate(Qu[:, col] * np.concatenate(Ws, axis=1), np.concatenate(Ls, axis=0), K)


def laws_for(d29, requests):
    """The laws of the requests, each [(patterns, W)] in the order of its keys: ``patterns_vec_batch`` per shard when
    the law has it (every row as ``patterns_vec_many`` computes it alone, bit for bit), else per request."""
    if not requests:
        return []
    if hasattr(d29, "patterns_vec_batch"):
        out = [None] * len(requests)
        by_shard = {}
        for i, r in enumerate(requests):
            by_shard.setdefault(id(r.sh), []).append(i)
        for members in by_shard.values():
            laws = d29.patterns_vec_batch(requests[members[0]].sh, [requests[i] for i in members])
            for i, one in zip(members, laws):
                out[i] = one
        return out
    if hasattr(d29, "patterns_vec_many"):
        return [d29.patterns_vec_many(r.sh, r.mid_rows, r.last_rows, r.keys) for r in requests]
    out = []
    for r in requests:
        direction = "outbound" if r.outbound else "inbound"
        out.append([d29.patterns_vec(r.sh, r.mid_rows, r.last_rows, Dv, ev, direction) for Dv, ev in r.keys])
    return out


def _leg_vec_contracted(sh, t, start, end, n_o, n_i, t28, idx, outbound, mid_rows, last_rows, d29, q):
    """``_unit_leg_vec`` contracted with ``q`` (R, A): sum_a q[r, a] x (unit marginals of candidate r in alternative
    a): (S (R, n, K), P (R, n, K, K)).  Each distinct law (D, min(d_ob, D), first, last) once
    (``_leg_vec_law``), its patterns weighted by q summed over its alternatives, accumulated at once.  Equal to
    ``_unit_leg_vec`` and an einsum over the alternatives to the last bits.  (The expansions ask for the laws of many
    tours at once: ``_leg_vec_prepare``, ``laws_for``, ``_leg_vec_finish``.)"""
    request, state = _leg_vec_prepare(sh, start, end, n_o, n_i, t28, idx, outbound, mid_rows, last_rows)
    return _leg_vec_finish(state, laws_for(d29, [request])[0], q)


def _ready(value):
    """A tour's generator that asks for nothing: its rows at once."""
    if False:  # pragma: no cover - makes this a generator
        yield []
    return value


def drive_one(gen, d29):
    """A tour's rows from its generator (``tour_expansion_g``): each list of law requests it yields answered with
    ``laws_for``."""
    try:
        requests = next(gen)
        while True:
            requests = gen.send(laws_for(d29, requests))
    except StopIteration as stop:
        return stop.value


CHUNK_TOURS = 256  # tours whose law requests are answered together (their generators held meanwhile)


def drive_many(gens, d29, chunk=CHUNK_TOURS):
    """The rows of many tours, in their order: ``chunk`` tours at a time, every round the law
    requests of all of them answered together (``laws_for``), each tour sent its own.  A tour's arithmetic is the
    one it has alone, and the laws are the same bits, so the rows are."""
    out = []
    it = iter(gens)
    while True:
        batch = list(itertools.islice(it, chunk))
        if not batch:
            return out
        rows = [None] * len(batch)
        pending = []
        for i, g in enumerate(batch):
            try:
                pending.append((i, g, next(g)))
            except StopIteration as stop:
                rows[i] = stop.value
        while pending:
            laws = laws_for(d29, [r for _, _, requests in pending for r in requests])
            following, at = [], 0
            for i, g, requests in pending:
                mine = laws[at : at + len(requests)]
                at += len(requests)
                try:
                    following.append((i, g, g.send(mine)))
                except StopIteration as stop:
                    rows[i] = stop.value
            pending = following
        out.extend(rows)


def tour_expansion_fast(s3, d29, t, pos, mutation=None, cache=None):
    """``tour_expansion_fast_g`` for one tour."""
    return drive_one(tour_expansion_fast_g(s3, d29, t, pos, mutation, cache), d29)


def _compiled_tour_expansion_fast_g():
    from . import tour_rows

    return tour_rows.tour_expansion_fast_g


@speed.faster("compile", _compiled_tour_expansion_fast_g)
def tour_expansion_fast_g(s3, d29, t, pos, mutation=None, cache=None):
    """``tour_expansion`` for tours whose candidate sets are not both point masses: the marginals as
    sum_a Q(a | r) x (alternative a's unit marginals), the legs' laws once per candidate only where the trip into the
    stop is a middle trip (its #29 row moves).  The verification compares it with a second computation (within 1e-9)."""
    sh = s3.sh
    npark = s3.npark
    K = DP.NPER
    start, end = int(sh.tours.at[t, "start"]), int(sh.tours.at[t, "end"])
    ob = sh.outbound[pos]
    n_o = int(ob.sum())
    n_i = len(pos) - n_o
    k1 = s3.stop_of.get(int(pos[n_o - 2])) if n_o >= 2 else None
    k2 = s3.stop_of.get(int(pos[n_o + n_i - 2])) if n_i >= 2 else None
    R1 = list(range(len(s3.ids[k1]))) if k1 is not None else [None]
    R2 = list(range(len(s3.ids[k2]))) if k2 is not None else [None]
    W1 = s3.w[k1] if k1 is not None else np.ones(1)
    W2 = s3.w[k2] if k2 is not None else np.ones(1)
    mid = _mid(s3, t)
    var_ob = k1 is not None and s3.vrow[k1] is not None
    var_ib = k2 is not None and s3.vrow[k2] is not None
    t28 = s3.p28[t]
    d_ob_a, main_a, d_ib_a, U, Prec = t28
    dep2 = k2 is not None and n_i == 2
    sep = mutation == "p28_legs_separate"
    d1 = s3.drawn[k1] if k1 is not None else 0
    d2 = s3.drawn[k2] if k2 is not None else 0
    # #28 for every pair: U + c main dfft, softmax; the drawn pair is the records' P
    sh_o = sh.origin
    sh_d = sh.dest
    L0, F0 = int(sh_o[pos[n_o - 1]]), int(sh_d[pos[n_o]])
    Ls = np.asarray(s3.ids[k1], dtype=np.int64) if k1 is not None else np.array([L0])
    Fs = np.asarray(s3.ids[k2], dtype=np.int64) if dep2 else np.array([F0])
    if mutation == "p28_fixed":
        P28 = np.broadcast_to(Prec, (len(Ls), len(Fs), len(Prec))).copy()
    else:
        z = s3.zindex
        f = s3.fft[z[Ls][:, None], z[Fs][None, :]].astype(np.float64)
        f0 = float(s3.fft[z[L0], z[F0]])
        Ua = U[None, None, :] + s3.coef * main_a.astype(np.float64)[None, None, :] * (f - f0)[:, :, None]
        e = np.exp(Ua - Ua.max(axis=2, keepdims=True))
        P28 = e / e.sum(axis=2, keepdims=True)
        P28[d1 if k1 is not None else 0, d2 if dep2 else 0] = Prec
    W1a, W2a = np.asarray(W1, dtype=np.float64), np.asarray(W2, dtype=np.float64)
    if dep2:
        Q1 = P28[:, d2, :] if sep else np.einsum("rsa,s->ra", P28, W2a)
        Q2 = P28[d1, :, :] if sep else np.einsum("rsa,r->sa", P28, W1a)
    else:
        Q1 = P28[:, 0, :]
        Q2 = np.repeat((P28[d1, 0, :] if sep else np.einsum("ra,r->a", P28[:, 0, :], W1a))[None, :], len(R2), axis=0)
    idx = np.flatnonzero((Q1 > 0).any(axis=0) | (Q2 > 0).any(axis=0))
    # each leg's marginals summed over the alternatives with the candidates' Q, each distinct law once; per candidate
    # where the leg's law moves with it
    q1, q2 = Q1[:, idx], Q2[:, idx]
    law = _Law(sh, d29, None, mid[True], mid[False], cache)
    vec = {}  # the legs whose law moves with the candidate: their laws asked for (``drive_many``), then contracted
    if var_ob:
        vec[True] = _leg_vec_prepare(sh, start, end, n_o, n_i, t28, idx, True, mid[True][:-1], s3.vrow[k1])
    if var_ib:
        vec[False] = _leg_vec_prepare(sh, start, end, n_o, n_i, t28, idx, False, mid[False][:-1], s3.vrow[k2])
    laws = dict(zip(vec, (yield [r for r, _ in vec.values()]))) if vec else {}
    if var_ob:
        MOs, MOp = _leg_vec_finish(vec[True][1], laws[True], q1)
    else:
        MOs, MOp = _leg_contracted(law, t, True, start, end, n_o, n_i, t28, idx, q1)
    if var_ib:
        MIs, MIp = _leg_vec_finish(vec[False][1], laws[False], q2)
    else:
        MIs, MIp = _leg_contracted(law, t, False, start, end, n_o, n_i, t28, idx, q2)
    cross = _cross_labels(t28, idx, start, end, n_o, n_i)
    mo = {r1: (MOs[x], MOp[x]) for x, r1 in enumerate(R1)}
    mi = {r2: (MIs[x], MIp[x]) for x, r2 in enumerate(R2)}
    # the pair where the legs meet (inbound first trip after the outbound last): a point per alternative
    pin = lambda k, r, i: s3.vin[k][r] if (k is not None and r is not None) else pos[i]
    pout = lambda k, r, i: s3.vout[k][r] if (k is not None and r is not None) else pos[i]
    out = []
    adj = {}
    if k1 is not None:
        adj[n_o - 2] = ("in", k1)
        adj[n_o - 1] = ("out", k1)
    if k2 is not None:
        adj[n_o + n_i - 2] = ("in", k2)
        adj[n_o + n_i - 1] = ("out", k2)
    for i in range(len(pos)):
        is_ob = i < n_o
        R, W = (R1, W1a) if is_ob else (R2, W2a)
        M = mo if is_ob else mi
        li = i if is_ob else i - n_o
        if i == n_o and n_o >= 2 and k1 is not None and sh.has_park[pos[n_o - 1]]:
            if not speed.on("batch"):
                for x1, (r1, w1) in enumerate(zip(R1, W1a)):
                    pv = pos[n_o - 1] if mutation == "carry_drawn" else s3.vout[k1][r1]
                    for x2, (r2, w2) in enumerate(zip(R2, W2a)):
                        pr = P28[x1, (d2 if sep else x2) if dep2 else 0, idx]
                        pair = np.zeros((K, K))
                        np.add.at(pair, (cross[:, 0], cross[:, 1]), pr)
                        me = pin(k2, r2, i) if (i in adj and adj[i][0] == "in") else pos[i]
                        _emit(out, me, pv, None, pair, True, float(w1 * w2))
                continue
            # every (x1, x2) at once, in the same order (x1 outer), the pairs summed as np.add.at sums them
            X1, X2 = len(R1), len(R2)
            if dep2:
                cols2 = np.full(X2, d2, dtype=np.int64) if sep else np.arange(X2, dtype=np.int64)
            else:
                cols2 = np.zeros(X2, dtype=np.int64)
            pr = P28[:, cols2, :][:, :, idx].reshape(X1 * X2, len(idx))
            pairs = _pairs_at(np.ascontiguousarray(pr, dtype=np.float64), cross[:, 0] * K + cross[:, 1], K * K)
            pv1 = np.array(
                [pos[n_o - 1] if mutation == "carry_drawn" else s3.vout[k1][r1] for r1 in R1], dtype=np.int64
            )
            me2 = np.array(
                [pin(k2, r2, i) if (i in adj and adj[i][0] == "in") else pos[i] for r2 in R2], dtype=np.int64
            )
            _emit_many(
                out,
                np.tile(me2, X1),
                np.repeat(pv1, X2),
                np.zeros((X1 * X2, K)),
                pairs,
                np.ones(X1 * X2, dtype=bool),
                (W1a[:, None] * W2a[None, :]).reshape(-1),
            )
            continue
        moves = i in adj
        prev_moves = i in adj and adj[i][0] == "out"
        if not moves and not prev_moves:
            r = pos[i]
            carry = bool(i and sh.has_park[r - 1] and npark[r - 1] > 0)
            single = np.einsum("r,rk->k", W, np.stack([M[rr][0][li] for rr in R]))
            if carry and i == n_o:
                # predecessor the (fixed) outbound trip of a leg without stops: the point per alternative, mixed
                qq = Q2[:, idx] if not is_ob else Q1[:, idx]
                pair = np.zeros((K, K))
                for x, (_rr, w) in enumerate(zip(R, W)):
                    pp = np.zeros((K, K))
                    np.add.at(pp, (cross[:, 0], cross[:, 1]), qq[x])
                    pair = pair + w * pp
            else:
                pair = np.einsum("r,rjk->jk", W, np.stack([M[rr][1][li] for rr in R])) if carry else None
            _emit(out, r, r - 1 if i else None, single, pair, carry, 1.0)
            continue
        if not speed.on("batch"):
            for x, (rr, w) in enumerate(zip(R, W)):
                kind, k = adj[i]
                me = pin(k, rr, i) if kind == "in" else pout(k, rr, i)
                if kind == "out":
                    pv = pos[i - 1] if mutation == "carry_drawn" else pin(k, rr, i - 1)
                else:
                    pv = pos[i - 1] if i else None
                carry = bool(i and sh.has_park[pv] and npark[pv] > 0)
                if carry and i == n_o:
                    qq = Q2[x, idx]
                    pair = np.zeros((K, K))
                    np.add.at(pair, (cross[:, 0], cross[:, 1]), qq)
                else:
                    pair = M[rr][1][li]
                _emit(out, me, pv, M[rr][0][li], pair, carry, float(w))
            continue
        # every candidate of the trip at once (``_emit_many``: the same rows in the same order)
        kind, k = adj[i]
        X = len(R)
        me = np.array([pin(k, rr, i) if kind == "in" else pout(k, rr, i) for rr in R], dtype=np.int64)
        if kind == "out":
            pv = np.array([pos[i - 1] if mutation == "carry_drawn" else pin(k, rr, i - 1) for rr in R], dtype=np.int64)
        else:
            pv = np.full(X, pos[i - 1] if i else -1, dtype=np.int64)
        carry = (pv >= 0) & (i > 0)
        if carry.any():
            safe = np.where(carry, pv, 0)
            carry &= sh.has_park[safe] & (npark[safe] > 0)
        singles = np.stack([M[rr][0][li] for rr in R])
        pairs = np.stack([M[rr][1][li] for rr in R]).reshape(X, K * K)
        if i == n_o and carry.any():
            sel = np.flatnonzero(carry)
            pairs = pairs.copy()
            pairs[sel] = _pairs_at(
                np.ascontiguousarray(Q2[sel][:, idx], dtype=np.float64), cross[:, 0] * K + cross[:, 1], K * K
            )
        _emit_many(out, me, pv, singles, pairs, carry, np.asarray(W, dtype=np.float64))
    return out


def tour_expansion(s3, d29, t, pos, mutation=None, cache=None, fast=True):
    """A tour's rows: the exact path when both candidate sets are point masses (the degenerate test), else the fast
    path (``fast=False`` forces the exact path everywhere)."""
    return drive_one(tour_expansion_g(s3, d29, t, pos, mutation, cache, fast), d29)


def tour_expansion_g(s3, d29, t, pos, mutation=None, cache=None, fast=True):
    """``tour_expansion`` as a generator that yields its law requests (``drive_many``)."""
    sh = s3.sh
    n_o = int(sh.outbound[pos].sum())
    n_i = len(pos) - n_o
    k1 = s3.stop_of.get(int(pos[n_o - 2])) if n_o >= 2 else None
    k2 = s3.stop_of.get(int(pos[n_o + n_i - 2])) if n_i >= 2 else None
    big = (k1 is not None and len(s3.ids[k1]) > 1) or (k2 is not None and len(s3.ids[k2]) > 1)
    if fast and big and int(t) in s3.p28:
        return tour_expansion_fast_g(s3, d29, t, pos, mutation, cache)
    return _ready(tour_expansion_exact(s3, d29, t, pos, mutation, cache))


def expansion(s3, d29, mutation=None, tours=None, fast=True):
    """All tours' rows (pos, prev, j, k, w), tours in table order."""
    sh = s3.sh
    tid = sh.tour[: s3.n]
    first = np.flatnonzero(np.r_[True, tid[1:] != tid[:-1]])
    last = np.r_[first[1:], s3.n]
    want = None if tours is None else set(int(x) for x in tours)
    gens = (
        tour_expansion_g(s3, d29, int(tid[b]), np.arange(b, e), mutation, {}, fast)  # keys are per tour
        for b, e in zip(first.tolist(), last.tolist())
        if want is None or int(tid[b]) in want
    )
    parts = [row for rows in drive_many(gens, d29) for row in rows]
    cat = lambda k, dt: np.concatenate([p[k] for p in parts]).astype(dt) if parts else np.zeros(0, dt)
    return cat(0, np.int64), cat(1, np.int64), cat(2, np.int64), cat(3, np.int64), cat(4, np.float64)


def expected_tables(s3, d29, leaf, mutation=None, tours=None, fast=True):
    from . import cells as C

    return C.tables(s3.sh, leaf, expansion(s3, d29, mutation, tours, fast))


def point_mass(s3):
    """The degenerate law: every candidate set a point mass on the drawn stop (rows and arrays unchanged)."""
    ids = [a[[d]] for a, d in zip(s3.ids, s3.drawn)]
    w = [np.ones(1) for _ in s3.ids]
    vin = [v[[d]] for v, d in zip(s3.vin, s3.drawn)]
    vout = [v[[d]] for v, d in zip(s3.vout, s3.drawn)]
    vrow = [None if v is None else v[[d]] for v, d in zip(s3.vrow, s3.drawn)]
    return dataclasses.replace(
        s3, ids=ids, w=w, drawn=np.zeros(len(ids), dtype=np.int64), vin=vin, vout=vout, vrow=vrow
    )


# ---------------------------------------------------------------- moments of the 70 table totals (26L-31)
