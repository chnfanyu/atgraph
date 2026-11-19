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
    origins, destinations -> (U0 rows, Upen rows or None))."""
    sh3 = s3.sh
    trips = sh3.trips
    n = s3.n
    first = stops[stops.kind == "first"].set_index("trip_id")
    tid_pos = pd.Series(np.arange(n), index=trips.index)
    cfg = {int(t): g for t, g in cf.groupby("trip_id", sort=False)}
    k30 = {}
    kper = pd.Index(I.PERIODS).get_indexer(p30.period)
    for (leg, kind, z1, z2), kk, P in zip(zip(p30.leg, p30.kind, p30.z1, p30.z2), kper, p30.P):
        k30.setdefault((int(leg), int(kind), int(z1), int(z2)), []).append((int(kk), np.asarray(P, dtype=np.float64)))
    k31 = {}
    for leg, kind, z1, z2, P in zip(p31.leg, p31.kind, p31.z1, p31.z2, p31.P):
        P = np.asarray(P, dtype=np.float64)
        k31[(int(leg), int(kind), int(z1), int(z2))] = (alts31[P > 0], P[P > 0])
    base = len(sh3.origin)
    new = dict(src=[], o=[], d=[], p30=[], park=[])  # virtual rows of stage 4, appended after stage 3's

    def add(src, o, d, key30, key31):
        new["src"].append(src)
        new["o"].append(o)
        new["d"].append(d)
        new["p30"].append(k30.get(key30))
        new["park"].append(k31.get(key31))
        if key30 not in k30:
            raise KeyError(f"stage 4 #30 rows missing for {key30}")
        return base + len(new["src"]) - 1

    legs = {}
    u0_req = []  # (leg position, r, s, origin z1, destination z2)
    checks = dict(legs=0, legs_point_first=0, drawn_sample_vs_stage3_bit_identical=0, virtual_rows=0)
    for t2, g in cfg.items():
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
            for o, i, P in zip(g.origin, g.ids, g.P)
        }
        same = np.array_equal(at[z1d][0], s3.ids[k]) and np.array_equal(
            at[z1d][1].view(np.int64), s3.w[k].view(np.int64)
        )
        checks["drawn_sample_vs_stage3_bit_identical"] += int(same)
        drawn_pos = {int(z): s for s, z in enumerate(s3.ids[k].tolist())}
        ids2, w2, r1, r2, r3, u0 = [], [], np.empty(len(ids1), dtype=np.int64), [], [], []
        shared3 = {}
        end = int(sh3.dest[p3])
        for r, z1 in enumerate(ids1.tolist()):
            if r == d1:
                ids2.append(s3.ids[k])
                w2.append(s3.w[k])
                r1[r] = p1
                r2.append(s3.vin[k])
                r3.append(s3.vout[k])
                u0.append(s3.vrow[k])
                continue
            if mutation == "last_drawn_sample":  # control: every z1 continues as the drawn first stop
                ids2.append(s3.ids[k])
                w2.append(s3.w[k])  # (its sample, weights, #30/#31 rows and U0 rows)
                r1[r] = add(p1, int(sh3.origin[p1]), z1, (t2, 1, z1, -1), (t2, 1, z1, -1))
                r2.append(s3.vin[k])
                r3.append(s3.vout[k])
                u0.append(s3.vrow[k])
                continue
            a, P = at[int(z1)]
            ids2.append(a)
            w2.append(P)
            r1[r] = add(p1, int(sh3.origin[p1]), z1, (t2, 1, z1, -1), (t2, 1, z1, -1))
            rr2 = np.empty(len(a), dtype=np.int64)
            rr3 = np.empty(len(a), dtype=np.int64)
            for s, z2 in enumerate(a.tolist()):
                rr2[s] = add(p2, z1, z2, (t2, 2, z1, z2), (t2, 2, z1, z2))
                if z2 in drawn_pos:
                    rr3[s] = s3.vout[k][drawn_pos[z2]]
                else:
                    if z2 not in shared3:
                        shared3[z2] = add(p3, z2, end, (t2, 3, -1, z2), (t2, 3, -1, z2))
                    rr3[s] = shared3[z2]
                u0_req.append((p2, r, s, int(z1), int(z2)))
            r2.append(rr2)
            r3.append(rr3)
            u0.append(None)
        legs[p2] = Leg2(p1=p1, p2=p2, p3=p3, k=k, ids1=ids1, w1=w1, d1=d1, ids2=ids2, w2=w2, r1=r1, r2=r2, r3=r3, u0=u0)
        checks["legs"] += 1
        checks["legs_point_first"] += int(len(ids1) == 1)
    src = np.asarray(new["src"], dtype=np.int64)
    m = len(src)
    N = base + m
    origin = np.r_[sh3.origin, np.asarray(new["o"], dtype=sh3.origin.dtype)]
    dest = np.r_[sh3.dest, np.asarray(new["d"], dtype=sh3.dest.dtype)]
    P30 = np.full((N,) + sh3.P30.shape[1:], np.nan)
    P30[:base] = sh3.P30
    for i, rows in enumerate(new["p30"]):
        for kk, P in rows:
            P30[base + i, kk] = P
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
    # parking CSR: stage 3's options, then stage 4's
    opts = [None] * N
    for i in range(base):
        if sh3.has_park[i]:
            a_, b_ = sh3.park_ptr[i], sh3.park_ptr[i + 1]
            opts[i] = (sh3.park_zone[a_:b_], sh3.park_p[a_:b_])
    for i, o in enumerate(new["park"]):
        opts[base + i] = o
    has_park = np.array([o is not None for o in opts])
    count = np.array([0 if o is None else len(o[0]) for o in opts], dtype=np.int64)
    ptr = np.zeros(N + 1, dtype=np.int64)
    np.cumsum(count, out=ptr[1:])
    zone = np.concatenate([o[0] for o in opts if o is not None] or [np.zeros(0, np.int64)]).astype(np.int64)
    prob = np.concatenate([o[1] for o in opts if o is not None] or [np.zeros(0)]).astype(np.float64)
    # #29: trip 2's row for each (z1, z2) of another first stop (as stage 3's vrow)
    side = sh3.side
    row_of = pd.Series(side.row.to_numpy(), index=side.index)
    U0, Upen, leg_row = sh3.U0, sh3.Upen, sh3.leg_row
    if u0_req:
        tids = [int(trips.index[q[0]]) for q in u0_req]
        U0x, Upx = u_rows(tids, [q[3] for q in u0_req], [q[4] for q in u0_req])
        base_u = len(U0)
        U0 = np.vstack([U0, U0x])
        if Upen is not None:
            Upen = np.vstack([Upen, Upx])
        if leg_row is not None:
            leg_row = np.r_[leg_row, sh3.leg_row[[row_of[t] for t in tids]]]
        for x, (p2, r, s, _, _) in enumerate(u0_req):
            L2 = legs[p2]
            if L2.u0[r] is None:
                L2.u0[r] = np.empty(len(L2.ids2[r]), dtype=np.int64)
            L2.u0[r][s] = base_u + x
    if mutation == "p29_drawn":  # control: trip 2's #29 row at the drawn first stop
        for L2 in legs.values():
            for r in range(len(L2.ids1)):
                if r != L2.d1:
                    L2.u0[r][:] = s3.vrow[L2.k][s3.drawn[L2.k]]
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
    rows: list  # per path: {local index in the tour -> row}
    u0: object  # per path: U0 row of the leg's moving middle trip (None: no middle trip moves)
    z28: object  # per path: the zone #28 reads (None: #28 reads none of this leg's stops)
    drawn: int  # the drawn path
    two: bool  # a two-stop leg with stage 4 paths


def leg_paths(s4, pos, lo, n, outbound):
    """The paths of the leg at ``pos[lo:lo + n]``."""
    s3 = s4.s3
    if n == 1:
        return Paths(np.ones(1), [{}], None, None, 0, False)
    p_in = int(pos[lo + n - 2])
    L2 = s4.legs.get(p_in) if n == 3 else None
    if L2 is not None and len(L2.ids1) > 1:
        W, rows, u0, z28, drawn = [], [], [], [], 0
        for r in range(len(L2.ids1)):
            for s in range(len(L2.ids2[r])):
                if r == L2.d1 and s == s3.drawn[L2.k]:
                    drawn = len(W)
                W.append(L2.w1[r] * L2.w2[r][s])
                rows.append({lo: int(L2.r1[r]), lo + 1: int(L2.r2[r][s]), lo + 2: int(L2.r3[r][s])})
                u0.append(None if L2.u0[r] is None else int(L2.u0[r][s]))
                z28.append(int(L2.ids2[r][s]) if outbound else int(L2.ids1[r]))
        moving_u0 = None if any(x is None for x in u0) else np.asarray(u0, dtype=np.int64)
        return Paths(np.asarray(W, dtype=np.float64), rows, moving_u0, np.asarray(z28, dtype=np.int64), drawn, True)
    k = s3.stop_of.get(p_in)
    if k is None:
        return Paths(np.ones(1), [{}], None, None, 0, False)
    R = range(len(s3.ids[k]))
    rows = [{lo + n - 2: int(s3.vin[k][r]), lo + n - 1: int(s3.vout[k][r])} for r in R]
    u0 = None if s3.vrow[k] is None else np.asarray(s3.vrow[k], dtype=np.int64)
    z28 = np.asarray(s3.ids[k], dtype=np.int64) if (outbound or n == 2) else None
    return Paths(np.asarray(s3.w[k], dtype=np.float64), rows, u0, z28, int(s3.drawn[k]), False)


def tour_expansion(s4, d29, t, pos, mutation=None, cache=None):
    """A tour's rows: stage 3's when no leg has a stage 4 path set with more than one first stop, else the paths."""
    sh = s4.sh
    n_o = int(sh.outbound[pos].sum())
    n_i = len(pos) - n_o
    two = any(
        s4.legs.get(int(pos[lo + n - 2])) is not None and len(s4.legs[int(pos[lo + n - 2])].ids1) > 1
        for lo, n in ((0, n_o), (n_o, n_i))
        if n == 3
    )
    if not two:
        return L.tour_expansion(s4.s3, d29, t, pos, None, cache)
    return tour_expansion_paths(s4, d29, t, pos, mutation, cache)


def tour_expansion_paths(s4, d29, t, pos, mutation=None, cache=None):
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
    base = L._unit_legs(sh, d29, t, start, end, n_o, n_i, t28, idx, mid[True], mid[False], cache)
    q1, q2 = Q1[:, idx], Q2[:, idx]
    if po.u0 is not None:
        So, Po = L._unit_leg_vec(sh, t, start, end, n_o, n_i, t28, idx, True, mid[True][:-1], po.u0, d29)
        MOs, MOp = np.einsum("xa,xaik->xik", q1, So), np.einsum("xa,xaijk->xijk", q1, Po)
    else:
        MOs, MOp = np.einsum("xa,aik->xik", q1, base[0]), np.einsum("xa,aijk->xijk", q1, base[1])
    if pi.u0 is not None:
        Si_, Pi_ = L._unit_leg_vec(sh, t, start, end, n_o, n_i, t28, idx, False, mid[False][:-1], pi.u0, d29)
        MIs, MIp = np.einsum("xa,xaik->xik", q2, Si_), np.einsum("xa,xaijk->xijk", q2, Pi_)
    else:
        MIs, MIp = np.einsum("xa,aik->xik", q2, base[2]), np.einsum("xa,aijk->xijk", q2, base[3])
    cross = base[4]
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
            pv = np.array([po.rows[x1].get(n_o - 1, int(pos[n_o - 1])) for x1 in range(len(W1a))], dtype=np.int64)
            me = np.array([pi.rows[x2].get(i, int(pos[i])) for x2 in range(len(W2a))], dtype=np.int64)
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
        moves = i in P_.rows[0]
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
        me = np.array([P_.rows[x][i] for x in range(X)], dtype=np.int64)
        pv = np.empty(X, dtype=np.int64)
        for x in range(X):
            if (i - 1) in P_.rows[x]:
                pv[x] = P_.rows[x][i - 1]
                if mutation == "carry_drawn" and P_.two and i == min(P_.rows[x]) + 1:
                    pv[x] = P_.rows[P_.drawn][i - 1]  # control: trip 2 carries the drawn first stop's parking
            else:
                pv[x] = int(pos[i - 1]) if i else -1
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
    parts = []
    for b, e in zip(first.tolist(), last.tolist()):
        t = int(tid[b])
        if want is not None and t not in want:
            continue
        parts.extend(tour_expansion(s4, d29, t, np.arange(b, e), mutation, {}))
    cat = lambda k, dt: np.concatenate([p[k] for p in parts]).astype(dt) if parts else np.zeros(0, dt)
    return cat(0, np.int64), cat(1, np.int64), cat(2, np.int64), cat(3, np.int64), cat(4, np.float64)


def expected_tables(s4, d29, leaf, mutation=None, tours=None):
    """The tables of the rows (``cells.tables``)."""
    return C.tables(s4.sh, leaf, expansion(s4, d29, mutation, tours))
