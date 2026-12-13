"""Stage 6's joint pass: a world's tables over every #24 configuration of its tours, from the world's diagonal copies.

A configuration c = (s_o, s_i) of a tour is the outbound leg of copy s_o and the inbound leg of copy s_i (``copies``).
The expected tables' inputs (stage 3's candidates, #30 and #31 of their virtual rows, #26's samples, #29's rows) are
made once, on the merged shard of the copies (``prepare``).  #28's alternatives are computed per configuration, on a
tours table of every configuration with its own trips (``p28_configs``).  Each configuration of a tour is then a
synthetic tour of the merged shard -- its key (negative), its positions (the two copies' legs), its #28 table and its
legs' middle rows registered -- weighed by the world's weight x P24(c).

Each configuration's tables are stage 3's (Stage 6's law): every leg's last stop integrated over
its #26 sample, the stops before it as #26 drew them.  So no leg is integrated at its first stop
(``base.stage4_inputs(..., first_stops=False)``), and the kernel holds stage 3's law in stage 4's form.

``tour_joint_g`` makes every configuration of a tour in one expansion.  The kernel's per-tour expansion
(``twostop.tour_expansion_paths_g``) makes, per configuration: #28's probabilities per pair of the zones it reads
(P28u), each leg's weights over the alternatives (Q1, Q2: the other leg's paths summed), each leg's period marginals
(its #29 laws contracted with its Q), then the rows of every trip.  A leg's rows are linear in its Q, and its Q enters
only through its sums by law (``laststop._by_law``); the inbound first trip alone reads both legs.  So, per tour:

* per configuration (weight w_c): P28u, Q1, Q2 as the kernel makes them; each leg's w_c x (Q summed by law) added into
  that leg variant's matrix (paths x the union of its laws over the configurations); the inbound first trip's rows,
  times w_c;
* per leg variant: its laws asked once, contracted once with the summed matrix, and the rows of its other trips emitted
  once, already weighted.

The same sums as one pass per configuration, in another grouping: equal to the passes of ``stage6.f_tables``
within the float tolerance (``stage6.TOL``; ``atgraph verify`` compares the two).  ``joint_pass_chunked`` runs a world's
households in groups and ``joint_tables_x`` its tours in batches (the memory of a world); the groups' and batches'
tables are added cell by cell, so the sizes are part of what a run's tables are, bit for bit.
"""

from __future__ import annotations

import dataclasses
import time

import numpy as np
import pandas as pd

from atgraph.engine import speed
from atgraph.engine.steps import stop_frequency as _m24
from atgraph.engine.steps import trip_scheduling_choice as _m28

from . import base as B
from . import cells as C
from . import copies as CP
from . import dp as DP
from . import front as F
from . import laststop as L
from . import stage5 as S5
from . import twostop as TS

# a world's households per joint pass: the copies and the preparation have a cost per call that larger groups
# spread, and each household holds memory while its group runs.  On a shard of the full region (the drawn pass's
# whole joint pass): 150 -> 179.3 s, 300 -> 166.6 s, 600 -> 163.6 s; each process's peak +0.7 GiB at 300 and
# +1.9 GiB at 600 over 150's.  A run setting (tables equal within the float tolerance whatever its value).
HOUSEHOLDS_PER_PASS = 300
TOURS_PER_BATCH = 64  # tours whose law requests are answered together and whose rows are turned into cells at once

_COLUMNS = (
    ("outbound_duration", np.int64),
    ("main_leg_duration", np.int64),
    ("inbound_duration", np.int64),
    ("U", np.float64),
    ("P", np.float64),
)


def available(diagonal, cs):
    """The configurations whose two copies are among ``cs``."""
    have = {c.s for c in cs}
    return [lab for lab in diagonal.labels if diagonal.shape[lab][0] in have and diagonal.shape[lab][1] in have]


def config_trips(cs, so, si, M, renumber):
    """Configuration (so, si)'s trips: copy so's outbound legs and copy si's inbound legs, each trip's tour renumbered
    by ``renumber`` (tour ids -> new ids) and its canonical id with it."""
    cb = {c.s: c for c in cs}
    a = cb[so].state.table("trips")
    b = cb[si].state.table("trips")
    t = pd.concat([a[a["outbound"].to_numpy(bool)], b[~b["outbound"].to_numpy(bool)]]).copy()
    tour, off = CP._split(t.index, M)
    new_tour = np.asarray(renumber(tour), dtype=np.int64)
    t.index = pd.Index(new_tour * (2 * M) + off, name=t.index.name)
    t["tour_id"] = new_tour
    return t.sort_index()


def by_tour(frame):
    """[(tour id, (d_ob, main, d_ib, U, P))] of #28's frame, a tour's rows in the frame's order and the tours in the
    order they first come (``groupby(sort=False)``'s), from one pass over the column: each tour's rows must be together
    (``base.p28_frame`` keeps the step's order; refused otherwise)."""
    t = frame["tour_id"].to_numpy(np.int64)
    if not len(t):
        return []
    starts = np.r_[0, np.flatnonzero(t[1:] != t[:-1]) + 1]
    ends = np.r_[starts[1:], len(t)]
    heads = t[starts]
    if len(np.unique(heads)) != len(heads):
        raise ValueError("stage6: a tour's #28 alternatives are not together in #28's frame")
    cols = [frame[c].to_numpy(dt) for c, dt in _COLUMNS]
    return [(int(h), tuple(c[s:e] for c in cols)) for h, s, e in zip(heads.tolist(), starts.tolist(), ends.tolist())]


def p28_configs(ctx, cs, diagonal, M):
    """#28's alternatives of every tour at every configuration, {(tour id, label): (d_ob, main, d_ib, U, P)}: the
    step's own function on one state of the configurations (tours renumbered nc t + c, nc the number of #24's
    alternatives, c a configuration's position among them)."""
    labels = list(diagonal.labels)
    nc = len(labels)
    first = cs[0].state
    usable = set(available(diagonal, cs))
    tours, trips = [], []
    for c, lab in enumerate(labels):
        if lab not in usable:
            continue
        so, si = diagonal.shape[lab]
        t = first.table("tours").copy()
        t.index = pd.Index(t.index.to_numpy(np.int64) * nc + c, name=t.index.name)
        if "parent_tour_id" in t.columns:
            t["parent_tour_id"] = t["parent_tour_id"] * nc + c
        tours.append(t)
        trips.append(config_trips(cs, so, si, M, lambda x, c=c: np.asarray(x, np.int64) * nc + c))
    tables = dict(first.tables)
    tables["tours"] = pd.concat(tours).sort_index()
    tables["trips"] = pd.concat(trips).sort_index()
    model = ctx.model(("trip_scheduling_choice",), lambda: _m28.Model(ctx.configs_obj()))
    r = _m28.run(model, {t: tables[t] for t in model.tables}, ctx.skim_dict(), order=None, base_seed=first.base_seed)
    return {(T // nc, labels[T % nc]): arrays for T, arrays in by_tour(B.p28_frame(r))}


@dataclasses.dataclass
class Prepared:
    s3: object
    s4: object
    law: object
    leaf: object
    base: object
    configs: list  # per original tour: [(key, label, positions)]
    t28: dict
    seconds: dict


def prepare(ctx, plan, shard, cs, M, diagonal):
    """The merged shard of the copies with stage 3 loaded (in stage 4's form), and every configuration of every tour
    registered as a synthetic tour."""
    t0 = time.perf_counter()
    labels = list(diagonal.labels)
    nc = len(labels)
    st, r26, parent, _ = CP.merged(cs, M, diagonal.n)
    base = F.FrontBase(
        plan, st, shard, results={"trip_destination": r26}, parents={"trip_destination": parent}, cache=ctx.cache
    )
    base.trip_source = CP.source(M, diagonal.n)
    sh, law = F.stage2(base, p28=False)  # the configurations' #28 is p28_configs' (the copy tours' is never read)
    leaf = B.leaf_for(base)
    t1 = time.perf_counter()
    samples = base.p26_samples()
    cand, p30c, p31c, zones = B.stage3_inputs(base, sh, samples)
    s3 = L.load_from(sh, cand, p30c, p31c, zones, sh.p28, B.engine_rows(base), B.coef_28(base), base.plan["skims"])
    del p30c, p31c
    stops, cf, p30, p31, zones2 = B.stage4_inputs(base, s3, samples, first_stops=False)
    s4 = TS.load_from(s3, stops, cf, p30, p31, zones2, B.engine_rows(base))
    del p30, p31, cf
    t2 = time.perf_counter()
    t28 = p28_configs(ctx, cs, diagonal, M)
    t3 = time.perf_counter()
    n = s3.n
    tid = s4.sh.tour[:n]
    first = np.flatnonzero(np.r_[True, tid[1:] != tid[:-1]])
    last = np.r_[first[1:], n]
    cum_ob = np.concatenate((np.zeros(1, np.int64), np.cumsum(s4.sh.outbound[:n], dtype=np.int64)))
    pos_of, n_ob = {}, {}  # each tour's rows, and how many of them are outbound (its rows' outbound flags summed)
    for b, e in zip(first.tolist(), last.tolist()):
        pos_of[int(tid[b])] = np.arange(b, e)
        n_ob[int(tid[b])] = int(cum_ob[e] - cum_ob[b])
    # the kernel reads stage 4's stage 3 (``twostop.load_from``: ``dataclasses.replace`` of s3, which shares the #28
    # dict but not the middle rows' cache, an attribute built on first use): the synthetic tours are registered there
    if s4.s3.p28 is not s3.p28:
        raise AssertionError("stage6: stage 4's stage 3 does not share stage 3's #28 table")
    L._mid(s4.s3, int(tid[0]))  # the middle rows' cache of the kernel's stage 3
    mid = s4.s3._mid_cache
    empty = np.zeros(0, dtype=np.int64)
    configs, extra = [], []
    usable = set(available(diagonal, cs))
    for t in cs[0].state.table("tours").index.to_numpy(np.int64).tolist():
        mine = []
        for ci, lab in enumerate(labels):
            if lab not in usable:
                continue
            so, si = diagonal.shape[lab]
            key = -(t * nc + ci + 1)
            co, cn = t * diagonal.n + so, t * diagonal.n + si
            po, pi = pos_of[co], pos_of[cn]
            n_o, n_oi = n_ob[co], n_ob[cn]
            mine.append((key, lab, np.concatenate((po[:n_o], pi[n_oi:]))))  # np.r_'s array, without its parsing
            mid[(key, True)] = mid.get((co, True), empty)
            mid[(key, False)] = mid.get((cn, False), empty)
            if (t, lab) in t28:
                s3.p28[key] = t28[(t, lab)]
            extra.append((key, co))
        configs.append((t, mine))
    for shard_obj in {id(s3.sh): s3.sh, id(s4.sh): s4.sh}.values():
        src = shard_obj.tours.loc[[c for _, c in extra]].copy()
        src.index = pd.Index([k for k, _ in extra], name=shard_obj.tours.index.name)
        shard_obj.tours = pd.concat([shard_obj.tours, src])
    seconds = dict(
        merge_stage2=round(t1 - t0, 2),
        stage34_inputs=round(t2 - t1, 2),
        p28_configs=round(t3 - t2, 2),
        register=round(time.perf_counter() - t3, 2),
    )
    return Prepared(s3, s4, law, leaf, base, configs, t28, seconds)


# ---------------------------------------------------------------- every configuration of a tour in one expansion


def _t28(s3, key, start, end):
    """#28's alternatives of a configuration (the kernel's ``direct`` case: none recorded, one split of the tour)."""
    t28 = s3.p28.get(key)
    if t28 is not None:
        return t28
    return (np.zeros(1, np.int64), np.array([end - start], np.int64), np.zeros(1, np.int64), np.zeros(1), np.ones(1))


class _Leg:
    """One leg variant of a tour: its paths (from the first configuration that uses it: the same rows in every one),
    the union of its laws' keys over those configurations, and its matrix of paths x keys, summed with the weights."""

    def __init__(self, P, outbound, n, lo, positions, mid):
        self.P, self.outbound, self.n, self.lo = P, outbound, n, lo
        self.positions = np.asarray(positions, dtype=np.int64)
        self.mid = mid
        self.vec = P.u0 is not None
        self.col = {}
        self.keys = []
        self.parts = []

    def add(self, sh, start, end, n_o, n_i, t28, idx, qw):
        """One configuration's contribution: its alternatives ``idx`` with weights ``qw`` (paths x alternatives, times
        w_c), summed by law (the kernel's keys: ``_leg_vec_prepare`` or ``_leg_contracted``'s)."""
        if self.vec:
            _req, (values, inverse, _n) = L._leg_vec_prepare(
                sh, start, end, n_o, n_i, t28, idx, self.outbound, self.mid[:-1], self.P.u0
            )
            keys = [tuple(int(x) for x in v) for v in values]
        else:
            idx = np.asarray(idx, dtype=np.int64)
            d_ob, d_ib = np.asarray(t28[0], dtype=np.int64)[idx], np.asarray(t28[2], dtype=np.int64)[idx]
            k = d_ob[:, None] if self.outbound else np.stack([np.minimum(d_ob, d_ib), d_ib], axis=1)
            values, inverse = L._unique_rows(k)
            keys = [tuple(int(x) for x in v) for v in np.asarray(values).tolist()]
        inverse = np.asarray(inverse, dtype=np.int64).reshape(-1)
        Qu = L._by_law(np.asarray(qw, dtype=np.float64), inverse, len(keys))
        cols = np.array([self.col.setdefault(kk, len(self.col)) for kk in keys], dtype=np.int64)
        self.keys = list(self.col)  # in column order
        self.parts.append((cols, Qu))

    def total(self):
        """The matrix (paths x keys): each configuration's sums by law added in (its keys are distinct)."""
        Q = np.zeros((len(self.P.W), len(self.col)))
        for cols, Qu in self.parts:
            Q[:, cols] += Qu
        return Q

    def request(self, sh):
        """The leg's vector laws, one per key (the kernel's ``LawRequest``)."""
        return L.LawRequest(sh, self.mid[:-1], self.P.u0, [(k[0], k[1]) for k in self.keys], self.outbound)

    def marginals(self, sh, d29, t, start, end, laws, cache):
        """(S, P): the leg's period marginals per path, its laws contracted with the summed matrix."""
        K = DP.NPER
        Q = self.total()
        U = len(self.keys)
        inverse = np.arange(U, dtype=np.int64)
        if self.vec:
            return L._leg_vec_finish((self.keys, inverse, self.n), laws, Q)
        law = L._Law(
            sh,
            d29,
            None,
            self.mid if self.outbound else np.zeros(0, np.int64),
            np.zeros(0, np.int64) if self.outbound else self.mid,
            cache,
        )
        one = np.ones(1)
        n = self.n
        blocks, firsts, lasts = [], [], []
        for key in self.keys:
            if self.outbound:
                dv = key[0]
                blocks.append(law.leg(t, True, dv, dv) if n > 2 else (None, one))
                firsts.append(start)
                lasts.append(start + dv if n > 1 else start)
            else:
                ev, dv = key
                blocks.append(law.leg(t, False, ev, dv) if n > 2 else (None, one))
                firsts.append(end - dv if n > 1 else end)
                lasts.append(end)
        if speed.on("batch"):  # the compiled finish, as laststop's legs
            done = L._finish(
                Q,
                inverse,
                firsts,
                lasts,
                n,
                [(Sx, np.asarray(Wx, dtype=np.float64).reshape(1, -1)) for Sx, Wx in blocks],
            )
            if done is not None:
                return done
        Ws, Ls, cols = [], [], []
        for u, ((Sx, Wx), fv, lv) in enumerate(zip(blocks, firsts, lasts)):
            Wx = np.asarray(Wx, dtype=np.float64).reshape(-1)
            Ws.append(Wx)
            Ls.append(DP.leg_labels(fv, lv, n, Sx))
            cols.append(np.full(len(Wx), u, dtype=np.int64))
        col = np.concatenate(cols)
        return L._accumulate(Q[:, col] * np.concatenate(Ws)[None, :], np.concatenate(Ls, axis=0), K)


def _emit_leg(out, leg, Ms, Mp, sh, npark):
    """The rows of a leg variant's trips (the inbound first trip apart), as the kernel's per-trip branches make them,
    with the marginals already weighted."""
    K = DP.NPER
    P, n, lo, positions = leg.P, leg.n, leg.lo, leg.positions
    W = np.asarray(P.W, dtype=np.float64)
    for li in range(n):
        if not leg.outbound and li == 0:
            continue
        i = lo + li
        moves = i in P.keys
        if not moves:
            r = int(positions[li])
            first_of_tour = leg.outbound and li == 0
            carry = bool((not first_of_tour) and sh.has_park[r - 1] and npark[r - 1] > 0)
            single = np.einsum("r,rk->k", W, Ms[:, li])
            pair = np.einsum("r,rjk->jk", W, Mp[:, li]) if carry else None
            L._emit(out, r, None if first_of_tour else r - 1, single, pair, carry, 1.0)
            continue
        X = len(W)
        me = P.column(i).astype(np.int64)
        prev_col = P.column(i - 1)
        if prev_col is not None:
            pv = prev_col.astype(np.int64)
        else:
            pv = np.full(X, int(positions[li - 1]) if li > 0 else -1, dtype=np.int64)
        ok = pv >= 0
        safe = np.where(ok, pv, 0)
        carry = ok & sh.has_park[safe] & (npark[safe] > 0) & (i > 0)
        L._emit_many(out, me, pv, Ms[:, li], Mp[:, li].reshape(X, K * K), carry, W)


def _compiled_p28_pairs():
    from . import tour_rows

    return tour_rows.p28_pairs


@speed.faster("compile", _compiled_p28_pairs)
def p28_pairs(U, c, f, f0):
    """#28's probabilities for every pair (zl, m) of the zones the legs read: the softmax over the alternatives of
    U + c (f[zl, m] - f0), c = #28's coefficient x each alternative's main leg duration (``f``: the free-flow time
    between the zones, ``f0`` the drawn pair's)."""
    Ua = np.asarray(U, dtype=np.float64)[None, None, :] + c[None, None, :] * (f - f0)[:, :, None]
    e = np.exp(Ua - Ua.max(axis=2, keepdims=True))
    return e / e.sum(axis=2, keepdims=True)


def _entry(s4, legs, out, key, pos, w, start, end):
    """One configuration of a tour (``key``: its synthetic tour; ``pos``: its trips' positions; ``w``: its weight):
    its legs' sums by law added into the tour's leg variants (``legs``: {(outbound, positions): _Leg}) and the rows of
    its inbound first trip appended to ``out``."""
    s3, sh, npark = s4.s3, s4.sh, s4.npark
    K = DP.NPER
    n_o = int(sh.outbound[pos].sum())
    n_i = len(pos) - n_o
    po = TS.leg_paths(s4, pos, 0, n_o, True)
    pi = TS.leg_paths(s4, pos, n_o, n_i, False)
    mid = L._mid(s3, key)
    t28 = _t28(s3, key, start, end)
    _d_ob, main_a, _d_ib, U, Prec = t28
    dep_ib = pi.z28 is not None
    L0, F0 = int(sh.origin[pos[n_o - 1]]), int(sh.dest[pos[n_o]])
    Ls = po.z28 if po.z28 is not None else np.array([L0])
    Fs = pi.z28 if dep_ib else np.array([F0])
    Lu, iL = np.unique(Ls, return_inverse=True)
    Fu, iF = np.unique(Fs, return_inverse=True)
    z = s3.zindex
    f = s3.fft[z[Lu][:, None], z[Fu][None, :]].astype(np.float64)
    f0 = float(s3.fft[z[L0], z[F0]])
    P28u = p28_pairs(U, s3.coef * np.asarray(main_a).astype(np.float64), f, f0)
    hl, hf = np.flatnonzero(Lu == L0), np.flatnonzero(Fu == F0)
    if len(hl) and len(hf):
        P28u[hl[0], hf[0]] = Prec
    W1a, W2a = np.asarray(po.W, dtype=np.float64), np.asarray(pi.W, dtype=np.float64)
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
    for outbound, P, n, lo, q, mrows in ((True, po, n_o, 0, q1, mid[True]), (False, pi, n_i, n_o, q2, mid[False])):
        lk = (outbound, tuple(pos[lo : lo + n].tolist()))
        leg = legs.get(lk)
        if leg is None:
            leg = legs[lk] = _Leg(P, outbound, n, lo, pos[lo : lo + n], np.asarray(mrows, dtype=np.int64))
        elif len(leg.P.W) != len(P.W) or not np.array_equal(np.asarray(leg.P.W), np.asarray(P.W)):
            raise ValueError("stage6: one leg variant with different paths in two configurations")
        leg.add(sh, start, end, n_o, n_i, t28, idx, q * w)
    # the inbound first trip: per configuration (its departure is the alternative's; the trip before it is the
    # configuration's outbound last trip)
    cross = L._cross_labels(t28, idx, start, end, n_o, n_i)
    ccell = cross[:, 0] * K + cross[:, 1]
    i = n_o
    if n_o >= 2 and po.z28 is not None and sh.has_park[pos[n_o - 1]]:
        PPu = L._cell_sums(P28u[:, :, idx], ccell, K * K)
        PP = PPu[iL][:, iF if dep_ib else np.zeros(len(W2a), dtype=np.int64)]
        col = po.column(n_o - 1)
        pv = np.full(len(W1a), int(pos[n_o - 1]), dtype=np.int64) if col is None else col.astype(np.int64)
        col = pi.column(i)
        me = np.full(len(W2a), int(pos[i]), dtype=np.int64) if col is None else col.astype(np.int64)
        X1, X2 = len(W1a), len(W2a)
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
    single_c = L._cell_sums(q2, cross[:, 1], K)  # (paths, K): the trip's period, from each alternative's
    if i not in pi.keys:
        r = int(pos[i])
        # the trip before it is the configuration's outbound last trip (copy s_o's), not the row before r in the
        # merged shard (copy s_i's own outbound last trip): otherwise a tour at 0out_3in whose inbound first trip is
        # fixed would carry copy 3's parking
        q = int(pos[i - 1])
        carry = bool(sh.has_park[q] and npark[q] > 0)
        single = np.einsum("r,rk->k", W2a, single_c)
        pair = L._cell_sums(np.einsum("x,xa->a", W2a, q2), ccell, K * K).reshape(K, K) if carry else None
        L._emit(out, r, q, single, pair, carry, w)
        return
    X = len(W2a)
    me = pi.column(i).astype(np.int64)
    pv = np.full(X, int(pos[i - 1]), dtype=np.int64)
    ok = pv >= 0
    safe = np.where(ok, pv, 0)
    carry = ok & sh.has_park[safe] & (npark[safe] > 0)
    pairs = np.zeros((X, K * K))
    if carry.any():
        pairs = np.where(carry[:, None], L._cell_sums(q2, ccell, K * K), pairs)
    L._emit_many(out, me, pv, single_c, pairs, carry, W2a * w)


def _legs_rows(s4, d29, t, legs, out, start, end, cache):
    """A tour's leg variants: their vector laws asked for at once (the generator yields the requests:
    ``laststop.drive_many``), each variant's marginals from its summed matrix and the rows of its other trips
    (``_emit_leg``) appended to ``out``, which it returns."""
    sh, npark = s4.sh, s4.npark
    vec = [leg for leg in legs.values() if leg.vec]
    laws = (yield [leg.request(sh) for leg in vec]) if vec else []
    got = dict(zip([id(leg) for leg in vec], laws))
    for leg in legs.values():
        Ms, Mp = leg.marginals(sh, d29, t, start, end, got.get(id(leg)), cache)
        _emit_leg(out, leg, Ms, Mp, sh, npark)
    return out


def _compiled_tour_joint_g():
    from . import tour_rows

    return tour_rows.tour_joint_g


@speed.faster("compile", _compiled_tour_joint_g)
def tour_joint_g(s4, d29, t, entries, cache=None):
    """The rows of every configuration of tour ``t`` (``entries``: (key, label, positions, w_c) with w_c > 0), the
    weights in the rows; a generator that yields its law requests (``laststop.drive_many``)."""
    sh = s4.sh
    cache = {} if cache is None else cache
    out, legs = [], {}
    start = end = None
    for key, _lab, pos, w in entries:
        pos = np.asarray(pos, dtype=np.int64)
        s0, e0 = int(sh.tours.at[key, "start"]), int(sh.tours.at[key, "end"])
        if start is None:
            start, end = s0, e0
        elif (s0, e0) != (start, end):
            raise ValueError("stage6: the configurations of a tour with different start or end")
        _entry(s4, legs, out, key, pos, w, start, end)
    return (yield from _legs_rows(s4, d29, t, legs, out, start, end, cache))


def _summed(parts):
    """Tables {name: (o, d, v)} summed cell by cell, the cells sorted (as ``cells.tables`` sorts them): each cell's
    values added from 0.0 in the parts' order and each part's (np.bincount's order, np.add.at's).  The cells are found
    by one sort of the key origin << 32 | destination -- the lexicographic order of (origin,
    destination), zone positions being non-negative and below 2**31 -- else by np.unique's rows."""
    out = {}
    for n in sorted({n for t in parts for n in t}):
        o = np.concatenate([np.asarray(t[n][0], np.int64) for t in parts if n in t])
        d = np.concatenate([np.asarray(t[n][1], np.int64) for t in parts if n in t])
        v = np.concatenate([np.asarray(t[n][2], np.float64) for t in parts if n in t])
        if not len(v):
            continue
        if o.min() >= 0 and d.min() >= 0 and o.max() < 2**31 and d.max() < 2**31:
            cells, inverse = np.unique((o << 32) | d, return_inverse=True)
            total = np.bincount(inverse.reshape(-1), weights=v, minlength=len(cells))
            out[n] = ((cells >> 32).astype(np.int64), (cells & 0xFFFFFFFF).astype(np.int64), total)
            continue
        cells, inverse = np.unique(np.stack([o, d], axis=1), axis=0, return_inverse=True)
        total = np.zeros(len(cells))
        np.add.at(total, inverse.reshape(-1), v)
        out[n] = (cells[:, 0].copy(), cells[:, 1].copy(), total)
    return out


def merge_tables(parts):
    """A batch's tables summed with the others' (one part: as it is)."""
    if len(parts) == 1:
        return parts[0]
    return _summed(parts)


def _joined(out):
    """The emitted parts (pos, prev, j, k, w) joined into five arrays."""
    dts = (np.int64, np.int64, np.int64, np.int64, np.float64)
    if not out:
        return tuple(np.zeros(0, dt) for dt in dts)
    return tuple(np.concatenate([np.asarray(p[k]) for p in out]).astype(dt) for k, dt in enumerate(dts))


def joint_tables_x(prep, weights, chunk=TOURS_PER_BATCH, timing=None):
    """The tables of every configuration of every tour, each tour's configurations in one expansion
    (``tour_joint_g``): (tables, the number of rows).  ``weights``: {(tour id, label): w_c}; a configuration of weight 0
    is skipped.  ``chunk`` tours at a time: their law requests answered together (``laststop.drive_many``), their rows
    made into cells (``cells.tables``) and those tables summed with the others' (the rows are never all held at once:
    tens of millions on 1,296 zones)."""
    chunk = int(chunk)
    todo = []
    for t, mine in prep.configs:
        entries = [(key, lab, pos, float(weights.get((t, lab), 0.0))) for key, lab, pos in mine]
        entries = [e for e in entries if e[3] > 0]
        if entries:
            todo.append((t, entries))
    parts, nrows, t_expand, t_cells = [], 0, 0.0, 0.0
    for g in range(0, len(todo), chunk):
        t0 = time.perf_counter()
        gens = [tour_joint_g(prep.s4, prep.law, t, entries, {}) for t, entries in todo[g : g + chunk]]
        rows = _joined([r for rows in L.drive_many(gens, prep.law, chunk=chunk) for r in rows])
        t1 = time.perf_counter()
        nrows += len(rows[0])
        if len(rows[0]):
            parts.append(C.tables(prep.s4.sh, prep.leaf, rows))
        del rows
        if len(parts) >= 32:
            parts = [merge_tables(parts)]
        t_expand += t1 - t0
        t_cells += time.perf_counter() - t1
    t2 = time.perf_counter()
    tabs = merge_tables(parts) if parts else {}
    if timing is not None:
        timing["expand"] = round(t_expand, 2)
        timing["cells"] = round(t_cells + time.perf_counter() - t2, 2)
    return tabs, nrows


# ---------------------------------------------------------------- a world's joint pass


def joint_pass(ctx, plan, shard, st, phase_b, weight, point=None, tours_per_batch=TOURS_PER_BATCH, copies=None):
    """Every #24 configuration of the tours of ``st`` (a state after #23) that weigh: (tables weighed weight x P24(c),
    the totals check's point tables or None, a record of the parts, the weight's sum).  ``point``: (point weights by
    tour id, the
    run's stop frequency by tour id): the point tables weigh a tour at its drawn stop frequency only.  ``copies``:
    (the diagonal copies, P24 by tour) made already (``joint_pass_chunked``: the world's, cut to the group); default
    ``copies.copies_weighted`` on ``st``."""
    m24 = ctx.model(("stop_frequency",), lambda: _m24.Model(ctx.configs_obj()))
    diagonal = CP.Diagonal.of(m24)
    M = int(m24.max_trips_per_leg)
    labels = list(diagonal.labels)
    saved = (ctx.world, ctx.weights, ctx.results)
    t0 = time.perf_counter()
    if copies is None:
        cs, p24, _needed = CP.copies_weighted(ctx, st, phase_b, weight, m24, diagonal)
        ctx.world, ctx.weights, ctx.results = saved
    else:
        cs, p24 = copies
    t1 = time.perf_counter()
    prep = prepare(ctx, plan, shard, cs, M, diagonal)
    t2 = time.perf_counter()
    tours = cs[0].state.table("tours").index.to_numpy(np.int64)
    w = weight.reindex(tours).to_numpy(np.float64)
    if np.isnan(w).any():
        raise ValueError("stage6: a tour of the copies without its world weight")
    P = p24.reindex(tours)[labels].to_numpy(np.float64)
    if np.isnan(P).any():
        raise ValueError("stage6: a tour of the copies without #24's probabilities")
    weights = {
        (int(t), lab): float(w[i] * P[i, c]) for i, t in enumerate(tours.tolist()) for c, lab in enumerate(labels)
    }
    registered = {(int(t), lab) for t, mine in prep.configs for _k, lab, _p in mine}
    missing = [x for x, v in weights.items() if v > 0 and x not in registered]
    if missing:
        raise AssertionError(
            f"stage6: {len(missing)} configurations weigh but their copies were not run: {missing[:2]}"
        )
    split = {}
    tabs, n_rows = joint_tables_x(prep, weights, chunk=tours_per_batch, timing=split)
    ptabs = None
    if point is not None:
        pw, run_sf = point
        pw = pw.reindex(tours).fillna(0.0)
        sf = run_sf.reindex(tours).astype(str)
        unknown = set(sf[pw.to_numpy() > 0]) - set(labels)
        if unknown:
            raise ValueError(f"stage6: a drawn stop frequency that is not an alternative of #24: {sorted(unknown)[:3]}")
        pweights = {(int(t), sf.at[t]): float(pw.at[t]) for t in tours.tolist() if pw.at[t] > 0}
        ptabs, _ = joint_tables_x(prep, pweights, chunk=tours_per_batch)
    t3 = time.perf_counter()
    info = dict(
        copies=round(t1 - t0, 2),
        prepare=round(t2 - t1, 2),
        prepare_parts=prep.seconds,
        kernel=round(t3 - t2, 2),
        kernel_parts=split,
        tours=int(len(tours)),
        configurations=int(sum(1 for v in weights.values() if v > 0)),
        rows=int(n_rows),
        merged_trips=int(prep.s3.n),
        copies_run=[int(c.s) for c in cs],
    )
    del prep, cs
    return tabs, ptabs, info, float(w.sum())


def _merge_info(infos):
    out = {}
    for info in infos:
        for k, v in info.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                out[k] = round(out.get(k, 0) + v, 2) if isinstance(v, float) else out.get(k, 0) + v
            elif isinstance(v, dict):
                sub = out.setdefault(k, {})
                for kk, vv in v.items():
                    if isinstance(vv, (int, float)):
                        sub[kk] = round(sub.get(kk, 0) + vv, 2) if isinstance(vv, float) else sub.get(kk, 0) + vv
            elif k == "copies_run":
                out[k] = sorted(set(out.get(k, [])) | set(v))
    out["passes"] = len(infos)
    return out


def joint_pass_chunked(
    ctx, plan, shard, st, phase_b, weight, point=None, households=HOUSEHOLDS_PER_PASS, tours_per_batch=TOURS_PER_BATCH
):
    """``joint_pass`` on the households of ``st`` in groups of at most ``households``, the tables summed: a tour's
    tables come from the tour alone (#24 reads the household's tours: a household stays whole), so the groups' tables
    add up to the whole's (the sums in another order: within the float tolerance).  Bounds a world's memory.

    The diagonal copies are made once for the whole world (``copies.copies_weighted``) and cut to each group
    (``copies.group_copies``): a group's copies are its households' rows of the world's, the same choices; their
    last bits are those of #26's batches over the world's trips (within the float tolerance, as the groups' sums).  The
    preparation and the kernel run per group: their memory grows with the households (about 16 MB a household on the
    region), the copies' little."""
    size = int(households)
    hh = np.unique(st.table("households").index.to_numpy(np.int64))
    if size <= 0 or len(hh) <= size:
        return joint_pass(ctx, plan, shard, st, phase_b, weight, point=point, tours_per_batch=tours_per_batch)
    m24 = ctx.model(("stop_frequency",), lambda: _m24.Model(ctx.configs_obj()))
    diagonal = CP.Diagonal.of(m24)
    saved = (ctx.world, ctx.weights, ctx.results)
    t0 = time.perf_counter()
    world_copies, p24, _needed = CP.copies_weighted(ctx, st, phase_b, weight, m24, diagonal)
    ctx.world, ctx.weights, ctx.results = saved
    copies_world = time.perf_counter() - t0
    tabs, ptabs, infos, wsum, cutting = [], [], [], 0.0, 0.0
    for g in range(0, len(hh), size):
        group = hh[g : g + size]
        stc = S5.subset_state(st, group)
        tours = stc.table("tours").index
        wc = weight.reindex(tours)
        if not (wc.fillna(0.0).to_numpy() > 0).any():
            continue
        t1 = time.perf_counter()
        cs = CP.group_copies(world_copies, p24, wc, diagonal, group)
        cutting += time.perf_counter() - t1
        pc = None if point is None else (point[0].reindex(tours).fillna(0.0), point[1])
        t, pt, info, w = joint_pass(
            ctx, plan, shard, stc, phase_b, wc, point=pc, tours_per_batch=tours_per_batch, copies=(cs, p24)
        )
        tabs.append(t)
        if pt is not None:
            ptabs.append(pt)
        infos.append(info)
        wsum += w
    del world_copies
    info = _merge_info(infos)
    info["copies_world"] = round(copies_world, 2)
    info["copies_cut"] = round(cutting, 2)
    info["copies"] = round(info.get("copies", 0.0) + copies_world + cutting, 2)
    return (
        merge_tables_world(tabs),
        (merge_tables_world(ptabs) if point is not None else None),
        info,
        wsum,
    )


def merge_tables_world(parts):
    """The household groups' tables summed (every part summed, one too)."""
    return _summed(parts)
