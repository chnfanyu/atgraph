"""Expected trip tables of steps 28-31 over the timing law, by period marginals.

    E[tables] = sum_t sum_(j, k) P(period of t-1 = j, period of t = k) * c_t(j, k)

c_t(j, k) is the contribution of trip t departing in skim period k when its predecessor (the previous row, same tour,
carrying parking options) departs in period j.  The predecessor enters only through the sum of its auto-mode
probabilities at period j: an auto trip starts where the previous trip parked.  A trip whose predecessor carries no
parking options needs P(period of t = k) only.  The marginals come from #28's alternatives and #29's law of each leg
(``timing.leg_patterns``) under the departure rule

    outbound: first trip at start; middle trips at start + cumulative stop durations; last at start + d_ob
    inbound:  first trip at end - d_ib; middle trips at that + cumulative stop durations; last at end
    a leg of one trip: start (outbound) or end (inbound)

Given an alternative the two legs are independent (one draw per leg) and the outbound last and inbound first
departures are fixed, so P(j, k) for the pair where the legs meet is a point mass per alternative.

A law answers ``alternatives(tour_id, start, end)`` and ``leg(tour_id, outbound, d_ob, D)``.  ``TimingLaw`` is the
full law of #28 and #29 (stage 2).  ``PointLaw`` puts all weight on what the run drew: stage 1, and the degenerate
checks of the later stages.

``expected_tables`` turns the expansion rows into table cells (``cells.tables``).  Equal rows in equal order give
equal bits there; the degenerate checks of stages 3 and 4 rest on that.

Mutations are deliberately wrong variants that verification must reject: ``inbound_availability_by_inbound`` (the
availability row compares inbound stops with the inbound duration), ``cross_independent`` (the outbound last and
inbound first periods taken as independent), ``inbound_first_at_end`` (the inbound first trip departs at ``end``)
and ``within_independent`` (consecutive trips of one leg taken as independent).
"""

from __future__ import annotations

import numpy as np

from . import inputs as I
from . import timing as T

NPER = len(I.PERIODS)
EVI = I.PERIODS.index("EV")
MUTATIONS = ("inbound_availability_by_inbound", "cross_independent", "inbound_first_at_end", "within_independent")


class TimingLaw:
    """The timing law of a shard: #28's alternatives with their probabilities and #29's law of each leg's stop
    durations."""

    def __init__(self, sh, d29, mutation=None):
        self.sh, self.d29 = sh, d29
        self.leg_mutation = mutation if mutation == "inbound_availability_by_inbound" else None
        p = sh.p28[sh.p28.P > 0]
        self._alts = {
            int(t): list(
                zip(
                    g.outbound_duration.astype(int).tolist(),
                    g.main_leg_duration.astype(int).tolist(),
                    g.inbound_duration.astype(int).tolist(),
                    g.P.astype(float).tolist(),
                )
            )
            for t, g in p.groupby("tour_id", sort=False)
        }
        self._mid = {
            (int(t), bool(ob)): g.sort_values("trip_num")["row"].to_numpy()
            for (t, ob), g in sh.side.groupby(["tour_id", "outbound"], sort=False)
        }
        self._cache = {}

    def alternatives(self, tour_id, start, end):
        return self._alts.get(tour_id, [(0, end - start, 0, 1.0)])

    def leg(self, tour_id, outbound, d_ob, D):
        key = (tour_id, outbound, d_ob, D)
        if key not in self._cache:
            rows = self._mid[(tour_id, outbound)]
            pats, W = T.leg_patterns(
                self.sh, self.d29, rows, D, d_ob, "outbound" if outbound else "inbound", self.leg_mutation
            )
            self._cache[key] = (np.asarray(pats, dtype=np.int64).reshape(len(pats), len(rows)), np.asarray(W))
        return self._cache[key]


class PointLaw:
    """What the run drew as a point mass: its leg durations and its stop durations."""

    def __init__(self, sh):
        self.sh = sh
        self._first = {}
        tid = sh.tour
        first = np.flatnonzero(np.r_[True, tid[1:] != tid[:-1]])
        self._block = dict(zip(tid[first].tolist(), zip(first.tolist(), np.r_[first[1:], len(tid)].tolist())))

    def alternatives(self, tour_id, start, end):
        b, e = self._block[tour_id]
        if (self.sh.trip_count[b:e] == 1).all():
            return [(0, end - start, 0, 1.0)]
        d = self.sh.durations.loc[tour_id]
        return [(int(d.outbound_duration), int(d.main_leg_duration), int(d.inbound_duration), 1.0)]

    def leg(self, tour_id, outbound, d_ob, D):
        b, e = self._block[tour_id]
        sel = np.arange(b, e)[self.sh.outbound[b:e] == outbound]
        dep = self.sh.depart[sel[np.argsort(self.sh.trip_num[sel])]]
        return np.diff(dep)[None, : len(dep) - 2], np.ones(1)


def law_for(sh, d29, mode):
    """The timing law of a level: stage1, what the run drew; stage2, #28 and #29 integrated."""
    if mode == "stage1":
        return PointLaw(sh)
    if mode == "stage2":
        return TimingLaw(sh, d29)
    raise ValueError(mode)


def leg_labels(first, last, n, S):
    """Period labels (patterns x trips) of a leg: first, middle trips at first + cumulative stops, last."""
    if n == 1:
        return I.period_index(np.array([[first]]))
    rows = 1 if S is None else S.shape[0]
    dep = np.empty((rows, n), dtype=np.int64)
    dep[:, 0] = first
    if n > 2:
        dep[:, 1 : n - 1] = first + np.cumsum(S, axis=1)
    dep[:, n - 1] = last
    return I.period_index(dep)


def tour_marginals(law, tour_id, start, end, n_o, n_i, mutation=None, all_pairs=False):
    """single[i] = P(period of trip i = k); pair[i] = P(period of trip i-1 = j, of trip i = k) (table order);
    with ``all_pairs`` also joint[i, i'] = P(period of i = k, of i' = k') for every i < i' (the variance)."""
    n = n_o + n_i
    single = np.zeros((n, NPER))
    pair = np.zeros((n, NPER, NPER))
    joint = np.zeros((n, n, NPER, NPER)) if all_pairs else None
    one = np.ones(1)
    for d_ob, _main, d_ib, p in law.alternatives(tour_id, start, end):
        So, Wo = law.leg(tour_id, True, d_ob, d_ob) if n_o > 2 else (None, one)
        Si, Wi = law.leg(tour_id, False, d_ob, d_ib) if n_i > 2 else (None, one)
        last_ob = start + d_ob if n_o > 1 else start
        first_ib = (end if mutation == "inbound_first_at_end" else end - d_ib) if n_i > 1 else end
        Lo = leg_labels(start, last_ob, n_o, So)
        Li = leg_labels(first_ib, end, n_i, Si)
        wo, wi = p * Wo, p * Wi
        for i in range(n_o):
            np.add.at(single[i], Lo[:, i], wo)
            if i:
                np.add.at(pair[i], (Lo[:, i - 1], Lo[:, i]), wo)
        for i in range(n_i):
            np.add.at(single[n_o + i], Li[:, i], wi)
            if i:
                np.add.at(pair[n_o + i], (Li[:, i - 1], Li[:, i]), wi)
        assert (Lo[:, -1] == Lo[0, -1]).all() and (Li[:, 0] == Li[0, 0]).all()
        pair[n_o][Lo[0, -1], Li[0, 0]] += p
        if all_pairs:
            for a in range(n_o):
                for b in range(a + 1, n_o):
                    np.add.at(joint[a, b], (Lo[:, a], Lo[:, b]), wo)
            for a in range(n_i):
                for b in range(a + 1, n_i):
                    np.add.at(joint[n_o + a, n_o + b], (Li[:, a], Li[:, b]), wi)
            mo = [np.bincount(Lo[:, a], weights=Wo, minlength=NPER) for a in range(n_o)]
            mi = [np.bincount(Li[:, b], weights=Wi, minlength=NPER) for b in range(n_i)]
            for a in range(n_o):
                for b in range(n_i):
                    joint[a, n_o + b] += p * np.outer(mo[a], mi[b])
    if mutation == "cross_independent":
        pair[n_o] = np.outer(single[n_o - 1], single[n_o])
    if mutation == "within_independent":
        for i in range(1, n):
            if i != n_o:
                pair[i] = np.outer(single[i - 1], single[i])
    return (single, pair, joint) if all_pairs else (single, pair)


def expansion(sh, law, rows=None, mutation=None):
    """Rows of the expansion (trip position, j or -1, k, weight), trips in table order, (j, k) row-major."""
    rows = np.arange(len(sh.tour)) if rows is None else np.asarray(rows, dtype=np.int64)
    tid = sh.tour[rows]
    first = np.flatnonzero(np.r_[True, tid[1:] != tid[:-1]])
    last = np.r_[first[1:], len(rows)]
    npark = sh.npark
    out_pos, out_j, out_k, out_w = [], [], [], []
    for b, e in zip(first.tolist(), last.tolist()):
        pos = rows[b:e]
        t = int(tid[b])
        assert np.array_equal(pos, np.arange(pos[0], pos[0] + len(pos))), f"tour {t}: trips not contiguous"
        ob = sh.outbound[pos]
        n_o = int(ob.sum())
        n_i = len(pos) - n_o
        expect_num = np.r_[np.arange(1, n_o + 1), np.arange(1, n_i + 1)]
        assert (
            n_o >= 1
            and n_i >= 1
            and ob[:n_o].all()
            and not ob[n_o:].any()
            and np.array_equal(sh.trip_num[pos], expect_num)
            and n_o <= 4
            and n_i <= 4
        ), f"tour {t}: trip order"
        start, end = int(sh.tours.at[t, "start"]), int(sh.tours.at[t, "end"])
        single, pair = tour_marginals(law, t, start, end, n_o, n_i, mutation)
        for i, r in enumerate(pos.tolist()):
            if i and sh.has_park[r - 1] and npark[r - 1] > 0:
                jj, kk = np.nonzero(pair[i] > 0)
                out_pos.append(np.full(len(jj), r))
                out_j.append(jj)
                out_k.append(kk)
                out_w.append(pair[i][jj, kk])
            else:
                kk = np.flatnonzero(single[i] > 0)
                out_pos.append(np.full(len(kk), r))
                out_j.append(np.full(len(kk), -1))
                out_k.append(kk)
                out_w.append(single[i][kk])
    cat = lambda xs, dt: np.concatenate(xs).astype(dt) if xs else np.zeros(0, dt)
    return cat(out_pos, np.int64), cat(out_j, np.int64), cat(out_k, np.int64), cat(out_w, np.float64)


def expected_tables(sh, law, leaf, rows=None, mutation=None, expansion_rows=None, prev=None):
    """{table: (o, d, v)} (zone positions, before the rate division) of the law's expansion rows (``cells.tables``).
    ``prev``: the predecessor's position per expansion row (default the previous row)."""
    from . import cells as C

    pos, jj, kk, w = expansion(sh, law, rows, mutation) if expansion_rows is None else expansion_rows
    pos = np.asarray(pos, dtype=np.int64)
    prev = pos - 1 if prev is None else np.asarray(prev, dtype=np.int64)
    return C.tables(sh, leaf, (pos, prev, jj, kk, w))
