"""Stage 6's diagonal copies of a world: phase b once, the other copies cut from it, and the copies in one shard.

A world's #24 configurations are the alternatives of stop frequency, each a count of stops on the outbound leg and on
the inbound leg (the alternatives' ``out`` and ``in``).  Configuration (s_o, s_i) is made from two of the world's
*diagonal copies* -- the world with every tour at the alternative (s, s) -- the outbound leg of copy s_o and the inbound
leg of copy s_i (``joint``).  So a world runs phase b (#24-#27) for the diagonal copies, not once per configuration.

Phase b runs once, at the largest copy the world's configurations need (``copies_weighted``); the others are cut from
it (``copy_from_top``).  Why that is exact (the nested check tests it): a leg's j-th stop has the same
trip id, purpose (#25), destination and #26 sample whatever the leg's count -- the same trips, the same random numbers
-- and only the trip back to the leg's end changes.  So copy s is the top copy with each leg cut after its s-th stop
and the leg's last trip moved up (``cut_trips``).  When #27 drew a stop of the top copy again (its cleanup drops a
stop still failed, or it redraws a leg whose stop failed at #26), the lower copies are not its cuts for that household:
the households with such a leg run each lower copy's own phase b (the same steps and random numbers, phase b again),
the other households are cut, and the two parts make one copy (``households_not_nested``, ``_union``).

The copies are made once for a whole world; the joint pass then runs on groups of its households (its memory grows
with them), each with its households' rows of the world's copies (``group_copies``): the rows the group's own copies
have, the choices the same, the last bits those of #26's batches over the world's trips (#26 pads a batch to its
widest sample).

``merged`` puts the copies in one shard -- copy s's tour t renumbered n t + s (n the number of copies), its trips'
canonical ids taken from the new tour ids -- so that the expected tables' inputs are made once for all the copies;
``source`` maps a renumbered trip back to its copy's own (#26's counterfactual samples draw from the copy's own trip's
stream: ``FrontBase.trip_source``).

What is assumed of the model, checked by ``Diagonal.of``: stop frequency's alternatives carry ``out`` and ``in``, and
every diagonal (s, s) up to the largest count is one of them.
"""

from __future__ import annotations

import dataclasses
import warnings

import numpy as np
import pandas as pd

from atgraph.engine.run import state as S
from atgraph.engine.run import steps as T
from atgraph.engine.steps import trip_destination as _m26

from . import stage5 as S5

STEP24 = "stop_frequency"


@dataclasses.dataclass(frozen=True)
class Diagonal:
    """Stop frequency's alternatives as stop counts: ``labels`` (the alternatives in the model's order), ``shape``
    (label -> (out, in)), ``copies`` (the diagonal alternatives by s = 0..top) and ``top``."""

    labels: tuple
    shape: dict
    copies: tuple

    @property
    def top(self):
        return len(self.copies) - 1

    @property
    def n(self):
        """The number of diagonal copies (the renumbering n t + s)."""
        return len(self.copies)

    @classmethod
    def of(cls, m24):
        """From stop frequency's model (its alternatives' ``out`` and ``in``); refused when a diagonal is missing."""
        alts = m24.alternatives
        if not {"out", "in"} <= set(alts.columns):
            raise NotImplementedError("stage6: stop frequency's alternatives have no out and in columns")
        out = alts["out"].to_numpy(np.int64)
        inb = alts["in"].to_numpy(np.int64)
        labels = tuple(str(x) for x in alts.index)
        shape = {lab: (int(o), int(i)) for lab, o, i in zip(labels, out, inb)}
        top = int(max(out.max(), inb.max())) if len(labels) else 0
        by_shape = {v: lab for lab, v in shape.items()}
        missing = [s for s in range(top + 1) if (s, s) not in by_shape]
        if missing:
            raise NotImplementedError(
                f"stage6: stop frequency has no alternative with {missing[0]} stops on each leg (the diagonal copies)"
            )
        return cls(labels, shape, tuple(by_shape[(s, s)] for s in range(top + 1)))


@dataclasses.dataclass
class Copy:
    s: int
    state: object  # after #27
    r26: object  # #26's result
    parent26: object  # the state #26 started from
    w24: pd.Series  # #24's weights (P of (s, s)) by tour id
    r24: object = None  # #24's result (every tour's probabilities of every alternative)


def p24_table(r24, m24):
    """#24's probabilities of every alternative for every tour (rows: tour ids; columns: the alternatives' names)."""
    labels = list(m24.alternatives.index)
    for _, spec in m24.segments:
        if list(spec.columns) != labels:
            raise ValueError("stage6: a segment of #24 orders its alternatives otherwise")
    return pd.DataFrame(np.asarray(r24.probabilities, dtype=np.float64), index=r24.choosers, columns=labels)


# ---------------------------------------------------------------- the copies in one shard


def _split(ids, M):
    """Canonical trip ids (tour id x 2M + offset, the offset 1..2M: the inbound leg's last trip is the next tour's
    multiple) -> (tour id, offset)."""
    ids = np.asarray(ids, dtype=np.int64)
    return (ids - 1) // (2 * M), (ids - 1) % (2 * M) + 1


def renumber_trips(ids, s, M, n):
    """Canonical trip ids of copy s: the tour id renumbered n t + s."""
    t, off = _split(ids, M)
    return (t * n + s) * (2 * M) + off


def source(M, n):
    """From a renumbered trip id to its copy's own."""

    def f(ids):
        t, off = _split(ids, M)
        return t // n * (2 * M) + off

    return f


def _tours(tours, s, n):
    out = tours.copy()
    out.index = pd.Index(out.index.to_numpy(np.int64) * n + s, name=tours.index.name)
    if "parent_tour_id" in out.columns:
        out["parent_tour_id"] = out["parent_tour_id"] * n + s  # a missing parent stays missing
    return out


def _trips(trips, s, M, n):
    out = trips.copy()
    out.index = pd.Index(renumber_trips(out.index, s, M, n), name=trips.index.name)
    out["tour_id"] = out["tour_id"].to_numpy(np.int64) * n + s
    return out


def _index(ix, s, M, n):
    return pd.Index(renumber_trips(ix, s, M, n), name=ix.name)


def _r26(r, s, M, n):
    batches = []
    for b in r.batches:
        sample = b.sample.copy()
        sample.index = _index(sample.index, s, M, n)
        choices = b.choices.copy()
        choices.index = _index(choices.index, s, M, n)
        logsums = None
        if b.logsums is not None:
            logsums = b.logsums.copy()
            logsums.index = _index(logsums.index, s, M, n)
        batches.append(
            dataclasses.replace(
                b,
                trips=_index(b.trips, s, M, n),
                sample=sample,
                kept=_index(b.kept, s, M, n),
                choices=choices,
                logsums=logsums,
            )
        )
    trips = r.trips.copy()
    trips.index = _index(trips.index, s, M, n)
    if "tour_id" in trips.columns:
        trips["tour_id"] = trips["tour_id"].to_numpy(np.int64) * n + s
    return dataclasses.replace(r, batches=batches, trips=trips)


def _state(states, M, n):
    """One state of the copies' renumbered tours and trips (``states``: (s, state) of each copy merged, any subset of
    the copies); every other table from the first copy (equal in all: checked)."""
    first = states[0][1]
    tables = dict(first.tables)
    for name in first.tables:
        if name in ("tours", "trips"):
            continue
        for _, other in states[1:]:
            if not S.content_equal(first.table(name), other.table(name)):
                raise ValueError(f"stage6: the copies' {name} differ")
    tables["tours"] = pd.concat([_tours(st.table("tours"), s, n) for s, st in states]).sort_index()
    if "trips" in first.tables:
        tables["trips"] = pd.concat([_trips(st.table("trips"), s, M, n) for s, st in states]).sort_index()
    return S.EngineState(tables, first.step, first.base_seed, first.history, dict(first.info))


def merged(cs, M, n):
    """(state after #27, #26's result, the state #26 started from, #24's weights by renumbered tour id) of the copies
    ``cs`` in one shard (each keeps its own s)."""
    st = _state([(c.s, c.state) for c in cs], M, n)
    parent = _state([(c.s, c.parent26) for c in cs], M, n)
    r = cs[0].r26
    rs = [_r26(c.r26, c.s, M, n) for c in cs]
    trips = pd.concat([x.trips for x in rs]).sort_index()
    r26 = dataclasses.replace(r, batches=[b for x in rs for b in x.batches], trips=trips)
    w = pd.concat([pd.Series(c.w24.to_numpy(np.float64), index=c.w24.index.to_numpy(np.int64) * n + c.s) for c in cs])
    return st, r26, parent, w.sort_index()


# ---------------------------------------------------------------- the lower copies cut from the top one


def _uncuttable(c, top):
    """The rows of copy ``top``'s trips that its lower copies cannot be cut from, as (trips, row mask) pairs: a leg
    without ``top`` + 1 trips -- in the state, the state #26 started from or #26's result --, a stop #26 failed, a stop
    #26 placed that is gone after #27, and a stop whose purpose or destination #27 changed.  #27's cleanup drops a
    stop still failed after its last round and renumbers the leg, and #27 redraws a leg whose stop failed at #26
    (every stop of it): such a leg of copy ``top`` is not the lower copies' cut -- their stops did not fail and kept
    #26's draws."""
    final, r = c.state.table("trips"), c.r26.trips
    out = [(t, t["trip_count"].to_numpy(np.int64) != top + 1) for t in (final, c.parent26.table("trips"), r)]
    if "failed" in r.columns:
        out.append((r, r["failed"].fillna(False).astype(bool).to_numpy()))
    out.append((r, ~r.index.isin(final.index)))
    common = final.index.intersection(r.index)
    for col in ("purpose", "destination"):
        if col in final.columns and col in r.columns:
            a = final.loc[common, col].astype(str).to_numpy()
            b = r.loc[common, col].astype(str).to_numpy()
            out.append((final, final.index.isin(common[a != b])))
    return out


def _key(t, mask=None):
    """Each row's leg of trips ``t`` (those of ``mask``) as one integer: tour id x 2 + outbound."""
    k = t["tour_id"].to_numpy(np.int64) * 2 + t["outbound"].to_numpy(bool)
    return k if mask is None else k[mask]


def _from_keys(keys):
    """The legs (tour id, outbound) of leg keys (``_key``)."""
    keys = np.asarray(keys, dtype=np.int64)
    return pd.MultiIndex.from_arrays([keys // 2, (keys % 2).astype(bool)], names=["tour_id", "outbound"])


def _legs(t, mask=None):
    """The legs (tour id, outbound) of trips ``t``'s rows (those of ``mask``), one per row."""
    return _from_keys(_key(t, mask))


def _differs(a, b):
    """Where two aligned columns differ, as their texts would (two missing values are alike)."""
    if a.dtype == b.dtype and a.dtype.kind in "iub":
        return a.to_numpy() != b.to_numpy()
    return a.astype(str).to_numpy() != b.astype(str).to_numpy()


def leg_stops(trips):
    """Each leg's stops, by (tour id, outbound): its trip count less the trip to the leg's end."""
    n = pd.Series(trips["trip_count"].to_numpy(np.int64) - 1).groupby(_key(trips)).max()
    return pd.Series(n.to_numpy(), index=_from_keys(n.index.to_numpy()))


def legs_changed_after_26(final, parent26, r26):
    """The legs (tour id, outbound), unique, whose stops are not #26's draws of the leg alone: ``_uncuttable``'s rows
    by leg, without its test of the top copy's count -- a leg whose trip count is not the same in the state #26
    started from (``parent26``), #26's result (``r26``) and the state after #27 (``final``), a stop #26 failed, a stop
    #26 placed that is gone after #27, and a stop whose purpose or destination #27 changed.  All three are trips
    tables."""
    counts = [
        pd.Series(t["trip_count"].to_numpy(np.int64)).groupby(_key(t)).agg(["min", "max"])
        for t in (final, parent26, r26)
    ]
    every = np.union1d(np.union1d(counts[0].index.to_numpy(), counts[1].index.to_numpy()), counts[2].index.to_numpy())
    lo = np.stack([c["min"].reindex(every).fillna(-1).to_numpy(np.int64) for c in counts])
    hi = np.stack([c["max"].reindex(every).fillna(-1).to_numpy(np.int64) for c in counts])
    parts = [every[(lo != lo[0]).any(axis=0) | (hi != hi[0]).any(axis=0) | (lo != hi).any(axis=0)]]
    if "failed" in r26.columns:
        parts.append(_key(r26, r26["failed"].fillna(False).astype(bool).to_numpy()))
    parts.append(_key(r26, ~r26.index.isin(final.index)))
    common = final.index.intersection(r26.index)
    for col in ("purpose", "destination"):
        if col in final.columns and col in r26.columns:
            moved = common[_differs(final.loc[common, col], r26.loc[common, col])]
            parts.append(_key(final, final.index.isin(moved)))
    return _from_keys(np.unique(np.concatenate(parts)))


def nested(c, top):
    """Whether every leg of copy ``top`` can be cut (``_uncuttable`` finds no row)."""
    return not any(mask.any() for _, mask in _uncuttable(c, top))


def households_not_nested(c, top):
    """The households with a row of copy ``top`` that cannot be cut (``_uncuttable``): only their legs need the lower
    copies' own phase b -- steps #24-#27 make a household's rows from the household alone."""
    ids = [t["household_id"].to_numpy(np.int64)[m] for t, m in _uncuttable(c, top) if m.any()]
    return np.unique(np.concatenate(ids)) if ids else np.zeros(0, dtype=np.int64)


def cut_trips(trips, s, top):
    """Copy ``top``'s trips with every leg cut to ``s`` stops: the stops 1..s kept, and the row of the leg's last trip
    (its end: destination, purpose and the columns a last trip has) at trip number s + 1, under the id of trip s + 1
    and starting where that trip starts; trip_count s + 1 on the leg.  Every leg of ``trips`` must have ``top`` + 1
    trips."""
    if s == top:
        return trips
    num = trips["trip_num"].to_numpy(np.int64)
    cnt = trips["trip_count"].to_numpy(np.int64)
    if not (cnt == top + 1).all():
        raise ValueError(f"stage6: a leg of copy {top} without {top} stops")
    end = trips[num == top + 1]
    start = trips[num == s + 1]
    if len(end) != len(start):
        raise ValueError("stage6: legs without their trip s + 1 or their last trip")
    end_key = pd.MultiIndex.from_arrays([end["tour_id"].to_numpy(np.int64), end["outbound"].to_numpy(bool)])
    start_key = pd.MultiIndex.from_arrays([start["tour_id"].to_numpy(np.int64), start["outbound"].to_numpy(bool)])
    at = end_key.get_indexer(start_key)
    if (at < 0).any():
        raise ValueError("stage6: a leg's trip s + 1 without the leg's last trip")
    last = end.iloc[at].copy()
    last.index = start.index
    last["trip_num"] = s + 1
    if "origin" in trips.columns:
        last["origin"] = start["origin"].to_numpy()
    kept = trips[num <= s].copy()
    out = pd.concat([kept, last])
    out = out.loc[trips.index[trips.index.isin(out.index)]]  # copy top's order: the last trip where trip s + 1 was
    out["trip_count"] = np.int64(s + 1) if out["trip_count"].dtype.kind in "iu" else s + 1
    out = out.astype({c: trips[c].dtype for c in trips.columns if out[c].dtype != trips[c].dtype}, copy=False)
    out = out[trips.columns]
    # columns #26 creates only when it has something to write (``trip_destination.run``): the logsums when a stop got
    # a destination, ``failed`` when one got none; a column whose every value went with the stops cut is one the copy's
    # own phase b never made
    for c in ("destination_logsum", "failed"):
        if c in out.columns and out[c].isna().all():
            out = out.drop(columns=c)
    return out


def cut_state(st, s, diagonal):
    """A state with its trips cut and its tours at s stops on each leg (``stop_frequency``, the only tour column #24
    writes that depends on the alternative; the other tables as they are)."""
    top = diagonal.top
    if s == top:
        return st
    tables = dict(st.tables)
    tours = st.table("tours")
    if "stop_frequency" in tours.columns:
        tours = tours.copy()
        if not (tours["stop_frequency"].astype(str) == diagonal.copies[top]).all():
            raise ValueError(f"stage6: a tour of copy {top} not at {diagonal.copies[top]}")
        col = tours["stop_frequency"]  # categorical over all of #24's alternatives: the same categories
        if isinstance(col.dtype, pd.CategoricalDtype):
            if diagonal.copies[s] not in col.cat.categories:
                raise ValueError(f"stage6: {diagonal.copies[s]} is not a category of #24's column")
            tours["stop_frequency"] = pd.Series(
                pd.Categorical(
                    [diagonal.copies[s]] * len(tours), categories=col.cat.categories, ordered=col.cat.ordered
                ),
                index=tours.index,
            )
        else:
            tours["stop_frequency"] = diagonal.copies[s]
        tables["tours"] = tours
    if "trips" in st.tables:
        tables["trips"] = cut_trips(st.table("trips"), s, top)
    return S.EngineState(tables, st.step, st.base_seed, st.history, dict(st.info))


def cut_r26(r, s, top):
    """#26's result of copy s: copy ``top``'s batches of trip numbers 1..s (a batch holds every tour's trips of one
    number and primary purpose: the same trips in both copies, the same random numbers, the same padding) and its trips
    cut."""
    if s == top:
        return r
    return dataclasses.replace(
        r, batches=[b for b in r.batches if int(b.trip_num) <= s], trips=cut_trips(r.trips, s, top)
    )


def copy_from_top(c, s, p24, diagonal):
    """Copy s from the top copy ``c``: the state, the state #26 started from and #26's result cut; #24's weights
    P(s, s) from ``p24`` (by tour id)."""
    st = cut_state(c.state, s, diagonal)
    tours = st.table("tours").index
    w24 = pd.Series(p24.reindex(tours)[diagonal.copies[s]].to_numpy(np.float64), index=tours)
    return Copy(s, st, cut_r26(c.r26, s, diagonal.top), cut_state(c.parent26, s, diagonal), w24, c.r24)


# ---------------------------------------------------------------- a world's copies


def needed_copies(p24, keep, diagonal):
    """The copies the configurations need: s_o and s_i of every configuration with P24 > 0 for a tour that weighs."""
    tours = keep.index[keep.to_numpy() > 0]
    P = p24.reindex(tours)[list(diagonal.labels)].to_numpy(np.float64)
    if np.isnan(P).any():
        raise ValueError("stage6: a tour that weighs without #24's probabilities")
    used = [lab for c, lab in enumerate(diagonal.labels) if (P[:, c] > 0).any()]
    return sorted({diagonal.shape[lab][0] for lab in used} | {diagonal.shape[lab][1] for lab in used})


def copies_weighted(ctx, st, phase_b, keep, m24, diagonal):
    """The diagonal copies a world needs, from one phase b: #24 at the top diagonal gives every tour's P24 (the
    probabilities do not depend on the alternative the world names) and so the copies the configurations need
    (``needed_copies``); phase b runs once, at the largest of them, with only the tours that weigh in the world after
    #24 (#24 reads the household's other tours, #25-#27 make a tour's trips from the tour alone:
    ``stage5.weighted_tours_only``); the others are cut from it, but for the households whose legs of the largest
    cannot be cut (``households_not_nested``: a stop #26 failed or #27 drew again), which run each lower copy's own
    phase b, the two parts joined (``_union``).  #26 keeps no sample-stage probabilities (trips x every zone): no table
    of Stage 6 reads them (the expectation reads the simulate stage's on the sample), and the shared rows
    (``engine.memo``) reach the samples only without them, as in Stage 5's tables.  Returns (copies by s, P24 by tour,
    needed)."""
    if not phase_b or phase_b[0] != STEP24:
        raise ValueError(f"stage6: phase b must start with {STEP24}")
    ctx.model(("trip_destination",), lambda: _m26.Model(ctx.configs_obj())).keep_probabilities = False

    def at24(state, label):
        ctx.world, ctx.weights, ctx.results = {24: label}, {}, {}
        cur, _ = T.run_step(ctx, state, STEP24)
        w24 = ctx.weights.pop(24)
        ctx.weights.pop(("positive", 24), None)
        return cur, w24, ctx.results.get("stop_frequency")

    cur, w24, r24 = at24(st, diagonal.copies[diagonal.top])
    p24 = p24_table(r24, m24)
    needed = needed_copies(p24, keep, diagonal)
    top = max(needed)
    if top != diagonal.top:
        cur, w24, r24 = at24(st, diagonal.copies[top])

    def phase(state, s, cur, w24, r24):
        parents = {STEP24: state}
        cur = S5.weighted_tours_only(cur, keep.reindex(cur.table("tours").index).fillna(0.0))
        for name in phase_b[1:]:
            parents[name] = cur
            cur, _ = T.run_step(ctx, cur, name)
        tours = cur.table("tours").index
        return Copy(s, cur, ctx.results["trip_destination"], parents["trip_destination"], w24.reindex(tours), r24)

    c_top = phase(st, top, cur, w24, r24)
    cut = dataclasses.replace(diagonal, copies=diagonal.copies[: top + 1])
    lower = [s for s in needed if s != top]
    bad = households_not_nested(c_top, top) if lower else np.zeros(0, dtype=np.int64)
    if not len(bad):
        out = [copy_from_top(c_top, s, p24, cut) for s in lower] + [c_top]
    else:  # the households whose legs cannot be cut run each lower copy's own phase b; the others are cut
        hh = np.unique(c_top.state.table("tours")["household_id"].to_numpy(np.int64))  # the households that weigh
        good = hh[~np.isin(hh, bad)]
        st_bad = S5.subset_state(st, bad)
        c_good = copy_of_households(c_top, good) if len(good) else None
        try:
            out = []
            for s in lower:
                own = phase(st_bad, s, *at24(st_bad, diagonal.copies[s]))
                out.append(_union(None if c_good is None else copy_from_top(c_good, s, p24, cut), own, c_top))
        except _PartsDiffer as e:  # never seen: the parts' tables could not be joined as one run's -- all their own
            warnings.warn(f"{e}; every lower copy runs its own phase b on all the world's households", stacklevel=2)
            out = [phase(st, s, *at24(st, diagonal.copies[s])) for s in lower]
        out.append(c_top)
    ctx.world, ctx.weights, ctx.results = None, None, None
    return sorted(out, key=lambda c: c.s), p24, needed


class _PartsDiffer(ValueError):
    """The two parts of a copy (``_union``) have tables that cannot be joined as one run's."""


def _union_state(sa, sb, like):
    """One state of two states of disjoint households (``sa`` may be None): their tours in the order of ``like``'s
    (every copy of a world holds its tours in one order, the order the configurations are registered in), their trips
    by id (``merged`` and ``joint.config_trips`` sort them anyway), every other table ``like``'s: phase b writes only
    tours and trips, so the households' other tables are the world's, as ``merged`` checks across the copies."""
    tables = dict(like.tables)
    for name in ("tours", "trips"):
        y = sb.table(name)
        if sa is None:
            both = y
        else:
            x = _without_empty_flags(sa.table(name), y)
            y = _without_empty_flags(y, sa.table(name))
            if list(x.columns) != list(y.columns) or not x.dtypes.equals(y.dtypes):
                other = [c for c in x.columns if c not in y.columns or x[c].dtype != y[c].dtype] + [
                    c for c in y.columns if c not in x.columns
                ]
                raise _PartsDiffer(
                    f"stage6: two parts of a copy whose {name} have other columns or types: "
                    + ", ".join(
                        f"{c} ({x[c].dtype if c in x else '-'} / {y[c].dtype if c in y else '-'})" for c in other[:6]
                    )
                )
            both = pd.concat([x, y])
        if name == "tours":
            order = like.table("tours").index
            if len(both) != len(order) or not both.index.isin(order).all():
                raise ValueError("stage6: the parts of a copy do not hold the top copy's tours")
            tables[name] = both.loc[order]
        else:
            tables[name] = both.sort_index()
    return S.EngineState(tables, like.step, like.base_seed, like.history, dict(like.info))


def _without_empty_flags(x, other):
    """``x`` without the boolean columns ``other`` lacks and in which no row is set: #26 adds ``failed`` and #27 drops
    it after its rounds, but keeps it when it has no trip to choose (copy 0: no stop), so a copy run by its own phase b
    can carry an empty ``failed`` that a copy cut from the top one does not."""
    drop = [c for c in x.columns if c not in other.columns and x[c].dtype == bool and not x[c].any()]
    return x.drop(columns=drop) if drop else x


def _union(a, b, top):
    """Copy s of a world from two parts: ``a`` cut from the top copy (None when no household that weighs can be cut),
    ``b`` run by its own phase b on the households whose legs cannot be cut (``households_not_nested``); ``top``: the
    top copy, whose tables give the order and the households' other tables."""
    st = _union_state(None if a is None else a.state, b.state, top.state)
    parent = _union_state(None if a is None else a.parent26, b.parent26, top.parent26)
    if a is None:
        r26, w24 = b.r26, b.w24
    else:
        trips = pd.concat([a.r26.trips, b.r26.trips]).sort_index()
        r26 = dataclasses.replace(a.r26, batches=list(a.r26.batches) + list(b.r26.batches), trips=trips)
        w24 = pd.concat([a.w24, b.w24])
    return Copy(b.s, st, r26, parent, w24.reindex(st.table("tours").index), top.r24)


# ---------------------------------------------------------------- a group's copies cut out of the world's


def _kept_rows(a, keep, n):
    """Rows ``keep`` of an array whose first axis runs over a batch's ``n`` kept trips."""
    if a is None:
        return None
    a = np.asarray(a)
    if a.ndim == 0 or a.shape[0] != n:
        raise ValueError(f"stage6: a #26 batch array of shape {a.shape} has not one row per kept trip ({n})")
    return a[keep]


def _batch_of(b, trips):
    """#26's batch ``b`` on the trips ``trips`` only: every array, frame and index of the batch at those trips' rows,
    in the batch's order.  The values are the batch's own: computed among all its trips, so the padded width of its
    simulate stage stays the batch's (Stage 6's law reads no counterfactual sample, which would read the width:
    ``base.stage4_inputs(..., first_stops=False)``)."""
    keep = np.asarray(b.kept.isin(trips))
    n = len(b.kept)
    draws = b.draws
    if draws is not None:
        draws = np.asarray(draws)
        if draws.ndim != 2 or draws.shape[1] != n:
            raise ValueError(f"stage6: #26's draws of shape {draws.shape} have not one column per kept trip ({n})")
        draws = draws[:, keep]
    return dataclasses.replace(
        b,
        trips=b.trips[b.trips.isin(trips)],
        sample=b.sample[b.sample.index.isin(trips)],
        probabilities=_kept_rows(b.probabilities, keep, n),
        rands=_kept_rows(b.rands, keep, n),
        draws=draws,
        kept=b.kept[keep],
        simulate={k: _kept_rows(v, keep, n) for k, v in b.simulate.items()},
        choices=b.choices[b.choices.index.isin(trips)],
        logsums=None if b.logsums is None else b.logsums[b.logsums.index.isin(trips)],
    )


def _of_households(st, households, others):
    """``st`` on these households: ``stage5.subset_state``, or its tours and trips cut and ``others`` (the households'
    other tables, cut once for several states) for the rest."""
    if others is None:
        return S5.subset_state(st, households)
    tables = dict(others)
    for name in ("tours", "trips"):
        if name in st.tables:
            df = st.table(name)
            tables[name] = df[df["household_id"].isin(households)]
    return S.EngineState(tables, st.step, st.base_seed, st.history, dict(st.info))


def copy_of_households(c, households, others=None):
    """Copy ``c`` on these households only: its state, the state #26 started from, #26's result (the batches that
    hold one of their trips, at those trips) and #24's weights.  Steps #24-#27 make a household's rows from the
    household alone, so these are the rows a copy of these households alone has, but for the last bits #26's padding
    puts in (its simulate stage pads a batch to the widest sample of the trips it holds).  ``others``: the
    households' tables but tours and trips, cut once for all of a group's copies (``group_copies``)."""
    st = _of_households(c.state, households, others)
    parent = _of_households(c.parent26, households, others)
    trips = parent.table("trips").index
    tours = parent.table("tours").index
    rt = c.r26.trips
    batches = [_batch_of(b, trips) for b in c.r26.batches if b.trips.isin(trips).any()]
    r26 = dataclasses.replace(c.r26, batches=batches, trips=rt[rt["tour_id"].isin(tours)])
    w24 = c.w24[c.w24.index.isin(st.table("tours").index)]
    return Copy(c.s, st, r26, parent, w24, c.r24)


def group_copies(cs, p24, keep, diagonal, households):
    """The copies one group of a world's households needs (``needed_copies`` of the group's tours), cut out of the
    world's (``copies_weighted`` on the whole world): what ``copies_weighted`` on the group alone returns, but for
    #26's padding.  ``keep``: the world's weights of the group's tours."""
    needed = needed_copies(p24, keep, diagonal)
    by_s = {c.s: c for c in cs}
    missing = [s for s in needed if s not in by_s]
    if missing:
        raise AssertionError(f"stage6: the group needs copies {missing} that the world's copies do not have")
    # a world's copies hold one object for each table but tours and trips (phase b writes no other): cut once, the
    # group's copies hold one object each too, and ``merged`` finds them the same without comparing their contents
    ref = cs[0].state.tables
    one = all(
        c2.tables.get(name) is table
        for name, table in ref.items()
        if name not in ("tours", "trips")
        for c in cs
        for c2 in (c.state, c.parent26)
    )
    others = None
    if one:
        cut = S5.subset_state(cs[0].state, households)
        others = {name: table for name, table in cut.tables.items() if name not in ("tours", "trips")}
    return [copy_of_households(by_s[s], households, others) for s in needed]
