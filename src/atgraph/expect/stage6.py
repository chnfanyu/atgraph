"""Stage 6: Stage 5, and the expectation over #24 (stop frequency), by a third index of the worlds.

A world (k, j, f): Stage 5's world (k, j) (``stage5``), and every tour at the f-th of its #24 alternatives that have
a probability above zero (``stop_frequency.run``'s ``world``, the rule of ``tour_mode_choice.kth_positive``), weighed
by that probability; a tour with fewer than f such alternatives keeps its drawn one and weighs 0.  #25-#27 run on
those choices with the run's own random numbers, and the tables of that state (stage 3's law, below) are added with each
tour weighted by its Stage 5 weight in (k, j) times its #24 weight in f.  Over all the worlds, every tour's tables are
weighted by the probabilities of its modes and of its stop frequencies, each once: the expectation over #19, #23 and
#24 given every other random number of the run, with stage 3's expectation inside each world.

All the tours of a pass take their f-th alternatives together, each weighed by its own probability: #24 decides a
household's tours at once from rows that hold no tour's stop frequency (the probabilities of one tour do not depend
on another's choice), and #25-#27 and stage4's tables make a tour's trips from the tour alone
(``stage5.weighted_tours_only``), so a tour's tables in a pass are those it has whatever the other tours take.

The tables of a tour in a world are stage 3's (Stage 6's law): every leg's last stop integrated
over its #26 sample, the stops before it as #26 drew them (``LAW``; stage4's tables with no leg integrated at its
first stop, ``base.stage4_inputs(..., first_stops=False)``).

Two arrangements of the same sums:

* the checks run (``checks``): each world's phase b and tables once per f (``f_tables``), f = 1, 2, ... until no tour
  that weighs has f alternatives with P > 0;
* the fast run (``fast``): each world's #24 configurations at once (``joint``): phase b for the world's diagonal
  copies only -- once, the lower copies cut from the top one (``copies``) -- and every configuration of a tour in one
  expansion, weighed by P24.  The same sums in another grouping: equal to the passes on the same
  worlds within the float tolerance (``TOL``; ``atgraph verify`` compares the two).

The fast run's drawn pass covers the worlds of the drawn modes; the subtour forms carry over (a subtour's #24 reads
its own row and mode, the same in every world of a form; the forms check covers it).  Files beside Stage 5's:

    expect/shards/<shard>/worlds/w_<k>_<j>_<f>.npz   a pass's weighted tables (the fast run: f = 0, every f at once)
    expect/shards/<shard>/tables_drawn_<f>.npz       the drawn pass's tables (the fast run: f = 0)
    expect/shards/<shard>/tables_stage6.npz, SHARD.json
    expect/region/tables_stage6.npz

The shard's tables are the sum of its passes' tables in the order (k, j, f), then the drawn pass's in the order f.

The fast run's pool takes a shard as one task where the run has enough shards for its workers (``shard_task``, as
Stage 5's): the shard's classes, drawn pass and worlds in one process, which shares the rows it computes
(``engine.memo``: #26's samples of a trip come back in the shard's other worlds with the inputs they had).

The method assumes Stage 5's (no step after #19 reads another tour's mode) and the same of #24's choice: no step
after #24 reads another tour's stop frequency.  The first shard of a fast run checks both (``support``, as
``stage5``'s): its worlds once more as the checks run makes them, every tour at its k-th mode and f-th #24
alternative at once, on the households of the tours that take their drawn modes there, with the rows check, the nested
check and the totals check below (the point tables alone); a model that fails stops the run with the reason
(``support_check``).  The shard's tables stay the fast run's.

The totals check (the checks run, and the fast run's ``drawn_checks``): the passes with point weights (1 for a tour at
its drawn modes and its drawn stop frequency, the only pass where it is both) add up to the run's own stage 3 tables,
every cell within ``TOL`` (a shard beyond it stops the run).  The checks run also has the rows check (such a tour has
the run's trips, row for row) and the nested check (in every pass, a tour at its drawn modes has the run's destination
and purpose on each stop its legs share with the run's: the same trip ids, so the same random numbers -- a leg's j-th
stop does not depend on how many stops the leg has).  The nested check leaves out a leg where #26 failed a stop or #27
changed the leg on the side with more stops, as the copies do (``copies.households_not_nested``: such a household runs
each copy's own phase b); where that side did not, the side with fewer stops must not have either
(``nested_verdict``).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from atgraph.engine import memo as _memo
from atgraph.engine import speed
from atgraph.engine.run import region as _region
from atgraph.engine.run import state as S
from atgraph.engine.run import steps as T
from atgraph.engine.run.workers import Workers
from atgraph.engine.steps import stop_frequency as _m24
from atgraph.engine.steps import trip_destination as _m26

from . import base as B
from . import copies as CP
from . import front as F
from . import joint as J
from . import replay as RUN
from . import stage5 as S5

LEVEL = "stage6"
FORMAT = "atgraph-expect-stage6-v1"
STEP24 = "stop_frequency"
LAW = "stage3"  # each world's tables: stage 3's law
TOL = 1e-9  # the float tolerance: |point - reference| <= TOL x max(1, |reference|) (the totals check)


def f_tables(ctx, plan, shard, st, phase_b, weights, f, extra=None, times=None, only_weighted=False, point_only=False):
    """Pass f of a world: phase b from ``st`` (a state after #23) with #24 in world f (``ctx.world[24]``), then
    stage4's tables at Stage 6's law (no leg integrated at its first stop) with ``weights`` (the world's, by tour id:
    every tour of ``st``) times each tour's #24 weight.  ``extra``: (the totals check's point weights of the world, the
    run's stop frequency by tour id): those tables too, with the point weight of a tour that takes its drawn stop
    frequency and weighs in f, 0 for the others.  ``times``: a dict that gets the seconds of phase b ("b") and of the
    tables ("tables").  ``only_weighted``: #25-#27 and the tables on the tours that weigh in f only (with ``extra``,
    only when every tour with a point weight weighs in f: checked).  ``point_only`` (the support check's passes, with
    ``extra``): phase b on every tour of ``st``, then the tables with the pass's point weights alone, of the tours
    that have one (no tables with ``weights``: "tables" is None, and "shard" when no tour has a point weight in f).
    Returns None when no tour weighs in f (none has f alternatives with P > 0 among the tours that weigh in the world:
    none has more), else a dict: tables, extra_tables (or None), state (after #27), shard (stage2's), weight (the
    pass's, by tour id), w24, point24 (the pass's point weights, or None), legs (with ``extra``, the nested check's:
    "stops", #24's stops by leg, and "changed", the legs #26 failed or #27 changed; else None)."""
    if point_only and (extra is None or only_weighted):
        raise ValueError("stage6: the point tables alone need the point weights, and phase b on every tour")
    if not phase_b or phase_b[0] != STEP24:
        raise ValueError(f"stage6: phase b must start with {STEP24}, not {list(phase_b[:1])}")
    t0 = time.perf_counter()
    world = dict(ctx.world or {})
    world[24] = int(f)
    ctx.world = world
    if ctx.weights is None:
        ctx.weights = {}
    ctx.results = {}
    ctx.model(("trip_destination",), lambda: _m26.Model(ctx.configs_obj())).keep_probabilities = True
    parents = {}
    weight = w24 = point24 = None
    for name in phase_b:
        parents[name] = st
        st, _ = T.run_step(ctx, st, name)
        if name == STEP24:
            tours = st.table("tours")
            w24 = ctx.weights.pop(24).reindex(tours.index)
            ctx.weights.pop(("positive", 24), None)
            given = weights.reindex(tours.index)
            if w24.isna().any() or given.isna().any():
                raise ValueError("stage6: a tour without its world weight or its #24 weight")
            weight = pd.Series(given.to_numpy(np.float64) * w24.to_numpy(np.float64), index=tours.index)
            if not (weight.to_numpy() > 0).any():
                ctx.results = None
                return None
            if extra is not None:
                point, run_sf = extra
                same = (
                    tours["stop_frequency"].astype(str).to_numpy() == run_sf.reindex(tours.index).astype(str).to_numpy()
                )
                point24 = pd.Series(
                    np.where(same & (w24.to_numpy() > 0), point.reindex(tours.index).to_numpy(np.float64), 0.0),
                    index=tours.index,
                )
                if only_weighted and ((point24.to_numpy() > 0) & ~(weight.to_numpy() > 0)).any():
                    raise ValueError("stage6: only_weighted with a point weight on a tour that does not weigh in f")
            if only_weighted:
                # #25-#27 make a tour's trips from the tour alone: only the tours that weigh in f go on
                st = S5.weighted_tours_only(st, weight)
    t1 = time.perf_counter()
    legs = None
    if extra is not None:  # the nested check's legs: #24's stops, and those #26 failed or #27 changed
        p26 = parents["trip_destination"].table("trips")
        legs = dict(
            stops=CP.leg_stops(p26),
            changed=CP.legs_changed_after_26(st.table("trips"), p26, ctx.results["trip_destination"].trips),
        )
    if point_only and not (point24.to_numpy() > 0).any():
        ctx.results = None
        if times is not None:
            times["b"], times["tables"] = round(t1 - t0, 2), 0.0
        return dict(
            tables=None, extra_tables={}, state=st, shard=None, weight=weight, w24=w24, point24=point24, legs=legs
        )
    cut = point24 if point_only else weight if only_weighted else None
    base = F.FrontBase(
        plan,
        S5.weighted_tours_only(st, cut) if cut is not None else st,
        shard,
        results={"trip_destination": ctx.results["trip_destination"]},
        parents={"trip_destination": parents["trip_destination"]},
        cache=ctx.cache,
    )
    ctx.results = None
    sh, law = F.stage2(base)
    leaf = B.leaf_for(base)
    tabs = None
    if not point_only:
        tabs, _, _ = F.level_tables(base, sh, law, leaf, "stage4", tour_weights=weight, first_stops=False)
    extra_tabs = None
    if extra is not None:
        extra_tabs, _, _ = F.level_tables(base, sh, law, leaf, "stage4", tour_weights=point24, first_stops=False)
    if times is not None:
        times["b"], times["tables"] = round(t1 - t0, 2), round(time.perf_counter() - t1, 2)
    return dict(
        tables=tabs, extra_tables=extra_tabs, state=st, shard=sh, weight=weight, w24=w24, point24=point24, legs=legs
    )


def nested_legs(world_trips, run_trips, tour_ids):
    """The nested check on these tours, by leg: the trips that end at a stop both in the pass and in the run
    (``trip_num`` below the leg's ``trip_count`` in both) and have the same id (the same tour, leg and stop number),
    their destinations and purposes compared.  A frame by (tour id, outbound), one row per leg with such a stop:
    ``shared`` (stops compared), ``differ`` (those that differ), ``run_stops`` (the run's stops on the leg, after
    #27)."""
    a = world_trips[world_trips["tour_id"].isin(tour_ids)]
    run = run_trips[run_trips["tour_id"].isin(tour_ids)]
    a = a[a["trip_num"].to_numpy() < a["trip_count"].to_numpy()]
    b = run[run["trip_num"].to_numpy() < run["trip_count"].to_numpy()]
    common = a.index.intersection(b.index)
    b = b.loc[common]
    differ = np.zeros(len(common), dtype=bool)
    for c in ("destination", "purpose"):
        if c in a.columns and c in b.columns:
            differ |= CP._differs(a.loc[common, c], b[c])
    by = pd.DataFrame({"shared": np.ones(len(common), np.int64), "differ": differ.astype(np.int64)})
    by = by.groupby(CP._key(b)).sum()
    legs = pd.DataFrame(
        {"shared": by["shared"].to_numpy(), "differ": by["differ"].to_numpy()}, index=CP._from_keys(by.index)
    )
    legs["run_stops"] = CP.leg_stops(run).reindex(legs.index).to_numpy()
    return legs


def nested_rows(world_trips, run_trips, tour_ids):
    """The nested check on these tours, every leg counted (``nested_legs``): (stops compared, stops that differ)."""
    legs = nested_legs(world_trips, run_trips, tour_ids)
    return int(legs["shared"].sum()), int(legs["differ"].sum())


def nested_verdict(legs, run_side=None):
    """The nested check of a pass once every pass of its world is in (``world_task``).  ``legs``: ``nested_legs``'s
    frame with the pass's ``stops`` (#24's count, before #27) and ``changed`` (#26 failed a stop of the leg or #27
    changed it: ``copies.legs_changed_after_26``) on each leg; ``run_side``: the same two by leg for the run's legs,
    read in the passes where a tour takes its drawn stop frequency (the rows check makes those the run's), or None
    when they are not all in the task (then the run's count is its count after #27 and its legs are taken as
    unchanged).

    The method cuts a world's lower copies from its top copy except in the households where #26 failed or #27 changed
    a leg of the top copy (``copies.households_not_nested``: those run each copy's own phase b), so a leg is left out
    (excused) where the side with more stops changed.  Where that side did not, the side with fewer stops must not
    have changed either (``lower_only``: a stop failed with fewer stops before it and the same random numbers), and
    with equal counts both sides changed or neither.  Returns the record's fields: ``nested_stops`` and
    ``nested_stops_differ`` on the legs not left out, ``nested_excused_legs``, ``nested_excused_stops``,
    ``nested_excused_differ`` and ``nested_lower_only`` (legs)."""
    n_pass = legs["stops"].to_numpy(np.int64)
    c_pass = legs["changed"].to_numpy(bool)
    known = np.zeros(len(legs), dtype=bool)
    if run_side is not None and len(run_side):
        known = legs.index.isin(run_side.index)
    side = run_side.reindex(legs.index) if run_side is not None else None
    n_run = np.where(known, side["stops"].to_numpy() if side is not None else 0, legs["run_stops"].to_numpy())
    n_run = n_run.astype(np.int64)
    c_run = known & (side["changed"].fillna(False).to_numpy(bool) if side is not None else False)
    more_pass, more_run, equal = n_pass > n_run, n_run > n_pass, n_pass == n_run
    excused = (more_pass & c_pass) | (more_run & c_run)
    lower_only = known & ((more_pass & ~c_pass & c_run) | (more_run & ~c_run & c_pass) | (equal & (c_pass != c_run)))
    shared, differ = legs["shared"].to_numpy(np.int64), legs["differ"].to_numpy(np.int64)
    return dict(
        nested_stops=int(shared[~excused].sum()),
        nested_stops_differ=int(differ[~excused].sum()),
        nested_excused_legs=int(excused.sum()),
        nested_excused_stops=int(shared[excused].sum()),
        nested_excused_differ=int(differ[excused].sum()),
        nested_lower_only=int(lower_only.sum()),
    )


NESTED_FIELDS = (
    "nested_stops",
    "nested_stops_differ",
    "nested_excused_legs",
    "nested_excused_stops",
    "nested_excused_differ",
    "nested_lower_only",
)


def _pass_record(k, j, f, r, times, households):
    tabs = r["tables"] if r["tables"] is not None else r["extra_tables"]  # a support pass: its point tables
    return dict(
        k=k,
        j=j,
        f=f,
        written=True,
        **times,
        tours_weighted=int((r["weight"] > 0).sum()),
        weight=float(r["weight"].sum()),
        households=int(households),
        trips=int(len(r["shard"].tour)) if r["shard"] is not None else 0,
        total=float(sum(float(np.asarray(v[2]).sum()) for v in tabs.values())),
    )


def _joint_record(k, j, tabs, info, weight_sum, tours_weighted, households, seconds, t23):
    return dict(
        k=k,
        j=j,
        f=0,
        written=True,
        joint=info,
        tours_weighted=int(tours_weighted),
        weight=float(weight_sum),
        households=int(households),
        trips=int(info.get("merged_trips", 0)),
        total=float(sum(float(np.asarray(v[2]).sum()) for v in tabs.values())),
        seconds=seconds,
        t23=t23,
    )


def _every_f(ctx, fs):
    """The fast run's joint pass takes every #24 alternative at once: ``fs`` must be their number (no fmax, no f
    groups)."""
    m24 = ctx.model(("stop_frequency",), lambda: _m24.Model(ctx.configs_obj()))
    if not isinstance(fs, (int, np.integer)) or int(fs) != len(m24.alternatives):
        raise ValueError("stage6: the fast run's worlds take every #24 alternative at once (no fmax, fsplit 1)")


def drawn_pass_task(args):
    """The fast run's drawn worlds of one shard: the run's state after #23 with every tour weighted by the probability
    of its drawn modes (a subtour: times its parent's; the run's own weights, ``stage5.KeepPre19``), then one joint pass
    (``joint.joint_pass_chunked``: every #24 configuration at once, f = 0): every tour's contribution in the worlds of
    its drawn modes.  ``checks``: the totals check's point tables too (a tour weighs 1 at its drawn stop frequency)."""
    shard, out, counts, phase_b, fs = args[:5]
    checks = bool(args[5]) if len(args) > 5 else False
    ctx, plan = _region._W["ctx"], _region._W["plan"]
    _every_f(ctx, fs)
    t0 = time.perf_counter()
    ctx.population_counts = ctx.model(("population_counts", counts), lambda: _m24.load_population_counts(counts))
    ctx.order, ctx.results, ctx.world, ctx.weights = None, None, None, None
    w19, _, w23 = S5.run_weights(out, shard)
    st = S.EngineState.load(Path(out) / "shards" / shard / "a")
    weight = S5.world_weights(st.table("tours"), w19, w23, 1)
    point = None
    if checks:
        run_b = S.EngineState.load(Path(out) / "shards" / shard / "b")
        point = (
            pd.Series(np.where(weight.to_numpy() > 0, 1.0, 0.0), index=weight.index),
            run_b.table("tours")["stop_frequency"],
        )
    t1 = time.perf_counter()
    ctx.world, ctx.weights, ctx.results = {}, {}, None
    tabs, ptabs, info, wsum = J.joint_pass_chunked(ctx, plan, shard, st, phase_b, weight, point=point)
    RUN.save_tables(S5.shard_dir(out, shard) / "tables_drawn_0.npz", tabs)
    record = _joint_record(
        0,
        0,
        tabs,
        info,
        wsum,
        int((weight > 0).sum()),
        len(st.table("households")),
        round(time.perf_counter() - t1, 1),
        0.0,
    )
    if checks:
        RUN.save_tables(S5.shard_dir(out, shard) / "p_drawn_0.npz", ptabs)
        record["r2_point_tours"] = int((point[0] > 0).sum())
    ctx.world, ctx.weights = None, None
    return dict(
        kind="drawn",
        shard=shard,
        fs=[0],
        seconds=round(time.perf_counter() - t0, 1),
        weight=float(weight.sum()),
        households=int(len(st.table("households"))),
        passes=[record],
    )


def _joint_world_task(args):
    """``world_task`` in the fast run: one joint pass per world (k, j), every f at once (``joint``)."""
    shard, k, out, counts, before23, phase_b, jmax, checks, fast, fs = args[:10]
    variant = args[10] if len(args) > 10 else ""
    if checks or not fast:
        raise ValueError("stage6: the joint pass is the fast run's (R4 and the nested check are the checks run's)")
    ctx, plan = _region._W["ctx"], _region._W["plan"]
    _every_f(ctx, fs)
    t0 = time.perf_counter()
    d = S5.shard_dir(out, shard) / ("worlds" if not variant else f"worlds_{variant}")
    d.mkdir(parents=True, exist_ok=True)
    ctx.population_counts = ctx.model(("population_counts", counts), lambda: _m24.load_population_counts(counts))
    ctx.order, ctx.results = None, None
    st = S.EngineState.load(S5.shard_dir(out, shard) / "pre19")
    task = dict(kind="world", shard=shard, k=k, households=int(len(st.table("households"))))
    if variant:
        task["variant"] = variant
    _, positive19, _ = S5.run_weights(out, shard)
    tours = st.table("tours")
    hk = np.unique(tours.loc[positive19.reindex(tours.index).to_numpy() >= k, "household_id"].to_numpy(np.int64))
    task["households"] = int(len(hk))
    if not len(hk):
        return dict(task, worlds=[], seconds=round(time.perf_counter() - t0, 1), before23=0.0)
    st = S5.subset_state(st, hk)
    ctx.world, ctx.weights = {19: k}, {}
    for name in before23:
        st, _ = T.run_step(ctx, st, name)
    task["before23"] = round(time.perf_counter() - t0, 2)
    w19 = ctx.weights[19]
    records = []
    run_tours = S.EngineState.load(Path(out) / "shards" / shard / "a").table("tours")
    run_modes = run_tours["tour_mode"]
    classes = S5.subtour_classes(out, shard) if variant != "noforms" else None
    if not (w19 > 0).any():
        ctx.world, ctx.weights = None, None
        return dict(task, worlds=records, seconds=round(time.perf_counter() - t0, 1))
    after22 = st
    j = 0
    while True:
        j += 1
        t1 = time.perf_counter()
        ctx.world, ctx.results = {19: k, 23: j}, None
        if ctx.weights is None:
            ctx.weights = {19: w19}
        st, _ = T.run_step(ctx, after22, S5.STEP23)
        st = S5.aligned(st, run_tours)
        t23 = round(time.perf_counter() - t1, 2)
        w23 = ctx.weights.get(23, pd.Series(dtype=np.float64))
        if (j > 1 and not (w23 > 0).any()) or (jmax and j > jmax):
            break
        tours = st.table("tours")
        weight = S5.world_weights(tours, w19, w23, j)
        if j > 1 and not (weight > 0).any():
            break
        weight[S5.drawn_flags(tours, run_modes, w23).to_numpy(bool)] = 0.0
        if classes is not None:
            S5.class_weights(weight, tours, w23, k, classes, run_modes)
        households = np.unique(tours.loc[weight.to_numpy() > 0, "household_id"].to_numpy(np.int64))
        if not len(households):
            records.append(
                dict(
                    k=k,
                    j=j,
                    f=0,
                    tours_weighted=0,
                    weight=0.0,
                    households=0,
                    trips=0,
                    total=0.0,
                    seconds=round(time.perf_counter() - t1, 1),
                    t23=t23,
                )
            )
            if not len(w23):
                break
            continue
        st = S5.subset_state(st, households)
        weight = weight.reindex(st.table("tours").index)
        tabs, _, info, wsum = J.joint_pass_chunked(ctx, plan, shard, st, phase_b, weight)
        RUN.save_tables(d / f"w_{k}_{j}_0.npz", tabs)
        records.append(
            _joint_record(
                k,
                j,
                tabs,
                info,
                wsum,
                int((weight > 0).sum()),
                len(households),
                round(time.perf_counter() - t1, 1),
                t23,
            )
        )
        del tabs
        if not len(w23):
            break
    ctx.world, ctx.weights = None, None
    return dict(task, worlds=records, seconds=round(time.perf_counter() - t0, 1))


def world_task(args):
    """Worlds (k, 1, f), (k, 2, f), ... of one shard, every f in each: their tables saved, and a record per pass.
    As ``stage5.world_task`` (``fast``: the households with a tour that has k modes with P > 0 at #19; the tours that
    take their drawn modes left to the drawn pass; #24-#27 on the households of the other weighted tours, #25-#27 and
    stage4's tables on the tours that weigh in f; the worlds end at the first j > 1 where no tour weighs), with phase b
    and the tables once per f.  The fast run: one joint pass per world (``_joint_world_task``).  The support check's
    passes (variant "support", checked passes): #19-#23 on every household, then every f on the households of the tours
    at their drawn modes -- #24-#27 on these households, the tables of the tours that also take their drawn stop
    frequency in f with weight 1 (the totals check's; no weighted tables) -- until no such tour has an f-th
    alternative."""
    if args[8] and not args[7]:  # fast, no checks
        return _joint_world_task(args)
    shard, k, out, counts, before23, phase_b, jmax, checks, fast, fs = args[:10]
    variant = args[10] if len(args) > 10 else ""  # "noforms": the forms check, every subtour in every world
    support = variant == "support"  # the support check's passes: the households of the tours at their drawn modes
    if support and (fast or not checks):
        raise ValueError("stage6: the support check's passes are checked passes, not the fast run's")
    ctx, plan = _region._W["ctx"], _region._W["plan"]
    t0 = time.perf_counter()
    d = S5.shard_dir(out, shard) / ("worlds" if not variant else f"worlds_{variant}")
    d.mkdir(parents=True, exist_ok=True)
    ctx.population_counts = ctx.model(("population_counts", counts), lambda: _m24.load_population_counts(counts))
    ctx.order, ctx.results = None, None
    st = S.EngineState.load(S5.shard_dir(out, shard) / "pre19")
    task = dict(kind="world", shard=shard, k=k, households=int(len(st.table("households"))))
    if variant:
        task["variant"] = variant
    if fast:
        _, positive19, _ = S5.run_weights(out, shard)
        tours = st.table("tours")
        hk = np.unique(tours.loc[positive19.reindex(tours.index).to_numpy() >= k, "household_id"].to_numpy(np.int64))
        task["households"] = int(len(hk))
        if not len(hk):
            return dict(task, worlds=[], seconds=round(time.perf_counter() - t0, 1), before23=0.0)
        st = S5.subset_state(st, hk)
    ctx.world, ctx.weights = {19: k}, {}
    for name in before23:
        st, _ = T.run_step(ctx, st, name)
    task["before23"] = round(time.perf_counter() - t0, 2)
    w19 = ctx.weights[19]
    records = []
    if checks or fast:
        run_tours = S.EngineState.load(Path(out) / "shards" / shard / "a").table("tours")
        run_modes = run_tours["tour_mode"]
    classes = S5.subtour_classes(out, shard) if fast and variant != "noforms" else None
    if checks:
        run_b = S.EngineState.load(Path(out) / "shards" / shard / "b")
        run_trips = run_b.table("trips")
        run_sf = run_b.table("tours")["stop_frequency"]
    if not (w19 > 0).any():
        ctx.world, ctx.weights = None, None
        return dict(task, worlds=records, seconds=round(time.perf_counter() - t0, 1))
    after22 = st
    j = 0
    while True:
        j += 1
        t1 = time.perf_counter()
        ctx.world, ctx.results = {19: k, 23: j}, None
        st, _ = T.run_step(ctx, after22, S5.STEP23)
        if fast:
            st = S5.aligned(st, run_tours)
        t23 = round(time.perf_counter() - t1, 2)
        w23 = ctx.weights.get(23, pd.Series(dtype=np.float64))
        if (j > 1 and not (w23 > 0).any()) or (jmax and j > jmax):
            break
        tours = st.table("tours")
        weight = S5.world_weights(tours, w19, w23, j)
        if fast and j > 1 and not (weight > 0).any():
            break  # no subtour has a j-th mode under a parent that weighs: none has a later one either
        point = S5.point_weights(tours, run_modes, weight, w23) if checks else None
        households = None
        if fast:
            weight[S5.drawn_flags(tours, run_modes, w23).to_numpy(bool)] = 0.0
            if classes is not None:
                S5.class_weights(weight, tours, w23, k, classes, run_modes)
        if fast or support:
            # the support check reads the tours at their drawn modes (the rows, nested and totals checks), each in
            # one world: the world's passes go on with their households, whose other tours sit at
            # their own k-th modes and f-th stop frequencies
            on = point if support else weight
            households = np.unique(tours.loc[on.to_numpy() > 0, "household_id"].to_numpy(np.int64))
            if not len(households):
                records.append(
                    dict(
                        k=k,
                        j=j,
                        f=0,
                        tours_weighted=0,
                        weight=0.0,
                        households=0,
                        trips=0,
                        total=0.0,
                        seconds=round(time.perf_counter() - t1, 1),
                        t23=t23,
                    )
                )
                if not len(w23):
                    break
                continue
            st = S5.subset_state(st, households)
            weight = weight.reindex(st.table("tours").index)
            if support:
                point = point.reindex(st.table("tours").index)
        after23 = st
        n_households = len(households) if households is not None else len(st.table("households"))
        first_pass = True
        nested_passes, run_side = [], []  # the nested check's legs of each pass, and of the run (nested_verdict)
        for f in _fs(fs):
            t2 = time.perf_counter()
            times = {}
            r = f_tables(
                ctx,
                plan,
                shard,
                after23,
                phase_b,
                point if support else weight,  # a support pass ends where no tour at its drawn modes has an f-th
                f,
                extra=(point, run_sf) if checks else None,
                times=times,
                only_weighted=fast,
                point_only=support,
            )
            if r is None:
                break
            if r["tables"] is not None:
                RUN.save_tables(d / f"w_{k}_{j}_{f}.npz", r["tables"])
            record = _pass_record(k, j, f, r, times, n_households)
            record["t23"] = t23 if first_pass else 0.0  # #23 once per j in this task
            first_pass = False
            if checks:
                RUN.save_tables(d / f"p_{k}_{j}_{f}.npz", r["extra_tables"])
                trips = r["state"].table("trips")
                ids = r["point24"].index[r["point24"].to_numpy() > 0]
                record["r4_tours"] = int(len(ids))
                record["r4_trips"], record["r4_trips_differ"], more = S5.same_rows(trips, run_trips, ids, True)
                record["r4_choices_differ"] = more["choices_differ"]
                record["r4_float_columns"] = more["float_columns"]
                record["r4_float_max_relative"] = more["float_max_relative"]
                # the tours at their drawn modes that are at their f-th #24 alternative in this pass
                taken = point.reindex(r["w24"].index).to_numpy(np.float64) * r["w24"].to_numpy(np.float64) > 0
                drawn_modes = r["w24"].index[taken]
                legs = nested_legs(trips, run_trips, drawn_modes)
                legs["stops"] = r["legs"]["stops"].reindex(legs.index).to_numpy()
                legs["changed"] = legs.index.isin(r["legs"]["changed"])
                nested_passes.append((record, legs))
                # the tours at their drawn stop frequency too: their legs are the run's (the rows check)
                mine = r["legs"]["stops"][r["legs"]["stops"].index.get_level_values(0).isin(ids)]
                run_side.append(pd.DataFrame({"stops": mine, "changed": mine.index.isin(r["legs"]["changed"])}))
            record["seconds"] = round(time.perf_counter() - t2, 1)
            records.append(record)
            del r
        if checks:  # every pass of the world is in: the run's legs are known where the task has every f
            known = pd.concat(run_side) if run_side and isinstance(fs, (int, np.integer)) else None
            if known is not None:
                known = known[~known.index.duplicated()]
            for record, legs in nested_passes:
                record.update(nested_verdict(legs, known))
        if not len(w23):
            break
    ctx.world, ctx.weights = None, None
    return dict(task, worlds=records, seconds=round(time.perf_counter() - t0, 1))


def _fs(fs):
    """A task's #24 worlds f, ascending: an int n is 1..n (every f), else the values given."""
    if isinstance(fs, (int, np.integer)):
        return list(range(1, int(fs) + 1))
    return sorted(int(f) for f in fs)


def _group(fs):
    """The part of a task record's name that says its f group ("" for an int: every f)."""
    if isinstance(fs, (int, np.integer)):
        return ""
    v = _fs(fs)
    return f"_f{v[0]}-{v[-1]}" if v == list(range(v[0], v[-1] + 1)) else "_f" + "-".join(str(f) for f in v)


def _task_record_path(args):
    """Where a finished task's record is kept (``_task``): a run that stopped on a failure resumes without it."""
    shard = args[1]
    if args[0] == "world":
        variant = args[11] if len(args) > 11 else ""
        name = f"task_k{args[2]}{_group(args[10])}" + (f"_{variant}" if variant else "") + ".json"
    elif args[0] == "drawn":
        name = f"task_drawn{_group(args[5])}.json"
    else:
        name = f"task_{args[0]}.json"
    return S5.shard_dir(args[3] if args[0] == "world" else args[2], shard) / "tasks" / name


def _task(args):
    """A task of the worlds' pool: ("world", ...), ("drawn", ...), ("classes", ...) (Stage 5's) or ("shard", ...)
    (``shard_task``); its record is written when it ends, and a task whose record is there is not run again."""
    path = _task_record_path(args)
    if path.exists():
        record = json.loads(path.read_text())
        record["resumed"] = True
        return record
    run_one = {
        "world": world_task,
        "drawn": drawn_pass_task,
        "classes": S5.subtour_classes_task,
        "shard": shard_task,
    }[args[0]]
    record = run_one(args[1:])
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(record))
    tmp.replace(path)
    return record


def support_check(out, shard, records, zones):
    """The method's assumptions on a shard (module docstring), from its "support" passes (every tour at its k-th mode
    and f-th #24 alternative, on the households of the tours at their drawn modes) and the run's own stage 3 tables
    (``tables_stage3_support.npz``): the rows and nested checks (choices must be the same; floats are reported) and the
    totals check, every cell within ``TOL`` x max(1, |stage 3|)."""
    passes = sorted((r["k"], r["j"], r["f"]) for r in records if r.get("written"))
    point = {}
    for k, j, f in passes:
        S5.add_tables(point, RUN.load_tables(S5.shard_dir(out, shard) / "worlds_support" / f"p_{k}_{j}_{f}.npz"), zones)
    reference = {}
    S5.add_tables(reference, RUN.load_tables(S5.shard_dir(out, shard) / f"tables_{LAW}_support.npz"), zones)
    z2 = int(zones) ** 2
    diff = largest = 0.0
    beyond = 0
    for n in sorted(set(point) | set(reference)):
        x, y = point.get(n, np.zeros(z2)), reference.get(n, np.zeros(z2))
        diff = max(diff, float(np.abs(x - y).max()))
        largest = max(largest, float(np.abs(y).max()))
        beyond += int((np.abs(x - y) > TOL * np.maximum(1.0, np.abs(y))).sum())
    return dict(
        shard=shard,
        passes=len(passes),
        worlds=len({(k, j) for k, j, _ in passes}),
        r2=dict(
            max_abs_difference=diff,
            largest_cell=largest,
            relative=diff / largest if largest else 0.0,
            cells_beyond=beyond,
        ),
        r4_tours=int(sum(r.get("r4_tours", 0) for r in records)),
        r4_trips=int(sum(r.get("r4_trips", 0) for r in records)),
        r4_trips_differ=int(sum(r.get("r4_trips_differ", 0) for r in records)),
        r4_choices_differ=int(sum(r.get("r4_choices_differ", 0) for r in records)),
        r4_float_columns=sorted({c for r in records for c in r.get("r4_float_columns", [])}),
        r4_float_max_relative=max((r.get("r4_float_max_relative") or 0.0 for r in records), default=0.0),
        **{n: int(sum(r.get(n, 0) for r in records)) for n in NESTED_FIELDS},
        seconds=round(sum(r.get("seconds", 0.0) for r in records), 1),
    )


def support_failure(check):
    """The reason a model is outside the method (``support_check``'s record), or None."""
    if check["r4_choices_differ"]:
        return (
            f"{check['r4_choices_differ']} of {check['r4_trips']} trips of tours at their drawn modes and stop "
            "frequency chose otherwise when the other tours of their households took other modes and stop frequencies"
        )
    if check["nested_stops_differ"]:
        return (
            f"{check['nested_stops_differ']} of {check['nested_stops']} stops a leg shares with the run took another "
            "destination or purpose"
        )
    if check.get("nested_lower_only"):
        return (
            f"{check['nested_lower_only']} legs where #26 failed a stop or #27 changed the leg on the side with fewer "
            "stops (or on one side of equal counts) and not on the other"
        )
    if check["r2"]["cells_beyond"]:
        return (
            f"{check['r2']['cells_beyond']} cells of the passes with weight 1 on the tours at their drawn choices are "
            f"beyond {TOL:g} x max(1, |stage 3|) of the run's own tables"
        )
    return None


def finish_shard(out, shard, everything, zones, keep_worlds=False, log=None):
    """A shard's tables from its tasks' records (``shard_tables``), with the forms check's when its worlds are among
    them (a change beyond ``stage5.FORMS_LINE`` raising); then its world files removed unless ``keep_worlds``.  A
    shard summed by an earlier attempt, whose tasks all resumed, gives that attempt's record (its pass files are
    gone)."""
    mine = [r for r in everything if not r.get("variant")]
    check = [r for r in everything if r.get("variant") == "noforms"]
    support = [r for r in everything if r.get("variant") == "support"]
    done = S5.shard_dir(out, shard) / "SHARD.json"
    if (
        done.exists()
        and (S5.shard_dir(out, shard) / f"tables_{LEVEL}.npz").exists()
        and all(r.get("resumed") for r in everything)
    ):
        return json.loads(done.read_text())
    record = shard_tables(out, shard, [w for r in mine for w in r.get("worlds", [])], zones, mine)
    if check:
        drawn = sorted((q for t in mine if t.get("kind") == "drawn" for q in t.get("passes", [])), key=lambda q: q["f"])
        forms = forms_check(out, shard, [w for r in check for w in r.get("worlds", [])], zones, drawn)
        record["forms_check"] = forms
        done.write_text(json.dumps(record, indent=1))
        if log is not None:
            log(f"subtour forms check on {shard}: {forms['relative']:.2e} of the largest cell")
        if forms["relative"] > S5.FORMS_LINE:
            raise RuntimeError(
                f"stage6: the subtour forms change {shard}'s tables by {forms['relative']:.2e} of the largest "
                f"cell (line {S5.FORMS_LINE:g}): this model's subtours depend on their parent's mode beyond their "
                "own rows; run with forms off"
            )
    if support:
        record["support_check"] = support_check(out, shard, [w for r in support for w in r.get("worlds", [])], zones)
        done.write_text(json.dumps(record, indent=1))
        if log is not None:
            c = record["support_check"]
            log(
                f"support check on {shard}: rows {c['r4_trips']:,} trips, {c['r4_choices_differ']} choices differ; "
                f"nested {c['nested_stops_differ']} of {c['nested_stops']:,} stops differ"
                + (
                    f" ({c['nested_excused_legs']} legs left out, where #26 failed or #27 changed the side with more "
                    f"stops: {c['nested_excused_differ']} of their {c['nested_excused_stops']} stops differ)"
                    if c.get("nested_excused_legs")
                    else ""
                )
                + f"; totals {c['r2']['cells_beyond']} cells beyond the tolerance"
            )
        why = support_failure(record["support_check"])
        if why:
            raise RuntimeError(
                f"stage6: this model is outside the method on {shard}: {why}.  A step after #19 reads another tour's "
                "mode, or a step after #24 another tour's stop frequency, so the worlds would not give a tour's "
                "expectation"
            )
    if not keep_worlds:
        for sub in ("worlds", "worlds_noforms", "worlds_support"):
            for path in (S5.shard_dir(out, shard) / sub).glob("[wp]_*.npz"):
                path.unlink()
        for path in S5.shard_dir(out, shard).glob("tables_drawn_*.npz"):
            path.unlink()
        (S5.shard_dir(out, shard) / f"tables_{LAW}_support.npz").unlink(missing_ok=True)
    return record


def shard_task(args):
    """One shard's fast run from its first task to its tables, in one process (``stage5.shard_task``'s form): the
    subtour classes (``classes``), the drawn pass, the worlds k in order, the forms check's worlds if this is the
    checked shard (``noforms``), the totals check's reference with ``drawn_checks`` -- each through ``_task``, so each
    keeps its record and a run that stopped resumes after the last that ended -- and then the shard's tables
    (``finish_shard``).  Being one process, the shard's tasks share their rows (``share``: a mode of
    ``engine.memo.sharing``): #26's samples of a trip come back in the shard's other worlds with the inputs they had,
    and such a row is computed once."""
    (shard, out, counts, before23, phase_b, ks, jmax, fs, classes, noforms, drawn_checks, keep_worlds, zones, share) = (
        args[:14]
    )
    support = bool(args[14]) if len(args) > 14 else False
    t0 = time.perf_counter()

    def world(k, *variant):
        if variant == ("support",):  # every tour at its k-th mode and f-th #24 alternative: the checks run's passes
            return _task(("world", shard, k, out, counts, before23, phase_b, jmax, True, False, fs, "support"))
        return _task(("world", shard, k, out, counts, before23, phase_b, jmax, False, True, fs) + variant)

    with _memo.sharing(share) as memo:
        classes_record = _task(("classes", shard, out, counts, before23, ks)) if classes else None
        results = [_task(("drawn", shard, out, counts, phase_b, fs, drawn_checks))]
        results += [world(k) for k in ks]
        if noforms:  # the forms check: the same worlds again with every subtour weighed in every world
            results += [world(k, "noforms") for k in ks]
        if support:  # the support check: the passes as the checks run makes them, and the totals check's reference
            results += [world(k, "support") for k in ks]
            S5.drawn_task((shard, out, counts, phase_b, LAW, "support"))
        if drawn_checks:  # the totals check's reference: the run's own stage 3 tables
            S5.drawn_task((shard, out, counts, phase_b, LAW))
        sharing = memo.report() if memo is not None else dict(mode="off")
    record = finish_shard(out, shard, results, zones, keep_worlds)
    return dict(
        kind="shard",
        shard=shard,
        seconds=round(time.perf_counter() - t0, 1),
        record=record,
        classes=classes_record,
        tasks=[{k: v for k, v in r.items() if k != "worlds"} for r in results],
        sharing=sharing,
    )


def _paths(out, shard, records, sub="worlds", drawn_passes=()):
    passes = sorted((r["k"], r["j"], r["f"]) for r in records if r.get("written"))
    paths = [S5.shard_dir(out, shard) / sub / f"w_{k}_{j}_{f}.npz" for k, j, f in passes]
    paths += [
        S5.shard_dir(out, shard) / f"tables_drawn_{p['f']}.npz" for p in sorted(drawn_passes, key=lambda p: p["f"])
    ]
    return passes, paths


def shard_tables(out, shard, records, zones, tasks=()):
    """The shard's tables: its passes' tables summed in the order (k, j, f), then the drawn pass's in the order f (the
    fast run); the totals check against the run's own stage 3 tables when they are there, a cell beyond ``TOL``
    raising; SHARD.json."""
    drawn = [t for t in tasks if t.get("kind") == "drawn"]
    drawn_passes = sorted((q for t in drawn for q in t.get("passes", [])), key=lambda q: q["f"])
    passes, paths = _paths(out, shard, records, drawn_passes=drawn_passes)
    checked = list(records) + list(drawn_passes)
    tabs = S5.sum_tables(paths, zones)
    RUN.save_tables(S5.shard_dir(out, shard) / f"tables_{LEVEL}.npz", tabs)
    r2 = None
    run_file = S5.shard_dir(out, shard) / f"tables_{LAW}_run.npz"
    if run_file.exists():
        point = {}  # the point tables of the passes that have them: the worlds' (checks), the drawn pass's (fast)
        point_paths = [S5.shard_dir(out, shard) / "worlds" / f"p_{k}_{j}_{f}.npz" for k, j, f in passes]
        point_paths += [
            S5.shard_dir(out, shard) / f"p_drawn_{q['f']}.npz" for q in sorted(drawn_passes, key=lambda q: q["f"])
        ]
        for path in point_paths:
            if path.exists():
                S5.add_tables(point, RUN.load_tables(path), zones)
        reference = {}
        S5.add_tables(reference, RUN.load_tables(run_file), zones)
        names = sorted(set(point) | set(reference))
        z2 = int(zones) ** 2
        diff = largest = 0.0
        beyond, first = 0, None
        for n in names:
            x, y = point.get(n, np.zeros(z2)), reference.get(n, np.zeros(z2))
            diff = max(diff, float(np.abs(x - y).max()))
            largest = max(largest, float(np.abs(y).max()))
            over = np.abs(x - y) > TOL * np.maximum(1.0, np.abs(y))
            if over.any():
                beyond += int(over.sum())
                if first is None:
                    i = int(np.flatnonzero(over)[0])
                    first = (n, i // int(zones), i % int(zones), float(x[i]), float(y[i]))
        r2 = dict(
            max_abs_difference=diff,
            largest_cell=largest,
            relative=diff / largest if largest else 0.0,
            cells_beyond=beyond,
            bit_identical=all(
                np.array_equal(point.get(n, np.zeros(z2)), reference.get(n, np.zeros(z2))) for n in names
            ),
        )
    record = dict(
        shard=shard,
        level=LEVEL,
        passes=len(passes),
        worlds=len({(k, j) for k, j, _ in passes}),
        cells=int(sum(len(v[2]) for v in tabs.values())),
        total=float(sum(float(v[2].sum()) for v in tabs.values())),
        seconds=round(sum(t["seconds"] for t in tasks), 1) if tasks else round(sum(r["seconds"] for r in records), 1),
        drawn_pass=drawn,
        tasks=[{k: v for k, v in t.items() if k not in ("worlds", "passes")} for t in tasks],
        r2_point_worlds_against_stage3=r2,
        law=LAW,
        r4_trips=int(sum(r.get("r4_trips", 0) for r in checked)),
        r4_trips_differ=int(sum(r.get("r4_trips_differ", 0) for r in checked)),
        r4_choices_differ=int(sum(r.get("r4_choices_differ", 0) for r in checked)),
        r4_float_columns=sorted({c for r in checked for c in r.get("r4_float_columns", [])}),
        r4_float_max_relative=max((r.get("r4_float_max_relative") or 0.0 for r in checked), default=0.0),
        **{n: int(sum(r.get(n, 0) for r in checked)) for n in NESTED_FIELDS},
        world_records=sorted(records, key=lambda r: (r["k"], r["j"], r.get("f", 0))),
    )
    (S5.shard_dir(out, shard) / "SHARD.json").write_text(json.dumps(record, indent=1))
    if r2 is not None and r2["cells_beyond"]:
        n, o, dz, x, y = first
        raise RuntimeError(
            f"stage6: the totals check fails on {shard}: {r2['cells_beyond']} cells beyond {TOL:g} x max(1, |stage3|); "
            f"first {n} at "
            f"(origin position {o}, destination position {dz}): Stage 6 {x!r} against the run's stage 3 {y!r}"
        )
    return record


def forms_check(out, shard, records, zones, drawn_passes=()):
    """The shard's tables again with every subtour weighed in every world (the "noforms" passes and the drawn pass)
    against its tables with the subtour forms: the largest difference of a cell against the largest cell."""
    passes, paths = _paths(out, shard, records, sub="worlds_noforms", drawn_passes=drawn_passes)
    a = S5.sum_tables(paths, zones)
    b = RUN.load_tables(S5.shard_dir(out, shard) / f"tables_{LEVEL}.npz")
    z = int(zones)
    diff = largest = 0.0
    for name in sorted(set(a) | set(b)):
        ka = (
            np.asarray(a[name][0], np.int64) * z + np.asarray(a[name][1], np.int64)
            if name in a
            else np.zeros(0, np.int64)
        )
        kb = (
            np.asarray(b[name][0], np.int64) * z + np.asarray(b[name][1], np.int64)
            if name in b
            else np.zeros(0, np.int64)
        )
        keys = np.union1d(ka, kb)
        va, vb = np.zeros(len(keys)), np.zeros(len(keys))
        if name in a:
            va[np.searchsorted(keys, ka)] = a[name][2]
        if name in b:
            vb[np.searchsorted(keys, kb)] = b[name][2]
        if len(keys):
            diff = max(diff, float(np.abs(va - vb).max()))
            largest = max(largest, float(np.maximum(np.abs(va), np.abs(vb)).max()))
    return dict(
        shard=shard,
        passes=len(passes),
        max_abs_difference=diff,
        largest_cell=largest,
        relative=diff / largest if largest else 0.0,
    )


def run(
    plan,
    out,
    workers=1,
    cpus=(),
    shards=(),
    log=print,
    output=None,
    ks=None,
    jmax=None,
    checks=True,
    fast=False,
    world_shards=None,
    keep_worlds=False,
    forms=True,
    check_forms=True,
    fmax=None,
    drawn_checks=False,
    fsplit=1,
    share="on",
    pool_tasks=None,
    support=True,
):
    """A run of ``plan`` with Stage 6: as ``stage5.run`` (the engine to the end of phase b keeping the state before #19,
    the worlds of every shard, the run's outputs), with each world's tables at Stage 6's law over every #24 alternative
    -- the checks run by passes f (phase b and the tables once per f), the fast run by one joint pass per world and one
    for the drawn pass.  ``fmax`` (the checks run): no f above it (a check of a few passes); default the number of #24's
    alternatives.  ``drawn_checks`` (with ``fast``): the totals check on the drawn pass, where every tour is at its
    drawn modes (its point tables against the run's own stage 3 tables; the worlds (k, j) share every line of their
    joint passes with it but the weights).  ``fsplit`` (the checks run): every world task split into this many tasks by
    groups of f (contiguous; the same tables, a shard's long tasks spread over the workers).  ``pool_tasks``: "shard" --
    a shard (``shard_task``), the fast run over every k only; "task" -- each of a shard's tasks; default "shard" for
    such a run with at least ``stage5.SHARDS_PER_WORKER`` shards for each worker.  ``share``: whether a shard task
    shares the rows it computes, as ``stage5.run``'s ("on": the run's first shard computes every such row again and
    stops the run if one differs in any bit; with ``speed``'s share mechanism off, "off"); a task of the "task" pool
    shares nothing (within one task the rows rarely come back: 36 zones, 2.8% of #26's sampled rows).  ``support`` (with
    ``fast``, every k): the run's first shard checks the method's assumptions by its passes made as the checks run
    makes them (``support_check``); a model outside them stops the run with the reason; the tables do not change.
    The other arguments are ``stage5.run``'s.  Returns LEVEL.json's record."""
    if checks and fast:
        raise ValueError("stage6: the totals, rows and nested checks are made on the worlds as a whole, not with fast")
    if drawn_checks and not (fast and not ks):
        raise ValueError("stage6: drawn_checks is the fast run's check on its drawn pass (fast, every k)")
    if fast and (fmax or int(fsplit) > 1):
        raise ValueError("stage6: the fast run's joint pass takes every #24 alternative at once (no fmax, fsplit 1)")
    if share not in _memo.MODES:
        raise ValueError(f"stage6: share is one of {_memo.MODES}, not {share!r}")
    if not speed.on("share"):
        share = "off"  # the one switch (``atgraph.engine.speed``): the plain code alone
    if pool_tasks not in (None, "shard", "task"):
        raise ValueError(f'stage6: pool_tasks is "shard" or "task", not {pool_tasks!r}')
    from . import level as _level

    out = Path(out)
    wall0 = time.time()
    keep = S5.KeepPre19(out)
    engine_run = _region.Run(
        plan, out, workers, list(cpus), list(shards), None, "b", log=log, hooks={"a": keep}, output=output
    )
    engine = engine_run.run()
    before23, phase_b = S5.steps_of(plan["configs"])
    if not phase_b or phase_b[0] != STEP24:
        raise ValueError(f"stage6: phase b must start with {STEP24}, not {list(phase_b[:1])}")
    model = engine_run.ctx.model(("tour_mode_choice",), lambda: S5._tmc_model(engine_run.ctx))
    m24 = engine_run.ctx.model(("stop_frequency",), lambda: _m24.Model(engine_run.ctx.configs_obj()))
    fmax_given = bool(fmax)
    fmax = int(fmax) if fmax else len(m24.alternatives)
    ks_given = bool(ks)
    ks = list(ks) if ks else list(range(1, len(model.alternatives) + 1))
    counts = str(out / "sync" / "COUNTS.npz")
    names = [s["name"] for s in engine_run.shards]
    if world_shards:
        names = [s for s in names if s in set(world_shards)]
    group = max(int(workers), 1)
    if int(fsplit) <= 1:
        groups = [fmax]  # an int: every f, the task records named as without groups
    else:
        groups = [tuple(int(f) for f in g) for g in np.array_split(np.arange(1, fmax + 1), int(fsplit)) if len(g)]
    tasks = []
    for g in range(0, len(names), group):
        block = names[g : g + group]
        tasks += (
            [("drawn", s, str(out), counts, phase_b, fs, drawn_checks) for s in block for fs in groups]
            if fast and not ks_given
            else []
        )
        tasks += [
            ("world", s, k, str(out), counts, before23, phase_b, jmax, checks, fast, fs)
            for k in ks
            for s in block
            for fs in groups
        ]
    use_forms = fast and forms and not ks_given
    check_shard = names[0] if use_forms and check_forms and names else None
    if check_shard is not None:  # the forms check: the first shard's worlds again with every subtour in every world
        first = [t for t in tasks if t[1] == check_shard and t[0] == "world"]
        at = max(tasks.index(t) for t in first) + 1
        tasks[at:at] = [t + ("noforms",) for t in first]
    support_shard = names[0] if fast and support and not ks_given and names else None
    if support_shard is not None:  # the support check: the first shard's passes as the checks run makes them
        at = max(i for i, t in enumerate(tasks) if t[1] == support_shard) + 1
        tasks[at:at] = [
            ("world", support_shard, k, str(out), counts, before23, phase_b, jmax, True, False, fs, "support")
            for k in ks
            for fs in groups
        ]
    whole = fast and not ks_given and not checks and int(fsplit) <= 1  # what a shard task runs
    if pool_tasks is None:
        pool_tasks = "shard" if whole and len(names) >= S5.SHARDS_PER_WORKER * group else "task"
    if pool_tasks == "shard" and not whole:
        raise ValueError("stage6: a shard as a pool task is the fast run's, every k (no ks, no checks, fsplit 1)")
    modes = {s: "verify" if share == "on" and s == names[0] else share for s in names}
    t0 = time.time()
    results = []
    forms_record = None
    zones = RUN.zone_count(out, names[0])
    pending = {s: sum(1 for t in tasks if t[1] == s) for s in names}
    shard_records = {}
    reports = []

    support_record = None

    def finish(s):  # the "task" pool: the starting process sums a shard when its last task ends
        nonlocal forms_record, support_record
        record = finish_shard(out, s, [r for r in results if r["shard"] == s], zones, keep_worlds, log)
        forms_record = record.get("forms_check") or forms_record
        support_record = record.get("support_check") or support_record
        return record

    pre = [("classes", s, str(out), counts, before23, ks) for s in names] if fast and forms and not ks_given else []
    ctx_args = (plan, {}, engine_run.use_shadow_pricing, None)
    with Workers(workers, _region._init_worker, ctx_args, cpus=list(cpus)) as pool:
        pre_results = []
        if pool_tasks == "shard":
            jobs = [
                (
                    "shard",
                    s,
                    str(out),
                    counts,
                    before23,
                    phase_b,
                    ks,
                    jmax,
                    groups[0],
                    bool(use_forms),
                    s == check_shard,
                    bool(drawn_checks),
                    keep_worlds,
                    zones,
                    modes[s],
                    s == support_shard,
                )
                for s in names
            ]
            log(f"worlds: 0/{len(jobs)} shards (#24 passes up to {fmax} in each)")
            done = {}
            for r in pool.each(_task, jobs):
                done[r["shard"]] = r
                log(f"worlds: {len(done)}/{len(jobs)} shards (shard {r['shard']}, {r['seconds']:.0f} s)")
            shard_records = {s: done[s]["record"] for s in names}
            results = [t for s in names for t in done[s]["tasks"]]
            pre_results = [done[s]["classes"] for s in names if done[s]["classes"]]
            reports = [done[s].get("sharing") for s in names]
            forms_record = next((r["forms_check"] for r in shard_records.values() if r.get("forms_check")), None)
            if forms_record:
                log(f"subtour forms check on {check_shard}: {forms_record['relative']:.2e} of the largest cell")
            support_record = next((r["support_check"] for r in shard_records.values() if r.get("support_check")), None)
            if support_record:
                log(
                    f"support check on {support_shard}: rows {support_record['r4_trips']:,} trips, "
                    f"{support_record['r4_choices_differ']} choices differ; "
                    f"totals {support_record['r2']['cells_beyond']} cells beyond the tolerance"
                )
        else:
            log(f"worlds: 0/{len(tasks)} tasks (#24 passes up to {fmax} in each)")
            for r in pool.each(_task, pre):
                pre_results.append(r)
                log(
                    f"subtour classes: {len(pre_results)}/{len(pre)} shards (shard {r['shard']}: {r.get('forms')} "
                    "forms)"
                )
            for r in pool.each(_task, tasks):
                results.append(r)
                if r["kind"] == "world":
                    worlds = len({(w["k"], w["j"]) for w in r["worlds"]})
                    what = f"k {r['k']}: {worlds} worlds, {len(r['worlds'])} passes"
                else:
                    what = f"the drawn modes, {len(r.get('passes', []))} passes"
                log(f"worlds: {len(results)}/{len(tasks)} tasks (shard {r['shard']}, {what})")
                pending[r["shard"]] -= 1
                if not (checks or drawn_checks) and not pending[r["shard"]] and r["shard"] != support_shard:
                    shard_records[r["shard"]] = finish(r["shard"])
            if checks or drawn_checks:
                for r in pool.each(S5.drawn_task, [(s, str(out), counts, phase_b, LAW) for s in names]):
                    log(f"checks: the run's own {LAW} tables of {r['shard']}")
            if support_shard is not None:
                for r in pool.each(S5.drawn_task, [(support_shard, str(out), counts, phase_b, LAW, "support")]):
                    log(f"support check: the run's own {LAW} tables of {r['shard']}")
    worlds_seconds = round(time.time() - t0, 1)
    for s in names:
        if s not in shard_records:
            shard_records[s] = finish(s)
    shard_records = {s: shard_records[s] for s in names}
    if world_shards:
        part = dict(world_shards=names)
    else:
        log("outputs: start")
        part, _ = _level.finish(engine_run, LEVEL, log)
        log("outputs: done")
    record = dict(
        format=FORMAT,
        level=LEVEL,
        engine_status=engine.get("status"),
        engine_phases={p: v["wall_clock_seconds"] for p, v in engine["phases"].items()},
        worlds={s: r["worlds"] for s, r in shard_records.items()},
        passes={s: r["passes"] for s, r in shard_records.items()},
        worlds_seconds=worlds_seconds,
        world_task_seconds=round(sum(r["seconds"] for r in results), 1),
        forms_check_seconds=round(sum(r["seconds"] for r in results if r.get("variant") == "noforms"), 1),
        classes_seconds=round(sum(r.get("seconds", 0.0) for r in pre_results), 1),
        forms=bool(use_forms),
        forms_check=forms_record,
        support_check=support_record,
        support_check_seconds=round(sum(r["seconds"] for r in results if r.get("variant") == "support"), 1),
        pool_tasks=pool_tasks,
        sharing=S5.sharing_summary(share if pool_tasks == "shard" else "off", reports),
        ks=ks,
        jmax=jmax,
        fmax=fmax if fmax_given else None,
        fsplit=int(fsplit),
        fast=fast,
        checks=dict(
            r2={s: r["r2_point_worlds_against_stage3"] for s, r in shard_records.items()},
            r4_trips=int(sum(r["r4_trips"] for r in shard_records.values())),
            r4_trips_differ=int(sum(r["r4_trips_differ"] for r in shard_records.values())),
            r4_choices_differ=int(sum(r["r4_choices_differ"] for r in shard_records.values())),
            r4_float_columns=sorted({c for r in shard_records.values() for c in r["r4_float_columns"]}),
            r4_float_max_relative=max(r["r4_float_max_relative"] for r in shard_records.values()),
            **{n: int(sum(r.get(n, 0) for r in shard_records.values())) for n in NESTED_FIELDS},
        )
        if checks or drawn_checks
        else None,
    )
    record.update(part, wall_seconds=round(time.time() - wall0, 1), status="SAMPLE" if world_shards else "COMPLETED")
    (out / "LEVEL.json").write_text(json.dumps(record, indent=1))
    return record
