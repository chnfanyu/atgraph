"""Stage 5: stage4, and the expectation over #19 (tour mode) and #23 (the at-work subtours' mode), by worlds.

A world (k, j): every tour takes the k-th of its modes that have a probability above zero at #19, and every at-work
subtour the j-th of its own at #23 (``tour_mode_choice.kth_positive``).  The steps between them and after them
(#20-#22, #24-#27) run again on those choices with the run's own random numbers, and stage4's expected tables of
that state are added with each tour weighted by the probability of what it was made to take: a primary tour by its
#19 probability when j is 1 and by 0 otherwise, a subtour by its #23 probability times its parent's #19 probability.
A tour with fewer than k positive modes keeps its drawn mode and weighs 0.  Over all the worlds, every tour's tables
are weighted by the probabilities of its modes, each mode once: the expectation over #19 and #23 given every other
random number of the run, with stage4's expectation inside each world.

A run: the engine runs every shard to the end of phase b as for stage4, and in phase a keeps the state before #19
(``KeepPre19``).  Then every (shard, k) is a task (``world_task``): from the kept state, #19-#22 in world k, then for
j = 1, 2, ... #23 in world (k, j), #24-#27, and stage4's tables with the world's weights, until no subtour has a
j-th mode.  A world whose weights are all zero is skipped.  The shard's tables are the sum of its worlds' tables in
the order (k, j); the region's, the sum over the shards (``replay.merge``), written as #34's files.

What the pool's tasks are depends on how many shards a run has for each worker (``run``).  With several, a task is a
shard (``shard_task``): the process that takes a shard runs its tasks one after another, sums its tables, and keeps
for the shard's later tasks the rows its earlier ones computed (``engine.memo``).  With few, a shard's tasks go to
the pool one by one, so that no worker waits behind the longest shard, and the starting process sums a shard's
tables when its last task ends.  The files and the tables are the same either way.

The fast run (``fast``, the default of ``atgraph run``) gives the same tables with less work.  A tour's trips in the
world of its drawn modes are the run's own (the rows check below), so every tour's contribution there is computed once
per shard, from the run's state after #23 with the run's own weights (``drawn_pass_task``), and weighs 0 in the worlds.
Steps #19-#27 are household-separable, so world k runs only on the households with a tour that has k modes with P > 0 at
#19 (the others weigh 0 in every world (k, j)), #24-#27 of world (k, j) only on the households of its weighted tours and
stage4's tables only on those tours (``weighted_tours_only``), and the worlds of k end at the first j > 1 where no tour
weighs.  An at-work subtour depends on its parent's mode at #20-#23 only through a few of the mode's traits (ARC: drive
alone, bike, other), so over a parent's worlds k its subtours take one or two forms; a pass over each shard
(``subtour_classes_task``) finds the forms by the subtours' rows and #23 probabilities, and a subtour weighs once per
form, in the form's first world, with its parent's weights over the form added (``class_weights``).

What the method assumes, and the run's first shard checks (``support``): after #19 no step reads, for a tour or its
trips, another tour's mode (or subtour mode): a tour's rows in world k depend on its own mode alone, whatever the other
tours of its household take.  The first shard of a fast run runs its worlds once more as the checks run does, every tour
of world k at its k-th mode at once, on the households of the tours that take their drawn modes there (a tour does in
one world), and makes two checks: the rows check (a tour at its drawn modes keeps the run's trips, row for row, although
the other tours of its household sit at their own k-th modes) and the totals check (these tours' tables, added over the
worlds, are the run's own stage4 tables within ``SUPPORT_LINE`` of the largest cell); a model that fails is outside the
method, and the run stops and says so (``support_check``).  The shard's tables stay the fast run's.

    expect/shards/<shard>/pre19/                     the state before #19 and the run's weights (removed with the
                                                     run's states)
    expect/shards/<shard>/worlds/w_<k>_<j>.npz       a world's weighted tables
    expect/shards/<shard>/tables_drawn.npz           the drawn pass's tables (the fast run)
    expect/shards/<shard>/subtour_classes.npz        the subtours' forms (the fast run)
    expect/shards/<shard>/tables_stage5.npz, SHARD.json
    expect/region/tables_stage5.npz
"""

from __future__ import annotations

import functools
import hashlib
import json
import shutil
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
from . import front as F
from . import kept as _kept
from . import replay as RUN

LEVEL = "stage5"
STEP19, STEP23 = "tour_mode_choice_simulate", "atwork_subtour_mode_choice"
FORMAT = "atgraph-expect-stage5-v1"
SHARDS_PER_WORKER = 4  # a pool task is a shard when the run has at least this many shards for each worker


def shard_dir(out, shard):
    return Path(out) / "expect" / "shards" / shard


def steps_of(configs):
    """(#19 to #22, #24 to #27): the model's steps from #19 to the one before #23, and phase b's."""
    names = T.model_names(configs)
    phases = dict(T.phases(names, {"school": 1, "workplace": 1}))
    a = phases["a"]
    if STEP19 not in a or a[-1] != STEP23:
        raise ValueError(f"stage5: phase a must contain {STEP19} and end with {STEP23}")
    return a[a.index(STEP19) : -1], phases["b"]


RUN_WEIGHTS = "run_weights.npz"
CLASSES = "subtour_classes.npz"


class KeepPre19:
    """Phase a's hook at Stage 5: keeps the state before #19 in the shard's directory, with the run's own #19 and #23
    weights (the probability of each drawn mode) and each tour's number of modes with P > 0 at #19 (``RUN_WEIGHTS``).
    Recording them changes no choice."""

    def __init__(self, out):
        self.out = Path(out)

    def directory(self, shard):
        return shard_dir(self.out, shard) / "pre19"

    def done(self, shard):
        return (self.directory(shard) / "state.json").exists() and (self.directory(shard) / RUN_WEIGHTS).exists()

    def before(self, ctx):
        ctx.world, ctx.weights = None, {}

    def after(self, ctx, plan, shard, state, parents):
        d = self.directory(shard)
        d.parent.mkdir(parents=True, exist_ok=True)
        tmp = d.with_name(d.name + ".tmp")
        if tmp.exists():
            shutil.rmtree(tmp)
        parents[STEP19].save(tmp)
        w = ctx.weights
        w23 = w.get(23, pd.Series(dtype=np.float64))
        np.savez(
            tmp / RUN_WEIGHTS,
            w19_id=w[19].index.to_numpy(np.int64),
            w19=w[19].to_numpy(np.float64),
            positive19=w[("positive", 19)].to_numpy(np.int64),
            w23_id=w23.index.to_numpy(np.int64),
            w23=w23.to_numpy(np.float64),
        )
        ctx.weights = None
        tmp.replace(d)


def run_weights(out, shard):
    """The run's own weights of a shard (``KeepPre19``): (#19 weights, #19 numbers of positive modes, #23 weights)."""
    z = np.load(shard_dir(out, shard) / "pre19" / RUN_WEIGHTS)
    index19 = pd.Index(z["w19_id"], name="tour_id")
    return (
        pd.Series(z["w19"], index=index19),
        pd.Series(z["positive19"], index=index19),
        pd.Series(z["w23"], index=pd.Index(z["w23_id"], name="tour_id")),
    )


def world_weights(tours, w19, w23, j):
    """Every tour's weight in world (k, j): ``w19`` the #19 weights by tour id (every tour at #19 is a primary tour),
    ``w23`` the #23 weights by subtour id.  A primary tour weighs its #19 weight when j is 1, else 0; a subtour its #23
    weight times its parent's #19 weight."""
    weight = pd.Series(0.0, index=tours.index)
    primary = tours.index.isin(w19.index)
    if j == 1:
        weight[primary] = w19.reindex(tours.index[primary]).to_numpy()
    if len(w23):
        parents = tours.loc[w23.index, "parent_tour_id"].astype(np.int64)
        weight[w23.index] = w19.reindex(parents.to_numpy()).to_numpy() * w23.to_numpy()
    unweighted = ~primary & ~tours.index.isin(w23.index)
    if unweighted.any():
        raise ValueError(f"{int(unweighted.sum())} tours are neither #19's nor #23's choosers")
    return weight


def point_weights(tours, run_modes, weight, w23):
    """The totals check's weights in a world: 1 for a tour that is weighted in this world (``weight`` > 0) and takes the
    mode it drew in the run (a subtour: its parent too), else 0.  A tour weighs 1 in exactly one world, that of its
    drawn modes, so the worlds' tables with these weights add up to stage4's tables of the run itself.  (A tour with
    fewer positive modes than the world's number keeps its drawn mode there with weight 0: it does not count.)"""
    modes = tours["tour_mode"].astype(str)
    drawn = pd.Series(modes.to_numpy() == run_modes.reindex(tours.index).astype(str).to_numpy(), index=tours.index)
    if len(w23):
        parents = tours.loc[w23.index, "parent_tour_id"].astype(np.int64).to_numpy()
        drawn[w23.index] = drawn[w23.index].to_numpy() & drawn.reindex(parents).fillna(False).to_numpy(bool)
    return pd.Series(np.where(drawn.to_numpy(bool) & (weight.to_numpy() > 0), 1.0, 0.0), index=tours.index)


def same_rows(world_trips, run_trips, tour_ids, detail=False):
    """The rows check: the trips of these tours in the world against the run's, row for row: (trips compared, trips that
    differ in any column, bit for bit).  ``detail``: also the trips that differ in a column that is not a float (the
    choices: zones, purposes, counts), the float columns that differ, and their largest relative difference (a value the
    steps compute, such as #26's ``destination_logsum``, can differ in its last bits when it is computed in a batch of
    other rows)."""
    a = world_trips[world_trips["tour_id"].isin(tour_ids)].sort_index()
    b = run_trips[run_trips["tour_id"].isin(tour_ids)].sort_index()
    if not a.index.equals(b.index):
        n, d = int(max(len(a), len(b))), int(len(a.index.symmetric_difference(b.index)))
        return (n, d, dict(choices_differ=d, float_columns=[], float_max_relative=None)) if detail else (n, d)
    columns = [c for c in b.columns if c in a.columns]
    differ = np.zeros(len(a), dtype=bool)
    choices = np.zeros(len(a), dtype=bool)
    floats, rel = [], 0.0
    for c in columns:
        x, y = a[c], b[c]
        if x.dtype.kind == "f" or y.dtype.kind == "f":
            xv, yv = x.to_numpy(np.float64), y.to_numpy(np.float64)
            d = ~((xv == yv) | (np.isnan(xv) & np.isnan(yv)))
            if d.any():
                floats.append(c)
                rel = max(rel, float(np.nanmax(np.abs(xv[d] - yv[d]) / np.maximum(np.abs(yv[d]), 1e-300))))
        else:
            d = x.astype(str).to_numpy() != y.astype(str).to_numpy()
            choices |= d
        differ |= d
    if detail:
        return (
            int(len(a)),
            int(differ.sum()),
            dict(choices_differ=int(choices.sum()), float_columns=floats, float_max_relative=rel),
        )
    return int(len(a)), int(differ.sum())


def drawn_task(args):
    """The run's own tables at a level (the totals check's reference): phase b again from the run's state after #23,
    keeping #26;
    ``args`` (shard, run directory, counts, phase b[, level[, name]]), the level stage4 unless given (Stage 6's is
    stage3), the tables in ``tables_<level>_<name>.npz`` (name "run" unless given; the support check's "support")."""
    shard, out = args[0], args[1]
    level = args[4] if len(args) > 4 else "stage4"
    name = args[5] if len(args) > 5 else "run"
    ctx, plan = _region._W["ctx"], _region._W["plan"]
    t0 = time.perf_counter()
    counts, phase_b = args[2], args[3]
    ctx.population_counts = ctx.model(("population_counts", counts), lambda: _m24.load_population_counts(counts))
    ctx.order, ctx.world, ctx.weights = None, None, None
    st = S.EngineState.load(Path(out) / "shards" / shard / "a")
    tabs = _stage4_tables(ctx, plan, shard, st, phase_b, None, level=level)[0]
    RUN.save_tables(shard_dir(out, shard) / f"tables_{level}_{name}.npz", tabs)
    return dict(shard=shard, seconds=round(time.perf_counter() - t0, 1), level=level, name=name)


def weighted_tours_only(st, weights):
    """The state after #27 with only the tours that weigh (``weights`` > 0) and their trips.  Stage4's tables of a tour
    (#28-#31 and the stops it integrates) read the tour, its trips and the tables of persons and households, never
    another tour, so the weighted tours' tables are those of the whole state."""
    keep = weights.index[weights.to_numpy() > 0]
    tables = dict(st.tables)
    tables["tours"] = st.table("tours")[st.table("tours").index.isin(keep)]
    tables["trips"] = st.table("trips")[st.table("trips")["tour_id"].isin(keep)]
    return S.EngineState(tables, st.step, st.base_seed, st.history, dict(st.info))


def _stage4_tables(
    ctx,
    plan,
    shard,
    st,
    phase_b,
    weights,
    extra_weights=None,
    times=None,
    only_weighted=False,
    level="stage4",
    tables_weighted=False,
):
    """Phase b from ``st`` keeping #26's result, then stage4's tables with ``weights`` (and with ``extra_weights``):
    (tables, tables with the extra weights or None, the state after #27, the stage-2 shard).  ``times``: a dict that
    gets the seconds of phase b ("b") and of the tables ("tables").  ``only_weighted``: #25-#27 and the tables of the
    tours that weigh only (``weighted_tours_only``; not with ``extra_weights``).  ``tables_weighted``: phase b on
    every tour of ``st``, the tables of the tours that weigh only (the support check's worlds: the tours at their
    drawn modes, the other tours of their households beside them through #27; not with ``extra_weights``).
    ``level``: another level's tables (the totals check's reference at Stage 6, stage3: no weights)."""
    if (only_weighted or tables_weighted) and extra_weights is not None:
        raise ValueError("stage5: the weighted tours' tables alone take no extra weights")
    t0 = time.perf_counter()
    ctx.results = {}
    # #26's sample-stage probabilities (trips x every zone) are read by no table of this level: not kept, so that the
    # samples can be shared within the shard (``engine.memo``)
    ctx.model(("trip_destination",), lambda: _m26.Model(ctx.configs_obj())).keep_probabilities = False
    parents = {}
    for name in phase_b:
        parents[name] = st
        st, _ = T.run_step(ctx, st, name)
        if only_weighted and name == "stop_frequency":
            # #24 reads the household's other tours; #25-#27 make a tour's trips from the tour alone: only the tours
            # that weigh go on (their trips are those of the whole households)
            st = weighted_tours_only(st, weights)
    t1 = time.perf_counter()
    base = F.FrontBase(
        plan,
        weighted_tours_only(st, weights) if only_weighted or tables_weighted else st,
        shard,
        results={"trip_destination": ctx.results["trip_destination"]},
        parents={"trip_destination": parents["trip_destination"]},
        cache=ctx.cache,
    )
    ctx.results = None
    sh, law = F.stage2(base)
    leaf = B.leaf_for(base)
    tabs, _, _ = F.level_tables(base, sh, law, leaf, level, tour_weights=weights)
    extra = None
    if extra_weights is not None:
        extra, _, _ = F.level_tables(base, sh, law, leaf, "stage4", tour_weights=extra_weights)
    if times is not None:
        times["b"], times["tables"] = round(t1 - t0, 2), round(time.perf_counter() - t1, 2)
    return tabs, extra, st, sh


def subset_state(st, households):
    """The state of these households only: the tables with a household id, and the person windows of their persons.
    Steps #19-#27 are household-separable (a shard is any set of households; #24's whole-population counts come from
    the run's synchronisation), so these households' rows come out as in the whole shard."""
    hh = pd.Index(np.asarray(households, dtype=np.int64))
    tables = dict(st.tables)
    for name, df in st.tables.items():
        if name == "households":
            tables[name] = df[df.index.isin(hh)]
        elif "household_id" in df.columns:
            tables[name] = df[df["household_id"].isin(hh)]
    if "person_windows" in tables:
        windows = tables["person_windows"]
        tables["person_windows"] = windows[windows.index.isin(tables["persons"].index)]
    return S.EngineState(tables, st.step, st.base_seed, st.history, dict(st.info))


def aligned(st, reference):
    """The state with its tours table on the columns of ``reference`` (the run's tours after #23, whose columns the
    whole shard has): a few households with no work tour, or none with a subtour, get no subtour's columns from
    #20-#23 (``parent_tour_id``...), which the whole shard has as empty on those households' rows; they are added
    empty (NaN, or a categorical's empty value), in the reference's order."""
    tours = st.table("tours")
    missing = [c for c in reference.columns if c not in tours.columns]
    if not missing:
        return st
    tours = tours.copy()
    for c in missing:
        dtype = reference[c].dtype
        if isinstance(dtype, pd.CategoricalDtype):
            tours[c] = pd.Categorical([np.nan] * len(tours), dtype=dtype)
        else:
            tours[c] = pd.Series(np.nan, index=tours.index, dtype=np.float64 if dtype.kind in "iub" else dtype)
    tours = tours[[c for c in reference.columns] + [c for c in tours.columns if c not in reference.columns]]
    return S.EngineState(dict(st.tables, tours=tours), st.step, st.base_seed, st.history, dict(st.info))


def drawn_flags(tours, run_modes, w23):
    """Whether each tour takes in this world the modes it drew in the run (a subtour: its parent too)."""
    modes = tours["tour_mode"].astype(str)
    drawn = pd.Series(modes.to_numpy() == run_modes.reindex(tours.index).astype(str).to_numpy(), index=tours.index)
    if len(w23):
        parents = tours.loc[w23.index, "parent_tour_id"].astype(np.int64).to_numpy()
        drawn[w23.index] = drawn[w23.index].to_numpy() & drawn.reindex(parents).fillna(False).to_numpy(bool)
    return drawn


def subtour_signatures(tours, p23):
    """Each parent's at-work subtours in one value: every column of their rows and their #23 probabilities (bits), in
    the order of their ids; a parent without subtours has the empty value."""
    if "parent_tour_id" not in tours or not len(p23):
        return {}
    sub = tours.loc[tours.index.isin(p23.index)].sort_index()
    rows = pd.util.hash_pandas_object(sub, index=True).to_numpy(np.uint64)
    probs = p23.reindex(sub.index).to_numpy(np.float64)
    out = {}
    for parent, at in pd.Series(np.arange(len(sub)), index=sub["parent_tour_id"].astype(np.int64).to_numpy()).groupby(
        level=0
    ):
        i = at.to_numpy()
        out[int(parent)] = hashlib.sha1(rows[i].tobytes() + probs[i].tobytes()).hexdigest()
    return out


def _tasks_of_shard(role, out_at):
    """A task of a shard (its arguments one tuple: the shard first, the run's directory at ``out_at``) run inside
    ``kept.tasks_of``: tour mode choice in a world then takes what the shard's tasks kept."""

    def declare(task):
        @functools.wraps(task)
        def run_task(args):
            with _kept.tasks_of(shard_dir(args[out_at], args[0]), role):
                return task(args)

        return run_task

    return declare


@_tasks_of_shard("classes", 1)
def subtour_classes_task(args):
    """A shard's parents grouped by what their subtours are in each world k (the fast run).  A subtour depends on its
    parent's mode at #20-#23 only through a few of the mode's traits (ARC: drive alone, bike, other): over the worlds k
    of one parent its subtours take a handful of distinct forms (``subtour_signatures``), and #24-#27 and stage4's
    tables of a subtour read its own row and mode, not its parent's mode.  So a subtour is weighed once per form, in
    the first world k of the form, with its parent's #19 weights of every world of the form added (less the weight of
    the drawn world when the subtour takes its drawn mode: the drawn pass has it).  Writes ``CLASSES``: per (parent,
    k of the form's first world) the weight A, the weight less the drawn world's, and whether the form is the drawn
    world's."""
    shard, out, counts, before23, ks = args
    ctx = _region._W["ctx"]
    t0 = time.perf_counter()
    ctx.population_counts = ctx.model(("population_counts", counts), lambda: _m24.load_population_counts(counts))
    _, positive19, _ = run_weights(out, shard)
    run_modes = S.EngineState.load(Path(out) / "shards" / shard / "a").table("tours")["tour_mode"].astype(str)
    st0 = S.EngineState.load(shard_dir(out, shard) / "pre19")
    tours0 = st0.table("tours")
    recs = []
    for k in ks:
        hk = np.unique(tours0.loc[positive19.reindex(tours0.index).to_numpy() >= k, "household_id"].to_numpy(np.int64))
        if not len(hk):
            continue
        st = subset_state(st0, hk)
        ctx.order, ctx.results, ctx.world, ctx.weights = None, None, {19: k}, {}
        for name in before23:
            st, _ = T.run_step(ctx, st, name)
        w19 = ctx.weights[19]
        if speed.on("share"):  # world task k runs these steps with this world on these households: handed over
            _kept.keep_after22(shard_dir(out, shard), k, st.table("tours"), w19, ctx.weights[("positive", 19)])
        ctx.world, ctx.results = {19: k, 23: 1}, {}
        st, _ = T.run_step(ctx, st, STEP23)
        res = ctx.results.get(STEP23)
        ctx.results = None
        tours = st.table("tours")
        p23 = (
            pd.DataFrame(np.asarray(res.evaluation.probabilities), index=res.tour_mode.index)
            if res is not None and len(res.tour_mode)
            else pd.DataFrame()
        )
        sig = subtour_signatures(tours, p23)
        parents = w19.index[w19.to_numpy() > 0]
        drawn = (
            tours.loc[parents, "tour_mode"].astype(str).to_numpy() == run_modes.reindex(parents).astype(str).to_numpy()
        )
        recs += [
            (int(p), k, float(w), sig.get(int(p), ""), bool(d))
            for p, w, d in zip(parents, w19[parents].to_numpy(), drawn)
        ]
    ctx.world, ctx.weights = None, None
    df = pd.DataFrame(recs, columns=["parent", "k", "w", "sig", "drawn"]).sort_values(["parent", "k"], kind="stable")
    rows = []
    for (parent, sig), g in df.groupby(["parent", "sig"], sort=False):
        if not sig:
            continue  # no subtour in these worlds: nothing to weigh
        rows.append((parent, int(g.k.iloc[0]), sum(g.w.tolist()), sum(g.w[~g.drawn].tolist()), bool(g.drawn.any())))
    a = np.array(rows, dtype=object).reshape(-1, 5)
    np.savez(
        shard_dir(out, shard) / CLASSES,
        parent=a[:, 0].astype(np.int64),
        k=a[:, 1].astype(np.int64),
        A=a[:, 2].astype(np.float64),
        A_ex=a[:, 3].astype(np.float64),
        drawn=a[:, 4].astype(bool),
    )
    worlds = df.groupby("parent").k.count().sum()
    return dict(
        kind="classes",
        shard=shard,
        seconds=round(time.perf_counter() - t0, 1),
        parent_worlds=int(worlds),
        forms=int(len(rows)),
    )


def subtour_classes(out, shard):
    """``CLASSES`` of a shard indexed by (parent, k), or None."""
    path = shard_dir(out, shard) / CLASSES
    if not path.exists():
        return None
    z = np.load(path)
    return pd.DataFrame(
        dict(A=z["A"], A_ex=z["A_ex"], drawn=z["drawn"]),
        index=pd.MultiIndex.from_arrays([z["parent"], z["k"]], names=["parent", "k"]),
    )


def class_weights(weight, tours, w23, k, classes, run_modes):
    """The subtours' weights in world (k, j) of the fast run with ``classes``: a subtour weighs, in the first world k
    of its form only, its #23 weight times the #19 weights of its parent over the form (less the drawn world's when it
    takes its drawn mode), else 0.  ``weight`` is changed in place for the subtours only."""
    if not len(w23):
        return weight
    sub = w23.index
    parents = tours.loc[sub, "parent_tour_id"].astype(np.int64).to_numpy()
    row = classes.reindex(pd.MultiIndex.from_arrays([parents, np.full(len(parents), int(k))]))
    rep = row["A"].notna().to_numpy()
    same = tours.loc[sub, "tour_mode"].astype(str).to_numpy() == run_modes.reindex(sub).astype(str).to_numpy()
    ex = rep & row["drawn"].fillna(False).to_numpy(bool) & same
    a = np.where(ex, row["A_ex"].to_numpy(), row["A"].to_numpy())
    weight[sub] = np.where(rep, a, 0.0) * w23.to_numpy()
    return weight


def drawn_pass_task(args):
    """The fast run's drawn worlds of one shard: the run's state after #23 with every tour weighted by the probability
    of its drawn modes (a subtour: times its parent's; the run's own weights, ``KeepPre19``), then #24-#27 and
    stage4's tables: every tour's contribution in the world of its drawn modes."""
    shard, out, counts, phase_b = args
    ctx, plan = _region._W["ctx"], _region._W["plan"]
    t0 = time.perf_counter()
    ctx.population_counts = ctx.model(("population_counts", counts), lambda: _m24.load_population_counts(counts))
    ctx.order, ctx.results, ctx.world, ctx.weights = None, None, None, None
    w19, _, w23 = run_weights(out, shard)
    st = S.EngineState.load(Path(out) / "shards" / shard / "a")
    weight = world_weights(st.table("tours"), w19, w23, 1)
    times = {}
    tabs = _stage4_tables(ctx, plan, shard, st, phase_b, weight, times=times)[0]
    RUN.save_tables(shard_dir(out, shard) / "tables_drawn.npz", tabs)
    return dict(
        kind="drawn",
        shard=shard,
        seconds=round(time.perf_counter() - t0, 1),
        weight=float(weight.sum()),
        households=int(len(st.table("households"))),
        **times,
    )


@_tasks_of_shard("world", 2)
def world_task(args):
    """Worlds (k, 1), (k, 2), ... of one shard: their tables saved, and a record per world.  ``fast``: only the
    households with a tour that has k modes with P > 0 at #19; the tours that take their drawn modes are left to the
    drawn pass (``drawn_pass_task``); #24-#27 run on the households of the other weighted tours (``subset_state``)
    and stage4's tables on those tours (``weighted_tours_only``); and the worlds end at the first j > 1 where no tour
    weighs.  The support check's worlds (variant "support", checked worlds): #19-#23 on every household, then #24-#27
    on the households of the tours at their drawn modes and those tours' tables with weight 1 (the totals
    check's; no weighted tables)."""
    shard, k, out, counts, before23, phase_b, jmax, checks, fast = args[:9]
    variant = args[9] if len(args) > 9 else ""  # "noforms": the forms check, every subtour in every world
    support = variant == "support"  # the support check's worlds: the households of the tours at their drawn modes
    if support and (fast or not checks):
        raise ValueError("stage5: the support check's worlds are checked worlds, not the fast run's")
    ctx, plan = _region._W["ctx"], _region._W["plan"]
    t0 = time.perf_counter()
    d = shard_dir(out, shard) / ("worlds" if not variant else f"worlds_{variant}")
    d.mkdir(parents=True, exist_ok=True)
    ctx.population_counts = ctx.model(("population_counts", counts), lambda: _m24.load_population_counts(counts))
    ctx.order, ctx.results = None, None
    st = S.EngineState.load(shard_dir(out, shard) / "pre19")
    task = dict(kind="world", shard=shard, k=k, households=int(len(st.table("households"))))
    if variant:
        task["variant"] = variant
    if fast:
        # a household none of whose tours has k modes with P > 0 at #19 weighs 0 in every world (k, j)
        _, positive19, _ = run_weights(out, shard)
        tours = st.table("tours")
        hk = np.unique(tours.loc[positive19.reindex(tours.index).to_numpy() >= k, "household_id"].to_numpy(np.int64))
        task["households"] = int(len(hk))
        if not len(hk):
            return dict(task, worlds=[], seconds=round(time.perf_counter() - t0, 1), before23=0.0)
        st = subset_state(st, hk)
    ctx.world, ctx.weights = {19: k}, {}
    kept22 = _kept.take_after22(shard_dir(out, shard), k) if fast and speed.on("share") else None
    if kept22 is None:
        for name in before23:
            st, _ = T.run_step(ctx, st, name)
    else:  # the classes task ran these steps with this world on these households: its tours table and #19's weights
        tours22, ctx.weights[19], ctx.weights[("positive", 19)] = kept22
        st = st.after(before23[0], {"tours": tours22})
        for name in before23[1:]:
            st = st.after(name, {})
    task["before23"] = round(time.perf_counter() - t0, 2)
    w19 = ctx.weights[19]
    records = []
    if checks or fast:
        run_tours = S.EngineState.load(Path(out) / "shards" / shard / "a").table("tours")
        run_modes = run_tours["tour_mode"]
    classes = subtour_classes(out, shard) if fast and variant != "noforms" else None
    if checks:
        run_trips = S.EngineState.load(Path(out) / "shards" / shard / "b").table("trips")
    if not (w19 > 0).any():
        ctx.world, ctx.weights = None, None
        return dict(task, worlds=records, seconds=round(time.perf_counter() - t0, 1))
    after22 = st
    j = 0
    while True:
        j += 1
        t1 = time.perf_counter()
        ctx.world, ctx.results = {19: k, 23: j}, None
        st, _ = T.run_step(ctx, after22, STEP23)
        if fast:
            st = aligned(st, run_tours)
        t23 = round(time.perf_counter() - t1, 2)
        w23 = ctx.weights.get(23, pd.Series(dtype=np.float64))
        if (j > 1 and not (w23 > 0).any()) or (jmax and j > jmax):
            break
        tours = st.table("tours")
        weight = world_weights(tours, w19, w23, j)
        if fast and j > 1 and not (weight > 0).any():
            break  # no subtour has a j-th mode under a parent that weighs: none has a later one either
        point = point_weights(tours, run_modes, weight, w23) if checks else None
        households = None
        if fast:
            weight[drawn_flags(tours, run_modes, w23).to_numpy(bool)] = 0.0
            if classes is not None:
                class_weights(weight, tours, w23, k, classes, run_modes)
        if fast or support:
            # the support check reads the tours at their drawn modes (the rows and totals checks), each in one world:
            # the world goes on with their households, whose other tours sit at their own k-th modes
            on = point if support else weight
            households = np.unique(tours.loc[on.to_numpy() > 0, "household_id"].to_numpy(np.int64))
            if not len(households):
                records.append(
                    dict(
                        k=k,
                        j=j,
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
            st = subset_state(st, households)
            weight = weight.reindex(st.table("tours").index)
            if support:
                point = point.reindex(st.table("tours").index)
        times = {}
        if support:  # the point tables alone, of the tours at their drawn modes; #24-#27 on their whole households
            point_tabs, _, st, sh = _stage4_tables(
                ctx, plan, shard, st, phase_b, point, times=times, tables_weighted=True
            )
            tabs = point_tabs
        else:
            tabs, point_tabs, st, sh = _stage4_tables(
                ctx, plan, shard, st, phase_b, weight, point, times=times, only_weighted=fast
            )
            RUN.save_tables(d / f"w_{k}_{j}.npz", tabs)
        record = dict(
            k=k,
            j=j,
            written=True,
            t23=t23,
            **times,
            tours_weighted=int((weight > 0).sum()),
            weight=float(weight.sum()),
            households=int(len(households)) if households is not None else int(len(st.table("households"))),
            trips=int(len(sh.tour)),
            total=float(sum(float(np.asarray(v[2]).sum()) for v in tabs.values())),
        )
        if checks:
            RUN.save_tables(d / f"p_{k}_{j}.npz", point_tabs)
            ids = point.index[point.to_numpy() > 0]
            record["r4_tours"] = int(len(ids))
            record["r4_trips"], record["r4_trips_differ"], more = same_rows(st.table("trips"), run_trips, ids, True)
            record["r4_choices_differ"] = more["choices_differ"]
            record["r4_float_columns"], record["r4_float_max_relative"] = (
                more["float_columns"],
                more["float_max_relative"],
            )
        record["seconds"] = round(time.perf_counter() - t1, 1)
        records.append(record)
        del sh
        if not len(w23):
            break
    ctx.world, ctx.weights = None, None
    return dict(task, worlds=records, seconds=round(time.perf_counter() - t0, 1))


def _task_record_path(args):
    """Where a finished task's record is kept (``_task``): a run that stopped on a failure resumes without it."""
    shard = args[1]
    if args[0] == "world":
        variant = args[10] if len(args) > 10 else ""
        name = f"task_k{args[2]}.json" if not variant else f"task_k{args[2]}_{variant}.json"
    else:
        name = f"task_{args[0]}.json"
    return shard_dir(args[3] if args[0] == "world" else args[2], shard) / "tasks" / name


def _task(args):
    """A task by its kind -- ("shard", ...), the pool's, or one of a shard's own: ("classes", ...), ("drawn", ...),
    ("world", ...).  Its record is written when it ends, and a task whose record is there is not run again (its tables
    are the files it wrote)."""
    path = _task_record_path(args)
    if path.exists():
        record = json.loads(path.read_text())
        record["resumed"] = True
        return record
    kinds = {"shard": shard_task, "world": world_task, "drawn": drawn_pass_task, "classes": subtour_classes_task}
    run_one = kinds[args[0]]
    record = run_one(args[1:])
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(record))
    tmp.replace(path)
    return record


def add_tables(total, tabs, zones):
    """``tabs`` added into ``total`` ({table: dense zones x zones}), in place."""
    z = int(zones)
    for name, (o, dd, v) in tabs.items():
        dense = total.setdefault(name, np.zeros(z * z))
        np.add.at(dense, np.asarray(o, np.int64) * z + np.asarray(dd, np.int64), np.asarray(v, np.float64))


def _compiled_sum_tables():
    from . import table_sums

    return table_sums.sum_tables


@speed.faster("compile", _compiled_sum_tables)
def sum_tables(paths, zones):
    """The sum of the tables in ``paths``, in their order: per table the cells' values added one after the other as
    ``add_tables`` adds them (np.bincount, the same bits), one table's zones x zones array at a time (a region of 5,922
    zones has 35 million cells per table)."""
    z = int(zones)
    parts = {}
    for path in paths:
        for name, (o, dd, v) in RUN.load_tables(path).items():
            parts.setdefault(name, []).append(
                (np.asarray(o, np.int64) * z + np.asarray(dd, np.int64), np.asarray(v, np.float64))
            )
    out = {}
    for name, items in parts.items():
        dense = np.bincount(
            np.concatenate([i for i, _ in items]), weights=np.concatenate([v for _, v in items]), minlength=z * z
        )
        nz = np.flatnonzero(dense != 0.0)
        out[name] = (nz // z, nz % z, dense[nz].copy())
        del dense
    return out


def sparse(total, zones):
    z = int(zones)
    out = {}
    for name, dense in total.items():
        nz = np.flatnonzero(dense != 0.0)
        out[name] = (nz // z, nz % z, dense[nz].copy())
    return out


def shard_tables(out, shard, records, zones, tasks=()):
    """The shard's tables: its worlds' tables summed in the order (k, j), then the drawn pass's (the fast run);
    SHARD.json."""
    worlds = sorted((r["k"], r["j"]) for r in records if r.get("written"))  # the worlds this run wrote tables for
    paths = [shard_dir(out, shard) / "worlds" / f"w_{k}_{j}.npz" for k, j in worlds]
    drawn = shard_dir(out, shard) / "tables_drawn.npz"
    if drawn.exists():
        paths.append(drawn)
    tabs = sum_tables(paths, zones)
    RUN.save_tables(shard_dir(out, shard) / f"tables_{LEVEL}.npz", tabs)
    r2 = None
    run_file = shard_dir(out, shard) / "tables_stage4_run.npz"
    if run_file.exists():
        point = {}
        for k, j in worlds:
            add_tables(point, RUN.load_tables(shard_dir(out, shard) / "worlds" / f"p_{k}_{j}.npz"), zones)
        reference = {}
        add_tables(reference, RUN.load_tables(run_file), zones)
        names = sorted(set(point) | set(reference))
        z2 = int(zones) ** 2
        diff = max(float(np.abs(point.get(n, np.zeros(z2)) - reference.get(n, np.zeros(z2))).max()) for n in names)
        largest = max(float(np.abs(reference.get(n, np.zeros(z2))).max()) for n in names)
        r2 = dict(
            max_abs_difference=diff,
            largest_cell=largest,
            relative=diff / largest if largest else 0.0,
            bit_identical=all(
                np.array_equal(point.get(n, np.zeros(z2)), reference.get(n, np.zeros(z2))) for n in names
            ),
        )
    record = dict(
        shard=shard,
        level=LEVEL,
        worlds=len(worlds),
        cells=int(sum(len(v[2]) for v in tabs.values())),
        total=float(sum(float(v[2].sum()) for v in tabs.values())),
        seconds=round(sum(t["seconds"] for t in tasks), 1) if tasks else round(sum(r["seconds"] for r in records), 1),
        drawn_pass=next((t for t in tasks if t.get("kind") == "drawn"), None),
        tasks=[{k: v for k, v in t.items() if k != "worlds"} for t in tasks],
        r2_point_worlds_against_stage4=r2,
        r4_trips=int(sum(r.get("r4_trips", 0) for r in records)),
        r4_trips_differ=int(sum(r.get("r4_trips_differ", 0) for r in records)),
        r4_choices_differ=int(sum(r.get("r4_choices_differ", 0) for r in records)),
        r4_float_columns=sorted({c for r in records for c in r.get("r4_float_columns", [])}),
        r4_float_max_relative=max((r.get("r4_float_max_relative") or 0.0 for r in records), default=0.0),
        world_records=sorted(records, key=lambda r: (r["k"], r["j"])),
    )
    (shard_dir(out, shard) / "SHARD.json").write_text(json.dumps(record, indent=1))
    return record


FORMS_LINE = 1e-9  # the float tolerance (of the largest cell): the forms check fails above it
SUPPORT_LINE = 1e-9  # the same tolerance for the support check's totals (``support_check``)


def forms_check(out, shard, records, zones):
    """The shard's tables again with every subtour weighed in every world (the "noforms" worlds and the drawn pass)
    against its tables with the subtour forms: the largest difference of a cell against the largest cell."""
    worlds = sorted((r["k"], r["j"]) for r in records if r.get("written"))
    paths = [shard_dir(out, shard) / "worlds_noforms" / f"w_{k}_{j}.npz" for k, j in worlds]
    drawn = shard_dir(out, shard) / "tables_drawn.npz"
    if drawn.exists():
        paths.append(drawn)
    a = sum_tables(paths, zones)
    b = RUN.load_tables(shard_dir(out, shard) / f"tables_{LEVEL}.npz")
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
        worlds=len(worlds),
        max_abs_difference=diff,
        largest_cell=largest,
        relative=diff / largest if largest else 0.0,
    )


def support_check(out, shard, records, zones):
    """The method's assumption on a shard (module docstring), from its "support" worlds (every tour of world k at its
    k-th mode, on the households of the tours at their drawn modes) and the run's own stage4 tables
    (``tables_stage4_support.npz``): the rows check -- the trips of the tours at their drawn modes, against the run's,
    row for row (choices must be the same; floats are reported: #26's padding moves last bits without any cross read) --
    and the totals check -- the worlds' point tables summed, against the run's own tables, the largest difference of a
    cell against the largest cell."""
    worlds = sorted((r["k"], r["j"]) for r in records if r.get("written"))
    point = {}
    for k, j in worlds:
        add_tables(point, RUN.load_tables(shard_dir(out, shard) / "worlds_support" / f"p_{k}_{j}.npz"), zones)
    reference = {}
    add_tables(reference, RUN.load_tables(shard_dir(out, shard) / "tables_stage4_support.npz"), zones)
    names = sorted(set(point) | set(reference))
    z2 = int(zones) ** 2
    diff = max(
        (float(np.abs(point.get(n, np.zeros(z2)) - reference.get(n, np.zeros(z2))).max()) for n in names), default=0.0
    )
    largest = max((float(np.abs(reference.get(n, np.zeros(z2))).max()) for n in names), default=0.0)
    return dict(
        shard=shard,
        worlds=len(worlds),
        r2=dict(max_abs_difference=diff, largest_cell=largest, relative=diff / largest if largest else 0.0),
        r4_tours=int(sum(r.get("r4_tours", 0) for r in records)),
        r4_trips=int(sum(r.get("r4_trips", 0) for r in records)),
        r4_trips_differ=int(sum(r.get("r4_trips_differ", 0) for r in records)),
        r4_choices_differ=int(sum(r.get("r4_choices_differ", 0) for r in records)),
        r4_float_columns=sorted({c for r in records for c in r.get("r4_float_columns", [])}),
        r4_float_max_relative=max((r.get("r4_float_max_relative") or 0.0 for r in records), default=0.0),
        seconds=round(sum(r.get("seconds", 0.0) for r in records), 1),
    )


def support_failure(check):
    """The reason a model is outside the method (``support_check``'s record), or None."""
    if check["r4_choices_differ"]:
        return (
            f"{check['r4_choices_differ']} of {check['r4_trips']} trips of tours at their drawn modes chose otherwise "
            "when the other tours of their households took other modes"
        )
    if check["r2"]["relative"] > SUPPORT_LINE:
        return (
            f"the worlds with weight 1 on the tours at their drawn modes differ from the run's own tables by "
            f"{check['r2']['relative']:.2e} of the largest cell (line {SUPPORT_LINE:g})"
        )
    return None


def finish_shard(out, shard, results, zones, keep_worlds=False):
    """A shard's record once its tasks have ended (``results``: the drawn pass's and the worlds' records): its tables
    summed (``shard_tables``), the forms check if its "noforms" worlds were run (the record's ``forms_check``; above
    ``FORMS_LINE`` the run stops and says what to do), and its world files removed unless ``keep_worlds``."""
    mine = [r for r in results if not r.get("variant")]
    check = [r for r in results if r.get("variant") == "noforms"]
    support = [r for r in results if r.get("variant") == "support"]
    done, tables = shard_dir(out, shard) / "SHARD.json", shard_dir(out, shard) / f"tables_{LEVEL}.npz"
    if done.exists() and tables.exists() and all(r.get("resumed") for r in results):
        return json.loads(done.read_text())  # summed by an earlier attempt, whose world files are gone
    record = shard_tables(out, shard, [w for r in mine for w in r.get("worlds", [])], zones, mine)
    if check:
        forms = forms_check(out, shard, [w for r in check for w in r.get("worlds", [])], zones)
        record["forms_check"] = forms
        done.write_text(json.dumps(record, indent=1))
        if forms["relative"] > FORMS_LINE:
            raise RuntimeError(
                f"stage5: the subtour forms change {shard}'s tables by {forms['relative']:.2e} of the largest cell "
                f"(line {FORMS_LINE:g}): this model's subtours depend on their parent's mode beyond their own rows; "
                "run with forms off"
            )
    if support:
        record["support_check"] = support_check(out, shard, [w for r in support for w in r.get("worlds", [])], zones)
        done.write_text(json.dumps(record, indent=1))
        why = support_failure(record["support_check"])
        if why:
            raise RuntimeError(
                f"stage5: this model is outside the method on {shard}: {why}.  A step after #19 reads another tour's "
                "mode, so a tour's rows depend on the others' modes and the worlds would not give its expectation"
            )
    if not keep_worlds:
        for sub in ("worlds", "worlds_noforms", "worlds_support"):
            for f in (shard_dir(out, shard) / sub).glob("[wp]_*.npz"):
                f.unlink()
        (shard_dir(out, shard) / "tables_stage4_support.npz").unlink(missing_ok=True)
    _kept.forget(shard_dir(out, shard))
    return record


def shard_task(args):
    """One shard's Stage 5 from its first task to its tables, in one process: the subtour classes (``classes``), the
    drawn pass (``drawn``), the worlds k in order, the forms check's worlds if this is the checked shard (``noforms``),
    the totals check's reference when the checks are on -- each through ``_task``, so each keeps its record and a run
    that stopped resumes after the last that ended -- and then the shard's tables (``finish_shard``).

    Being one process, the shard's tasks share their rows (``share``: a mode of ``engine.memo.sharing``): the worlds
    run the same steps on rows that mostly come back with the inputs they had in an earlier world, and such a row is
    computed once."""
    (
        shard,
        out,
        counts,
        before23,
        phase_b,
        ks,
        jmax,
        checks,
        fast,
        classes,
        drawn,
        noforms,
        keep_worlds,
        zones,
        share,
    ) = args[:15]
    support = bool(args[15]) if len(args) > 15 else False
    t0 = time.perf_counter()

    def world(k, *variant):
        if variant == ("support",):  # every tour of world k at its k-th mode: the totals and rows checks
            return _task(("world", shard, k, out, counts, before23, phase_b, jmax, True, False, "support"))
        return _task(("world", shard, k, out, counts, before23, phase_b, jmax, checks, fast) + variant)

    with _memo.sharing(share) as memo:
        classes_record = _task(("classes", shard, out, counts, before23, ks)) if classes else None
        results = [_task(("drawn", shard, out, counts, phase_b))] if drawn else []
        results += [world(k) for k in ks]
        if noforms:  # the forms check: the same worlds again with every subtour weighed in every world
            results += [world(k, "noforms") for k in ks]
        if support:  # the support check: the worlds as the checks run makes them, and the totals check's reference
            results += [world(k, "support") for k in ks]
            drawn_task((shard, out, counts, phase_b, "stage4", "support"))
        if checks:  # the totals check's reference: the run's own stage4 tables
            drawn_task((shard, out, counts, phase_b))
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


def single_task(args):
    """One of a shard's tasks as a pool task of its own (a run with few shards for each worker): (the sharing's mode,
    the task) -> (the task's record, the sharing's counts).  The task shares its own rows: a world task's worlds j and
    their second wave of samples."""
    share, task = args
    with _memo.sharing(share) as memo:
        record = _task(task)
        return record, (memo.report() if memo is not None else dict(mode="off"))


def sharing_summary(share, reports):
    """The pool tasks' sharing (``engine.memo.Memo.report``) added up for LEVEL.json: per entry and in all, the calls,
    the rows, the rows taken from the store (``hits``) or from an earlier row of their call (``repeats``), the rows
    computed, the calls not shared and why, the rows verified."""
    counts = ("calls", "rows", "hits", "repeats", "computed", "not_shared", "verified")
    entries = {}
    for report in reports:
        if not report or report.get("mode", "off") == "off":
            continue
        for entry, s in report.get("entries", {}).items():
            total = entries.setdefault(entry, dict({c: 0 for c in counts}, reasons={}))
            for c in counts:
                total[c] += s[c]
            for reason, n in s["reasons"].items():
                total["reasons"][reason] = total["reasons"].get(reason, 0) + n
    out = dict(mode=share, entries=entries)
    out.update({c: int(sum(e[c] for e in entries.values())) for c in counts})
    return out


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
    share="on",
    pool_tasks=None,
    support=True,
):
    """A run of ``plan`` with Stage 5: the engine to the end of phase b (keeping the state before #19), the worlds of
    every shard, then the run's outputs as for the other levels.  ``ks``: only these worlds k (a check of a few worlds
    against the prototype); default every k up to the number of tour modes.  ``jmax``: no world j above it (the same
    kind of check).  ``checks``: the totals check (the worlds with point weights add up to stage4's tables of the run)
    and the rows check (a tour that takes its drawn modes has the run's trips, row for row) on every shard (they need
    every world to hold every tour: not with ``fast``).  ``fast``: the fast run of the module's description, the same
    tables with less work.  ``world_shards``: the engine on every shard, the worlds on these only, and no region's
    tables (a measure of the time and memory per shard on a large region).

    ``pool_tasks``: what a task of the pool is.  "shard" -- a shard (``shard_task``): the process that ran its worlds
    sums its tables and then removes its world files (``keep_worlds`` keeps them), so a large region holds the world
    files of as many shards as there are workers.  "task" -- each of a shard's tasks; the starting process sums a
    shard's tables when its last task ends.  Default: "shard" when the run has at least ``SHARDS_PER_WORKER`` shards
    for each worker, else "task": with few shards a task per shard leaves workers idle behind the longest one (the
    first, which also runs the forms check).

    ``share``: whether what one pool task runs shares the rows it computes (``engine.memo``): "on" -- it does, and
    the run's first shard computes every such row again without sharing and stops the run if one differs in any bit
    (the standing check that the keys hold every input); "verify" -- every shard does that; "off" -- nothing is
    shared.  The tables are the same in all three, and whatever the pool's tasks are.  With ``speed``'s share
    mechanism off, "off" whatever is asked.

    ``support`` (with ``fast``, every world): the run's first shard checks the method's assumption (module
    docstring) by its worlds made as the checks run makes them, with the rows and totals checks (``support_check``); a
    model outside it stops the run with the reason.  The tables do not change.  Returns LEVEL.json's record."""
    if share not in _memo.MODES:
        raise ValueError(f"stage5: share is one of {_memo.MODES}, not {share!r}")
    if not speed.on("share"):
        share = "off"  # the one switch (``atgraph.engine.speed``): the plain code alone
    if pool_tasks not in (None, "shard", "task"):
        raise ValueError(f'stage5: pool_tasks is "shard" or "task", not {pool_tasks!r}')
    if checks and fast:
        raise ValueError("stage5: the totals and rows checks are made on the worlds as a whole, not with fast")
    from . import level as _level

    out = Path(out)
    wall0 = time.time()
    keep = KeepPre19(out)
    engine_run = _region.Run(
        plan, out, workers, list(cpus), list(shards), None, "b", log=log, hooks={"a": keep}, output=output
    )
    engine = engine_run.run()
    before23, phase_b = steps_of(plan["configs"])
    model = engine_run.ctx.model(("tour_mode_choice",), lambda: _tmc_model(engine_run.ctx))
    ks_given = bool(ks)
    ks = list(ks) if ks else list(range(1, len(model.alternatives) + 1))
    counts = str(out / "sync" / "COUNTS.npz")
    names = [s["name"] for s in engine_run.shards]
    if world_shards:
        names = [s for s in names if s in set(world_shards)]
    if pool_tasks is None:
        pool_tasks = "shard" if len(names) >= SHARDS_PER_WORKER * max(int(workers), 1) else "task"
    use_forms = fast and forms and not ks_given
    drawn = fast and not ks_given
    check_shard = names[0] if use_forms and check_forms and names else None  # the forms check: its worlds twice
    support_shard = names[0] if fast and support and not ks_given and names else None  # the support check
    zones = RUN.zone_count(out, names[0])
    modes = {s: "verify" if share == "on" and s == names[0] else share for s in names}
    ctx_args = (plan, {}, engine_run.use_shadow_pricing, None)
    results, pre_results, shard_records, reports = [], [], {}, []
    t0 = time.time()
    with Workers(workers, _region._init_worker, ctx_args, cpus=list(cpus)) as pool:
        if pool_tasks == "shard":
            tasks = [
                (
                    "shard",
                    s,
                    str(out),
                    counts,
                    before23,
                    phase_b,
                    ks,
                    jmax,
                    checks,
                    fast,
                    use_forms,
                    drawn,
                    s == check_shard,
                    keep_worlds,
                    zones,
                    modes[s],
                    s == support_shard,
                )
                for s in names
            ]
            log(f"worlds: 0/{len(tasks)} shards")
            done = {}
            for r in pool.each(_task, tasks):
                done[r["shard"]] = r
                log(
                    f"worlds: {len(done)}/{len(tasks)} shards (shard {r['shard']}: {r['record']['worlds']} worlds, "
                    f"{r['seconds']:.0f} s)"
                )
            shard_records = {s: done[s]["record"] for s in names}
            results = [t for s in names for t in done[s]["tasks"]]
            pre_results = [done[s]["classes"] for s in names if done[s]["classes"]]
            reports = [done[s].get("sharing") for s in names]
        else:
            # by groups of as many shards as there are workers, the worlds k in order within a group, so that a
            # shard's last task is not far behind its first and its world files do not wait long for its sum
            group = max(int(workers), 1)
            tasks = []
            for g in range(0, len(names), group):
                block = names[g : g + group]
                tasks += [("drawn", s, str(out), counts, phase_b) for s in block] if drawn else []
                tasks += [
                    ("world", s, k, str(out), counts, before23, phase_b, jmax, checks, fast) for k in ks for s in block
                ]
            if check_shard is not None:  # the forms check's worlds, after the shard's own
                first = [t for t in tasks if t[1] == check_shard and t[0] == "world"]
                at = max(tasks.index(t) for t in first) + 1
                tasks[at:at] = [t + ("noforms",) for t in first]
            if support_shard is not None:  # the support check's worlds, after the shard's others
                at = max(i for i, t in enumerate(tasks) if t[1] == support_shard) + 1
                tasks[at:at] = [
                    ("world", support_shard, k, str(out), counts, before23, phase_b, jmax, True, False, "support")
                    for k in ks
                ]
            pre = [("classes", s, str(out), counts, before23, ks) for s in names] if use_forms else []
            for r, report in pool.each(single_task, [(modes[t[1]], t) for t in pre]):
                pre_results.append(r)
                reports.append(report)
                so_far = f"{len(pre_results)}/{len(pre)}"
                log(f"subtour classes: {so_far} shards (shard {r['shard']}: {r.get('forms')} forms)")
            log(f"worlds: 0/{len(tasks)} tasks")
            pending = {s: sum(1 for t in tasks if t[1] == s) for s in names}
            for r, report in pool.each(single_task, [(modes[t[1]], t) for t in tasks]):
                results.append(r)
                reports.append(report)
                what = f"k {r['k']}: {len(r['worlds'])} worlds" if r["kind"] == "world" else "the drawn modes"
                log(f"worlds: {len(results)}/{len(tasks)} tasks (shard {r['shard']}, {what})")
                pending[r["shard"]] -= 1
                if not checks and not pending[r["shard"]] and r["shard"] != support_shard:
                    mine = [x for x in results if x["shard"] == r["shard"]]
                    shard_records[r["shard"]] = finish_shard(out, r["shard"], mine, zones, keep_worlds)
            if checks:
                for r in pool.each(drawn_task, [(s, str(out), counts, phase_b) for s in names]):
                    log(f"checks: the run's own stage4 tables of {r['shard']}")
            if support_shard is not None:
                for r in pool.each(drawn_task, [(support_shard, str(out), counts, phase_b, "stage4", "support")]):
                    log(f"support check: the run's own stage4 tables of {r['shard']}")
            for s in names:
                if s not in shard_records:
                    shard_records[s] = finish_shard(out, s, [x for x in results if x["shard"] == s], zones, keep_worlds)
            shard_records = {s: shard_records[s] for s in names}
    worlds_seconds = round(time.time() - t0, 1)
    forms_record = next((r["forms_check"] for r in shard_records.values() if r.get("forms_check")), None)
    if forms_record:
        log(f"subtour forms check on {check_shard}: {forms_record['relative']:.2e} of the largest cell")
    support_record = next((r["support_check"] for r in shard_records.values() if r.get("support_check")), None)
    if support_record:
        log(
            f"support check on {support_shard}: rows {support_record['r4_trips']:,} trips, "
            f"{support_record['r4_choices_differ']} choices differ; "
            f"totals {support_record['r2']['relative']:.2e} of the largest cell"
        )
    sharing = sharing_summary(share, reports)
    if sharing["rows"]:
        log(
            f"sharing: {sharing['hits'] + sharing['repeats']:,} of {sharing['rows']:,} rows taken from rows computed "
            f"before; {sharing['verified']:,} computed again and compared"
        )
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
        worlds_seconds=worlds_seconds,
        world_task_seconds=round(sum(r["seconds"] for r in results), 1),
        forms_check_seconds=round(sum(r["seconds"] for r in results if r.get("variant") == "noforms"), 1),
        support_check=support_record,
        support_check_seconds=round(sum(r["seconds"] for r in results if r.get("variant") == "support"), 1),
        classes_seconds=round(sum(r.get("seconds", 0.0) for r in pre_results), 1),
        forms=bool(use_forms),
        forms_check=forms_record,
        pool_tasks=pool_tasks,
        sharing=sharing,
        ks=ks,
        jmax=jmax,
        fast=fast,
        checks=dict(
            r2={s: r["r2_point_worlds_against_stage4"] for s, r in shard_records.items()},
            r4_trips=int(sum(r["r4_trips"] for r in shard_records.values())),
            r4_trips_differ=int(sum(r["r4_trips_differ"] for r in shard_records.values())),
            r4_choices_differ=int(sum(r["r4_choices_differ"] for r in shard_records.values())),
            r4_float_columns=sorted({c for r in shard_records.values() for c in r["r4_float_columns"]}),
            r4_float_max_relative=max(r["r4_float_max_relative"] for r in shard_records.values()),
        )
        if checks
        else None,
    )
    record.update(part, wall_seconds=round(time.time() - wall0, 1), status="SAMPLE" if world_shards else "COMPLETED")
    (out / "LEVEL.json").write_text(json.dumps(record, indent=1))
    return record


def _tmc_model(ctx):
    from atgraph.engine.steps import tour_mode_choice as m19

    return m19.Model(ctx.configs_obj())
