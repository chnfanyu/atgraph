"""The whole-population couplings of a sharded run.

ActivitySim runs the region in one process.  Three of ARC's steps see more than a household: the location models' shadow
prices (every chooser's choice in the iteration), #24's population counts (each household's shopping and maintenance
tours, looked up by person id), and #28's pattern order (the region's tours with stops, sorted at once by an unstable
sort).  A sharded run computes them between phases from every shard's state.  These functions are the computations; the
run layer reads the states and writes the files.

* Shadow prices: ActivitySim's ctramp method (``abm/tables/shadow_pricing.py``: ``ShadowPriceCalculator``,
  ``update_shadow_prices``, ``check_fit``), the pandas operations in ActivitySim's order, so the prices are the same
  doubles.
* Population counts: each shard's ``stop_frequency.count_tables`` (household id -> count), joined; households are
  disjoint across shards.
* Pattern order: ``trip_scheduling_choice``'s own pieces on the region's tours with stops (index order), sorted by tour
  id with pandas' default sort as ActivitySim sorts its one chunk; each pattern's position within its tour and the
  region's widest tour (ActivitySim pads every tour of the chunk to it).  Each shard gets its tours' rows in the
  region's row order (``shard_orders``: one stable partition of the 145 million rows, not one scan per shard).  An
  ActivitySim run made with chunking sorted each chunk of #28's tours by itself: given the tours of its chunks before
  the last (``leading``), the order is each chunk's own, with a ``chunk`` column.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .. import config as _cfg
from ..steps import stop_frequency as _m24
from ..steps import trip_scheduling_choice as _m28


def need(condition, message):
    if not condition:
        raise ValueError(message)


# ---------------------------------------------------------------- shadow prices (ActivitySim's ctramp method)

MODELS = (("school", 4, "school_location"), ("workplace", 5, "workplace_location"))
# ShadowPriceSettings defaults of ActivitySim 1.5.1 (abm/tables/shadow_pricing.py)
ACTIVITYSIM_DEFAULTS = dict(
    LOAD_SAVED_SHADOW_PRICES=True,
    MAX_ITERATIONS=5,
    MAX_ITERATIONS_SAVED=1,
    SIZE_THRESHOLD=10,
    PERCENT_TOLERANCE=5,
    FAIL_THRESHOLD=10,
    SHADOW_PRICE_METHOD="ctramp",
    DAMPING_FACTOR=1,
    SCALE_SIZE_TABLE=False,
    WRITE_ITERATION_CHOICES=False,
)


def shadow_settings(configs, data_dirs=(), use=True):
    """The run's shadow-pricing settings as ActivitySim uses them; refuses what the engine does not do.  Per model:
    step, ordinal, segments, segment and choice columns, the modeled-size table, saved prices, iterations.

    ``use`` False (the run's switch is off, ``run.region.Run.shadow_switch``): as in ActivitySim, shadow_pricing.yaml is
    not read, no saved prices are loaded and each model runs one iteration, whose size terms carry the adjustment 1
    (``starting_prices``)."""
    c = _cfg.Configs(configs)
    settings = dict(ACTIVITYSIM_DEFAULTS)
    if use:
        settings.update(c.settings("shadow_pricing.yaml"))
        need(
            settings["SHADOW_PRICE_METHOD"] == "ctramp",
            f"shadow price method {settings['SHADOW_PRICE_METHOD']!r}: only ActivitySim's ctramp method is implemented",
        )
        need(
            not settings["SCALE_SIZE_TABLE"],
            "SCALE_SIZE_TABLE: True is not implemented (ActivitySim's default False is)",
        )
        need(not settings["WRITE_ITERATION_CHOICES"], "WRITE_ITERATION_CHOICES is not implemented")
        listed = settings.get("shadow_pricing_models") or {}
        need(
            listed == {model: step for model, _, step in MODELS},
            f"shadow_pricing_models must be school and workplace as in ARC, not {listed}",
        )
    models = {}
    for model, ordinal, step in MODELS:
        ms = c.settings(f"{step}.yaml")
        saved = None
        name = ms.get("SAVED_SHADOW_PRICE_TABLE_NAME")
        if use and settings["LOAD_SAVED_SHADOW_PRICES"] and name:
            found = [Path(d) / name for d in data_dirs if (Path(d) / name).is_file()]
            saved = str(found[0]) if found else None
        models[model] = dict(
            step=step,
            ordinal=ordinal,
            segments=dict(ms["SEGMENT_IDS"]),
            segment_column=ms["CHOOSER_SEGMENT_COLUMN_NAME"],
            choice_column=ms["DEST_CHOICE_COLUMN_NAME"],
            modeled_size_table=ms.get("MODELED_SIZE_TABLE"),
            saved_prices=saved,
            max_iterations=int(settings["MAX_ITERATIONS_SAVED"] if saved else settings["MAX_ITERATIONS"]) if use else 1,
        )
    return dict(settings=settings, models=models, use_shadow_pricing=bool(use))


def starting_prices(model_info, desired):
    """Iteration 1's prices: the saved table, read as ActivitySim reads it, or 1.0 everywhere (ctramp's cold start)."""
    if model_info["saved_prices"]:
        prices = pd.read_csv(model_info["saved_prices"], index_col=0)
        need(
            prices.index.equals(desired.index) and set(prices.columns) == set(desired.columns),
            "saved shadow prices do not cover the size table's zones and segments",
        )
        return prices
    return pd.DataFrame(data=1.0, columns=desired.columns, index=desired.index)


def _same_shape(first, *others):
    for other in others:
        need(
            other.index.equals(first.index) and list(other.columns) == list(first.columns),
            "tables must share zones and segment columns",
        )


def total_modeled(tables, desired):
    """The whole population's modeled size: the shards' own tables (``MODELED_SIZE_TABLE``) summed, as int."""
    total = None
    for t in tables:
        t = t.reindex(columns=list(desired.columns))
        _same_shape(desired, t)
        total = t if total is None else total + t
    return total.astype(int)


def update(prices, desired, modeled, damping):
    """The next iteration's prices (``update_shadow_prices``, ctramp); a zone nobody chose keeps its price."""
    need(0 < damping <= 1, "DAMPING_FACTOR must be in (0, 1]")
    _same_shape(prices, desired, modeled)
    new_scale_factor = desired / modeled
    damped_scale_factor = 1 + (new_scale_factor - 1) * damping
    new_prices = prices * damped_scale_factor
    return new_prices.where(modeled > 0, prices)


def check_fit(desired, modeled, *, size_threshold, percent_tolerance, fail_threshold):
    """ActivitySim's convergence test (``check_fit``, ctramp): ``converged``, ``total_fails``, ``max_fail`` and, per
    segment, ``num_fail``, ``max_abs_diff``, ``max_rel_diff``."""
    _same_shape(desired, modeled)
    abs_diff = (desired - modeled).abs()
    rel_diff = abs_diff / modeled
    rel_diff = rel_diff.where(desired >= size_threshold, 0)  # zones where desired_size < threshold
    rel_diff = rel_diff.where(rel_diff > (percent_tolerance / 100.0), 0)  # zones where rel_diff < percent_tolerance
    total_fails = int((rel_diff > 0).values.sum())
    max_fail = (fail_threshold / 100.0) * int(np.prod(desired.shape))
    return dict(
        converged=bool(total_fails <= max_fail),
        total_fails=total_fails,
        max_fail=max_fail,
        num_fail=(rel_diff > 0).sum(),
        max_abs_diff=abs_diff.max(),
        max_rel_diff=rel_diff.max(),
    )


# ---------------------------------------------------------------- #24's population counts


def population_counts(parts):
    """The whole population's counts from each shard's ``stop_frequency.count_tables``: per variable, household id ->
    count, sorted by household id (``stop_frequency.load_population_counts``'s form)."""
    out = {}
    for _, _, key in _m24.POPULATION_VARIABLES:
        index = np.concatenate([p[key].index.to_numpy(dtype=np.int64) for p in parts])
        values = np.concatenate([p[key].to_numpy(dtype=np.int64) for p in parts])
        need(len(np.unique(index)) == len(index), f"population counts: households repeat across shards ({key})")
        need(not len(values) or values.min() >= 1, f"population counts: a zero count ({key})")
        order = np.argsort(index, kind="stable")
        out[key] = pd.Series(values[order], index=pd.Index(index[order], name="household_id"))
    return out


# ---------------------------------------------------------------- #28's pattern order


def tour_structure(tours, trips):
    """What #28's order needs of one state after #27: per tour its household, duration (int8, as ActivitySim casts it)
    and whether it has outbound and inbound stops (a leg with two or more trips)."""
    out = tours[["household_id", "duration"]].copy()
    for label, mask in (("outbound", trips["outbound"]), ("inbound", ~trips["outbound"])):
        counts = trips.loc[mask].groupby("tour_id").size().reindex(out.index)
        need(not counts.isna().any() and (counts >= 1).all(), "#28 needs both legs of every tour")
        out[f"has_{label}_stops"] = counts >= 2
    duration = out["duration"].astype(np.int8)
    need((duration.astype(out["duration"].dtype) == out["duration"]).all(), "a tour duration outside int8")
    out["duration"] = duration
    return out


def _chunks(index, leading):
    """The tours of each #28 chunk, in index order: the chunks of ``leading`` (tour ids; each tour has stops here and
    is in one chunk), then the tours with stops in none of them."""
    taken = np.zeros(len(index), dtype=bool)
    out = []
    for k, ids in enumerate(leading, 1):
        ids = np.asarray(ids, dtype=np.int64)
        pos = index.get_indexer(ids)
        need(len(ids) > 0 and bool((pos >= 0).all()), f"#28 order: chunk {k} names tours without stops in this run")
        need(len(np.unique(pos)) == len(pos) and not taken[pos].any(), f"#28 order: chunk {k} repeats a tour")
        taken[pos] = True
        out.append(index[np.sort(pos)])
    if not taken.all():
        out.append(index[~taken])
    return out


def _chunk_order(tours):
    """One chunk's order: its patterns (``generate_schedule_alternatives``) sorted by tour id with pandas' default
    sort, each pattern's position within its tour and the chunk's widest tour.  Columns as arrays."""
    schedules = _m28.generate_schedule_alternatives(tours).sort_index()
    tour_id = schedules.index.to_numpy(np.int64)
    starts = np.flatnonzero(np.r_[True, tour_id[1:] != tour_id[:-1]])  # the sort keeps each tour's rows together
    need(len(starts) == len(tours), "#28 order: a tour's patterns are apart after the sort")
    counts = np.diff(np.r_[starts, len(tour_id)])
    columns = {"tour_id": tour_id, "position": np.arange(len(tour_id)) - np.repeat(starts, counts)}
    for c in _m28.ORDER_COLUMNS:
        if c not in columns and c != "width":
            columns[c] = schedules[c].to_numpy()
    columns["width"] = np.full(len(tour_id), int(counts.max()), dtype=np.int64)
    return columns


def pattern_order(structures, leading=()):
    """The region's #28 pattern order from every shard's ``tour_structure``: the tours with stops in index order,
    their patterns (``generate_schedule_alternatives``) sorted by tour id with pandas' default sort, each pattern's
    position within its tour and the region's widest tour.  Columns: ``trip_scheduling_choice.ORDER_COLUMNS``.
    A tour's patterns are distinct by construction (each duration's are ``np.unique``'s rows) and #28 checks every
    shard's against ActivitySim's own generation, so no region-wide check of repeats is made here.

    ``leading``: the tour ids of each chunk ActivitySim sorted before its last one, when the run is compared with an
    ActivitySim run made with chunking: every chunk is generated, numbered, sorted and padded by itself, the tours with
    stops in none of ``leading`` being the last chunk, and the order gets a ``chunk`` column (0, 1, ...).  Without
    ``leading`` the region is one chunk, as ActivitySim runs it with chunking disabled."""
    tours = pd.concat(structures, verify_integrity=True)
    indirect = tours[tours[_m28.HAS_OB] | tours[_m28.HAS_IB]].sort_index()
    if indirect.empty:
        return pd.DataFrame(columns=list(_m28.ORDER_COLUMNS)), dict(indirect_tours=0, alternatives=0, width=0)
    if not len(leading):
        columns = _chunk_order(indirect)
        order = pd.DataFrame({c: columns[c] for c in _m28.ORDER_COLUMNS})
        return order, dict(
            indirect_tours=int(len(indirect)), alternatives=int(len(order)), width=int(columns["width"][0])
        )
    parts = [_chunk_order(indirect.loc[ids]) for ids in _chunks(indirect.index, leading)]
    report = [
        dict(tours=int(len(np.unique(p["tour_id"]))), alternatives=int(len(p["tour_id"])), width=int(p["width"][0]))
        for p in parts
    ]
    for k, p in enumerate(parts):
        p[_m28.CHUNK] = np.full(len(p["tour_id"]), k, dtype=np.int64)
    order = pd.DataFrame(
        {
            c: np.concatenate([p.pop(c) for p in parts])  # a column at a time: 145 million rows
            for c in _m28.ORDER_COLUMNS + (_m28.CHUNK,)
        }
    )
    return order, dict(
        indirect_tours=int(len(indirect)),
        alternatives=int(len(order)),
        width=max(r["width"] for r in report),
        chunks=report,
    )


def shard_orders(order, structures):
    """(shard, rows) for every shard of ``structures`` (shard -> its ``tour_structure``): the rows of the region's
    order for the shard's tours, in the region's row order, by one stable partition of the order's rows."""
    names = list(structures)
    ids = np.concatenate([structures[n].index.to_numpy(np.int64) for n in names])
    owner = np.repeat(np.arange(len(names)), [len(structures[n]) for n in names])
    sorter = np.argsort(ids, kind="stable")
    tid = order["tour_id"].to_numpy(np.int64)
    hit = sorter[np.minimum(np.searchsorted(ids, tid, sorter=sorter), len(ids) - 1)]
    need(bool((ids[hit] == tid).all()), "#28 order: a tour of the order is in no shard")
    shard_of_row = owner[hit]
    perm = np.argsort(shard_of_row, kind="stable")
    bounds = np.searchsorted(shard_of_row[perm], np.arange(len(names) + 1))
    for i, n in enumerate(names):
        yield n, order.iloc[perm[bounds[i] : bounds[i + 1]]]
