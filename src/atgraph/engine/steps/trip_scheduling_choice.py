"""#28 trip_scheduling_choice, following ActivitySim 1.5.1 ``trip_scheduling_choice`` with the step's
PREPROCESSOR applied.  As released, 1.5.1 looks this step's preprocessor up under the lower-case name and so does
not run the one the configuration names; the reference runs name it with a one-line change
(``atgraph.verification.reference``), and the engine follows the reference.

Scope: no ``alts_preprocessor`` (refused, not ignored); no estimation and no tracing; the tours choose in one chunk,
as ActivitySim's do with chunking disabled.

ActivitySim's steps:
1. The tours' stops: per tour the outbound and the inbound trips less one (``num_outbound_stops``,
   ``num_inbound_stops``), the origin of the last outbound trip (``last_outbound_stop``) and the destination of the
   first inbound trip (``last_inbound_stop``).
2. The PREPROCESSOR on the tours (DF ``tours``; tables persons, trips; locals ``orig_col_name`` origin,
   ``dest_col_name`` destination, ``timeframe`` timeless_directional and the skims od (origin to destination), do
   (destination to origin), obib (last outbound stop to last inbound stop), pointed at the tours).
3. ``run_trip_scheduling_choice``: the duration as int8; whether a tour has outbound and inbound stops; its number
   of alternatives (1 without stops, duration + 1 with stops one way, ``generate_alternative_sizes`` with stops both
   ways); a tour without stops gets its duration as the main leg and no stop durations; the tours with stops, in
   index order, choose among their patterns (``generate_schedule_alternatives``: every split of the duration into
   main leg, outbound and inbound stop durations, the stopless leg's 0 for one-way stops; numbered 1..n in the
   order of the concatenation, then sorted by tour id with pandas' default, unstable, sort) by
   ``interaction_sample_simulate`` (the spec's stage_one column as read, float64; one uniform per tour; padded to
   the widest tour of the chunk; here the long table's rows as a grid of one column, ``sampling.simulate_cells``
   with ``long_rows``: a tour's patterns fill about 4% of the widest tour's 1,176); the chosen pattern's durations go
   into the tours (``DataFrame.update``), the three durations become int8, the temporary columns go.

The pattern order: ActivitySim sorts the chosen tours of a chunk at once, and its unstable sort orders a tour's patterns
by the whole chunk's array; a run without chunking has one chunk (chunk_size 0), so the order, and the padded
width, are the region's.  A shard cannot compute them: the runner computes them once for the region and hands each
shard its rows (``order``: tour id, position, schedule id, the three durations, the batch width); the step checks
that each tour's patterns are ActivitySim's.  ``order=None`` computes them
from the tours given (right when they are the whole chunk).  An order with a ``chunk`` column is that of an ActivitySim
run made with chunking (``run.sync.pattern_order``'s ``leading``): the tours of each chunk choose by themselves, among
their chunk's patterns, padded to their chunk's width, as ActivitySim's loop over the chunks does.

Definitions marked ``Adapted from ActivitySim`` are copied or adapted from its source; see ``THIRD_PARTY_NOTICES.md``.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .. import config as _config
from .. import expressions as _expr
from .. import sampling as _sampling
from ..random import Channel
from ..tables import plain, plain_tables

STEP = "trip_scheduling_choice"
TABLES = ("tours", "trips", "persons")
SCHEDULE_ID = "schedule_id"
DURATION, MAIN, IB, OB = "duration", "main_leg_duration", "inbound_duration", "outbound_duration"
NUM_OB, NUM_IB, HAS_OB, HAS_IB = "num_outbound_stops", "num_inbound_stops", "has_outbound_stops", "has_inbound_stops"
LAST_OB, FIRST_IB, NUM_ALTS = "last_outbound_stop", "last_inbound_stop", "num_alts"
TEMP_COLS = [NUM_OB, LAST_OB, NUM_IB, FIRST_IB, NUM_ALTS]
NUM_TOUR_LEGS = 3
ORDER_COLUMNS = ("tour_id", "position", SCHEDULE_ID, MAIN, OB, IB, "width")
CHUNK = "chunk"  # an order of several chunks has this column too (0, 1, ...)


class Model:
    """The configuration of #28, read once."""

    def __init__(self, configs):
        s = dict(configs.settings("trip_scheduling_choice.yaml"))
        unknown = set(s) - {"PREPROCESSOR", "alts_preprocessor", "SPECIFICATION", "compute_settings"}
        if unknown:
            raise _config.ConfigError(f"trip_scheduling_choice.yaml: unknown settings {sorted(unknown)}")
        if s.get("alts_preprocessor"):
            raise NotImplementedError("trip_scheduling_choice: alts_preprocessor is not supported yet")
        self.settings = s
        pre = s.get("PREPROCESSOR") or []
        pre = pre if isinstance(pre, list) else [pre]
        self.preprocessors = [
            (configs.assignment_spec(p["SPEC"]), list(p.get("TABLES") or []), p.get("DF", "df")) for p in pre
        ]
        spec = configs.model_spec(s["SPECIFICATION"])[["stage_one"]]  # ActivitySim's get_spec_for_segment
        self.spec = spec[spec.iloc[:, 0] != 0]
        if not len(self.spec):
            raise _config.ConfigError("trip_scheduling_choice: an empty stage_one spec")
        self.tables = tuple(dict.fromkeys(TABLES + tuple(t for _, ts, _ in self.preprocessors for t in ts)))
        self.global_constants = configs.global_constants()
        self.numexpr = _expr.NUMPY  # the reference runs' arithmetic: numpy


@dataclass
class Batch:
    """The tours with stops (one chunk): what the referees compare."""

    tours: pd.Index
    alternatives: pd.DataFrame  # the patterns in ActivitySim's order (index: tour id; schedule ids)
    simulate: dict
    choices: pd.Series  # chosen schedule ids
    width: int


@dataclass
class Result:
    batches: list
    tours: pd.DataFrame
    offsets: dict
    timing: dict = field(default_factory=dict)


# -------------------------------------------------- ActivitySim's pattern generation (abm.models.util.trip, ...)


# Adapted from ActivitySim 1.5.1: activitysim/abm/models/util/trip.py (BSD-3-Clause).
def generate_alternative_sizes(max_duration, max_trips):
    """ActivitySim's ``generate_alternative_sizes``."""

    def np_shift(xs, n, fill_zero=True):
        if n >= 0:
            shift_array = np.concatenate((np.full(n, np.nan), xs[:-n]))
        else:
            shift_array = np.concatenate((xs[-n:], np.full(-n, np.nan)))
        return np.nan_to_num(shift_array, np.nan).astype(int) if fill_zero else shift_array

    levels = np.empty([max_trips, max_duration + max_trips])
    levels[0] = np.arange(1, max_duration + max_trips + 1)
    for level in np.arange(1, max_trips):
        levels[level] = np_shift(np.cumsum(np_shift(levels[level - 1], 1)), -1, fill_zero=False)
    return levels[:, : max_duration + 1].astype(int)


# Adapted from ActivitySim 1.5.1: activitysim/abm/models/util/trip.py (BSD-3-Clause).
def get_time_windows(residual, level):
    """ActivitySim's ``get_time_windows``."""
    ranges = []
    for a in np.arange(residual + 1):
        if level > 1:
            windows = get_time_windows(residual - a, level - 1)
            width_dim = len(windows.shape) - 1
            ranges.append(np.vstack([np.repeat(a, windows.shape[width_dim]), windows]))
        else:
            return np.arange(residual + 1)
    return np.concatenate(ranges, axis=1)


# Adapted from ActivitySim 1.5.1: activitysim/abm/models/trip_scheduling_choice.py (BSD-3-Clause).
def _pattern_index_and_arrays(tour_indexes, durations, one_way=True):
    """ActivitySim's ``get_pattern_index_and_arrays``.  ActivitySim recomputes a duration's windows for every tour;
    within one call they depend only on the duration (the windows array is the call's), so each duration's are computed
    once and repeated: the same arrays in the same order (the region's order has 3.25 million tours)."""
    max_columns = 2 if one_way else 3
    time_windows = get_time_windows(np.max(durations), max_columns)
    sums = time_windows.sum(axis=0)
    known, patterns, pattern_sizes = {}, [], []
    for duration in durations:
        possible = known.get(duration)
        if possible is None:
            possible = time_windows[:max_columns, np.where(sums == duration)[0]]
            possible = known[duration] = np.unique(possible, axis=1).transpose()
        patterns.append(possible)
        pattern_sizes.append(possible.shape[0])
    indexes = np.repeat(tour_indexes, pattern_sizes)
    patterns = np.concatenate(patterns)
    return indexes, patterns, pattern_sizes


# Adapted from ActivitySim 1.5.1: activitysim/abm/models/trip_scheduling_choice.py (BSD-3-Clause).
def generate_schedule_alternatives(tours):
    """ActivitySim's ``generate_schedule_alternatives``: no-stop, one-way and two-way patterns concatenated (columns
    sorted), numbered 1..n in that order; the caller sorts them by tour id (ActivitySim: ``.sort_index()``)."""
    parts = []
    stop_pattern = tours[HAS_OB].astype(int) + tours[HAS_IB].astype(int)
    none_ = tours[stop_pattern == 0]
    if not none_.empty:
        alts = none_[[DURATION]].rename(columns={DURATION: MAIN})
        alts[[IB, OB]] = 0
        parts.append(alts.astype(int))
    one = tours[stop_pattern == 1]
    if not one.empty:
        indexes, patterns, sizes = _pattern_index_and_arrays(one.index, one[DURATION], one_way=True)
        direction = np.repeat(one[HAS_OB], sizes)
        inbound = np.where(direction == 0, patterns[:, 1], 0)
        outbound = np.where(direction == 1, patterns[:, 1], 0)
        p = pd.DataFrame(
            index=indexes, data=np.column_stack((patterns[:, 0], outbound, inbound)), columns=[MAIN, OB, IB]
        )
        p.index.name = tours.index.name
        parts.append(p)
    two = tours[stop_pattern > 1]
    if not two.empty:
        indexes, patterns, _ = _pattern_index_and_arrays(two.index, two[DURATION], one_way=False)
        p = pd.DataFrame(index=indexes, data=patterns, columns=[MAIN, OB, IB])
        p.index.name = tours.index.name
        parts.append(p)
    schedules = pd.concat(parts, sort=True)
    schedules[SCHEDULE_ID] = np.arange(1, schedules.shape[0] + 1)
    return schedules


def _schedules_from_order(choosers, order):
    """The synchronized patterns of ``choosers`` (index order) in ActivitySim's order, checked against ActivitySim's:
    per chunk of the order (one without a ``chunk`` column) its tours, their patterns and the chunk's width."""
    missing = [c for c in ORDER_COLUMNS if c not in order.columns]
    if missing:
        raise ValueError(f"#28 order: columns {missing} missing")
    o = order[order.tour_id.isin(choosers.index)]
    if len(o) != len(order):
        raise ValueError("#28 order: rows for tours that do not choose here")
    if not pd.Index(o.tour_id.unique()).sort_values().equals(choosers.index.sort_values()):
        raise ValueError("#28 order: the tours with stops and the order's tours differ")
    o = o.sort_values(["tour_id", "position"], kind="stable")
    pos = o.groupby("tour_id").cumcount().to_numpy()
    if not (pos == o.position.to_numpy()).all():
        raise ValueError("#28 order: positions are not 0..n-1 within each tour")
    schedules = pd.DataFrame(
        {
            IB: o[IB].to_numpy(np.int64),
            MAIN: o[MAIN].to_numpy(np.int64),
            OB: o[OB].to_numpy(np.int64),
            SCHEDULE_ID: o[SCHEDULE_ID].to_numpy(np.int64),
        },
        index=pd.Index(o.tour_id.to_numpy(np.int64), name=choosers.index.name),
    )
    reference = generate_schedule_alternatives(choosers)
    key = [MAIN, OB, IB]

    def canon(df):
        d = df[key].reset_index()
        d.columns = ["tour_id"] + key
        return d.sort_values(["tour_id"] + key, kind="stable").to_numpy(np.int64)

    if not np.array_equal(canon(reference), canon(schedules)):
        raise ValueError("#28 order: a tour's patterns differ from ActivitySim's")
    chunk = o[CHUNK].to_numpy(np.int64) if CHUNK in o.columns else np.zeros(len(o), dtype=np.int64)
    width = o.width.to_numpy(np.int64)
    out, tours, numbers = [], 0, np.unique(chunk)
    for k in numbers:
        rows = chunk == k
        part = schedules if len(numbers) == 1 else schedules[rows]
        widths = np.unique(width[rows])
        if len(widths) != 1:
            raise ValueError("#28 order: more than one batch width")
        if not part[SCHEDULE_ID].is_unique:
            raise ValueError("#28 order: schedule ids repeat")
        members = choosers if len(numbers) == 1 else choosers.loc[part.index.unique()]
        tours += len(members)
        out.append((members, part, int(widths[0])))
    if tours != len(choosers):
        raise ValueError("#28 order: a tour's patterns are in two chunks")
    return out


# -------------------------------------------------- the step


def run(model, tables, skim_dict, order=None, base_seed=0):
    t_start = time.perf_counter()
    timing = dict(preprocessor=0.0, patterns=0.0, simulate=0.0)
    tables = plain_tables(tables)
    trips = tables["trips"]
    tours = tables["tours"].copy()
    outbound = trips[trips["outbound"]]
    inbound = trips[~trips["outbound"]]
    last_ob = trips.loc[outbound.groupby("tour_id")["trip_num"].idxmax()]
    first_ib = trips.loc[inbound.groupby("tour_id")["trip_num"].idxmin()]
    tours[NUM_OB] = outbound.groupby("tour_id").size().reindex(tours.index) - 1
    tours[NUM_IB] = inbound.groupby("tour_id").size().reindex(tours.index) - 1
    tours[LAST_OB] = last_ob[["tour_id", "origin"]].set_index("tour_id").reindex(tours.index)
    tours[FIRST_IB] = first_ib[["tour_id", "destination"]].set_index("tour_id").reindex(tours.index)
    skims = {
        "od_skims": skim_dict.wrap("origin", "destination"),
        "do_skims": skim_dict.wrap("destination", "origin"),
        "obib_skims": skim_dict.wrap(LAST_OB, FIRST_IB),
    }
    locals_dict = {"orig_col_name": "origin", "dest_col_name": "destination", "timeframe": "timeless_directional"}
    locals_dict.update(skims)
    if model.preprocessors:  # ActivitySim's annotate_preprocessors, as the baseline patched it
        t0 = time.perf_counter()
        _expr.set_targets(tours, skims)
        env = dict(_expr.local_utilities(model.global_constants))
        env.update(locals_dict)
        env["skim_dict"] = skim_dict
        with _expr.numexpr_threshold(model.numexpr):
            for pre_spec, table_names, alias in model.preprocessors:
                helpers = {t: plain(tables[t]) for t in table_names}
                results = _expr.compute_columns(tours, pre_spec.copy(), helpers, env, df_alias=alias)
                _expr.assign_in_place(tours, results)
        timing["preprocessor"] += time.perf_counter() - t0
    # ActivitySim's run_trip_scheduling_choice
    tours[DURATION] = tours[DURATION].astype(np.int8)
    tours[HAS_OB] = tours[NUM_OB] >= 1
    tours[HAS_IB] = tours[NUM_IB] >= 1
    alt_sizes = generate_alternative_sizes(tours[DURATION].max(), NUM_TOUR_LEGS)
    tours[NUM_ALTS] = 1
    tours.loc[tours[HAS_OB] != tours[HAS_IB], NUM_ALTS] = tours[DURATION] + 1
    both = tours[HAS_OB] & tours[HAS_IB]
    tours.loc[both, NUM_ALTS] = pd.Series(
        alt_sizes[1, tours[DURATION].to_numpy()], index=tours.index
    )  # ActivitySim: apply
    none_ = ~tours[HAS_OB] & ~tours[HAS_IB]
    tours.loc[none_, MAIN] = tours[DURATION]
    tours.loc[none_, [IB, OB]] = 0
    indirect = tours.loc[tours[HAS_OB] | tours[HAS_IB]]
    batches = []
    channel = Channel("tours", STEP, base_seed)
    if len(indirect) > 0:
        indirect = indirect.sort_index()
        t0 = time.perf_counter()
        if order is None:
            chunks = [(indirect, generate_schedule_alternatives(indirect).sort_index(), None)]
        else:
            chunks = _schedules_from_order(indirect, order)
        timing["patterns"] += time.perf_counter() - t0
        for choosers, schedules, width in chunks:  # ActivitySim's loop over the chunks: one when chunking is off
            if int(choosers[NUM_ALTS].sum()) != len(schedules):
                raise ValueError("trip_scheduling_choice: the patterns and the alternative counts differ")
            t0 = time.perf_counter()
            with _expr.numexpr_threshold(model.numexpr):
                choices, _, details = _sampling.simulate_cells(
                    choosers,
                    schedules,
                    model.spec,
                    SCHEDULE_ID,
                    channel,
                    locals_d=locals_dict,
                    skims=skims,
                    want_logsums=False,
                    padded_count=width,
                    allow_zero_probs=False,
                    zero_prob_choice_val=-999,
                    long_rows=True,
                )
            timing["simulate"] += time.perf_counter() - t0
            chosen = schedules[schedules[SCHEDULE_ID].isin(choices)]
            if len(chosen.index) != len(choosers.index):
                raise ValueError("trip_scheduling_choice: not one chosen pattern per tour")
            tours.update(chosen[[MAIN, OB, IB]])
            batches.append(
                Batch(choosers.index, schedules, details, choices, int(np.asarray(details["utilities"]).shape[1]))
            )
    tours[[MAIN, OB, IB]] = tours[[MAIN, OB, IB]].astype(np.int8)
    tours = tours.drop(columns=TEMP_COLS)
    timing["step"] = time.perf_counter() - t_start
    return Result(batches, tours, dict(channel.offsets), timing)
