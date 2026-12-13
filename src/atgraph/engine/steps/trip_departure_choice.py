"""#29 trip_departure_choice, following ActivitySim 1.5.1 ``activitysim.abm.models.trip_departure_choice``.

Scope: no ``alts_preprocessor`` and no ``annotate_trips`` or ``annotate_tours`` (each refused, not ignored); no
estimation and no tracing; the side trips are one chunk.

First and last trips of each tour leg get their departure from the tour's start, end and leg durations.
Each leg with intermediate stops chooses one pattern of stop durations (every split of the leg duration
over its side trips) by a multinomial logit whose utility is the sum, over the leg's side trips, of the
spec evaluated for that trip at that stop duration; a side trip's departure is the running sum of the
stop durations along its leg.

The functions below keep ActivitySim's structure and its pandas operations, because the pattern order
(string-sorted pattern ids), the row order of each merge and pandas' group sums are part of the result.  The
spec's utilities, which ActivitySim evaluates on the long table of side trips and stop durations, come from the padded
trip-by-duration grid (``_long_utilities``; bit for bit the long table's, in its row order).
Changes that leave values unchanged: tour-leg ids are computed column-wise instead of with a row-wise
``DataFrame.apply``; the side trips are one chunk (as with ``chunk_size: 0``); the
random numbers, expressions and skims come from the engine.  ActivitySim details kept as they are: the first
spec row compares the stop duration with ``outbound_duration`` on both directions; a single-trip outbound
leg departs at start + outbound duration (the last-trip rule overwrites the first-trip rule); tour-leg ids
use 10**9 although the step computes a power of ten from the largest tour id (it is never used).

Definitions marked ``Adapted from ActivitySim`` are copied or adapted from its source; see ``THIRD_PARTY_NOTICES.md``.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .. import expressions as _expr
from .. import grid as _grid
from .. import interaction as _interaction
from .. import logit as _logit
from .. import sampling as _sampling
from ..random import Channel
from ..tables import plain, plain_tables, simple_table_join

STEP = "trip_departure_choice"
# Adapted from ActivitySim 1.5.1: activitysim/abm/models/trip_departure_choice.py (BSD-3-Clause).
MAIN_LEG_DURATION = "main_leg_duration"
IB_DURATION = "inbound_duration"
OB_DURATION = "outbound_duration"
TOUR_ID = "tour_id"
TRIP_ID = "trip_id"
TOUR_LEG_ID = "tour_leg_id"
PATTERN_ID = "pattern_id"
TRIP_DURATION = "trip_duration"
STOP_TIME_DURATION = "stop_time_duration"
TRIP_NUM = "trip_num"
TRIP_COUNT = "trip_count"
OUTBOUND = "outbound"
MAX_TOUR_ID = int(1e9)


class Model:
    """The configuration of #29, read once."""

    def __init__(self, configs, settings_file="trip_departure_choice.yaml"):
        s = configs.settings(settings_file)
        unknown = set(s) - {"PREPROCESSOR", "alts_preprocessor", "SPECIFICATION", "CONSTANTS", "compute_settings"}
        if unknown:
            raise NotImplementedError(f"{settings_file}: settings {sorted(unknown)} are not supported yet")
        if s.get("alts_preprocessor"):
            raise NotImplementedError("trip_departure_choice: alts_preprocessor is not supported yet")
        if s.get("annotate_trips") or s.get("annotate_tours"):
            raise NotImplementedError("trip_departure_choice: annotations are not supported yet")
        self.settings = s
        self.spec = configs.model_spec(s.get("SPECIFICATION", "trip_departure_choice.csv"))
        self.constants = dict(s.get("CONSTANTS") or {})
        pre = s.get("PREPROCESSOR")
        self.preprocessor = None
        if pre:
            self.preprocessor = (
                configs.assignment_spec(pre["SPEC"]),
                list(pre.get("TABLES") or []),
                pre.get("DF", "df"),
            )
        self.global_constants = configs.global_constants()


@dataclass
class Leg:
    """One tour leg's choice: pattern ids in ActivitySim's order, utilities, probabilities, the draw."""

    patterns: list
    utilities: np.ndarray
    probabilities: np.ndarray
    rand: float
    position: int


@dataclass
class Result:
    depart: pd.Series
    trips: pd.DataFrame
    legs: dict  # tour_leg_id -> Leg (legs with side trips only)
    tour_legs: pd.Index  # every tour leg (the ``tour_legs`` channel's rows)
    patterns: pd.DataFrame  # ``build_patterns`` of each direction (inbound, then outbound), reset
    timing: dict = field(default_factory=dict)


def tour_leg_ids(tour_id, outbound):
    """``generate_tour_leg_id`` column-wise: tour_id + 10**9 (outbound) or + 2 * 10**9 (inbound)."""
    t = np.asarray(tour_id, dtype=np.int64)
    return t + np.where(np.asarray(outbound, dtype=bool), MAX_TOUR_ID, 2 * MAX_TOUR_ID).astype(np.int64)


# Adapted from ActivitySim 1.5.1: activitysim/abm/models/trip_departure_choice.py (BSD-3-Clause).
def get_tour_legs(trips):
    tour_legs = trips.groupby([TOUR_ID, OUTBOUND], as_index=False)[TRIP_NUM].max()
    tour_legs[TOUR_LEG_ID] = tour_leg_ids(tour_legs[TOUR_ID], tour_legs[OUTBOUND])
    return tour_legs.set_index(TOUR_LEG_ID)


# Adapted from ActivitySim 1.5.1: activitysim/abm/models/util/trip.py (BSD-3-Clause).
def get_time_windows(residual, level):
    """``activitysim.abm.models.util.trip.get_time_windows``."""
    ranges = []
    for a in np.arange(residual + 1):
        if level > 1:
            windows = get_time_windows(residual - a, level - 1)
            width_dim = len(windows.shape) - 1
            ranges.append(np.vstack([np.repeat(a, windows.shape[width_dim]), windows]))
        else:
            return np.arange(residual + 1)
    return np.concatenate(ranges, axis=1)


# Adapted from ActivitySim 1.5.1: activitysim/abm/models/trip_departure_choice.py (BSD-3-Clause).
def generate_alternatives(trips, alternative_col_name):
    legs = trips[trips[TRIP_COUNT] > 1]
    leg_alts = None
    durations = np.where(legs[OUTBOUND], legs[OB_DURATION], legs[IB_DURATION])
    if len(durations) > 0:
        leg_alts = pd.Series(
            np.concatenate([np.arange(0, duration + 1) for duration in durations]),
            np.repeat(legs.index, durations + 1),
            name=alternative_col_name,
        ).to_frame()
    single_trips = trips[trips[TRIP_COUNT] == 1]
    single_alts = None
    durations = np.where(single_trips[OUTBOUND], single_trips[OB_DURATION], single_trips[IB_DURATION])
    if len(durations) > 0:
        single_alts = pd.Series(durations, single_trips.index, name=alternative_col_name).to_frame()
    if not legs.empty and not single_trips.empty:
        return pd.concat([leg_alts, single_alts])
    return leg_alts if not legs.empty else single_alts


# Adapted from ActivitySim 1.5.1: activitysim/abm/models/trip_departure_choice.py (BSD-3-Clause).
def build_patterns(trips, time_windows):
    tours = trips.groupby([TOUR_ID])[[TRIP_DURATION, TRIP_COUNT]].first()
    duration_and_counts = tours[[TRIP_DURATION, TRIP_COUNT]].values
    max_trip_count = trips[TRIP_COUNT].max() - 1
    patterns, pattern_sizes = [], []
    for duration, trip_count in duration_and_counts:
        possible_windows = time_windows[
            : trip_count - 1, np.where(time_windows[: trip_count - 1].sum(axis=0) == duration)[0]
        ]
        possible_windows = np.unique(possible_windows, axis=1).transpose()
        filler = np.full((possible_windows.shape[0], max_trip_count), np.nan)
        filler[: possible_windows.shape[0], : possible_windows.shape[1]] = possible_windows
        patterns.append(filler)
        pattern_sizes.append(filler.shape[0])
    patterns = np.concatenate(patterns)
    pattern_names = ["_".join("%0.0f" % x for x in y[~np.isnan(y)]) for y in patterns]
    indexes = np.repeat(tours.index, pattern_sizes)
    assert patterns.shape[0] == len(indexes)
    patterns = pd.DataFrame(index=indexes, data=patterns)
    patterns.index.name = tours.index.name
    patterns[PATTERN_ID] = pattern_names
    patterns = patterns.melt(
        id_vars=PATTERN_ID, value_name=STOP_TIME_DURATION, var_name=TRIP_NUM, ignore_index=False
    ).reset_index()
    patterns = patterns[~patterns[STOP_TIME_DURATION].isnull()].copy()
    patterns[TRIP_NUM] = patterns[TRIP_NUM] + 1
    patterns[STOP_TIME_DURATION] = patterns[STOP_TIME_DURATION].astype(int)
    patterns = pd.merge(patterns, trips.reset_index()[[TOUR_ID, TRIP_ID, TRIP_NUM, OUTBOUND]], on=[TOUR_ID, TRIP_NUM])
    patterns.index = pd.Index(tour_leg_ids(patterns[TOUR_ID], patterns[OUTBOUND]), name=TOUR_LEG_ID)
    return patterns


# Adapted from ActivitySim 1.5.1: activitysim/abm/models/trip_departure_choice.py (BSD-3-Clause).
def get_spec_for_segment(omnibus_spec, segment):
    spec = omnibus_spec[[segment]]
    spec = spec[spec.iloc[:, 0] != 0]
    assert spec.shape[0] > 0
    return spec


def _long_utilities(spec, trip_segment, alternatives, starts=None):
    """ActivitySim's utilities of the long table ``alternatives.join(trip_segment, rsuffix="_chooser")`` (each side
    trip's stop durations, the alternatives' rows in their order), on the padded trip-by-duration grid (``grid``, bit
    for bit the long table's): one ``utility`` per row of the long table, in its order and on its index.  ``starts``
    (the expect package): ``grid.utilities``' accumulators, one ``utility`` frame per start value (a list)."""
    used = _interaction.drop_unused_columns(trip_segment, spec, None)
    ids, cells, valid, _, _ = _sampling.pad_sample(alternatives)
    used = used.loc[ids]
    columns = _grid.Columns(used, None, cells, m=valid.shape[1])
    n, width = len(used), valid.shape[1]
    k = 1 if starts is None else len(starts)
    Us = [np.empty((n, width)) for _ in range(k)]
    step = max(1, _grid.BLOCK_ELEMENTS // max(width, 1))
    for a in range(0, n, step):
        b = min(a + step, n)
        got = _grid.utilities(spec, columns.rows(a, b), None, {}, frame=used.iloc[a:b], starts=starts)
        for U, g in zip(Us, [got] if starts is None else got):
            U[a:b] = g
    frames = [pd.DataFrame({"utility": U[valid]}, index=alternatives.index) for U in Us]
    return frames[0] if starts is None else frames


# Adapted from ActivitySim 1.5.1: activitysim/abm/models/trip_departure_choice.py (BSD-3-Clause).
def choose_tour_leg_pattern(trip_segment, patterns, spec, channel, legs_out):
    alternatives = generate_alternatives(trip_segment, STOP_TIME_DURATION).sort_index()
    if len(spec.columns) > 1:
        raise ValueError("spec must have only one column")
    assert alternatives.index.name == trip_segment.index.name
    interaction_utilities = _long_utilities(spec, trip_segment, alternatives)
    interaction_utilities = pd.concat([alternatives[STOP_TIME_DURATION], interaction_utilities], axis=1)
    interaction_utilities = pd.merge(
        interaction_utilities.reset_index(),
        patterns[patterns[TRIP_ID].isin(interaction_utilities.index)],
        on=[TRIP_ID, STOP_TIME_DURATION],
        how="left",
    )
    interaction_utilities = interaction_utilities.groupby([TOUR_ID, OUTBOUND, PATTERN_ID], as_index=False)[
        ["utility"]
    ].sum()
    interaction_utilities[TOUR_LEG_ID] = tour_leg_ids(interaction_utilities[TOUR_ID], interaction_utilities[OUTBOUND])
    tour_choosers = interaction_utilities.set_index(TOUR_LEG_ID)
    interaction_utilities = tour_choosers[["utility"]].copy()
    sample_counts = interaction_utilities.groupby(interaction_utilities.index).size().values
    max_sample_count = sample_counts.max()
    last_row_offsets = sample_counts.cumsum()
    first_row_offsets = np.insert(last_row_offsets[:-1], 0, 0)
    inserts = np.repeat(last_row_offsets, max_sample_count - sample_counts)
    padded_utilities = np.insert(interaction_utilities.utility.values, inserts, -999)
    padded_utilities = padded_utilities.reshape(-1, max_sample_count)
    utilities_df = pd.DataFrame(padded_utilities, index=tour_choosers.index.unique())
    probs = _logit.utils_to_probs(utilities_df)
    bad = np.abs(probs.sum(axis=1) - 1) > 0.001
    if bad.any():
        raise ValueError(f"{int(bad.sum())} tour legs have probabilities that do not sum to one")
    rands = channel.random_for_rows(utilities_df.index.to_numpy(), 1)[:, 0]
    positions = _logit.make_choices(probs, rands)
    assert positions.max() < max_sample_count
    choices = tour_choosers[PATTERN_ID].take(positions + first_row_offsets)
    names = tour_choosers[PATTERN_ID].to_numpy()
    for i, leg in enumerate(utilities_df.index.to_numpy()):
        a, n = first_row_offsets[i], sample_counts[i]
        legs_out[int(leg)] = Leg(
            list(names[a : a + n]), padded_utilities[i], probs[i], float(rands[i]), int(positions[i])
        )
    return choices


# Adapted from ActivitySim 1.5.1: activitysim/abm/models/trip_departure_choice.py (BSD-3-Clause).
def apply_stage_two_model(omnibus_spec, trips, channel, legs_out, patterns_out):
    if not trips.index.is_monotonic_increasing:
        trips = trips.sort_index()
    trips[TRIP_DURATION] = np.where(trips[OUTBOUND], trips[OB_DURATION], trips[IB_DURATION])
    trips["depart"] = -1
    trips.loc[(trips["trip_num"] == 1) & (trips[OUTBOUND]), "depart"] = trips["start"]
    trips.loc[(trips["trip_num"] == 1) & (~trips[OUTBOUND]), "depart"] = trips["end"] - trips[IB_DURATION]
    trips.loc[(trips["trip_count"] == trips["trip_num"]) & (trips[OUTBOUND]), "depart"] = (
        trips["start"] + trips[OB_DURATION]
    )
    trips.loc[(trips["trip_count"] == trips["trip_num"]) & (~trips[OUTBOUND]), "depart"] = trips["end"]
    side_trips = trips[(trips["trip_num"] != 1) & (trips["trip_count"] != trips["trip_num"])]
    if side_trips.empty:
        return trips["depart"].astype(int)
    time_windows = get_time_windows(side_trips[TRIP_DURATION].max(), side_trips[TRIP_COUNT].max() - 1)
    trip_list = []
    for is_outbound, trip_segment in side_trips.groupby(OUTBOUND):
        direction = OUTBOUND if is_outbound else "inbound"
        spec = get_spec_for_segment(omnibus_spec, direction)
        patterns = build_patterns(trip_segment, time_windows)
        patterns_out.append(patterns.reset_index())
        choices = choose_tour_leg_pattern(trip_segment, patterns, spec, channel, legs_out)
        choices = pd.merge(choices.reset_index(), patterns.reset_index(), on=[TOUR_LEG_ID, PATTERN_ID], how="left")
        trip_list.append(choices[["trip_id", "stop_time_duration"]].copy())
    trip_list = pd.concat(trip_list, sort=True).set_index("trip_id")
    trips["stop_time_duration"] = 0
    trips.update(trip_list)
    trips.loc[trips["trip_num"] == 1, "stop_time_duration"] = trips["depart"]
    trips["stop_time_duration"] = trips.groupby(["tour_id", "outbound"])["stop_time_duration"].cumsum()
    trips.loc[trips["trip_num"] != trips["trip_count"], "depart"] = trips["stop_time_duration"]
    return trips["depart"].astype(int)


def trips_merged(model, tables, skim_dict):
    """The trips with their tours' columns (``simple_table_join``) and the preprocessor's (od and do skims, the model's
    CONSTANTS): the table the step's legs choose on.  The expectation layer evaluates the spec on its side trips at
    every stop duration (``atgraph.expect.base``)."""
    merged = simple_table_join(tables["trips"], tables["tours"], "tour_id")
    if model.preprocessor:
        spec, table_names, alias = model.preprocessor
        od = skim_dict.wrap("origin", "destination")
        do = skim_dict.wrap("destination", "origin")
        _expr.set_targets(merged, [od, do])
        locals_d = dict(model.constants)
        locals_d.update(od_skims=od, do_skims=do)
        env = _expr.local_utilities(model.global_constants)
        env.update(locals_d)
        env["skim_dict"] = skim_dict
        helpers = {t: plain(tables[t]) for t in table_names}
        results = _expr.compute_columns(merged, spec.copy(), helpers, env, df_alias=alias)
        _expr.assign_in_place(merged, results)
    return merged


def run(model, tables, skim_dict, base_seed=0):
    """The whole step on a state's tables; returns the trips table with ``depart`` and the legs' choices."""
    t0 = time.perf_counter()
    tables = plain_tables({k: tables[k] for k in ("trips", "tours")})
    trips = tables["trips"]
    if "depart" in trips:
        raise ValueError("trips already have depart")
    merged = trips_merged(model, tables, skim_dict)
    tour_legs = get_tour_legs(merged)
    channel = Channel("tour_legs", STEP, base_seed)
    t1 = time.perf_counter()
    legs, patterns = {}, []
    choices = apply_stage_two_model(model.spec, merged, channel, legs, patterns)
    trips_df = pd.concat([trips, choices], axis=1)
    if len(trips_df) != len(trips) or trips_df["depart"].isnull().any():
        raise ValueError("trip_departure_choice left trips without a departure")
    patterns = pd.concat(patterns, ignore_index=True) if patterns else pd.DataFrame()
    return Result(
        trips_df["depart"],
        trips_df,
        legs,
        tour_legs.index,
        patterns,
        dict(preprocessor=t1 - t0, choice=time.perf_counter() - t1),
    )
