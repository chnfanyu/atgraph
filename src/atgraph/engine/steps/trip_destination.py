"""#26 trip_destination, following ActivitySim 1.5.1 (``abm.models.trip_destination``: ``run_trip_destination``,
``choose_trip_destination``, ``destination_sample``, ``compute_logsums``, ``compute_ood_logsums``,
``trip_destination_simulate``, ``SkimHotel``; ``abm.tables.size_terms``; ``core.skim_dictionary.DataFrameMatrix``).

Scope: one-zone systems (no presampling), no school-escort trips, no estimation, no tracing, no sample table, no
alternatives preprocessors, CLEANUP off (each is refused, not ignored).

The trips are sorted by id; ``next_trip_id`` is the following trip of the same leg (0 after the last).  The
intermediate trips (``trip_num < trip_count``) are chosen in ascending ``trip_num``; for each number:
1. the trips of that number get the settings' preprocessor (DF trips; TABLES; locals ``network_los`` for
   ``skim_time_period_label``, ``size_terms`` and CONSTANTS): among others ``trip_period`` (string labels, which
   ``assign_in_place`` makes categorical and ActivitySim's skim dictionary leaves so) and ``tour_leg_dest``;
2. per ``primary_purpose`` (category order, observed): the sample, ``interaction_sample`` over every zone with the
   purpose's SAMPLE_SPEC column (float64 values: ActivitySim reads the spec without coefficients) and zero probabilities
   allowed, its utilities on the trip-by-zone grid (``grid``; bit for bit the long table's) -- trips without a viable
   zone get no sample and drop out; the logsums, trip mode choice logsums twice on the sample joined with the trips
   and ``tours_merged`` (TOURS_MERGED_CHOOSER_COLUMNS less the redundant ones): origin to stop (``od_logsum``) and
   stop to the leg's destination (``dp_logsum``), the second on the table the first's preprocessor changed, as
   ActivitySim does, on the padded trip-by-sample grid (``trip_mode_choice.leg_logsums_grid``); the choice,
   ``interaction_sample_simulate`` with the purpose's SPEC column, zero probabilities allowed (the trip takes -1
   and drops out), padded to the largest sample of the batch, the logsums kept, on the same grid
   (``sampling.simulate_cells``);
3. trips without a destination are flagged ``failed`` with destination -1, the next trip starting from their origin;
   the chosen destinations and logsums are assigned, and each becomes the next trip's origin.
All pandas arithmetic stays in numpy (``expressions.NUMPY``), as in the ActivitySim reference runs.

Definitions marked ``Adapted from ActivitySim`` are copied or adapted from its source; see ``THIRD_PARTY_NOTICES.md``.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .. import config as _config
from .. import expressions as _expr
from .. import grid as _grid
from .. import memo as _memo
from .. import sampling as _sampling
from .. import speed
from ..los import TimePeriods
from ..random import Channel
from ..tables import persons_merged, plain, plain_tables, tours_merged
from . import trip_mode_choice as _trip_mode
from .tour_destination import size_terms_table, spec_for_segment, tour_destination_size_terms

STEP = "trip_destination"
TABLES = ("trips", "tours", "persons", "households", "land_use", "accessibility")
NO_DESTINATION = -1
_REFUSED = (
    "alts_preprocessor_sample",
    "alts_preprocessor_simulate",
    "ESTIMATION_SAMPLE_SIZE",
    "fail_some_trips_for_testing",
)


# Adapted from ActivitySim 1.5.1: activitysim/core/skim_dictionary.py (BSD-3-Clause).
class SizeTermMatrix:
    """``DataFrameMatrix``: the size-term table as a 2-D array indexed by zone id and purpose name."""

    def __init__(self, df):
        self.df = df
        self.data = df.values
        ids = np.asarray(df.index, dtype=np.int64)
        self._order = np.argsort(ids, kind="stable")
        self._sorted = ids[self._order]
        self.cols_to_indexes = {k: v for v, k in enumerate(df.columns)}

    def memo_key(self):
        """The table by content, as an input of a kept result (``memo``)."""
        key = getattr(self, "_memo_key", None)
        if key is None:
            key = self._memo_key = _memo.frame_digest(self.df)
        return key

    def get_rows(self, row_ids):
        z = np.asarray(row_ids, dtype=np.int64)
        i = np.minimum(np.searchsorted(self._sorted, z), len(self._sorted) - 1)
        if not (self._sorted[i] == z).all():
            raise KeyError(f"DataFrameMatrix: {int((self._sorted[i] != z).sum())} row ids not in the table")
        return self._order[i]

    def get_cols(self, col_ids):
        return np.vectorize(self.cols_to_indexes.get)(col_ids)

    def get(self, row_ids, col_ids):
        result = self.data[self.get_rows(np.asanyarray(row_ids)), self.get_cols(col_ids)]
        if isinstance(row_ids, pd.Series):
            result = pd.Series(result, index=row_ids.index)
        return result


class NetworkLOS:
    """What the preprocessor asks of ``network_los``: ``skim_time_period_label`` (string labels unless asked for
    categories, as ActivitySim's skim dictionary gives them to this step)."""

    def __init__(self, periods):
        self.periods = periods

    def skim_time_period_label(self, time_period, fillna=None, as_cat=False, broadcast_to=None):
        if fillna is not None or broadcast_to is not None or np.isscalar(time_period):
            raise NotImplementedError("skim_time_period_label: only arrays without fillna are supported yet")
        return self.periods.label(time_period, as_cat=as_cat)


class Model:
    """The configuration of #26, read once."""

    def __init__(self, configs, settings_file="trip_destination.yaml"):
        s = dict(configs.settings(settings_file))
        for key in _REFUSED:
            if s.get(key):
                raise NotImplementedError(f"{settings_file}: {key} is not supported yet")
        if s.get("CLEANUP"):
            raise NotImplementedError(f"{settings_file}: CLEANUP is not supported yet")
        self.settings = s
        self.sample_size = int(s["SAMPLE_SIZE"])
        self.alt_dest = s.get("ALT_DEST_COL_NAME", "dest_taz")
        self.trip_origin = s.get("TRIP_ORIGIN", "origin")
        self.primary_origin = s.get("PRIMARY_ORIGIN", "origin")
        self.primary_dest = s.get("PRIMARY_DEST", "tour_leg_dest")
        self.logsum_column = s.get("DEST_CHOICE_LOGSUM_COLUMN_NAME")
        self.constants = dict(s.get("CONSTANTS") or {})
        pre = s.get("preprocessor") or []
        pre = pre if isinstance(pre, list) else [pre]
        self.preprocessors = [
            (configs.assignment_spec(p["SPEC"]), list(p.get("TABLES") or []), p.get("DF", "df")) for p in pre
        ]
        sample_spec, spec = configs.model_spec(s["SAMPLE_SPEC"]), configs.model_spec(s["SPEC"])
        self.purposes = [c for c in spec.columns]
        if s.get("COEFFICIENTS"):  # ActivitySim's spec_for_segment applies coefficients only when named
            coefficients = configs.model_coefficients(s)
            self.sample_specs = {
                g: _config.eval_coefficients(spec_for_segment(sample_spec, g), coefficients) for g in self.purposes
            }
            self.specs = {g: _config.eval_coefficients(spec_for_segment(spec, g), coefficients) for g in self.purposes}
        else:
            self.sample_specs = {g: spec_for_segment(sample_spec, g) for g in self.purposes}
            self.specs = {g: spec_for_segment(spec, g) for g in self.purposes}
        self.size_terms = size_terms_table(configs)
        self.mode = _trip_mode.Model(configs, s["LOGSUM_SETTINGS"]) if s.get("LOGSUM_SETTINGS") else None
        redundant = set(s.get("REDUNDANT_TOURS_MERGED_CHOOSER_COLUMNS") or [])
        self.tours_columns = [c for c in (self.mode.tours_columns if self.mode else []) if c not in redundant]
        if self.primary_dest in self.tours_columns:
            raise _config.ConfigError("PRIMARY_DEST is a tours_merged chooser column")
        self.global_constants = configs.global_constants()
        self.network_los = NetworkLOS(TimePeriods.from_configs(configs))
        self.padded_count = None  # ActivitySim pads each batch to its largest sample
        self.numexpr = _expr.NUMPY  # the reference runs' arithmetic: numpy
        self.keep_probabilities = False  # each Batch keeps its sample's probabilities when asked


@dataclass
class Batch:
    """One trip number and primary purpose: the unit the comparisons read."""

    trip_num: int
    purpose: str
    trips: pd.Index  # the batch's trips (before any drop)
    sample: pd.DataFrame  # with od_logsum and dp_logsum
    probabilities: np.ndarray  # sample stage, kept trips (None unless the model keeps them)
    rands: np.ndarray
    draws: np.ndarray
    kept: pd.Index  # trips with a sample
    simulate: dict
    choices: pd.Series  # NO_DESTINATION for the trips the choice failed
    logsums: pd.Series | None


@dataclass
class Result:
    batches: list
    trips: pd.DataFrame
    timing: dict = field(default_factory=dict)


# Adapted from ActivitySim 1.5.1: activitysim/abm/models/trip_destination.py (BSD-3-Clause).
def _sample_skims(skim_dict, o, d, n, p):
    """``SkimHotel.sample_skims(presample=False)``."""
    return {
        "od_skims": skim_dict.wrap(o, d),
        "dp_skims": skim_dict.wrap(d, p),
        "op_skims": skim_dict.wrap(o, p),
        "nd_skims": skim_dict.wrap(n, d),
        "odt_skims": skim_dict.wrap_3d(o, d, "trip_period"),
        "dot_skims": skim_dict.wrap_3d(d, o, "trip_period"),
        "dpt_skims": skim_dict.wrap_3d(d, p, "trip_period"),
        "pdt_skims": skim_dict.wrap_3d(p, d, "trip_period"),
        "opt_skims": skim_dict.wrap_3d(o, p, "trip_period"),
        "pot_skims": skim_dict.wrap_3d(p, o, "trip_period"),
        "ndt_skims": skim_dict.wrap_3d(n, d, "trip_period"),
        "dnt_skims": skim_dict.wrap_3d(d, n, "trip_period"),
    }


# Adapted from ActivitySim 1.5.1: activitysim/abm/models/trip_destination.py (BSD-3-Clause).
def _logsum_skims(skim_dict, o, d, p):
    """``SkimHotel.logsum_skims()`` for a one-zone system."""
    return {
        "odt_skims": skim_dict.wrap_3d(o, d, "trip_period"),
        "dot_skims": skim_dict.wrap_3d(d, o, "trip_period"),
        "dpt_skims": skim_dict.wrap_3d(d, p, "trip_period"),
        "pdt_skims": skim_dict.wrap_3d(p, d, "trip_period"),
        "od_skims": skim_dict.wrap(o, d),
        "dp_skims": skim_dict.wrap(d, p),
    }


def _preprocess(model, trips, tables, size_matrix, skim_dict):
    """``expressions.annotate_preprocessors`` with the step's locals and no skims; ``trips`` changed in place."""
    locals_dict = {"network_los": model.network_los, "size_terms": size_matrix}
    locals_dict.update(model.constants)
    env = dict(_expr.local_utilities(model.global_constants))
    env.update(locals_dict)
    env["skim_dict"] = skim_dict
    for pre_spec, table_names, alias in model.preprocessors:
        helpers = {t: plain(tables[t]) for t in table_names}
        results = _expr.compute_columns(trips, pre_spec.copy(), helpers, env, df_alias=alias)
        _expr.assign_in_place(trips, results)


def _compiled_logsums():
    from ..compiled import destination_logsums

    return destination_logsums.logsums


@speed.faster("compile", _compiled_logsums)
def _logsums(model, purpose, trips, sample, tours_m, tables, skim_dict):
    """``compute_logsums``: the od and dp logsums of every sample row (the sample gets the two columns)."""
    trips_merged = pd.merge(trips, tours_m, left_on="tour_id", right_index=True, how="left")
    if not trips_merged.index.equals(trips.index):
        raise ValueError("trips_merged lost or reordered trips")
    coefficients, _, _ = model.mode.segment(str(purpose))
    locals_dict = dict(model.mode.constants)
    locals_dict.update(coefficients)
    skims = _logsum_skims(skim_dict, model.trip_origin, model.alt_dest, model.primary_dest)
    od_skims = {
        "ORIGIN": model.trip_origin,
        "DESTINATION": model.alt_dest,
        "odt_skims": skims["odt_skims"],
        "dot_skims": skims["dot_skims"],
        "od_skims": skims["od_skims"],
        "timeframe": "trip",
    }
    dp_skims = {
        "ORIGIN": model.alt_dest,
        "DESTINATION": model.primary_dest,
        "odt_skims": skims["dpt_skims"],
        "dot_skims": skims["pdt_skims"],
        "od_skims": skims["dp_skims"],
    }
    locals_dict.update(od_skims)
    sample = sample.copy()
    # the long table's chooser columns once per trip, the sample's per cell; both legs on the same frame, which the od
    # leg's preprocessor columns reach before the dp leg's, as ActivitySim's choosers do
    ids, cells, valid, _, _ = _sampling.pad_sample(sample)
    frame = trips_merged.loc[ids]
    frame = frame.rename(columns={c: f"{c}_r" for c in frame.columns if c in cells})  # the merge's suffixes
    columns = _grid.Columns(frame, None, cells, m=valid.shape[1])
    od = _trip_mode.leg_logsums_grid(
        model.mode, frame, columns, valid, purpose, tables, skim_dict, locals_dict, od_skims
    )
    locals_dict.update(dp_skims)  # ActivitySim updates the same dict: timeframe stays
    dp = _trip_mode.leg_logsums_grid(
        model.mode, frame, columns, valid, purpose, tables, skim_dict, locals_dict, dp_skims
    )
    sample["od_logsum"], sample["dp_logsum"] = od[valid], dp[valid]
    return sample


def run(model, tables, skim_dict, base_seed=0):
    """The whole step on a state's tables; returns the new trips table and every batch's intermediates."""
    tables = plain_tables(tables)
    t_start = time.perf_counter()
    pm = persons_merged(tables["persons"], tables["households"], tables["land_use"], tables["accessibility"])
    tours_m = tours_merged(tables["tours"], pm)[model.tours_columns]
    channel = Channel("trips", STEP, base_seed)
    trips, batches, timing = run_trip_destination(model, tables["trips"], tours_m, tables, skim_dict, channel)
    timing["step"] = time.perf_counter() - t_start
    return Result(batches, trips, timing)


def run_trip_destination(model, trips, tours_m, tables, skim_dict, channel, tours_od=None):
    """ActivitySim's ``run_trip_destination`` on ``trips`` (the state's, or #27's retries) with ``channel``.
    ``tours_od`` (the tours, for their destination and origin): ActivitySim sets the trips' destination, origin and
    failed from the half-tour first when the random step is trip_purpose_and_destination (#27), not in #26.  Returns
    (trips, batches, timing)."""
    timing = dict(preprocessor=0.0, sample=0.0, logsums=0.0, simulate=0.0)
    trips = trips.sort_index()
    trips["next_trip_id"] = np.roll(trips.index, -1)
    trips["next_trip_id"] = trips.next_trip_id.where(trips.trip_num < trips.trip_count, 0)
    if tours_od is not None:
        tour_destination = _expr.reindex(tours_od.destination, trips.tour_id).astype(np.int64)
        tour_origin = _expr.reindex(tours_od.origin, trips.tour_id).astype(np.int64)
        trips["destination"] = np.where(trips.outbound, tour_destination, tour_origin)
        trips["origin"] = np.where(trips.outbound, tour_origin, tour_destination)
        trips["failed"] = False
    # ActivitySim reads land use with ``state.get_dataframe("land_use")``, a copy, so the rename below leaves the run's
    # land use alone; #27 calls this once per retry round and found it renamed in the second
    alternatives = tour_destination_size_terms(tables["land_use"].copy(), model.size_terms, "trip")
    size_matrix = SizeTermMatrix(alternatives)
    alternatives.index.name = model.alt_dest
    batches = []
    intermediate = trips.trip_num < trips.trip_count
    if intermediate.any():
        for trip_num in range(int(trips[intermediate].trip_num.min()), int(trips[intermediate].trip_num.max()) + 1):
            nth = trips[intermediate & (trips.trip_num == trip_num)].copy()
            t0 = time.perf_counter()
            with _expr.numexpr_threshold(model.numexpr):
                _preprocess(model, nth, tables, size_matrix, skim_dict)
            timing["preprocessor"] += time.perf_counter() - t0
            # trip_period: string labels made categorical by assign_in_place; ActivitySim's legacy skim dictionary has
            # no map_time_periods_from_series, so they stay labels
            parts = []
            for purpose, seg in nth.groupby("primary_purpose", observed=True):
                purpose = str(purpose)
                parts.append(
                    _choose(
                        model,
                        purpose,
                        seg,
                        alternatives,
                        size_matrix,
                        tours_m,
                        tables,
                        skim_dict,
                        channel,
                        trip_num,
                        batches,
                        timing,
                    )
                )
            destinations = pd.concat(parts)
            failed = nth.index.difference(destinations.index)
            if len(failed):
                next_ids = nth.next_trip_id.reindex(failed)
                trips.loc[failed, "failed"] = True
                trips.loc[failed, "destination"] = NO_DESTINATION
                trips.loc[next_ids, "origin"] = trips.loc[failed].origin.values
            if len(destinations):
                _expr.assign_in_place(trips, destinations.choice.to_frame("destination"))
                if model.logsum_column:
                    _expr.assign_in_place(trips, destinations.logsum.to_frame(model.logsum_column))
                nxt = destinations.copy()
                nxt.index = nth.next_trip_id.reindex(destinations.index)
                _expr.assign_in_place(trips, nxt.choice.to_frame("origin"))
    del trips["next_trip_id"]
    return trips, batches, timing


def destination_sample(model, purpose, seg, alternatives, size_matrix, tables, skim_dict, channel):
    """ActivitySim's ``destination_sample`` for one purpose's trips of one trip number (``interaction_sample`` over
    every zone with the purpose's SAMPLE_SPEC, zero probabilities allowed; the locals are the global constants, then
    CONSTANTS): (sample, probabilities or None, uniforms, draws).  The expectation layer calls it on counterfactual
    trips with the uniforms of the trips they stand for."""
    skims = _sample_skims(skim_dict, model.trip_origin, model.alt_dest, model.primary_origin, model.primary_dest)
    locals_dict = dict(model.global_constants)  # ActivitySim's destination sample: global constants, then CONSTANTS
    locals_dict.update(model.constants)
    locals_dict.update(
        {
            "size_terms": size_matrix,
            "size_terms_array": size_matrix.df.to_numpy(),
            "timeframe": "trip",
            "land_use": plain(tables["land_use"]),
        }
    )
    locals_dict.update(skims)
    return _sampling.interaction_sample(
        seg,
        alternatives,
        model.sample_specs[purpose],
        model.sample_size,
        model.alt_dest,
        channel,
        locals_d=locals_dict,
        skims=skims,
        allow_zero_probs=True,
        keep_probabilities=model.keep_probabilities,
    )


def destination_simulate(model, purpose, trips, sample, size_matrix, tables, skim_dict, channel, padded_count=None):
    """ActivitySim's ``trip_destination_simulate`` (the purpose's SPEC on the sample, padded to ``padded_count``
    columns, ActivitySim's default the largest sample of the call; zero probabilities allowed; the locals are CONSTANTS
    only): (choices, logsums, details)."""
    skims = _sample_skims(skim_dict, model.trip_origin, model.alt_dest, model.primary_origin, model.primary_dest)
    locals_dict = dict(model.constants)  # ActivitySim's trip_destination_simulate: CONSTANTS only
    locals_dict.update(
        {
            "size_terms": size_matrix,
            "size_terms_array": size_matrix.df.to_numpy(),
            "timeframe": "trip",
            "land_use": plain(tables["land_use"]),
        }
    )
    locals_dict.update(skims)
    with _expr.numexpr_threshold(model.numexpr):
        return _sampling.simulate_cells(
            trips,
            sample,
            model.specs[purpose],
            model.alt_dest,
            channel,
            locals_d=locals_dict,
            skims=skims,
            want_logsums=model.logsum_column is not None,
            padded_count=model.padded_count if padded_count is None else padded_count,
            allow_zero_probs=True,
            zero_prob_choice_val=NO_DESTINATION,
        )


def _choose(
    model, purpose, seg, alternatives, size_matrix, tours_m, tables, skim_dict, channel, trip_num, batches, timing
):
    """``choose_trip_destination`` for one purpose's trips of one trip number: a frame with ``choice`` (and
    ``logsum``) for the trips that got a destination."""
    t0 = time.perf_counter()
    sample, probs, rands, draws = destination_sample(
        model, purpose, seg, alternatives, size_matrix, tables, skim_dict, channel
    )
    kept_trips = seg[seg.index.isin(sample.index.unique())]
    t1 = time.perf_counter()
    timing["sample"] += t1 - t0
    if kept_trips.empty:
        batches.append(
            Batch(
                trip_num,
                purpose,
                seg.index,
                sample,
                probs,
                rands,
                draws,
                kept_trips.index,
                {},
                pd.Series(NO_DESTINATION, index=seg.index),
                None,
            )
        )
        return pd.Series(index=kept_trips.index, dtype=float).to_frame("choice")  # ActivitySim: all of them failed
    if model.mode is not None:
        with _expr.numexpr_threshold(model.numexpr):
            sample = _logsums(model, purpose, kept_trips, sample, tours_m, tables, skim_dict)
    else:
        sample = sample.copy()
        sample["od_logsum"] = 0.0
        sample["dp_logsum"] = 0.0
    t2 = time.perf_counter()
    timing["logsums"] += t2 - t1
    choices, logsums, details = destination_simulate(
        model, purpose, kept_trips, sample, size_matrix, tables, skim_dict, channel
    )
    timing["simulate"] += time.perf_counter() - t2
    batches.append(
        Batch(trip_num, purpose, seg.index, sample, probs, rands, draws, kept_trips.index, details, choices, logsums)
    )
    out = choices.to_frame("choice")
    if logsums is not None:
        out["logsum"] = logsums
    return out[out.choice != NO_DESTINATION]
