"""#31 parking_location, following ActivitySim 1.5.1 ``activitysim.abm.models.parking_location_choice``.

Scope: one-zone systems, no alternatives preprocessor, no sample tables, no explicit chunking, no estimation, no
tracing, no ``annotate_*`` tables (each refused, not ignored).

1. ``trips_merged``: the trips with the tours' columns they lack (``simple_table_join`` on ``tour_id``).
2. ``trip_period``: when ``TRIP_DEPARTURE_PERIOD`` runs past the number of skim time periods (ActivitySim counts the
   distinct labels), the skim time period of it, categorical (``skim_time_period_label(..., as_cat=True)``), and
   ``TRIP_DEPARTURE_PERIOD`` becomes ``trip_period``.
3. The preprocessor (``preprocessor``, or the deprecated ``PREPROCESSOR``) annotates ``trips_merged``; its locals are
   ``network_los`` and the model constants, as ActivitySim's ``annotate_preprocessors`` gets them.
4. Choosers: the trips whose ``CHOOSER_FILTER_COLUMN_NAME`` is true, in index order.  Alternatives: the land-use
   zones whose ``ALTERNATIVE_FILTER_COLUMN_NAME`` is true, the index named ``ALT_DEST_COL_NAME``.
5. Per segment (``CHOOSER_SEGMENT_COLUMN_NAME``, grouped as ActivitySim groups it; an empty segment is skipped): the
   segment's spec rows with a coefficient; choosers and alternatives cut to the columns the spec uses
   (``drop_unused_columns``, locals: the global and model constants, the skims, ``timeframe`` "trip" and ``PARKING``);
   every alternative for every chooser (ActivitySim's ``interaction_dataset`` with ``alt_index_id``: the zone also as a
   column); the coefficients evaluated (float32); ``interaction_sample_simulate`` with ``allow_zero_probs`` (no shift:
   a trip whose every alternative underflows to zero gets -1, and is dropped), one uniform per chooser from the
   ``trips`` channel.  The utilities on the trip-by-zone grid, every cell available (``sampling.simulate_grid``,
   bit for bit ActivitySim's long table).
6. ``ALT_DEST_COL_NAME`` for every trip, -1 where none (``assign_in_place``, no downcasting).

Definitions marked ``Adapted from ActivitySim`` are copied or adapted from its source; see ``THIRD_PARTY_NOTICES.md``.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .. import config as _config
from .. import expressions as _expr
from .. import interaction as _interaction
from .. import sampling as _sampling
from ..los import TimePeriods
from ..random import Channel
from ..tables import plain, simple_table_join
from .trip_destination import NetworkLOS

STEP = "parking_location"
NO_DESTINATION = -1
TABLES = ("trips", "tours", "persons", "land_use")
_REFUSED = (
    "alts_preprocessor",
    "DEST_CHOICE_SAMPLE_TABLE_NAME",
    "PARKING_LOCATION_SAMPLE_TABLE_NAME",
    "explicit_chunk",
    "annotate_trips",
    "annotate_tours",
    "annotate_persons",
    "annotate_households",
)


class Model:
    """The configuration of #31, read once."""

    def __init__(self, configs, settings_file="parking_location_choice.yaml"):
        s = dict(configs.settings(settings_file))
        for key in _REFUSED:
            if s.get(key):
                raise NotImplementedError(f"{settings_file}: {key} is not supported yet")
        self.settings = s
        self.spec = configs.model_spec(s["SPECIFICATION"])
        self.coefficients = configs.model_coefficients(s)
        self.filter_col = s["CHOOSER_FILTER_COLUMN_NAME"]
        self.segment_col = s["CHOOSER_SEGMENT_COLUMN_NAME"]
        self.alt_filter_col = s["ALTERNATIVE_FILTER_COLUMN_NAME"]
        self.alt_dest = s.get("ALT_DEST_COL_NAME", "parking_zone")
        self.departure = s.get("TRIP_DEPARTURE_PERIOD", "stop_period")
        self.origin = s.get("TRIP_ORIGIN", "origin")
        self.destination = s.get("TRIP_DESTINATION", "destination")
        self.constants = dict(s.get("CONSTANTS") or {})
        pre = s.get("preprocessor") or s.get("PREPROCESSOR") or []  # ActivitySim maps the deprecated name
        pre = pre if isinstance(pre, list) else [pre]
        self.preprocessors = [
            (configs.assignment_spec(p["SPEC"]), list(p.get("TABLES") or []), p.get("DF", "df")) for p in pre
        ]
        self.raw_specs, self.specs = {}, {}
        for segment in self.spec.columns:
            raw = self.spec[[segment]]
            raw = raw[raw.iloc[:, 0] != 0]  # ActivitySim's get_spec_for_segment
            if raw.shape[0] == 0:
                raise _config.ConfigError(f"{settings_file}: segment {segment} has no spec rows")
            self.raw_specs[segment] = raw
            self.specs[segment] = _config.eval_coefficients(raw, self.coefficients)
        self.global_constants = configs.global_constants()
        self.periods = TimePeriods.from_configs(configs)
        self.network_los = NetworkLOS(self.periods)
        self.numexpr = _expr.NUMPY  # the reference runs' arithmetic: numpy


@dataclass
class Segment:
    """One segment's choice: what the referees compare."""

    name: str
    choosers: pd.Index
    alternatives: pd.Index  # the parking zones, in land-use order
    simulate: dict  # padded utilities, probabilities, uniforms, positions, counts
    choices: pd.Series  # NO_DESTINATION where every alternative underflowed


@dataclass
class Result:
    segments: list
    trips: pd.DataFrame
    merged: pd.DataFrame  # trips_merged after the preprocessor (the referees read its columns)
    offsets: dict  # the trips channel's offsets after the step (one draw per chooser)
    timing: dict = field(default_factory=dict)


# Adapted from ActivitySim 1.5.1: activitysim/abm/models/parking_location_choice.py (BSD-3-Clause).
def wrap_skims(skim_dict, origin, park_zone, destination, period):
    """ActivitySim's ``wrap_skims``: 3-D wrappers on the departure period and 2-D ones."""
    return {
        "odt_skims": skim_dict.wrap_3d(origin, destination, period),
        "dot_skims": skim_dict.wrap_3d(destination, origin, period),
        "opt_skims": skim_dict.wrap_3d(origin, park_zone, period),
        "pdt_skims": skim_dict.wrap_3d(park_zone, destination, period),
        "od_skims": skim_dict.wrap(origin, destination),
        "do_skims": skim_dict.wrap(destination, origin),
        "op_skims": skim_dict.wrap(origin, park_zone),
        "pd_skims": skim_dict.wrap(park_zone, destination),
    }


def _preprocess(model, merged, tables):
    locals_dict = {"network_los": model.network_los}
    locals_dict.update(model.constants)
    env = dict(_expr.local_utilities(model.global_constants))
    env.update(locals_dict)
    for pre_spec, table_names, alias in model.preprocessors:
        helpers = {t: plain(tables[t]) for t in table_names}
        results = _expr.compute_columns(merged, pre_spec.copy(), helpers, env, df_alias=alias)
        _expr.assign_in_place(merged, results)


def run(model, tables, skim_dict, base_seed=0):
    t_start = time.perf_counter()
    timing = dict(preprocessor=0.0, simulate=0.0)
    trips = tables["trips"].copy()
    merged = simple_table_join(trips, tables["tours"], "tour_id")
    period = model.departure
    if merged[period].max() > len(set(model.periods.labels)):  # ActivitySim: np.unique(labels).size
        if "trip_period" not in merged:
            merged["trip_period"] = model.network_los.skim_time_period_label(merged[period], as_cat=True)
        period = "trip_period"
    t0 = time.perf_counter()
    with _expr.numexpr_threshold(model.numexpr):
        _preprocess(model, merged, tables)
    timing["preprocessor"] += time.perf_counter() - t0
    choosers = merged[merged[model.filter_col]].sort_index()
    merged[model.alt_dest] = NO_DESTINATION
    skims = wrap_skims(skim_dict, model.origin, model.alt_dest, model.destination, period)
    land_use = plain(tables["land_use"])
    alternatives = land_use[land_use[model.alt_filter_col]]
    alternatives.index.name = model.alt_dest
    channel = Channel("trips", STEP, base_seed)
    segments, parts = [], []
    t0 = time.perf_counter()
    for name, seg in choosers.groupby(model.segment_col, observed=False):  # ActivitySim's groupby, empty groups skipped
        if seg.shape[0] == 0:
            continue
        name = str(name)
        locals_d = dict(model.global_constants)
        locals_d.update(model.constants)
        locals_d.update(skims)
        locals_d["timeframe"] = "trip"
        locals_d["PARKING"] = skims["op_skims"].dest_key
        raw = model.raw_specs[name]
        seg_trips = _interaction.drop_unused_columns(seg, raw, locals_d)
        seg_alts = _interaction.drop_unused_columns(alternatives, raw, locals_d).copy()
        seg_alts[model.alt_dest] = seg_alts.index  # ActivitySim's alt_index_id
        with _expr.numexpr_threshold(model.numexpr):
            choices, _, details = _sampling.simulate_grid(
                seg_trips,
                seg_alts,
                np.ones((len(seg_trips), len(seg_alts)), dtype=bool),
                model.specs[name],
                model.alt_dest,
                channel,
                locals_d=locals_d,
                store=skim_dict.store,
                allow_zero_probs=True,
                zero_prob_choice_val=NO_DESTINATION,
            )
        segments.append(Segment(name, seg_trips.index, seg_alts.index, details, choices))
        parts.append(choices[choices != NO_DESTINATION])
    timing["simulate"] += time.perf_counter() - t0
    if parts:
        parking = pd.concat(parts)
        _expr.assign_in_place(merged, parking.to_frame(model.alt_dest))
        merged[model.alt_dest] = merged[model.alt_dest].fillna(NO_DESTINATION)
    else:
        merged[model.alt_dest] = NO_DESTINATION
    _expr.assign_in_place(trips, merged[model.alt_dest].to_frame(model.alt_dest))
    timing["step"] = time.perf_counter() - t_start
    return Result(segments, trips, merged, dict(channel.offsets), timing)
