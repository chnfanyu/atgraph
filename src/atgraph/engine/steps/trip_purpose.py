"""#25 trip_purpose, following ActivitySim 1.5.1 ``trip_purpose``.

Scope: no school-escort trips (ARC has no school escort model: refused if the table is given), no estimation, no
tracing, no explicit chunking.

ActivitySim's steps:
1. ``home`` added to the trips' primary-purpose categories when absent (on the trips table itself, so it persists).
2. The last trip of each leg is not drawn: outbound, the tour's primary purpose; inbound, ``work`` for an at-work
   subtour and ``home`` otherwise.
3. The other trips (the intermediate stops), in table order: the preprocessor (DF ``trips``; tables persons, tours;
   locals the model constants, ``compute_columns`` adding the helper tables, the trips as ``trips`` and ``df``, and
   ``skim_dict``): ``ptype``, ``person_type``, ``start`` (the tour's start); the purpose probabilities
   (``PROBS_SPEC``, each row divided by its sum) joined on ``probs_join_cols`` (``pd.merge``, left), the row whose
   departure range holds the tour's start (``use_depart_time``; a trip with no row is an error, as ActivitySim raises);
   one uniform per trip from the trips channel and ActivitySim's subtractive choice (``logit.make_choices``, which
   refuses rows whose probabilities do not sum to 1 within 0.001); the purpose's name, as the primary purpose's
   categorical type (extended by any purpose column it lacks).
4. ``purpose``: the three parts concatenated (outbound last trips, inbound last trips, the intermediate trips),
   assigned to the trips by index.

Definitions marked ``Adapted from ActivitySim`` are copied or adapted from its source; see ``THIRD_PARTY_NOTICES.md``.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .. import config as _config
from .. import expressions as _expr
from .. import logit as _logit
from ..random import Channel
from ..tables import plain, plain_tables

STEP = "trip_purpose"
TABLES = ("trips", "persons", "tours")
BAD_PROB_THRESHOLD = 0.001
_SETTINGS = {"probs_join_cols", "PROBS_SPEC", "preprocessor", "use_depart_time", "CONSTANTS"}


class Model:
    """The configuration of #25, read once."""

    def __init__(self, configs, settings_file="trip_purpose.yaml"):
        s = dict(configs.settings(settings_file))
        unknown = set(s) - _SETTINGS
        if unknown:
            raise _config.ConfigError(f"{settings_file}: unknown settings {sorted(unknown)}")
        self.settings = s
        self.join_cols = list(s.get("probs_join_cols") or ["primary_purpose", "outbound", "person_type"])
        self.probs_spec = pd.read_csv(configs.path(s.get("PROBS_SPEC", "trip_purpose_probs.csv")), comment="#")
        self.use_depart_time = bool(s.get("use_depart_time", True))
        self.constants = dict(s.get("CONSTANTS") or {})
        pre = s.get("preprocessor") or []
        pre = pre if isinstance(pre, list) else [pre]
        self.preprocessors = [
            (configs.assignment_spec(p["SPEC"]), list(p.get("TABLES") or []), p.get("DF", "df")) for p in pre
        ]
        self.tables = tuple(dict.fromkeys(TABLES + tuple(t for _, ts, _ in self.preprocessors for t in ts)))
        self.global_constants = configs.global_constants()
        self.numexpr = _expr.NUMPY


@dataclass
class Draws:
    """The intermediate trips' draw: what the referees compare."""

    trips: pd.Index
    rows: pd.DataFrame  # the matched probability rows (join columns, departure range, start)
    alternatives: list
    probabilities: np.ndarray
    rands: np.ndarray
    positions: np.ndarray
    choices: pd.Series


@dataclass
class Result:
    trips: pd.DataFrame
    purpose: pd.Series
    anchors: pd.Index  # the last trips (not drawn)
    draws: Draws
    offsets: dict
    timing: dict = field(default_factory=dict)


def make_choices(probs, channel):
    """ActivitySim's ``logit.make_choices`` for a probability frame: the sum check, one uniform per row, the subtractive
    choice; (positions, uniforms)."""
    p = probs.to_numpy(np.float64)
    bad = np.abs(probs.sum(axis=1).to_numpy() - np.ones(len(probs.index))) > BAD_PROB_THRESHOLD
    if bad.any():
        raise ValueError(f"make_choices: {int(bad.sum())} rows' probabilities do not sum to 1")
    rands = channel.random_for_rows(probs.index.to_numpy(), 1)[:, 0]
    return _logit.make_choices(p, rands), rands


# Adapted from ActivitySim 1.5.1: activitysim/abm/models/trip_purpose.py (BSD-3-Clause).
def choose_intermediate_trip_purpose(trips, probs_spec, probs_join_cols, use_depart_time, channel):
    """ActivitySim's ``choose_intermediate_trip_purpose`` for one chunk; ``probs_spec`` is normalized in place, as
    ActivitySim's is.  Returns (choices, draws)."""
    non_purpose_cols = list(probs_join_cols)
    if use_depart_time:
        non_purpose_cols += ["depart_range_start", "depart_range_end"]
    purpose_cols = [c for c in probs_spec.columns if c not in non_purpose_cols]
    num_trips = len(trips.index)
    sum_probs = probs_spec[purpose_cols].sum(axis=1)
    probs_spec[purpose_cols] = probs_spec[purpose_cols].div(sum_probs, axis=0)
    choosers = pd.merge(trips.reset_index(), probs_spec, on=probs_join_cols, how="left").set_index("trip_id")
    if use_depart_time:
        chooser_probs = (choosers.start >= choosers["depart_range_start"]) & (
            choosers.start <= choosers["depart_range_end"]
        )
        if chooser_probs.sum() < num_trips:
            raise ValueError(
                f"trip_purpose: some trips could not be matched to probs based on join columns {probs_join_cols}"
            )
        choosers = choosers[chooser_probs]
    if not choosers.index.identical(trips.index):
        raise ValueError("trip_purpose: the matched probability rows are not one per trip in the trips' order")
    positions, rands = make_choices(choosers[purpose_cols], channel)
    choices = pd.Series(positions, index=choosers.index)
    choices = choices.map(pd.Series(purpose_cols))
    for p in purpose_cols:
        if p not in trips.primary_purpose.cat.categories:
            trips.primary_purpose = trips.primary_purpose.cat.add_categories([p])
    choices = choices.astype(trips["primary_purpose"].dtype)
    keep = [c for c in non_purpose_cols if c in choosers.columns] + ["start"]
    draws = Draws(
        choosers.index,
        choosers[list(dict.fromkeys(keep))].copy(),
        purpose_cols,
        choosers[purpose_cols].to_numpy(np.float64),
        np.asarray(rands, dtype=np.float64),
        np.asarray(positions),
        choices,
    )
    return choices, draws


def _preprocess(model, trips, tables, skim_dict):
    """ActivitySim's ``annotate_preprocessors`` (locals the model constants)."""
    env = dict(_expr.local_utilities(model.global_constants))
    env.update(model.constants)
    env["skim_dict"] = skim_dict
    with _expr.numexpr_threshold(model.numexpr):
        for pre_spec, table_names, alias in model.preprocessors:
            helpers = {t: plain(tables[t]) for t in table_names}
            results = _expr.compute_columns(trips, pre_spec.copy(), helpers, env, df_alias=alias)
            _expr.assign_in_place(trips, results)


# Adapted from ActivitySim 1.5.1: activitysim/abm/models/trip_purpose.py (BSD-3-Clause).
def run_trip_purpose(model, trips_df, tables, skim_dict, channel):
    """ActivitySim's ``run_trip_purpose``: (purpose, anchors, draws); ``trips_df``'s primary purpose gains ``home``."""
    probs_spec = model.probs_spec.copy()
    result_list = []
    if "home" not in trips_df.primary_purpose.cat.categories:
        trips_df.primary_purpose = trips_df.primary_purpose.cat.add_categories(["home"])
    last_trip = trips_df.trip_num == trips_df.trip_count
    purpose = trips_df.primary_purpose[last_trip & trips_df.outbound]
    result_list.append(purpose)
    purpose = trips_df.primary_purpose[last_trip & ~trips_df.outbound]
    purpose = pd.Series(np.where(purpose == "atwork", "work", "home"), index=purpose.index).astype(
        trips_df.primary_purpose.dtype
    )
    result_list.append(purpose)
    anchors = trips_df.index[last_trip]
    inter = trips_df[~last_trip]
    draws = None
    if len(inter.index):
        inter = inter.copy()
        if model.preprocessors:
            _preprocess(model, inter, tables, skim_dict)
        choices, draws = choose_intermediate_trip_purpose(
            inter, probs_spec, model.join_cols, model.use_depart_time, channel
        )
        result_list.append(choices)
    choices = pd.concat(result_list) if len(result_list) > 1 else result_list[0]
    return choices, anchors, draws


def run(model, tables, skim_dict=None, base_seed=0):
    t_start = time.perf_counter()
    if "school_escort_trips" in tables:
        raise NotImplementedError("trip_purpose: school escort trips are not supported yet")
    tables = plain_tables(tables)
    trips_df = tables["trips"].copy()
    channel = Channel("trips", STEP, base_seed)
    choices, anchors, draws = run_trip_purpose(model, trips_df, tables, skim_dict, channel)
    trips_df["purpose"] = choices
    if trips_df.purpose.isnull().any():
        raise ValueError("trip_purpose: a trip without a purpose")
    return Result(trips_df, choices, anchors, draws, dict(channel.offsets), dict(step=time.perf_counter() - t_start))
