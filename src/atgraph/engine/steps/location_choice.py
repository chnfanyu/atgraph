"""#4 school_location and #5 workplace_location, one shadow-pricing iteration at a time, following ActivitySim 1.5.1
(``abm.models.location_choice``, ``abm.tables.shadow_pricing`` with the ctramp method, ``abm.models.util.logsums``,
``abm.tables.size_terms``, ``core.expressions.annotate_tables``).

ActivitySim iterates shadow pricing inside the step (``iterate_location_choice``): in iteration k = 1 .. MAX_ITERATIONS
every chooser samples and chooses again with each zone's size term multiplied by its shadow price, and between
iterations the prices are updated from all processes' choices.  A sharded run makes each iteration a phase (s1..s5,
w1..w5) and synchronises the prices between them (``atgraph.engine.run.sync``); the engine computes one iteration, given
its number and its prices.  The last iteration's persons table is the step's.

Scope: one-zone systems (no presampling), ctramp shadow prices, no estimation, no tracing, no sample tables, no
preprocessors on the sample or simulate side, IN_PERIOD and OUT_PERIOD as numbers (each refused, not ignored).

1. choosers: ``persons_merged`` rows where CHOOSER_FILTER_COLUMN_NAME is true, sorted by person;
2. per segment of SEGMENT_IDS, in order (the choosers whose CHOOSER_SEGMENT_COLUMN_NAME is the segment's id):
   * dest_size_terms (``ShadowPriceCalculator.dest_size_terms``, ctramp): size_term, the desired size (the state's
     ``<MODEL_SELECTOR>_destination_size`` table, which ActivitySim's initialize_households made once; recomputing it
     can move last bits, as the dot product's summation is the BLAS's), shadow_price_size_term_adjustment, the
     iteration's price, and shadow_price_utility_adjustment 0, indexed by zone;
   * sample (``location_sample``): the zones with a positive size_term; SIMULATE_CHOOSER_COLUMNS; skims from
     ``home_zone_id`` to ``zone_id``; SAMPLE_SIZE draws per chooser from the persons channel (ActivitySim caps the
     sample at the number of alternatives: n = min(SAMPLE_SIZE, the segment's zones with a positive size)), each
     chooser's stream starting where ActivitySim's earlier iterations of the step stopped ((n + 1)(k - 1) uniforms);
   * logsums (``run_location_logsums``): the sample joined with the logsum settings' chooser columns; tour mode choice
     logsums with the segment's LOGSUM_TOUR_PURPOSE, IN_PERIOD, OUT_PERIOD and LOGSUM_PREPROCESSOR (ARC:
     ``nontour_preprocessor``);
   * simulate (``run_location_simulate``): the sample merged with dest_size_terms; the segment's SPEC column, padded
     to SAMPLE_SIZE columns as ActivitySim's region-wide batches are; one more uniform per chooser;
3. persons: DEST_CHOICE_COLUMN_NAME (-1 for the others; ARC names no logsum column, and naming one is refused); then
   ``annotate_tables``: annotate_persons, then annotate_households, each with its TABLES as they stand then and
   ``skim_dict`` in scope, as ActivitySim's ``compute_columns`` gives it.
All pandas arithmetic stays in numpy (``expressions.NUMPY``), as in the ActivitySim reference runs.  The interactions
are evaluated on grids (``grid``): the sample on the chooser-by-zone grid, the logsums and the choice on the padded
chooser-by-sample grid.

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
from ..tables import persons_merged, plain, plain_tables
from . import tour_mode_choice as _tmc
from .tour_destination import spec_for_segment

STEPS = {4: ("school_location", "school_location.yaml"), 5: ("workplace_location", "workplace_location.yaml")}
TABLES = ("persons", "households", "land_use", "accessibility")
ALT_LOGSUM = "mode_choice_logsum"
NO_DEST_ZONE = -1
_REFUSED = (
    "preprocessor",
    "alts_preprocessor_sample",
    "alts_preprocessor_simulate",
    "ESTIMATION_SAMPLE_SIZE",
    "annotate_tours",
    "annotate_trips",
    "annotate_vehicles",
)
ANNOTATED = ("persons", "households")  # ActivitySim's annotate_tables order, the tables ARC's two steps annotate


class Model:
    """The configuration of #4 or #5, read once."""

    def __init__(self, configs, ordinal):
        if ordinal not in STEPS:
            raise ValueError(f"no location choice step {ordinal}")
        self.ordinal = ordinal
        self.step, settings_file = STEPS[ordinal]
        s = dict(configs.settings(settings_file))
        for key in _REFUSED:
            if s.get(key):
                raise NotImplementedError(f"{settings_file}: {key} is not supported yet")
        self.settings = s
        self.sample_size = int(s["SAMPLE_SIZE"])
        self.segments = dict(s["SEGMENT_IDS"])  # name -> id, in the settings' order
        self.segment_col = s["CHOOSER_SEGMENT_COLUMN_NAME"]
        self.filter_col = s["CHOOSER_FILTER_COLUMN_NAME"]
        self.chooser_columns = list(s["SIMULATE_CHOOSER_COLUMNS"])
        self.orig_col = s["CHOOSER_ORIG_COL_NAME"]
        self.alt_dest = s["ALT_DEST_COL_NAME"]
        self.choice_col = s["DEST_CHOICE_COLUMN_NAME"]
        for key in (
            "DEST_CHOICE_LOGSUM_COLUMN_NAME",
            "MODE_CHOICE_LOGSUM_COLUMN_NAME",
            "DEST_CHOICE_SAMPLE_TABLE_NAME",
        ):
            if s.get(key):  # ARC names none of them; not built until a configuration needs them
                raise NotImplementedError(f"{settings_file}: {key} is not supported yet")
        self.constants = dict(s.get("CONSTANTS") or {})
        self.in_period, self.out_period = s["IN_PERIOD"], s["OUT_PERIOD"]
        if isinstance(self.in_period, dict) or isinstance(self.out_period, dict):
            raise NotImplementedError("IN_PERIOD / OUT_PERIOD by purpose are not supported yet")
        self.logsum_purpose = s["LOGSUM_TOUR_PURPOSE"]
        coefficients = configs.model_coefficients(s)
        sample_spec, spec = configs.model_spec(s["SAMPLE_SPEC"]), configs.model_spec(s["SPEC"])
        self.sample_specs = {
            g: _config.eval_coefficients(spec_for_segment(sample_spec, g), coefficients) for g in self.segments
        }
        self.specs = {g: _config.eval_coefficients(spec_for_segment(spec, g), coefficients) for g in self.segments}
        self.selector = s["MODEL_SELECTOR"]
        self.size_table = f"{self.selector}_destination_size"  # shadow_pricing.size_table_name
        self.tables = TABLES + (self.size_table,)
        self.mode = _tmc.Model(configs, s["LOGSUM_SETTINGS"])
        self.logsum_preprocessors = self.mode.preprocessors_named(s.get("LOGSUM_PREPROCESSOR", "preprocessor"))
        self.global_constants = configs.global_constants()
        self.annotate = {}
        for table in ANNOTATED:
            a = s.get(f"annotate_{table}")
            if a:
                self.annotate[table] = (
                    configs.assignment_spec(a["SPEC"]),
                    list(a.get("TABLES") or []),
                    a.get("DF", "df"),
                )
        self.padded_count = None  # each segment's call padded to its largest sample
        #
        self.numexpr = _expr.NUMPY  # the reference runs' arithmetic: numpy
        self.keep_probabilities = False  # each Segment keeps its sample's probabilities when asked

    def purpose(self, segment):
        return self.logsum_purpose[segment] if isinstance(self.logsum_purpose, dict) else self.logsum_purpose


@dataclass
class Segment:
    name: str
    choosers: pd.Index
    sample: pd.DataFrame
    probabilities: np.ndarray
    rands: np.ndarray
    draws: np.ndarray
    logsums: np.ndarray
    simulate: dict
    choices: pd.Series
    destination_logsums: pd.Series | None


@dataclass
class Result:
    segments: list
    persons: pd.DataFrame
    households: pd.DataFrame
    offsets: dict
    timing: dict = field(default_factory=dict)
    burned: dict = field(default_factory=dict)  # segment -> the uniforms its choosers had drawn before this iteration


def dest_size_terms(desired, prices, segment):
    """``ShadowPriceCalculator.dest_size_terms`` (ctramp): one row per zone."""
    if not desired.index.equals(prices.index):
        raise ValueError("shadow prices and desired sizes must cover the same zones")
    out = pd.DataFrame(
        {
            "size_term": desired[segment],
            "shadow_price_size_term_adjustment": prices[segment],
            "shadow_price_utility_adjustment": 0,
        },
        index=desired.index,
    )
    if not out.index.is_monotonic_increasing:
        raise ValueError(f"dest_size_terms({segment}) not monotonic increasing")
    return out


def draws_per_iteration(model, desired, segment):
    """The uniforms a chooser of ``segment`` draws in one iteration: its sample (ActivitySim's ``interaction_sample``
    caps the sample size at the number of alternatives, here the zones with a positive size) and one choice."""
    return min(model.sample_size, int((desired[segment] > 0).sum())) + 1


# Adapted from ActivitySim 1.5.1: activitysim/abm/models/location_choice.py (BSD-3-Clause).
def _locals(model, skims, land_use, segment):
    d = {
        "skims": skims,
        "segment_size": segment,
        "orig_col_name": skims.orig_key,
        "dest_col_name": skims.dest_key,
        "timeframe": "timeless",
        "reindex": _expr.reindex,
        "land_use": land_use,
    }
    d.update(model.constants)
    return d


def run(model, tables, skim_dict, prices, iteration, base_seed=0):
    """One shadow-pricing iteration of the step on a state's tables, with the iteration's ``prices`` (zones x
    segments).  Returns the new persons and households tables and every segment's intermediates."""
    if type(iteration) is not int or iteration < 1:
        raise ValueError("iteration must be a positive integer")
    tables = plain_tables(tables)
    t_start = time.perf_counter()
    timing = dict(size_terms=0.0, sample=0.0, logsums=0.0, simulate=0.0, annotate=0.0)
    land_use = tables["land_use"]
    pm = persons_merged(tables["persons"], tables["households"], land_use, tables["accessibility"])
    chooser_rows = pm[pm[model.filter_col]]
    if not chooser_rows.index.is_monotonic_increasing:
        chooser_rows = chooser_rows.sort_index()  # interaction_sample expects the choosers sorted
    t0 = time.perf_counter()
    desired = tables[model.size_table].sort_index()  # ShadowPriceCalculator.desired_size: the pipeline's table
    timing["size_terms"] += time.perf_counter() - t0
    channel = Channel("persons", model.step, base_seed)
    # where ActivitySim's earlier iterations stopped: per iteration a chooser draws its sample, at most as many uniforms
    # as its segment has zones with a positive size (ActivitySim's cap in interaction_sample), and one choice
    burned = {name: draws_per_iteration(model, desired, name) * (iteration - 1) for name in model.segments}
    if iteration > 1:
        for name, segment_id in model.segments.items():
            members = chooser_rows.index[(chooser_rows[model.segment_col] == segment_id).to_numpy()]
            channel.offsets.update({int(p): burned[name] for p in members})
    segments, parts = [], []
    for name, segment_id in model.segments.items():
        rows = chooser_rows[chooser_rows[model.segment_col] == segment_id]
        terms = dest_size_terms(desired, prices, name)
        if len(rows) == 0:
            continue
        t0 = time.perf_counter()
        alternatives = terms[terms.size_term > 0]
        if len(alternatives) == 0:
            raise ValueError(f"{model.step}: no destination with a positive size for {name}")
        choosers = rows[model.chooser_columns]
        sample_skims = skim_dict.wrap(model.orig_col, alternatives.index.name)
        sample, probs, rands, draws = _sampling.interaction_sample(
            choosers,
            alternatives,
            model.sample_specs[name],
            model.sample_size,
            model.alt_dest,
            channel,
            locals_d=_locals(model, sample_skims, land_use, name),
            skims=[sample_skims],
            keep_probabilities=model.keep_probabilities,
        )
        t1 = time.perf_counter()
        chooser_cols = _tmc.logsum_chooser_columns(model.mode, rows, model.orig_col)
        with _expr.numexpr_threshold(model.numexpr):
            ids, cells, valid, _, _ = _sampling.pad_sample(sample)
            ls = _tmc.location_logsums_grid(
                model.mode,
                chooser_cols.loc[ids],
                cells,
                valid.shape[1],
                valid,
                model.purpose(name),
                model.in_period,
                model.out_period,
                model.orig_col,
                model.alt_dest,
                tables,
                skim_dict,
                preprocessors=model.logsum_preprocessors,
            )[valid]
        sample[ALT_LOGSUM] = ls
        t2 = time.perf_counter()
        sim_alternatives = pd.merge(sample, terms, left_on=model.alt_dest, right_index=True, how="left")
        sim_skims = skim_dict.wrap(model.orig_col, model.alt_dest)
        sim_locals = _locals(model, sim_skims, land_use, name)
        choices, dest_logsums, details = _sampling.simulate_cells(
            choosers,
            sim_alternatives,
            model.specs[name],
            model.alt_dest,
            channel,
            locals_d=sim_locals,
            skims=[sim_skims],
            want_logsums=False,
            padded_count=model.padded_count,
        )
        t3 = time.perf_counter()
        timing["sample"] += t1 - t0
        timing["logsums"] += t2 - t1
        timing["simulate"] += t3 - t2
        segments.append(Segment(name, choosers.index, sample, probs, rands, draws, ls, details, choices, dest_logsums))
        parts.append(choices.to_frame("choice"))
    t0 = time.perf_counter()
    choices_df = pd.concat(parts) if parts else pd.DataFrame(columns=["choice"])
    persons = tables["persons"].copy()
    persons[model.choice_col] = choices_df["choice"].reindex(persons.index).fillna(NO_DEST_ZONE).astype(int)
    current = dict(tables, persons=persons, households=tables["households"].copy())
    for table in ANNOTATED:
        if table not in model.annotate:
            continue
        spec, table_names, alias = model.annotate[table]
        df = current[table]
        helpers = {t: plain(current[t]) for t in table_names}
        env = _expr.local_utilities(model.global_constants)
        env["skim_dict"] = skim_dict
        results = _expr.compute_columns(df, spec.copy(), helpers, env, df_alias=alias)
        _expr.assign_in_place(df, results)
    timing["annotate"] += time.perf_counter() - t0
    timing["step"] = time.perf_counter() - t_start
    return Result(segments, current["persons"], current["households"], dict(channel.offsets), timing, burned)
