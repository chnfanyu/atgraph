"""#14 joint_tour_destination, #17 non_mandatory_tour_destination and #21 atwork_subtour_destination, following
ActivitySim 1.5.1 (``abm.models.joint_tour_destination``, ``non_mandatory_destination``,
``atwork_subtour_destination``, ``abm.models.util.tour_destination``, ``abm.models.util.logsums``,
``abm.tables.size_terms``).  The three differ only in their choosers (the tours of category joint, non_mandatory,
atwork) and settings; #21's settings take ActivitySim's future defaults (SIZE_TERM_SELECTOR atwork, SEGMENTS [atwork])
where its file leaves them out.

Scope: one-zone systems (no presampling), no school-escort tours, no estimation, no tracing, no sample tables, no
preprocessors on the sample or simulate side (each is refused, not ignored).

Per segment, in the settings' order (choosers: the step's tours whose CHOOSER_SEGMENT_COLUMN_NAME is the segment):
1. size terms: ``tour_destination_size_terms`` (``land_use[columns].dot(coefficients)`` per segment of the selector)
   and the segment's column, zones with a positive size only;
2. sample: the tours (SIMULATE_CHOOSER_COLUMNS and CHOOSER_ID_COLUMN) joined with ``persons_merged``; skims from the
   chooser's origin column to the alternatives' zone; ``sampling.interaction_sample`` over the zones with the
   segment's SAMPLE_SPEC column, SAMPLE_SIZE draws per tour from the ``tours`` channel;
3. logsums: the sample with ``persons_merged``'s columns (the logsum settings' LOGSUM_CHOOSER_COLUMNS and the origin
   column), tour mode choice logsums with the segment as tour purpose, IN_PERIOD and OUT_PERIOD, on the padded
   tour-by-sample grid (``tour_mode_choice.location_logsums_grid``);
4. simulate: the sample with its size terms; ActivitySim's ``interaction_sample_simulate`` with the segment's SPEC
   column, padded to SAMPLE_SIZE columns, one more uniform per tour, on the same grid (``sampling.simulate_cells``);
   the destination and its logsum.
The destinations (and DEST_CHOICE_LOGSUM_COLUMN_NAME) are assigned into the tours table.  All pandas arithmetic stays
in numpy (``expressions.NUMPY``), as in the ActivitySim reference runs.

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
from ..tables import persons_merged, plain_tables
from . import tour_mode_choice as _tmc

STEPS = {
    14: ("joint_tour_destination", "joint_tour_destination.yaml", "joint"),
    17: ("non_mandatory_tour_destination", "non_mandatory_tour_destination.yaml", "non_mandatory"),
    21: ("atwork_subtour_destination", "atwork_subtour_destination.yaml", "atwork"),
}
_FUTURE = {21: {"SIZE_TERM_SELECTOR": "atwork", "SEGMENTS": ["atwork"], "ORIG_ZONE_ID": "workplace_zone_id"}}
TABLES = ("tours", "persons", "households", "land_use", "accessibility")
_REFUSED = ("preprocessor", "alts_preprocessor_sample", "alts_preprocessor_simulate", "ESTIMATION_SAMPLE_SIZE")


def size_terms_table(configs):
    """``abm.tables.size_terms.size_terms``: destination_choice_size_terms.csv indexed by segment."""
    return pd.read_csv(configs.path("destination_choice_size_terms.csv"), comment="#", index_col="segment")


# Adapted from ActivitySim 1.5.1: activitysim/abm/tables/size_terms.py (BSD-3-Clause).
def tour_destination_size_terms(land_use, size_terms, model_selector):
    """``abm.tables.size_terms.tour_destination_size_terms``: one column per segment of the selector."""
    if not land_use.index.is_monotonic_increasing:
        land_use = land_use.sort_index()
    terms = size_terms[size_terms.model_selector == model_selector].copy()
    del terms["model_selector"]
    missing = [c for c in terms.columns if c not in land_use.columns]
    if missing:
        raise _config.ConfigError(f"size terms name land-use columns that do not exist: {missing}")
    df = pd.DataFrame({key: land_use[row.index].dot(row) for key, row in terms.iterrows()}, index=land_use.index)
    if land_use.index.name != "zone_id":
        raise ValueError("land_use must be indexed by zone_id")
    df.index.name = land_use.index.name
    if df.isna().any(axis=None):
        raise ValueError("tour_destination_size_terms: NaN size terms")
    return df


def spec_for_segment(spec, segment):
    """``simulate.spec_for_segment``'s column: the segment's column of a segmented spec, else its only column
    (named 'coefficient' or the segment)."""
    if len(spec.columns) > 1:
        return spec[[segment]]
    if spec.columns[0] not in ("coefficient", segment):
        raise _config.ConfigError(f"spec column {spec.columns[0]!r} is neither 'coefficient' nor {segment!r}")
    return spec


class Model:
    """The configuration of a tour destination step, read once."""

    def __init__(self, configs, ordinal=17):
        if ordinal not in STEPS:
            raise ValueError(f"no tour destination step {ordinal}")
        self.ordinal = ordinal
        self.step, settings_file, self.category = STEPS[ordinal]
        s = dict(configs.settings(settings_file))
        for key, value in _FUTURE.get(ordinal, {}).items():  # ActivitySim's config.future_component_settings
            s.setdefault(key, value)
        for key in _REFUSED:
            if s.get(key):
                raise NotImplementedError(f"{settings_file}: {key} is not supported yet")
        self.settings = s
        self.sample_size = int(s["SAMPLE_SIZE"])
        self.segments = list(s["SEGMENTS"])
        self.segment_col = s.get("CHOOSER_SEGMENT_COLUMN_NAME")
        self.chooser_columns = list(s["SIMULATE_CHOOSER_COLUMNS"])
        self.chooser_id = s.get("CHOOSER_ID_COLUMN", "person_id")
        self.orig_col = s["CHOOSER_ORIG_COL_NAME"]
        self.alt_dest = s["ALT_DEST_COL_NAME"]
        self.logsum_column = s.get("DEST_CHOICE_LOGSUM_COLUMN_NAME")
        self.constants = dict(s.get("CONSTANTS") or {})
        self.in_period, self.out_period = s["IN_PERIOD"], s["OUT_PERIOD"]
        if isinstance(self.in_period, dict) or isinstance(self.out_period, dict):
            raise NotImplementedError("IN_PERIOD / OUT_PERIOD by purpose are not supported yet")
        coefficients = configs.model_coefficients(s)
        sample_spec, spec = configs.model_spec(s["SAMPLE_SPEC"]), configs.model_spec(s["SPEC"])
        self.sample_specs = {
            g: _config.eval_coefficients(spec_for_segment(sample_spec, g), coefficients) for g in self.segments
        }
        self.specs = {g: _config.eval_coefficients(spec_for_segment(spec, g), coefficients) for g in self.segments}
        self.size_terms = size_terms_table(configs)
        self.selector = s["SIZE_TERM_SELECTOR"]
        self.mode = _tmc.Model(configs, s["LOGSUM_SETTINGS"])
        # the reference runs' arithmetic: pandas never handed its elementwise arithmetic to numexpr there,
        # whatever the batch; the engine keeps it in numpy, so its results do not depend on how the tours are
        # batched
        self.logsum_numexpr = _expr.NUMPY
        self.keep_probabilities = False  # each Segment keeps its sample's probabilities when asked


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
    destination_logsums: pd.Series


@dataclass
class Result:
    segments: list
    tours: pd.DataFrame
    timing: dict = field(default_factory=dict)


def step_tours(model, tours):
    """The step's choosers: its category's tours (#17 refuses school-escort tours, which ActivitySim would set
    apart)."""
    if model.ordinal == 17 and "school_esc_outbound" in tours.columns:
        raise NotImplementedError("non_mandatory_tour_destination: school-escort tours are not supported yet")
    return tours[tours.tour_category == model.category]


def _choosers(model, tours, pm):
    pm = pm[[c for c in pm.columns if c in model.chooser_columns]]
    tours = tours[[c for c in tours.columns if c in model.chooser_columns or c == model.chooser_id]]
    out = pd.merge(tours, pm, left_on=model.chooser_id, right_index=True, how="left")
    return out if out.index.is_monotonic_increasing else out.sort_index()


# Adapted from ActivitySim 1.5.1: activitysim/abm/models/util/tour_destination.py (BSD-3-Clause).
def _locals(model, skims):
    d = {"skims": skims, "orig_col_name": skims.orig_key, "dest_col_name": skims.dest_key, "timeframe": "timeless"}
    d.update(model.constants)
    return d


def _logsums_grid(model, sample, chooser_cols, purpose, tables, skim_dict):
    """``location_logsums`` on the padded tour-by-sample grid (``tour_mode_choice.location_logsums_grid``): the long
    table's person columns once per tour (``persons_merged``'s logsum columns of the tour's person, which the merge on
    CHOOSER_ID_COLUMN puts on each of the tour's rows), the sample's columns per cell.  A name on both sides takes the
    merge's suffixes, ``_x`` the sample's and ``_y`` the person's.  The logsum of every sampled row, in order."""
    ids, cells, valid, first, _ = _sampling.pad_sample(sample)
    frame = chooser_cols.reindex(sample[model.chooser_id].to_numpy()[first])
    frame.index = pd.Index(ids, name=sample.index.name)
    clash = [c for c in frame.columns if c in cells]
    if clash:
        cells = {(f"{c}_x" if c in clash else c): v for c, v in cells.items()}
        frame = frame.rename(columns={c: f"{c}_y" for c in clash})
    return _tmc.location_logsums_grid(
        model.mode,
        frame,
        cells,
        valid.shape[1],
        valid,
        purpose,
        model.in_period,
        model.out_period,
        model.orig_col,
        model.alt_dest,
        tables,
        skim_dict,
    )[valid]


def run(model, tables, skim_dict, base_seed=0):
    """The whole step on a state's tables; returns the new tours table and every segment's intermediates."""
    tables = plain_tables(tables)
    t_start = time.perf_counter()
    timing = dict(size_terms=0.0, sample=0.0, logsums=0.0, simulate=0.0)
    tours = tables["tours"]
    pm = persons_merged(tables["persons"], tables["households"], tables["land_use"], tables["accessibility"])
    chosen = step_tours(model, tours)
    t0 = time.perf_counter()
    size = tour_destination_size_terms(tables["land_use"], model.size_terms, model.selector)
    timing["size_terms"] += time.perf_counter() - t0
    channel = Channel("tours", model.step, base_seed)
    segments, choice_parts, logsum_parts = [], [], []
    for name in model.segments:
        seg_tours = chosen[chosen[model.segment_col] == name] if model.segment_col else chosen.copy()
        terms = size[[name]].copy()
        terms.columns = ["size_term"]
        terms = terms[terms.size_term > 0]
        if len(terms) == 0:
            raise ValueError(f"{model.step}: no zone with a positive size for {name}")
        if len(seg_tours) == 0:
            continue
        t0 = time.perf_counter()
        choosers = _choosers(model, seg_tours, pm)
        skim_origin = model.orig_col if model.orig_col != terms.index.name else f"{model.orig_col}_chooser"
        sample_skims = skim_dict.wrap(skim_origin, terms.index.name)
        sample, probs, rands, draws = _sampling.interaction_sample(
            choosers,
            terms,
            model.sample_specs[name],
            model.sample_size,
            model.alt_dest,
            channel,
            locals_d=_locals(model, sample_skims),
            skims=[sample_skims],
            keep_probabilities=model.keep_probabilities,
        )
        sample[model.chooser_id] = choosers[model.chooser_id]
        t1 = time.perf_counter()
        chooser_cols = _tmc.logsum_chooser_columns(model.mode, pm, model.orig_col)
        with _expr.numexpr_threshold(model.logsum_numexpr):
            ls = _logsums_grid(model, sample, chooser_cols, name, tables, skim_dict)
        sample["mode_choice_logsum"] = ls
        t2 = time.perf_counter()
        sample["size_term"] = _expr.reindex(terms.size_term, sample[model.alt_dest])
        sim_skims = skim_dict.wrap(model.orig_col, model.alt_dest)
        choices, dest_logsums, details = _sampling.simulate_cells(
            choosers,
            sample,
            model.specs[name],
            model.alt_dest,
            channel,
            locals_d=_locals(model, sim_skims),
            skims=[sim_skims],
            want_logsums=model.logsum_column is not None,
            padded_count=model.sample_size,
        )
        t3 = time.perf_counter()
        timing["sample"] += t1 - t0
        timing["logsums"] += t2 - t1
        timing["simulate"] += t3 - t2
        segments.append(Segment(name, choosers.index, sample, probs, rands, draws, ls, details, choices, dest_logsums))
        choice_parts.append(choices)
        if dest_logsums is not None:
            logsum_parts.append(dest_logsums)
    chosen = chosen.copy()
    chosen["destination"] = pd.concat(choice_parts) if choice_parts else pd.Series(dtype=np.int64)
    out = tours.copy()
    _expr.assign_in_place(out, chosen[["destination"]])
    if model.logsum_column is not None:
        chosen[model.logsum_column] = pd.concat(logsum_parts) if logsum_parts else pd.Series(dtype=np.float64)
        _expr.assign_in_place(out, chosen[[model.logsum_column]])
    if out["destination"].isna().any():
        raise ValueError(f"{model.step}: tours left without a destination")
    timing["step"] = time.perf_counter() - t_start
    return Result(segments, out, timing)
