"""#30 trip_mode_choice, following ActivitySim 1.5.1 ``activitysim.abm.models.trip_mode_choice``.

Scope: one-zone systems, no transit virtual path builder, no school-escort tours, no estimation, no
tracing, no ``CHOOSER_COLS_TO_KEEP`` and no ``annotate_trips`` (each is refused, not ignored).

For every trip:

1. the ``TOURS_MERGED_CHOOSER_COLUMNS`` that trips lack, from ``tours_merged`` (tours joined with
   persons, households, land use and accessibility);
2. ``trip_period``: the skim time period of ``depart``;
3. per primary purpose (in category order): that purpose's coefficients join the model constants as
   locals; the preprocessor assigns its columns; the spec's expressions give the expression values;
4. utilities (fixed-order sum over the spec rows), the nested logit's probabilities and logsum;
5. one random number from the ``trips`` channel; the choice (``trip_mode``, categorical with '' first)
   and ``mode_choice_logsum``.

``evaluate`` does 1-4 for any chooser table with the trips' columns, so the expectation layers can ask
for probabilities at other destinations or periods with the same code.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .. import config as _config
from .. import expressions as _expr
from .. import grid as _grid
from .. import logit as _logit
from ..los import TimePeriods
from ..random import Channel
from ..tables import persons_merged, plain, plain_tables, tours_merged

STEP = "trip_mode_choice"
SEGMENT = "primary_purpose"
_REFUSED = ("CHOOSER_COLS_TO_KEEP", "annotate_trips", "tvpb_mode_path_types")


class Model:
    """The configuration of #30, read once."""

    def __init__(self, configs, settings_file="trip_mode_choice.yaml"):
        self.configs = configs
        s = configs.settings(settings_file)
        for key in _REFUSED:
            if s.get(key):
                raise NotImplementedError(f"{settings_file}: {key} is not supported yet")
        self.settings = s
        self.spec = configs.model_spec(s["SPEC"])
        self.alternatives = list(self.spec.columns)
        logit_type = s.get("LOGIT_TYPE", "MNL")
        if logit_type != "NL":
            raise NotImplementedError("trip_mode_choice: only the nested logit form is supported yet")
        self.nests = s["NESTS"]
        if sorted(_logit.leaf_names(self.nests)) != sorted(self.alternatives):
            raise _config.ConfigError("nest leaves differ from the spec's alternatives")
        self.constants = dict(s.get("CONSTANTS") or {})
        pre = s.get("preprocessor") or []
        pre = pre if isinstance(pre, list) else [pre]
        self.preprocessors = []
        for p in pre:
            if p.get("DF", "df") != "df":
                raise NotImplementedError("preprocessor DF other than 'df' is not supported yet")
            self.preprocessors.append((configs.assignment_spec(p["SPEC"]), list(p.get("TABLES") or [])))
        self.tours_columns = list(s.get("TOURS_MERGED_CHOOSER_COLUMNS") or [])
        self.logsum_column = s.get("MODE_CHOICE_LOGSUM_COLUMN_NAME", "mode_choice_logsum")
        self.global_constants = configs.global_constants()
        self.periods = TimePeriods.from_configs(configs)
        self._segments = {}

    def segment(self, name):
        """(coefficients, spec with coefficient values, nest tree with coefficient values) of a segment."""
        hit = self._segments.get(name)
        if hit is None:
            coefficients = self.configs.segment_coefficients(self.settings, name)
            spec = _config.eval_coefficients(self.spec, coefficients)
            nests = _config.nest_spec_with_coefficients(self.nests, coefficients)
            hit = self._segments[name] = (coefficients, spec, nests)
        return hit


@dataclass
class Evaluation:
    """Per chooser (rows in the choosers' order): utilities, probabilities (alternatives order), logsums."""

    alternatives: list
    utilities: np.ndarray
    probabilities: np.ndarray
    logsums: np.ndarray
    timing: dict = field(default_factory=dict)


@dataclass
class Result:
    evaluation: Evaluation
    rands: np.ndarray
    choices: np.ndarray  # positions in ``alternatives``
    trip_mode: pd.Series
    logsum: pd.Series
    trips: pd.DataFrame  # the trips table with the two new columns


def choosers(model, tables):
    """``trips_merged`` with ``trip_period`` (steps 1-2)."""
    trips = tables["trips"]
    cols = [c for c in model.tours_columns if c not in trips.columns]
    if cols:
        pm = persons_merged(tables["persons"], tables["households"], tables["land_use"], tables["accessibility"])
        tm = tours_merged(tables["tours"], pm)[cols]
    else:
        tm = pd.DataFrame()
    merged = pd.merge(trips, tm, left_on="tour_id", right_index=True, how="left")
    if not merged.index.equals(trips.index):
        raise ValueError("trips_merged lost or reordered trips")
    if "trip_period" in merged:
        raise ValueError("trips already have a trip_period column")
    merged["trip_period"] = model.periods.label(merged["depart"], as_cat=True)
    merged.attrs = {}
    return merged


def _skim_wrappers(skim_dict):
    return {
        "odt_skims": skim_dict.wrap_3d("origin", "destination", "trip_period"),
        "dot_skims": skim_dict.wrap_3d("destination", "origin", "trip_period"),
        "od_skims": skim_dict.wrap("origin", "destination"),
    }


def evaluate(model, merged, tables, skim_dict):
    """Steps 3-4 for every row of ``merged`` (a ``choosers`` table, or one built like it)."""
    n, A = len(merged), len(model.alternatives)
    U = np.full((n, A), np.nan)
    P = np.full((n, A), np.nan)
    L = np.full(n, np.nan)
    constants = dict(model.constants)
    constants.update(
        ORIGIN="origin",
        DESTINATION="destination",
        MIN_PER_PERIOD=model.periods.period_minutes,
        PERIODS_PER_HOUR=60 / model.periods.period_minutes,
    )
    utilities_locals = _expr.local_utilities(model.global_constants)
    timing = dict(preprocessor=0.0, expressions=0.0, utilities=0.0, logit=0.0)
    done = 0
    for segment, rows in merged.groupby(SEGMENT, observed=True):
        rows = rows.copy()
        coefficients, spec, nests = model.segment(segment)
        if list(spec.columns) != model.alternatives:
            raise ValueError("segment spec columns differ from the alternatives")
        locals_dict = dict(constants)
        locals_dict.update(coefficients)
        skims = _skim_wrappers(skim_dict)
        t0 = time.perf_counter()
        if model.preprocessors:
            _expr.set_targets(rows, skims)
            pre_locals = dict(utilities_locals)
            pre_locals.update(locals_dict)
            pre_locals.update(skims)
            pre_locals["skim_dict"] = skim_dict
            for pre_spec, table_names in model.preprocessors:
                helpers = {t: plain(tables[t]) for t in table_names}
                results = _expr.compute_columns(rows, pre_spec.copy(), helpers, pre_locals)
                _expr.assign_in_place(rows, results)
        locals_dict.update(skims)
        locals_dict["timeframe"] = "trip"
        _expr.set_targets(rows, skims)
        env = dict(utilities_locals)
        env.update(locals_dict)
        t1 = time.perf_counter()
        X = _expr.expression_values(spec, rows, env)
        t2 = time.perf_counter()
        u = _expr.utilities(X, spec.to_numpy())
        t3 = time.perf_counter()
        p, ls = _logit.nested_logit(u, model.alternatives, nests)
        t4 = time.perf_counter()
        timing["preprocessor"] += t1 - t0
        timing["expressions"] += t2 - t1
        timing["utilities"] += t3 - t2
        timing["logit"] += t4 - t3
        at = merged.index.get_indexer(rows.index)
        if (at < 0).any():
            raise ValueError("segment rows not found in the choosers")
        U[at], P[at], L[at] = u, p, ls
        done += len(rows)
    if done != n:
        raise ValueError(f"{n - done} choosers have no {SEGMENT}")
    return Evaluation(list(model.alternatives), U, P, L, timing)


def run(model, tables, skim_dict, base_seed=0):
    """The whole step on a state's tables; returns the new trips table and what produced it."""
    tables = plain_tables(tables)
    merged = choosers(model, tables)
    ev = evaluate(model, merged, tables, skim_dict)
    bad = np.abs(ev.probabilities.sum(axis=1) - 1) > 0.001
    if bad.any():
        raise ValueError(f"{int(bad.sum())} trips have probabilities that do not sum to one")
    channel = Channel("trips", STEP, base_seed)
    rands = channel.random_for_rows(merged.index.to_numpy(), 1)[:, 0]
    choice = _logit.make_choices(ev.probabilities, rands)
    alts = np.asarray(ev.alternatives, dtype=object)
    mode = pd.Series(alts[choice], index=merged.index).astype(pd.CategoricalDtype([""] + list(ev.alternatives)))
    logsum = pd.Series(ev.logsums, index=merged.index)
    trips = tables["trips"].copy()
    for c in ("trip_mode", model.logsum_column):
        if c in trips:
            raise ValueError(f"trips already have {c}")
    _expr.assign_in_place(trips, pd.DataFrame({"trip_mode": mode, model.logsum_column: logsum}))
    return Result(ev, rands, choice, mode, logsum, trips)


# ---------------------------------------------------------------- trip destination logsums (#26)
def leg_logsums_grid(model, frame, columns, valid, purpose, tables, skim_dict, locals_dict, skims):
    """ActivitySim's ``trip_destination.compute_ood_logsums`` (the trip mode choice logsum with ``purpose``'s
    coefficients and nests over the wrappers in ``skims``, keyed by the columns ``locals_dict`` names as ORIGIN and
    DESTINATION; the preprocessor first, its columns kept, as ActivitySim runs it on its choosers in place; the spec's
    utilities, a fixed-order sum; the nested logit's root logsum) on the padded grid of each trip's candidate stops
    (``grid``'s mode choice): ``frame`` holds the long table's chooser columns (one row per trip), ``columns`` the
    grid's (the sample's per cell).  Both carry the preprocessor's columns from one leg to the next, as ActivitySim's
    choosers do.  The logsum of every cell (NaN outside ``valid``), the value ActivitySim gives the long table's row."""
    coefficients, spec, nests = model.segment(str(purpose))
    if list(spec.columns) != model.alternatives:
        raise ValueError("segment spec columns differ from the alternatives")
    utilities_locals = _expr.local_utilities(model.global_constants)
    store = skim_dict.store
    if model.preprocessors:
        pre_locals = dict(utilities_locals)
        pre_locals.update(locals_dict)
        pre_locals.update(skims)
        pre_locals["skim_dict"] = skim_dict
        for pre_spec, table_names in model.preprocessors:
            helpers = {t: plain(tables[t]) for t in table_names}
            on_choosers, on_grid = _grid.assign(pre_spec.copy(), frame, columns, store, pre_locals, helpers, "df")
            _grid.apply_assigned(frame, columns, on_choosers, on_grid)
    env = dict(utilities_locals)
    env.update(locals_dict)
    return _grid.mode_choice_logsums(spec, columns, store, env, model.alternatives, nests, valid, frame=frame)
