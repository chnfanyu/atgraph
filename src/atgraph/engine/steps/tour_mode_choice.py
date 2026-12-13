"""#19 tour_mode_choice_simulate and #23 atwork_subtour_mode_choice, following ActivitySim 1.5.1
(``activitysim.abm.models.tour_mode_choice``, ``atwork_subtour_mode_choice`` and ``util.mode``).

Scope: one-zone systems, no transit virtual path builder, no school-escort tours, no estimation, no
tracing, no trip-mode-choice logsums for tours (``COMPUTE_TRIP_MODE_CHOICE_LOGSUMS``) and no
``annotate_tours`` (each is refused, not ignored).

#19, for every tour (every tour is a primary tour at this step):

1. ``primary_tours_merged``: the tours joined with ``persons_merged`` on ``person_id`` (suffixes '' and
   '_r');
2. ``tour_purpose``: the tour type, or 'univ' for the school tours of university students (ActivitySim's
   expression, kept as written);
3. per tour purpose (pandas' sorted groups of the observed values): that purpose's coefficients join the
   constants and the skims as locals; ``in_period`` and ``out_period`` from ``end`` and ``start``; the
   preprocessors assign their columns (the chooser under its DF alias and as ``df``); a ``tour_id`` column
   when the chooser lacks one; the spec's expression values;
4. utilities, the nested logit's probabilities, and logsums
   when the settings name a logsum column;
5. one random number per tour from the ``tours`` channel; the choice (``tour_mode``, categorical with ''
   first) assigned into the tours table twice, as ActivitySim does (``primary_tours`` and ``all_tours`` are the
   same table), so the second assignment leaves the categories sorted.

#23 is the same for the at-work subtours, with ActivitySim's differences: the subtours are joined with
``persons_merged`` with pandas' default suffixes ('_x', '_y'); the origin is ``workplace_zone_id``; one
segment, 'atwork'; no ``do_skims``; the step name of the random numbers is ``atwork_subtour_mode_choice``.

``evaluate`` does 1-4 (3-4 for #23) for any chooser table built like ``choosers``'s, so the expectation
layers can ask for probabilities at other destinations or periods with the same code.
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
from .. import speed
from ..los import TimePeriods
from ..random import Channel
from ..tables import persons_merged, plain, plain_tables

STEPS = {19: "tour_mode_choice_simulate", 23: "atwork_subtour_mode_choice"}
SEGMENT = "tour_purpose"
_REFUSED = ("COMPUTE_TRIP_MODE_CHOICE_LOGSUMS", "annotate_tours", "tvpb_mode_path_types")


class Model:
    """The configuration of #19 and #23 (one settings file, ActivitySim's), read once."""

    def __init__(self, configs, settings_file="tour_mode_choice.yaml"):
        self.configs = configs
        s = configs.settings(settings_file)
        for key in _REFUSED:
            if s.get(key):
                raise NotImplementedError(f"{settings_file}: {key} is not supported yet")
        self.settings = s
        self.spec = configs.model_spec(s["SPEC"])
        self.alternatives = list(self.spec.columns)
        if s.get("LOGIT_TYPE", "MNL") != "NL":
            raise NotImplementedError("tour_mode_choice: only the nested logit form is supported yet")
        self.nests = s["NESTS"]
        if sorted(_logit.leaf_names(self.nests)) != sorted(self.alternatives):
            raise _config.ConfigError("nest leaves differ from the spec's alternatives")
        self.constants = dict(s.get("CONSTANTS") or {})
        self.preprocessors = self.preprocessors_named("preprocessor")
        self.logsum_column = s.get("MODE_CHOICE_LOGSUM_COLUMN_NAME")
        self.global_constants = configs.global_constants()
        self.periods = TimePeriods.from_configs(configs)
        self._segments = {}

    def preprocessors_named(self, name):
        """The settings' preprocessor called ``name`` (``preprocessor``, or a location model's LOGSUM_PREPROCESSOR such
        as ``nontour_preprocessor``): [(spec, TABLES, DF)]; empty when the settings have none of that name."""
        pre = self.settings.get(name) or []
        pre = pre if isinstance(pre, list) else [pre]
        return [(self.configs.assignment_spec(p["SPEC"]), list(p.get("TABLES") or []), p.get("DF", "df")) for p in pre]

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
    columns: pd.DataFrame  # per chooser: the periods and the preprocessor's columns (choosers' order)
    timing: dict = field(default_factory=dict)


@dataclass
class Result:
    evaluation: Evaluation
    rands: np.ndarray
    choices: np.ndarray  # positions in ``alternatives``
    tour_mode: pd.Series
    logsum: pd.Series | None
    tours: pd.DataFrame  # the tours table with the step's columns
    weight: np.ndarray | None = None  # in a world (``run``'s ``world``): each chooser's weight; None in a run
    positive: np.ndarray | None = None  # with ``world`` or ``weigh``: each chooser's number of modes with P > 0


def kth_positive(probabilities, drawn, k):
    """World ``k`` of a mode choice (Stage 5): every chooser takes the k-th of its alternatives that have a probability
    above zero, in the alternatives' order, and weighs that probability; a chooser with fewer such alternatives keeps
    the alternative it drew and weighs 0.  Summed over k = 1, 2, ..., the weights of a chooser are its probabilities,
    each alternative once.  Returns (positions in the alternatives, weights)."""
    if k < 1:
        raise ValueError(f"a world is numbered from 1, not {k}")
    positive = probabilities > 0
    rank = np.cumsum(positive, axis=1)
    has = rank[:, -1] >= k
    at = np.argmax(positive & (rank == k), axis=1)
    return np.where(has, at, drawn), np.where(has, probabilities[np.arange(len(at)), at], 0.0)


def choosers(model, tables, ordinal):
    """#19's ``primary_tours_merged`` with ``tour_purpose``, or #23's ``subtours_merged``."""
    if ordinal not in STEPS:
        raise ValueError(f"tour mode choice is step 19 or 23, not {ordinal}")
    if "school_escort_tours" in tables:
        raise NotImplementedError("tour_mode_choice: school-escort tours are not supported yet")
    tours = tables["tours"]
    pm = persons_merged(tables["persons"], tables["households"], tables["land_use"], tables["accessibility"])
    if ordinal == 19:
        if (tours.tour_category == "atwork").any():
            raise ValueError("tour_mode_choice_simulate: at-work subtours among the primary tours")
        merged = pd.merge(tours, pm, left_on="person_id", right_index=True, how="left", suffixes=("", "_r"))
        not_university = (merged.tour_type != "school") | ~(
            merged.is_university.astype(bool) if "is_university" in merged.columns else False
        )
        merged["tour_purpose"] = merged.tour_type.where(not_university, "univ")
        index = tours.index
    else:
        subtours = tours[tours.tour_category == "atwork"]
        merged = pd.merge(subtours, pm, left_on="person_id", right_index=True, how="left")
        index = subtours.index
    if not merged.index.equals(index):
        raise ValueError("the merged choosers lost or reordered tours")
    merged.attrs = {}
    return merged


def _skims(skim_dict, ordinal):
    o = "home_zone_id" if ordinal == 19 else "workplace_zone_id"
    d = "destination"
    skims = {
        "odt_skims": skim_dict.wrap_3d(o, d, "out_period"),
        "dot_skims": skim_dict.wrap_3d(d, o, "in_period"),
        "odr_skims": skim_dict.wrap_3d(o, d, "in_period"),
        "dor_skims": skim_dict.wrap_3d(d, o, "out_period"),
        "od_skims": skim_dict.wrap(o, d),
    }
    if ordinal == 19:
        skims["do_skims"] = skim_dict.wrap(d, o)
    skims.update(orig_col_name=o, dest_col_name=d, out_time_col_name="start", in_time_col_name="end")
    return skims


def _compiled_evaluate():
    from ..compiled import tour_mode

    return tour_mode.evaluate


@speed.faster("compile", _compiled_evaluate)
def evaluate(model, merged, tables, skim_dict, ordinal):
    """Steps 3-4 for every row of ``merged`` (a ``choosers`` table, or one built like it)."""
    n, A = len(merged), len(model.alternatives)
    U = np.full((n, A), np.nan)
    P = np.full((n, A), np.nan)
    L = np.full(n, np.nan)
    utilities_locals = _expr.local_utilities(model.global_constants)
    timing = dict(preprocessor=0.0, expressions=0.0, utilities=0.0, logit=0.0)
    groups = merged.groupby(SEGMENT, observed=True) if ordinal == 19 else [("atwork", merged)]
    columns, done = [], 0
    for segment, rows in groups:
        rows = rows.copy()
        coefficients, spec, nests = model.segment(str(segment))
        if list(spec.columns) != model.alternatives:
            raise ValueError("segment spec columns differ from the alternatives")
        skims = _skims(skim_dict, ordinal)
        locals_dict = dict(model.constants)
        locals_dict.update(skims)
        locals_dict.update(coefficients)
        t0 = time.perf_counter()
        if "in_period" in rows or "out_period" in rows:
            raise ValueError("the choosers already have in_period or out_period")
        rows["in_period"] = model.periods.label(rows[skims["in_time_col_name"]], as_cat=True)
        rows["out_period"] = model.periods.label(rows[skims["out_time_col_name"]], as_cat=True)
        before = list(rows.columns)
        _expr.set_targets(rows, skims)
        for pre_spec, table_names, alias in model.preprocessors:
            pre_locals = dict(utilities_locals)
            pre_locals.update(locals_dict)
            pre_locals.update(skims)
            pre_locals["skim_dict"] = skim_dict
            helpers = {t: plain(tables[t]) for t in table_names}
            results = _expr.compute_columns(rows, pre_spec.copy(), helpers, pre_locals, df_alias=alias)
            _expr.assign_in_place(rows, results)
        if rows.index.name not in rows:
            rows[rows.index.name] = rows.index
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
        columns.append(rows[["in_period", "out_period"] + [c for c in rows.columns if c not in before]])
        done += len(rows)
    if done != n:
        raise ValueError(f"{n - done} choosers have no {SEGMENT}")
    cols = pd.concat(columns).reindex(merged.index) if columns else pd.DataFrame(index=merged.index)
    return Evaluation(list(model.alternatives), U, P, L, cols, timing)


def _kept_run():
    from .. import kept

    return kept.tour_mode_run


@speed.faster("share", _kept_run)
def run(model, tables, skim_dict, ordinal, base_seed=0, world=None, weigh=False):
    """The whole step on a state's tables; returns the new tours table and what produced it.  ``world`` (Stage 5): the
    k of ``kth_positive``; the random numbers are drawn as in a run and then not used, and ``Result.weight`` holds the
    choosers' weights.  ``weigh`` without a world: ``Result.weight`` holds the probability of each drawn choice."""
    tables = plain_tables(tables)
    merged = choosers(model, tables, ordinal)
    ev = evaluate(model, merged, tables, skim_dict, ordinal)
    bad = np.abs(ev.probabilities.sum(axis=1) - 1) > 0.001
    if bad.any():
        raise ValueError(f"{int(bad.sum())} tours have probabilities that do not sum to one")
    channel = Channel("tours", STEPS[ordinal], base_seed)
    rands = channel.random_for_rows(merged.index.to_numpy(), 1)[:, 0]
    choice = _logit.make_choices(ev.probabilities, rands)
    weight = positive = None
    if world is not None:
        choice, weight = kth_positive(ev.probabilities, choice, world)
    elif weigh:
        weight = ev.probabilities[np.arange(len(choice)), choice]
    if weight is not None:
        positive = (ev.probabilities > 0).sum(axis=1)
    alts = np.asarray(ev.alternatives, dtype=object)
    mode = pd.Series(alts[choice], index=merged.index).astype(pd.CategoricalDtype([""] + list(ev.alternatives)))
    new = pd.DataFrame({"tour_mode": mode})
    logsum = None
    if model.logsum_column:
        logsum = pd.Series(ev.logsums, index=merged.index)
        new[model.logsum_column] = logsum
    tours = tables["tours"].copy()
    _expr.assign_in_place(tours, new.copy())
    if ordinal == 19:
        # ActivitySim assigns the choices into ``primary_tours`` and then into ``all_tours``, which are the same
        # table; the second assignment finds the column and re-sorts its categories (union_categoricals)
        _expr.assign_in_place(tours, new.copy())
    return Result(ev, rands, choice, mode, logsum, tours, weight, positive)


# ---------------------------------------------------------------- location choice logsums
def logsum_chooser_columns(model, pm, orig_col):
    """``logsums.filter_chooser_columns``: the settings' LOGSUM_CHOOSER_COLUMNS, the origin column appended when
    missing, those that ``persons_merged`` has."""
    columns = list(model.settings.get("LOGSUM_CHOOSER_COLUMNS") or [])
    if orig_col and orig_col not in columns:
        columns.append(orig_col)
    return pm[[c for c in columns if c in pm.columns]]


def period_logsums(model, rows, purpose, orig, dest, tables, skim_dict, preprocessors=None):
    """The tour mode choice logsum of every row of ``rows``, which carry their own ``out_period``, ``in_period``
    (labelled as the skims label them) and ``duration``: the scheduling steps' ``_compute_logsums`` when the logsum
    can read the duration (a tdd alternative's periods per row).  ``rows`` is changed in place
    by the preprocessor, as ActivitySim's choosers are."""
    preprocessors = model.preprocessors if preprocessors is None else preprocessors
    coefficients, spec, nests = model.segment(str(purpose))
    skims = _period_skims(skim_dict, orig, dest)
    wrappers = list(skims.values())
    locals_dict = dict(model.constants)
    locals_dict.update(coefficients)
    locals_dict.update(skims)
    locals_dict.update(orig_col_name=orig, dest_col_name=dest)
    utilities_locals = _expr.local_utilities(model.global_constants)
    if preprocessors:
        _expr.set_targets(rows, wrappers)
        for pre_spec, table_names, alias in preprocessors:
            pre_locals = dict(utilities_locals)
            pre_locals.update(locals_dict)
            pre_locals["skim_dict"] = skim_dict
            helpers = {t: plain(tables[t]) for t in table_names}
            results = _expr.compute_columns(rows, pre_spec.copy(), helpers, pre_locals, df_alias=alias)
            _expr.assign_in_place(rows, results)
    _expr.set_targets(rows, wrappers)
    env = dict(utilities_locals)
    env.update(locals_dict)
    X = _expr.expression_values(spec, rows, env)
    u = _expr.utilities(X, spec.to_numpy())
    _, logsums = _logit.nested_logit(u, model.alternatives, nests)
    return logsums


def _period_skims(skim_dict, orig, dest):
    return {
        "odt_skims": skim_dict.wrap_3d(orig, dest, "out_period"),
        "dot_skims": skim_dict.wrap_3d(dest, orig, "in_period"),
        "odr_skims": skim_dict.wrap_3d(orig, dest, "in_period"),
        "dor_skims": skim_dict.wrap_3d(dest, orig, "out_period"),
        "od_skims": skim_dict.wrap(orig, dest),
    }


def period_logsums_grid(
    model, frame, columns, valid, purpose, orig, dest, tables, skim_dict, preprocessors=None, alt_frame=None
):
    """``period_logsums`` on a grid (``grid``'s mode choice): ``frame`` holds the long table's chooser columns, one
    row per chooser; ``columns`` the grid's columns (per-cell ones such as each candidate destination).  The logsum of
    every cell (NaN outside ``valid``), the value ``period_logsums`` gives the long table's row; ``frame`` and
    ``columns`` get the preprocessor's columns, as ActivitySim's rows do.  ``alt_frame``: the alternatives' rows when
    the grid has alternative columns (#10's periods)."""
    preprocessors = model.preprocessors if preprocessors is None else preprocessors
    coefficients, spec, nests = model.segment(str(purpose))
    locals_dict = dict(model.constants)
    locals_dict.update(coefficients)
    locals_dict.update(_period_skims(skim_dict, orig, dest))
    locals_dict.update(orig_col_name=orig, dest_col_name=dest)
    utilities_locals = _expr.local_utilities(model.global_constants)
    store = skim_dict.store
    for pre_spec, table_names, alias in preprocessors:
        pre_locals = dict(utilities_locals)
        pre_locals.update(locals_dict)
        pre_locals["skim_dict"] = skim_dict
        helpers = {t: plain(tables[t]) for t in table_names}
        on_choosers, on_grid = _grid.assign(
            pre_spec.copy(), frame, columns, store, pre_locals, helpers, alias, alt_frame=alt_frame
        )
        _grid.apply_assigned(frame, columns, on_choosers, on_grid)
    env = dict(utilities_locals)
    env.update(locals_dict)
    return _grid.mode_choice_logsums(
        spec, columns, store, env, model.alternatives, nests, valid, frame=frame, alt_frame=alt_frame
    )


def location_logsums_grid(
    model,
    choosers,
    cells,
    width,
    valid,
    purpose,
    in_period,
    out_period,
    orig,
    dest,
    tables,
    skim_dict,
    preprocessors=None,
):
    """ActivitySim's ``logsums.compute_location_choice_logsums`` with the periods fixed by the destination model's
    settings (``in_period`` and ``out_period`` labelled as the skims label them, ``duration`` their difference; the
    preprocessor, ``preprocessors`` or the model's; the spec's utilities, a fixed-order sum; the nested logit's
    root logsum) on the padded grid of each chooser's candidate destinations: ``choosers`` the logsum
    chooser columns (one row per chooser, ``logsum_chooser_columns``), ``cells`` the sample's columns per cell (the
    destination in ``dest``); the periods and duration the destination model's, per chooser as on every ActivitySim row.
    The logsum of every cell, NaN outside ``valid``.  A name in both ``choosers`` and ``cells`` is refused, as the
    long table's join refuses it (a caller that merges applies its suffixes first)."""
    clash = sorted(set(choosers.columns) & set(cells))
    if clash:
        raise ValueError(f"location_logsums_grid: the choosers and the sample share columns {clash}")
    frame = choosers.copy()
    if any(c in frame or c in cells for c in ("in_period", "out_period", "duration")):
        raise ValueError("location_logsums_grid: the choosers already have periods or a duration")
    frame["in_period"] = model.periods.label(pd.Series(in_period, index=frame.index), as_cat=True)
    frame["out_period"] = model.periods.label(pd.Series(out_period, index=frame.index), as_cat=True)
    frame["duration"] = in_period - out_period
    columns = _grid.Columns(frame, None, cells, m=width)
    return period_logsums_grid(
        model, frame, columns, valid, purpose, orig, dest, tables, skim_dict, preprocessors=preprocessors
    )
