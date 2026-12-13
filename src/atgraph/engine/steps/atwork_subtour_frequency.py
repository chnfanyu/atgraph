"""#20 atwork_subtour_frequency, following ActivitySim 1.5.1 ``activitysim.abm.models.atwork_subtour_frequency``.

Scope: no estimation and no tracing; table annotations in the settings are refused, not ignored (ARC has none); the
tours table must not hold subtours or an ``atwork_subtour_frequency`` column yet.  No work tour (a few households, as
Stage 5's worlds take them): ActivitySim's ``add_null_results``, the column all NaN and no subtour.

1. Choosers: the work tours merged with ``persons_merged`` on ``person_id`` (``pd.merge`` with its default
   suffixes; the work tours' index and order).
2. The preprocessors (ARC: ``atwork_subtour_frequency_annotate_tours_preprocessor``, with ``land_use``, the
   parent's ``tours`` and ``joint_tour_participants`` as helper tables), assigned in place.
3. The spec's expression values with the model constants as locals; utilities; the
   logit (ARC: MNL over no_subtours, eat, business1, maint, business2, eat_business); one uniform per work tour
   from the ``tours`` channel (step ``atwork_subtour_frequency``); the choice as the alternative's name,
   categorical with the alternatives then ''.
4. ``tours.atwork_subtour_frequency``: the choice, missing for the other tours; the subtours from
   ``process_atwork_subtours`` (counts from ``atwork_subtour_frequency_alternatives.csv``; person, household and
   the parent's tour number from the work tour, whose destination is the origin; canonical ids with the parent's
   tour number), ``tour_type`` categorical with the alternatives' columns then 'atwork'; the tours table extended
   as ``State.extend_table`` extends it (categories unioned and sorted; '' for the subtours where the column is
   text, or categorical with '').
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .. import config as _config
from .. import expressions as _expr
from .. import logit as _logit
from ..canonical_ids import canonical_tours
from ..random import Channel
from ..tables import extend_table, persons_merged, plain_tables
from ..tour_frequency import process_atwork_subtours

STEP = "atwork_subtour_frequency"
COLUMN = "atwork_subtour_frequency"
TABLES = ("tours", "persons", "households", "land_use", "accessibility", "joint_tour_participants")
_REFUSED = ("annotate_tables", "annotate_tours", "annotate_persons", "annotate_households")


class Model:
    """The configuration of #20, read once."""

    def __init__(self, configs, settings_file="atwork_subtour_frequency.yaml"):
        s = configs.settings(settings_file)
        for key in _REFUSED:
            if s.get(key):
                raise NotImplementedError(f"{settings_file}: {key} is not supported yet")
        self.settings = s
        self.coefficients = configs.model_coefficients(s)
        self.spec = _config.eval_coefficients(configs.model_spec(s["SPEC"]), self.coefficients)
        self.alternatives_names = list(self.spec.columns)
        logit_type = s.get("LOGIT_TYPE", "MNL")
        self.nests = None
        if logit_type == "NL":
            self.nests = s["NESTS"]
        elif logit_type != "MNL":
            raise NotImplementedError(f"{settings_file}: LOGIT_TYPE {logit_type!r}")
        self.constants = dict(s.get("CONSTANTS") or {})
        self.global_constants = configs.global_constants()
        pre = s.get("preprocessor") or []
        pre = pre if isinstance(pre, list) else [pre]
        self.preprocessors = [
            (configs.assignment_spec(p["SPEC"]), list(p.get("TABLES") or []), p.get("DF", "df")) for p in pre
        ]
        self.alternatives = configs.model_alts("atwork_subtour_frequency_alternatives.csv", set_index="alt")
        self.possible_tours = canonical_tours(configs)


@dataclass
class Result:
    choosers: pd.Index  # the work tours, in the tours table's order
    utilities: np.ndarray
    probabilities: np.ndarray
    rands: np.ndarray
    choices: np.ndarray  # int32 positions in the spec's alternatives
    labels: pd.Series  # the choices as names (categorical), on the work tours
    subtours: pd.DataFrame  # the tours born (before the tours table is extended)
    tours: pd.DataFrame  # the extended tours table
    timing: dict = field(default_factory=dict)


def locals_for(model):
    env = _expr.local_utilities(model.global_constants)
    env.update(model.constants)
    return env


def choosers(model, tables):
    """The work tours merged with ``persons_merged``, with the preprocessors' columns."""
    tours = tables["tours"]
    work_tours = tours[tours.tour_type == "work"]
    merged = persons_merged(tables["persons"], tables["households"], tables["land_use"], tables["accessibility"])
    rows = pd.merge(work_tours, merged, left_on="person_id", right_index=True)
    if not rows.index.equals(work_tours.index):
        raise ValueError("atwork_subtour_frequency: the merge changed the work tours' rows")
    for spec, table_names, alias in model.preprocessors:
        helpers = {t: tables[t] for t in table_names}
        results = _expr.compute_columns(rows, spec.copy(), helpers, locals_for(model), df_alias=alias)
        _expr.assign_in_place(rows, results)
    return rows


def evaluate(model, rows):
    X = _expr.expression_values(model.spec, rows, locals_for(model))
    U = _expr.utilities(X, model.spec.to_numpy())
    if model.nests is not None:
        P, _ = _logit.nested_logit(U, model.alternatives_names, model.nests)
    else:
        P = _logit.utils_to_probs(U)
    return U, P


def run(model, tables, base_seed=0):
    """The whole step on a state's tables; returns the extended tours table and what produced it."""
    t0 = time.perf_counter()
    tables = plain_tables({k: tables[k] for k in TABLES})
    if COLUMN in tables["tours"].columns or (tables["tours"].tour_category == "atwork").any():
        raise ValueError("atwork_subtour_frequency: the tours already hold subtours or their frequency")
    if not (tables["tours"].tour_type == "work").any():  # ActivitySim's add_null_results
        tours = tables["tours"].copy()
        tours[COLUMN] = np.nan
        none = np.zeros(0, dtype=np.int64)
        return Result(
            pd.Index(none, name=tours.index.name),
            np.zeros((0, len(model.spec.columns))),
            np.zeros((0, len(model.spec.columns))),
            np.zeros(0),
            none.astype(np.int32),
            pd.Series([], dtype=object),
            tours.iloc[:0].copy(),
            tours,
            dict(choosers=0.0, choice=0.0, tours=time.perf_counter() - t0),
        )
    rows = choosers(model, tables)
    t1 = time.perf_counter()
    U, P = evaluate(model, rows)
    bad = np.abs(P.sum(axis=1) - 1) > 0.001
    if bad.any():
        raise ValueError(f"{int(bad.sum())} work tours have probabilities that do not sum to one")
    rands = Channel("tours", STEP, base_seed).random_for_rows(rows.index.to_numpy(), 1)[:, 0]
    positions = _logit.make_choices(P, rands).astype(np.int32)
    labels = pd.Series(model.spec.columns[positions], index=rows.index)
    labels = labels.astype(pd.api.types.CategoricalDtype(model.alternatives.index.tolist() + [""], ordered=False))
    t2 = time.perf_counter()
    tours = tables["tours"].copy()
    tours[COLUMN] = labels.reindex(tours.index)
    work_tours = tours[tours.tour_type == "work"]
    if work_tours[COLUMN].isnull().any():
        raise ValueError("atwork_subtour_frequency: a work tour has no choice")
    subtours = process_atwork_subtours(work_tours, model.alternatives, model.possible_tours)
    purpose_type = pd.api.types.CategoricalDtype(model.alternatives.columns.tolist() + ["atwork"], ordered=False)
    subtours["tour_type"] = subtours["tour_type"].astype(purpose_type)
    tours = extend_table(tours, subtours)
    return Result(
        rows.index,
        U,
        P,
        rands,
        positions,
        labels,
        subtours,
        tours,
        dict(choosers=t1 - t0, choice=t2 - t1, tours=time.perf_counter() - t2),
    )
