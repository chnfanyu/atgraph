"""#12 joint_tour_composition, following ActivitySim 1.5.1 ``activitysim.abm.models.joint_tour_composition``.

Scope: no estimation and no tracing; no joint tour (ActivitySim's ``add_null_results``) and table annotations in the
settings are refused, not ignored (ARC has joint tours on every shard and no annotation); the tours table must
not hold a ``composition`` column yet.

1. The households with joint tours (``num_hh_joint_tours`` > 0) and their persons; the preprocessors (ARC:
   ``joint_tour_composition_annotate_households_preprocessor``, DF ``households``, no helper table), with those
   persons and ``hh_time_window_overlap`` (over the ``person_windows`` time table) among the locals, assigned in
   place.
2. Choosers: the joint tours merged with those households (``pd.merge``, left, on ``household_id``; the joint
   tours' index and order).
3. The spec's expression values with the model constants as locals; utilities; the
   logit (ARC: MNL over adults, children, mixed); one uniform per joint tour from the ``tours`` channel (step
   ``joint_tour_composition``); the choice as the alternative's name, categorical with the alternatives then ''.
4. ``tours.composition``: the choice, '' for the other tours.

Portions adapted from ActivitySim (BSD-3-Clause); see ``THIRD_PARTY_NOTICES.md``.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .. import config as _config
from .. import expressions as _expr
from .. import logit as _logit
from ..overlap import hh_time_window_overlap
from ..random import Channel
from ..tables import plain_tables
from ..timetable import TimeTable

STEP = "joint_tour_composition"
COLUMN = "composition"
TABLES = ("tours", "households", "persons", "person_windows")
_REFUSED = ("annotate_tables", "annotate_households", "annotate_persons", "annotate_tours")


class Model:
    """The configuration of #12, read once."""

    def __init__(self, configs, settings_file="joint_tour_composition.yaml"):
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


@dataclass
class Result:
    choosers: pd.Index  # the joint tours, in the tours table's order
    utilities: np.ndarray
    probabilities: np.ndarray
    rands: np.ndarray
    choices: np.ndarray  # int32 positions in the spec's alternatives
    labels: pd.Series  # the choices as names (categorical), on the joint tours
    tours: pd.DataFrame
    timing: dict = field(default_factory=dict)


def locals_for(model):
    env = _expr.local_utilities(model.global_constants)
    env.update(model.constants)
    return env


def choosers(model, tables):
    """The joint tours merged with their households, annotated by the preprocessors."""
    tours = tables["tours"]
    joint_tours = tours[tours.tour_category == "joint"]
    households = tables["households"]
    households = households[households.num_hh_joint_tours > 0].copy()
    persons = tables["persons"]
    persons = persons[persons.household_id.isin(households.index)]
    timetable = TimeTable(tables["person_windows"])
    env = _expr.local_utilities(model.global_constants)
    env.update({"persons": persons, "hh_time_window_overlap": lambda *x: hh_time_window_overlap(timetable, *x)})
    env.update(model.constants)
    for spec, table_names, alias in model.preprocessors:
        helpers = {t: tables[t] for t in table_names}
        results = _expr.compute_columns(households, spec.copy(), helpers, env, df_alias=alias)
        _expr.assign_in_place(households, results)
    rows = pd.merge(joint_tours, households, left_on="household_id", right_index=True, how="left")
    if not rows.index.equals(joint_tours.index):
        raise ValueError("joint_tour_composition: the merge changed the joint tours' rows")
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
    """The whole step on a state's tables; returns the tours table with the composition and what produced it."""
    t0 = time.perf_counter()
    tables = plain_tables({k: tables[k] for k in TABLES})
    if COLUMN in tables["tours"].columns:
        raise ValueError("joint_tour_composition: the tours already hold a composition")
    if not (tables["tours"].tour_category == "joint").any():
        raise NotImplementedError("joint_tour_composition: no joint tour (ActivitySim's add_null_results)")
    rows = choosers(model, tables)
    t1 = time.perf_counter()
    U, P = evaluate(model, rows)
    bad = np.abs(P.sum(axis=1) - 1) > 0.001
    if bad.any():
        raise ValueError(f"{int(bad.sum())} joint tours have probabilities that do not sum to one")
    rands = Channel("tours", STEP, base_seed).random_for_rows(rows.index.to_numpy(), 1)[:, 0]
    positions = _logit.make_choices(P, rands).astype(np.int32)
    labels = pd.Series(model.spec.columns[positions], index=rows.index)
    labels = labels.astype(pd.api.types.CategoricalDtype(model.spec.columns.tolist() + [""], ordered=False))
    t2 = time.perf_counter()
    tours = tables["tours"].copy()
    tours[COLUMN] = labels.reindex(tours.index).fillna("")
    return Result(
        rows.index,
        U,
        P,
        rands,
        positions,
        labels,
        tours,
        dict(choosers=t1 - t0, choice=t2 - t1, tours=time.perf_counter() - t2),
    )
