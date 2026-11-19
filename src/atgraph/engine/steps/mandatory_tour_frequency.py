"""#9 mandatory_tour_frequency, following ActivitySim 1.5.1 ``activitysim.abm.models.mandatory_tour_frequency``.

Scope: no estimation and no tracing; a ``preprocessor`` in the settings, or no person with a mandatory day
pattern (ActivitySim's ``add_null_results``), is refused, not ignored; the tours table must not exist yet (ActivitySim
extends it; at this step it is created).

1. Choosers: the persons of ``persons_merged`` whose ``cdap_activity`` is 'M'.
2. The spec's expression values with the model constants as locals; utilities; the
   logit (ARC: MNL over work1, work2, school1, school2, work_and_school); one uniform per chooser from the
   ``persons`` channel (step ``mandatory_tour_frequency``); the choice as the alternative's name, categorical with
   the alternatives then ''.
3. The tours: ``process_mandatory_tours`` on the choosers (counts from
   ``mandatory_tour_frequency_alternatives.csv``; for work_and_school the work tour comes first for workers,
   second for the others; destination the workplace or school zone; canonical tour ids); ``tour_type``
   categorical with the alternatives' columns then 'univ', 'home', 'escort'.
4. ``persons.mandatory_tour_frequency``: the choice, '' for the others; then ``annotate_persons`` (ARC:
   ``annotate_persons_mtf`` with the new tours as a helper table).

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
from ..canonical_ids import canonical_tours
from ..random import Channel
from ..tables import persons_merged, plain, plain_tables
from ..tour_frequency import process_mandatory_tours

STEP = "mandatory_tour_frequency"
COLUMN = "mandatory_tour_frequency"
_REFUSED = ("preprocessor", "annotate_households", "annotate_tours")


class Model:
    """The configuration of #9, read once."""

    def __init__(self, configs, settings_file="mandatory_tour_frequency.yaml"):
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
        self.alternatives = configs.model_alts("mandatory_tour_frequency_alternatives.csv", set_index="alt")
        self.possible_tours = canonical_tours(configs)
        ap = s.get("annotate_persons")
        self.annotate_persons = None
        if ap:
            self.annotate_persons = (
                configs.assignment_spec(ap["SPEC"]),
                list(ap.get("TABLES") or []),
                ap.get("DF", "df"),
            )


@dataclass
class Result:
    choosers: pd.Index
    utilities: np.ndarray
    probabilities: np.ndarray
    rands: np.ndarray
    choices: np.ndarray  # int32 positions in the spec's alternatives
    persons: pd.DataFrame
    tours: pd.DataFrame
    timing: dict = field(default_factory=dict)


def evaluate(model, choosers):
    env = _expr.local_utilities(model.global_constants)
    env.update(model.constants)
    X = _expr.expression_values(model.spec, choosers, env)
    U = _expr.utilities(X, model.spec.to_numpy())
    if model.nests is not None:
        P, _ = _logit.nested_logit(U, model.alternatives_names, model.nests)
    else:
        P = _logit.utils_to_probs(U)
    return U, P


def run(model, tables, base_seed=0):
    """The whole step on a state's tables; returns the new persons and tours tables and what produced them."""
    t0 = time.perf_counter()
    if "tours" in tables:
        raise NotImplementedError("mandatory_tour_frequency: extending an existing tours table is not supported yet")
    tables = plain_tables({k: tables[k] for k in ("persons", "households", "land_use", "accessibility")})
    merged = persons_merged(tables["persons"], tables["households"], tables["land_use"], tables["accessibility"])
    choosers = merged[merged.cdap_activity == "M"]
    if choosers.shape[0] == 0:
        raise NotImplementedError("mandatory_tour_frequency: no chooser (ActivitySim's add_null_results)")
    t1 = time.perf_counter()
    U, P = evaluate(model, choosers)
    bad = np.abs(P.sum(axis=1) - 1) > 0.001
    if bad.any():
        raise ValueError(f"{int(bad.sum())} persons have probabilities that do not sum to one")
    rands = Channel("persons", STEP, base_seed).random_for_rows(choosers.index.to_numpy(), 1)[:, 0]
    positions = _logit.make_choices(P, rands).astype(np.int32)
    choices = pd.Series(model.spec.columns[positions], index=choosers.index)
    choices = choices.astype(pd.api.types.CategoricalDtype(model.spec.columns.tolist() + [""], ordered=False))
    t2 = time.perf_counter()
    choosers = choosers.copy()
    choosers[COLUMN] = choices.reindex(choosers.index)
    tours = process_mandatory_tours(choosers, model.alternatives, model.possible_tours)
    purpose_type = pd.api.types.CategoricalDtype(
        model.alternatives.columns.tolist() + ["univ", "home", "escort"], ordered=False
    )
    tours["tour_type"] = tours["tour_type"].astype(purpose_type)
    persons = tables["persons"].copy()
    persons[COLUMN] = choices.reindex(persons.index).fillna("")
    if model.annotate_persons is not None:
        spec, table_names, alias = model.annotate_persons
        helpers = {t: (tours if t == "tours" else plain(tables[t])) for t in table_names}
        env = _expr.local_utilities(model.global_constants)
        env.update(model.constants)
        results = _expr.compute_columns(persons, spec.copy(), helpers, env, df_alias=alias)
        _expr.assign_in_place(persons, results)
    return Result(
        choosers.index,
        U,
        P,
        rands,
        positions,
        persons,
        tours,
        dict(merge=t1 - t0, choice=t2 - t1, tours=time.perf_counter() - t2),
    )
