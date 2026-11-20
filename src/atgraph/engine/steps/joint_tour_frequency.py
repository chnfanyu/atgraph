"""#11 joint_tour_frequency, following ActivitySim 1.5.1 ``activitysim.abm.models.joint_tour_frequency``.

Scope: no estimation and no tracing; table annotations in the settings are refused, not ignored (ARC has none).

1. Choosers: the households with ``participates_in_jtf_model``; the persons of those households.
2. The preprocessors (ARC: ``joint_tour_frequency_annotate_households_preprocessor``, DF ``households``, with
   ``accessibility`` as a helper table), with those persons and ``hh_time_window_overlap`` (over the
   ``person_windows`` time table) among the locals, assigned in place.  The overlaps are int8, so their
   ``np.log1p`` is float16, as in ActivitySim, and widens exactly into the expression values.
3. The spec's expression values with the model constants as locals; utilities; the
   logit (ARC: MNL over 0_tours ... 2_DD); one uniform per household from the ``households`` channel (step
   ``joint_tour_frequency``); the choice as the alternative's name, categorical over the spec's alternatives.
4. The joint tours: point persons (PNUM 1, or the first person of the household by person id where there is no
   PNUM) give each tour a person and an origin; ``process_joint_tours`` (counts from
   ``joint_tour_frequency_alternatives.csv``, canonical ids with the 'j_' prefix), ``tour_type`` categorical over
   the alternatives' columns; the tours table extended as ``State.extend_table`` extends it.
5. ``households.joint_tour_frequency``: the choice, and for the other households the first alternative (ActivitySim
   takes the index's first label as the no-tour alternative); ``households.num_hh_joint_tours`` (int8).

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
from ..canonical_ids import canonical_tours
from ..overlap import hh_time_window_overlap
from ..random import Channel
from ..tables import extend_table, plain_tables
from ..timetable import TimeTable
from ..tour_frequency import process_joint_tours

STEP = "joint_tour_frequency"
COLUMN = "joint_tour_frequency"
TABLES = ("households", "persons", "tours", "person_windows", "accessibility")
_REFUSED = ("annotate_tables", "annotate_households", "annotate_persons", "annotate_tours")


class Model:
    """The configuration of #11, read once."""

    def __init__(self, configs, settings_file="joint_tour_frequency.yaml"):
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
        self.alternatives = configs.model_alts("joint_tour_frequency_alternatives.csv", set_index="alt")
        self.possible_tours = canonical_tours(configs)


@dataclass
class Result:
    choosers: pd.Index  # the households that choose, in the households table's order
    utilities: np.ndarray
    probabilities: np.ndarray
    rands: np.ndarray
    choices: np.ndarray  # int32 positions in the spec's alternatives
    labels: pd.Series  # the choices as names (categorical), on the choosers
    joint_tours: pd.DataFrame  # the tours born (before the tours table is extended)
    households: pd.DataFrame
    tours: pd.DataFrame  # the extended tours table
    timing: dict = field(default_factory=dict)


def locals_for(model):
    env = _expr.local_utilities(model.global_constants)
    env.update(model.constants)
    return env


def choosers(model, tables):
    """The households that choose, with the preprocessors' columns, and their persons."""
    households = tables["households"]
    rows = households[households.participates_in_jtf_model].copy()
    persons = tables["persons"]
    persons = persons[persons.household_id.isin(rows.index)]
    timetable = TimeTable(tables["person_windows"])
    env = _expr.local_utilities(model.global_constants)
    env.update({"persons": persons, "hh_time_window_overlap": lambda *x: hh_time_window_overlap(timetable, *x)})
    env.update(model.constants)
    for spec, table_names, alias in model.preprocessors:
        helpers = {t: tables[t] for t in table_names}
        results = _expr.compute_columns(rows, spec.copy(), helpers, env, df_alias=alias)
        _expr.assign_in_place(rows, results)
    return rows, persons


def evaluate(model, rows):
    X = _expr.expression_values(model.spec, rows, locals_for(model))
    U = _expr.utilities(X, model.spec.to_numpy())
    if model.nests is not None:
        P, _ = _logit.nested_logit(U, model.alternatives_names, model.nests)
    else:
        P = _logit.utils_to_probs(U)
    return U, P


# Adapted from ActivitySim 1.5.1: activitysim/abm/models/joint_tour_frequency.py (BSD-3-Clause).
def point_persons(persons):
    """The temporary point person of each household: PNUM 1, else the household's first person by person id."""
    if "PNUM" in persons.columns:
        temp = persons.loc[persons.PNUM == 1].copy()
    else:
        temp = persons.sort_index().groupby("household_id", as_index=False).first()
    temp["person_id"] = temp.index
    temp = temp.set_index("household_id")
    return temp[["person_id", "home_zone_id"]]


def run(model, tables, base_seed=0):
    """The whole step on a state's tables; returns the new households and tours tables and what produced them."""
    t0 = time.perf_counter()
    tables = plain_tables({k: tables[k] for k in TABLES})
    if COLUMN in tables["households"].columns or (tables["tours"].tour_category == "joint").any():
        raise ValueError("joint_tour_frequency: the state already holds joint tours or their frequency")
    rows, persons = choosers(model, tables)
    if rows.shape[0] == 0:
        raise ValueError("joint_tour_frequency: no household chooses (ActivitySim's simple_simulate needs one)")
    t1 = time.perf_counter()
    U, P = evaluate(model, rows)
    bad = np.abs(P.sum(axis=1) - 1) > 0.001
    if bad.any():
        raise ValueError(f"{int(bad.sum())} households have probabilities that do not sum to one")
    rands = Channel("households", STEP, base_seed).random_for_rows(rows.index.to_numpy(), 1)[:, 0]
    positions = _logit.make_choices(P, rands).astype(np.int32)
    labels = pd.Series(model.spec.columns[positions], index=rows.index)
    labels = labels.astype(pd.api.types.CategoricalDtype(model.spec.columns.tolist(), ordered=False))
    t2 = time.perf_counter()
    joint_tours = process_joint_tours(labels, model.alternatives, point_persons(persons), model.possible_tours)
    purpose_type = pd.api.types.CategoricalDtype(model.alternatives.columns.tolist(), ordered=False)
    joint_tours["tour_type"] = joint_tours["tour_type"].astype(purpose_type)
    tours = extend_table(tables["tours"], joint_tours)
    households = tables["households"].copy()
    no_tours_alt = (model.alternatives.sum(axis=1) == 0).index[0]
    households[COLUMN] = labels.reindex(households.index).fillna(no_tours_alt)
    households["num_hh_joint_tours"] = (
        joint_tours.groupby("household_id").size().reindex(households.index).fillna(0).astype(np.int8)
    )
    return Result(
        rows.index,
        U,
        P,
        rands,
        positions,
        labels,
        joint_tours,
        households,
        tours,
        dict(choosers=t1 - t0, choice=t2 - t1, tours=time.perf_counter() - t2),
    )
