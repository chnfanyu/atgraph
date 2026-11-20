"""#16 non_mandatory_tour_frequency, following ActivitySim 1.5.1
``activitysim.abm.models.non_mandatory_tour_frequency``.

Scope: no estimation and no tracing; an ``alts_preprocessor`` and table annotations other than ``annotate_persons``
are refused, not ignored (ARC has neither); school escort tours (whose presence makes ActivitySim recompute the tour
counts) are not supported: the step is run on states without them.

1. Alternatives: ``non_mandatory_tour_frequency_alternatives.csv`` in row order (index 0, 1, ...), with
   ``tot_tours`` as given (ActivitySim adds it when the file lacks it).
2. Choosers: the persons of ``persons_merged`` whose ``cdap_activity`` is M or N; the preprocessors (ARC:
   ``non_mandatory_tour_frequency_annotate_persons_preprocessor``, DF ``persons``, with ``tours``), with
   ``person_max_window`` and ``person_available_periods`` (over the ``person_windows`` time table) among the locals,
   assigned in place.
3. Per person type (``SPEC_SEGMENTS`` in order): the spec's column for the segment with its own coefficients
   (float32; rows that are zero dropped); ``interaction_simulate`` over all alternatives with the model constants
   as locals; one uniform per person from the ``persons`` channel (step ``non_mandatory_tour_frequency``); the
   chosen alternative's index.  The choices are gathered and sorted by person id.
4. ``persons.non_mandatory_tour_frequency``: the choice (int16), for the others the first alternative (ActivitySim takes
   the index's first label as the no-tour alternative).
5. The extension: the extension probabilities (cumulative in the file, made individual as ActivitySim does); the persons
   whose modeled total is 1 to 4 (fixed before the loop) and whose count of a purpose is at that purpose's largest
   count among the alternatives draw, purpose by purpose in the alternatives' column order, one more uniform from
   the ``persons`` channel and add 0, 1 or 2 tours of it.
6. The tours: ``process_non_mandatory_tours`` (household and origin from the person; canonical ids), ``tour_type``
   categorical over the purposes; the tours table extended as ``State.extend_table`` extends it.
7. ``annotate_persons`` (ARC: ``annotate_persons_nmtf``, with the extended tours), assigned in place.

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
from ..interaction import interaction_simulate
from ..overlap import person_available_periods, person_max_window
from ..random import Channel
from ..tables import extend_table, persons_merged, plain_tables
from ..timetable import TimeTable
from ..tour_frequency import process_non_mandatory_tours

STEP = "non_mandatory_tour_frequency"
COLUMN = "non_mandatory_tour_frequency"
TABLES = ("persons", "households", "land_use", "accessibility", "tours", "person_windows")
PROBABILITY_COLUMNS = ["0_tours", "1_tours", "2_tours"]
JOIN_COLUMNS = ["ptype", "has_mandatory_tour", "has_joint_tour"]
TOUR_TYPE_COL = "nonmandatory_tour_type"
_REFUSED = ("alts_preprocessor", "annotate_trips", "annotate_tours", "annotate_vehicles", "annotate_households")


class Model:
    """The configuration of #16, read once."""

    def __init__(self, configs, settings_file="non_mandatory_tour_frequency.yaml"):
        s = configs.settings(settings_file)
        for key in _REFUSED:
            if s.get(key):
                raise NotImplementedError(f"{settings_file}: {key} is not supported yet")
        self.settings = s
        spec = configs.model_spec(s["SPEC"])
        self.segments = []
        for segment in s["SPEC_SEGMENTS"]:
            coefficients = configs.model_coefficients(segment)
            self.segments.append(
                (segment["NAME"], segment["PTYPE"], _config.eval_coefficients(spec[[segment["NAME"]]], coefficients))
            )
        self.constants = dict(s.get("CONSTANTS") or {})
        self.global_constants = configs.global_constants()
        pre = s.get("preprocessor") or []
        pre = pre if isinstance(pre, list) else [pre]
        self.preprocessors = [
            (configs.assignment_spec(p["SPEC"]), list(p.get("TABLES") or []), p.get("DF", "df")) for p in pre
        ]
        alternatives = configs.model_alts("non_mandatory_tour_frequency_alternatives.csv", set_index=None)
        if "tot_tours" not in alternatives.columns:
            alternatives["tot_tours"] = alternatives.sum(axis=1)
        self.alternatives = alternatives
        probs = pd.read_csv(configs.path("non_mandatory_tour_frequency_extension_probs.csv"), comment="#")
        probs["2_tours"] = probs["2_tours"] - probs["1_tours"]
        probs["1_tours"] = probs["1_tours"] - probs["0_tours"]
        self.extension_probs = probs
        ap = s.get("annotate_persons")
        self.annotate_persons = None
        if ap:
            self.annotate_persons = (
                configs.assignment_spec(ap["SPEC"]),
                list(ap.get("TABLES") or []),
                ap.get("DF", "df"),
            )
        self.possible_tours = canonical_tours(configs)


@dataclass
class Result:
    choosers: pd.Index  # the persons that choose, in the persons table's order
    utilities: np.ndarray  # per chooser, over all alternatives (choosers' order)
    probabilities: np.ndarray
    rands: np.ndarray  # the main uniforms (choosers' order)
    choices: np.ndarray  # positions among the alternatives (choosers' order)
    main_choices: pd.Series  # the chosen alternatives' index, sorted by person id
    modeled_counts: pd.DataFrame
    extended_counts: pd.DataFrame
    extension_draws: pd.DataFrame  # person_id, purpose, uniform, increment, in draw order
    born_tours: pd.DataFrame
    persons: pd.DataFrame
    tours: pd.DataFrame
    timing: dict = field(default_factory=dict)


def choosers(model, tables):
    """The active persons of ``persons_merged`` with the preprocessors' columns."""
    merged = persons_merged(tables["persons"], tables["households"], tables["land_use"], tables["accessibility"])
    rows = merged[merged.cdap_activity.isin(["M", "N"])].copy()
    timetable = TimeTable(tables["person_windows"])
    env = _expr.local_utilities(model.global_constants)
    env.update(
        {
            "person_max_window": lambda x: person_max_window(timetable, x),
            "person_available_periods": lambda persons, start_bin, end_bin, continuous: person_available_periods(
                timetable, persons, start_bin, end_bin, continuous
            ),
        }
    )
    env.update(model.constants)
    for spec, table_names, alias in model.preprocessors:
        helpers = {t: tables[t] for t in table_names}
        results = _expr.compute_columns(rows, spec.copy(), helpers, env, df_alias=alias)
        _expr.assign_in_place(rows, results)
    return rows


# Adapted from ActivitySim 1.5.1: activitysim/abm/models/non_mandatory_tour_frequency.py (BSD-3-Clause).
def extend_tour_counts(persons, tour_counts, alternatives, extension_probs, channel):
    """ActivitySim's ``extend_tour_counts``; returns the counts and the draws (person, purpose, uniform, increment)."""
    if tour_counts.index.name != persons.index.name:
        raise ValueError("extend_tour_counts: counts and persons are not indexed alike")
    persons = persons[JOIN_COLUMNS]
    draws = []
    extend = tour_counts.sum(axis=1).between(1, 4)
    if not extend.any():
        return tour_counts, draws
    for i, tour_type in enumerate(alternatives.columns):
        i_tour_type = i + 1
        tour_type_is_maxed = extend & (tour_counts[tour_type] == alternatives[tour_type].max())
        maxed_tour_count_idx = tour_counts.index[tour_type_is_maxed]
        if len(maxed_tour_count_idx) == 0:
            continue
        rows = pd.merge(
            persons.loc[maxed_tour_count_idx],
            extension_probs[extension_probs[TOUR_TYPE_COL] == i_tour_type],
            on=JOIN_COLUMNS,
            how="left",
        ).set_index(maxed_tour_count_idx)
        if rows.index.name != tour_counts.index.name:
            raise ValueError("extend_tour_counts: the merge lost the persons' index")
        probs = rows[PROBABILITY_COLUMNS]
        bad = (probs.sum(axis=1) - 1).abs() > 0.001
        if bad.any() or probs.isnull().any().any():
            raise ValueError(
                f"extend_tour_counts: {int(bad.sum())} persons have bad {tour_type} extension probabilities"
            )
        rands = channel.random_for_rows(probs.index.to_numpy(), 1)[:, 0]
        choices = pd.Series(_logit.make_choices(probs.values, rands), index=probs.index)
        if choices.any():
            tour_counts.loc[choices.index, tour_type] += choices
        draws.append(
            pd.DataFrame(
                {
                    "person_id": probs.index.to_numpy(),
                    "purpose": tour_type,
                    "uniform": rands,
                    "increment": choices.to_numpy(),
                }
            )
        )
    return tour_counts, draws


def run(model, tables, base_seed=0):
    """The whole step on a state's tables; returns the new persons and tours tables and what produced them."""
    t0 = time.perf_counter()
    tables = plain_tables({k: tables[k] for k in TABLES})
    if COLUMN in tables["persons"].columns or (tables["tours"].tour_category == "non_mandatory").any():
        raise ValueError("non_mandatory_tour_frequency: the state already holds its tours or choices")
    rows = choosers(model, tables)
    if rows.shape[0] == 0:
        raise ValueError("non_mandatory_tour_frequency: no active person")
    t1 = time.perf_counter()
    channel = Channel("persons", STEP, base_seed)
    alternatives = model.alternatives.copy()
    n_alts = len(alternatives)
    U = np.full((len(rows), n_alts), np.nan)
    P = np.full((len(rows), n_alts), np.nan)
    rands = np.full(len(rows), np.nan)
    positions = np.full(len(rows), -1, dtype=np.int64)
    choices_list = []
    for _name, ptype, spec in model.segments:
        segment = rows[rows.ptype == ptype]
        if len(segment) == 0:
            continue
        choices, u, p, r, pos = interaction_simulate(segment, alternatives, spec, channel, locals_d=model.constants)
        at = rows.index.get_indexer(segment.index)
        U[at], P[at], rands[at], positions[at] = u, p, r, pos
        choices_list.append(choices)
    if (positions < 0).any():
        raise ValueError("non_mandatory_tour_frequency: a person type has no segment")
    del alternatives["tot_tours"]
    choices = pd.concat(choices_list).sort_index()
    t2 = time.perf_counter()
    persons = tables["persons"].copy()
    no_tours_alt = (alternatives.sum(axis=1) == 0).index[0]
    persons[COLUMN] = choices.reindex(persons.index).fillna(no_tours_alt).astype(np.int16)
    modeled_tour_counts = alternatives.loc[choices]
    modeled_tour_counts.index = choices.index
    extended_tour_counts, draws = extend_tour_counts(
        rows, modeled_tour_counts.copy(), alternatives, model.extension_probs, channel
    )
    born = process_non_mandatory_tours(persons, extended_tour_counts, model.possible_tours)
    if len(born) != extended_tour_counts.sum().sum():
        raise ValueError("non_mandatory_tour_frequency: tours and counts disagree")
    purpose_type = pd.api.types.CategoricalDtype(alternatives.columns.tolist(), ordered=False)
    born["tour_type"] = born["tour_type"].astype(purpose_type)
    tours = extend_table(tables["tours"], born)
    if model.annotate_persons is not None:
        spec, table_names, alias = model.annotate_persons
        helpers = {t: (tours if t == "tours" else tables[t]) for t in table_names}
        env = _expr.local_utilities(model.global_constants)
        env.update(model.constants)
        results = _expr.compute_columns(persons, spec.copy(), helpers, env, df_alias=alias)
        _expr.assign_in_place(persons, results)
    draws = (
        pd.concat(draws, ignore_index=True)
        if draws
        else pd.DataFrame({"person_id": [], "purpose": [], "uniform": [], "increment": []})
    )
    return Result(
        rows.index,
        U,
        P,
        rands,
        positions,
        choices,
        modeled_tour_counts,
        extended_tour_counts,
        draws,
        born,
        persons,
        tours,
        dict(choosers=t1 - t0, choice=t2 - t1, tours=time.perf_counter() - t2),
    )
