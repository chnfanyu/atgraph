"""#13 joint_tour_participation, following ActivitySim 1.5.1 ``activitysim.abm.models.joint_tour_participation``.

Scope: no estimation, no tracing, MNL only; ``FORCE_PARTICIPATION`` and a step without joint tours (ActivitySim's
``add_null_results``) are refused, not ignored (ARC forces nothing and has joint tours on every shard).

1. Candidates (ActivitySim's ``joint_tour_participation_candidates``): the joint tours (index reset, ``person_id``
   renamed ``point_person_id``) merged (inner) on ``household_id`` with the persons_merged rows of the households
   with joint tours (index reset to ``person_id``); an adult left out of a children's tour and a child out of an
   adults' tour; ``participant_id`` = tour_id * 100 + PNUM, int64, the index (unique).
2. The preprocessor (ARC: ``joint_tour_participation_annotate_participants_preprocessor``, DF ``participants``), with
   the locals ``persons`` (the whole persons_merged, as ActivitySim passes it), ``person_time_window_overlap`` (over
   person_windows: per person the longest window shared with another adult, another child, or one of the other
   kind) and the model constants; assigned in place.
3. The spec's expression values (float64 rows), utilities, MNL probabilities.
4. ActivitySim's ``participants_chooser``: while candidates remain, the 0.001 sum check, one uniform per remaining
   candidate from the ``joint_tour_participants`` channel (step joint_tour_participation) and the subtractive choice;
   a tour is satisfied when it has more than one participant (adults' and children's tours) or an adult and more
   participants than adults (mixed); the satisfied tours' candidates keep this iteration's choices, the others are
   drawn again; more than ``max_participation_choice_iterations`` is an error, as ActivitySim raises without forcing.
5. The participants (the participating candidates' tour, household and person), numbered by person within each
   tour; the joint tours' person (participant 1) and ``number_of_participants`` assigned to the tours (no
   downcasting); ``annotate_persons`` (ARC: ``annotate_persons_jtp``, TABLES joint_tour_participants) with the
   step's locals.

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
from ..overlap import person_time_window_overlap
from ..random import Channel
from ..tables import persons_merged, plain, plain_tables
from ..timetable import TimeTable

STEP = "joint_tour_participation"
CHANNEL = "joint_tour_participants"
MAX_PARTICIPANT_PNUM = 100  # ActivitySim's canonical_ids.MAX_PARTICIPANT_PNUM
BAD_PROB_THRESHOLD = 0.001
TABLES = ("tours", "persons", "households", "land_use", "accessibility", "person_windows")
PARTICIPANT_COLS = ["tour_id", "household_id", "person_id"]
_SETTINGS = {
    "LOGIT_TYPE",
    "SPEC",
    "COEFFICIENTS",
    "CONSTANTS",
    "preprocessor",
    "annotate_persons",
    "participation_choice",
    "max_participation_choice_iterations",
    "FORCE_PARTICIPATION",
    "compute_settings",
}


class Model:
    """The configuration of #13, read once."""

    def __init__(self, configs, settings_file="joint_tour_participation.yaml"):
        s = dict(configs.settings(settings_file))
        unknown = set(s) - _SETTINGS
        if unknown:
            raise _config.ConfigError(f"{settings_file}: unknown settings {sorted(unknown)}")
        if s.get("LOGIT_TYPE", "MNL") != "MNL":
            raise NotImplementedError(f"{settings_file}: LOGIT_TYPE {s.get('LOGIT_TYPE')!r}")
        if s.get("FORCE_PARTICIPATION"):
            raise NotImplementedError(f"{settings_file}: FORCE_PARTICIPATION is not supported yet")
        self.settings = s
        self.coefficients = configs.model_coefficients(s)
        self.spec = _config.eval_coefficients(configs.model_spec(s["SPEC"]), self.coefficients)
        self.choice_col = s.get("participation_choice", "participate")
        if self.choice_col not in self.spec.columns:
            raise _config.ConfigError(f"{settings_file}: no participation choice column {self.choice_col!r}")
        self.participate = int(self.spec.columns.get_loc(self.choice_col))
        self.max_iterations = int(s.get("max_participation_choice_iterations", 5000))
        self.constants = dict(s.get("CONSTANTS") or {})
        self.global_constants = configs.global_constants()
        pre = s.get("preprocessor") or []
        pre = pre if isinstance(pre, list) else [pre]
        self.preprocessors = [
            (configs.assignment_spec(p["SPEC"]), list(p.get("TABLES") or []), p.get("DF", "df")) for p in pre
        ]
        ap = s.get("annotate_persons")
        self.annotate_persons = None
        if ap:
            self.annotate_persons = (
                configs.assignment_spec(ap["SPEC"]),
                list(ap.get("TABLES") or []),
                ap.get("DF", "df"),
            )


@dataclass
class Draw:
    """One iteration of the chooser: what the referees compare."""

    iteration: int
    candidates: pd.Index  # the iteration's candidates, in order
    offsets_before: np.ndarray
    rands: np.ndarray
    positions: np.ndarray
    satisfied: pd.Series  # per tour still open (tour_id): satisfied by this iteration's choices


@dataclass
class Result:
    candidates: pd.DataFrame  # after the preprocessor
    utilities: np.ndarray
    probabilities: np.ndarray
    draws: list
    choices: pd.Series  # positions per candidate (the satisfying iteration's)
    rands: pd.Series
    participants: pd.DataFrame
    tours: pd.DataFrame
    persons: pd.DataFrame
    offsets: dict
    timing: dict = field(default_factory=dict)


# Adapted from ActivitySim 1.5.1: activitysim/abm/models/joint_tour_participation.py (BSD-3-Clause).
def candidates_table(joint_tours, persons_merged_table):
    """ActivitySim's ``joint_tour_participation_candidates``."""
    pm = persons_merged_table[persons_merged_table.num_hh_joint_tours > 0]
    candidates = pd.merge(
        joint_tours.reset_index().rename(columns={"person_id": "point_person_id"}),
        pm.reset_index().rename(columns={pm.index.name: "person_id"}),
        left_on=["household_id"],
        right_on=["household_id"],
    )
    if len(candidates["tour_id"].unique()) != joint_tours.shape[0]:
        raise ValueError("joint_tour_participation: a joint tour without candidates")
    eligible = ~(
        ((candidates.composition == "adults") & ~candidates.adult)
        | ((candidates.composition == "children") & candidates.adult)
    )
    candidates = candidates[eligible]
    if "PNUM" not in candidates.columns:
        candidates["PNUM"] = candidates.groupby("household_id").cumcount() + 1
    if not candidates.PNUM.max() < MAX_PARTICIPANT_PNUM:
        raise ValueError(f"max persons.PNUM ({candidates.PNUM.max()}) > MAX_PARTICIPANT_PNUM ({MAX_PARTICIPANT_PNUM})")
    candidates["participant_id"] = (candidates[joint_tours.index.name] * MAX_PARTICIPANT_PNUM) + candidates.PNUM
    candidates["participant_id"] = candidates["participant_id"].astype(np.int64)
    candidates.set_index("participant_id", drop=True, inplace=True, verify_integrity=True)
    return candidates


# Adapted from ActivitySim 1.5.1: activitysim/abm/models/joint_tour_participation.py (BSD-3-Clause).
def get_tour_satisfaction(candidates, participate):
    """ActivitySim's ``get_tour_satisfaction``: per tour of ``candidates`` (in their order of appearance)."""
    tour_ids = candidates.tour_id.unique()
    if participate.any():
        candidates = candidates[participate]
        if ((candidates.composition == "adults") & ~candidates.adult).any() or (
            (candidates.composition == "children") & candidates.adult
        ).any():
            raise ValueError("joint_tour_participation: an ineligible participant")
        cols = ["tour_id", "composition", "adult", "person_is_preschool"]
        x = (
            candidates[cols]
            .groupby(["tour_id", "composition"], observed=True)
            .agg(participants=("adult", "size"), adults=("adult", "sum"), preschoolers=("person_is_preschool", "sum"))
            .reset_index("composition")
        )
        satisfaction = (x.composition != "mixed") & (x.participants > 1) | (x.composition == "mixed") & (
            x.adults > 0
        ) & (x.participants > x.adults)
        satisfaction = satisfaction.reindex(tour_ids).fillna(False).astype(bool)
    else:
        satisfaction = pd.Series(dtype=bool)
    satisfaction = satisfaction.reindex(tour_ids).fillna(False).astype(bool)
    return satisfaction


# Adapted from ActivitySim 1.5.1: activitysim/abm/models/joint_tour_participation.py (BSD-3-Clause).
def participants_chooser(model, probs, choosers, channel):
    """ActivitySim's ``participants_chooser``: (choices, rands, draws), choices and rands on the choosers' index."""
    if not probs.index.equals(choosers.index):
        raise ValueError("participants_chooser: probabilities and choosers do not line up")
    candidates = choosers.copy()
    choices_list, rands_list, draws = [], [], []
    num_tours_remaining = len(candidates.tour_id.unique())
    it = 0
    while candidates.shape[0] > 0:
        it += 1
        if it > model.max_iterations:
            raise RuntimeError(f"{num_tours_remaining} tours could not be satisfied after {it} iterations")
        bad = (probs.sum(axis=1) - np.ones(len(probs.index))).abs() > BAD_PROB_THRESHOLD
        if bad.any():
            raise ValueError(f"participants_chooser: {int(bad.sum())} rows' probabilities do not sum to 1")
        ids = probs.index.to_numpy()
        before = np.array([channel.offsets.get(int(t), 0) for t in ids], dtype=np.int64)
        u = channel.random_for_rows(ids, 1)[:, 0]
        positions = _logit.make_choices(probs.to_numpy(np.float64), u)
        choices = pd.Series(positions, index=probs.index)
        rands = pd.Series(u, index=probs.index)
        participate = choices == model.participate
        tour_satisfaction = get_tour_satisfaction(candidates, participate)
        num_tours_satisfied_this_iter = tour_satisfaction.sum()
        draws.append(Draw(it, probs.index, before, u, np.asarray(positions), tour_satisfaction))
        if num_tours_satisfied_this_iter > 0:
            num_tours_remaining -= num_tours_satisfied_this_iter
            satisfied = _expr.reindex(tour_satisfaction, candidates.tour_id)
            choices_list.append(choices[satisfied])
            rands_list.append(rands[satisfied])
            probs = probs[~satisfied]
            candidates = candidates[~satisfied]
    choices = pd.concat(choices_list)
    rands = pd.concat(rands_list).reindex(choosers.index)
    choices = choices.reindex(choosers.index)
    rands = rands.reindex(choosers.index)
    return choices, rands, draws


def locals_for(model, pm, timetable):
    """The step's locals (ActivitySim's ``locals_dict``): ``persons``, ``person_time_window_overlap``, the constants."""
    env = {"persons": pm, "person_time_window_overlap": lambda x: person_time_window_overlap(timetable, x)}
    env.update(model.constants)
    return env


def preprocess(model, candidates, step_locals):
    """ActivitySim's ``annotate_preprocessors`` on the candidates, in place."""
    env = _expr.local_utilities(model.global_constants)
    env.update(step_locals)
    for spec, table_names, alias in model.preprocessors:
        if table_names:
            raise NotImplementedError("joint_tour_participation: preprocessor TABLES are not supported yet")
        results = _expr.compute_columns(candidates, spec.copy(), {}, env, df_alias=alias)
        _expr.assign_in_place(candidates, results)


def evaluate(model, candidates):
    env = _expr.local_utilities(model.global_constants)
    env.update(model.constants)
    X = _expr.expression_values(model.spec, candidates, env)
    U = _expr.utilities(X, model.spec.to_numpy())
    P = _logit.utils_to_probs(U)
    return U, P


def run(model, tables, base_seed=0):
    """The whole step on a state's tables: the participants, the tours and the persons, and what produced them."""
    t0 = time.perf_counter()
    tables = plain_tables({k: tables[k] for k in TABLES})
    tours = tables["tours"]
    joint_tours = tours[tours.tour_category == "joint"]
    if joint_tours.shape[0] == 0:
        raise NotImplementedError("joint_tour_participation: no joint tour (ActivitySim's add_null_results)")
    pm = persons_merged(tables["persons"], tables["households"], tables["land_use"], tables["accessibility"])
    candidates = candidates_table(joint_tours, pm)
    timetable = TimeTable(tables["person_windows"])
    step_locals = locals_for(model, pm, timetable)
    preprocess(model, candidates, step_locals)
    t1 = time.perf_counter()
    U, P = evaluate(model, candidates)
    probs = pd.DataFrame(P, index=candidates.index, columns=model.spec.columns)
    channel = Channel(CHANNEL, STEP, base_seed)
    choices, rands, draws = participants_chooser(model, probs, candidates, channel)
    participate = choices == model.participate
    tour_satisfaction = get_tour_satisfaction(candidates, participate)
    if not tour_satisfaction.all():
        raise ValueError("joint_tour_participation: an unsatisfied joint tour")
    t2 = time.perf_counter()
    participants = candidates[participate][PARTICIPANT_COLS].copy()
    participants["participant_num"] = (
        participants.sort_values(by=["tour_id", "person_id"]).groupby("tour_id").cumcount() + 1
    )
    tours = tours.copy()
    joint_tours = tours[tours.tour_category == "joint"].copy()
    point_persons = participants[participants.participant_num == 1]
    joint_tours["person_id"] = point_persons.set_index("tour_id").person_id
    joint_tours["number_of_participants"] = participants.groupby("tour_id").size()
    _expr.assign_in_place(tours, joint_tours[["person_id", "number_of_participants"]])
    persons = tables["persons"].copy()
    if model.annotate_persons is not None:
        spec, table_names, alias = model.annotate_persons
        helpers = {}
        for t in table_names:
            if t == "joint_tour_participants":
                helpers[t] = participants
            elif t == "tours":
                helpers[t] = tours
            elif t in tables:
                helpers[t] = plain(tables[t])
            else:
                raise NotImplementedError(f"joint_tour_participation: annotate_persons TABLES {t!r}")
        env = _expr.local_utilities(model.global_constants)
        env.update(step_locals)
        results = _expr.compute_columns(persons, spec.copy(), helpers, env, df_alias=alias)
        _expr.assign_in_place(persons, results)
    return Result(
        candidates,
        U,
        P,
        draws,
        choices,
        rands,
        participants,
        tours,
        persons,
        dict(channel.offsets),
        dict(candidates=t1 - t0, choice=t2 - t1, tables=time.perf_counter() - t2),
    )
