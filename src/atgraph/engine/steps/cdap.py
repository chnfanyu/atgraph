"""#8 cdap_simulate, following ActivitySim 1.5.1 ``activitysim.abm.models.cdap`` and ``abm.models.util.cdap``.

Scope: no estimation, no tracing, one chunk; ``ADD_JOINT_TOUR_UTILITY`` and a ``preprocessor`` are refused, not
ignored (ARC sets neither).

1. ``assign_cdap_rank``: up to two workers per household (the WORKER person types, by household then person type),
   up to three children (the CHILD types, likewise), then up to five persons per household in the order of one
   uniform per person from the persons channel (backfill; step cdap_simulate); the rank, 1-based, by (category, age)
   within the household.
2. The individual utilities of the persons ranked up to five (INDIV_AND_HHSIZE1_SPEC with float32 coefficients; the
   model constants as locals): expression values, fixed-order utilities.
3. Per household size 1..5 (5: five or more), in that order: one-person households take their individual utilities;
   the others a chooser row per household (each ranked person's ptype and M, N, H utilities; for every pair and triple
   of ranks the persons' ptypes, sorted, as one integer) and the interaction spec built for the size (every activity
   pattern; a row per person and activity carrying the individual utility; a row per interaction rule and set of
   ranks; the all-member wildcard rows; the coefficients as read, float64); probabilities; one uniform per household
   from the households channel; the pattern.
4. Each ranked person's activity, its letter in the household's pattern; the extra members (rank above five) by the
   fixed relative proportions (``eval_variables``: booleans as int8; the proportions normalized) with a second
   uniform from the persons channel.
5. ``persons.cdap_activity`` (categorical '', M, N, H); ``annotate_persons``; ``annotate_households`` (TABLES persons,
   the annotated persons).

Definitions marked ``Adapted from ActivitySim`` are copied or adapted from its source; see ``THIRD_PARTY_NOTICES.md``.
"""

from __future__ import annotations

import itertools
import time
from collections import OrderedDict
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .. import config as _config
from .. import expressions as _expr
from .. import logit as _logit
from ..random import Channel
from ..tables import persons_merged, plain_tables

STEP = "cdap_simulate"
MAX_HHSIZE = 5
MAX_INTERACTION_CARDINALITY = 3
BAD_PROB_THRESHOLD = 0.001
TABLES = ("persons", "households", "land_use", "accessibility")
_HH_ID, _PTYPE, _AGE, _HH_SIZE = "household_id", "ptype", "age", "hhsize"
_SETTINGS = {
    "PERSON_TYPE_MAP",
    "INDIV_AND_HHSIZE1_SPEC",
    "INTERACTION_COEFFICIENTS",
    "FIXED_RELATIVE_PROPORTIONS_SPEC",
    "ADD_JOINT_TOUR_UTILITY",
    "JOINT_TOUR_COEFFICIENTS",
    "JOINT_TOUR_USEFUL_COLUMNS",
    "COEFFICIENTS",
    "CONSTANTS",
    "compute_settings",
    "preprocessor",
    "annotate_persons",
    "annotate_households",
}


# Adapted from ActivitySim 1.5.1: activitysim/abm/models/util/cdap.py (BSD-3-Clause).
def add_pn(col, pnum):
    """ActivitySim's ``add_pn``: ``M_p1``, ``ptype_p2``; ``household_id`` unchanged."""
    if isinstance(col, str):
        return col if col == _HH_ID else "%s_p%s" % (col, pnum)
    if isinstance(col, (list, tuple)):
        return [c if c == _HH_ID else "%s_p%s" % (c, pnum) for c in col]
    raise TypeError("add_pn col not list or str")


# Adapted from ActivitySim 1.5.1: activitysim/abm/models/util/cdap.py (BSD-3-Clause).
def preprocess_interaction_coefficients(interaction_coefficients):
    """ActivitySim's ``preprocess_interaction_coefficients``: cardinality, wildcards emptied, slug."""
    coefficients = interaction_coefficients.copy()
    if not coefficients["activity"].isin(["M", "N", "H"]).all():
        raise _config.ConfigError("cdap_interaction_coefficients: activities other than M, N, H")
    coefficients["cardinality"] = coefficients["interaction_ptypes"].astype(str).str.len()
    wildcards = coefficients.interaction_ptypes == coefficients.cardinality.map(lambda x: x * "*")
    coefficients.loc[wildcards, "interaction_ptypes"] = ""
    coefficients["slug"] = coefficients["activity"] * coefficients["cardinality"] + coefficients[
        "interaction_ptypes"
    ].astype(str)
    return coefficients


# Adapted from ActivitySim 1.5.1: activitysim/abm/models/util/cdap.py (BSD-3-Clause).
def build_cdap_spec(interaction_coefficients, hhsize):
    """ActivitySim's ``build_cdap_spec`` (no joint tour alternatives): the interaction spec of a household size."""
    hhsize = min(hhsize, MAX_HHSIZE)
    expression_name = "Expression"
    alternatives = ["".join(tup) for tup in itertools.product("HMN", repeat=hhsize)]
    spec = pd.DataFrame(columns=[expression_name] + alternatives)
    for pnum in range(1, hhsize + 1):
        for activity in ["M", "N", "H"]:
            new_row_index = len(spec)
            spec.loc[new_row_index, expression_name] = add_pn(activity, pnum)
            alternative_columns = [alt for alt in alternatives if alt[pnum - 1] == activity]
            spec.loc[new_row_index, alternative_columns] = 1
    relevant_rows = interaction_coefficients.cardinality <= hhsize
    for row in interaction_coefficients[relevant_rows].itertuples():
        if not row.interaction_ptypes:
            if row.slug in alternatives:
                spec.loc[len(spec), [expression_name, row.slug]] = ["1", row.slug]
            continue
        if not (0 <= row.cardinality <= MAX_INTERACTION_CARDINALITY):
            raise _config.ConfigError(f"Bad row cardinality {row.cardinality} for {row.slug}")
        for tup in itertools.combinations(list(range(1, hhsize + 1)), row.cardinality):
            if row.cardinality == 1:
                interaction_column = "ptype_p%d" % tup[0]
            else:
                interaction_column = "_".join(["p%s" % pnum for pnum in tup])
            expression = "%s==%s" % (interaction_column, row.interaction_ptypes)
            alternative_columns = [alt for alt in alternatives if all([alt[p - 1] == row.activity for p in tup])]
            existing_row_index = spec[expression_name] == expression
            if existing_row_index.any():
                spec.loc[existing_row_index, alternative_columns] = row.slug
                spec.loc[existing_row_index, expression_name] = expression
            else:
                new_row_index = len(spec)
                spec.loc[new_row_index, alternative_columns] = row.slug
                spec.loc[new_row_index, expression_name] = expression
    spec.set_index(expression_name, inplace=True)
    _config._uniquify_spec_index(spec)
    d = interaction_coefficients.set_index("slug")["coefficient"].to_dict()
    for c in spec.columns:
        spec[c] = spec[c].map(lambda x: d.get(x, x or 0.0)).fillna(0)
    return spec


class Model:
    """The configuration of #8, read once (the interaction specs built for sizes 2..5, as ActivitySim prebuilds
    them)."""

    def __init__(self, configs, settings_file="cdap.yaml"):
        s = dict(configs.settings(settings_file))
        unknown = set(s) - _SETTINGS
        if unknown:
            raise _config.ConfigError(f"{settings_file}: unknown settings {sorted(unknown)}")
        if s.get("ADD_JOINT_TOUR_UTILITY"):
            raise NotImplementedError(f"{settings_file}: ADD_JOINT_TOUR_UTILITY is not supported yet")
        if s.get("preprocessor"):
            raise NotImplementedError(f"{settings_file}: a preprocessor is not supported yet")
        self.settings = s
        self.person_type_map = s["PERSON_TYPE_MAP"]
        self.coefficients = configs.model_coefficients(s)
        self.indiv_spec = _config.eval_coefficients(configs.model_spec(s["INDIV_AND_HHSIZE1_SPEC"]), self.coefficients)
        ic = pd.read_csv(
            configs.path(s.get("INTERACTION_COEFFICIENTS", "cdap_interaction_coefficients.csv")), comment="#"
        )
        coefficients = ic.coefficient.map(self.coefficients)
        coefficients = ic.coefficient.where(coefficients.isnull(), coefficients)
        coefficients = pd.to_numeric(coefficients, errors="coerce").astype(float)
        if coefficients.isnull().any():
            raise _config.ConfigError("cdap: bad coefficients in INTERACTION_COEFFICIENTS")
        ic.coefficient = coefficients
        self.interaction_coefficients = preprocess_interaction_coefficients(ic)
        self.fixed_proportions = configs.model_spec(
            s.get("FIXED_RELATIVE_PROPORTIONS_SPEC", "cdap_fixed_relative_proportions.csv")
        )
        self.constants = dict(s.get("CONSTANTS") or {})
        self.global_constants = configs.global_constants()
        self.specs = {n: build_cdap_spec(self.interaction_coefficients, n) for n in range(2, MAX_HHSIZE + 1)}
        self.annotate = {}
        for table in ("persons", "households"):
            a = s.get(f"annotate_{table}")
            if a:
                self.annotate[table] = (
                    configs.assignment_spec(a["SPEC"]),
                    list(a.get("TABLES") or []),
                    a.get("DF", "df"),
                )


@dataclass
class SizeGroup:
    """One household size's choice: what the referees compare."""

    hhsize: int
    households: pd.Index
    members: np.ndarray  # person ids by rank, one row per household
    utilities: np.ndarray  # (households, alternatives), before the logit's shift
    probabilities: np.ndarray
    rands: np.ndarray
    positions: np.ndarray
    alternatives: list


@dataclass
class Result:
    ranks: pd.Series  # cdap_rank per person
    rank_rands: pd.Series  # the backfill uniform of every person
    indiv_utilities: pd.DataFrame  # M, N, H of the ranked persons
    groups: list
    extra: dict  # the extra members: ids, probabilities, rands, positions
    choices: pd.Series  # cdap_activity per person (categorical)
    persons: pd.DataFrame
    households: pd.DataFrame
    offsets: dict
    timing: dict = field(default_factory=dict)


# Adapted from ActivitySim 1.5.1: activitysim/abm/models/util/cdap.py (BSD-3-Clause).
def assign_cdap_rank(persons, person_type_map, channel):
    """ActivitySim's ``assign_cdap_rank`` (adds ``cdap_rank`` to ``persons``); returns the ranks and the uniforms."""
    RANK_WORKER, RANK_CHILD, RANK_BACKFILL, RANK_UNASSIGNED = 1, 2, 3, 9
    persons["cdap_rank"] = RANK_UNASSIGNED
    workers = (
        persons.loc[persons[_PTYPE].isin(person_type_map["WORKER"]), [_HH_ID, _PTYPE]]
        .sort_values(by=[_HH_ID, _PTYPE], ascending=[True, True])
        .groupby(_HH_ID)
        .head(2)
    )
    persons.loc[workers.index, "cdap_rank"] = RANK_WORKER
    del workers
    children = (
        persons.loc[persons[_PTYPE].isin(person_type_map["CHILD"]), [_HH_ID, _PTYPE, _AGE]]
        .sort_values(by=[_HH_ID, _PTYPE], ascending=[True, True])
        .groupby(_HH_ID)
        .head(3)
    )
    persons.loc[children.index, "cdap_rank"] = RANK_CHILD
    del children
    others = persons[[_HH_ID, "cdap_rank"]].copy()
    rands = pd.Series(channel.random_for_rows(persons.index.to_numpy(), 1)[:, 0], index=persons.index)
    others["random_order"] = rands.to_numpy()
    others = others.sort_values(by=[_HH_ID, "random_order"], ascending=[True, True]).groupby(_HH_ID).head(MAX_HHSIZE)
    persons.loc[others[others.cdap_rank == RANK_UNASSIGNED].index, "cdap_rank"] = RANK_BACKFILL
    del others
    p = persons[[_HH_ID, "cdap_rank", _AGE]].sort_values(by=[_HH_ID, "cdap_rank", _AGE], ascending=[True, True, True])
    rank = p.groupby(_HH_ID).size().map(range)
    rank = [item + 1 for sublist in rank for item in sublist]
    p["cdap_rank"] = rank
    persons["cdap_rank"] = p["cdap_rank"]
    return persons["cdap_rank"], rands


def eval_utilities(spec, choosers, locals_d):
    """ActivitySim's ``eval_utilities`` for a utility spec: a frame of utilities on the choosers' index."""
    X = _expr.expression_values(spec, choosers, locals_d)
    U = _expr.utilities(X, spec.astype(np.float64).to_numpy())
    return pd.DataFrame(U, index=choosers.index, columns=spec.columns)


def individual_utilities(model, persons, env):
    indiv_utils = eval_utilities(model.indiv_spec, persons, env)
    useful_columns = [_HH_ID, _PTYPE, "cdap_rank", _HH_SIZE]
    indiv_utils[useful_columns] = persons[useful_columns]
    return indiv_utils


# Adapted from ActivitySim 1.5.1: activitysim/abm/models/util/cdap.py (BSD-3-Clause).
def add_interaction_column(choosers, p_tup):
    """ActivitySim's ``add_interaction_column``: e.g. ``p1_p3``, the two persons' ptypes sorted, as an integer."""
    if p_tup != tuple(sorted(p_tup)):
        raise RuntimeError("add_interaction_column tuple not sorted")
    dest_col = "_".join(["p%s" % pnum for pnum in p_tup])
    choosers[dest_col] = choosers[add_pn("ptype", p_tup[0])].astype(str)
    for pnum in p_tup[1:]:
        choosers[dest_col] = choosers[dest_col] + choosers[add_pn("ptype", pnum)].astype(str)
    choosers[dest_col] = choosers[dest_col].apply(lambda x: "".join(sorted(x))).astype(int)


# Adapted from ActivitySim 1.5.1: activitysim/abm/models/util/cdap.py (BSD-3-Clause).
def hh_choosers(indiv_utils, hhsize):
    """ActivitySim's ``hh_choosers``: one row per household of the size, the ranked persons' ptypes and utilities, the
    interaction columns."""
    merge_cols = [_HH_ID, _PTYPE, "M", "N", "H"]
    if hhsize > MAX_HHSIZE:
        raise RuntimeError("hh_choosers hhsize > MAX_HHSIZE")
    if hhsize < MAX_HHSIZE:
        include_households = indiv_utils[_HH_SIZE] == hhsize
    else:
        include_households = indiv_utils[_HH_SIZE] >= MAX_HHSIZE
    choosers = indiv_utils.loc[include_households & (indiv_utils["cdap_rank"] == 1), merge_cols]
    choosers.columns = add_pn(merge_cols, 1)
    for pnum in range(2, hhsize + 1):
        rhs = indiv_utils.loc[include_households & (indiv_utils["cdap_rank"] == pnum), merge_cols]
        rhs.columns = add_pn(merge_cols, pnum)
        choosers = pd.merge(left=choosers, right=rhs, on=_HH_ID)
    choosers.set_index(_HH_ID, inplace=True)
    choosers.index.name = _HH_ID
    for pnum in range(1, hhsize + 1):
        pn_cols = add_pn(["M", "N", "H"], pnum)
        choosers[pn_cols] = choosers[pn_cols].astype(float)
    for i in range(2, min(hhsize, MAX_INTERACTION_CARDINALITY) + 1):
        for tup in itertools.combinations(list(range(1, hhsize + 1)), i):
            add_interaction_column(choosers, tup)
    choosers["hhsize"] = hhsize
    return choosers


def make_choices(probs, channel):
    """ActivitySim's ``logit.make_choices`` for a probability frame: (positions, uniforms)."""
    bad = (probs.sum(axis=1) - np.ones(len(probs.index))).abs() > BAD_PROB_THRESHOLD
    if bad.any():
        raise ValueError(f"cdap: {int(bad.sum())} rows' probabilities do not sum to 1")
    rands = channel.random_for_rows(probs.index.to_numpy(), 1)[:, 0]
    return _logit.make_choices(probs.to_numpy(np.float64), rands), rands


def household_activity_choices(model, indiv_utils, hhsize, env, channel, members_of):
    """ActivitySim's ``household_activity_choices`` (no joint tour utility): the patterns, and the size's record."""
    if hhsize == 1:
        utils = indiv_utils.loc[indiv_utils[_HH_SIZE] == 1, [_HH_ID, "M", "N", "H"]]
        utils = utils.set_index(_HH_ID)
        utils.index.name = _HH_ID
    else:
        choosers = hh_choosers(indiv_utils, hhsize)
        utils = eval_utilities(model.specs[hhsize], choosers, _expr.local_utilities(model.global_constants))
    if len(utils.index) == 0:
        return pd.Series(dtype="float64"), None
    U = utils.to_numpy(np.float64).copy()
    P = _logit.utils_to_probs(utils.to_numpy(np.float64).copy())
    probs = pd.DataFrame(P, index=utils.index, columns=utils.columns)
    idx, rands = make_choices(probs, channel)
    choices = pd.Series(utils.columns[idx].values, index=utils.index)
    group = SizeGroup(
        hhsize, utils.index, members_of(utils.index, hhsize), U, P, rands, np.asarray(idx), list(utils.columns)
    )
    return choices, group


# Adapted from ActivitySim 1.5.1: activitysim/abm/models/util/cdap.py (BSD-3-Clause).
def unpack_cdap_indiv_activity_choices(persons, hh_choices):
    """ActivitySim's ``unpack_cdap_indiv_activity_choices``."""
    cdap_indivs = persons["cdap_rank"] <= MAX_HHSIZE
    indiv_activity = pd.merge(
        left=persons.loc[cdap_indivs, [_HH_ID, "cdap_rank"]],
        right=hh_choices.to_frame(name="hh_choices"),
        left_on=_HH_ID,
        right_index=True,
    )
    indiv_activity["cdap_activity"] = ""
    for i in range(MAX_HHSIZE):
        pnum_i = indiv_activity["cdap_rank"] == i + 1
        indiv_activity.loc[pnum_i, ["cdap_activity"]] = indiv_activity[pnum_i]["hh_choices"].str[i]
    return indiv_activity["cdap_activity"]


# Adapted from ActivitySim 1.5.1: activitysim/core/simulate.py (BSD-3-Clause).
def eval_variables(exprs, df, locals_d):
    """ActivitySim's ``simulate.eval_variables``: a frame of expression values, non-numeric results as int8."""
    env = dict(locals_d)
    env["df"] = df

    def to_array(x):
        if x is None or np.isscalar(x):
            a = np.asanyarray([x] * len(df.index))
        elif isinstance(x, pd.Series):
            a = x.values
        else:
            a = x
        if not np.issubdtype(a.dtype, np.number):
            a = a.astype(np.int8)
        return a

    values = OrderedDict()
    resolvers = None
    for expr in exprs:
        with np.errstate(all="ignore"):
            if expr.startswith("@"):
                x = eval(expr[1:], {}, env)
            else:
                if resolvers is None:
                    resolvers = _expr.column_resolvers(df)
                x = pd.eval(expr, resolvers=_expr.fresh(resolvers), target=df)
        values[expr] = to_array(x)
    out = pd.DataFrame.from_dict(values)
    out.index = df.index
    return out


def extra_hh_member_choices(model, persons, env, channel):
    """ActivitySim's ``extra_hh_member_choices``: (choices, record)."""
    choosers = persons[persons["cdap_rank"] > MAX_HHSIZE]
    if len(choosers.index) == 0:
        return pd.Series(dtype="float64"), dict(
            ids=choosers.index, probabilities=np.zeros((0, 3)), rands=np.zeros(0), positions=np.zeros(0, dtype=np.int32)
        )
    values = eval_variables(model.fixed_proportions.index, choosers, env)
    proportions = values.dot(model.fixed_proportions)
    probs = proportions.div(proportions.sum(axis=1), axis=0)
    idx, rands = make_choices(probs, channel)
    choices = pd.Series(probs.columns[idx].values, index=probs.index)
    return choices, dict(
        ids=probs.index,
        columns=list(probs.columns),
        probabilities=probs.to_numpy(np.float64),
        rands=rands,
        positions=np.asarray(idx),
    )


def run(model, tables, base_seed=0):
    """The whole step on a state's tables: the persons and households with the activities and their annotations."""
    t0 = time.perf_counter()
    tables = plain_tables({k: tables[k] for k in TABLES})
    pm = persons_merged(tables["persons"], tables["households"], tables["land_use"], tables["accessibility"])
    if "chunk_id" in pm.columns:
        raise ValueError("cdap: persons_merged already holds chunk_id")
    persons_channel = Channel("persons", STEP, base_seed)
    households_channel = Channel("households", STEP, base_seed)
    env = _expr.local_utilities(model.global_constants)
    env.update(model.constants)
    persons = pm.copy()
    ranks, rank_rands = assign_cdap_rank(persons, model.person_type_map, persons_channel)
    t1 = time.perf_counter()
    ranked = persons[persons.cdap_rank <= MAX_HHSIZE]
    indiv_utils = individual_utilities(model, ranked, env)
    by_rank = ranked[[_HH_ID, "cdap_rank"]]

    def members_of(households, hhsize):
        sel = by_rank[by_rank[_HH_ID].isin(households) & (by_rank.cdap_rank <= hhsize)]
        table = sel.reset_index().pivot(index=_HH_ID, columns="cdap_rank", values=sel.index.name or "person_id")
        return table.reindex(households).to_numpy(np.int64)

    hh_choices_list, groups = [], []
    for hhsize in range(1, MAX_HHSIZE + 1):
        choices, group = household_activity_choices(model, indiv_utils, hhsize, env, households_channel, members_of)
        hh_choices_list.append(choices)
        if group is not None:
            groups.append(group)
    hh_activity_choices = pd.concat(hh_choices_list)
    cdap_person_choices = unpack_cdap_indiv_activity_choices(persons, hh_activity_choices)
    extra_person_choices, extra = extra_hh_member_choices(model, persons, env, persons_channel)
    person_choices = pd.concat([cdap_person_choices, extra_person_choices])
    persons["cdap_activity"] = person_choices
    t2 = time.perf_counter()
    choices = persons["cdap_activity"].reindex(tables["persons"].index)
    choices = choices.astype(pd.api.types.CategoricalDtype(["", "M", "N", "H"], ordered=False))
    out_persons = tables["persons"].copy()
    out_persons["cdap_activity"] = choices
    out_households = tables["households"].copy()
    current = {"persons": out_persons, "households": out_households}
    for table in ("persons", "households"):  # ActivitySim's annotate_tables order
        if table not in model.annotate:
            continue
        spec, table_names, alias = model.annotate[table]
        helpers = {}
        for t in table_names:
            if t not in current:
                raise NotImplementedError(f"cdap: annotate_{table} TABLES {t!r}")
            helpers[t] = current[t]
        aenv = _expr.local_utilities(model.global_constants)
        aenv.update(model.constants)
        results = _expr.compute_columns(current[table], spec.copy(), helpers, aenv, df_alias=alias)
        _expr.assign_in_place(current[table], results)
    offsets = dict(persons=dict(persons_channel.offsets), households=dict(households_channel.offsets))
    return Result(
        ranks.copy(),
        rank_rands,
        indiv_utils[["M", "N", "H"]].copy(),
        groups,
        extra,
        choices,
        current["persons"],
        current["households"],
        offsets,
        dict(rank=t1 - t0, choice=t2 - t1, tables=time.perf_counter() - t2),
    )
