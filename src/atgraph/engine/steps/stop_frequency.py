"""#24 stop_frequency, following ActivitySim 1.5.1 ``activitysim.abm.models.stop_frequency``.

Scope: no estimation and no tracing; table annotations in the settings are refused, not ignored (ARC has none);
school escort trips (whose presence makes ActivitySim merge them into the trips) are not supported: the step is run on
states without them.

1. Choosers: ``tours_merged`` (the tours joined to ``persons_merged`` on ``person_id``); every tour has a household,
   an origin and a destination.
2. The preprocessors (ARC: ``stop_frequency_annotate_tours_preprocessor``, DF ``tours_merged``, with ``persons``,
   ``land_use`` and ``accessibility``), with ``od_skims`` (origin to destination, float32 as ActivitySim's skims) and
   ``network_los`` (its ``skim_time_period_label``) and the model constants among the locals, assigned in place.
3. Per segment (``SPEC_SEGMENTS`` by ``SEGMENT_COL``, ARC: primary_purpose): the segment's spec and coefficients
   (float32; rows that are zero dropped); utilities; the logit (ARC: MNL over 0out_0in ...
   3out_3in); one uniform per tour from the ``tours`` channel (step ``stop_frequency``); the choice as the
   alternative's name, categorical over the segment's alternatives.
4. ``tours.stop_frequency`` and ``tours.primary_purpose`` assigned in place; the trips from
   ``trip.initialize_from_tours`` with the stop frequency alternatives and the largest trips per leg ActivitySim derives
   (``canonical_ids.determine_max_trips_per_leg``).

Population counts.  ARC's preprocessor counts each household's shopping and maintenance tours but looks the counts
up by person id (``num_hh_shop_tours``, ``num_hh_maint_tours``): a tour gets the count of the household whose id
equals its person id.  ActivitySim annotates the whole population at once, so on a shard the lookup must see the whole
population's counts: with ``population_counts`` (the run's synchronised table, household id -> count, as
``load_population_counts`` reads it) the two columns are replaced by the same lookup in that table, after checking
that the table holds exactly this shard's own counts for its households.  Without it (a whole-population run) the
preprocessor's own counts stand.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .. import config as _config
from .. import expressions as _expr
from .. import logit as _logit
from .. import speed
from ..canonical_ids import determine_max_trips_per_leg
from ..los import TimePeriods
from ..random import Channel
from ..tables import persons_merged, plain_tables, tours_merged
from ..trip import initialize_from_tours
from .tour_mode_choice import kth_positive

STEP = "stop_frequency"
TABLES = ("tours", "persons", "households", "land_use", "accessibility")
_REFUSED = ("annotate_trips", "annotate_tours", "annotate_vehicles", "annotate_persons", "annotate_households")


class NetworkLOS:
    """What an expression file may use of ``Network_LOS`` here: ``skim_time_period_label`` on a Series."""

    def __init__(self, periods):
        self.periods = periods

    def skim_time_period_label(self, time_period, fillna=None, as_cat=False, broadcast_to=None):
        if fillna is not None or broadcast_to is not None or np.isscalar(time_period):
            raise NotImplementedError("skim_time_period_label: only a Series, without fillna or broadcast_to")
        return self.periods.label(time_period, as_cat=as_cat)


class Model:
    """The configuration of #24, read once."""

    def __init__(self, configs, settings_file="stop_frequency.yaml"):
        s = configs.settings(settings_file)
        for key in _REFUSED:
            if s.get(key):
                raise NotImplementedError(f"{settings_file}: {key} is not supported yet")
        self.settings = s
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
        self.segment_col = s["SEGMENT_COL"]
        self.segments = []
        for segment in s["SPEC_SEGMENTS"]:
            spec = configs.model_spec(segment["SPEC"])
            coefficients = configs.model_coefficients({"COEFFICIENTS": segment["COEFFICIENTS"]})
            self.segments.append((segment[self.segment_col], _config.eval_coefficients(spec, coefficients)))
        self.alternatives = configs.model_alts("stop_frequency_alternatives.csv", set_index="alt")
        self.max_trips_per_leg = determine_max_trips_per_leg(configs)
        self.network_los = NetworkLOS(TimePeriods.from_configs(configs))


@dataclass
class Result:
    choosers: pd.Index  # the tours, in the tours table's order
    utilities: np.ndarray  # per tour (choosers' order)
    probabilities: np.ndarray
    rands: np.ndarray
    choices: np.ndarray  # positions in the segment's alternatives
    labels: pd.Series  # the choices as names, gathered by segment
    tours: pd.DataFrame
    trips: pd.DataFrame
    timing: dict = field(default_factory=dict)
    weight: np.ndarray | None = None  # in a world (``run``'s ``world``, Stage 6): each tour's weight; None in a run
    positive: np.ndarray | None = None  # with ``world`` or ``weigh``: each tour's number of alternatives with P > 0


def locals_for(model):
    env = _expr.local_utilities(model.global_constants)
    env.update(model.constants)
    return env


POPULATION_VARIABLES = (("num_hh_shop_tours", "SHOP_TOUR", "shop"), ("num_hh_maint_tours", "MAINT_TOUR", "maint"))


def count_tables(tours, constants):
    """The grouped part of the two cross-household expressions on one tours table: per household, its number of
    shopping and of maintenance tours (int64, by household id)."""
    tables = {}
    for _, constant, key in POPULATION_VARIABLES:
        counts = tours[tours.tour_type == constants[constant]].groupby("household_id").size()
        tables[key] = pd.Series(
            counts.to_numpy(dtype=np.int64), index=pd.Index(counts.index.to_numpy(dtype=np.int64), name="household_id")
        )
    return tables


def load_population_counts(path):
    """A run's synchronised population counts (``sync/COUNTS.npz``: household ids and counts per variable)."""
    with np.load(path, allow_pickle=False) as data:
        out = {}
        for _, _, key in POPULATION_VARIABLES:
            index = pd.Index(data["household_id_" + key].astype(np.int64), name="household_id")
            values = data["count_" + key].astype(np.int64)
            if not index.is_unique or (len(values) and values.min() < 1):
                raise ValueError(f"population counts {path}: the {key} table has repeated households or zero counts")
            order = np.argsort(index.to_numpy(), kind="stable")
            out[key] = pd.Series(values[order], index=index[order])
    return out


def apply_population_counts(rows, population_counts, constants):
    """The two cross-household columns looked up in the whole population's counts (checked against this shard)."""
    own = count_tables(rows, constants)
    households = pd.Index(np.unique(rows.household_id.to_numpy(dtype=np.int64)))
    for column, _, key in POPULATION_VARIABLES:
        table = population_counts[key]
        here = table[table.index.isin(households)]
        if not (here.index.equals(own[key].index) and np.array_equal(here.to_numpy(), own[key].to_numpy())):
            raise ValueError(f"stop_frequency: the population table disagrees with this shard's own {key} counts")
        values = _expr.reindex_i(table, rows.person_id)
        if values.dtype != rows[column].dtype or not values.index.equals(rows.index):
            raise ValueError(f"stop_frequency: the population lookup would change {column}'s dtype or rows")
        rows[column] = values
    return rows


def choosers(model, tables, skim_dict, population_counts=None):
    """``tours_merged`` with the preprocessors' columns."""
    merged = persons_merged(tables["persons"], tables["households"], tables["land_use"], tables["accessibility"])
    rows = tours_merged(tables["tours"], merged)
    if rows.household_id.isnull().any() or (rows.origin == -1).any() or (rows.destination == -1).any():
        raise ValueError("stop_frequency: a tour lacks a household, an origin or a destination")
    if model.preprocessors:
        if "origin" not in rows or "destination" not in rows:
            raise ValueError("stop_frequency: the tours have no origin or destination")
        od_skims = skim_dict.wrap("origin", "destination")
        _expr.set_targets(rows, [od_skims])
        env = locals_for(model)
        env.update({"od_skims": od_skims, "network_los": model.network_los})
        for spec, table_names, alias in model.preprocessors:
            helpers = {t: tables[t] for t in table_names}
            results = _expr.compute_columns(rows, spec.copy(), helpers, env, df_alias=alias)
            _expr.assign_in_place(rows, results)
    if population_counts is not None:
        apply_population_counts(rows, population_counts, model.constants)
    return rows


def _compiled_segment_utilities():
    from ..compiled import stop_frequency

    return stop_frequency.segment_utilities


@speed.faster("compile", _compiled_segment_utilities)
def segment_utilities(spec, rows, env):
    """A segment's utilities: every spec row's values over its tours, then their sum in spec order."""
    return _expr.utilities(_expr.expression_values(spec, rows, env), spec.to_numpy())


def run(model, tables, skim_dict, base_seed=0, population_counts=None, world=None, weigh=False):
    """The whole step on a state's tables; returns the tours with their stop frequency and the new trips.  ``world``
    (Stage 6): the k of ``tour_mode_choice.kth_positive`` -- every tour takes its k-th alternative with P > 0 and
    weighs its probability (a tour with fewer weighs 0 and keeps its drawn one); the random numbers are drawn as in a
    run and then not used.  ``world`` an alternative's name: every tour takes that alternative and weighs its
    probability, 0 included (Stage 6's shared legs build on it).  ``weigh`` without a world: ``Result.weight`` holds
    the probability of each drawn choice."""
    t0 = time.perf_counter()
    tables = plain_tables({k: tables[k] for k in TABLES})
    if "stop_frequency" in tables["tours"].columns or "primary_purpose" in tables["tours"].columns:
        raise ValueError("stop_frequency: the tours already hold a stop frequency or a primary purpose")
    rows = choosers(model, tables, skim_dict, population_counts)
    t1 = time.perf_counter()
    channel = Channel("tours", STEP, base_seed)
    n_alts = len(model.alternatives)
    U = np.full((len(rows), n_alts), np.nan)
    P = np.full((len(rows), n_alts), np.nan)
    rands = np.full(len(rows), np.nan)
    positions = np.full(len(rows), -1, dtype=np.int64)
    weights = np.full(len(rows), np.nan) if (world is not None or weigh) else None
    positive = np.zeros(len(rows), dtype=np.int64) if weights is not None else None
    choices_list = []
    env = locals_for(model)
    for value, spec in model.segments:
        segment = rows[rows[model.segment_col] == value]
        if len(segment) == 0:
            continue
        if spec.shape[1] != n_alts:
            raise ValueError(f"stop_frequency: segment {value!r} has {spec.shape[1]} alternatives")
        u = segment_utilities(spec, segment, env)
        if model.nests is not None:
            p, _ = _logit.nested_logit(u, list(spec.columns), model.nests)
        else:
            p = _logit.utils_to_probs(u)
        bad = np.abs(p.sum(axis=1) - 1) > 0.001
        if bad.any():
            raise ValueError(
                f"stop_frequency: {int(bad.sum())} {value} tours have probabilities that do not sum to one"
            )
        r = channel.random_for_rows(segment.index.to_numpy(), 1)[:, 0]
        pos = _logit.make_choices(p, r)
        at = rows.index.get_indexer(segment.index)
        if weights is not None:
            if isinstance(world, str):  # every tour at the named alternative, weighed by its probability (maybe 0)
                if world not in spec.columns:
                    raise ValueError(f"stop_frequency: segment {value!r} has no alternative {world!r}")
                pos = np.full(len(pos), list(spec.columns).index(world), dtype=np.int64)
                w = p[np.arange(len(pos)), pos]
            elif world is not None:
                pos, w = kth_positive(p, pos, world)
            else:
                w = p[np.arange(len(pos)), pos]
            weights[at] = w
            positive[at] = (p > 0).sum(axis=1)
        U[at], P[at], rands[at], positions[at] = u, p, r, pos
        labels = pd.Series(spec.columns[pos], index=segment.index)
        choices_list.append(labels.astype(pd.api.types.CategoricalDtype(spec.columns.tolist(), ordered=False)))
    if (positions < 0).any():
        raise ValueError("stop_frequency: a tour is in no segment")
    choices = pd.concat(choices_list)
    t2 = time.perf_counter()
    tours = tables["tours"].copy()
    _expr.assign_in_place(tours, choices.to_frame("stop_frequency"))
    if "primary_purpose" not in tours.columns:
        _expr.assign_in_place(tours, rows[["primary_purpose"]])
    trips = initialize_from_tours(tours, model.alternatives, model.max_trips_per_leg)
    return Result(
        rows.index,
        U,
        P,
        rands,
        positions,
        choices,
        tours,
        trips,
        dict(choosers=t1 - t0, choice=t2 - t1, trips=time.perf_counter() - t2),
        weights,
        positive,
    )
