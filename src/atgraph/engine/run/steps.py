"""The engine's steps as the runner calls them.

One adapter per model name of ``settings.yaml``'s ``models`` (ARC's 31 shard steps; #32-#35, the tail, run once
on the merged state, ``run.tail``).  An adapter takes the run's ``Context`` and the parent ``EngineState`` and
returns the tables the step writes and its info (timing, counts).

New tables are registered in the order ActivitySim's step adds them (``EngineState.after`` appends them in the order of
``writes``): #2 households, persons, the size tables, person_windows (``initialize_households``: the two loads, then
``shadow_pricing.add_size_tables``, then the person_windows preload); #4 and #5, after the persons and households,
the model's ``SHADOW_PRICE_TABLE`` when the run prices (the prices of the iteration that turns out to be the last:
every iteration's state carries its own) and then its ``MODELED_SIZE_TABLE`` (``iterate_location_choice`` adds both
once the iterations are done).

The steps that need more than the parent state get it from the context: #1 and #2 the data directory, #2 the
shard's roster, #4 and #5 the shadow-pricing round (iteration and prices; ``atgraph.engine.run`` computes them from
every shard's choices, or reads a reference run's), #24 the whole population's counts, #28 the
shard's rows of the run's pattern order.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import pandas as pd

from .. import config as _cfg
from ..steps import (
    atwork_subtour_frequency,
    auto_ownership,
    free_parking,
    joint_tour_composition,
    joint_tour_frequency,
    mandatory_tour_frequency,
    non_mandatory_tour_frequency,
)


@dataclass
class Round:
    """One shadow-pricing iteration of #4 or #5: its number (from 1, as ActivitySim counts) and its prices."""

    iteration: int
    prices: pd.DataFrame


@dataclass
class Context:
    configs: tuple  # configuration directories, searched in order
    data: str  # the data directory (#1 land use, #2 households and persons)
    skims: str  # the compact skim store (``skims.CompactSkimStore``)
    household_ids: list = None  # the shard's households, in the roster's order (#2)
    sample_size: int = 0  # the run's households_sample_size
    rounds: dict = field(default_factory=dict)  # ordinal (4, 5) -> Round
    population_counts: dict = None  # #24's whole-population counts (``stop_frequency.load_population_counts``)
    order: pd.DataFrame = None  # #28's pattern order of the shard's tours
    precomputed: dict = field(default_factory=dict)  # step -> writes computed once for the run (#3; see run.region)
    cache: dict = field(default_factory=dict)  # models and the skim dictionary, built once per process
    workers: int = 1  # processes a step may fork for itself (#3 in the run's parent)
    results: dict = None  # step -> its result object, kept when a dict (the expectation levels, ``explain``)
    models: dict = field(default_factory=dict)  # step -> its model, kept with the result
    step: str = None  # the step that is running
    use_shadow_pricing: bool = True  # the run's switch: #4 and #5 register their SHADOW_PRICE_TABLE only when on
    world: dict = None  # Stage 5: {19: k, 23: j}, the world #19 and #23 take (``tour_mode_choice.kth_positive``)
    weights: dict = None  # Stage 5: ordinal -> pd.Series of the choosers' weights in the world, by tour id

    def model(self, key, factory):
        hit = self.cache.get(key)
        if hit is None:
            hit = self.cache[key] = factory()
        return hit

    def configs_obj(self):
        return self.model(("configs", self.configs), lambda: _cfg.Configs(self.configs))

    def skim_dict(self):
        from ..skims import CompactSkimStore, SkimDict

        return self.model(("skim_dict", self.skims), lambda: SkimDict(CompactSkimStore(self.skims)))


def _keep(ctx, name, result, model=None):
    """The step's whole result (its batches, probabilities and uniforms) for a caller that asks for it: the expectation
    levels read the probability surfaces of #24-#31 off the steps' own results (``atgraph.expect.base``), and
    ``atgraph.explanation`` shows a household's part of every step's.  ``name`` None: the step that is running."""
    if ctx.results is not None:
        name = ctx.step if name is None else name
        ctx.results[name] = result
        if model is not None:
            ctx.models[name] = model


def model_names(configs):
    """The run's steps: ``settings.yaml``'s ``models``, in order."""
    return list(_cfg.Configs(configs).settings("settings.yaml")["models"])


def _tables(state, names, copy=False):
    return {t: (state.table(t).copy() if copy else state.table(t)) for t in names}


# ---------------------------------------------------------------- a0: #1-#3


def _initialize_landuse(ctx, state):
    from ..steps import initialize_landuse as m1

    model = ctx.model(("initialize_landuse", ctx.data), lambda: m1.Model(ctx.configs_obj(), ctx.data))
    r = m1.run(model)
    return {"land_use": r.land_use, "accessibility": r.accessibility}, dict(r.timing)


def _initialize_households(ctx, state):
    from ..steps import initialize_households as m2

    if ctx.household_ids is None:
        raise ValueError("initialize_households needs the shard's roster")
    model = ctx.model(("initialize_households", ctx.data), lambda: m2.Model(ctx.configs_obj(), ctx.data))
    r = m2.run(
        model,
        _tables(state, ("land_use", "accessibility")),
        household_ids=list(ctx.household_ids),
        sample_size=ctx.sample_size,
    )
    writes = {"households": r.households, "persons": r.persons}
    writes.update(r.size_tables)  # school_destination_size, workplace_destination_size
    writes["person_windows"] = r.person_windows
    return writes, dict(r.timing, info=r.info)


def _compute_accessibility(ctx, state):
    """#3.  No household enters it, so a run computes it once (``precomputed``: the table and the fingerprint of the
    land use it was computed from, which must be this state's)."""
    pre = ctx.precomputed.get("compute_accessibility")
    if pre is not None:
        from .state import fingerprint

        if fingerprint(state.table("land_use")) != pre["land_use_fingerprint"]:
            raise ValueError("compute_accessibility: the precomputed table belongs to another land use")
        return {"accessibility": pre["accessibility"]}, dict(precomputed=True)
    from ..steps import compute_accessibility as m3

    model = ctx.model(("compute_accessibility",), lambda: m3.Model(ctx.configs_obj()))
    r = m3.run(model, _tables(state, ("land_use", "accessibility")), ctx.skim_dict(), workers=ctx.workers)
    return {"accessibility": r.accessibility}, dict(r.timing)


# ---------------------------------------------------------------- #4, #5: one shadow-pricing iteration


def modeled_size(persons, choice_col, segment_col, segments, desired):
    """ActivitySim's ``ShadowPriceCalculator.set_choices``: the choosers' chosen zones counted by zone and segment, an
    int table shaped like ``desired`` (choosers: a chosen zone >= 0; the others hold -1)."""
    chosen = persons[choice_col] >= 0
    choices, segment_ids = persons.loc[chosen, choice_col], persons.loc[chosen, segment_col]
    modeled = pd.DataFrame(index=desired.index)
    for name in desired:
        modeled[name] = choices[(segment_ids == segments[name])].value_counts()
    return modeled.fillna(0).astype(int)


def _location(ordinal):
    def adapter(ctx, state):
        from ..steps import location_choice as m45

        round_ = ctx.rounds.get(ordinal)
        if round_ is None:
            raise ValueError(f"step {ordinal} needs its shadow-pricing round")
        model = ctx.model(("location_choice", ordinal), lambda: m45.Model(ctx.configs_obj(), ordinal))
        r = m45.run(
            model,
            _tables(state, model.tables),
            ctx.skim_dict(),
            round_.prices,
            round_.iteration,
            base_seed=state.base_seed,
        )
        _keep(ctx, None, r, model)
        writes = {"persons": r.persons, "households": r.households}
        settings = ctx.configs_obj().settings(m45.STEPS[ordinal][1])
        prices = settings.get("SHADOW_PRICE_TABLE")
        if ctx.use_shadow_pricing and prices:  # ActivitySim registers the last iteration's prices before the sizes
            writes[prices] = round_.prices
        table = settings.get("MODELED_SIZE_TABLE")
        if table:
            desired = state.table(model.size_table).sort_index()
            writes[table] = modeled_size(r.persons, model.choice_col, model.segment_col, model.segments, desired)
        return writes, dict(r.timing, info=dict(iteration=round_.iteration))

    adapter.__name__ = f"_location_{ordinal}"
    return adapter


# ---------------------------------------------------------------- a: #6-#23


def _plain(m, tables=None, outputs=()):
    """A step whose call is ``run(model, tables, base_seed)``: its module, the tables it reads (default: the module's
    ``TABLES``) and the result fields it writes, in order."""
    name = m.__name__.rsplit(".", 1)[1]

    def adapter(ctx, state):
        model = ctx.model((name,), lambda: m.Model(ctx.configs_obj()))
        r = m.run(model, _tables(state, tables if tables is not None else m.TABLES), base_seed=state.base_seed)
        _keep(ctx, None, r, model)
        return {field_name: getattr(r, field_name) for field_name in outputs}, dict(r.timing)

    adapter.__name__ = f"_{name}"
    return adapter


def _joint_tour_participation(ctx, state):
    from ..steps import joint_tour_participation as m13

    model = ctx.model(("joint_tour_participation",), lambda: m13.Model(ctx.configs_obj()))
    r = m13.run(model, _tables(state, m13.TABLES), base_seed=state.base_seed)
    _keep(ctx, None, r, model)
    info = dict(candidates=len(r.candidates), iterations=len(r.draws), participants=len(r.participants))
    return (
        {"tours": r.tours, "joint_tour_participants": r.participants, "persons": r.persons},
        dict(r.timing, info=info),
    )


def _cdap(ctx, state):
    from ..steps import cdap as m8

    model = ctx.model(("cdap",), lambda: m8.Model(ctx.configs_obj()))
    r = m8.run(model, _tables(state, m8.TABLES), base_seed=state.base_seed)
    _keep(ctx, None, r, model)
    info = dict(sizes={str(g.hhsize): len(g.households) for g in r.groups}, extra=len(r.extra["ids"]))
    return {"persons": r.persons, "households": r.households}, dict(r.timing, info=info)


def _tour_destination(ordinal):
    def adapter(ctx, state):
        from ..steps import tour_destination as m17

        model = ctx.model(("tour_destination", ordinal), lambda: m17.Model(ctx.configs_obj(), ordinal))
        r = m17.run(model, _tables(state, m17.TABLES), ctx.skim_dict(), base_seed=state.base_seed)
        _keep(ctx, None, r, model)
        return {"tours": r.tours}, dict(r.timing)

    adapter.__name__ = f"_tour_destination_{ordinal}"
    return adapter


def _tour_scheduling(ordinal):
    def adapter(ctx, state):
        from ..steps import tour_scheduling as ms

        model = ctx.model(("tour_scheduling", ordinal), lambda: ms.Model(ctx.configs_obj(), ordinal))
        r = ms.run(model, _tables(state, model.tables), ctx.skim_dict(), base_seed=state.base_seed)
        _keep(ctx, None, r, model)
        writes = {"tours": r.tours}
        if r.person_windows is not None:  # #22 leaves the persons' windows alone
            writes["person_windows"] = r.person_windows
        return writes, dict(r.timing)

    adapter.__name__ = f"_tour_scheduling_{ordinal}"
    return adapter


def _tour_mode_choice(ordinal):
    """#19 and #23: one model (``tour_mode_choice.yaml``, as ActivitySim's atwork_subtour_mode_choice reads it too)."""

    def adapter(ctx, state):
        from ..steps import tour_mode_choice as m19

        model = ctx.model(("tour_mode_choice",), lambda: m19.Model(ctx.configs_obj()))
        tables = _tables(state, ("tours", "persons", "households", "land_use", "accessibility"))
        world = (ctx.world or {}).get(ordinal)
        weigh = ctx.weights is not None
        r = m19.run(model, tables, ctx.skim_dict(), ordinal, base_seed=state.base_seed, world=world, weigh=weigh)
        if r.weight is not None:
            ctx.weights[ordinal] = pd.Series(r.weight, index=r.tour_mode.index)
            ctx.weights[("positive", ordinal)] = pd.Series(r.positive, index=r.tour_mode.index)
        _keep(ctx, None, r, model)
        return {"tours": r.tours}, dict(r.evaluation.timing)

    adapter.__name__ = f"_tour_mode_choice_{ordinal}"
    return adapter


# ---------------------------------------------------------------- b: #24-#27


def _stop_frequency(ctx, state):
    from ..steps import stop_frequency as m24

    model = ctx.model(("stop_frequency",), lambda: m24.Model(ctx.configs_obj()))
    world = (ctx.world or {}).get(24)  # Stage 6: every tour at its world-th alternative with P > 0, or a named one
    r = m24.run(
        model,
        _tables(state, m24.TABLES),
        ctx.skim_dict(),
        base_seed=state.base_seed,
        population_counts=ctx.population_counts,
        world=world,
        weigh=world is not None,
    )
    if r.weight is not None:
        ctx.weights[24] = pd.Series(r.weight, index=r.choosers)
        ctx.weights[("positive", 24)] = pd.Series(r.positive, index=r.choosers)
    _keep(ctx, "stop_frequency", r, model)
    return {"tours": r.tours, "trips": r.trips}, dict(r.timing)


def _trip_purpose(ctx, state):
    from ..steps import trip_purpose as m25

    model = ctx.model(("trip_purpose",), lambda: m25.Model(ctx.configs_obj()))
    r = m25.run(model, _tables(state, model.tables), ctx.skim_dict(), base_seed=state.base_seed)
    _keep(ctx, "trip_purpose", r, model)
    info = dict(anchors=len(r.anchors), drawn=0 if r.draws is None else len(r.draws.trips))
    return {"trips": r.trips}, dict(r.timing, info=info)


def _trip_destination(ctx, state):
    from ..steps import trip_destination as m26

    model = ctx.model(("trip_destination",), lambda: m26.Model(ctx.configs_obj()))
    tables = _tables(state, m26.TABLES, copy=True)  # the step works on its trips in place
    r = m26.run(model, tables, ctx.skim_dict(), base_seed=state.base_seed)
    _keep(ctx, "trip_destination", r, model)
    return {"trips": r.trips}, dict(r.timing)


def _trip_purpose_and_destination(ctx, state):
    from ..steps import trip_purpose_and_destination as m27

    model = ctx.model(("trip_purpose_and_destination",), lambda: m27.Model(ctx.configs_obj()))
    r = m27.run(model, _tables(state, model.tables), ctx.skim_dict(), base_seed=state.base_seed)
    _keep(ctx, "trip_purpose_and_destination", r, model)
    info = dict(
        case=r.case,
        failed=[int(x) for x in r.initial.get("failed", ())],
        retry=len(r.initial.get("retry", ())),
        rounds=len(r.rounds),
        removed=[] if r.removed is None else [int(x) for x in r.removed],
    )
    return {"trips": r.trips}, dict(r.timing, info=info)


# ---------------------------------------------------------------- c: #28-#31


def _trip_scheduling_choice(ctx, state):
    from ..steps import trip_scheduling_choice as m28

    if ctx.order is None:
        raise ValueError("trip_scheduling_choice needs the run's pattern order for the shard")
    model = ctx.model(("trip_scheduling_choice",), lambda: m28.Model(ctx.configs_obj()))
    r = m28.run(model, _tables(state, model.tables), ctx.skim_dict(), order=ctx.order, base_seed=state.base_seed)
    _keep(ctx, "trip_scheduling_choice", r, model)
    return {"tours": r.tours}, dict(r.timing)


def _trip_departure_choice(ctx, state):
    from ..steps import trip_departure_choice as m29

    model = ctx.model(("trip_departure_choice",), lambda: m29.Model(ctx.configs_obj()))
    r = m29.run(model, _tables(state, ("trips", "tours")), ctx.skim_dict(), base_seed=state.base_seed)
    _keep(ctx, "trip_departure_choice", r, model)
    return {"trips": r.trips}, dict(r.timing)


def _trip_mode_choice(ctx, state):
    from ..steps import trip_mode_choice as m30

    model = ctx.model(("trip_mode_choice",), lambda: m30.Model(ctx.configs_obj()))
    tables = _tables(state, ("trips", "tours", "persons", "households", "land_use", "accessibility"))
    r = m30.run(model, tables, ctx.skim_dict(), base_seed=state.base_seed)
    _keep(ctx, "trip_mode_choice", r, model)
    return {"trips": r.trips}, dict(r.evaluation.timing)


def _parking_location(ctx, state):
    from ..steps import parking_location as m31

    model = ctx.model(("parking_location",), lambda: m31.Model(ctx.configs_obj()))
    r = m31.run(model, _tables(state, m31.TABLES), ctx.skim_dict(), base_seed=state.base_seed)
    _keep(ctx, "parking_location", r, model)
    return {"trips": r.trips}, dict(r.timing)


ADAPTERS = {
    "initialize_landuse": _initialize_landuse,
    "initialize_households": _initialize_households,
    "compute_accessibility": _compute_accessibility,
    "school_location": _location(4),
    "workplace_location": _location(5),
    "auto_ownership_simulate": _plain(
        auto_ownership, tables=("households", "land_use", "accessibility"), outputs=("households",)
    ),
    "free_parking": _plain(
        free_parking, tables=("persons", "households", "land_use", "accessibility"), outputs=("persons",)
    ),
    "cdap_simulate": _cdap,
    "mandatory_tour_frequency": _plain(
        mandatory_tour_frequency,
        tables=("persons", "households", "land_use", "accessibility"),
        outputs=("persons", "tours"),
    ),
    "mandatory_tour_scheduling": _tour_scheduling(10),
    "joint_tour_frequency": _plain(joint_tour_frequency, outputs=("households", "tours")),
    "joint_tour_composition": _plain(joint_tour_composition, outputs=("tours",)),
    "joint_tour_participation": _joint_tour_participation,
    "joint_tour_destination": _tour_destination(14),
    "joint_tour_scheduling": _tour_scheduling(15),
    "non_mandatory_tour_frequency": _plain(non_mandatory_tour_frequency, outputs=("persons", "tours")),
    "non_mandatory_tour_destination": _tour_destination(17),
    "non_mandatory_tour_scheduling": _tour_scheduling(18),
    "tour_mode_choice_simulate": _tour_mode_choice(19),
    "atwork_subtour_frequency": _plain(atwork_subtour_frequency, outputs=("tours",)),
    "atwork_subtour_destination": _tour_destination(21),
    "atwork_subtour_scheduling": _tour_scheduling(22),
    "atwork_subtour_mode_choice": _tour_mode_choice(23),
    "stop_frequency": _stop_frequency,
    "trip_purpose": _trip_purpose,
    "trip_destination": _trip_destination,
    "trip_purpose_and_destination": _trip_purpose_and_destination,
    "trip_scheduling_choice": _trip_scheduling_choice,
    "trip_departure_choice": _trip_departure_choice,
    "trip_mode_choice": _trip_mode_choice,
    "parking_location": _parking_location,
}

# the step before which a sharded run synchronises (whole population), and the first step of the tail
SYNC_BEFORE = {
    "school_location": "shadow",
    "workplace_location": "shadow",
    "stop_frequency": "counts",
    "trip_scheduling_choice": "order",
}
TAIL = ("write_data_dictionary", "track_skim_usage", "write_trip_matrices", "write_tables")


def supported(name):
    """Whether the engine has the step ``name`` of a model list."""
    return name in ADAPTERS or name in TAIL


def phases(models, iterations):
    """The phases of a shard: a0, s1..sK, w1..wK, a, b, c, as (name, [model names]) in run order.  ``iterations``:
    the iterations each location model runs, {"school": K, "workplace": K} (the run decides them from the fit)."""
    names = [m for m in models if m not in TAIL]
    unknown = [m for m in names if m not in ADAPTERS]
    if unknown:
        raise ValueError(f"no engine step for {unknown}")
    i4, i5 = names.index("school_location"), names.index("workplace_location")
    i24, i28 = names.index("stop_frequency"), names.index("trip_scheduling_choice")
    if not (i4 + 1 == i5 < i24 < i28):
        raise ValueError(
            "the location, stop-frequency and trip-scheduling steps are not in the order of the prototype_arc model"
        )
    out = [("a0", names[:i4])]
    out += [(f"s{k}", ["school_location"]) for k in range(1, iterations["school"] + 1)]
    out += [(f"w{k}", ["workplace_location"]) for k in range(1, iterations["workplace"] + 1)]
    out += [("a", names[i5 + 1 : i24]), ("b", names[i24:i28]), ("c", names[i28:])]
    return out


def run_step(ctx, state, name):
    """One step on ``state``: the child state and the step's info (``seconds``, the adapter's timing and counts)."""
    t0 = time.perf_counter()
    ctx.step = name
    writes, timing = ADAPTERS[name](ctx, state)
    t1 = time.perf_counter()
    child = state.after(name, writes)
    info = dict(
        step=name,
        seconds=round(t1 - t0, 3),
        bookkeeping=round(time.perf_counter() - t1, 3),
        writes=list(writes),
        timing={k: v for k, v in timing.items() if k != "info"},
    )
    if "info" in timing:
        info["info"] = timing["info"]
    return child, info
