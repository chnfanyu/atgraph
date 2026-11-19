"""A household's part of every step's result, as choices that can be read.

The engine's steps return what they computed: the utilities and probabilities of the alternatives, the random numbers
drawn, and the choices.  ``choices(name, model, result, state, members)`` picks out of one step's result the rows of
one household and returns them as ``Choice`` records.  Nothing is computed again here: every number shown is the one
the step used.

Every record is checked before it is returned (``Choice.check``): the choice must be what the step's rule gives for
the probabilities and the draw shown.  The rule is ActivitySim's: the probabilities are subtracted from the draw in
order, and the first alternative that brings it to zero or below is chosen.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from atgraph.engine import logit as _logit
from atgraph.engine.steps import trip_departure_choice as _m29


@dataclass
class Choice:
    """One choice of one chooser in one step."""

    step: str
    table: str  # the chooser's table: households, persons, tours, trips, joint_tour_participants
    id: int  # the chooser's id in that table
    who: str  # the chooser, for a reader
    alternatives: list  # names, in the order the step holds them
    probabilities: list
    chosen: int  # position in ``alternatives``
    draw: float
    utilities: list = None  # None where the step has probabilities only
    note: str = ""
    extra: dict = field(default_factory=dict)  # further columns per alternative, by name

    def check(self):
        """The record is consistent: the draw and the probabilities give the choice."""
        P = np.asarray(self.probabilities, dtype=np.float64)[None, :]
        if not (len(self.alternatives) == P.shape[1] and 0 <= self.chosen < P.shape[1]):
            raise ValueError(f"{self.step}, {self.who}: the record's alternatives and its choice do not fit")
        if int(_logit.make_choices(P, np.array([self.draw]))[0]) != self.chosen:
            raise ValueError(f"{self.step}, {self.who}: the draw and the probabilities do not give the choice")
        return self

    @property
    def label(self):
        return self.alternatives[self.chosen]

    @property
    def probability(self):
        return float(self.probabilities[self.chosen])


@dataclass
class Members:
    """The household's rows at one point of the run: ids by table, and names for a reader."""

    household: int
    persons: dict  # person id -> its number in the household
    tours: dict  # tour id -> (tour type, person id)
    trips: dict  # trip id -> tour id

    @classmethod
    def of(cls, state, household):
        tables = state.tables
        persons, tours, trips = {}, {}, {}
        if "persons" in tables:
            rows = tables["persons"]
            rows = rows[rows["household_id"] == household]
            numbers = rows["PNUM"] if "PNUM" in rows.columns else range(1, len(rows) + 1)
            persons = {int(i): int(n) for i, n in zip(rows.index, numbers)}
        if "tours" in tables:
            rows = tables["tours"]
            rows = rows[rows["household_id"] == household]
            tours = {int(i): (str(t), int(p)) for i, t, p in zip(rows.index, rows["tour_type"], rows["person_id"])}
        if "trips" in tables:
            rows = tables["trips"]
            rows = rows[rows["household_id"] == household]
            trips = {int(i): int(t) for i, t in zip(rows.index, rows["tour_id"])}
        return cls(int(household), persons, tours, trips)

    def ids(self, table):
        return {
            "households": {self.household: None},
            "persons": self.persons,
            "tours": self.tours,
            "trips": self.trips,
        }[table]

    def name(self, table, key):
        key = int(key)
        if table == "households":
            return "household"
        if table == "persons":
            return f"person {self.persons[key]}"
        if table == "tours":
            return f"tour {key} ({self.tours[key][0]})"
        return f"trip {key}"


TABLE_OF = {"household_id": "households", "person_id": "persons", "tour_id": "tours", "trip_id": "trips"}


def _zone(z):
    return f"zone {int(z)}"


def _here(index, keys):
    """The keys that are in ``index``, with their positions, in the index's order."""
    at = index.get_indexer(list(keys))
    found = sorted((int(i), int(k)) for i, k in zip(at, keys) if i >= 0)
    return [(k, i) for i, k in found]


def _sampled(step, table, members, choosers, sample, column, sim, note=""):
    """Choices among each chooser's own sample of alternatives (``sampling.simulate_cells``)."""
    out = []
    for key, i in _here(choosers, members.ids(table)):
        rows = sample.loc[[key]]
        count = int(sim["counts"][i])
        if len(rows) != count:
            raise ValueError(f"{step}: {members.name(table, key)} has {len(rows)} sampled rows for {count} columns")
        extra = {}
        if "pick_count" in rows.columns:
            extra["times sampled"] = [int(x) for x in rows["pick_count"]]
        out.append(
            Choice(
                step=step,
                table=table,
                id=key,
                who=members.name(table, key),
                alternatives=[_zone(z) for z in rows[column]],
                utilities=sim["utilities"][i, :count].tolist(),
                probabilities=sim["probabilities"][i, :count].tolist(),
                chosen=int(sim["positions"][i]),
                draw=float(sim["rands"][i]),
                note=note or f"among the {count} zones sampled for this chooser",
                extra=extra,
            )
        )
        if bool(sim["zero"][i]):
            out[-1].note = "no sampled zone had a positive probability: the step sets no destination for this chooser"
    return out


def _plain(step, members, choosers, names, result, table=None):
    """A choice among a fixed list of alternatives: one row of utilities and probabilities per chooser."""
    table = table or TABLE_OF[choosers.name]
    names = [str(n) for n in names]
    out = []
    for key, i in _here(choosers, members.ids(table)):
        out.append(
            Choice(
                step=step,
                table=table,
                id=key,
                who=members.name(table, key),
                alternatives=names,
                utilities=np.asarray(result.utilities)[i].tolist(),
                probabilities=np.asarray(result.probabilities)[i].tolist(),
                chosen=int(np.asarray(result.choices)[i]),
                draw=float(np.asarray(result.rands)[i]),
            )
        )
    return out


def _location(step, model, result, state, members):
    table = "persons" if step in ("school_location", "workplace_location") else "tours"
    out = []
    for segment in result.segments:
        out += _sampled(step, table, members, segment.choosers, segment.sample, "alt_dest", segment.simulate)
    return out


def _auto_ownership(step, model, result, state, members):
    return _plain(step, members, result.households.index, model.alternatives, result, table="households")


def _spec_columns(step, model, result, state, members):
    return _plain(step, members, result.choosers, model.spec.columns, result)


def _free_parking(step, model, result, state, members):
    return _plain(step, members, result.choosers, model.alternatives, result)


def _stop_frequency(step, model, result, state, members):
    return _plain(step, members, result.choosers, model.segments[0][1].columns, result)


def _non_mandatory(step, model, result, state, members):
    purposes = [c for c in model.alternatives.columns if c != "tot_tours"]
    names = []
    for _, row in model.alternatives[purposes].iterrows():
        parts = [f"{int(n)} {p}" for p, n in row.items() if n]
        names.append(", ".join(parts) if parts else "no tours")
    out = _plain(step, members, result.choosers, names, result)
    draws = result.extension_draws
    for choice in out:
        more = draws[(draws["person_id"] == choice.id) & (draws["increment"] > 0)]
        if len(more):
            added = ", ".join(f"{int(n)} more {p}" for p, n in zip(more["purpose"], more["increment"]))
            choice.note = f"then, for the purposes at the alternatives' largest count: {added}"
    return out


def _cdap(step, model, result, state, members):
    out = []
    for group in result.groups:
        for key, i in _here(group.households, members.ids("households")):
            ranked = [f"person {members.persons[int(p)]}" for p in group.members[i] if int(p) in members.persons]
            out.append(
                Choice(
                    step=step,
                    table="households",
                    id=key,
                    who="household",
                    alternatives=[str(a) for a in group.alternatives],
                    utilities=group.utilities[i].tolist(),
                    probabilities=group.probabilities[i].tolist(),
                    chosen=int(group.positions[i]),
                    draw=float(group.rands[i]),
                    note="one letter per person (M mandatory, N non-mandatory, H home), in the order "
                    + ", ".join(ranked),
                )
            )
    extra = result.extra
    for key, i in _here(extra["ids"], members.ids("persons")):
        out.append(
            Choice(
                step=step,
                table="persons",
                id=key,
                who=members.name("persons", key),
                alternatives=[str(c) for c in extra["columns"]],
                probabilities=extra["probabilities"][i].tolist(),
                chosen=int(extra["positions"][i]),
                draw=float(extra["rands"][i]),
                note="a member beyond the household's first five: chosen alone, from fixed shares",
            )
        )
    return out


def _scheduling(step, model, result, state, members):
    alts = model.alts
    out = []
    for batch in result.batches:
        sim = batch.simulate
        for key, i in _here(batch.tours, members.ids("tours")):
            open_ = np.flatnonzero(sim["available"][i])
            count = int(sim["counts"][i])
            if len(open_) != count:
                raise ValueError(f"{step}: tour {key} has {len(open_)} available alternatives for {count} columns")
            starts, ends = alts["start"].to_numpy()[open_], alts["end"].to_numpy()[open_]
            out.append(
                Choice(
                    step=step,
                    table="tours",
                    id=key,
                    who=members.name("tours", key),
                    alternatives=[f"periods {int(a)}-{int(b)}" for a, b in zip(starts, ends)],
                    utilities=sim["utilities"][i, :count].tolist(),
                    probabilities=sim["probabilities"][i, :count].tolist(),
                    chosen=int(sim["positions"][i]),
                    draw=float(sim["rands"][i]),
                    note=f"among the {count} of {len(alts)} time windows still free",
                )
            )
    return out


def _participation(step, model, result, state, members):
    candidates = result.candidates
    mine = candidates[candidates["household_id"] == members.household]
    names = [str(c) for c in model.spec.columns]
    out = []
    for key, i in _here(candidates.index, mine.index):
        person, tour = int(candidates["person_id"].iloc[i]), int(candidates["tour_id"].iloc[i])
        out.append(
            Choice(
                step=step,
                table="joint_tour_participants",
                id=key,
                who=f"person {members.persons.get(person, person)} in joint tour {tour}",
                alternatives=names,
                utilities=result.utilities[i].tolist(),
                probabilities=result.probabilities[i].tolist(),
                chosen=int(result.choices.loc[key]),
                draw=float(result.rands.loc[key]),
                note="drawn again until the tour's party fits its composition; this is the draw that was kept",
            )
        )
    return out


def _mode(step, model, result, state, members):
    table = "trips" if step == "trip_mode_choice" else "tours"
    choosers = (result.trip_mode if table == "trips" else result.tour_mode).index
    ev = result.evaluation
    out = []
    for key, i in _here(choosers, members.ids(table)):
        out.append(
            Choice(
                step=step,
                table=table,
                id=key,
                who=members.name(table, key),
                alternatives=[str(a) for a in ev.alternatives],
                utilities=ev.utilities[i].tolist(),
                probabilities=ev.probabilities[i].tolist(),
                chosen=int(result.choices[i]),
                draw=float(result.rands[i]),
                note="a nested logit: the probabilities follow the nests, so they are not a plain function of the "
                "utilities shown",
            )
        )
    return out


def _purpose_draws(step, draws, members):
    out = []
    if draws is None:
        return out
    for key, i in _here(draws.trips, members.ids("trips")):
        out.append(
            Choice(
                step=step,
                table="trips",
                id=key,
                who=members.name("trips", key),
                alternatives=[str(a) for a in draws.alternatives],
                probabilities=draws.probabilities[i].tolist(),
                chosen=int(draws.positions[i]),
                draw=float(draws.rands[i]),
                note="the purpose of an intermediate stop: shares looked up by the tour's purpose, direction and time",
            )
        )
    return out


def _trip_purpose(step, model, result, state, members):
    return _purpose_draws(step, result.draws, members)


def _destination_batches(step, batches, members):
    out = []
    for batch in batches:
        out += _sampled(step, "trips", members, batch.kept, batch.sample, "dest_zone_id", batch.simulate)
    return out


def _trip_destination(step, model, result, state, members):
    return _destination_batches(step, result.batches, members)


def _retries(step, model, result, state, members):
    out = []
    for number, round_ in enumerate(result.rounds, 1):
        again = _purpose_draws(step, round_.purpose_draws, members)
        again += _destination_batches(step, round_.destination_batches, members)
        for choice in again:
            choice.note = f"drawn again (round {number}) after a stop of the tour found no destination"
        out += again
    return out


def _trip_scheduling(step, model, result, state, members):
    out = []
    for batch in result.batches:
        sim = batch.simulate
        for key, i in _here(batch.tours, members.ids("tours")):
            rows = batch.alternatives.loc[[key]]
            count = int(sim["counts"][i])
            if len(rows) != count:
                raise ValueError(f"{step}: tour {key} has {len(rows)} patterns for {count} columns")
            names = [
                f"out {int(a)}, main {int(b)}, back {int(c)}"
                for a, b, c in zip(rows["outbound_duration"], rows["main_leg_duration"], rows["inbound_duration"])
            ]
            out.append(
                Choice(
                    step=step,
                    table="tours",
                    id=key,
                    who=members.name("tours", key),
                    alternatives=names,
                    utilities=sim["utilities"][i, :count].tolist(),
                    probabilities=sim["probabilities"][i, :count].tolist(),
                    chosen=int(sim["positions"][i]),
                    draw=float(sim["rands"][i]),
                    note="the tour's time split into its outbound leg, its main leg and its return leg, in periods",
                )
            )
    return out


def _trip_departure(step, model, result, state, members):
    out = []
    for tour in sorted(members.tours):
        for outbound in (True, False):
            leg = result.legs.get(int(_m29.tour_leg_ids([tour], [outbound])[0]))
            if leg is None:
                continue
            count = len(leg.patterns)
            out.append(
                Choice(
                    step=step,
                    table="tours",
                    id=tour,
                    who=f"{members.name('tours', tour)}, {'outbound' if outbound else 'return'} leg",
                    alternatives=[str(p) for p in leg.patterns],
                    utilities=np.asarray(leg.utilities)[:count].tolist(),
                    probabilities=np.asarray(leg.probabilities)[:count].tolist(),
                    chosen=int(leg.position),
                    draw=float(leg.rand),
                    note="the leg's time split among its trips, in periods (first trip_rest of the stops)",
                )
            )
    return out


def _parking(step, model, result, state, members):
    out = []
    for segment in result.segments:
        sim = segment.simulate
        zones = list(segment.alternatives)
        for key, i in _here(segment.choosers, members.ids("trips")):
            count = int(sim["counts"][i])
            names = [_zone(z) for z in zones] if count == len(zones) else [f"option {k + 1}" for k in range(count)]
            out.append(
                Choice(
                    step=step,
                    table="trips",
                    id=key,
                    who=members.name("trips", key),
                    alternatives=names,
                    utilities=sim["utilities"][i, :count].tolist(),
                    probabilities=sim["probabilities"][i, :count].tolist(),
                    chosen=int(sim["positions"][i]),
                    draw=float(sim["rands"][i]),
                    note="where the trip parks",
                )
            )
    return out


VIEWS = {
    "school_location": _location,
    "workplace_location": _location,
    "auto_ownership_simulate": _auto_ownership,
    "free_parking": _free_parking,
    "cdap_simulate": _cdap,
    "mandatory_tour_frequency": _spec_columns,
    "mandatory_tour_scheduling": _scheduling,
    "joint_tour_frequency": _spec_columns,
    "joint_tour_composition": _spec_columns,
    "joint_tour_participation": _participation,
    "joint_tour_destination": _location,
    "joint_tour_scheduling": _scheduling,
    "non_mandatory_tour_frequency": _non_mandatory,
    "non_mandatory_tour_destination": _location,
    "non_mandatory_tour_scheduling": _scheduling,
    "tour_mode_choice_simulate": _mode,
    "atwork_subtour_frequency": _spec_columns,
    "atwork_subtour_destination": _location,
    "atwork_subtour_scheduling": _scheduling,
    "atwork_subtour_mode_choice": _mode,
    "stop_frequency": _stop_frequency,
    "trip_purpose": _trip_purpose,
    "trip_destination": _trip_destination,
    "trip_purpose_and_destination": _retries,
    "trip_scheduling_choice": _trip_scheduling,
    "trip_departure_choice": _trip_departure,
    "trip_mode_choice": _mode,
    "parking_location": _parking,
}
NO_CHOICE = ("initialize_landuse", "initialize_households", "compute_accessibility")


def choices(name, model, result, state, members):
    """The household's choices in the step ``name``, each checked; [] for a step that makes none."""
    if name in NO_CHOICE or result is None:
        return []
    view = VIEWS.get(name)
    if view is None:
        raise KeyError(f"no view of the step {name!r}")
    return [choice.check() for choice in view(name, model, result, state, members)]
