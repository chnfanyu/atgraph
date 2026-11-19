"""One household of a finished run, step by step (``explain``).

The run's output directory holds the plan and what the run synchronized across its shards (the shadow prices, the
population counts, the order of the trip scheduling patterns).  With those, the shard that holds the household is run
again in this process (``engine.run.region.replay_shard``): the same households, the same seed, the same steps, so the
same choices, bit for bit.  The difference to the run is that every step's result is looked at before it is dropped,
and the household's part of it is kept (``views``).

Three things come out:

* the household's choices in the simulated steps, each with the alternatives, their utilities and probabilities, the
  random number drawn and the alternative it selects;
* for a run with an expectation level, what stands behind the boundary instead of draws: the probabilities of the
  steps there for the household's tours and trips, and the household's own share of the run's expected matrices,
  computed by the level's code on the household's tours alone;
* a check that this replay is the run: the household's rows of the tables the replay ends with must be the rows of the
  run's output tables, value for value.

The time this takes is the time of one shard of the run, not of the run.
"""

from __future__ import annotations

import io
import json
import mmap
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from .. import execution
from .. import manifest as _manifest
from . import views

FORMAT = "atgraph-explain-v1"


class ExplainError(Exception):
    """A household that cannot be explained; the message is for the user."""


def _shard_of(plan, household):
    order = plan["household_order"]
    try:
        position = order.index(int(household))
    except ValueError:
        raise ExplainError(f"household {household} is not in this run") from None
    for shard in plan["shards"]:
        if shard["start"] <= position < shard["stop"]:
            return shard["name"]
    raise ExplainError(f"household {household} is in no shard of the plan")


# ---------------------------------------------------------------- the replay against the run's tables


def _rows_of_file(path, household):
    """(header line, the lines of the household's rows) of an output table, or None when the table has no household
    column.  The file is scanned once for the column and once for the line ends; only the household's lines are
    read."""
    with open(path, "rb") as handle:
        header = handle.readline().decode().rstrip("\r\n")
    names = [name.strip('"') for name in header.split(",")]
    if "household_id" not in names:
        return None
    ids = pd.read_csv(path, usecols=["household_id"])["household_id"].to_numpy()
    rows = np.flatnonzero(ids == int(household))
    if not len(rows):
        return header, []
    with open(path, "rb") as handle, mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as data:
        ends = np.flatnonzero(np.frombuffer(data, dtype=np.uint8) == 10)
        if len(ends) < len(ids) + 1:
            raise ExplainError(f"{path.name}: fewer lines than rows; a field holds a line break")
        lines = [data[ends[r] + 1 : ends[r + 1]].decode().rstrip("\r") for r in rows.tolist()]
    return header, lines


def _rows_of_state(table, household):
    """The household's rows of a table of the replay, written as the run writes its output tables."""
    import pyarrow as pa
    import pyarrow.csv as pacsv

    from ..engine.steps import output_tables as _ot

    if table.index.name == "household_id":
        rows = table[table.index == int(household)]
    else:
        rows = table[table["household_id"] == int(household)]
    sink = pa.BufferOutputStream()
    pacsv.write_csv(_ot.to_arrow(rows), sink)
    text = sink.getvalue().to_pybytes().decode().splitlines()
    return text[0], text[1:]


def against_output(output, tables, household):
    """{table: its comparison} of the household's rows in the replay's ``tables`` and in the run's output files."""
    from ..verification import compare as _compare

    out = {}
    for path in sorted(Path(output).glob("final_*.csv")):
        name = path.name[len("final_") : -len(".csv")]
        if name not in tables:
            continue
        theirs = _rows_of_file(path, household)
        if theirs is None:
            continue
        mine = _rows_of_state(tables[name], household)
        if theirs == mine:
            out[name] = dict(rows=len(mine[1]), verdict="IDENTICAL")
            continue
        a = pd.read_csv(io.StringIO("\n".join([theirs[0], *theirs[1]])), low_memory=False)
        b = pd.read_csv(io.StringIO("\n".join([mine[0], *mine[1]])), low_memory=False)
        report = _compare.compare_frames(a, b)
        out[name] = dict(rows=len(mine[1]), verdict=report["verdict"], columns=report.get("columns_differing"))
    return out


# ---------------------------------------------------------------- behind the boundary


class Behind:
    """One shard at a level's boundary, as the run's workers had it: the probability surfaces of the steps behind the
    boundary, and the level's expected tables of any set of the shard's tours (``tables``), by the level's own code.
    The tables of all tours are the shard's tables in the run; the tables of one household's tours are its share."""

    def __init__(self, level, plan, shard, state, ctx, kept):
        from ..expect import base as B
        from ..expect import dp as DP
        from ..expect import front as F
        from ..expect import laststop as L
        from ..expect import twostop as TS

        self.level = level
        self.candidates, self.first_stops = None, None
        if level == "stage1":
            base = F.LeafBase(plan, state, shard, cache=ctx.cache)
            self.sh = F.stage1(base)
            self.law = DP.PointLaw(self.sh)
        else:
            keep = ("trip_destination",) if level != "stage2" else ()
            base = F.FrontBase(
                plan,
                state,
                shard,
                results={k: kept[k][0] for k in keep},
                parents={k: kept[k][1] for k in keep},
                cache=ctx.cache,
            )
            self.sh, self.d29 = F.stage2(base)
            self.law = DP.law_for(self.sh, self.d29, "stage2")
        self.leaf = B.leaf_for(base)
        if level in ("stage3", "stage4"):
            samples = base.p26_samples()
            cand, p30c, p31c, zones = B.stage3_inputs(base, self.sh, samples)
            self.s3 = L.load_from(
                self.sh, cand, p30c, p31c, zones, self.sh.p28, B.engine_rows(base), B.coef_28(base), plan["skims"]
            )
            self.candidates = cand
            if level == "stage4":
                stops, cf, p30, p31, zones2 = B.stage4_inputs(base, self.s3, samples)
                self.s4 = TS.load_from(self.s3, stops, cf, p30, p31, zones2, B.engine_rows(base))
                first = stops[stops["kind"] == "first"] if len(stops) else stops
                self.first_stops = first[~first["failed"].to_numpy(bool)] if len(first) else first

    def positions(self, tours):
        return np.flatnonzero(np.isin(self.sh.tour, sorted(tours)))

    def tables(self, tours=None):
        """{table: (origin positions, destination positions, values)} of the tours (default: every tour)."""
        from ..expect import cells as C
        from ..expect import dp as DP
        from ..expect import laststop as L
        from ..expect import twostop as TS

        tours = None if tours is None else sorted(tours)
        if self.level in ("stage1", "stage2"):
            rows = None if tours is None else self.positions(tours)
            return DP.expected_tables(self.sh, self.law, self.leaf, rows=rows)
        if self.level == "stage3":
            return C.tables(self.s3.sh, self.leaf, L.expansion(self.s3, self.d29, tours=tours))
        return C.tables(self.s4.sh, self.leaf, TS.expansion(self.s4, self.d29, tours=tours))

    def marked(self):
        """The trips into the stops the level integrates over, in the shard (as the run marks them)."""
        ids = [] if self.candidates is None or not len(self.candidates) else [self.candidates["trip_id"]]
        if self.first_stops is not None and len(self.first_stops):
            ids.append(self.first_stops["trip_id"])
        return np.sort(np.concatenate([np.asarray(x, dtype=np.int64) for x in ids])) if ids else np.zeros(0, np.int64)

    def of_household(self, tours, trips):
        """The record of one household: its trips' probabilities, its integrated stops, its expected tables."""
        from ..expect import dp as DP
        from ..expect import inputs as I

        sh = self.sh
        modes = list(sh.alternatives)
        positions = self.positions(tours)
        rows = []
        for tour in sorted(tours):
            pos = positions[sh.tour[positions] == tour]
            if not len(pos):
                continue
            n_o = int(sh.outbound[pos].sum())
            start, end = int(sh.tours.at[tour, "start"]), int(sh.tours.at[tour, "end"])
            single, _ = DP.tour_marginals(self.law, tour, start, end, n_o, len(pos) - n_o)
            for i, p in enumerate(pos.tolist()):
                share = single[i] @ np.nan_to_num(sh.P30[p], nan=0.0)
                park = None
                if sh.has_park[p]:
                    a, b = sh.park_ptr[p], sh.park_ptr[p + 1]
                    park = {int(z): float(q) for z, q in zip(sh.park_zone[a:b], sh.park_p[a:b])}
                rows.append(
                    dict(
                        trip=int(sh.trips.index[p]),
                        tour=int(tour),
                        origin=int(sh.origin[p]),
                        destination=int(sh.dest[p]),
                        periods={I.PERIODS[k]: float(x) for k, x in enumerate(single[i]) if x > 0},
                        modes={m: float(x) for m, x in zip(modes, share) if x > 0},
                        parking_if_driving=park,
                    )
                )
        stops = []
        for frame, which in (
            (self.candidates, "the last stop of its leg"),
            (self.first_stops, "the first stop of a leg with two stops"),
        ):
            if frame is None or not len(frame):
                continue
            mine = frame[frame["trip_id"].isin(list(trips))]
            for trip, ids, P in zip(mine["trip_id"], mine["ids"], mine["P"]):
                stops.append(
                    dict(
                        trip=int(trip),
                        which=which,
                        drawn=int(sh.trips.at[int(trip), "destination"]),
                        zones={int(z): float(q) for z, q in zip(np.asarray(ids), np.asarray(P))},
                    )
                )
        tables = self.tables(tours)
        sums = {name: float(np.asarray(values).sum()) for name, (_o, _d, values) in tables.items()}
        expected = dict(
            cells=int(sum(len(v[2]) for v in tables.values())),
            by_table={name: value for name, value in sorted(sums.items(), key=lambda kv: -kv[1])},
            note="by matrix, in the matrices' units, before the division by the sample rate; a matrix counts the "
            "trips its definition in write_trip_matrices counts, so one trip can be in more than one",
        )
        return dict(level=self.level, trips=rows, stops=stops, expected=expected)


def replay(output, households=(), on_choices=None):
    """The shard of the first of ``households`` (or the plan's first shard) of the finished run at ``output``, run
    again: (plan, level, shard, last state, what stands behind the boundary or None).  ``on_choices(name, model,
    result, state)`` sees every step's result."""
    from ..engine.run import region as _region
    from ..engine.steps import trip_destination as _m26
    from ..expect import level as _level

    output = Path(output)
    work = output / execution.WORK
    try:
        manifest = _manifest.read(output)
        plan = json.loads((work / "PLAN.json").read_text())
    except (FileNotFoundError, ValueError):
        raise ExplainError(f"{output} is not the output directory of a finished atgraph run") from None
    level = manifest["expectation"]["level"]
    shard = _shard_of(plan, households[0]) if households else plan["shards"][0]["name"]
    stop_after, last_step = None, None
    if level == "stage1":
        _, last_step = _level.boundary(level)
    elif level != "off":
        stop_after = "b"
    kept = {}

    def prepare(ctx):
        if level in _level.MARKED:  # as the run did: #26 keeps the probabilities of its samples
            ctx.model(("trip_destination",), lambda: _m26.Model(ctx.configs_obj())).keep_probabilities = True

    def on_step(name, parent, state, result, model):
        if on_choices is not None:
            on_choices(name, model, result, state)
        if name == "trip_destination" and level in _level.MARKED:
            kept[name] = (result, parent)

    state, ctx = _region.replay_shard(work, shard, on_step, stop_after=stop_after, last_step=last_step, prepare=prepare)
    behind = Behind(level, plan, shard, state, ctx, kept) if level != "off" else None
    return plan, level, shard, state, behind


# ---------------------------------------------------------------- the whole


def explain(output, household):
    """The record of ``household`` in the finished run at ``output`` (``FORMAT``)."""
    from ..expect import level as _level

    household = int(household)
    found = []

    def on_choices(name, model, result, state):
        found.extend(views.choices(name, model, result, state, views.Members.of(state, household)))

    plan, level, shard, state, behind = replay(output, [household], on_choices)
    members = views.Members.of(state, household)
    tables = dict(state.tables)
    record = None
    if behind is not None:
        record = behind.of_household(set(members.tours), set(members.trips))
        if level in _level.MARKED:
            mine = tables["trips"][tables["trips"]["household_id"] == household]
            into = np.intersect1d(behind.marked(), mine.index.to_numpy(np.int64))
            tables["trips"] = _level.mark_stops(mine, into)
    home = None
    if "households" in state.tables and "home_zone_id" in state.tables["households"].columns:
        home = int(state.tables["households"].at[household, "home_zone_id"])
    return dict(
        format=FORMAT,
        household=household,
        persons=len(members.persons),
        home_zone=home,
        seed=int(plan["seed"]),
        level=level,
        shard=shard,
        choices=[asdict(c) for c in found],
        behind=record,
        replay_equals_run=against_output(Path(output), tables, household),
    )
