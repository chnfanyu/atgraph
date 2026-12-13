"""A run with an expectation level on, in one pass (``run``).

The engine runs every shard to the level's boundary (``engine.run.region``): the state after #29 for stage1 (phase c
ended after ``trip_departure_choice``), the state after #27 for the other levels (stopped after phase b).  In the
worker that ran the shard, on its live state, the surfaces behind the boundary are evaluated (``front``) and the
level's expected tables computed.  Nothing behind the boundary is simulated and nothing is replayed.  Then, once for
the run:

* the shards' tables are summed and written as the run's trip matrices, in #34's files and tables
  (``write_matrices``): the expected value of what #34 would have summed, divided by the sample rate as #34 divides;
* the tables are written as far as simulated (#35's files from the state at the boundary.  After #27 the trips have
  their purposes and destinations and no departure, mode or parking zone; after #29 they have their departures too),
  with the data dictionary to that point and the skims looked up, the level's lookups included.

Levels: stage1 (#30 and #31 integrated at the timing the run drew), stage2 (#28-#31 integrated), stage3 (each leg's
last stop too), stage4 (the first stop of a leg with two stops too).  The stops a level integrates over are in the
trips table as #26 drew them; the matrices are the expectation over them given their drawn samples.  At stage3 and
stage4 the trips table has two more columns that mark them (``mark_stops``): ``destination_expected`` on the trip into
such a stop and ``origin_expected`` on the trip out of it.  A run of the same plan and seed with no level
(``engine.run.region.Run``) is the draw whose conditional expectation the matrices are.

The working directory holds the engine run's layout to the boundary (``engine.run.region``), and

    expect/shards/<shard>/tables_<level>.npz, SHARD.json   the shard's tables; its checks, counts and timing
    expect/shards/<shard>/stops_<level>.npy                stage3, stage4: the trips into the stops integrated over
    expect/region/tables_<level>.npz                       their sum over the shards
    LEVEL.json                                             the run's record

The model's outputs (the matrix files, ``final_*.csv``, the data dictionary and the skim usage) go to the run's output
directory.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from atgraph.engine import skims as _skims
from atgraph.engine.run.region import Run
from atgraph.engine.steps import output_tables as _ot
from atgraph.engine.steps import track_skim_usage as _tsu
from atgraph.engine.steps import trip_destination as _m26
from atgraph.engine.steps import write_trip_matrices as _m34

from . import base as B
from . import dp as DP
from . import front as F
from . import replay as RUN

FORMAT = "atgraph-expect-level-v1"
MARKED = ("stage3", "stage4")  # the levels that integrate over stops: their trips table marks them
INTO, OUT_OF = "destination_expected", "origin_expected"


def boundary(level):
    """Where the engine stops for a level: (the phase the level's work is added to, the step phase c ends after, or
    None when the run stops after phase b)."""
    if level not in F.LEVELS and level not in ("stage5", "stage6"):
        raise ValueError(f"unknown level {level!r}")
    return ("c", F.LEAF_STEP) if level == "stage1" else ("b", None)


class Level:
    """What a worker adds to a shard's last phase for a level (``region.Run``'s hook)."""

    def __init__(self, level, out):
        self.phase, self.last_step = boundary(level)
        self.level, self.out = level, str(out)

    def directory(self, shard):
        return Path(self.out) / "expect" / "shards" / shard

    def done(self, shard):
        return (self.directory(shard) / "SHARD.json").exists()

    def before(self, ctx):
        if self.level in ("stage3", "stage4"):  # #26 keeps its result, with its sample-stage probabilities (no effect
            ctx.results = {}  # on its choices)
            ctx.model(("trip_destination",), lambda: _m26.Model(ctx.configs_obj())).keep_probabilities = True

    def after(self, ctx, plan, shard, state, parents):
        t0 = time.time()
        d = self.directory(shard)
        d.mkdir(parents=True, exist_ok=True)
        stops = None
        if self.level == "stage1":
            base = F.LeafBase(plan, state, shard, cache=ctx.cache)
            sh = F.stage1(base)
            tabs, info = DP.expected_tables(sh, DP.PointLaw(sh), B.leaf_for(base)), {}
        else:
            keep = ("trip_destination",) if self.level != "stage2" else ()
            base = F.FrontBase(
                plan,
                state,
                shard,
                results={k: ctx.results[k] for k in keep},
                parents={k: parents[k] for k in keep},
                cache=ctx.cache,
            )
            ctx.results = None
            sh, law = F.stage2(base)
            tabs, info, stops = F.level_tables(base, sh, law, B.leaf_for(base), self.level)
        RUN.save_tables(d / f"tables_{self.level}.npz", tabs)
        if self.level in MARKED:
            np.save(d / f"stops_{self.level}.npy", stops)
            info["integrated_stops"] = int(len(stops))
        record = dict(
            shard=shard,
            level=self.level,
            trips=int(len(sh.tour)),
            cells=int(sum(len(v[2]) for v in tabs.values())),
            total=float(sum(float(np.asarray(v[2]).sum()) for v in tabs.values())),
            info=info,
            checks=base.checks,
            timing=base.timing,
            seconds=round(time.time() - t0, 1),
        )
        tmp = d / "SHARD.json.tmp"
        tmp.write_text(json.dumps(record, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
        tmp.replace(d / "SHARD.json")


def write_matrices(model, land_use, tables, rate, out_dir):
    """The expected tables as #34 writes its sums: every matrix file of ``write_trip_matrices.yaml`` with every table
    it names (zones x zones float64 in the land use's order; zeros where a table has no cell), the values divided by
    the sample rate, and #34's zone mapping.  ``tables``: {name: (o, d, v)}, zone positions."""
    import openmatrix as omx

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    try:
        labels = land_use[f"_original_{land_use.index.name}"]
    except KeyError:
        labels = land_use.index
    z = len(land_use)
    files, written = [], set()
    for matrix in model.matrices:
        if matrix.get("is_tap", False):
            continue
        path = out / str(matrix["file_name"])
        f = omx.open_file(str(path), "w")
        try:
            for table in matrix.get("tables") or []:
                data = np.zeros((z, z))
                if table["name"] in tables:
                    o, d, v = tables[table["name"]]
                    data[np.asarray(o, np.int64), np.asarray(d, np.int64)] = np.asarray(v, np.float64) / rate
                    written.add(table["name"])
                f[table["name"]] = data
            f.create_mapping(labels.name, labels.to_numpy())
        finally:
            f.close()
        files.append(path)
    missing = sorted(set(tables) - written)
    if missing:
        raise ValueError(f"the level's tables {missing[:5]} are in no matrix file of write_trip_matrices.yaml")
    return files


def mark_stops(trips, into):
    """``trips`` with the two columns that mark the stops a level integrates over: ``destination_expected`` on the
    trips ``into`` such stops (trip ids) and ``origin_expected`` on the trips out of them, each the next trip of the
    same tour leg.  The matrices spread such a stop over #26's sample of zones by the step's probabilities; the zone
    in the table is the one the run drew."""
    into = np.asarray(into, dtype=np.int64)
    if len(np.unique(into)) != len(into) or not trips.index.is_unique:
        raise ValueError("the trips into the integrated stops are not distinct trips")
    out_of = into + 1  # trip ids count up along a tour leg (canonical ids); checked below
    try:
        a, b = trips.loc[into], trips.loc[out_of]
    except KeyError:
        raise ValueError(
            "a stop the level integrates over has no trip into it or out of it in the trips table"
        ) from None
    if not (
        np.array_equal(a["tour_id"].to_numpy(), b["tour_id"].to_numpy())
        and np.array_equal(a["outbound"].to_numpy(bool), b["outbound"].to_numpy(bool))
        and np.array_equal(a["trip_num"].to_numpy(np.int64) + 1, b["trip_num"].to_numpy(np.int64))
    ):
        raise ValueError("the trip out of an integrated stop is not the next trip of its tour leg")
    marked = trips.copy()
    marked[INTO] = trips.index.isin(into)
    marked[OUT_OF] = trips.index.isin(out_of)
    return marked


def finish(run, level, log=print):
    """The run's outputs once every shard is at the boundary with its tables: (record, files)."""
    out = run.out
    phase, _ = boundary(level)
    shards = [s["name"] for s in run.shards]
    t0 = time.time()
    records = {s: json.loads((out / "expect" / "shards" / s / "SHARD.json").read_text()) for s in shards}
    zones = RUN.zone_count(out, shards[0])
    region = RUN.merge(out / "expect", shards, level, zones)
    tables = RUN.load_tables(out / "expect" / "region" / f"tables_{level}.npz")
    t1 = time.time()
    state = run.merged_state(phase)
    final = dict(state.tables)
    if level in MARKED:
        into = np.concatenate([np.load(out / "expect" / "shards" / s / f"stops_{level}.npy") for s in shards])
        final["trips"] = mark_stops(final["trips"], into)
    configs = run.ctx.configs_obj()
    model = _m34.Model(configs)
    rates = state.table("households")[model.hh_weight_col].unique() if model.hh_weight_col else np.ones(1)
    if len(rates) != 1:
        raise ValueError(f"the households have {len(rates)} weights: #34 divides each cell by its own mean")
    files = write_matrices(model, state.table("land_use"), tables, float(rates[0]), run.output)
    t2 = time.time()
    files += list(
        _ot.write_data_dictionary(
            configs.settings("write_data_dictionary.yaml", mandatory=False), final, state.history, run.output
        )
    )
    usage = [
        run.usage[p]
        for p in ["a0", "a0_step3"] + [p for p in run.usage if p not in ("a0", "a0_step3")]
        if p in run.usage
    ]
    omx_paths = sorted(_skims.CompactSkimStore(run.plan["skims"]).manifest["sources"])
    labels = configs.settings("network_los.yaml")["skim_time_periods"]["labels"]
    files.append(_tsu.run(usage, omx_paths, labels, run.output))
    files += list(
        _ot.write_tables(configs.settings("settings.yaml"), final, state.history, run.output, workers=run.workers)
    )
    record = dict(
        zones=zones,
        region=region,
        sample_rate=float(rates[0]),
        last_step=state.step,
        integrated_stops=int(final["trips"][INTO].sum()) if level in MARKED else 0,
        checkpoints=len(state.history),
        files=[str(f) for f in files],
        shard_seconds=round(sum(r["seconds"] for r in records.values()), 1),
        seconds=dict(merge_tables=round(t1 - t0, 1), matrices=round(t2 - t1, 1), tables=round(time.time() - t2, 1)),
    )
    return record, files


def run(plan, out, level, workers=1, cpus=(), shards=(), log=print, output=None):
    """A run of ``plan`` with ``level`` on: the engine to the level's boundary, the level's tables in the workers, then
    the run's outputs.  ``out``: the working directory (the engine run's layout, ``expect/`` and LEVEL.json);
    ``output``: where the model's outputs go (default ``out/output``).  Returns the level's record (LEVEL.json)."""
    out = Path(out)
    wall0 = time.time()
    hook = Level(level, out)
    engine_run = Run(
        plan,
        out,
        workers,
        list(cpus),
        list(shards),
        None,
        hook.phase,
        log=log,
        hooks={hook.phase: hook},
        last_step=hook.last_step,
        output=output,
    )
    engine = engine_run.run()
    record = dict(
        format=FORMAT,
        level=level,
        engine_status=engine.get("status"),
        engine_phases={p: v["wall_clock_seconds"] for p, v in engine["phases"].items()},
        engine_wall=round(time.time() - wall0, 1),
    )
    log("outputs: start")
    part, _ = finish(engine_run, level, log)
    log("outputs: done")
    record.update(part, wall_seconds=round(time.time() - wall0, 1), status="COMPLETED")
    (out / "LEVEL.json").write_text(json.dumps(record, indent=1))
    return record
