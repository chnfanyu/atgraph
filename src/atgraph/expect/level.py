"""A run with a level on, in one pass:

    python -m atgraph.expect.level PLAN OUT --level s3 [--workers N] [--cpus 8-31] [--shards a,b]

The engine runs every shard to the level's boundary (``engine.run.region``): the state after #29 for s1 (phase c
ended after ``trip_departure_choice``), the state after #27 for the others (stopped after phase b).  In the worker
that ran the shard, on its live state, the layer evaluates the surfaces behind the boundary (``front``) and computes
the level's expected tables.  Nothing behind the boundary is simulated and nothing is replayed.  Then, once for the
run:

* the shards' tables summed and written as the run's trip matrices, in #34's files and tables (``write_matrices``):
  the expected value of what #34 would have summed, divided by the sample rate as #34 divides;
* the tables as far as simulated (#35's files from the state at the boundary.  After #27 the trips have their
  purposes and destinations and no departure, mode or parking zone; after #29 they have their departures too), the
  data dictionary to that point and the skims looked up, the level's lookups included.

Levels: s1 (#30 and #31 integrated at the timing the run drew), s2 (#28-#31 integrated), s3 (each leg's last stop
too), stage4 (the first stop of a leg with two stops too).  The stops a level integrates over are in the trips table
as #26 drew them; the matrices are the expectation over them given their drawn samples.  At s3 and stage4 the trips
table has two more columns that mark them (``mark_stops``): ``destination_expected`` on the trip into such a stop and
``origin_expected`` on the trip out of it.  The same plan and seed with no level (``python -m atgraph.engine.run``)
is the draw whose conditional expectation the matrices are.

OUT: the engine run's layout to the boundary (``engine.run.region``), and
  expect/shards/<shard>/tables_<L>.npz, SHARD.json   the shard's tables of the level; its checks, counts and timing
  expect/shards/<shard>/stops_<L>.npy                s3, stage4: the trips into the stops the level integrates over
  expect/region/tables_<L>.npz                       their sum over the shards
  output/matrices/*.omx, output/final_*.csv, output/data_dict.*, output/skim_usage.txt
  LEVEL.json                                         the run's record
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from atgraph.engine import skims as _skims
from atgraph.engine.run.__main__ import cpu_list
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
    if level not in F.LEVELS:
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
        raise ValueError("a stop the level integrates over has no trip into it or out of it in the trips table")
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
    files = write_matrices(model, state.table("land_use"), tables, float(rates[0]), out / "output" / "matrices")
    t2 = time.time()
    files += list(
        _ot.write_data_dictionary(
            configs.settings("write_data_dictionary.yaml", mandatory=False), final, state.history, out / "output"
        )
    )
    usage = [
        run.usage[p]
        for p in ["a0", "a0_step3"] + [p for p in run.usage if p not in ("a0", "a0_step3")]
        if p in run.usage
    ]
    omx_paths = sorted(_skims.CompactSkimStore(run.plan["skims"]).manifest["sources"])
    labels = configs.settings("network_los.yaml")["skim_time_periods"]["labels"]
    files.append(_tsu.run(usage, omx_paths, labels, out / "output"))
    files += list(
        _ot.write_tables(configs.settings("settings.yaml"), final, state.history, out / "output", workers=run.workers)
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


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m atgraph.expect.level")
    ap.add_argument("plan")
    ap.add_argument("out")
    ap.add_argument("--level", required=True, choices=F.LEVELS)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--cpus", default="")
    ap.add_argument("--shards", default="")
    a = ap.parse_args(argv)
    plan = json.loads(Path(a.plan).read_text())
    out = Path(a.out)
    log = lambda m: print(m, flush=True)
    T0 = time.time()
    hook = Level(a.level, out)
    run = Run(
        plan,
        out,
        a.workers,
        cpu_list(a.cpus),
        [s for s in a.shards.split(",") if s],
        None,
        hook.phase,
        log=log,
        hooks={hook.phase: hook},
        last_step=hook.last_step,
    )
    engine = run.run()
    record = dict(
        format=FORMAT,
        level=a.level,
        engine_status=engine.get("status"),
        engine_phases={p: v["wall_seconds"] for p, v in engine["phases"].items()},
        engine_wall=round(time.time() - T0, 1),
    )
    part, _ = finish(run, a.level, log)
    record.update(part, wall_seconds=round(time.time() - T0, 1), status="COMPLETED")
    (out / "LEVEL.json").write_text(json.dumps(record, indent=1))
    print(json.dumps({k: record[k] for k in ("status", "level", "region", "wall_seconds")}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
