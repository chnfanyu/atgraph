"""The levels' tables computed on a complete run, shard by shard (``run``).

This is the second way to the tables ``level`` computes in one pass, and the one that can check itself: on a complete
run every step behind a boundary did draw, so every surface is compared with the step that drew from it.

For every shard of the complete run (its plan's order), in a worker process: the base (``base.EngineBase``: phases b
and c replayed on the run's states, each equal to the run's state), the tables' definition read off the engine's #34,
the one-hot check (every trip's drawn mode, parking zone and departure as point masses must give the engine's #34 sums
of the shard, every cell within 1e-12 relative; those tables are kept as ``tables_drawn.npz``), and the expected
tables of each level asked for:

    stage1   #30 and #31 integrated at the departures the run drew
    stage2   #28-#31 integrated around the run's stops
    stage3   each leg's last stop integrated too
    stage4   the first stop of every leg with two stops too (a leg whose trip 2 would fail at another first stop,
             with an empty sample or a row of zeros, stays at stage 3: ``base.stage4_inputs``)

Every surface is checked against the step that drew from it (``base``'s checks, stage 3's and stage 4's checks at the
drawn stops).  On every K-th shard (``degenerate_every``; 0: none) the degenerate checks run too: stage 3 with point
masses is stage 2, and stage 4 with first stops as point masses is stage 3, bit for bit.  A shard whose check fails is
recorded as failed and left out of the region's tables; the run's verdict is then FAIL.  A shard whose SHARD.json
exists with the levels asked for is not run again, so a restarted run resumes.

Output directory:

    RUN.json                            the run: levels, per-shard summaries, timing, verdict
    shards/<shard>/SHARD.json           checks, counts, timings
    shards/<shard>/tables_<level>.npz   the shard's tables ({table}__o, __d, __v: zone positions in the land use, the
                                        order of the run's matrices)
    region/tables_<level>.npz           their sums over the shards, in the plan's order (before #34's division by the
                                        sample rate)
"""

from __future__ import annotations

import json
import os
import time
import traceback
from pathlib import Path

import numpy as np

from ..engine.run.workers import Workers
from . import base as B
from . import cells as C
from . import dp as DP
from . import laststop as L
from . import twostop as TS

LEVELS = ("stage1", "stage2", "stage3", "stage4")
ONE_HOT = "drawn"  # the run's own draw as point masses: the tables the simulation's matrices must equal
FORMAT = "atgraph-expect-run-v1"


def save_tables(path, tabs):
    tmp = Path(str(path) + ".tmp.npz")
    np.savez(tmp, **{f"{k}__{x}": np.asarray(v[i]) for k, v in tabs.items() for i, x in enumerate("odv")})
    tmp.replace(path)


def load_tables(path):
    z = np.load(path)
    names = list(dict.fromkeys(k.rsplit("__", 1)[0] for k in z.files))
    return {n: (z[f"{n}__o"], z[f"{n}__d"], z[f"{n}__v"]) for n in names}


def same_tabs(a, b):
    if list(a) != list(b):
        return False
    bits = lambda v: np.asarray(v).view(np.int64) if np.asarray(v).dtype == np.float64 else np.asarray(v)
    return all(
        np.array_equal(np.asarray(a[k][0], np.int64), np.asarray(b[k][0], np.int64))
        and np.array_equal(np.asarray(a[k][1], np.int64), np.asarray(b[k][1], np.int64))
        and np.array_equal(bits(a[k][2]), bits(b[k][2]))
        for k in b
    )


def verdict(R):
    """Every check of a shard: (ok, the failing ones)."""
    c = R.get("checks", {})
    need = {
        "replay_b_equals_run": c.get("replay_b_equals_run") is True,
        "replay_c_equals_run": c.get("replay_c_equals_run") is True,
        "p28_chosen_are_run_durations": c.get("p28_chosen_are_run_durations") is True,
        "p30_vs_step_bit_identical": c.get("p30_vs_step_bit_identical") is True,
        "p31_parked_differ": c.get("p31_parked_differ") == 0,
        "law29_legs_differ": c.get("law29_legs_differ") == 0,
        "one_hot": bool(R.get("one_hot", {}).get("ok")),
    }
    s3 = R.get("stage3_checks")
    if s3 is not None:
        need["stage3_p30_drawn"] = s3.get("p30_drawn_vs_shard_max_abs") == 0.0
        need["stage3_p31_drawn"] = s3.get("p31_drawn_compared") == s3.get("p31_drawn_bit_identical")
        need["stage3_u0_drawn"] = s3.get("u0_drawn_rows_bit_identical", True) is True
    s4 = R.get("stage4_checks")
    if s4 is not None:
        need["stage4_drawn_samples"] = s4.get("drawn_sample_vs_stage3_bit_identical") == s4.get("legs")
        need["stage4_counterfactual_failed_integrated"] = c.get("stage4_counterfactual_failed_integrated") == 0
        need["stage4_counterfactual_sums"] = (c.get("stage4_counterfactual_max_dsum") or 0.0) <= 1e-9
        need["stage4_first_sums"] = (c.get("stage4_first_max_dsum") or 0.0) <= 1e-9
        need["stage4_failure_path_legs"] = (
            c.get("stage4_counterfactual_empty", 0) + c.get("stage4_counterfactual_zero_rows", 0) > 0
        ) == (c.get("stage4_legs_failure_path", 0) > 0)
        need["stage4_legs_integrated"] = s4.get("legs") == c.get("stage4_legs_integrated")
    for k in ("degenerate_stage3_vs_stage2", "degenerate_stage4_vs_stage3"):
        if k in R:
            need[k] = R[k] is True
    failing = [k for k, v in need.items() if not v]
    return not failing, failing


def shard_task(args):
    run, shard, out, levels, degenerate = args
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    done = out / "SHARD.json"
    if done.exists():
        R = json.loads(done.read_text())
        if set(levels) <= set(R.get("levels", [])) and (out / f"tables_{ONE_HOT}.npz").exists():
            R["resumed"] = True
            return R
    R = dict(shard=shard, levels=list(levels), degenerate=bool(degenerate), seconds={}, counts={})
    T0 = time.time()

    def lap(name, t):
        R["seconds"][name] = round(time.time() - t, 2)

    try:
        t = time.time()
        b = B.EngineBase(run, shard)
        b.replay_b()
        b.replay_c()
        lap("replays", t)
        t = time.time()
        leaf = B.leaf_for(b)
        sh, law = B.stage2(b)
        lap("stage2_inputs", t)
        t = time.time()
        oh = B.one_hot(sh, b)
        model34, agg = B.shard_matrices(b)
        drawn = DP.expected_tables(oh, DP.PointLaw(oh), leaf)
        R["one_hot"] = B.onehot_vs_34(drawn, model34, agg, sh.zones)
        save_tables(out / f"tables_{ONE_HOT}.npz", drawn)
        lap("one_hot", t)
        del oh, agg, drawn
        if "stage1" in levels:
            t = time.time()
            save_tables(out / "tables_stage1.npz", DP.expected_tables(sh, DP.law_for(sh, law, "stage1"), leaf))
            lap("stage1", t)
        t2 = None
        if "stage2" in levels or degenerate:
            t = time.time()
            t2 = DP.expected_tables(sh, DP.law_for(sh, law, "stage2"), leaf)
            lap("stage2", t)
            if "stage2" in levels:
                save_tables(out / "tables_stage2.npz", t2)
        if "stage3" in levels or "stage4" in levels:
            t = time.time()
            samples = b.p26_samples()
            cand, p30c, p31c, zones = B.stage3_inputs(b, sh, samples)
            s3 = L.load_from(sh, cand, p30c, p31c, zones, sh.p28, B.engine_rows(b), B.coef_28(b), b.plan["skims"])
            del p30c, p31c
            R["stage3_checks"] = s3.checks
            lap("stage3_inputs", t)
            if degenerate:
                t = time.time()
                R["degenerate_stage3_vs_stage2"] = bool(same_tabs(L.expected_tables(L.point_mass(s3), law, leaf), t2))
                lap("stage3_degenerate", t)
            t3 = None
            if "stage3" in levels or degenerate:
                t = time.time()
                rows = L.expansion(s3, law)
                R["counts"]["stage3_rows"] = int(len(rows[0]))
                t3 = C.tables(s3.sh, leaf, rows)
                del rows
                lap("stage3", t)
                if "stage3" in levels:
                    save_tables(out / "tables_stage3.npz", t3)
            if "stage4" in levels:
                t = time.time()
                stops, cf, p30, p31, zones2 = B.stage4_inputs(b, s3, samples)
                s4 = TS.load_from(s3, stops, cf, p30, p31, zones2, B.engine_rows(b))
                del p30, p31, cf
                R["stage4_checks"] = s4.checks
                lap("stage4_inputs", t)
                if degenerate:
                    t = time.time()
                    R["degenerate_stage4_vs_stage3"] = bool(
                        same_tabs(TS.expected_tables(TS.first_point_mass(s4), law, leaf), t3)
                    )
                    lap("stage4_degenerate", t)
                t = time.time()
                rows = TS.expansion(s4, law)
                R["counts"]["stage4_rows"] = int(len(rows[0]))
                lap("stage4_expansion", t)
                t = time.time()
                t4 = C.tables(s4.sh, leaf, rows)
                del rows
                R["counts"]["stage4_cells"] = int(sum(len(v[2]) for v in t4.values()))
                save_tables(out / "tables_stage4.npz", t4)
                lap("stage4_tables", t)
        R["checks"] = b.checks
        R["timing"] = b.timing
        R["ok"], R["failing"] = verdict(R)
    except Exception as e:  # recorded: the shard fails, the run goes on
        R["ok"] = False
        R["error"] = f"{type(e).__name__}: {e}"
        R["traceback"] = traceback.format_exc()[-4000:]
    R["seconds"]["total"] = round(time.time() - T0, 1)
    with open(f"/proc/{os.getpid()}/status") as f:
        R["peak_kb"] = {k: int(v.split()[0]) for k, v in (ln.split(":", 1) for ln in f) if k in ("VmHWM", "RssAnon")}
    tmp = done.with_name("SHARD.json.tmp")
    tmp.write_text(json.dumps(R, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    tmp.replace(done)
    return R


def zone_count(run, shard):
    """The run's zones: the rows of the land use (a shard's state after #3; every shard has the same)."""
    import pyarrow.parquet as pq

    return int(pq.ParquetFile(Path(run) / "shards" / shard / "a0" / "land_use.parquet").metadata.num_rows)


def merge(out, shards, level, zones):
    """Each table's cells summed over the shards in order (``np.add.at`` into the zones x zones table); a cell any
    shard has is kept, even at zero.  ``zones``: the number of zones."""
    name = level
    files = [np.load(Path(out) / "shards" / s / f"tables_{name}.npz") for s in shards]
    names = list(dict.fromkeys(k.rsplit("__", 1)[0] for f in files for k in f.files))
    result = {}
    z = int(zones)
    dense = np.zeros(z * z)
    seen = np.zeros(z * z, dtype=bool)
    for tname in names:
        dense[:] = 0.0
        seen[:] = False
        for f in files:
            if f"{tname}__o" not in f.files:
                continue
            key = f[f"{tname}__o"].astype(np.int64) * z + f[f"{tname}__d"].astype(np.int64)
            np.add.at(dense, key, f[f"{tname}__v"])
            seen[key] = True
        nz = np.flatnonzero(seen)
        result[tname] = (nz // z, nz % z, dense[nz].copy())
    (Path(out) / "region").mkdir(parents=True, exist_ok=True)
    save_tables(Path(out) / "region" / f"tables_{name}.npz", result)
    return dict(
        tables=len(result),
        cells=int(sum(len(v[2]) for v in result.values())),
        total=float(sum(float(v[2].sum()) for v in result.values())),
    )


def run(engine_run, out, levels=LEVELS, workers=1, shards=(), degenerate_every=20, log=print):
    """The levels' tables of every shard of the complete run at ``engine_run``, into ``out``; returns the record
    (RUN.json there).  ``degenerate_every``: the degenerate checks on every K-th shard (0: none)."""
    run_dir, out = Path(engine_run), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    plan = json.loads((run_dir / "PLAN.json").read_text())
    names = [s["name"] for s in plan["shards"]]
    if shards:
        want = set(shards)
        names = [s for s in names if s in want]
    levels = list(levels)
    bad = [x for x in levels if x not in LEVELS]
    if bad:
        raise ValueError(f"unknown levels {bad}")
    every = int(degenerate_every)
    tasks = [
        (str(run_dir), s, str(out / "shards" / s), levels, bool(every and i % every == 0)) for i, s in enumerate(names)
    ]
    record = dict(
        format=FORMAT,
        levels=levels,
        degenerate_every=every,
        shards=len(names),
        workers=workers,
        started=time.strftime("%Y-%m-%dT%H:%M:%S"),
        results={},
    )
    wall0 = time.time()
    done = 0
    with Workers(workers, fresh=True) as pool:  # a process for every shard: its memory is given back at its end
        for R in pool.each(shard_task, tasks):
            done += 1
            record["results"][R["shard"]] = dict(
                ok=R.get("ok"),
                failing=R.get("failing"),
                error=R.get("error"),
                seconds=R["seconds"].get("total"),
                resumed=R.get("resumed", False),
            )
            log(
                f"replay: {done}/{len(tasks)} {R['shard']} ok={R.get('ok')} {R['seconds'].get('total')} s "
                f"{R.get('error') or R.get('failing') or ''}"
            )
            if done % 10 == 0 or done == len(tasks):
                record["wall_seconds"] = round(time.time() - wall0, 1)
                (out / "RUN.json").write_text(json.dumps(record, indent=1))
    record["wall_seconds"] = round(time.time() - wall0, 1)
    good = [s for s in names if record["results"][s]["ok"]]
    record["failed"] = [s for s in names if not record["results"][s]["ok"]]
    t = time.time()
    zones = zone_count(run_dir, names[0])
    record["zones"] = zones
    record["region"] = {lv: merge(out, good, lv, zones) for lv in [*levels, ONE_HOT]}
    record["merge_seconds"] = round(time.time() - t, 1)
    record["verdict"] = "PASS" if not record["failed"] else "FAIL"
    record["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    (out / "RUN.json").write_text(json.dumps(record, indent=1))
    return record
