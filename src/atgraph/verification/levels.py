"""A run with a level on against the complete run of the same plan and the second computation on it (``check``).

The complete run simulates every step and keeps its states.  The second computation (``atgraph.expect.replay``)
computes the level's tables from those states, shard by shard.  The level run computes them in one pass.

1. Before the boundary: every shard's state after each phase through b has the complete run's tables (the SHA-256 of
   every table file).  Keeping #26's probabilities and doing the level's work in the worker leave the simulated part
   as it is.  stage1 also has the state after #29: every table but the trips must be the complete run's after #31
   (#30 and #31 write the trips only; the trips are test 4's).
2. Tables: every shard's and the region's tables of the level have the second computation's cells, the values within
   1e-9.  A run stopped at a boundary pads #28 and #29 by itself, so the values can differ in the last bits; the
   largest difference is reported.
3. Matrices: the matrix files, tables and zone mapping are the complete run's; every matrix equals the region's
   table divided by the sample rate at its cells and is zero elsewhere.
4. Simulated tables: every final table has the complete run's rows; the columns it has are identical, and the ones
   it lacks are listed (what the steps behind the boundary add); the tables those steps do not touch are
   byte-identical (stage1: the tours too).  stage3 and stage4: the trips have the two columns that mark the stops
   the level integrates over, and no other new column.  ``destination_expected`` is set on as many trips as the
   second computation's shards integrate (their own counts), each a trip into a stop (at stage3 a leg's last stop);
   ``origin_expected`` is set on exactly the next trip of the same tour leg.
Control (must fail): the region's tables with origins and destinations swapped must not match the second
computation's cells.

The report's verdict is PASS when every test passed and the control was caught.

``drawn`` is a test of the writer that needs no level: the complete run's own draw as point masses through the
expectation code (the second computation keeps those tables) and ``level.write_matrices`` must give the complete
run's matrix files, within 1e-9.  It fixes the orientation and the format of what the levels write.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from atgraph.engine import config as _cfg
from atgraph.engine.run import state as S
from atgraph.engine.steps import write_trip_matrices as _m34
from atgraph.expect import front as F
from atgraph.expect import level as LV
from atgraph.expect import replay as RUN

from . import compare as CO


def close(a, b):
    """Two table sets: (same cells, largest relative difference, values that differ).  The order of the tables in
    their files does not count: stage5 and stage6 sum their worlds' tables in another order than their passes do."""
    if sorted(a) != sorted(b):
        return False, None, None
    worst, differing = 0.0, 0
    for k in sorted(b):
        if not (
            np.array_equal(np.asarray(a[k][0], np.int64), np.asarray(b[k][0], np.int64))
            and np.array_equal(np.asarray(a[k][1], np.int64), np.asarray(b[k][1], np.int64))
        ):
            return False, None, None
        x, y = np.asarray(a[k][2], np.float64), np.asarray(b[k][2], np.float64)
        den = np.maximum(np.abs(x), np.abs(y))
        worst = max(worst, float((np.abs(x - y) / np.where(den > 0, den, 1.0)).max(initial=0.0)))
        differing += int((x != y).sum())
    return True, worst, differing


def marks(trips, level, reference_shards, record):
    """The two marking columns of a level run's trips against the reference's own counts and the table's structure."""
    t = trips.sort_values("trip_id").reset_index(drop=True)
    into, out_of = t[LV.INTO].to_numpy(bool), t[LV.OUT_OF].to_numpy(bool)
    want = sum(r["checks"]["stage3_stops_with_candidates"] for r in reference_shards)
    if level == "stage4":
        want += sum(r["checks"]["stage4_legs_integrated"] for r in reference_shards)
    num, cnt = t["trip_num"].to_numpy(np.int64), t["trip_count"].to_numpy(np.int64)
    stop = bool((num[into] < cnt[into]).all())
    last = int((num[into] == cnt[into] - 1).sum())
    after = np.zeros(len(t), dtype=bool)  # the next trip of the same tour leg
    after[1:] = (
        into[:-1]
        & (t["tour_id"].to_numpy()[1:] == t["tour_id"].to_numpy()[:-1])
        & (t["outbound"].to_numpy(bool)[1:] == t["outbound"].to_numpy(bool)[:-1])
        & (num[1:] == num[:-1] + 1)
    )
    R = dict(
        into=int(into.sum()),
        reference_count=int(want),
        record_count=int(record.get("integrated_stops", -1)),
        every_one_into_a_stop=stop,
        into_a_last_stop=last,
        out_of=int(out_of.sum()),
        out_of_is_the_next_trip=bool(np.array_equal(after, out_of)),
    )
    R["ok"] = bool(
        R["into"] == want == R["record_count"]
        and stop
        and R["out_of_is_the_next_trip"]
        and R["out_of"] == R["into"]
        and (level != "stage3" or last == R["into"])
    )
    return R


def check(complete, replay, run, complete_output=None, run_output=None):
    """The report of the level run in the working directory ``run`` against the complete run in ``complete`` and the
    second computation in ``replay``.  ``complete_output`` and ``run_output``: the two runs' output directories
    (default: ``output`` in each working directory)."""
    complete, ref, run = Path(complete), Path(replay), Path(run)
    complete_output = Path(complete_output) if complete_output else complete / "output"
    run_output = Path(run_output) if run_output else run / "output"
    record = json.loads((run / "LEVEL.json").read_text())
    level = record["level"]
    name = level
    plan = json.loads((run / "PLAN.json").read_text())
    shards = [s["name"] for s in plan["shards"]]
    R = dict(level=level, shards=len(shards))
    ok = True
    # 1. the front's states
    bad, extra = [], set()
    phases = [p.name for p in sorted((run / "shards" / shards[0]).iterdir())]
    cut = F.LEAF_PHASE if level == "stage1" else None
    for s in shards:
        for ph in phases:
            a = json.loads((run / "shards" / s / ph / "state.json").read_text())
            b = json.loads((complete / "shards" / s / ("c" if ph == cut else ph) / "state.json").read_text())
            extra |= set(a["table_order"]) - set(b["table_order"])
            order = [t for t in a["table_order"] if t in b["files"]] == b["table_order"]
            if ph == cut:
                if (
                    a["step"] != F.LEAF_STEP
                    or not order
                    or any(a["files"][t]["sha256"] != b["files"][t]["sha256"] for t in b["table_order"] if t != "trips")
                ):
                    bad.append([s, ph])
                continue
            if not order or any(a["files"][t]["sha256"] != b["files"][t]["sha256"] for t in b["table_order"]):
                bad.append([s, ph])
    R["front_states"] = dict(
        phases=phases,
        compared=len(shards) * len(phases),
        differing=bad[:10],
        tables_the_complete_run_lacks=sorted(extra),
    )
    ok = ok and not bad and "b" in phases and "c" not in phases and (cut in phases) == (level == "stage1")
    # 2. the level's tables
    worst, cells, differing = 0.0, True, 0
    for s in shards:
        same, w, d = close(
            RUN.load_tables(run / "expect" / "shards" / s / f"tables_{name}.npz"),
            RUN.load_tables(ref / "shards" / s / f"tables_{name}.npz"),
        )
        cells = cells and same
        if same:
            worst, differing = max(worst, w), differing + d
    region = RUN.load_tables(run / "expect" / "region" / f"tables_{name}.npz")
    reference = RUN.load_tables(ref / "region" / f"tables_{name}.npz")
    same, w, d = close(region, reference)
    R["tables"] = dict(
        shards_same_cells=bool(cells),
        shards_max_rel=worst,
        shards_values_differing=differing,
        region_same_cells=bool(same),
        region_max_rel=w,
        region_values_differing=d,
        region_cells=int(sum(len(v[2]) for v in region.values())),
        region_total=float(sum(float(v[2].sum()) for v in region.values())),
    )
    ok = ok and cells and same and worst <= 1e-9 and w <= 1e-9
    swapped = {k: (v[1], v[0], v[2]) for k, v in region.items()}
    R["control_swapped"] = dict(caught=not close(swapped, reference)[0])
    ok = ok and R["control_swapped"]["caught"]
    # 3. the matrices
    import openmatrix as omx

    rate = record["sample_rate"]
    mine = {p.name: p for p in sorted(run_output.glob("*.omx"))}
    theirs = {p.name: p for p in sorted(complete_output.glob("*.omx"))}
    m = dict(files=sorted(mine), files_equal=sorted(mine) == sorted(theirs), tables=0, cells_wrong=0, format_wrong=[])
    seen = set()
    for fname in sorted(set(mine) & set(theirs)):
        with omx.open_file(str(mine[fname])) as x, omx.open_file(str(theirs[fname])) as y:
            if (
                sorted(x.list_matrices()) != sorted(y.list_matrices())
                or x.list_mappings() != y.list_mappings()
                or any(x.mapping(k) != y.mapping(k) for k in x.list_mappings())
            ):
                m["format_wrong"].append(fname)
            for t in x.list_matrices():
                data = np.asarray(x[t])
                want = np.zeros_like(data)
                if t in region:
                    want[region[t][0], region[t][1]] = region[t][2] / rate
                    seen.add(t)
                m["tables"] += 1
                m["cells_wrong"] += int((data != want).sum())
                if data.shape != np.asarray(y[t]).shape or data.dtype != np.asarray(y[t]).dtype:
                    m["format_wrong"].append(f"{fname}:{t}")
    m["region_tables_written"] = len(seen) == len(region)
    R["matrices"] = m
    ok = ok and m["files_equal"] and not m["format_wrong"] and m["cells_wrong"] == 0 and m["region_tables_written"]
    # 4. the simulated tables
    T = {}
    for p in sorted(run_output.glob("final_*.csv")):
        q = complete_output / p.name
        if CO.md5(p) == CO.md5(q):
            T[p.name] = dict(byte_identical=True)
            continue
        a, b = pd.read_csv(p, low_memory=False), pd.read_csv(q, low_memory=False)
        skip = CO.SKIPPED_COLUMNS.get(p.name, [])
        common = [c for c in a.columns if c in b.columns and c not in skip]
        rep = CO.compare_frames(a[common], b[common]) if len(a) == len(b) else dict(verdict="ROWS_DIFFER")
        T[p.name] = dict(
            byte_identical=False,
            rows=[len(a), len(b)],
            common_columns=len(common),
            common_verdict=rep["verdict"],
            lacking=[c for c in b.columns if c not in a.columns],
            extra=[c for c in a.columns if c not in b.columns],
        )
        if p.name == "final_trips.csv" and level in LV.MARKED and set(T[p.name]["extra"]) == {LV.INTO, LV.OUT_OF}:
            T[p.name]["marks"] = marks(
                a, level, [json.loads((ref / "shards" / s / "SHARD.json").read_text()) for s in shards], record
            )
    R["simulated_tables"] = T
    touched = {"final_tours.csv", "final_trips.csv"}  # the checkpoints table ends at the boundary: listed only
    new = {"final_trips.csv": [LV.INTO, LV.OUT_OF]} if level in LV.MARKED else {}
    ok = (
        ok
        and bool(T)
        and all(
            v.get("byte_identical")
            or n == "final_checkpoints.csv"
            or (
                n in touched
                and v["common_verdict"] == "IDENTICAL"
                and v["extra"] == new.get(n, [])
                and v.get("marks", {}).get("ok", n not in new)
            )
            for n, v in T.items()
        )
    )
    if level == "stage1":
        ok = ok and T.get("final_tours.csv", {}).get("byte_identical") is True
    R["other_files"] = {n: (run_output / n).exists() for n in ("data_dict.csv", "data_dict.txt", "skim_usage.txt")}
    ok = ok and all(R["other_files"].values())
    R["verdict"] = "PASS" if ok else "FAIL"
    return R


def drawn(complete, replay, complete_output=None):
    """The writer's orientation and format: the complete run's own draw as point masses through the expectation code
    (the tables the second computation keeps) and ``level.write_matrices`` must give the complete run's matrix files.
    Returns {matrix file: its comparison} and whether every one is equal within 1e-9."""
    complete, ref = Path(complete), Path(replay)
    complete_output = Path(complete_output) if complete_output else complete / "output"
    plan = json.loads((complete / "PLAN.json").read_text())
    first = S.EngineState.load(complete / "shards" / plan["shards"][0]["name"] / "a0")
    model = _m34.Model(_cfg.Configs(plan["configs"]))
    rates = first.table("households")[model.hh_weight_col].unique() if model.hh_weight_col else np.ones(1)
    if len(rates) != 1:
        raise ValueError(f"the households have {len(rates)} weights")
    tables = RUN.load_tables(ref / "region" / f"tables_{RUN.ONE_HOT}.npz")
    with tempfile.TemporaryDirectory() as tmp:
        LV.write_matrices(model, first.table("land_use"), tables, float(rates[0]), Path(tmp) / "omx")
        rep = CO.compare_matrices(complete_output, Path(tmp) / "omx")
    files = {
        k: dict(
            verdict=v["verdict"],
            not_equal=v.get("not_equal"),
            beyond_tolerance=v.get("beyond_tolerance"),
            max_abs=v.get("max_abs"),
        )
        for k, v in rep.items()
    }
    return dict(files=files, ok=bool(rep) and all(v["verdict"] in CO.SAME for v in rep.values()))
