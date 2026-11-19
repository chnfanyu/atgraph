"""A one-pass level run (``atgraph.expect.level``) against the complete run of the same plan and the layer's run on it.

    level_referee.py COMPLETE_RUN REFERENCE LEVEL_RUN OUT.json [--onehot]

COMPLETE_RUN: ``atgraph.engine.run`` on the plan (every step simulated).  REFERENCE: ``atgraph.expect.run`` on it (the
level's tables from the complete run, shard by shard).  LEVEL_RUN: ``atgraph.expect.level`` on the same plan.

1. front: every shard's state after each phase through b has the complete run's tables (sha256 of every table file;
   tables the complete run's states lack are listed: a complete run made before the shadow-price tables were kept):
   keeping #26's probabilities and the level's work in the worker leave the simulated front as it is.  s1 also has
   the state after #29: every table but the trips must be the complete run's after #31 (#30 and #31 write the trips
   only; the trips are test 4's).
2. tables: every shard's and the region's tables of the level have the reference's cells, the values within 1e-9
   (the front pads #28 and #29 by itself: float rounding; the largest difference is reported).
3. matrices: #34's files, tables and zone mapping as the complete run's; every matrix equals the region's table
   divided by the sample rate at its cells and is zero elsewhere.
4. simulated tables: every final table has the complete run's rows; the columns it has are identical, and the ones
   it lacks are listed (what the steps behind the boundary add); the tables those steps do not touch are
   byte-identical (s1: the tours too).  s3 and stage4: the trips have the two columns that mark the stops the level
   integrates over, and no other new column.  ``destination_expected`` is set on as many trips as the reference's
   shards integrate (their own counts), each a trip into a stop (at s3 a leg's last stop); ``origin_expected`` is
   set on exactly the next trip of the same tour leg.
5. --onehot, the writer's orientation and format: the complete run's own draw as point masses through the layer and
   ``level.write_matrices`` gives the complete run's #34 files (within 1e-9).
Control (must fail): the region's tables with origins and destinations swapped must not match the reference's cells.

Exit status 0: all passed and the control was caught.
"""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from atgraph.engine import config as _cfg  # noqa: E402
from atgraph.engine.steps import write_trip_matrices as _m34  # noqa: E402
from atgraph.expect import base as B  # noqa: E402
from atgraph.expect import dp as DP  # noqa: E402
from atgraph.expect import front as F  # noqa: E402
from atgraph.expect import level as LV  # noqa: E402
from atgraph.expect import replay as RUN  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "public_example"))
import compare_outputs as CO  # noqa: E402


def close(a, b):
    """Two table sets: (same cells, largest relative difference, values that differ)."""
    if list(a) != list(b):
        return False, None, None
    worst, differing = 0.0, 0
    for k in b:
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


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    complete, ref, run, out = Path(argv[0]), Path(argv[1]), Path(argv[2]), Path(argv[3])
    record = json.loads((run / "LEVEL.json").read_text())
    level = record["level"]
    name = level
    plan = json.loads((run / "PLAN.json").read_text())
    shards = [s["name"] for s in plan["shards"]]
    R = dict(level=level, shards=len(shards), complete=str(complete), reference=str(ref), run=str(run))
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
    mine = {p.name: p for p in sorted((run / "output" / "matrices").glob("*.omx"))}
    theirs = {p.name: p for p in sorted((complete / "output").rglob("*.omx"))}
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
    for p in sorted((run / "output").glob("final_*.csv")):
        q = complete / "output" / p.name
        if hashlib.md5(p.read_bytes()).hexdigest() == hashlib.md5(q.read_bytes()).hexdigest():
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
    R["other_files"] = {n: (run / "output" / n).exists() for n in ("data_dict.csv", "data_dict.txt", "skim_usage.txt")}
    ok = ok and all(R["other_files"].values())
    # 5. the writer on the complete run's own draw
    if "--onehot" in argv:
        tabs = None
        with tempfile.TemporaryDirectory() as tmp:
            for s in shards:
                eb = B.EngineBase(complete, s)
                eb.replay_b()
                eb.replay_c()
                sh, _ = B.stage2(eb)
                oh = B.one_hot(sh, eb)
                d = Path(tmp) / "shards" / s
                d.mkdir(parents=True)
                RUN.save_tables(d / f"tables_{name}.npz", DP.expected_tables(oh, DP.PointLaw(oh), B.leaf_for(eb)))
                land_use = eb.saved("c").table("land_use")
                del eb, sh, oh
            RUN.merge(tmp, shards, level, len(land_use))
            tabs = RUN.load_tables(Path(tmp) / "region" / f"tables_{name}.npz")
            model = _m34.Model(_cfg.Configs(plan["configs"]))
            LV.write_matrices(model, land_use, tabs, rate, Path(tmp) / "omx")
            rep = CO.compare_matrices(complete / "output", Path(tmp) / "omx")
        R["onehot_through_writer"] = {
            k: dict(
                verdict=v["verdict"],
                not_equal=v.get("not_equal"),
                beyond_tolerance=v.get("beyond_tolerance"),
                max_abs=v.get("max_abs"),
            )
            for k, v in rep.items()
        }
        ok = ok and bool(rep) and all(v["verdict"] in ("IDENTICAL", "WITHIN_1e-9") for v in rep.values())
    R["verdict"] = "PASS" if ok else "FAIL"
    out.write_text(json.dumps(R, indent=1))
    print(json.dumps(R, indent=1))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
