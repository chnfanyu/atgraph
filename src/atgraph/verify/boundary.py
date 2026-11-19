"""The front's tables (a run that stops at a level's boundary, ``atgraph.expect.front``) against a complete run's.

    front_referee.py ENGINE_RUN SHARD REFERENCE OUT.json [--levels s1,s2,s3,stage4] [--skip product,invariance]

ENGINE_RUN: a complete engine run (its saved states serve both sides).  REFERENCE: the expectation layer's run on it
(``atgraph.expect.run``), whose shard tables are the complete run's tables.

1. complete: the layer as it runs on a complete run (the replays, stage 2 and the levels asked for): its tables must
   be the reference's bit for bit (the code under test is the reference's code).
2. same arithmetic: the front on the run's state after #27, with nothing behind the boundary, given the region's #28
   order and the complete run's #29 widths: every table bit for bit the complete run's.  So the tables read no value
   drawn behind the boundary.
3. product: the front alone (the shard's own #28 order and width, each #29 leg padded to its own count): the same
   cells, values within 1e-9 of the complete run's (float rounding of the paddings; the largest is reported).
4. invariance: the product front with other placeholders (leg durations 3, every departure 20): its tables bit for
   bit the product front's.
Control (must fail): the #30 probabilities of one trip that cannot move doubled in the front's shard: the comparison
with the complete run's stage-2 tables must differ beyond 1e-9.

s1 (the leaf, whose boundary is after #29; default levels: the other three) has its own tests, on the state after
#29 that the replay of phase c passes through:
L1. the leaf's tables from the complete run (its drawn timing as a point mass, ``dp.PointLaw``) against the
    reference's, bit for bit, when the reference has them;
L2. the front on the state after #29 (``front.LeafBase``, ``front.stage1``): its #30 rows equal the step's own
    evaluation and its parking options the complete run's, and its tables the complete run's, all bit for bit;
L3. the same front with another placeholder for the mode-choice logsum (7.5): its tables bit for bit;
and a control: the #30 probabilities of one trip doubled must be caught.

Exit status 0: every test asked for passed and every control was caught.
"""

from __future__ import annotations

import dataclasses
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from atgraph.expect import base as B  # noqa: E402
from atgraph.expect import cells as C  # noqa: E402
from atgraph.expect import dp as DP  # noqa: E402
from atgraph.expect import front as F  # noqa: E402
from atgraph.expect import inputs as I  # noqa: E402
from atgraph.expect import laststop as L  # noqa: E402
from atgraph.expect import replay as RUN  # noqa: E402
from atgraph.expect import twostop as TS  # noqa: E402


def levels_tables(b, sh, law, leaf, levels):
    """{level: tables} of a base (complete or front) from its stage-2 shard: the layer's own sequence."""
    out = {}
    if "stage2" in levels:
        out["stage2"] = DP.expected_tables(sh, DP.law_for(sh, law, "stage2"), leaf)
    if "stage3" in levels or "stage4" in levels:
        samples = b.p26_samples()
        cand, p30c, p31c, zones = B.stage3_inputs(b, sh, samples)
        s3 = L.load_from(sh, cand, p30c, p31c, zones, sh.p28, B.engine_rows(b), B.coef_28(b), b.plan["skims"])
        del p30c, p31c
        if "stage3" in levels:
            out["stage3"] = C.tables(s3.sh, leaf, L.expansion(s3, law))
        if "stage4" in levels:
            stops, cf, p30, p31, zones2 = B.stage4_inputs(b, s3, samples)
            s4 = TS.load_from(s3, stops, cf, p30, p31, zones2, B.engine_rows(b))
            del p30, p31, cf
            out["stage4"] = C.tables(s4.sh, leaf, TS.expansion(s4, law))
    return out


def compare(a, b):
    """Two table sets: bit-identical; else the same cells and the largest relative difference."""
    if RUN.same_tabs(a, b):
        return dict(bit_identical=True, same_cells=True, max_rel=0.0, tables=len(b))
    names = list(a) == list(b)
    cells = names and all(
        np.array_equal(np.asarray(a[k][0], np.int64), np.asarray(b[k][0], np.int64))
        and np.array_equal(np.asarray(a[k][1], np.int64), np.asarray(b[k][1], np.int64))
        for k in b
    )
    worst, differing = None, 0
    if cells:
        worst = 0.0
        for k in b:
            x, y = np.asarray(a[k][2], np.float64), np.asarray(b[k][2], np.float64)
            den = np.maximum(np.abs(x), np.abs(y))
            rel = np.abs(x - y) / np.where(den > 0, den, 1.0)
            worst = max(worst, float(rel.max(initial=0.0)))
            differing += int((x != y).sum())
    return dict(
        bit_identical=False,
        same_cells=bool(cells),
        max_rel=worst,
        values_differing=differing,
        tables=len(b),
        names_equal=bool(names),
    )


def bits(a, b):
    """Two float arrays, bit for bit."""
    a, b = np.ascontiguousarray(a, np.float64), np.ascontiguousarray(b, np.float64)
    return bool(a.shape == b.shape and np.array_equal(a.view(np.int64), b.view(np.int64)))


def leaf_tests(eb, sh2, law2, leaf, ref, shard):
    """The leaf's tests L1-L3 and its control on the complete base ``eb`` (replayed): (record, ok)."""
    T, ok = {}, True
    complete = DP.expected_tables(sh2, DP.law_for(sh2, law2, "stage1"), leaf)
    ref_file = ref / "shards" / shard / "tables_stage1.npz"
    if ref_file.exists():
        T["complete_vs_reference"] = compare(complete, RUN.load_tables(ref_file))
        ok = ok and T["complete_vs_reference"]["bit_identical"]
    else:
        T["complete_vs_reference"] = "the reference has no tables of this level"
    state = eb.parents["trip_mode_choice"]  # the state after #29
    lb = F.LeafBase(eb.plan, state, shard)
    sh1 = F.stage1(lb)
    n = len(sh2.tour)
    k = I.period_index(sh2.depart)
    T["shard"] = dict(
        depart=bool(np.array_equal(sh1.depart, sh2.depart)),
        durations=bool(sh1.durations[list(sh2.durations.columns)].equals(sh2.durations)),
        P30_own=bits(sh1.P30[np.arange(n), k], sh2.P30[np.arange(n), k]),
        P30_cells=int(np.isfinite(sh1.P30[:, :, 0]).sum()),
        parking=bool(
            np.array_equal(sh1.park_ptr, sh2.park_ptr)
            and np.array_equal(sh1.park_zone, sh2.park_zone)
            and bits(sh1.park_p, sh2.park_p)
        ),
        leaf=bool(B.leaf_for(lb) == leaf),
    )
    ok = ok and all(v is True for kk, v in T["shard"].items() if kk != "P30_cells") and T["shard"]["P30_cells"] == n
    front = DP.expected_tables(sh1, DP.PointLaw(sh1), leaf)
    T["front_vs_complete"] = compare(front, complete)
    ok = ok and T["front_vs_complete"]["bit_identical"]
    other = F.stage1(F.LeafBase(eb.plan, state, shard, logsum=7.5))
    T["placeholder_vs_front"] = compare(DP.expected_tables(other, DP.PointLaw(other), leaf), front)
    ok = ok and T["placeholder_vs_front"]["bit_identical"]
    cols = [c for c, m in enumerate(sh1.alternatives) if m in leaf.MATRIX_MODES]
    own = sh1.P30[np.arange(n), k]
    i = int(np.argmax(own[:, cols].sum(axis=1)))  # a trip that is in the tables
    P = sh1.P30.copy()
    P[i, k[i]] *= 2.0
    c = compare(DP.expected_tables(dataclasses.replace(sh1, P30=P), DP.PointLaw(sh1), leaf), complete)
    T["control_planted_p30"] = dict(
        c, caught=bool(not c["bit_identical"] and (not c["same_cells"] or c["max_rel"] > 1e-9))
    )
    ok = ok and T["control_planted_p30"]["caught"]
    return T, ok


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    run, shard, ref, out = Path(argv[0]), argv[1], Path(argv[2]), Path(argv[3])
    levels = argv[argv.index("--levels") + 1].split(",") if "--levels" in argv else ["stage2", "stage3", "stage4"]
    skip = argv[argv.index("--skip") + 1].split(",") if "--skip" in argv else []
    R = dict(run=str(run), shard=shard, reference=str(ref), levels=levels, seconds={}, tests={})
    ok = True

    def lap(name, t):
        R["seconds"][name] = round(time.time() - t, 1)
        out.write_text(json.dumps(R, indent=1))

    # 1. the complete run
    t = time.time()
    eb = B.EngineBase(run, shard)
    eb.replay_b()
    eb.replay_c()
    sh2, law2 = B.stage2(eb)
    leaf = B.leaf_for(eb)
    if "stage1" in levels:
        lap("base", t)
        t = time.time()
        R["tests"]["leaf"], good = leaf_tests(eb, sh2, law2, leaf, ref, shard)
        ok = ok and good
        lap("leaf", t)
        levels = [lv for lv in levels if lv != "stage1"]
        if not levels:
            R["verdict"] = "PASS" if ok else "FAIL"
            out.write_text(json.dumps(R, indent=1))
            print(json.dumps({k: R[k] for k in ("verdict", "tests", "seconds")}, indent=1))
            return 0 if ok else 1
        t = time.time()
    complete = levels_tables(eb, sh2, law2, leaf, levels)
    R["tests"]["complete_vs_reference"] = {}
    for lv, tabs in complete.items():
        c = compare(tabs, RUN.load_tables(ref / "shards" / shard / f"tables_{lv}.npz"))
        R["tests"]["complete_vs_reference"][lv] = c
        ok = ok and c["bit_identical"]
    lap("complete", t)
    front_args = dict(
        results={"trip_destination": eb.result("trip_destination")},
        parents={"trip_destination": eb.parents["trip_destination"]},
    )
    plan, state = eb.plan, eb.saved("b")

    # 2. the front with the complete run's order and widths
    t = time.time()
    fb = F.FrontBase(plan, state, shard, order=eb.ctx.order, widths=law2.width_others, **front_args)
    sh1, law1 = F.stage2(fb)
    R["tests"]["same_arithmetic_shard"] = dict(
        p28=bool(sh1.p28.equals(sh2.p28)),
        U0=bool(np.array_equal(sh1.U0, sh2.U0)),
        Upen=bool(np.array_equal(sh1.Upen, sh2.Upen)),
        P30_cells=bool(np.array_equal(np.isnan(sh1.P30), np.isnan(sh2.P30))),
        P30=bool(
            np.array_equal(
                np.nan_to_num(sh1.P30, nan=-1.0).view(np.int64), np.nan_to_num(sh2.P30, nan=-1.0).view(np.int64)
            )
        ),
        parking=bool(
            np.array_equal(sh1.park_ptr, sh2.park_ptr)
            and np.array_equal(sh1.park_zone, sh2.park_zone)
            and np.array_equal(sh1.park_p.view(np.int64), sh2.park_p.view(np.int64))
        ),
        leaf=bool(B.leaf_for(fb) == leaf),
    )
    same = levels_tables(fb, sh1, law1, leaf, levels)
    R["tests"]["same_arithmetic_vs_complete"] = {lv: compare(same[lv], complete[lv]) for lv in same}
    ok = ok and all(c["bit_identical"] for c in R["tests"]["same_arithmetic_vs_complete"].values())
    # control: one fixed trip's #30 probabilities doubled must be caught at stage 2
    P = sh1.P30.copy()
    valid = ~np.isnan(P[:, :, 0])
    one = np.flatnonzero(valid.sum(axis=1) == 1)
    i = int(one[len(one) // 2])
    P[i, int(np.argmax(valid[i]))] *= 2.0
    planted = DP.expected_tables(dataclasses.replace(sh1, P30=P), DP.law_for(sh1, law1, "stage2"), leaf)
    c = compare(planted, DP.expected_tables(sh2, DP.law_for(sh2, law2, "stage2"), leaf))
    R["control_planted_p30"] = dict(
        c, caught=bool(not c["bit_identical"] and (not c["same_cells"] or c["max_rel"] > 1e-9))
    )
    ok = ok and R["control_planted_p30"]["caught"]
    del fb, sh1, same, planted
    lap("same_arithmetic", t)

    # 3. the front alone
    product = None
    if "product" not in skip:
        t = time.time()
        fb = F.FrontBase(plan, state, shard, **front_args)
        sh1, law1 = F.stage2(fb)
        product = levels_tables(fb, sh1, law1, leaf, levels)
        R["tests"]["product_vs_complete"] = {lv: compare(product[lv], complete[lv]) for lv in product}
        ok = ok and all(c["same_cells"] and c["max_rel"] <= 1e-9 for c in R["tests"]["product_vs_complete"].values())
        del fb, sh1
        lap("product", t)

    # 4. other placeholders
    if product is not None and "invariance" not in skip:
        t = time.time()
        fb = F.FrontBase(plan, state, shard, durations=3, depart=20, **front_args)
        sh1, law1 = F.stage2(fb)
        other = levels_tables(fb, sh1, law1, leaf, levels)
        R["tests"]["placeholders_vs_product"] = {lv: compare(other[lv], product[lv]) for lv in other}
        ok = ok and all(c["bit_identical"] for c in R["tests"]["placeholders_vs_product"].values())
        lap("invariance", t)

    R["verdict"] = "PASS" if ok else "FAIL"
    out.write_text(json.dumps(R, indent=1))
    print(json.dumps({k: R[k] for k in ("verdict", "tests", "control_planted_p30", "seconds")}, indent=1))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
