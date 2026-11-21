#!/usr/bin/env python3
"""A policy's effect on the trip matrices, seed by seed: simulated, and at an expectation level.

    python tools/demonstration/policy_effect.py FLOWS REPORT.json [--by COLUMN | --ends COLUMN] [--levels LIST]
        [--periods LIST] [--examples N]

FLOWS is a directory of the files ``aggregate.py`` writes, named ``<scheme>_<level>_seed<seed>.npz`` with scheme
``base`` or ``policy``: the same model run without and with a policy, at several seeds, with ``--expect off`` and
with one or more levels.  A base run and a policy run with the same seed give every traveller the same random
numbers, so their difference is the policy's effect as that seed shows it.  The report is of the seeds that have
both runs simulated and at every level compared (``--levels``, default: every level with flows).

The cells compared are the flows between the groups of ``--by COLUMN`` (default: county), or with ``--ends COLUMN``
the trips that start in each group and the trips that end in it; in both, for each group of modes, the periods of
``--periods`` together (default: every period).  Count every trip once: in the prototype_arc model the evening
matrices hold every trip of the day (their filter in ``write_trip_matrices_annotate_trips_preprocessor.csv``,
``depart >= 33 | depart <= 48``, holds for every departure), so with that model use ``--periods EV``; summed over
the five periods, most trips would be counted twice.  For every cell the report has the effect at every seed,
simulated and at each level, and from them:

* the effect's mean over the seeds and its standard deviation between seeds, for the simulation and each level;
* over all cells, the sum of the variances between seeds, and what share of the simulation's a level has left;
* whether a level's mean is the simulations' mean: the squared gaps between the two, summed over the cells, against
  what the scatter of the seed-by-seed differences gives when the means are equal (a ratio near 1), and the gap of
  every mode's total in its standard errors;
* the cells with the largest effect, with their values at every seed (a figure's rows).

Nothing here is specific to one policy or one model; the mode groups are those of the prototype_arc matrices.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

FILE = re.compile(r"^(base|policy)_([a-z0-9]+)_seed(\d+)\.npz$")
# A matrix is named <mode>_<period>.  The modes of the prototype_arc matrices, grouped for reading.
MODE_GROUPS = (
    ("drive alone", ("DRIVEALONEFREE", "DRIVEALONEPAY")),
    ("shared ride", ("SHARED2FREE", "SHARED2PAY", "SHARED3FREE", "SHARED3PAY")),
    ("walk", ("WALK",)),
    ("bike", ("BIKE",)),
    ("walk to transit", ("WALK_ALLTRN", "WALK_PRMTRN")),
    ("drive to transit", ("PNR_ALLTRN", "PNR_PRMTRN", "KNR_ALLTRN", "KNR_PRMTRN")),
)


NEGLIGIBLE = 1e-9  # trips


def mode_of(matrix_name):
    return matrix_name.rsplit("_", 1)[0]


def period_of(matrix_name):
    return matrix_name.rsplit("_", 1)[1]


def by_mode_group(names, flows, periods=None):
    """(group names, flows summed over the periods (all, or those of ``periods``) and the modes of each group):
    (group, origin, destination)."""
    names = [str(name) for name in names]
    if periods is not None:
        unknown = set(periods) - {period_of(name) for name in names}
        if unknown:
            raise SystemExit(f"no matrices of the period {', '.join(sorted(unknown))}")
    modes = [mode_of(name) for name in names]
    known = {mode: group for group, members in MODE_GROUPS for mode in members}
    groups = [group for group, _ in MODE_GROUPS] + sorted({m for m in modes if m not in known})
    out = np.zeros((len(groups),) + flows.shape[1:])
    for name, mode, flow in zip(names, modes, flows):
        if periods is None or period_of(name) in periods:
            out[groups.index(known.get(mode, mode))] += flow
    return groups, out


def load(directory, column, ends=False, periods=None):
    """{level: {seed: policy minus base}}, the mode groups and the zone groups, of the flows or the trip ends, over
    the periods of ``periods`` (None: every period)."""
    values_key, groups_key = (
        (f"{column}_ends", f"{column}_ends_groups") if ends else (f"{column}_flows", f"{column}_groups")
    )
    found = {}
    for path in sorted(Path(directory).iterdir()):
        match = FILE.match(path.name)
        if match:
            found[(match.group(2), int(match.group(3)), match.group(1))] = path
    effects, modes, zones = {}, None, None
    for level, seed in sorted({(level, seed) for level, seed, _ in found}):
        if (level, seed, "base") not in found or (level, seed, "policy") not in found:
            continue
        pair = []
        for scheme in ("base", "policy"):
            with np.load(found[(level, seed, scheme)], allow_pickle=False) as data:
                if values_key not in data.files:
                    kind = "trip ends" if ends else "flows"
                    raise SystemExit(f"{found[(level, seed, scheme)]} has no {kind} by {column}")
                groups, flows = by_mode_group(data["matrices"], data[values_key], periods)
                these = [str(g) for g in data[groups_key]]
            if modes is None:
                modes, zones = groups, these
            if (groups, these) != (modes, zones):
                raise SystemExit(f"{found[(level, seed, scheme)]} has other matrices or groups than the first file")
            pair.append(flows)
        effects.setdefault(level, {})[seed] = pair[1] - pair[0]
    return effects, modes, zones


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("flows")
    parser.add_argument("report")
    which = parser.add_mutually_exclusive_group()
    which.add_argument("--by", metavar="COLUMN", help="the flows between this column's groups (default: county)")
    which.add_argument("--ends", metavar="COLUMN", help="the trips that start and that end in this column's groups")
    parser.add_argument("--levels", metavar="LIST", help="the levels to compare, for example stage1,stage3")
    parser.add_argument("--periods", metavar="LIST", help="the periods whose matrices count, for example EV")
    parser.add_argument("--examples", type=int, default=12, metavar="N")
    args = parser.parse_args(argv)
    column = args.ends or args.by or "county"
    periods = args.periods.split(",") if args.periods else None
    effects, modes, zones = load(args.flows, column, ends=bool(args.ends), periods=periods)
    if "off" not in effects:
        raise SystemExit("no pair of simulated runs (base_off_seed<k>.npz and policy_off_seed<k>.npz)")
    compared = args.levels.split(",") if args.levels else sorted(level for level in effects if level != "off")
    for level in compared:
        if level == "off" or level not in effects:
            raise SystemExit(f"no pair of runs at {level}" if level != "off" else "off is the simulation itself")
    levels = ["off", *compared]
    seeds = sorted(set(effects["off"]).intersection(*(effects[level] for level in compared)))
    if len(seeds) < 2:
        raise SystemExit("at least two seeds are needed to see the scatter between seeds")
    # (seed, mode group, origin group, destination group), or with --ends (seed, mode group, side, group)
    stacked = {level: np.stack([effects[level][seed] for seed in seeds]) for level in levels}
    mean = {level: values.mean(axis=0) for level, values in stacked.items()}
    variance = {level: values.var(axis=0, ddof=1) for level, values in stacked.items()}
    touched = np.zeros(mean["off"].shape, dtype=bool)
    for values in stacked.values():
        touched |= (values != 0.0).any(axis=0)

    def total(values, k):
        """A mode group's trips at every seed: every trip once (with --ends, the origins)."""
        return (values[:, k, 0] if args.ends else values[:, k]).reshape(len(seeds), -1).sum(axis=1)

    report = {
        "format": "atgraph-policy-effect-v2",
        "cells": "ends" if args.ends else "flows",
        "by": column,
        "periods": periods or "all",
        "seeds": seeds,
        "levels": levels,
        "mode_groups": modes,
        "groups": len(zones),
        "cells_with_an_effect": int(touched.sum()),
        "totals": {},
        "between_seeds": {},
        "means_agree": {},
        "examples": [],
    }
    for k, mode in enumerate(modes):
        report["totals"][mode] = {
            level: {
                "by_seed": [float(x) for x in total(stacked[level], k)],
                "mean": float(total(stacked[level], k).mean()),
                "standard_deviation": float(total(stacked[level], k).std(ddof=1)),
            }
            for level in levels
        }
    simulated = float(variance["off"][touched].sum())
    for level in levels:
        summed = float(variance[level][touched].sum())
        report["between_seeds"][level] = {
            "sum_of_variances": summed,
            "share_of_the_simulation": summed / simulated if simulated else None,
            "root_mean_square": float(np.sqrt(variance[level][touched].mean())) if touched.any() else 0.0,
        }
    for level in levels[1:]:
        # Seed by seed the simulated effect and the level's have the same simulated front, so their difference is the
        # noise of the steps behind the boundary alone: its mean over the seeds must be zero within its own scatter.
        gap = stacked["off"] - stacked[level]
        mean_gap, variance_gap = gap.mean(axis=0), gap.var(axis=0, ddof=1)
        expected = float(variance_gap[touched].sum() / len(seeds))
        totals = {}
        for k, mode in enumerate(modes):
            by_seed = total(gap, k)
            error = float(by_seed.std(ddof=1) / np.sqrt(len(seeds)))
            totals[mode] = {
                "mean_gap": float(by_seed.mean()),
                "standard_error": error,
                # a mode nobody uses has gaps of rounding size only: no statistic is made of them
                "t": float(by_seed.mean() / error) if error > NEGLIGIBLE else 0.0,
            }
        report["means_agree"][level] = {
            "sum_of_squared_mean_gaps": float((mean_gap[touched] ** 2).sum()),
            "expected_if_equal": expected,
            "ratio": float((mean_gap[touched] ** 2).sum() / expected) if expected else None,
            "totals": totals,
        }
    deepest = levels[-1]
    order = np.argsort(-np.abs(mean[deepest]), axis=None, kind="stable")[: args.examples]
    for flat in order.tolist():
        k, a, b = np.unravel_index(flat, mean[deepest].shape)
        if not touched[k, a, b]:
            continue
        where = (
            {"side": ("origins", "destinations")[a], "group": zones[b]}
            if args.ends
            else {"origin": zones[a], "destination": zones[b]}
        )
        report["examples"].append(
            {
                "mode": modes[k],
                **where,
                "by_seed": {level: [float(x) for x in stacked[level][:, k, a, b]] for level in levels},
                "mean": {level: float(mean[level][k, a, b]) for level in levels},
                "standard_deviation": {level: float(np.sqrt(variance[level][k, a, b])) for level in levels},
            }
        )
    Path(args.report).write_text(json.dumps(report, indent=1) + "\n")
    cells = f"trip ends by {column}" if args.ends else f"flows by {column}"
    print(f"{len(seeds)} seeds, levels {', '.join(levels)}, {report['cells_with_an_effect']:,} {cells}")
    for level in levels:
        row = report["between_seeds"][level]
        share = "" if level == "off" else f"   {100 * row['share_of_the_simulation']:.1f}% of the simulation's"
        print(f"  {level:<8} variance between seeds, summed over the cells: {row['sum_of_variances']:.4g}{share}")
    for level, row in report["means_agree"].items():
        largest = max(abs(one["t"]) for one in row["totals"].values())
        print(
            f"  {level:<8} mean against the simulations' mean: squared gaps over the cells {row['ratio']:.2f} times "
            f"what equal means give; mode totals within {largest:.1f} standard errors"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
