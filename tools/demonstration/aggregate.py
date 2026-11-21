#!/usr/bin/env python3
"""The trip matrices of a run, summed over groups of zones.

    python tools/demonstration/aggregate.py OUTPUT LAND_USE.csv FLOWS.npz [--by COLUMN ...] [--ends COLUMN ...]

OUTPUT is the output directory of a finished run; LAND_USE.csv the model's land use table.  Every matrix of every
``trips_*.omx`` file is summed over the values that a COLUMN of the land use table gives its zones:

    --by COLUMN     over origin and destination: the flows between the column's groups
    --ends COLUMN   over one side only: the trips that start in each group, and the trips that end in it
                    (``--ends zone_id`` keeps every zone's trip ends)

Without either, ``--by county``.  A matrix of 6,000 by 6,000 zones becomes a few hundred or a few thousand numbers,
small enough to keep for many runs and to compare between them.

FLOWS.npz holds ``matrices`` (their names, in the order of the files and of the names in each), for every
``--by`` COLUMN ``<COLUMN>_groups`` (its values, sorted) and ``<COLUMN>_flows`` (matrix, origin group, destination
group), and for every ``--ends`` COLUMN ``<COLUMN>_ends_groups`` and ``<COLUMN>_ends`` (matrix, side, group; side 0
is the origins, side 1 the destinations).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np


def zone_groups(land_use, zone_ids, column):
    """(the column's sorted values, the position of each zone's value among them), zones in the matrices' order."""
    by_zone = dict(zip(land_use["zone_id"].tolist(), land_use[column].tolist()))
    missing = [int(z) for z in zone_ids if int(z) not in by_zone]
    if missing:
        raise SystemExit(f"the land use table has no zone {missing[0]} (and {len(missing) - 1} more of the matrices')")
    values = [by_zone[int(z)] for z in zone_ids]
    groups = sorted(set(values))
    position = {value: k for k, value in enumerate(groups)}
    return groups, np.array([position[value] for value in values], dtype=np.int64)


def grouped(matrix, rows, columns, count):
    """``matrix`` summed over the groups of its rows and of its columns."""
    by_row = np.zeros((count, matrix.shape[1]))
    np.add.at(by_row, rows, matrix)
    out = np.zeros((count, count))
    np.add.at(out.T, columns, by_row.T)
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("output")
    parser.add_argument("land_use")
    parser.add_argument("flows")
    parser.add_argument("--by", action="append", default=[], metavar="COLUMN")
    parser.add_argument("--ends", action="append", default=[], metavar="COLUMN")
    args = parser.parse_args(argv)
    import h5py
    import pandas as pd

    between = args.by or ([] if args.ends else ["county"])
    land_use = pd.read_csv(args.land_use)
    files = sorted(Path(args.output).glob("trips_*.omx"))
    if not files:
        raise SystemExit(f"{args.output} has no trips_*.omx")
    names, groups = [], {}
    flows, ends = {column: [] for column in between}, {column: [] for column in args.ends}
    for path in files:
        with h5py.File(path, "r") as store:
            zone_ids = store["lookup"]["zone_id"][()]
            for column in {*between, *args.ends}:
                groups[column] = zone_groups(land_use, zone_ids, column)
            for name in sorted(store["data"]):
                matrix = np.asarray(store["data"][name][()], dtype=np.float64)
                names.append(name)
                for column in between:
                    values, position = groups[column]
                    flows[column].append(grouped(matrix, position, position, len(values)))
                for column in args.ends:
                    values, position = groups[column]
                    sides = (matrix.sum(axis=1), matrix.sum(axis=0))
                    ends[column].append(np.stack([np.bincount(position, side, len(values)) for side in sides]))
    out = {"matrices": np.array(names)}
    for column in between:
        out[f"{column}_groups"] = np.array(groups[column][0])
        out[f"{column}_flows"] = np.stack(flows[column])
    for column in args.ends:
        out[f"{column}_ends_groups"] = np.array(groups[column][0])
        out[f"{column}_ends"] = np.stack(ends[column])
    Path(args.flows).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.flows, **out)
    first = out[f"{between[0]}_flows"] if between else out[f"{args.ends[0]}_ends"][:, 0]
    kinds = [f"by {column}" for column in between] + [f"ends by {column}" for column in args.ends]
    print(f"{args.flows}: {len(names)} matrices, {float(first.sum()):,.1f} trips, {', '.join(kinds)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
