#!/usr/bin/env python3
"""The runs of a policy comparison: the base model and a policy, at several seeds and expectation levels.

    python tools/demonstration/runs.py WORK -c CONFIGS [-c MORE ...] -d DATA --policy DIR
        [--seeds 1-8] [--levels off,stage3] [--workers N] [--jobs N] [--cache-dir DIR]
        [--by COLUMN ...] [--ends COLUMN ...] [--keep-matrices | --keep-runs]

Every combination of scheme (base, policy), level and seed is one ``atgraph run``; the policy's run has ``-c DIR``
in front of the model's configuration directories.  Of each run WORK keeps

    flows/<scheme>_<level>_seed<seed>.npz       its trip matrices summed over groups of zones (aggregate.py, with
                                                this command's --by and --ends)
    manifests/<scheme>_<level>_seed<seed>.json  its run_manifest.json
    logs/<scheme>_<level>_seed<seed>.log        what the run printed

and not the run's outputs, which for a large model are several gigabytes each: ``--keep-matrices`` keeps the
matrix files (under ``matrices/``), ``--keep-runs`` everything (under ``runs/``).  A combination whose flows file
exists is not run again, so the same command continues where it stopped.  ``--jobs N`` makes N runs at a time, each
with ``--workers`` worker processes: mind the machine's memory.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
LEVELS = ("off", "stage1", "stage2", "stage3", "stage4", "stage5", "stage6")


def seeds_of(text):
    """``"1-3,7"`` is [1, 2, 3, 7]."""
    seeds = []
    for part in text.split(","):
        first, _, last = part.partition("-")
        seeds.extend(range(int(first), int(last or first) + 1))
    if not seeds or len(set(seeds)) != len(seeds):
        raise argparse.ArgumentTypeError(f"not a list of different seeds: {text}")
    return seeds


def levels_of(text):
    levels = text.split(",")
    unknown = [level for level in levels if level not in LEVELS]
    if unknown or len(set(levels)) != len(levels):
        raise argparse.ArgumentTypeError(f"levels are {', '.join(LEVELS)}, each once: {text}")
    return levels


def combinations(seeds, levels):
    """(scheme, level, seed) in the order of the runs: a seed is finished at every level before the next begins."""
    return [(scheme, level, seed) for seed in seeds for level in levels for scheme in ("base", "policy")]


def command(args, scheme, level, seed, output):
    """The ``atgraph run`` of one combination."""
    configs = ([args.policy] if scheme == "policy" else []) + args.config
    words = [sys.executable, "-m", "atgraph", "run"]
    for directory in configs:
        words += ["-c", str(directory)]
    words += ["-d", str(args.data), "-o", str(output), "--expect", level, "--seed", str(seed)]
    if args.workers:
        words += ["--workers", str(args.workers)]
    if args.cache_dir:
        words += ["--cache-dir", str(args.cache_dir)]
    return words


def one(args, work, scheme, level, seed):
    """Make one combination's run and keep its flows; the reason as text when it failed, else None."""
    try:
        return made(args, work, scheme, level, seed)
    except OSError as error:  # a full disk, a file that went away: the other combinations still get their turn
        return f"{scheme}_{level}_seed{seed}: {error}"


def made(args, work, scheme, level, seed):
    tag = f"{scheme}_{level}_seed{seed}"
    flows = work / "flows" / f"{tag}.npz"
    if flows.is_file():
        return None
    output = work / "runs" / tag
    if output.exists():
        shutil.rmtree(output)
    began = datetime.now()
    with open(work / "logs" / f"{tag}.log", "w") as log:
        done = subprocess.run(command(args, scheme, level, seed, output), stdout=log, stderr=subprocess.STDOUT)
        if done.returncode:
            return f"{tag}: atgraph run ended with exit status {done.returncode} (see logs/{tag}.log)"
        partial = flows.with_name(f"{tag}.partial.npz")
        words = [sys.executable, str(HERE / "aggregate.py"), str(output), str(args.land_use), str(partial)]
        for option, columns in (("--by", args.by), ("--ends", args.ends)):
            for column in columns:
                words += [option, column]
        done = subprocess.run(words, stdout=log, stderr=subprocess.STDOUT)
        if done.returncode:
            return f"{tag}: the matrices could not be summed (see logs/{tag}.log)"
    shutil.copyfile(output / "run_manifest.json", work / "manifests" / f"{tag}.json")
    if args.keep_matrices:
        kept = work / "matrices" / tag
        kept.mkdir(parents=True, exist_ok=True)
        for path in sorted(output.glob("trips_*.omx")):
            shutil.move(str(path), kept / path.name)
    partial.replace(flows)  # the mark that this combination is done
    if not args.keep_runs:
        shutil.rmtree(output)
    minutes, seconds = divmod(int((datetime.now() - began).total_seconds()), 60)
    print(f"  {tag:<28} {minutes}:{seconds:02d}", flush=True)
    return None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("work", type=Path)
    parser.add_argument("-c", "--config", action="append", required=True, type=Path, metavar="DIR")
    parser.add_argument("-d", "--data", required=True, type=Path, metavar="DIR")
    parser.add_argument("--policy", required=True, type=Path, metavar="DIR")
    parser.add_argument("--land-use", type=Path, metavar="FILE", help="default: DATA/land_use.csv")
    parser.add_argument("--seeds", type=seeds_of, default=seeds_of("1-8"))
    parser.add_argument("--levels", type=levels_of, default=levels_of("off,stage3"))
    parser.add_argument("--workers", type=int, metavar="N")
    parser.add_argument("--jobs", type=int, default=1, metavar="N")
    parser.add_argument("--cache-dir", type=Path, metavar="DIR")
    parser.add_argument("--by", action="append", default=[], metavar="COLUMN")
    parser.add_argument("--ends", action="append", default=[], metavar="COLUMN")
    kept = parser.add_mutually_exclusive_group()
    kept.add_argument("--keep-matrices", action="store_true")
    kept.add_argument("--keep-runs", action="store_true")
    args = parser.parse_args(argv)
    args.land_use = args.land_use or args.data / "land_use.csv"
    for path in [*args.config, args.data, args.policy, args.land_use]:
        if not path.exists():
            parser.error(f"{path} does not exist")
    work = args.work
    for name in ("flows", "manifests", "logs", "runs"):
        (work / name).mkdir(parents=True, exist_ok=True)
    todo = combinations(args.seeds, args.levels)
    print(f"{len(todo)} runs: seeds {args.seeds[0]} to {args.seeds[-1]}, levels {', '.join(args.levels)}", flush=True)
    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        failed = [reason for reason in pool.map(lambda task: one(args, work, *task), todo) if reason]
    for reason in failed:
        print(reason)
    print(f"{len(todo) - len(failed)} of {len(todo)} runs have their flows in {work / 'flows'}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
