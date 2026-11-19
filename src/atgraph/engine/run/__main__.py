"""The run of a region with every step simulated (``region.Run``), from a plan:

python -m atgraph.engine.run PLAN OUT [--workers N] [--cpus 8-31] [--shards a,b] [--sync-from DIR]
                                      [--stop-after PHASE]
"""

from __future__ import annotations

import argparse
import json
import sys

from .region import Run


def cpu_list(text):
    out = []
    for part in filter(None, text.split(",")):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b) + 1)) if b else [int(a)]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m atgraph.engine.run")
    ap.add_argument("plan")
    ap.add_argument("out")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--cpus", default="")
    ap.add_argument("--shards", default="")
    ap.add_argument("--sync-from", default=None)
    ap.add_argument("--stop-after", default=None)
    a = ap.parse_args(argv)
    with open(a.plan) as f:
        plan = json.load(f)
    shards = [s for s in a.shards.split(",") if s]
    record = Run(
        plan, a.out, a.workers, cpu_list(a.cpus), shards, a.sync_from, a.stop_after, log=lambda m: print(m, flush=True)
    ).run()
    print(json.dumps(dict(status=record.get("status"), phases=list(record["phases"]))), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
