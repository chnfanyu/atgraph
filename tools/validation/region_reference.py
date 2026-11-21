#!/usr/bin/env python3
"""A simulation compared with an ActivitySim run that was made with chunking.

    python tools/validation/region_reference.py -c CONFIGS [-c MORE ...] -d DATA -o OUTPUT \\
        --reference REFERENCE_OUTPUT --chunks CHUNKS.json [--workers N] [--cache-dir DIR] [--report FILE]

This is how the full-region result on the documentation's validation page was made, and the one place where
ATGraph is run with another rule than its own.

ATGraph's trip scheduling takes all tours as one chunk, which is what ActivitySim does with chunking disabled.  An
ActivitySim run with chunking takes them in several, and the order of a tour's alternatives follows the chunk the
tour is in.  To compare with such a run, the simulation is given the same chunks: CHUNKS.json is a list with one
list of tour ids for every chunk the reference's trip scheduling took before its last one (for the reference of
the validation page: one chunk, the first 100 tours with stops).

The simulation is run with ``--expect off`` into OUTPUT and compared with REFERENCE_OUTPUT by the comparison
``atgraph verify`` uses, with its planted difference.  Exit status: 0 PASS, 1 FAIL, 3 the planted difference was
not caught.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("-c", "--config", action="append", required=True, metavar="DIR")
    parser.add_argument("-d", "--data", required=True, metavar="DIR")
    parser.add_argument("-o", "--output", required=True, metavar="DIR")
    parser.add_argument("--reference", required=True, metavar="DIR", help="the ActivitySim output directory")
    parser.add_argument("--chunks", required=True, metavar="FILE", help="the reference's leading chunks: tour ids")
    parser.add_argument("--workers", type=int, default=None, metavar="N")
    parser.add_argument("--shards", type=int, default=None, metavar="N")
    parser.add_argument("--cache-dir", default=None, metavar="DIR")
    parser.add_argument("--cpus", default="", metavar="LIST")
    parser.add_argument("--report", default=None, metavar="FILE", help="where to write the comparison's record")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)

    from atgraph import _env

    _env.ensure(sys.argv[1:] if argv is None else list(argv), command=(__file__,))

    from atgraph import execution
    from atgraph.cli.run import Progress, cpu_list
    from atgraph.verification import compare

    chunks = json.loads(Path(args.chunks).read_text())
    print(f"trip scheduling in {len(chunks) + 1} chunks: {[len(c) for c in chunks]} tours, then the rest")
    progress = Progress(execution.stages("off"))
    try:
        manifest = execution.execute(
            args.config,
            args.data,
            args.output,
            expect="off",
            workers=args.workers,
            shards=args.shards,
            cache=args.cache_dir,
            cpus=cpu_list(args.cpus),
            resume=args.resume,
            log=progress,
            trip_scheduling_chunks=chunks,
        )
    except execution.RunError as error:
        progress.close()
        print(f"region_reference: {error}", file=sys.stderr)
        if error.kept:
            print("The phases that were completed are kept: the same command with --resume continues.", file=sys.stderr)
        return 2
    progress.close()
    print(f"simulation done in {manifest['wall_clock_seconds']:.0f} s; comparing with {args.reference}")
    result = compare.outputs(args.reference, args.output, control=True)
    report = Path(args.report) if args.report else Path(args.output) / "reference_comparison.json"
    report.write_text(json.dumps(result, indent=1, default=str) + "\n")
    cells = {name: v["cells"] for name, v in result["float_cells_differing"].items()}
    print(f"verdict {result['verdict']}; every choice equal: {result['choices_equal']}; float cells differing: {cells}")
    print(f"planted difference caught: {result['control']['caught']}; record: {report}")
    if not result["control"]["caught"]:
        return 3
    return 0 if result["verdict"] == "PASS" and result["choices_equal"] else 1


if __name__ == "__main__":
    sys.exit(main())
