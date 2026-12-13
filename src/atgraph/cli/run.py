"""``atgraph run``: run a model."""

from __future__ import annotations

import sys
import time


def add_parser(commands):
    from ..execution import DEFAULT_LEVEL, LEVELS

    parser = commands.add_parser(
        "run",
        help="run a model: simulation, or an expectation level",
        description="Run an ActivitySim model. The configuration, data and output arguments are ActivitySim's. "
        "With an expectation level on, the steps before its boundary are simulated once and the steps behind it "
        "are computed as probabilities; the trip matrices then hold expected trips.",
    )
    parser.add_argument(
        "-c",
        "--config",
        action="append",
        required=True,
        metavar="DIR",
        help="a configuration directory; repeat to layer several, the first has precedence",
    )
    parser.add_argument("-d", "--data", required=True, metavar="DIR", help="the data directory: input tables and skims")
    parser.add_argument(
        "-o",
        "--output",
        required=True,
        metavar="DIR",
        help="the output directory (created; must be empty unless --resume)",
    )
    parser.add_argument(
        "--expect",
        choices=LEVELS,
        default=DEFAULT_LEVEL,
        help=f"the expectation level (default: {DEFAULT_LEVEL}); off simulates every step",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        metavar="N",
        help="worker processes (default: half the logical CPUs); changes speed, never results",
    )
    parser.add_argument(
        "--shards",
        type=int,
        default=None,
        metavar="N",
        help="shards of the household list (default: about 6,600 households each)",
    )
    parser.add_argument(
        "--seed", type=int, default=None, metavar="N", help="the base seed (default: the settings' rng_base_seed)"
    )
    parser.add_argument(
        "--cache-dir",
        default=None,
        metavar="DIR",
        help="where skim stores are kept (default: the user cache)",
    )
    parser.add_argument("--cpus", default="", metavar="LIST", help="pin the workers to these CPUs, for example 0-15")
    parser.add_argument(
        "--keep-states",
        action="store_true",
        help="keep the large working files: each shard's state after each phase, and the level's tables",
    )
    parser.add_argument(
        "--resume", action="store_true", help="continue an interrupted run in the same output directory"
    )
    parser.add_argument(
        "--plain",
        action="store_true",
        help="compute with the plain code alone, without its faster twins (compiled specs, batches, shared results): "
        "the same numbers, slower",
    )
    return parser


def cpu_list(text):
    cpus = []
    for part in filter(None, text.split(",")):
        first, _, last = part.partition("-")
        cpus += list(range(int(first), int(last) + 1)) if last else [int(first)]
    return cpus


def clock(seconds):
    seconds = int(round(seconds))
    return f"{seconds // 60}:{seconds % 60:02d}"


class Progress:
    """The runner's messages as one line per stage of the run: its number, what it does, and how long it took.

    The runner reports ``<phase>: <done>/<total>`` as shards finish a phase and ``outputs: start`` / ``outputs:
    done`` around the writing of the outputs; ``stages`` (``execution.stages``) says which phases make a stage.  On a
    terminal the line of the stage under way is redrawn with the shards done; elsewhere a line is printed when a
    stage ends.
    """

    WIDTH = 64

    def __init__(self, stages, stream=None):
        self.stages = list(stages)
        self.stream = stream or sys.stdout
        self.live = self.stream.isatty()
        self.current, self.started = None, None

    def stage_of(self, phase):
        kind = phase[:1] if phase[:1] in "sw" and phase[1:].isdigit() else phase
        for i, (keys, _label) in enumerate(self.stages):
            if kind in keys:
                return i
        return None

    def line(self, i, tail):
        head = f"  [{i + 1}/{len(self.stages)}] {self.stages[i][1]} "
        return head + "." * max(3, self.WIDTH - len(head)) + " " + tail

    def finish(self):
        if self.current is None:
            return
        text = self.line(self.current, clock(time.time() - self.started))
        self.stream.write(("\r" + text + " " * 28 + "\n") if self.live else text + "\n")
        self.stream.flush()
        self.current = None

    def __call__(self, message):
        message = str(message)
        phase, _, rest = message.partition(": ")
        i = self.stage_of(phase) if rest else None
        if i is None:
            self.finish()
            self.stream.write(message + "\n")
            self.stream.flush()
            return
        if i != self.current:
            self.finish()
            self.current, self.started = i, time.time()
        if rest == "done":
            self.finish()
        elif self.live:
            detail = "" if rest == "start" else f"{phase}: {rest} shards"
            self.stream.write("\r" + self.line(i, f"{clock(time.time() - self.started)}   {detail:<24}"))
            self.stream.flush()

    def close(self):
        self.finish()


def run(args):
    from .. import execution
    from .._version import __version__

    print(f"ATGraph {__version__}")
    progress = Progress(execution.stages(args.expect))
    try:
        manifest = execution.execute(
            args.config,
            args.data,
            args.output,
            expect=args.expect,
            workers=args.workers,
            shards=args.shards,
            seed=args.seed,
            cache=args.cache_dir,
            cpus=cpu_list(args.cpus),
            keep_states=args.keep_states,
            resume=args.resume,
            plain=args.plain,
            log=progress,
        )
    except execution.RunError as error:
        progress.close()
        print(f"atgraph run: {error}", file=sys.stderr)
        if error.kept:
            print("The phases that were completed are kept: the same command with --resume continues.", file=sys.stderr)
        return 1
    progress.close()
    out = args.output.rstrip("/")
    tables = sorted(name for name in manifest["outputs"] if name.startswith("final_"))
    matrices = sorted(name for name in manifest["outputs"] if name.endswith(".omx"))
    expected = args.expect != "off"
    print()
    print(f"done in {clock(manifest['wall_clock_seconds'])}")
    print(f"  {out}/final_*.csv         {len(tables)} tables" + (", as far as simulated" if expected else ""))
    print(f"  {out}/*.omx               {len(matrices)} matrix files of {'expected trips' if expected else 'trips'}")
    print(f"  {out}/run_manifest.json   inputs, level, versions, timing")
    return 0
