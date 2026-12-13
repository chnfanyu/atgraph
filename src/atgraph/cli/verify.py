"""``atgraph verify``: rerun the checks on this machine; PASS or FAIL."""

from __future__ import annotations

import sys
import time

EXIT = {"PASS": 0, "FAIL": 1, "INVALID": 3}


def add_parser(commands):
    parser = commands.add_parser(
        "verify",
        help="rerun the checks: PASS or FAIL",
        description="Verify a model on this machine. The model is run with every step simulated and with each "
        "expectation level; the levels are computed a second way; everything is compared, and every comparison is "
        "also given a planted difference that it must report. Exit status: 0 PASS, 1 FAIL, 3 a planted difference "
        "was not caught.",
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
        "-w",
        "--work",
        required=True,
        metavar="DIR",
        help="the working directory: the runs, the reports and verify_report.json (an interrupted verification "
        "continues there)",
    )
    parser.add_argument(
        "--levels",
        default="stage1,stage2,stage3,stage4",
        metavar="LIST",
        help="the expectation levels to verify (default: stage1 to stage4); stage5 and stage6 are verified when "
        "named, against a second computation that runs every world one at a time and takes many times as long",
    )
    reference = parser.add_mutually_exclusive_group()
    reference.add_argument(
        "--activitysim",
        action="store_true",
        help="also run ActivitySim 1.5.1 on the model and compare the simulation with it "
        "(needs: pip install activitysim==1.5.1; takes ActivitySim's run time)",
    )
    reference.add_argument(
        "--reference",
        default=None,
        metavar="DIR",
        help="compare the simulation with this ActivitySim output directory instead of running ActivitySim",
    )
    parser.add_argument(
        "--skip-boundary", action="store_true", help="skip the check of the boundary's placeholders on one shard"
    )
    parser.add_argument("--workers", type=int, default=None, metavar="N", help="worker processes")
    parser.add_argument("--shards", type=int, default=None, metavar="N", help="shards of the household list")
    parser.add_argument("--seed", type=int, default=None, metavar="N", help="the base seed")
    parser.add_argument("--cache-dir", default=None, metavar="DIR", help="where skim stores are kept")
    parser.add_argument("--cpus", default="", metavar="LIST", help="pin the workers to these CPUs, for example 0-15")
    return parser


class Stages:
    """One line per part of the verification, with the time it took; on a terminal the line under way shows the
    latest message of the part."""

    WIDTH = 64

    def __init__(self, stream=None):
        self.stream = stream or sys.stdout
        self.live = self.stream.isatty()
        self.label, self.started = None, None

    def line(self, tail):
        head = f"  {self.label} "
        return head + "." * max(3, self.WIDTH - len(head)) + " " + tail

    def stage(self, label):
        self.label, self.started = label, time.time()
        if self.live:
            self.stream.write(self.line(""))
            self.stream.flush()

    def detail(self, message):
        message = str(message).strip()
        if self.live and self.label and message:
            from .run import clock

            self.stream.write("\r" + self.line(f"{clock(time.time() - self.started)}   {message[:40]:<40}"))
            self.stream.flush()

    def done(self):
        from .run import clock

        if self.label is None:
            return
        text = self.line(clock(time.time() - self.started))
        self.stream.write(("\r" + text + " " * 44 + "\n") if self.live else text + "\n")
        self.stream.flush()
        self.label = None


def table(report):
    """The report's checks as the lines of a table."""
    rows = [(c["title"], c["result"], c["verdict"]) for c in report["checks"]]
    controls = report["controls"]
    caught = controls["caught"] == controls["planted"]
    rows.append(
        (
            f"controls: {controls['planted']} planted differences",
            "every one caught" if caught else f"{controls['planted'] - controls['caught']} NOT caught",
            "PASS" if caught else "INVALID",
        )
    )
    left = max(len(r[0]) for r in rows + [("check", "", "")])
    middle = max(len(r[1]) for r in rows + [("", "result", "")])
    lines = [f"  {'check':<{left}}   {'result':<{middle}}"]
    lines += [f"  {title:<{left}}   {result:<{middle}}   {verdict}" for title, result, verdict in rows]
    return lines


def run(args):
    from .._version import __version__
    from ..verification import run as verification
    from .run import cpu_list

    print(f"ATGraph {__version__}")
    print()
    stages = Stages()
    try:
        report = verification.verify(
            args.config,
            args.data,
            args.work,
            levels=[x for x in args.levels.split(",") if x],
            activitysim=args.activitysim,
            reference=args.reference,
            boundary=not args.skip_boundary,
            workers=args.workers,
            shards=args.shards,
            seed=args.seed,
            cache=args.cache_dir,
            cpus=cpu_list(args.cpus),
            reporter=stages,
        )
    except verification.VerifyError as error:
        stages.done()
        print(f"atgraph verify: {error}", file=sys.stderr)
        return 2
    print()
    for line in table(report):
        print(line)
    print()
    print(f"RESULT: {report['verdict']}      report: {args.work.rstrip('/')}/{verification.NAME}")
    return EXIT[report["verdict"]]
