"""``atgraph example``: list the public examples, or fetch one."""

from __future__ import annotations


def add_parser(commands):
    parser = commands.add_parser(
        "example",
        help="fetch a public example",
        description="List the public examples, or assemble one from the published ActivitySim example files. "
        "Every file is checked against its recorded SHA-256. ATGraph itself contains no model data.",
    )
    actions = parser.add_subparsers(dest="action", metavar="ACTION", required=True)
    actions.add_parser("list", help="the examples and what they are")
    fetch = actions.add_parser("fetch", help="assemble an example in a directory")
    fetch.add_argument("name", help="the example, as `atgraph example list` names it")
    fetch.add_argument("directory", help="where to put it (created)")
    fetch.add_argument(
        "--source",
        choices=("auto", "installed", "download"),
        default="auto",
        help="take files from an installed ActivitySim 1.5.1, from the network, or from whichever has them (default)",
    )
    return parser


def run(args):
    from .. import examples

    if args.action == "list":
        names = examples.available()
        width = max(len(name) for name in names)
        for name, description in names.items():
            print(f"{name:<{width}}  {description}")
        return 0
    try:
        print(f"example {args.name} -> {args.directory}")
        examples.fetch(args.name, args.directory, source=args.source)
    except examples.ExampleError as error:
        print(f"atgraph example: {error}")
        return 1
    d = args.directory.rstrip("/")
    print()
    print("next:")
    print(f"  atgraph run -c {d}/overlay -c {d}/configs -d {d}/data -o {d}/output")
    return 0
