"""The ``atgraph`` command line.

    atgraph run       run a model: simulation, or an expectation level
    atgraph verify    rerun the checks: PASS or FAIL
    atgraph explain   one household, step by step
    atgraph example   fetch a public example
    atgraph doctor    the environment, and what of a model is supported

This module imports nothing numerical: the numerical environment is set first (``atgraph._env``), and
each command imports what it needs when it runs.
"""

from __future__ import annotations

import argparse
import sys

from .. import _env
from .._version import __version__

COMMANDS = ("run", "verify", "explain", "example", "doctor")


def build_parser():
    parser = argparse.ArgumentParser(
        prog="atgraph",
        description="Run an ActivitySim model with every choice step as an explicit probability model.",
    )
    parser.add_argument("--version", action="version", version=f"atgraph {__version__}")
    commands = parser.add_subparsers(dest="command", metavar="COMMAND")
    for name in COMMANDS:
        module = _command(name)
        module.add_parser(commands)
    return parser


def _command(name):
    import importlib

    return importlib.import_module(f"{__name__}.{name}")


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 2
    _env.ensure(argv)
    return _command(args.command).run(args)
