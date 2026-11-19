"""The numerical environment of a run, for a test session.

A test that computes in the test process and compares bits with a run needs the settings every run has
(:mod:`atgraph._env`: one thread per process, the same CPU instructions, a fixed hash seed).  Some of them take
effect only when the interpreter starts.  Loaded as a pytest plugin,

    pytest -p atgraph.testing

this module restarts pytest once with the settings in place, before pytest collects a test.  This repository's
test configuration loads it, so ``pytest`` alone runs the tests the way ``atgraph`` runs a model.

A session that was not started as pytest's own command (an editor's test runner, ``pytest.main``) is left as it
is, because its arguments are not on the command line; the tests that need the settings then say so.
"""

from __future__ import annotations

import sys

from . import _env


def started_as_command(argv=None):
    """Whether the process is pytest's own command (``pytest ...`` or ``python -m pytest ...``), so that the
    arguments after the first are pytest's."""
    program = (sys.argv if argv is None else argv)[0].replace("\\", "/")
    return program.rsplit("/", 1)[-1] in ("pytest", "py.test") or program.endswith("/pytest/__main__.py")


if started_as_command():
    _env.ensure(sys.argv[1:], command=("-m", "pytest"))
