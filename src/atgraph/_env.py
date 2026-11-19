"""The numerical environment of a run, set before NumPy loads.

A run's choices are reproducible bit for bit only when the numerical libraries are used the same way
everywhere: one thread per process, the same set of CPU instructions, one hash seed.  The command line
sets these itself, so a user never has to remember them and never gets other results for having
forgotten one.  ``ensure`` is called first thing in ``atgraph.cli.main``; when a setting can only take
effect at interpreter start, it restarts the interpreter once with the settings in place.

    threads        one per process (the workers are processes); libraries that would start their own
                   threads would make timings, and in rare cases sums, depend on the machine
    CPU features   NumPy's AVX-512 code paths are switched off, and OpenBLAS uses one kernel family, so
                   elementary functions round the same way on processors with and without AVX-512
    hash seed      fixed, so that the order of Python sets is the same in every run (the list of the
                   skims a run used is written in such an order)

The settings actually in force are recorded in every run manifest.
"""

from __future__ import annotations

import os
import sys

SETTINGS = {
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "NUMBA_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "BLIS_NUM_THREADS": "1",
    "NPY_DISABLE_CPU_FEATURES": "AVX512F AVX512CD AVX512BW AVX512DQ AVX512VL AVX512_SKX",
    "OPENBLAS_CORETYPE": "Zen",
    "PYTHONHASHSEED": "0",
}
MARKER = "ATGRAPH_ENVIRONMENT_SET"


def differing(environ=None):
    """The settings whose value in the environment is not the required one: {name: (found, required)}."""
    environ = os.environ if environ is None else environ
    return {name: (environ.get(name), value) for name, value in SETTINGS.items() if environ.get(name) != value}


def ensure(argv, command=("-m", "atgraph")):
    """Make the settings hold for this process and its children; ``argv`` is the command line to restart with.

    Returns when they already hold.  Otherwise the interpreter is replaced by a new one started with the
    settings (once: a second mismatch after the restart is an error, never a loop).  ``command`` is what the new
    interpreter runs before ``argv``: this package's command line, or the path of a script that calls ``ensure``.
    """
    if not differing():
        return
    if os.environ.get(MARKER) == "1":
        names = ", ".join(sorted(differing()))
        raise SystemExit(f"atgraph: the numerical environment could not be set ({names})")
    os.environ.update(SETTINGS)
    os.environ[MARKER] = "1"
    sys.stdout.flush()
    sys.stderr.flush()
    os.execv(sys.executable, [sys.executable, *command, *argv])


def in_force():
    """The settings as they are now, for the run manifest."""
    return {name: os.environ.get(name) for name in SETTINGS}
