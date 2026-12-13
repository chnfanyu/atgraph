"""The Python interface: what ``atgraph`` exports besides its version.

    import atgraph

    run = atgraph.run(["arc36/overlay", "arc36/configs"], "arc36/data", "out")     # as `atgraph run`
    trips = run.table("trips")                                                    # a pandas DataFrame
    am = run.matrices("trips_am.omx")                                             # {name: zones x zones array}
    record = atgraph.explain("out", household=45921)                              # as `atgraph explain --json`
    report = atgraph.verify(["arc36/overlay", "arc36/configs"], "arc36/data", "work")
    earlier = atgraph.open_run("out")                                             # a finished run, read again

``run``, ``verify`` and ``explain`` start the command line in a process of its own (``python -m atgraph ...``), so a
result never depends on what the calling program has loaded: the numerical libraries are used the way the command
line sets them up (``atgraph._env``), whatever threads or settings the caller's own copies have.  ``open_run`` and
the methods of ``Run`` only read files.

This module imports nothing numerical; pandas, NumPy and OpenMatrix are imported by the methods that return their
objects.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from . import manifest as _manifest
from .execution import DEFAULT_LEVEL, LEVELS


class Error(Exception):
    """A command that could not do what was asked; the message is the command's own."""


def _cpus(cpus):
    if cpus is None or isinstance(cpus, str):
        return cpus
    return ",".join(str(int(cpu)) for cpu in cpus)


def _options(**values):
    """Command-line options from keyword values: None and False are left out, True is a flag."""
    arguments = []
    for name, value in values.items():
        if value is None or value is False:
            continue
        arguments.append("--" + name.replace("_", "-"))
        if value is not True:
            arguments.append(str(value))
    return arguments


def _model(configs, data):
    if isinstance(configs, (str, Path)):
        configs = [configs]
    arguments = []
    for directory in configs:
        arguments += ["-c", str(directory)]
    return arguments + ["-d", str(data)]


def _call(arguments, quiet, capture=False):
    """Run ``python -m atgraph`` with the arguments; returns (exit status, standard output or None, error text)."""
    stdout = subprocess.PIPE if (quiet or capture) else None
    done = subprocess.run(
        [sys.executable, "-m", "atgraph", *arguments], stdout=stdout, stderr=subprocess.PIPE, text=True
    )
    return done.returncode, done.stdout, (done.stderr or "").strip()


def _message(command, status, error):
    last = error.splitlines()[-1] if error else f"exit status {status}"
    return f"atgraph {command}: {last.removeprefix(f'atgraph {command}: ')}"


class Run:
    """A finished run: its output directory, read on demand."""

    def __init__(self, output):
        self.path = Path(output)
        if not (self.path / _manifest.NAME).is_file():
            raise Error(f"{self.path} holds no {_manifest.NAME}: not the output directory of a finished atgraph run")
        self.manifest = _manifest.read(self.path)

    def __repr__(self):
        households = self.manifest["model"]["households"]
        return f"<atgraph run {str(self.path)!r}: expect {self.level}, {households:,} households>"

    @property
    def level(self):
        """The expectation level of the run: ``off`` or ``stage1`` .. ``stage4``."""
        return self.manifest["command"]["expect"]

    @property
    def files(self):
        """The names of the run's output files, as the manifest records them."""
        return sorted(self.manifest["outputs"])

    def _table_file(self, name):
        files = [f for f in self.files if f.endswith(".csv")]
        for candidate in (name, f"final_{name}.csv"):
            if candidate in files:
                return candidate
        ending = [f for f in files if f.endswith(f"_{name}.csv")]
        if len(ending) == 1:
            return ending[0]
        raise Error(f"no output table {name!r} in {self.path}; there are: {', '.join(files)}")

    def table(self, name):
        """An output table as a pandas DataFrame: ``table("trips")`` reads ``final_trips.csv``.

        With an expectation level on, a table holds what was simulated: the columns of the steps behind the level's
        boundary are absent."""
        import pandas as pd

        return pd.read_csv(self.path / self._table_file(name))

    def _matrix_file(self, file):
        files = [f for f in self.files if f.endswith(".omx")]
        if file not in files:
            raise Error(f"no matrix file {file!r} in {self.path}; there are: {', '.join(files)}")
        return self.path / file

    def matrices(self, file):
        """The matrices of one of the run's matrix files: ``{name: array}``, each zones by zones, rows the origins.

        Trips with ``expect`` off, expected trips with a level on.  ``zones(file)`` gives the zone of each row."""
        import numpy as np
        import openmatrix as omx

        with omx.open_file(str(self._matrix_file(file)), "r") as store:
            return {name: np.array(store[name]) for name in store.list_matrices()}

    def zones(self, file):
        """The zone ids of the rows and columns of a matrix file, in order."""
        import numpy as np
        import openmatrix as omx

        with omx.open_file(str(self._matrix_file(file)), "r") as store:
            names = store.list_mappings()
            if not names:
                raise Error(f"{file} has no zone mapping")
            return np.array(store.map_entries(names[0]))


def open_run(output):
    """The finished run in the output directory ``output``."""
    return Run(output)


def run(
    configs,
    data,
    output,
    expect=DEFAULT_LEVEL,
    *,
    workers=None,
    shards=None,
    seed=None,
    cache_dir=None,
    cpus=None,
    keep_states=False,
    resume=False,
    plain=False,
    quiet=False,
):
    """Run a model, as ``atgraph run`` does, and return the finished ``Run``.

    ``configs``: a configuration directory, or several in order of precedence.  ``expect``: ``off`` or ``stage1`` ..
    ``stage4``.  The other arguments are the command's options of the same names.  The command's progress goes to
    the caller's standard output unless ``quiet``.  Raises ``Error`` when the run fails."""
    if expect not in LEVELS:
        raise Error(f"expect must be one of {', '.join(LEVELS)}, not {expect!r}")
    arguments = ["run", *_model(configs, data), "-o", str(output), "--expect", expect]
    arguments += _options(
        workers=workers,
        shards=shards,
        seed=seed,
        cache_dir=cache_dir,
        cpus=_cpus(cpus),
        keep_states=keep_states,
        resume=resume,
        plain=plain,
    )
    status, _, error = _call(arguments, quiet)
    if status != 0:
        raise Error(_message("run", status, error))
    return Run(output)


def verify(
    configs,
    data,
    work,
    *,
    levels=None,
    activitysim=False,
    reference=None,
    skip_boundary=False,
    workers=None,
    shards=None,
    seed=None,
    cache_dir=None,
    cpus=None,
    quiet=False,
):
    """Verify a model, as ``atgraph verify`` does, and return the report (the content of ``verify_report.json``).

    The report's ``verdict`` is ``PASS``, ``FAIL`` or ``INVALID``; none of them raises.  ``Error`` is raised when the
    verification could not be made."""
    arguments = ["verify", *_model(configs, data), "-w", str(work)]
    if levels is not None:
        arguments += ["--levels", levels if isinstance(levels, str) else ",".join(levels)]
    arguments += _options(
        activitysim=activitysim,
        reference=reference,
        skip_boundary=skip_boundary,
        workers=workers,
        shards=shards,
        seed=seed,
        cache_dir=cache_dir,
        cpus=_cpus(cpus),
    )
    from .verification.run import NAME

    status, _, error = _call(arguments, quiet)
    if status not in (0, 1, 3):
        raise Error(_message("verify", status, error))
    return json.loads((Path(work) / NAME).read_text())


def explain(output, household):
    """One household of a finished run, as ``atgraph explain --json`` prints it: every choice with its alternatives,
    their probabilities and the random number drawn, and for a run with a level what stands behind the boundary.

    The record's ``replay_equals_run`` says whether the replay gave the run's own rows.  ``Error`` is raised when the
    household cannot be explained (it is not in the run, or the run's working records are gone)."""
    status, out, error = _call(
        ["explain", str(output), "--household", str(int(household)), "--json"], True, capture=True
    )
    try:
        return json.loads(out)
    except (TypeError, ValueError):
        raise Error(_message("explain", status, error)) from None
