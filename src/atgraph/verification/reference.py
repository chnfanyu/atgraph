"""ActivitySim itself, run as the reference of a comparison.

    python -m atgraph.verification.reference run -c CONFIGS [-c MORE ...] -d DATA -o OUTPUT

The arguments are ActivitySim's own; they are passed on to its command line unchanged.  ``atgraph verify`` starts
this module in a process of its own, so ActivitySim is never imported into ATGraph.

The reference is the installed ActivitySim 1.5.1, with one keyword argument added in memory.  The trip scheduling
component of that version reads its tour preprocessor under the setting name ``preprocessor``, while its settings
name it ``PREPROCESSOR``; the specification of the prototype_arc example needs the columns that preprocessor makes
(``main_leg_fft`` among them).  The component's source is read, the keyword ``preprocessor_setting_name="PREPROCESSOR"``
is added to its one call of ``annotate_preprocessors`` that has no such keyword, and the result is loaded in place of
the module.  Nothing on disk is changed, and the change is refused unless the source has exactly that one call.

``start`` is what the rest of ATGraph calls: it runs this module in a subprocess with the numerical settings of
``atgraph._env`` and returns the process's exit status and its peak memory.

ActivitySim runs here as one process, and holds every table of the model in it: the reference run needs far more
memory than a worker of ATGraph does.  ``failure`` words what is known when it does not end well.
"""

from __future__ import annotations

import ast
import os
import subprocess
import sys
from pathlib import Path

VERSION = "1.5.1"
COMPONENT = "activitysim.abm.models.trip_scheduling_choice"
CALL, KEYWORD, VALUE = "annotate_preprocessors", "preprocessor_setting_name", "PREPROCESSOR"


def available():
    """The installed ActivitySim's version, or None when it is not installed (found without importing it)."""
    from importlib import metadata

    try:
        return metadata.version("activitysim")
    except metadata.PackageNotFoundError:
        return None


# the libraries ActivitySim computes with, beyond those the run manifest lists for ATGraph itself
LIBRARIES = ("activitysim", "sharrow", "xarray", "scipy", "pydantic", "pandera", "dask", "sparse", "scikit-learn")


def libraries():
    """{name: version} of ActivitySim and the libraries it brings, as installed here (found without importing)."""
    from importlib import metadata

    found = {}
    for name in LIBRARIES:
        try:
            found[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return found


def start(configs, data, output, log_file, environment=None):
    """Run the reference in a subprocess: ActivitySim on ``configs`` (in precedence order) and ``data`` into
    ``output``; its console output goes to ``log_file``.  Returns the exit status (negative: the number of the
    signal that stopped the process) and the peak resident memory of the process, in bytes."""
    from .. import _env

    command = [sys.executable, "-m", "atgraph.verification.reference", "run"]
    for directory in configs:
        command += ["-c", str(directory)]
    command += ["-d", str(data), "-o", str(output)]
    env = dict(os.environ if environment is None else environment)
    env.update(_env.SETTINGS)
    Path(output).mkdir(parents=True, exist_ok=True)
    with open(log_file, "w") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env)
        _, status, usage = os.wait4(process.pid, 0)
    process.returncode = os.waitstatus_to_exitcode(status)
    unit = 1 if sys.platform == "darwin" else 1024  # ru_maxrss: bytes on macOS, kilobytes on Linux
    return process.returncode, usage.ru_maxrss * unit


def failure(status, peak_memory_bytes, log_file):
    """What to tell the user about a reference run that ended with ``status``."""
    gigabytes = peak_memory_bytes / 2**30
    if status == -9:
        return (
            f"ActivitySim's run was killed by the system after reaching {gigabytes:.1f} GB of memory, most likely "
            f"because the machine had no more to give. ActivitySim runs here as one process and needs far more "
            f"memory than ATGraph's own runs. Everything else is kept: run the command again without --activitysim "
            f"for the other comparisons, or as it is on a machine with more memory. Its log: {log_file}"
        )
    if status < 0:
        return f"ActivitySim's run was stopped by signal {-status}: see {log_file}"
    return f"ActivitySim's run ended with status {status}: see {log_file}"


def with_keyword(source, name):
    """The component's syntax tree with the keyword added to its one call that lacks it."""
    tree = ast.parse(source, name)
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and getattr(node.func, "attr", getattr(node.func, "id", "")) == CALL
        and not any(keyword.arg == KEYWORD for keyword in node.keywords)
    ]
    if len(calls) != 1:
        raise SystemExit(f"{name}: {len(calls)} calls of {CALL} without {KEYWORD}; expected one")
    calls[0].keywords.append(ast.keyword(arg=KEYWORD, value=ast.Constant(VALUE)))
    return ast.fix_missing_locations(tree)


def _load_component():
    """The trip scheduling component with the keyword added, registered under its own name before ActivitySim's
    models are imported."""
    import importlib.machinery
    import types

    import activitysim

    if activitysim.__version__ != VERSION:
        raise SystemExit(f"the reference is ActivitySim {VERSION}; the installed version is {activitysim.__version__}")
    path = Path(activitysim.__file__).parent.joinpath(*COMPONENT.split(".")[1:]).with_suffix(".py")
    tree = with_keyword(path.read_text(), str(path))
    module = types.ModuleType(COMPONENT)
    module.__file__ = str(path)
    module.__package__ = COMPONENT.rpartition(".")[0]
    module.__spec__ = importlib.machinery.ModuleSpec(COMPONENT, loader=None, origin=str(path))
    sys.modules[COMPONENT] = module
    exec(compile(tree, str(path), "exec"), module.__dict__)
    return module


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    module = _load_component()

    import activitysim
    import activitysim.abm.models as models
    from activitysim.cli.main import main as activitysim_main

    if models.trip_scheduling_choice is not module:
        raise SystemExit("the trip scheduling component in use is not the one loaded here")
    print(f"activitysim {activitysim.__version__}; {COMPONENT}: {KEYWORD}={VALUE!r} added in memory", flush=True)
    sys.argv = ["activitysim", *argv]
    return activitysim_main()


if __name__ == "__main__":
    sys.exit(main())
