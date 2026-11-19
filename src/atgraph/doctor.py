"""The environment a run would have, compared with the environments the results were verified in.

``report`` gathers the facts; ``atgraph doctor`` prints them.  A run's results are reproducible bit for
bit in a verified environment (``verified.json``: the Python version and the versions of the numerical
libraries, on Linux x86-64).  Elsewhere the run still works, and its choices may differ in rare cases
where a random number lies within floating-point rounding of a decision boundary.

The clock check is here because run times are quoted: on some virtualized systems the monotonic clock
that timers read runs slower than real time.  ATGraph times its runs with the system clock, and this
check tells the user when other timers on the machine cannot be trusted.
"""

from __future__ import annotations

import importlib.metadata
import json
import os
import platform
import sys
import time
from pathlib import Path

from . import _env
from ._version import __version__

CLOCK_TOLERANCE = 0.005


def verified_environments():
    return json.loads((Path(__file__).resolve().parent / "verified.json").read_text())


def packages(names):
    found = {}
    for name in names:
        try:
            found[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            found[name] = None
    return found


def processor():
    """The processor's name, its logical CPUs and whether it has AVX2 and AVX-512 (Linux: /proc/cpuinfo)."""
    name, flags = platform.processor() or "unknown", set()
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            key, _, value = line.partition(":")
            if key.strip() == "model name" and name in ("", "unknown", platform.machine()):
                name = value.strip()
            elif key.strip() == "flags" and not flags:
                flags = set(value.split())
    except OSError:
        pass
    return {"name": name, "logical_cpus": os.cpu_count(), "avx2": "avx2" in flags, "avx512": "avx512f" in flags}


def memory_gibibytes():
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                return round(int(line.split()[1]) / 1024 / 1024, 1)
    except (OSError, ValueError, IndexError):
        pass
    return None


def clocks(seconds=2.0):
    """The monotonic clock against the raw monotonic clock and the system clock over a short sleep.

    Returns the three elapsed times and ``ok``: whether the monotonic clock is within 0.5% of the raw one.
    """
    raw_id = getattr(time, "CLOCK_MONOTONIC_RAW", None)

    def read():
        return time.time(), time.monotonic(), time.clock_gettime(raw_id) if raw_id is not None else None

    start = read()
    time.sleep(seconds)
    end = read()
    system, monotonic = end[0] - start[0], end[1] - start[1]
    raw = end[2] - start[2] if raw_id is not None else None
    reference = raw if raw is not None else system
    ratio = monotonic / reference if reference else None
    return {
        "system_seconds": round(system, 4),
        "monotonic_seconds": round(monotonic, 4),
        "raw_seconds": None if raw is None else round(raw, 4),
        "monotonic_over_reference": None if ratio is None else round(ratio, 4),
        "ok": ratio is not None and abs(ratio - 1.0) <= CLOCK_TOLERANCE,
    }


def report(check_clocks=True):
    verified = verified_environments()
    key = f"py{sys.version_info[0]}{sys.version_info[1]}"
    environment = verified["environments"].get(key)
    names = sorted({name for env in verified["environments"].values() for name in env["packages"]})
    found = packages(names)
    wanted = environment["packages"] if environment else {}
    mismatched = sorted(name for name in wanted if found.get(name) != wanted[name])
    settings = _env.differing()
    on_linux = sys.platform.startswith("linux") and platform.machine() in ("x86_64", "AMD64")
    result = {
        "atgraph": __version__,
        "python": platform.python_version(),
        "platform": f"{platform.system()} {platform.machine()}",
        "libc": " ".join(platform.libc_ver()).strip() or None,
        "processor": processor(),
        "memory_gib": memory_gibibytes(),
        "packages": {name: {"found": found.get(name), "verified": wanted.get(name)} for name in names},
        "numerical_settings": {"in_force": not settings, "differing": {k: list(v) for k, v in settings.items()}},
        "verified_environment": bool(environment) and not mismatched and not settings and on_linux,
        "why_not": (
            ([] if environment else [f"Python {platform.python_version()} is not a verified version"])
            + [f"{name} {found.get(name)} (verified: {wanted[name]})" for name in mismatched]
            + ([] if not settings else ["numerical settings not in force: " + ", ".join(sorted(settings))])
            + ([] if on_linux else [f"{platform.system()} {platform.machine()} is not a verified platform"])
        ),
    }
    if check_clocks:
        result["clocks"] = clocks()
    return result
