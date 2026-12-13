"""The run manifest: what a run was, in one file that can be shared.

``run_manifest.json`` is written next to a run's outputs.  It names the inputs by file name, size and SHA-256, the
model's steps, the seed, the expectation level and what it integrated, the versions of ATGraph and of the numerical
libraries, the numerical settings in force, every output file with its size and SHA-256 (for a matrix file, the
SHA-256 of its content), and the run's times by the system clock.  It holds no absolute path, user name or machine
name, so it can be published with the results.

The format is part of the public interface (``FORMAT``); a change to it is a change of version.
"""

from __future__ import annotations

import hashlib
import json
import platform
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import _env, doctor
from ._version import __version__

FORMAT = "atgraph-run-manifest-v1"
NAME = "run_manifest.json"
CHUNK = 1 << 22


def file_record(path):
    """A file's size and SHA-256.  A matrix file (OMX) gets the SHA-256 of its content instead (``matrix_digest``):
    its bytes also hold the time it was written, so two runs with equal matrices write different bytes."""
    path = Path(path)
    if path.suffix == ".omx":
        return {"bytes": path.stat().st_size, "content_sha256": matrix_digest(path)}
    digest = hashlib.sha256()
    size = 0
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(CHUNK), b""):
            digest.update(block)
            size += len(block)
    return {"bytes": size, "sha256": digest.hexdigest()}


def matrix_digest(path):
    """The SHA-256 of an OMX file's content: every matrix in name order (its name, shape, type and values, row by
    row), then every zone mapping in name order (its name and values)."""
    import h5py
    import numpy as np

    digest = hashlib.sha256()
    with h5py.File(path, "r") as store:
        for group in ("data", "lookup"):
            if group not in store:
                continue
            for name in sorted(store[group]):
                values = np.ascontiguousarray(store[group][name][()])
                digest.update(f"{group}/{name}\0{values.shape}\0{values.dtype.str}\0".encode())
                digest.update(values.tobytes())
    return digest.hexdigest()


def files_record(paths, threads=4):
    """{file name: its record} of several files, hashed in parallel (hashing releases the interpreter lock)."""
    paths = [Path(p) for p in paths]
    with ThreadPoolExecutor(max(1, threads)) as pool:
        records = list(pool.map(file_record, paths))
    return {path.name: record for path, record in zip(paths, records)}


def directory_record(directory):
    """A configuration directory by content: its name, its number of files and one SHA-256 over the sorted
    (relative path, file SHA-256) pairs."""
    directory = Path(directory)
    digest = hashlib.sha256()
    count = 0
    for path in sorted(p for p in directory.rglob("*") if p.is_file()):
        digest.update(path.relative_to(directory).as_posix().encode())
        digest.update(b"\0")
        digest.update(file_record(path)["sha256"].encode())
        digest.update(b"\n")
        count += 1
    return {"directory": directory.name, "files": count, "sha256": digest.hexdigest()}


def environment():
    """The Python and library versions, the platform, the processor and the numerical settings."""
    from .engine import speed

    report = doctor.report(check_clocks=False)
    return {
        "python": report["python"],
        "packages": {name: versions["found"] for name, versions in report["packages"].items()},
        "platform": report["platform"],
        "libc": report["libc"],
        "processor": report["processor"]["name"],
        "logical_cpus": report["processor"]["logical_cpus"],
        "numerical_settings": _env.in_force(),
        "faster_paths": speed.setting(),
        "verified_environment": report["verified_environment"],
        "implementation": platform.python_implementation(),
    }


def build(*, status, started, finished, wall_clock_seconds, command, model, expectation, inputs, outputs, timing):
    return {
        "format": FORMAT,
        "atgraph_version": __version__,
        "status": status,
        "started": started,
        "finished": finished,
        "wall_clock_seconds": wall_clock_seconds,
        "command": command,
        "model": model,
        "expectation": expectation,
        "inputs": inputs,
        "outputs": outputs,
        "environment": environment(),
        "timing": timing,
    }


def write(directory, manifest):
    path = Path(directory) / NAME
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(manifest, indent=1) + "\n")
    temporary.replace(path)
    return path


def read(directory):
    manifest = json.loads((Path(directory) / NAME).read_text())
    if manifest.get("format") != FORMAT:
        raise ValueError(f"{Path(directory) / NAME}: not a manifest of format {FORMAT}")
    return manifest
