#!/usr/bin/env python3
"""The fingerprints of the 36-zone example's runs, for the end-to-end tests.

    python tools/make_fingerprints.py OUTPUT [OUTPUT ...] > tests/e2e/arc36_fingerprints.json

Each argument is the output directory of a finished run of the example (``atgraph run``), made in a verified
environment.  The fingerprints are the runs' own manifests: the inputs, every output file's size and SHA-256 (of a
matrix file, the SHA-256 of its content), and what the level integrated.  They change only when results change, and
then the change is reviewed like any other.

Runs of the same level under several Python versions may be given.  The first is the level's record; a later one
must agree with it in every file but the ones known to follow the Python version (``FOLLOWS_PYTHON``), which are
recorded under that version.
"""

import json
import sys
from pathlib import Path

# skim_usage.txt lists the skims in the order of a Python set, as ActivitySim writes it; the order of a set of
# strings is not the same in every Python version.
FOLLOWS_PYTHON = ("skim_usage.txt",)


def content(record):
    """What of a file's record is compared: a matrix file's bytes also hold when and how the file was written, so
    only its content counts."""
    return {"content_sha256": record["content_sha256"]} if "content_sha256" in record else record


def python_key(version):
    major, minor = version.split(".")[:2]
    return f"py{major}{minor}"


def main(argv):
    out = {"example": "arc-36"}
    for directory in argv[1:]:
        manifest = json.loads((Path(directory) / "run_manifest.json").read_text())
        if not manifest["environment"]["verified_environment"]:
            raise SystemExit(f"{directory}: not made in a verified environment")
        inputs = out.setdefault("inputs", manifest["inputs"])
        if manifest["inputs"] != inputs:
            raise SystemExit(f"{directory}: other inputs than the first run's")
        level = manifest["command"]["expect"]
        made = {
            "atgraph": manifest["atgraph_version"],
            "python": manifest["environment"]["python"],
            "packages": manifest["environment"]["packages"],
            "shards": manifest["command"]["shards"],
            "seed": manifest["command"]["seed"],
        }
        if level not in out:
            out[level] = {"outputs": manifest["outputs"]}
            if level != "off":
                out[level]["expectation"] = manifest["expectation"]
            out.setdefault("made_with", {})[level] = made
            continue
        first = out[level]
        if level != "off" and manifest["expectation"] != first["expectation"]:
            raise SystemExit(f"{directory}: the level integrated something else than in the first run of {level}")
        if set(manifest["outputs"]) != set(first["outputs"]):
            raise SystemExit(f"{directory}: other output files than the first run of {level}")
        differing = {
            name: record
            for name, record in manifest["outputs"].items()
            if content(record) != content(first["outputs"][name])
        }
        unexpected = sorted(set(differing) - set(FOLLOWS_PYTHON))
        if unexpected:
            raise SystemExit(f"{directory}: differs from the first run of {level} in {', '.join(unexpected)}")
        key = python_key(made["python"])
        first.setdefault("by_python", {})[key] = differing
        out["made_with"].setdefault(f"{level}, {key}", made)
    json.dump(out, sys.stdout, indent=1)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
