#!/usr/bin/env python3
"""The fingerprints of the 36-zone example's runs, for the end-to-end tests.

    python tools/make_fingerprints.py OFF_OUTPUT STAGE3_OUTPUT [...] > tests/e2e/arc36_fingerprints.json

Each argument is the output directory of a finished run of the example (``atgraph run``), made in a verified
environment.  The fingerprints are the runs' own manifests: the inputs, every output file's size and SHA-256 (a
matrix file's content SHA-256), and what the level integrated.  They change only when results change, and then the
change is reviewed like any other.
"""

import json
import sys
from pathlib import Path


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
        out[level] = {"outputs": manifest["outputs"]}
        if level != "off":
            out[level]["expectation"] = manifest["expectation"]
        out.setdefault("made_with", {})[level] = {
            "atgraph": manifest["atgraph_version"],
            "python": manifest["environment"]["python"],
            "packages": manifest["environment"]["packages"],
            "shards": manifest["command"]["shards"],
            "seed": manifest["command"]["seed"],
        }
    json.dump(out, sys.stdout, indent=1)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
