#!/usr/bin/env python3
"""Regenerate ``src/atgraph/examples/arc.json`` from an unpacked ActivitySim 1.5.1 distribution.

    python tools/make_example_manifest.py ACTIVITYSIM_DIRECTORY

ACTIVITYSIM_DIRECTORY is the ``activitysim`` package directory of version 1.5.1 (it contains
``examples/prototype_arc`` and ``examples/example_manifest.yaml``).  The manifest lists, for the three
public ARC examples, every configuration file and data file with its size and SHA-256, and where
``atgraph example fetch`` downloads it from.  No file content is copied into this repository.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import yaml

TAG = "v1.5.1"
SOURCE = f"https://raw.githubusercontent.com/ActivitySim/activitysim/{TAG}/activitysim/examples/prototype_arc"
SKIPPED_DIRECTORIES = ("legacy-1.1.3",)
NAMES = {"arc-36": "prototype_arc", "arc-fulton": "prototype_arc_fulton", "arc-full": "prototype_arc_full"}
DESCRIPTIONS = {
    "arc-36": "36 zones, 24,061 households: runs in a few minutes on a laptop",
    "arc-fulton": "Fulton County, 1,296 zones, 415,345 households",
    "arc-full": "the Atlanta region, 5,922 zones, 2,123,743 households: needs a workstation",
}


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main(argv):
    package = Path(argv[1])
    example = package / "examples" / "prototype_arc"
    configs = []
    for path in sorted((example / "configs").rglob("*")):
        relative = path.relative_to(example / "configs")
        if path.is_file() and relative.parts[0] not in SKIPPED_DIRECTORIES:
            configs.append({"path": relative.as_posix(), "size": path.stat().st_size, "sha256": sha256(path)})
    listed = yaml.safe_load((package / "examples" / "example_manifest.yaml").read_text())
    by_name = {entry["name"]: entry for entry in listed}
    examples = {}
    for name, theirs in NAMES.items():
        data = []
        include = by_name[theirs]["include"]
        remote = [item.split() for item in include if isinstance(item, str) and item.startswith("http")]
        if remote:
            for url, target, digest in remote:
                data.append({"path": Path(target).name, "url": url, "sha256": digest})
        else:
            for path in sorted((example / "data").iterdir()):
                data.append(
                    {
                        "path": path.name,
                        "url": f"{SOURCE}/data/{path.name}",
                        "size": path.stat().st_size,
                        "sha256": sha256(path),
                    }
                )
        examples[name] = {"description": DESCRIPTIONS[name], "activitysim_name": theirs, "data": data}
    manifest = {
        "format": "atgraph-example-manifest-v1",
        "activitysim_version": TAG.lstrip("v"),
        "configs_url": f"{SOURCE}/configs",
        "configs": configs,
        "examples": examples,
    }
    out = Path(__file__).resolve().parents[1] / "src" / "atgraph" / "examples" / "arc.json"
    out.write_text(json.dumps(manifest, indent=1) + "\n")
    print(
        f"{out}: {len(configs)} configuration files; "
        + ", ".join(f"{k}: {len(v['data'])} data files" for k, v in examples.items())
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
