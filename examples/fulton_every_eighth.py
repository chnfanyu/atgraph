#!/usr/bin/env python3
"""The Fulton County example with every eighth household: the subset of the documentation's validation page.

    atgraph example fetch arc-fulton fulton
    python fulton_every_eighth.py fulton

writes two files into the example's directory:

    fulton/data/hh_ids_every_eighth.csv     every eighth household id of households.csv, in the file's order
    fulton/overlay_every_eighth/settings.yaml
                                            hh_ids naming that file, and shadow pricing on

and prints the commands to run.  The households are named with ``hh_ids``, ActivitySim's own setting for running a
list of households, so ActivitySim and ATGraph run the same ones.
"""

import csv
import sys
from pathlib import Path

EVERY = 8
IDS = "hh_ids_every_eighth.csv"
SETTINGS = f"""\
# Layered over the example: name this directory first with -c.
inherit_settings: True

# Every eighth household of the input table.
hh_ids: {IDS}

# Shadow pricing of the school and workplace location models.
use_shadow_pricing: True
"""


def main(argv):
    if len(argv) != 2:
        print(__doc__)
        return 2
    example = Path(argv[1])
    households = example / "data" / "households.csv"
    if not households.is_file():
        print(f"{households} is missing: fetch the example first (atgraph example fetch arc-fulton {example})")
        return 1
    with open(households, newline="") as source:
        ids = [row["household_id"] for row in csv.DictReader(source)]
    chosen = ids[::EVERY]
    with open(example / "data" / IDS, "w", newline="") as target:
        target.write("household_id\n")
        target.writelines(f"{household}\n" for household in chosen)
    overlay = example / "overlay_every_eighth"
    overlay.mkdir(exist_ok=True)
    (overlay / "settings.yaml").write_text(SETTINGS)
    model = f"-c {overlay} -c {example}/overlay -c {example}/configs -d {example}/data"
    print(f"{len(chosen):,} of {len(ids):,} households")
    print()
    print(f"  atgraph run {model} -o {example}/output")
    print(f"  atgraph verify {model} -w {example}/work --activitysim")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
