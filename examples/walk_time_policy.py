#!/usr/bin/env python3
"""A policy to compare with the base model: walking time counts for less in the mode choice of trips.

    atgraph example fetch arc-36 arc36
    python walk_time_policy.py arc36 [FACTOR]

writes one file into the example's directory:

    arc36/overlay_walk_time/trip_mode_choice_coeffs.csv
                    the model's file with its two walking-time coefficients (c_walkTimeShort, c_walkTimeLong)
                    multiplied by FACTOR (default 0.9) for every tour purpose; every other line as it is

and prints the commands of the two runs.  A configuration directory named first with ``-c`` has precedence, so the
policy is the base model with that one file replaced.  Run the two with the same seed: every traveller then has
the same random numbers in both, and what differs between the outputs is the policy's effect.
"""

import sys
from decimal import Decimal
from pathlib import Path

NAME = "trip_mode_choice_coeffs.csv"
ROWS = ("c_walkTimeShort", "c_walkTimeLong")


def scaled(text, factor):
    """The coefficient file ``text`` with the cells of ``ROWS`` multiplied by ``factor``, as decimal text."""
    lines = text.splitlines(keepends=True)
    found = []
    for number, line in enumerate(lines):
        body = line.rstrip("\r\n")
        fields = body.split(",")
        if fields[0] not in ROWS:
            continue
        found.append(fields[0])
        fields[1:] = [format(Decimal(value) * factor, "f") for value in fields[1:]]
        lines[number] = ",".join(fields) + line[len(body) :]
    if tuple(found) != ROWS:
        raise SystemExit(f"{NAME}: expected the rows {', '.join(ROWS)} once each, found {found}")
    return "".join(lines)


def main(argv):
    if len(argv) not in (2, 3):
        print(__doc__)
        return 2
    example = Path(argv[1])
    factor = Decimal(argv[2]) if len(argv) == 3 else Decimal("0.9")
    source = example / "configs" / NAME
    if not source.is_file():
        print(f"{source} is missing: fetch an example first (atgraph example fetch arc-36 {example})")
        return 1
    overlay = example / "overlay_walk_time"
    overlay.mkdir(exist_ok=True)
    (overlay / NAME).write_text(scaled(source.read_text(), factor))
    base = f"-c {example}/overlay -c {example}/configs -d {example}/data"
    print(f"{overlay / NAME}: {' and '.join(ROWS)} times {factor}")
    print()
    print(f"  atgraph run {base} -o {example}/base --seed 1")
    print(f"  atgraph run -c {overlay} {base} -o {example}/policy --seed 1")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
