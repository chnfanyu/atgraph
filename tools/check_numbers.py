#!/usr/bin/env python3
"""Every measured number of the documentation and the README comes from docs/numbers.json.

    python tools/check_numbers.py              check
    python tools/check_numbers.py --write      put the file's texts into the README's marked places
    python tools/check_numbers.py --release    also fail when an entry is still to be measured

The documentation pages write a number as ``{{ name }}`` (a substitution the build fills in from the file).  The
README is read as it is on a repository's front page, so it carries the text itself, between two markers:

    <!--n:name-->text<!--/n-->

Checked: every name used exists in the file; every marked text in the README is the file's text for its name; an
entry marked ``pending`` (not measured yet) is reported, and fails the check with ``--release``.  Entries that
nothing uses are listed; an entry a figure's tool reads by its name (``FIGURE_TOOLS``) counts as used.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NUMBERS = ROOT / "docs" / "numbers.json"
SUBSTITUTION = re.compile(r"\{\{\s*([A-Za-z_][A-Za-z_0-9]*)\s*\}\}")
MARKED = re.compile(r"<!--n:([A-Za-z_][A-Za-z_0-9]*)-->(.*?)<!--/n-->", re.S)
QUOTED = re.compile(r"\"([a-z][a-z_0-9]*)\"|\{([a-z][a-z_0-9]*)\}")
FIGURE_TOOLS = ("make_front_page.py",)


def main(argv):
    numbers = json.loads(NUMBERS.read_text())["numbers"]
    problems, used = [], set()
    for page in sorted((ROOT / "docs").rglob("*.md")):
        if "_build" in page.parts:
            continue
        for name in SUBSTITUTION.findall(page.read_text()):
            used.add(name)
            if name not in numbers:
                problems.append(f"{page.relative_to(ROOT)}: {{{{ {name} }}}} is not in docs/numbers.json")
    readme = ROOT / "README.md"
    text = readme.read_text()

    def fill(match):
        name, shown = match.group(1), match.group(2)
        used.add(name)
        if name not in numbers:
            problems.append(f"README.md: the marked number {name} is not in docs/numbers.json")
            return match.group(0)
        if shown != numbers[name]["text"] and "--write" not in argv[1:]:
            problems.append(f"README.md: {name} reads {shown!r}; docs/numbers.json has {numbers[name]['text']!r}")
        return f"<!--n:{name}-->{numbers[name]['text']}<!--/n-->"

    filled = MARKED.sub(fill, text)
    # the figures' tools read some entries themselves: a name they quote counts as used, and must exist
    for tool in FIGURE_TOOLS:
        source = (ROOT / "tools" / tool).read_text()
        for quoted, placeholder in QUOTED.findall(source):
            name = quoted or placeholder
            if name in numbers:
                used.add(name)
    if "--write" in argv[1:] and filled != text:
        readme.write_text(filled)
        print("check_numbers: README.md updated")
    pending = sorted(name for name in used if numbers.get(name, {}).get("pending"))
    if pending:
        line = f"check_numbers: still to be measured: {', '.join(pending)}"
        if "--release" in argv[1:]:
            problems.append(line.removeprefix("check_numbers: "))
        else:
            print(line)
    unused = sorted(set(numbers) - used)
    if unused:
        print(f"check_numbers: in the file and used nowhere: {', '.join(unused)}")
    for problem in problems:
        print(f"check_numbers: {problem}")
    if problems:
        return 1
    print(f"check_numbers: {len(used)} numbers, each from docs/numbers.json")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
