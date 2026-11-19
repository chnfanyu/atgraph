#!/usr/bin/env python3
"""The tables of the documentation's compatibility page, written from the source.

    python tools/make_compatibility.py            write docs/user-guide/_compatibility-tables.md
    python tools/make_compatibility.py --check    exit 1 when the file is not what the source gives

Two tables, each from the place that decides the behaviour:

* the keys of settings.yaml that ATGraph uses or ignores, from ``atgraph.model_report`` (the lists behind
  ``atgraph doctor -c``);
* the limits of every step, from the paragraph of the step module's docstring that starts with "Scope:".

The page includes the file, so the documentation cannot say something else than the code.
"""

from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "docs" / "user-guide" / "_compatibility-tables.md"
STEPS = ROOT / "src" / "atgraph" / "engine" / "steps"
OTHER_MODULES = {  # the steps that read no configuration of their own, and their modules
    "write_data_dictionary": "output_tables",
    "track_skim_usage": "track_skim_usage",
    "write_tables": "output_tables",
}


def markdown(text):
    """A docstring paragraph as one Markdown table cell."""
    text = " ".join(text.split())
    text = re.sub(r"``([^`]+)``", r"`\1`", text)
    return text.replace("|", "\\|")


def scope(module):
    doc = ast.get_docstring(ast.parse((STEPS / f"{module}.py").read_text())) or ""
    for paragraph in doc.split("\n\n"):
        if paragraph.startswith("Scope:"):
            return markdown(paragraph[len("Scope:") :])
    return ""


def tables():
    sys.path.insert(0, str(ROOT / "src"))
    from atgraph import model_report

    lines = [
        "<!-- Written by tools/make_compatibility.py from the source. Do not edit: run the tool. -->",
        "",
        "### Keys of settings.yaml",
        "",
        "| Key | | What ATGraph does with it |",
        "|---|---|---|",
    ]
    for key, note in model_report.USED.items():
        lines.append(f"| `{key}` | used | {markdown(note)} |")
    for key, note in model_report.IGNORED.items():
        lines.append(f"| `{key}` | ignored | {markdown(note)} |")
    lines += [
        "",
        "### The steps and their limits",
        "",
        "| Step | Limits, as the step's own documentation states them |",
        "|---|---|",
    ]
    modules = {}
    for step, (module, _) in model_report.MODELS.items():
        modules.setdefault(module, []).append(step)
    for step, module in OTHER_MODULES.items():
        modules.setdefault(module, []).append(step)
    for module, steps in modules.items():
        names = ", ".join(f"`{step}`" for step in steps)
        lines.append(f"| {names} | {scope(module) or 'none stated'} |")
    return "\n".join(lines) + "\n"


def main(argv):
    text = tables()
    if "--check" in argv[1:]:
        if not TARGET.is_file() or TARGET.read_text() != text:
            print(f"make_compatibility: {TARGET.relative_to(ROOT)} is not what the source gives; run the tool")
            return 1
        print(f"make_compatibility: {TARGET.relative_to(ROOT)} is current")
        return 0
    TARGET.write_text(text)
    print(f"make_compatibility: wrote {TARGET.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
