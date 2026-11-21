#!/usr/bin/env python3
"""The command-line reference of the documentation, written from the commands' own help.

    python tools/make_cli_reference.py            write docs/reference/cli-help/*.txt
    python tools/make_cli_reference.py --check    exit 1 when a file is not what the commands print

One file per command: the text of ``atgraph COMMAND --help`` at a fixed width.  The reference page includes the
files, so it cannot describe an option the command does not have.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "docs" / "reference" / "cli-help"
WIDTH = "100"


def helps():
    os.environ["COLUMNS"] = WIDTH
    sys.path.insert(0, str(ROOT / "src"))
    from atgraph import cli

    parser = cli.build_parser()
    texts = {"atgraph": parser.format_help()}
    commands = next(action for action in parser._actions if action.dest == "command")
    for name in cli.COMMANDS:
        sub = commands.choices[name]
        texts[name] = sub.format_help()
        nested = [action for action in sub._actions if hasattr(action, "choices") and isinstance(action.choices, dict)]
        for action in nested:
            for inner, inner_parser in action.choices.items():
                texts[f"{name}-{inner}"] = inner_parser.format_help()
    return texts


def main(argv):
    texts = helps()
    check = "--check" in argv[1:]
    stale = []
    if not check:
        TARGET.mkdir(parents=True, exist_ok=True)
    for name, text in texts.items():
        path = TARGET / f"{name}.txt"
        if check:
            if not path.is_file() or path.read_text() != text:
                stale.append(path.name)
        else:
            path.write_text(text)
    extra = sorted(p.name for p in TARGET.glob("*.txt") if p.stem not in texts) if TARGET.is_dir() else []
    if check:
        if stale or extra:
            print(f"make_cli_reference: not current: {', '.join(stale + extra)}; run the tool")
            return 1
        print(f"make_cli_reference: {len(texts)} files current")
        return 0
    for name in extra:
        (TARGET / name).unlink()
    print(f"make_cli_reference: wrote {len(texts)} files to {TARGET.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
