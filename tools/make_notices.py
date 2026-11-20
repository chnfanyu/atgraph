#!/usr/bin/env python3
"""The list of what ATGraph takes from ActivitySim's source, written into the notices from the source's own marks.

    python tools/make_notices.py            write the list into THIRD_PARTY_NOTICES.md
    python tools/make_notices.py --check    exit 1 when the list is not what the source marks

A definition that is copied or adapted from ActivitySim carries a comment on the line above it:

    # Adapted from ActivitySim 1.5.1: activitysim/core/util.py (BSD-3-Clause).

A module adapted as a whole carries the same sentence, without the "#", as a line of its docstring.  The list in
the notices names every marked definition and the ActivitySim file it comes from, so the notices cannot say
something else than the source.  A mark that is not followed by a definition is an error.
"""

from __future__ import annotations

import ast
import io
import re
import sys
import textwrap
import tokenize
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BEGIN, END = "<!-- BEGIN ADAPTED LIST -->", "<!-- END ADAPTED LIST -->"
WIDTH = 105
MARK = re.compile(r"Adapted from ActivitySim 1\.5\.1: (activitysim/[A-Za-z0-9_/]+\.py) \(BSD-3-Clause\)\.")


class NoticesError(Exception):
    pass


def _first_line(node):
    return min([node.lineno] + [decorator.lineno for decorator in getattr(node, "decorator_list", [])])


def _definitions(tree):
    """{first line: text for the list} of the module's functions, classes, methods and top-level constants."""
    found = {}
    body = tree.body
    for index, node in enumerate(body):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            found[_first_line(node)] = f"`{node.name}`"
        elif isinstance(node, ast.ClassDef):
            found[_first_line(node)] = f"class `{node.name}`"
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    found[_first_line(item)] = f"`{node.name}.{item.name}`"
        elif isinstance(node, ast.Assign):
            names = [n.id for target in node.targets for n in ast.walk(target) if isinstance(n, ast.Name)]
            last, end = names[-1], node.end_lineno
            for later in body[index + 1 :]:  # the assignments that follow without a gap belong to the block
                if not isinstance(later, ast.Assign) or later.lineno != end + 1:
                    break
                last = [n.id for target in later.targets for n in ast.walk(target) if isinstance(n, ast.Name)][-1]
                end = later.end_lineno
            found[node.lineno] = f"constant `{names[0]}`" if last == names[0] else f"constants `{names[0]}` to `{last}`"
    return found


def marks_of(path, name):
    """[(what, ActivitySim file)] of one module; ``what`` is None for a module adapted as a whole."""
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    out = []
    whole = MARK.search(ast.get_docstring(tree) or "")
    if whole:
        out.append((None, whole.group(1)))
    lines = source.splitlines()
    definitions = _definitions(tree)
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if token.type != tokenize.COMMENT:
            continue
        match = MARK.fullmatch(token.string.lstrip("# "))
        if not match:
            if "Adapted from ActivitySim" in token.string:
                raise NoticesError(f"{name}:{token.start[0]}: a mark that is not in the form this tool reads")
            continue
        line = token.start[0] + 1
        while line <= len(lines) and (not lines[line - 1].strip() or lines[line - 1].lstrip().startswith("#")):
            line += 1
        if line not in definitions:
            raise NoticesError(f"{name}:{token.start[0]}: the mark is not followed by a definition")
        out.append((definitions[line], match.group(1)))
    return out


def marked(root=ROOT):
    """[(module, what or None, ActivitySim file)] of the package, in the order of the list."""
    package = Path(root) / "src" / "atgraph"
    out = []
    for path in sorted(package.rglob("*.py")):
        name = "atgraph/" + path.relative_to(package).as_posix()
        for what, origin in marks_of(path, name):
            out.append((name, what, origin))
    return out


def listing(root=ROOT):
    """The list: one item for every pair of an ATGraph file and the ActivitySim file it takes from."""
    rows = {}
    for module, what, origin in marked(root):
        rows.setdefault((module, origin), []).append(what)
    lines = []
    for (module, origin), whats in sorted(rows.items()):
        if None in whats:
            if len(whats) > 1:
                raise NoticesError(f"{module}: adapted as a whole and marked definition by definition")
            text = "the module"
        else:
            text = ", ".join(whats)
        item = f"- `{module}`, from `{origin}`: {text}"
        lines.extend(textwrap.wrap(item, WIDTH, subsequent_indent="  ", break_long_words=False, break_on_hyphens=False))
    return "\n".join(lines)


def written(text, root=ROOT):
    """``text`` (the notices) with the list of this source between its two marker lines."""
    if text.count(BEGIN) != 1 or text.count(END) != 1:
        raise NoticesError("the notices must hold the two marker lines of the list, once each")
    head, rest = text.split(BEGIN, 1)
    tail = rest.split(END, 1)[1]
    return f"{head}{BEGIN}\n{listing(root)}\n{END}{tail}"


def main(argv, root=ROOT):
    target = Path(root) / "THIRD_PARTY_NOTICES.md"
    try:
        text = target.read_text(encoding="utf-8")
        new = written(text, root)
    except NoticesError as error:
        print(f"make_notices: {error}")
        return 1
    if "--check" in argv[1:]:
        if new != text:
            print("make_notices: the list in THIRD_PARTY_NOTICES.md is not what the source marks; run the tool")
            return 1
        print("make_notices: THIRD_PARTY_NOTICES.md is current")
        return 0
    target.write_text(new, encoding="utf-8")
    print("make_notices: wrote the list into THIRD_PARTY_NOTICES.md")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
