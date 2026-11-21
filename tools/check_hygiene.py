#!/usr/bin/env python3
"""Repository hygiene: what must never enter this repository.

    python tools/check_hygiene.py [PATH ...]            check files (default: every file git knows or would add)
    python tools/check_hygiene.py --commit-message FILE check one commit message
    python tools/check_hygiene.py --git-log RANGE       check the messages of the commits in RANGE
    python tools/check_hygiene.py --self-test           the checker on planted violations

Rules, each reported as ``path:line:column: rule: what``:

    ascii      every text file is plain ASCII.  The repository is written in English, and typographic
               characters are spelled with their ASCII forms.
    path       no absolute path of a particular machine or user.
    email      no e-mail address.
    worklog    no reference to a private work log (numbered decisions and the like).
    private    none of the private names listed in the file that the environment variable
               ATGRAPH_PRIVATE_NAMES points to.  The list is private and is not part of the repository.
               Without it, or with a list that has no entry, the rule is skipped and the summary says so;
               ``--require-private-list`` makes that an error.  A match is reported by the list's line number
               only.
    data       no data file above a small size: model inputs and outputs do not belong here.
    notebook   no notebook with stored outputs.
    binary     no binary file other than a small image or a small web font of the documentation.
    size       no file above one megabyte.

A commit message is checked without its trailer block (the last paragraph when each of its lines is
``Key: value``): trailers such as ``Signed-off-by`` are metadata and carry addresses by design.

A finding can be waived only in ``tools/hygiene_waivers.txt``, one per line as ``path:rule:text``, where
``text`` must occur on the reported line.  Waivers are read in a review like any other change.

``--self-test`` plants one violation of every rule and requires each to be caught, and a clean file to
pass: a checker that cannot fail proves nothing.  Exit status 0: clean, or the self-test passed.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import unicodedata
from pathlib import Path

DATA_SUFFIXES = {
    ".csv",
    ".tsv",
    ".omx",
    ".h5",
    ".hdf5",
    ".parquet",
    ".feather",
    ".npz",
    ".npy",
    ".pkl",
    ".pickle",
    ".zip",
    ".gz",
    ".tgz",
    ".bz2",
    ".xz",
    ".7z",
    ".mmap",
    ".sqlite",
    ".db",
}
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".gif", ".ico", ".webp"}
DATA_LIMIT = 64 * 1024
IMAGE_LIMIT = 512 * 1024
FONT_SUFFIXES = {".woff2"}
FONT_LIMIT = 64 * 1024
SIZE_LIMIT = 1024 * 1024

# A user's or a machine's own directories.  The classes after the fixed part keep these patterns from
# matching their own source text.
PATH_PATTERNS = [
    re.compile(r"(?<![A-Za-z0-9_.])/(?:home|Users)/[A-Za-z0-9_.-]+"),
    re.compile(r"(?<![A-Za-z0-9_.])/scratch/[A-Za-z0-9_.-]+"),
    re.compile(r"(?<![A-Za-z0-9_.])/mnt/[a-z]/[A-Za-z0-9_.-]+"),
    re.compile(r"(?<![A-Za-z0-9_])[A-Za-z]:\\{1,2}[A-Za-z0-9_.-]+"),
]
EMAIL_PATTERN = re.compile(r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]{2,}@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")
WORKLOG_PATTERNS = [
    re.compile(r"(?<![A-Za-z0-9_-])D-[0-9]{2,3}(?![0-9A-Za-z_-])"),
]


class Finding:
    def __init__(self, path, line, column, rule, what):
        self.path, self.line, self.column, self.rule, self.what = str(path), line, column, rule, what

    def __str__(self):
        return f"{self.path}:{self.line}:{self.column}: {self.rule}: {self.what}"


def load_private_names(path):
    """The private list as compiled patterns with their line numbers: a line is a literal (case-insensitive,
    not inside a longer word) or, after ``re:``, a regular expression.  ``#`` starts a comment."""
    names = []
    for number, raw in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        entry = raw.split("#", 1)[0].strip()
        if not entry:
            continue
        if entry.startswith("re:"):
            pattern = re.compile(entry[3:].strip())
        else:
            pattern = re.compile(r"(?<![A-Za-z0-9])" + re.escape(entry) + r"(?![A-Za-z0-9])", re.IGNORECASE)
        names.append((number, pattern))
    return names


def load_waivers(root):
    waivers = set()
    file = Path(root) / "tools" / "hygiene_waivers.txt"
    if file.is_file():
        for raw in file.read_text(encoding="utf-8").splitlines():
            entry = raw.strip()
            if entry and not entry.startswith("#"):
                parts = entry.split(":", 2)
                if len(parts) == 3:
                    waivers.add(tuple(parts))
    return waivers


def check_text(path, text, private_names, findings):
    """The line rules on one text: a file's content or a commit message."""
    for number, line in enumerate(text.splitlines(), 1):
        for column, char in enumerate(line, 1):
            if ord(char) > 127:
                name = unicodedata.name(char, "an unnamed character")
                findings.append(
                    Finding(path, number, column, "ascii", f"non-ASCII character U+{ord(char):04X} ({name})")
                )
                break
        for pattern in PATH_PATTERNS:
            match = pattern.search(line)
            if match:
                findings.append(
                    Finding(path, number, match.start() + 1, "path", "an absolute path of one machine or user")
                )
                break
        match = EMAIL_PATTERN.search(line)
        if match:
            findings.append(Finding(path, number, match.start() + 1, "email", "an e-mail address"))
        for pattern in WORKLOG_PATTERNS:
            match = pattern.search(line)
            if match:
                findings.append(
                    Finding(path, number, match.start() + 1, "worklog", "a reference to a private work log")
                )
                break
        for list_line, pattern in private_names:
            match = pattern.search(line)
            if match:
                findings.append(
                    Finding(path, number, match.start() + 1, "private", f"private name (list line {list_line})")
                )
                break


def check_file(path, display, private_names, findings):
    path = Path(path)
    size = path.stat().st_size
    suffix = path.suffix.lower()
    if size > SIZE_LIMIT:
        findings.append(Finding(display, 1, 1, "size", f"{size} bytes: no file here needs to be this large"))
    if suffix in DATA_SUFFIXES and size > DATA_LIMIT:
        findings.append(Finding(display, 1, 1, "data", f"a data file of {size} bytes"))
    raw = path.read_bytes()
    try:
        if b"\x00" in raw:
            raise UnicodeDecodeError("utf-8", raw, 0, 1, "NUL byte")
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        if suffix in IMAGE_SUFFIXES and size <= IMAGE_LIMIT:
            return
        if suffix in FONT_SUFFIXES and size <= FONT_LIMIT:
            return
        if suffix in DATA_SUFFIXES and size <= DATA_LIMIT:
            return
        findings.append(Finding(display, 1, 1, "binary", "a binary file that is not a small image or web font"))
        return
    if suffix == ".ipynb":
        try:
            cells = json.loads(text).get("cells", [])
        except (ValueError, AttributeError):
            cells = []
        if any(cell.get("outputs") for cell in cells if isinstance(cell, dict)):
            findings.append(Finding(display, 1, 1, "notebook", "a notebook with stored outputs"))
    check_text(display, text, private_names, findings)


TRAILER_LINE = re.compile(r"^[A-Za-z][A-Za-z0-9-]*: \S")


def without_trailers(message):
    """A commit message without git's comment lines and without its trailer block."""
    lines = [line for line in message.splitlines() if not line.startswith("#")]
    while lines and not lines[-1].strip():
        lines.pop()
    end = len(lines)
    start = end
    while start > 0 and lines[start - 1].strip():
        start -= 1
    if 0 < start < end and all(TRAILER_LINE.match(line) for line in lines[start:end]):
        lines = lines[:start]
    return "\n".join(lines)


def repository_files(root):
    """Every file git tracks or would add (untracked and not ignored), relative to ``root``."""
    out = subprocess.run(
        ["git", "-C", str(root), "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        check=True,
        capture_output=True,
    ).stdout
    return [name for name in out.decode("utf-8").split("\0") if name and (Path(root) / name).is_file()]


def apply_waivers(findings, waivers, root):
    kept = []
    for finding in findings:
        waived = False
        for path, rule, text in waivers:
            if finding.path == path and finding.rule == rule:
                try:
                    line = (Path(root) / path).read_text(encoding="utf-8").splitlines()[finding.line - 1]
                except (OSError, IndexError, UnicodeDecodeError):
                    line = ""
                if text in line:
                    waived = True
                    break
        if not waived:
            kept.append(finding)
    return kept


def private_list(require):
    """(patterns, note): the private names when the list is available.  A list without a single entry counts as
    no list: it would let every file pass."""
    location = os.environ.get("ATGRAPH_PRIVATE_NAMES", "")
    names = load_private_names(location) if location and Path(location).is_file() else []
    if names:
        return names, ""
    why = "names an empty list" if location and Path(location).is_file() else "does not name a readable list"
    if require:
        raise SystemExit(f"check_hygiene: ATGRAPH_PRIVATE_NAMES {why}")
    return [], f"private: SKIPPED (ATGRAPH_PRIVATE_NAMES {why})"


def report(findings, note, what):
    for finding in findings:
        print(finding)
    if note:
        print(note)
    if findings:
        print(f"check_hygiene: {len(findings)} finding(s) in {what}")
        return 1
    print(f"check_hygiene: {what} clean")
    return 0


def self_test():
    """Every rule on a planted violation.  The planted texts are assembled here from pieces, so this file
    itself stays clean."""
    planted = {
        "clean.py": ("x = 1  # an ordinary line with a path like ./data and a ratio a/b\n", None),
        "cjk.py": ("x = '" + chr(0x4E2D) + chr(0x6587) + "'\n", "ascii"),
        "dash.md": ("a long dash " + chr(0x2014) + " here\n", "ascii"),
        "home.py": ("p = '/" + "home" + "/someone/project'\n", "path"),
        "users.md": ("see /" + "Users" + "/someone/Documents\n", "path"),
        "scratch.sh": ("cd /" + "scratch" + "/someone\n", "path"),
        "drive.txt": ("C:" + "\\" + "Users" + "\\someone\n", "path"),
        "mail.md": ("write to someone" + "@" + "example.org\n", "email"),
        "log.md": ("as decided in D" + "-" + "123\n", "worklog"),
        "secret.md": ("the cluster zz" + "privateword is fast\n", "private"),
        "big.csv": ("a,b\n" + "1,2\n" * 30000, "data"),
        "nb.ipynb": (
            json.dumps({"cells": [{"cell_type": "code", "outputs": [{"text": "1"}], "source": []}]}),
            "notebook",
        ),
    }
    failures = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        names_file = tmp / "names.txt"
        names_file.write_text("# planted\nzz" + "privateword\n", encoding="utf-8")
        private_names = load_private_names(names_file)
        (tmp / "blob.bin").write_bytes(b"\x00\x01\x02" * 100)
        (tmp / "small.woff2").write_bytes(b"\x00\x01\x02" * 100)
        (tmp / "large.woff2").write_bytes(b"\x00\x01\x02" * (FONT_LIMIT // 3 + 1))
        cases = {name: rule for name, (_, rule) in planted.items()}
        cases["blob.bin"] = "binary"
        cases["small.woff2"] = None
        cases["large.woff2"] = "binary"
        for name, (text, _) in planted.items():
            (tmp / name).write_text(text, encoding="utf-8")
        for name, rule in sorted(cases.items()):
            findings = []
            check_file(tmp / name, name, private_names, findings)
            rules = sorted({finding.rule for finding in findings})
            wanted = [rule] if rule else []
            if rules != wanted:
                failures.append(f"{name}: expected {wanted}, found {rules}")
        message = []
        check_text(
            "message", "fix the loader " + chr(0x2014) + " see /" + "home" + "/someone\n", private_names, message
        )
        if sorted({finding.rule for finding in message}) != ["ascii", "path"]:
            failures.append("commit message: the planted violations were not both caught")
        trailer = (
            "Fix the loader\n\nIt read the wrong column.\n\nSigned-off-by: Someone <someone" + "@" + "example.org>\n"
        )
        kept = []
        check_text("message", without_trailers(trailer), private_names, kept)
        if kept or "wrong column" not in without_trailers(trailer):
            failures.append("commit message: the trailer block was not set aside, or the body was lost")
        body_mail = "Fix the loader\n\nAsk someone" + "@" + "example.org about it.\n"
        caught = []
        check_text("message", without_trailers(body_mail), private_names, caught)
        if [finding.rule for finding in caught] != ["email"]:
            failures.append("commit message: an address in the body was not caught")
        empty = tmp / "empty.txt"
        empty.write_text("# only a comment\n\n", encoding="utf-8")
        before = os.environ.get("ATGRAPH_PRIVATE_NAMES")
        os.environ["ATGRAPH_PRIVATE_NAMES"] = str(empty)
        try:
            names, note = private_list(require=False)
            if names or "SKIPPED" not in note:
                failures.append("private list: an empty list was taken for a list")
            try:
                private_list(require=True)
                failures.append("private list: an empty list passed --require-private-list")
            except SystemExit:
                pass
        finally:
            if before is None:
                del os.environ["ATGRAPH_PRIVATE_NAMES"]
            else:
                os.environ["ATGRAPH_PRIVATE_NAMES"] = before
    for failure in failures:
        print("self-test FAILED:", failure)
    if failures:
        return 1
    print(f"check_hygiene: self-test passed ({len(cases)} planted files, three commit messages, an empty list)")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description="Repository hygiene checks.")
    parser.add_argument("paths", nargs="*")
    parser.add_argument("--commit-message", metavar="FILE")
    parser.add_argument("--git-log", metavar="RANGE")
    parser.add_argument("--require-private-list", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(argv)
    if args.self_test:
        return self_test()
    root = Path(__file__).resolve().parents[1]
    private_names, note = private_list(args.require_private_list)
    findings = []
    if args.commit_message:
        text = Path(args.commit_message).read_text(encoding="utf-8", errors="replace")
        check_text("commit message", without_trailers(text), private_names, findings)
        return report(findings, note, "the commit message")
    if args.git_log:
        log = subprocess.run(
            ["git", "-C", str(root), "log", "--format=%H%n%B%x00", args.git_log], check=True, capture_output=True
        ).stdout.decode("utf-8", errors="replace")
        count = 0
        for entry in log.split("\0"):
            entry = entry.strip("\n")
            if not entry:
                continue
            commit, _, body = entry.partition("\n")
            check_text(f"commit {commit[:12]}", without_trailers(body), private_names, findings)
            count += 1
        return report(findings, note, f"{count} commit message(s)")
    names = args.paths or repository_files(root)
    for name in names:
        path = Path(name)
        if not path.is_absolute():
            path = root / name if (root / name).exists() else Path(name)
        if path.is_file():
            try:
                display = str(path.resolve().relative_to(root))
            except ValueError:
                display = name
            check_file(path, display, private_names, findings)
    findings = apply_waivers(findings, load_waivers(root), root)
    return report(findings, note, f"{len(names)} file(s)")


if __name__ == "__main__":
    sys.exit(main())
