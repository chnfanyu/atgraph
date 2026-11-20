"""The third-party notices: ActivitySim's license word for word, and the list of what is taken from its source."""

import hashlib
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
NOTICES = ROOT / "THIRD_PARTY_NOTICES.md"

# SHA-256 of the text of ActivitySim 1.5.1's LICENSE.txt, stripped of surrounding white space and ended with one
# newline: https://github.com/ActivitySim/activitysim/blob/v1.5.1/LICENSE.txt
ACTIVITYSIM_LICENSE = "fd0061b0d097157c786dfad9e66cd58dde3891d3b096b05c3423bd563c6f734e"

MARK = "# Adapted from ActivitySim 1.5.1: activitysim/core/util.py (BSD-3-Clause)."


def tool():
    spec = importlib.util.spec_from_file_location("make_notices", ROOT / "tools" / "make_notices.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def tree(tmp_path, source, notices=None):
    """A package of one module and its notices, as the tool reads them."""
    package = tmp_path / "src" / "atgraph"
    package.mkdir(parents=True)
    (package / "module.py").write_text(source)
    make = tool()
    (tmp_path / "THIRD_PARTY_NOTICES.md").write_text(notices or f"# Notices\n\n{make.BEGIN}\n{make.END}\n")
    return make


def test_activitysim_license_is_kept_word_for_word():
    after = NOTICES.read_text(encoding="utf-8").split("ActivitySim is distributed under the following license.", 1)[1]
    block = after.split("```", 2)[1].removeprefix("text")
    assert hashlib.sha256((block.strip() + "\n").encode()).hexdigest() == ACTIVITYSIM_LICENSE


def test_the_list_is_what_the_source_marks():
    make = tool()
    text = NOTICES.read_text(encoding="utf-8")
    assert make.written(text) == text
    assert make.marked(), "the package marks what it takes from ActivitySim"


def test_a_marked_definition_missing_from_the_list_is_reported(tmp_path, capsys):
    # A check that cannot fail proves nothing: a mark the notices do not list must be reported, then written.
    make = tree(tmp_path, f'"""A module."""\n\n\n{MARK}\ndef reindex(a, b):\n    return a\n')
    assert make.main(["make_notices", "--check"], root=tmp_path) == 1
    assert "not what the source marks" in capsys.readouterr().out
    assert make.main(["make_notices"], root=tmp_path) == 0
    assert make.main(["make_notices", "--check"], root=tmp_path) == 0
    written = (tmp_path / "THIRD_PARTY_NOTICES.md").read_text()
    assert "- `atgraph/module.py`, from `activitysim/core/util.py`: `reindex`" in written


def test_methods_classes_constants_and_whole_modules_are_named(tmp_path):
    source = (
        '"""A module.\n\nAdapted from ActivitySim 1.5.1: activitysim/core/a.py (BSD-3-Clause).\n"""\n'
        "import os\n\n"
        f"{MARK}\nFIRST = 1\nLAST = 2\n\nOTHER = 3\n\n\n"
        f"{MARK}\nclass Table:\n    def plain(self):\n        return os.sep\n\n"
        f"    {MARK}\n    @property\n    def rows(self):\n        return 0\n"
    )
    make = tree(tmp_path, source)
    assert make.marked(tmp_path) == [
        ("atgraph/module.py", None, "activitysim/core/a.py"),
        ("atgraph/module.py", "constants `FIRST` to `LAST`", "activitysim/core/util.py"),
        ("atgraph/module.py", "class `Table`", "activitysim/core/util.py"),
        ("atgraph/module.py", "`Table.rows`", "activitysim/core/util.py"),
    ]
    assert "- `atgraph/module.py`, from `activitysim/core/a.py`: the module" in make.listing(tmp_path)


def test_a_mark_without_a_definition_or_in_another_form_is_an_error(tmp_path):
    make = tree(tmp_path, f'"""A module."""\n\nimport os\n\n{MARK}\nprint(os.sep)\n')
    with pytest.raises(make.NoticesError, match="not followed by a definition"):
        make.marked(tmp_path)
    (tmp_path / "src" / "atgraph" / "module.py").write_text("# Adapted from ActivitySim, more or less\nX = 1\n")
    with pytest.raises(make.NoticesError, match="not in the form"):
        make.marked(tmp_path)
