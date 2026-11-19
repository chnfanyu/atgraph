"""The repository's own checks: the hygiene checker catches what it must, and the version is one string."""

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_hygiene_checker_catches_every_planted_violation():
    done = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "check_hygiene.py"), "--self-test"], capture_output=True, text=True
    )
    assert done.returncode == 0, done.stdout + done.stderr


def test_version_is_a_single_well_formed_string():
    text = (ROOT / "src" / "atgraph" / "_version.py").read_text()
    match = re.fullmatch(r'__version__ = "([0-9]+\.[0-9]+\.[0-9]+(?:\.dev[0-9]+|rc[0-9]+)?)"\n', text)
    assert match, text
    import atgraph

    assert atgraph.__version__ == match.group(1)
