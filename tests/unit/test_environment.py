"""The test session runs with the numerical settings of a run (atgraph.testing)."""

import os
import sys

import pytest

from atgraph import _env, testing


def test_the_session_has_the_settings_of_a_run():
    if not testing.started_as_command():
        pytest.skip("pytest was not started from the command line: the session is as its starter made it")
    assert not _env.differing(), "pyproject.toml's addopts must load atgraph.testing"
    assert os.environ.get(_env.MARKER) == "1" or not _env.differing()
    assert sys.flags.hash_randomization == 0 or os.environ.get("PYTHONHASHSEED") == "0"


@pytest.mark.parametrize(
    "argv, expected",
    [
        (["/venv/bin/pytest", "tests"], True),
        (["/venv/lib/python3.10/site-packages/pytest/__main__.py", "-q"], True),
        (["py.test"], True),
        (["/opt/editor/run_pytest_script.py"], False),
        (["-c"], False),
    ],
)
def test_pytest_is_restarted_only_when_it_is_the_command(argv, expected):
    assert testing.started_as_command(argv) is expected


def test_a_session_started_without_the_settings_gets_them(tmp_path):
    """pytest started in an environment without the settings runs its tests with them."""
    import subprocess

    (tmp_path / "test_probe.py").write_text(
        "import os, sys\n"
        "def test_probe():\n"
        "    from atgraph import _env\n"
        "    assert not _env.differing()\n"
        "    import numpy\n"
        "    assert os.environ['NPY_DISABLE_CPU_FEATURES'].startswith('AVX512F')\n"
    )
    environment = {k: v for k, v in os.environ.items() if k not in _env.SETTINGS and k != _env.MARKER}
    done = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "atgraph.testing", "-p", "no:cacheprovider", "test_probe.py"],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    assert "1 passed" in done.stdout
