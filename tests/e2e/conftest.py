"""The 36-zone example, fetched once, and the runs the end-to-end tests share."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

WORKERS = "2"
FINGERPRINTS = Path(__file__).with_name("arc36_fingerprints.json")


def atgraph(*arguments):
    return subprocess.run([sys.executable, "-m", "atgraph", *map(str, arguments)], capture_output=True, text=True)


@pytest.fixture(scope="session")
def example(tmp_path_factory):
    from atgraph import examples

    directory = tmp_path_factory.mktemp("arc36") / "example"
    try:
        examples.fetch("arc-36", directory)
    except Exception as error:  # no ActivitySim installed and no network
        pytest.skip(f"the 36-zone example cannot be fetched here: {error}")
    return directory


@pytest.fixture(scope="session")
def run(example, tmp_path_factory):
    """``run(level)``: the output directory of the example's run at a level, made once per session (with its
    working files kept, for the tests that read them).  ``run(level, shards=N)``: the same with another plan."""
    root = tmp_path_factory.mktemp("runs")
    made = {}

    def make(level, shards=None):
        key = (level, shards)
        if key not in made:
            output = root / (level if shards is None else f"{level}_{shards}_shards")
            more = [] if shards is None else ["--shards", shards]
            done = atgraph(
                "run",
                "-c",
                example / "overlay",
                "-c",
                example / "configs",
                "-d",
                example / "data",
                "-o",
                output,
                "--expect",
                level,
                "--workers",
                WORKERS,
                "--cache-dir",
                root / "skims",
                "--keep-states",
                *more,
            )
            assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-4000:]
            made[key] = output
        return made[key]

    return make


@pytest.fixture(scope="session")
def fingerprints():
    return json.loads(FINGERPRINTS.read_text())


def _need(condition, reason):
    """Skip the test when ``condition`` does not hold; fail it where the checks must be complete
    (ATGRAPH_REQUIRE_VERIFIED=1, as tools/ci.sh sets it for the installed wheel)."""
    if not condition:
        if os.environ.get("ATGRAPH_REQUIRE_VERIFIED") == "1":
            pytest.fail(reason)
        pytest.skip(reason)


@pytest.fixture(scope="session")
def verified_environment():
    """The fingerprints are the outputs of the verified environments: only there can they be compared."""
    from atgraph import doctor

    report = doctor.report(check_clocks=False)
    _need(report["verified_environment"], "not a verified environment: " + "; ".join(report["why_not"]))


@pytest.fixture(scope="session")
def run_settings():
    """A test that computes in this process and compares bits with a run needs the run's numerical settings here."""
    from atgraph import _env

    missing = sorted(_env.differing())
    _need(
        not missing,
        f"the numerical settings of a run are not in force in this process ({', '.join(missing)}): "
        "start pytest from the command line",
    )
