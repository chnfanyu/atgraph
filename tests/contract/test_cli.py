"""The command line as a contract: the commands, their arguments, their exit statuses."""

import json
import subprocess
import sys

import pytest

COMMANDS = ("run", "verify", "explain", "example", "doctor")


def atgraph(*arguments, cwd=None):
    return subprocess.run([sys.executable, "-m", "atgraph", *arguments], capture_output=True, text=True, cwd=cwd)


def test_version():
    import atgraph as package

    done = atgraph("--version")
    assert done.returncode == 0
    assert done.stdout.strip() == f"atgraph {package.__version__}"


def test_help_names_the_five_commands():
    done = atgraph("--help")
    assert done.returncode == 0
    for command in COMMANDS:
        assert command in done.stdout


def test_no_command_prints_the_help_and_fails():
    done = atgraph()
    assert done.returncode == 2
    assert "usage" in done.stdout.lower()


@pytest.mark.parametrize("command", COMMANDS)
def test_every_command_has_help(command):
    done = atgraph(command, "--help")
    assert done.returncode == 0, done.stderr
    assert "usage: atgraph " + command in done.stdout


def test_run_takes_the_arguments_of_activitysim_and_the_levels():
    text = atgraph("run", "--help").stdout
    for argument in ("-c DIR", "-d DIR", "-o DIR", "--expect", "--workers", "--seed", "--resume"):
        assert argument in text
    assert "{off,stage1,stage2,stage3,stage4,stage5,stage6}" in text
    assert "default: stage3" in text


def test_run_refuses_inputs_that_are_not_there(tmp_path):
    done = atgraph("run", "-c", "no_configs", "-d", "no_data", "-o", "out", cwd=tmp_path)
    assert done.returncode == 1
    assert "not a directory" in done.stderr
    assert not (tmp_path / "out" / "run_manifest.json").exists()


def test_explain_refuses_a_directory_that_is_not_a_run(tmp_path):
    done = atgraph("explain", str(tmp_path), "--household", "1")
    assert done.returncode == 1
    assert "not the output directory" in done.stderr


def test_doctor_reports_as_json():
    done = atgraph("doctor", "--json")
    assert done.returncode in (0, 1), done.stderr
    report = json.loads(done.stdout)
    for key in ("python", "packages", "platform", "processor", "verified_environment"):
        assert key in report


def test_example_lists_the_examples():
    done = atgraph("example", "list")
    assert done.returncode == 0
    for name in ("arc-36", "arc-fulton", "arc-full"):
        assert name in done.stdout


def test_a_reference_run_that_fails_reports_its_status_and_memory(tmp_path):
    from atgraph.verification import reference

    status, peak = reference.start([tmp_path / "configs"], tmp_path / "data", tmp_path / "out", tmp_path / "log.txt")
    assert status != 0 and peak > 0
    assert (tmp_path / "log.txt").stat().st_size > 0
    assert "status 1" in reference.failure(1, peak, "log.txt")
    assert "signal 15" in reference.failure(-15, peak, "log.txt")
    killed = reference.failure(-9, 6 * 2**30, "log.txt")
    assert "6.0 GiB" in killed and "without --activitysim" in killed


def test_the_python_interface_exports():
    import atgraph

    assert set(atgraph.__all__) == {"Error", "Run", "__version__", "explain", "open_run", "run", "verify"}
    assert issubclass(atgraph.Error, Exception)


def test_the_python_interface_passes_its_arguments_to_the_command_line():
    from atgraph import api

    assert api._model("configs", "data") == ["-c", "configs", "-d", "data"]
    assert api._model(["overlay", "configs"], "data") == ["-c", "overlay", "-c", "configs", "-d", "data"]
    options = api._options(workers=4, shards=None, cache_dir="skims", keep_states=True, resume=False, plain=True)
    assert options == ["--workers", "4", "--cache-dir", "skims", "--keep-states", "--plain"]
    assert api._cpus(None) is None and api._cpus("0-3") == "0-3" and api._cpus([0, 2, 4]) == "0,2,4"


def test_the_python_interface_reports_failures_as_errors(tmp_path):
    import atgraph

    with pytest.raises(atgraph.Error, match="expect must be one of"):
        atgraph.run("configs", "data", tmp_path / "out", expect="stage9")
    with pytest.raises(atgraph.Error, match="run_manifest.json"):
        atgraph.open_run(tmp_path)
    with pytest.raises(atgraph.Error, match="atgraph run"):
        atgraph.run(tmp_path / "no_configs", tmp_path / "no_data", tmp_path / "out", quiet=True)
    with pytest.raises(atgraph.Error, match="atgraph explain"):
        atgraph.explain(tmp_path, household=1)
