"""The 36-zone example end to end: the runs, their fingerprints, and one household explained.

The fingerprints (``arc36_fingerprints.json``, made by ``tools/make_fingerprints.py``) are the outputs of the
verified environments.  In such an environment every output file must have its fingerprint; elsewhere the runs must
still complete and be consistent, and the fingerprint tests are skipped.
"""

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest
from conftest import WORKERS

pytestmark = pytest.mark.e2e

# Every level has its fingerprints: a change to one level must not pass unseen because another is unchanged.
# stage5 and stage6 take every mode of every tour in turn and run far longer than the other levels: their runs are
# made when ATGRAPH_E2E_WORLDS=1 (a release's checks set it) and skipped otherwise.
WORLDS = pytest.mark.skipif(
    os.environ.get("ATGRAPH_E2E_WORLDS") != "1",
    reason="stage5 and stage6 run far longer than the other levels: set ATGRAPH_E2E_WORLDS=1 to run them",
)
LEVELS = [
    "off",
    "stage1",
    "stage2",
    "stage3",
    "stage4",
    pytest.param("stage5", marks=WORLDS),
    pytest.param("stage6", marks=WORLDS),
]


def manifest_of(output):
    return json.loads((output / "run_manifest.json").read_text())


@pytest.mark.parametrize("level", LEVELS)
def test_a_run_writes_what_activitysim_writes(run, level):
    output = run(level)
    names = {p.name for p in output.iterdir() if p.is_file()}
    tables = {
        "final_accessibility.csv",
        "final_checkpoints.csv",
        "final_households.csv",
        "final_joint_tour_participants.csv",
        "final_land_use.csv",
        "final_persons.csv",
        "final_tours.csv",
        "final_trips.csv",
    }
    matrices = {f"trips_{period}.omx" for period in ("ea", "am", "md", "pm", "ev")}
    assert tables | matrices | {"data_dict.csv", "data_dict.txt", "skim_usage.txt", "run_manifest.json"} == names
    manifest = manifest_of(output)
    assert manifest["status"] == "completed"
    assert manifest["command"]["expect"] == level
    assert set(manifest["outputs"]) == names - {"run_manifest.json"}


def _content(records):
    """What of the output files' records is compared: of a matrix file its content, not the bytes of its
    container."""
    return {
        name: {"content_sha256": record["content_sha256"]} if "content_sha256" in record else record
        for name, record in records.items()
    }


@pytest.mark.parametrize("level", LEVELS)
def test_the_outputs_have_their_fingerprints(run, level, fingerprints, verified_environment):
    manifest = manifest_of(run(level))
    assert manifest["inputs"] == fingerprints["inputs"]
    expected = dict(fingerprints[level]["outputs"])
    this_python = f"py{sys.version_info[0]}{sys.version_info[1]}"
    expected.update(fingerprints[level].get("by_python", {}).get(this_python, {}))  # files that follow the Python
    assert _content(manifest["outputs"]) == _content(expected)
    if level != "off":
        assert manifest["expectation"] == fingerprints[level]["expectation"]


def test_the_trips_of_a_level_mark_the_stops_integrated_over(run):
    import pandas as pd

    off = pd.read_csv(run("off") / "final_trips.csv")
    level = pd.read_csv(run("stage3") / "final_trips.csv")
    assert list(off["trip_id"]) == list(level["trip_id"])
    assert {"destination_expected", "origin_expected"} <= set(level.columns)
    assert not {"trip_mode", "depart"} & set(level.columns)
    marked = int(level["destination_expected"].sum())
    assert marked == manifest_of(run("stage3"))["expectation"]["integrated_stops"] > 0
    assert int(level["origin_expected"].sum()) == marked
    common = [c for c in level.columns if c in off.columns and c not in ("destination_expected", "origin_expected")]
    assert level[common].equals(off[common])


def test_a_run_refuses_an_output_directory_that_is_in_use(run, example):
    from conftest import atgraph

    output = run("off")
    done = atgraph("run", "-c", example / "overlay", "-c", example / "configs", "-d", example / "data", "-o", output)
    assert done.returncode == 1
    assert "is not empty" in done.stderr


def test_a_setting_the_engine_does_not_have_is_refused_before_the_run(example, tmp_path):
    from conftest import atgraph

    overlay = tmp_path / "overlay"
    overlay.mkdir()
    (overlay / "auto_ownership.yaml").write_text("inherit_settings: True\npreprocessor:\n  SPEC: something\n")
    arguments = ["-c", overlay, "-c", example / "overlay", "-c", example / "configs", "-d", example / "data"]
    done = atgraph("run", *arguments, "-o", tmp_path / "out", "--expect", "off")
    assert done.returncode == 1
    assert "auto_ownership_simulate" in done.stderr and "preprocessor" in done.stderr
    assert not (tmp_path / "out" / "atgraph" / "shards").exists()  # nothing was run
    report = atgraph("doctor", *arguments, "--no-clock-check")
    assert "auto_ownership_simulate" in report.stdout and "preprocessor" in report.stdout


def _children(pid):
    found = []
    for entry in Path("/proc").iterdir():
        if entry.name.isdigit():
            try:
                fields = (entry / "stat").read_text().rsplit(")", 1)[1].split()
            except OSError:
                continue
            if int(fields[1]) == pid:
                found.append(int(entry.name))
    return found


def test_a_run_that_loses_a_worker_says_so_and_can_be_continued(run, example, tmp_path):
    """A worker process ended from outside, as the system does when memory runs out: the run ends with the reason,
    and continued with fewer workers, it gives the outputs of an undisturbed run."""
    output = tmp_path / "out"

    def command(*more):
        model = ["-c", example / "overlay", "-c", example / "configs", "-d", example / "data"]
        options = ["-o", output, "--expect", "off", "--cache-dir", run("off").parent / "skims"]
        return [str(part) for part in (sys.executable, "-m", "atgraph", "run", *model, *options, *more)]

    process = subprocess.Popen(command("--workers", WORKERS), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    shards = output / "atgraph" / "shards"
    deadline = time.time() + 600
    while time.time() < deadline and process.poll() is None and not list(shards.glob("*/a0/state.json")):
        time.sleep(0.02)
    workers = _children(process.pid)
    assert process.poll() is None and workers, "the run ended before a worker could be ended"
    os.kill(workers[0], signal.SIGKILL)
    _, errors = process.communicate(timeout=600)
    assert process.returncode == 1
    assert "a worker process was ended by signal 9 (SIGKILL)" in errors
    assert "use fewer workers (--workers)" in errors and "--resume continues" in errors
    assert not [pid for pid in workers if Path(f"/proc/{pid}").exists()], "a worker outlived the run"
    assert not (output / "run_manifest.json").exists()
    again = subprocess.run(command("--workers", "1", "--resume"), capture_output=True, text=True)
    assert again.returncode == 0, again.stderr[-3000:]
    assert manifest_of(output)["outputs"] == manifest_of(run("off"))["outputs"]


def test_the_plain_code_alone_writes_the_same_files(run, example, tmp_path):
    """``--plain``, every faster twin off: the files of the run with them on, and each manifest says which it was."""
    from conftest import atgraph

    fast = manifest_of(run("stage4"))
    output = tmp_path / "plain"
    model = ["-c", example / "overlay", "-c", example / "configs", "-d", example / "data"]
    options = ["--expect", "stage4", "--workers", WORKERS, "--cache-dir", run("stage4").parent / "skims"]
    done = atgraph("run", *model, "-o", output, *options, "--plain")
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-4000:]
    plain = manifest_of(output)
    assert set(fast["environment"]["faster_paths"].values()) == {True}
    assert set(plain["environment"]["faster_paths"].values()) == {False}
    assert _content(plain["outputs"]) == _content(fast["outputs"])
    assert plain["expectation"] == fast["expectation"]


def test_another_plan_makes_the_same_choices(run):
    """The households in three shards instead of the default four: every table, the data dictionary, the skim usage
    and every matrix equal; at most the last bits of reported logsums may differ."""
    from atgraph.verification import compare

    result = compare.outputs(run("off"), run("off", shards=3), control=True)
    assert result["verdict"] == "PASS" and result["choices_equal"]
    assert result["control"]["caught"]
    assert manifest_of(run("off", shards=3))["command"]["shards"] == 3


def test_the_python_interface_reads_a_run(run):
    import numpy as np
    import pandas as pd

    import atgraph

    output = run("stage3")
    finished = atgraph.open_run(output)
    assert finished.level == "stage3"
    assert finished.table("trips").equals(pd.read_csv(output / "final_trips.csv"))
    zones = finished.zones("trips_am.omx")
    assert list(zones) == list(finished.table("land_use")["zone_id"])
    total = 0.0
    for file in (name for name in finished.files if name.endswith(".omx")):
        matrices = finished.matrices(file)
        assert len(matrices) == 14 and all(m.shape == (len(zones), len(zones)) for m in matrices.values())
        total += float(sum(np.asarray(m).sum() for m in matrices.values()))
    expected = finished.manifest["expectation"]["expected_total"]  # the example runs every household: rate 1
    assert abs(total - expected) <= 1e-9 * expected


@pytest.mark.parametrize("level", ["off", "stage3"])
def test_a_household_explained(run, level):
    import pandas as pd

    import atgraph

    output = run(level)
    trips = pd.read_csv(output / "final_trips.csv", usecols=["household_id", "trip_count"])
    busy = int(trips[trips["trip_count"] >= 2]["household_id"].iloc[0])
    record = atgraph.explain(output, busy)
    assert record["level"] == level
    assert record["choices"]
    assert {v["verdict"] for v in record["replay_equals_run"].values()} == {"IDENTICAL"}
    assert record["replay_equals_run"]["trips"]["rows"] >= 2
    steps = {c["step"] for c in record["choices"]}
    assert {"auto_ownership_simulate", "cdap_simulate", "stop_frequency"} <= steps
    if level == "off":
        assert record["behind"] is None and "trip_mode_choice" in steps
    else:
        assert "trip_mode_choice" not in steps
        assert record["behind"]["trips"] and record["behind"]["expected"]["cells"] > 0
        for trip in record["behind"]["trips"]:
            assert abs(sum(trip["periods"].values()) - 1.0) < 1e-9
            assert abs(sum(trip["modes"].values()) - 1.0) < 1e-9


def test_a_stop_that_was_drawn_again_is_shown_as_such(run):
    """A stop of household 45487 finds no destination at first (seed 0).  The purpose and the destination it is
    then given are choices of trip_purpose_and_destination, marked with their round: the user guide's example."""
    import atgraph

    record = atgraph.explain(run("off"), 45487)
    again = [c for c in record["choices"] if c["step"] == "trip_purpose_and_destination"]
    assert [c["id"] for c in again] == [39804429, 39804429]
    assert all(c["note"].startswith("drawn again (round 1)") for c in again)
    purpose, destination = again
    assert purpose["alternatives"][purpose["chosen"]] == "shopping"
    assert destination["alternatives"][destination["chosen"]] == "zone 105"
    assert purpose["draw"] == pytest.approx(0.379737, abs=1e-6)
    assert destination["draw"] == pytest.approx(0.448201, abs=1e-6)
    assert {v["verdict"] for v in record["replay_equals_run"].values()} == {"IDENTICAL"}


def test_every_chooser_of_every_step_can_be_explained(run, run_settings):
    """One shard, every household: every step's records are consistent, and as many as the step has choosers."""
    import warnings

    from atgraph.engine.run import region
    from atgraph.explanation import views

    class Everyone(views.Members):
        def ids(self, table):
            return self.households if table == "households" else super().ids(table)

    def everyone(state):
        t = state.tables
        persons = t.get("persons")
        tours = t.get("tours")
        trips = t.get("trips")
        members = Everyone(
            -1,
            {} if persons is None else {int(i): int(n) for i, n in zip(persons.index, persons["PNUM"])},
            {}
            if tours is None
            else {int(i): (str(a), int(p)) for i, a, p in zip(tours.index, tours["tour_type"], tours["person_id"])},
            {} if trips is None else {int(i): int(x) for i, x in zip(trips.index, trips["tour_id"])},
        )
        members.households = {int(i): None for i in t["households"].index} if "households" in t else {}
        return members

    def choosers(name, result):
        if name == "trip_purpose_and_destination":
            return None
        if hasattr(result, "segments"):
            return sum(len(s.choosers) for s in result.segments)
        if name == "cdap_simulate":
            return sum(len(g.households) for g in result.groups) + len(result.extra["ids"])
        if hasattr(result, "batches"):
            return sum(len(b.kept) if hasattr(b, "kept") else len(b.tours) for b in result.batches)
        if name == "joint_tour_participation":
            return len(result.candidates)
        if hasattr(result, "evaluation"):
            return len(result.rands)
        if name == "trip_purpose":
            return 0 if result.draws is None else len(result.draws.trips)
        if name == "trip_departure_choice":
            return len(result.legs)
        if name == "auto_ownership_simulate":
            return len(result.households)
        return len(result.choosers)

    counts = {}

    def on_step(name, parent, state, result, model):
        if result is None or name in views.NO_CHOICE:
            return
        if name == "joint_tour_participation":  # its view selects by household
            records = []
            for household in sorted(set(result.candidates["household_id"])):
                records += views.choices(name, model, result, state, views.Members.of(state, household))
        else:
            records = views.choices(name, model, result, state, everyone(state))
        counts[name] = (len(records), choosers(name, result))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        region.replay_shard(run("off") / "atgraph", "shard_01", on_step)
    assert len(counts) == 28
    assert {
        name: found for name, (found, expected) in counts.items() if expected is not None and found != expected
    } == {}
    assert sum(found for found, _ in counts.values()) > 200_000


def test_a_shard_is_the_sum_of_its_households(run, run_settings):
    """The level's code on every tour of a shard gives the shard's tables of the run, bit for bit; on two halves of
    the households it gives two parts that add up to them."""
    import warnings

    import numpy as np

    from atgraph.expect import replay as tables_file
    from atgraph.explanation import household

    output = run("stage3")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        plan, level, shard, state, behind = household.replay(output)
    kept = output / "atgraph" / "expect" / "shards" / shard
    whole = behind.tables()
    assert tables_file.same_tabs(whole, tables_file.load_tables(kept / "tables_stage3.npz"))
    assert np.array_equal(behind.marked(), np.load(kept / "stops_stage3.npy"))
    tours = state.table("tours")
    households = np.unique(tours["household_id"].to_numpy())
    first = set(households[: len(households) // 2].tolist())
    in_first = tours["household_id"].isin(first).to_numpy()
    parts = [behind.tables(tours.index[in_first].tolist()), behind.tables(tours.index[~in_first].tolist())]
    for name, (_o, _d, values) in whole.items():
        total = float(np.asarray(values).sum())
        added = sum(float(np.asarray(part[name][2]).sum()) for part in parts if name in part)
        assert abs(added - total) <= 1e-9 * max(1.0, abs(total)), name


def test_the_front_page_shows_what_the_software_gives(run):
    """The one choice on the documentation's front page (docs/front_page.json) is the record `atgraph explain`
    gives for that trip.  Skipped where the tests run without the repository's docs."""
    from pathlib import Path

    import atgraph

    source = Path(__file__).resolve().parents[2] / "docs" / "front_page.json"
    if not source.is_file():
        pytest.skip("the documentation is not beside the tests here")
    shown = json.loads(source.read_text())
    record = atgraph.explain(run("off"), shown["household"])
    choice = next(c for c in record["choices"] if c["step"] == shown["step"] and c["id"] == shown["trip"])
    assert choice["alternatives"] == shown["alternatives"]
    assert choice["alternatives"][choice["chosen"]] == shown["chosen"]
    assert choice["draw"] == shown["draw"]
    assert choice["probabilities"] == pytest.approx(shown["probabilities"], rel=1e-12, abs=1e-15)
