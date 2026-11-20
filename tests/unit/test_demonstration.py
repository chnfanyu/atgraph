"""The demonstration's tools: matrices summed over groups of zones, a policy's effect seed by seed, the runs."""

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]


def tool(name):
    path = ROOT / "tools" / "demonstration" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"demonstration_{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_a_matrix_is_summed_over_the_groups_of_its_rows_and_columns():
    aggregate = tool("aggregate")
    matrix = np.arange(16.0).reshape(4, 4)
    groups = np.array([0, 1, 0, 1])
    out = aggregate.grouped(matrix, groups, groups, 2)
    assert out.tolist() == [[0 + 2 + 8 + 10, 1 + 3 + 9 + 11], [4 + 6 + 12 + 14, 5 + 7 + 13 + 15]]
    assert out.sum() == matrix.sum()


def test_the_matrix_files_of_a_run_become_one_small_file(tmp_path, capsys):
    h5py = pytest.importorskip("h5py")
    aggregate = tool("aggregate")
    output = tmp_path / "out"
    output.mkdir()
    zones = np.array([11, 12, 13])
    first, second = np.arange(9.0).reshape(3, 3), np.ones((3, 3))
    files = {"trips_am.omx": {"WALK_AM": first, "BIKE_AM": second}, "trips_pm.omx": {"WALK_PM": 2 * first}}
    for name, tables in files.items():
        with h5py.File(output / name, "w") as store:
            store.create_group("lookup").create_dataset("zone_id", data=zones)
            data = store.create_group("data")
            for table, values in tables.items():
                data.create_dataset(table, data=values)
    (tmp_path / "land_use.csv").write_text("zone_id,county,pop\n13,B,1\n11,A,5\n12,B,2\n")
    flows = tmp_path / "kept" / "flows.npz"
    arguments = [str(output), str(tmp_path / "land_use.csv"), str(flows), "--by", "county", "--by", "zone_id"]
    assert aggregate.main([*arguments, "--ends", "county"]) == 0
    assert "3 matrices, 117.0 trips, by county, by zone_id, ends by county" in capsys.readouterr().out
    with np.load(flows) as data:
        assert data["matrices"].tolist() == ["BIKE_AM", "WALK_AM", "WALK_PM"]
        assert data["county_groups"].tolist() == ["A", "B"]
        # zone 11 is county A; zones 12 and 13 are county B
        assert data["county_flows"][1].tolist() == [[0.0, 1.0 + 2.0], [3.0 + 6.0, 4.0 + 5.0 + 7.0 + 8.0]]
        assert data["county_flows"][0].tolist() == [[1.0, 2.0], [2.0, 4.0]]
        assert data["zone_id_groups"].tolist() == [11, 12, 13]
        assert np.array_equal(data["zone_id_flows"][2], 2 * first)
        # the trip ends: what starts in each county, and what ends in it
        assert data["county_ends_groups"].tolist() == ["A", "B"]
        assert data["county_ends"][1].tolist() == [[0.0 + 1.0 + 2.0, 33.0], [0.0 + 3.0 + 6.0, 27.0]]
        assert data["county_ends"].shape == (3, 2, 2)
    only_ends = tmp_path / "ends.npz"
    assert aggregate.main([str(output), str(tmp_path / "land_use.csv"), str(only_ends), "--ends", "zone_id"]) == 0
    assert "3 matrices, 117.0 trips, ends by zone_id" in capsys.readouterr().out
    with np.load(only_ends) as data:
        assert sorted(data.files) == ["matrices", "zone_id_ends", "zone_id_ends_groups"]
        assert data["zone_id_ends"][1].tolist() == [[3.0, 12.0, 21.0], [9.0, 12.0, 15.0]]


def test_a_zone_the_land_use_table_lacks_is_an_error(tmp_path):
    aggregate = tool("aggregate")
    pandas = pytest.importorskip("pandas")
    land_use = pandas.DataFrame({"zone_id": [1, 2], "county": ["A", "B"]})
    with pytest.raises(SystemExit, match="no zone 3"):
        aggregate.zone_groups(land_use, np.array([1, 2, 3]), "county")


def flows_file(directory, scheme, level, seed, walk, drive, groups=("A", "B")):
    flows = np.stack([walk, np.zeros((2, 2)), drive, np.zeros((2, 2))])
    np.savez_compressed(
        directory / f"{scheme}_{level}_seed{seed}.npz",
        matrices=np.array(["WALK_AM", "WALK_PM", "DRIVEALONEFREE_AM", "TNC_AM"]),
        county_groups=np.array(groups),
        county_flows=flows,
        county_ends_groups=np.array(groups),
        county_ends=np.stack([flows.sum(axis=2), flows.sum(axis=1)], axis=1),
    )


def demonstration(directory, seeds=(1, 2, 3, 4)):
    """Base and policy flows whose effects are known: the level's, and the simulation's with noise of mean zero."""
    level = {1: 10.0, 2: 12.0, 3: 8.0, 4: 10.0}
    noise = {1: 3.0, 2: -3.0, 3: 1.0, 4: -1.0}
    base = np.array([[100.0, 20.0], [30.0, 40.0]])
    for seed in seeds:
        for name, effect in (("off", level[seed] + noise[seed]), ("stage3", level[seed])):
            change = np.array([[-effect, 0.0], [0.0, 0.0]])
            flows_file(directory, "base", name, seed, base + seed, base)
            flows_file(directory, "policy", name, seed, base + seed + change, base - change)
    return level, noise


def test_the_effect_seed_by_seed_and_what_a_level_leaves_of_its_scatter(tmp_path, capsys):
    policy_effect = tool("policy_effect")
    level, noise = demonstration(tmp_path)
    report_path = tmp_path / "report.json"
    assert policy_effect.main([str(tmp_path), str(report_path), "--examples", "3"]) == 0
    report = json.loads(report_path.read_text())
    assert report["seeds"] == [1, 2, 3, 4] and report["levels"] == ["off", "stage3"]
    assert report["mode_groups"][:2] == ["drive alone", "shared ride"] and report["mode_groups"][-1] == "TNC"
    assert report["cells"] == "flows" and report["cells_with_an_effect"] == 2  # walk and drive alone, from A to A
    simulated = np.array([-(level[s] + noise[s]) for s in (1, 2, 3, 4)])
    expected = np.array([-level[s] for s in (1, 2, 3, 4)])
    walk = report["totals"]["walk"]
    assert walk["off"]["by_seed"] == simulated.tolist() and walk["stage3"]["by_seed"] == expected.tolist()
    assert report["totals"]["drive alone"]["stage3"]["mean"] == 10.0
    share = report["between_seeds"]["stage3"]["share_of_the_simulation"]
    assert share == pytest.approx(expected.var(ddof=1) / simulated.var(ddof=1))
    # the noise has mean zero: the level's mean is the simulations' mean
    agree = report["means_agree"]["stage3"]
    assert agree["sum_of_squared_mean_gaps"] == 0.0 and agree["totals"]["walk"]["t"] == 0.0
    assert agree["totals"]["TNC"] == {"mean_gap": 0.0, "standard_error": 0.0, "t": 0.0}  # a mode without trips
    assert agree["totals"]["walk"]["standard_error"] == pytest.approx(np.std(list(noise.values()), ddof=1) / 2)
    first = report["examples"][0]
    assert (first["origin"], first["destination"]) == ("A", "A") and first["mode"] in ("walk", "drive alone")
    assert len(report["examples"]) == 2  # a flow without an effect is not an example
    assert "4 seeds, levels off, stage3, 2 flows by county" in capsys.readouterr().out
    # the same runs by their trip ends: the trips that start in A, and the trips that end in A, per mode group
    assert policy_effect.main([str(tmp_path), str(report_path), "--ends", "county"]) == 0
    ends = json.loads(report_path.read_text())
    assert ends["cells"] == "ends" and ends["cells_with_an_effect"] == 4
    assert ends["totals"]["walk"] == report["totals"]["walk"]  # a trip is counted once in a total
    assert ends["between_seeds"]["stage3"]["share_of_the_simulation"] == pytest.approx(share)
    assert {(row["side"], row["group"]) for row in ends["examples"]} == {("origins", "A"), ("destinations", "A")}
    assert "4 trip ends by county" in capsys.readouterr().out


def test_the_periods_that_count_can_be_chosen(tmp_path):
    """A model whose period matrices overlap (the prototype_arc model's evening matrices hold every trip) counts a
    trip once when only those matrices are summed."""
    policy_effect = tool("policy_effect")
    names = np.array(["WALK_AM", "WALK_EV"])
    effects = {("off", 1): 2.0, ("off", 2): 4.0, ("stage3", 1): 3.0, ("stage3", 2): 3.5}
    for (level, seed), effect in effects.items():
        for scheme, walk in (("base", 10.0), ("policy", 10.0 + effect)):
            am = np.array([[walk + seed, 0.0], [0.0, 0.0]])
            ev = am + np.array([[0.0, 0.0], [0.0, 5.0]])  # every trip again, and the evening's own
            np.savez_compressed(
                tmp_path / f"{scheme}_{level}_seed{seed}.npz",
                matrices=names,
                county_groups=np.array(["A", "B"]),
                county_flows=np.stack([am, ev]),
            )
    report_path = tmp_path / "report.json"
    assert policy_effect.main([str(tmp_path), str(report_path), "--periods", "EV"]) == 0
    once = json.loads(report_path.read_text())
    assert once["periods"] == ["EV"] and once["totals"]["walk"]["off"]["by_seed"] == [2.0, 4.0]
    assert policy_effect.main([str(tmp_path), str(report_path)]) == 0
    twice = json.loads(report_path.read_text())
    assert twice["periods"] == "all" and twice["totals"]["walk"]["off"]["by_seed"] == [4.0, 8.0]
    with pytest.raises(SystemExit, match="no matrices of the period MD"):
        policy_effect.main([str(tmp_path), str(report_path), "--periods", "MD"])


def test_a_level_whose_mean_is_not_the_simulations_shows(tmp_path):
    policy_effect = tool("policy_effect")
    demonstration(tmp_path)
    base = np.array([[100.0, 20.0], [30.0, 40.0]])
    for seed in (1, 2, 3, 4):  # the level now misses 5 trips of the effect at every seed, with a little scatter
        change = np.array([[-(5.0 + 0.1 * seed), 0.0], [0.0, 0.0]])
        flows_file(tmp_path, "policy", "stage3", seed, base + seed + change, base - change)
    report_path = tmp_path / "report.json"
    assert policy_effect.main([str(tmp_path), str(report_path)]) == 0
    agree = json.loads(report_path.read_text())["means_agree"]["stage3"]
    assert agree["ratio"] > 4 and abs(agree["totals"]["walk"]["t"]) > 3


def test_the_report_is_of_the_seeds_that_every_compared_level_has(tmp_path):
    policy_effect = tool("policy_effect")
    demonstration(tmp_path)
    (tmp_path / "policy_off_seed4.npz").unlink()  # the simulation's fourth pair is not finished
    (tmp_path / "notes.txt").write_text("not a flows file")
    base = np.array([[100.0, 20.0], [30.0, 40.0]])
    for seed in (1, 2):  # another level, with two seeds so far
        flows_file(tmp_path, "base", "stage1", seed, base, base)
        flows_file(tmp_path, "policy", "stage1", seed, base - seed, base)
    report_path = tmp_path / "report.json"
    assert policy_effect.main([str(tmp_path), str(report_path)]) == 0
    report = json.loads(report_path.read_text())
    assert report["seeds"] == [1, 2] and report["levels"] == ["off", "stage1", "stage3"]
    assert policy_effect.main([str(tmp_path), str(report_path), "--levels", "stage3"]) == 0
    report = json.loads(report_path.read_text())
    assert report["seeds"] == [1, 2, 3] and report["levels"] == ["off", "stage3"]
    with pytest.raises(SystemExit, match="no pair of runs at stage4"):
        policy_effect.main([str(tmp_path), str(report_path), "--levels", "stage4"])


def test_flows_of_other_groups_or_too_few_seeds_are_refused(tmp_path):
    policy_effect = tool("policy_effect")
    demonstration(tmp_path, seeds=(1,))
    with pytest.raises(SystemExit, match="at least two seeds"):
        policy_effect.main([str(tmp_path), str(tmp_path / "report.json")])
    demonstration(tmp_path, seeds=(1, 2))
    base = np.zeros((2, 2))
    flows_file(tmp_path, "policy", "off", 2, base, base, groups=("A", "C"))
    with pytest.raises(SystemExit, match="other matrices or groups"):
        policy_effect.main([str(tmp_path), str(tmp_path / "report.json")])
    with pytest.raises(SystemExit, match="no flows by district"):
        policy_effect.main([str(tmp_path), str(tmp_path / "report.json"), "--by", "district"])
    with pytest.raises(SystemExit, match="no trip ends by zone_id"):
        policy_effect.main([str(tmp_path), str(tmp_path / "report.json"), "--ends", "zone_id"])


def test_the_runs_of_a_comparison_and_their_commands(tmp_path):
    runs = tool("runs")
    assert runs.seeds_of("1-3,7") == [1, 2, 3, 7]
    assert runs.levels_of("off,stage3") == ["off", "stage3"]
    for bad, parse in (("1,1", runs.seeds_of), ("", runs.levels_of), ("off,stage9", runs.levels_of)):
        with pytest.raises((argparse.ArgumentTypeError, ValueError)):
            parse(bad)
    order = runs.combinations([1, 2], ["off", "stage3"])
    assert order[:4] == [("base", "off", 1), ("policy", "off", 1), ("base", "stage3", 1), ("policy", "stage3", 1)]
    assert len(order) == 8 and order[4][2] == 2
    args = argparse.Namespace(
        policy=Path("m/policy"),
        config=[Path("m/overlay"), Path("m/configs")],
        data=Path("m/data"),
        workers=4,
        cache_dir=None,
    )
    base = runs.command(args, "base", "off", 3, Path("w/runs/base_off_seed3"))
    assert base[:4] == [sys.executable, "-m", "atgraph", "run"]
    assert base[4:] == [
        "-c", "m/overlay", "-c", "m/configs", "-d", "m/data", "-o", "w/runs/base_off_seed3",
        "--expect", "off", "--seed", "3", "--workers", "4",
    ]  # fmt: skip
    policy = runs.command(args, "policy", "stage3", 3, Path("w/runs/policy_stage3_seed3"))
    assert policy[4:10] == ["-c", "m/policy", "-c", "m/overlay", "-c", "m/configs"]
    assert policy[policy.index("--expect") + 1] == "stage3"
