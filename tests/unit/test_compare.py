"""The comparison of output tables: what is exact, what has a tolerance, and that a planted difference is found."""

import numpy as np
import pandas as pd

from atgraph.verification import compare


def frame(**columns):
    return pd.DataFrame(columns)


def test_identical_tables():
    a = frame(trip_id=[1, 2, 3], mode=["WALK", "BIKE", "WALK"], logsum=[0.5, np.nan, -1.25])
    report = compare.compare_frames(a, a.copy())
    assert report["verdict"] == "IDENTICAL"
    assert report["columns_differing"] == {}


def test_floats_have_a_tolerance_and_are_reported():
    a = frame(trip_id=[1, 2], logsum=[1.0, 2.0])
    b = frame(trip_id=[1, 2], logsum=[1.0, 2.0 * (1 + 1e-12)])
    report = compare.compare_frames(a, b)
    assert report["verdict"] == "WITHIN_1e-9"
    assert report["columns_differing"]["logsum"]["float_column"] is True
    assert report["columns_differing"]["logsum"]["not_equal"] == 1
    far = frame(trip_id=[1, 2], logsum=[1.0, 2.0 * (1 + 1e-6)])
    assert compare.compare_frames(a, far)["verdict"] == "DIFFER"


def test_integers_are_exact_however_large():
    # one unit in ten billion is inside a relative tolerance of 1e-9: an id must still differ
    a = frame(trip_id=[10_000_000_001, 10_000_000_002], depart=[5, 9])
    b = frame(trip_id=[10_000_000_001, 10_000_000_003], depart=[5, 9])
    report = compare.compare_frames(a, b)
    assert report["verdict"] == "DIFFER"
    assert report["columns_differing"]["trip_id"]["not_equal"] == 1


def test_text_and_row_counts():
    a = frame(trip_id=[1, 2], mode=["WALK", "BIKE"])
    assert compare.compare_frames(a, frame(trip_id=[1, 2], mode=["WALK", "WALK"]))["verdict"] == "DIFFER"
    assert compare.compare_frames(a, frame(trip_id=[1], mode=["WALK"]))["verdict"] == "ROWS_DIFFER"


def write(directory, trips):
    directory.mkdir()
    trips.to_csv(directory / "final_trips.csv", index=False)
    (directory / "skim_usage.txt").write_text("('DIST', 'MD')\n")


def test_outputs_and_the_planted_difference(tmp_path):
    trips = frame(trip_id=[1, 2, 3, 4], destination=[7, 8, 9, 7], logsum=[0.1, 0.2, 0.3, 0.4])
    write(tmp_path / "a", trips)
    write(tmp_path / "b", trips)
    report = compare.outputs(tmp_path / "a", tmp_path / "b", control=True)
    assert report["verdict"] == "PASS" and report["identical"] and report["choices_equal"]
    assert report["control"]["caught"] is True


def test_a_difference_that_is_already_there_cannot_cancel_the_planted_one(tmp_path):
    # the reference differs from the other side in the very cell the control plants into, by the amount it adds
    trips = frame(trip_id=[1, 2, 3, 4], destination=[7, 8, 9, 7], logsum=[0.1, 0.2, 0.3, 0.4])
    write(tmp_path / "a", trips.assign(destination=[7, 8, 10, 7]))
    write(tmp_path / "b", trips)
    report = compare.outputs(tmp_path / "a", tmp_path / "b", control=True)
    assert report["verdict"] == "FAIL" and not report["choices_equal"]
    assert report["control"]["caught"] is True


def test_outputs_tell_choices_from_last_bits(tmp_path):
    trips = frame(trip_id=[1, 2, 3, 4], destination=[7, 8, 9, 7], logsum=[0.1, 0.2, 0.3, 0.4])
    write(tmp_path / "a", trips)
    write(tmp_path / "bits", trips.assign(logsum=trips["logsum"] * (1 + 1e-15)))
    write(tmp_path / "choice", trips.assign(destination=[7, 8, 9, 8]))
    bits = compare.outputs(tmp_path / "a", tmp_path / "bits")
    assert bits["verdict"] == "PASS" and bits["choices_equal"] and not bits["identical"]
    assert list(bits["float_cells_differing"]) == ["final_trips.csv:logsum"]
    choice = compare.outputs(tmp_path / "a", tmp_path / "choice")
    assert choice["verdict"] == "FAIL" and not choice["choices_equal"]


def test_a_missing_table_fails(tmp_path):
    trips = frame(trip_id=[1], destination=[7])
    write(tmp_path / "a", trips)
    (tmp_path / "b").mkdir()
    assert compare.outputs(tmp_path / "a", tmp_path / "b")["verdict"] == "FAIL"
