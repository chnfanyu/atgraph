"""The example scripts that prepare a run: the Fulton subset and the walking-time policy."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def script(name, *arguments):
    return subprocess.run(
        [sys.executable, str(ROOT / "examples" / name), *map(str, arguments)], capture_output=True, text=True
    )


def test_every_eighth_household_of_the_table_in_its_order(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    ids = [7, 3, 12, 40, 5, 6, 8, 9, 100, 2, 11, 13, 14, 15, 16, 17, 1, 19]
    (data / "households.csv").write_text("household_id,income\n" + "".join(f"{i},1\n" for i in ids))
    done = script("fulton_every_eighth.py", tmp_path)
    assert done.returncode == 0, done.stderr
    assert (data / "hh_ids_every_eighth.csv").read_text() == "household_id\n7\n100\n1\n"
    settings = (tmp_path / "overlay_every_eighth" / "settings.yaml").read_text()
    assert "hh_ids: hh_ids_every_eighth.csv" in settings and "inherit_settings: True" in settings
    assert "3 of 18 households" in done.stdout


COEFFICIENTS = """coefficient_name,work,school
c_ivt,-0.03705,-0.01272
c_walkTimeShort,-0.0741,-0.02544
c_walkTimeLong,-0.092625,0
# a comment, kept
c_bikeTime,-0.166725,-0.02544
"""


def test_the_policy_changes_two_rows_and_nothing_else(tmp_path):
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "trip_mode_choice_coeffs.csv").write_text(COEFFICIENTS)
    done = script("walk_time_policy.py", tmp_path)
    assert done.returncode == 0, done.stderr
    changed = (tmp_path / "overlay_walk_time" / "trip_mode_choice_coeffs.csv").read_text().splitlines()
    original = COEFFICIENTS.splitlines()
    assert changed[2] == "c_walkTimeShort,-0.11115,-0.038160"
    assert changed[3] == "c_walkTimeLong,-0.1389375,0.0"
    assert [line for k, line in enumerate(changed) if k not in (2, 3)] == [
        line for k, line in enumerate(original) if k not in (2, 3)
    ]
    assert sorted(p.name for p in (tmp_path / "overlay_walk_time").iterdir()) == ["trip_mode_choice_coeffs.csv"]
    assert f"-c {tmp_path}/overlay_walk_time -c {tmp_path}/overlay -c {tmp_path}/configs" in done.stdout
    twice = script("walk_time_policy.py", tmp_path, "2")
    assert twice.returncode == 0
    assert (
        "c_walkTimeShort,-0.1482,-0.05088"
        in (tmp_path / "overlay_walk_time" / "trip_mode_choice_coeffs.csv").read_text()
    )


def test_the_policy_refuses_a_file_without_its_rows(tmp_path):
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "trip_mode_choice_coeffs.csv").write_text(COEFFICIENTS.replace("c_walkTimeLong", "c_other"))
    done = script("walk_time_policy.py", tmp_path)
    assert done.returncode != 0
    assert "c_walkTimeShort, c_walkTimeLong" in done.stderr
    assert not (tmp_path / "overlay_walk_time" / "trip_mode_choice_coeffs.csv").exists()
