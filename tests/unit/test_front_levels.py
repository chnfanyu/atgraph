"""The levels figure of the front page: it draws what the engine's levels do and the numbers the file holds."""

import importlib.util
import json
import xml.etree.ElementTree as ElementTree
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SVG = "{http://www.w3.org/2000/svg}"


def tool():
    spec = importlib.util.spec_from_file_location("make_front_page", ROOT / "tools" / "make_front_page.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def numbers():
    return json.loads((ROOT / "docs" / "numbers.json").read_text())["numbers"]


def cells_of(row):
    return {label: computed for label, _steps, computed in row["cells"]}


def test_every_level_computes_the_steps_behind_its_boundary():
    make = tool()
    _groups, rows = make.levels_model(numbers())
    by_level = {row["level"]: row for row in rows}
    assert list(by_level) == ["off", "stage1", "stage2", "stage3", "stage4", "stage5", "stage6"]
    assert [row["level"] for row in rows if row["default"]] == ["stage3"]
    assert set(cells_of(by_level["off"]).values()) == {0.0}
    stage1 = cells_of(by_level["stage1"])
    assert [label for label, computed in stage1.items() if computed == 1.0] == ["mode", "parking"]
    stage2 = cells_of(by_level["stage2"])
    assert [label for label, computed in stage2.items() if computed == 1.0] == [
        "scheduling",
        "departure",
        "mode",
        "parking",
    ]
    assert stage2["destination"] == 0.0
    assert [row["day"] for row in rows] == [0.0, 0.0, 0.0, 0.0, 0.0, 2 / 16, 2 / 16]  # tour and subtour mode
    stage5, stage6 = cells_of(by_level["stage5"]), cells_of(by_level["stage6"])
    assert stage5 == cells_of(by_level["stage4"])
    assert stage6["stop frequency"] == 1.0 and stage6["purpose"] == 0.0
    assert {k: v for k, v in stage6.items() if k != "stop frequency"} == {
        k: v for k, v in cells_of(by_level["stage3"]).items() if k != "stop frequency"
    }


def test_the_destination_cell_holds_the_share_of_the_stops_a_level_integrates():
    make, n = tool(), numbers()
    _groups, rows = make.levels_model(n)
    by_level = {row["level"]: cells_of(row) for row in rows}
    stops = int(n["arc36_trip_destination_choices"]["text"].replace(",", ""))
    for level, name in (
        ("stage3", "arc36_stage3_stops"),
        ("stage4", "arc36_stage4_stops"),
        ("stage5", "arc36_stage4_stops"),  # inside each world, stage4's stops
        ("stage6", "arc36_stage3_stops"),  # inside each world, stage3's stops
    ):
        integrated = int(n[name]["text"].replace(",", ""))
        assert by_level[level]["destination"] == pytest.approx(integrated / stops)
    assert 0 < by_level["stage3"]["destination"] < by_level["stage4"]["destination"] < 1


def test_the_noise_column_shows_the_file_s_texts():
    make, n = tool(), numbers()
    _groups, rows = make.levels_model(n)
    shown = {row["level"]: row["noise_text"] for row in rows}
    assert shown["off"] == "100%"
    for level in ("stage1", "stage2", "stage3", "stage4", "stage5", "stage6"):
        name = f"fulton_policy_{level}_left"
        assert shown[level] == (n[name]["text"] if name in n else make.NOT_MEASURED)
    fragment = make.levels_fragment(n)
    for text in shown.values():
        assert f"{text}</div></div>" in fragment


def test_the_blocks_hold_the_steps_in_front_of_the_stops():
    make = tool()
    groups, _rows = make.levels_model(numbers())
    assert len(groups["long"]) == 4 and len(groups["day"]) == 16
    fragment = make.levels_fragment(numbers())
    assert "long term<br>4 steps" in fragment and "day pattern and tours<br>16 steps" in fragment


def test_the_levels_ahead_are_marked_as_not_in_this_version(monkeypatch):
    make = tool()
    fragment = make.levels_fragment(numbers())
    assert ("What comes next" in fragment) == bool(make.NEXT)
    monkeypatch.setattr(make, "NEXT", [("stage7", "research", "more of the tour", 0.5, ["purpose"])])
    fragment = make.levels_fragment(numbers())
    ahead = fragment.split("What comes next (not in this version)", 1)[1]
    assert "<code>stage7</code><small>research</small>" in ahead
    assert "<code>stage7</code>" not in fragment.split("What comes next", 1)[0]
    assert "planned or in research" in fragment


def test_the_levels_under_development_are_drawn_under_the_others_with_what_is_planned_hatched():
    make, n = tool(), numbers()
    _groups, rows = make.levels_model(n)
    by_level = {row["level"]: row for row in rows}
    assert make.UNDER_DEVELOPMENT == ("stage6",)
    for level in ("off", "stage1", "stage2", "stage3", "stage4", "stage5"):
        assert by_level[level]["planned_day"] == 0.0 and by_level[level]["planned"] == {}
    stage6 = by_level["stage6"]
    assert stage6["planned_day"] == 7 / 16  # the tours' destinations and times
    assert stage6["day"] + stage6["planned_day"] < 1  # the rest of the block is still simulated: grey
    destinations = cells_of(by_level["stage4"])["destination"] - cells_of(stage6)["destination"]
    assert stage6["planned"] == {"purpose": 1.0, "destination": pytest.approx(destinations)}
    fragment = make.levels_fragment(n)
    above, below = fragment.split(make.UNDER_DEVELOPMENT_TITLE, 1)
    assert "<code>stage5</code>" in above and "<code>stage6</code>" not in above
    assert "<code>stage6</code>" in below and "trip purpose: planned or in research" in below
    assert "exact expectation" in fragment and "computed as probabilities" not in fragment
    picture = make.levels_svg(n)
    assert picture.index("stage5<") < picture.index('stroke-dasharray="3 3"') < picture.index("stage6<")
    assert make.UNDER_DEVELOPMENT_TITLE in picture and 'fill="url(#plan)"' in picture


def test_the_svg_is_well_formed_plain_ascii_and_names_every_level():
    picture = tool().levels_svg(numbers())
    picture.encode("ascii")
    root = ElementTree.fromstring(picture)
    words = [element.text for element in root.iter(f"{SVG}text")]
    for level in ("off", "stage1", "stage2", "stage3", "stage4", "stage5", "stage6"):
        assert level in words


def test_a_boundary_inside_a_cell_stops_the_tool(monkeypatch):
    make = tool()
    import atgraph.execution as execution

    monkeypatch.setitem(execution.BOUNDARY, "stage2", "trip_destination")  # between destination and its retry
    with pytest.raises(SystemExit, match="splits the cell destination"):
        make.levels_model(numbers())
