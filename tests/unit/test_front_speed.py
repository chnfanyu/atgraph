"""The speed figure of the front page: each pair of runs has the same number of processes, and its bars are drawn
to scale against the longer run of the pair."""

import copy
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


def test_every_pair_is_drawn_against_its_longer_run():
    make, n = tool(), numbers()
    pairs = make.speed_pairs(n)
    assert [pair["title"] for pair in pairs] == [title for title, *_ in make.SPEED]
    for (_title, _size, _processes, theirs, ours), pair in zip(make.SPEED, pairs):
        (_, text_theirs, share_theirs, _), (_, text_ours, share_ours, _) = pair["bars"]
        assert (text_theirs, text_ours) == (n[theirs]["text"], n[ours]["text"])
        assert max(share_theirs, share_ours) == pytest.approx(make.LONGEST)
        assert share_ours / share_theirs == pytest.approx(n[ours]["seconds"] / n[theirs]["seconds"])


def test_the_processes_are_named_and_must_be_those_measured():
    make, n = tool(), numbers()
    pairs = make.speed_pairs(n)
    assert pairs[0]["processes"] == "six processes each"
    assert pairs[1]["processes"] == pairs[2]["processes"] == "one process each"
    changed = copy.deepcopy(n)
    changed["speed_region_atgraph_time"]["processes"] = 16
    with pytest.raises(SystemExit, match="was not measured with 6 processes"):
        make.speed_pairs(changed)
    changed = copy.deepcopy(n)
    changed["speed_arc36_atgraph_time"] = {"text": "(to be measured)", "pending": True}
    with pytest.raises(SystemExit, match="still to be measured"):
        make.speed_pairs(changed)


def test_the_tag_says_how_many_times_faster_from_the_two_times():
    make, n = tool(), numbers()
    for (_title, _size, _processes, theirs, ours), pair in zip(make.SPEED, make.speed_pairs(n)):
        ratio = n[theirs]["seconds"] / n[ours]["seconds"]
        assert pair["faster"] == f"{ratio:.1f}&#215; faster"
    fragment, picture = make.speed_fragment(n), make.speed_svg(n)
    assert fragment.count('class="at-x"') == len(make.SPEED)
    for pair in make.speed_pairs(n):
        assert f'<b class="at-x">{pair["faster"]}</b>' in fragment
        assert f">{pair['faster']}</text>" in picture
    assert make.faster_text(15.74) == "15.7&#215; faster" and make.faster_text(4.70) == "4.7&#215; faster"


def test_the_page_and_the_svg_say_the_same_times():
    make, n = tool(), numbers()
    fragment, picture = make.speed_fragment(n), make.speed_svg(n)
    picture.encode("ascii")
    words = [element.text for element in ElementTree.fromstring(picture).iter(f"{SVG}text")]
    for pair in make.speed_pairs(n):
        for _who, text, _share, _kind in pair["bars"]:
            assert f"<span>{text}</span>" in fragment and text in words
