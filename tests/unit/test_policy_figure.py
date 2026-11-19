"""The figures of a policy's effect: the pictures the tool writes are well formed and say what the numbers say."""

import importlib.util
import json
import xml.etree.ElementTree as ElementTree
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SVG = "{http://www.w3.org/2000/svg}"


def tool():
    spec = importlib.util.spec_from_file_location("make_policy_figure", ROOT / "tools" / "make_policy_figure.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


SPEC = {
    "level": "stage3",
    "cells": {
        "unit": "trips",
        "title": "One pair of runs against the best estimate",
        "description": "Simulated the dots scatter; at the level they lie close to the diagonal.",
        "across": "the effect: mean of the other pairs",
        "up": "the effect one pair shows",
        "caption": "Each dot is a cell.",
        "best": [0.0, 4.0, 10.0],
        "simulated": [3.0, 0.0, 14.0],
        "level": [0.0, 5.0, 10.0],
    },
    "seeds": {
        "unit": "trips",
        "title": "The effect seed by seed",
        "description": "Each mode at every seed.",
        "axis": "distance from the mean",
        "caption": "One row a mode.",
        "numbers": [1, 2, 3],
        "rows": [
            {"label": "walk", "simulated": [90.0, 100.0, 125.0], "level": [99.0, 100.0, 101.0]},
            {"label": "bike", "simulated": [-12.0, -9.0, -3.0], "level": [-8.5, -8.0, -7.5]},
        ],
    },
}


def test_numbers_and_ticks_read_as_a_person_writes_them():
    figure = tool()
    assert figure.number(1234.4) == "1,234" and figure.number(12.34) == "12.3" and figure.number(20.0) == "20"
    assert figure.number(-97.12) == "&#8722;97.1" and figure.number(-0.01) == "0.0"
    assert figure.number(50.0, signed=True) == "+50" and figure.number(0.0, signed=True) == "0"
    assert figure.ticks(-80.0, 80.0) == [-50.0, 0.0, 50.0]
    assert figure.ticks(-13.0, 45.0, about=5) == [0.0, 20.0, 40.0]


def test_the_cells_picture_has_every_cell_in_both_panels_and_their_distances():
    figure = tool()
    text = figure.cells_picture(SPEC, figure.LIGHT)
    root = ElementTree.fromstring(text)
    dots = [path.get("d") for path in root.iter(f"{SVG}path") if path.get("stroke-linecap") == "round"]
    assert [d.count("h0") for d in dots] == [3, 3]
    words = " ".join(node.text or "" for node in root.iter(f"{SVG}text"))
    # root mean square distances from the diagonal: simulated (3, -4, 4), the level (0, 1, 0)
    assert "off the line by 3.7 trips" in words and "off the line by 0.6 trips" in words
    assert "simulated" in words and "--expect stage3" in words
    assert root.find(f"{SVG}title").text == SPEC["cells"]["title"]


def test_the_seeds_picture_draws_each_row_around_its_own_centre():
    figure = tool()
    root = ElementTree.fromstring(figure.seeds_picture(SPEC, figure.LIGHT))
    circles = [c for c in root.iter(f"{SVG}circle") if c.find(f"{SVG}title") is not None]
    assert len(circles) == 12  # two rows, two lanes, three seeds
    # the level's dots of both rows are centred on the same place: each row has its own centre
    walk, bike = circles[3:6], circles[9:12]
    assert [c.get("cx") for c in walk] != [c.get("cx") for c in circles[0:3]]
    assert float(walk[1].get("cx")) == float(bike[1].get("cx"))
    words = [node.text or "" for node in root.iter(f"{SVG}text")]
    assert "+100 trips" in words and "\N{MINUS SIGN}8 trips" in words
    assert "\N{PLUS-MINUS SIGN}18.0" in words and "\N{PLUS-MINUS SIGN}1" in words  # the lanes' standard deviations
    assert circles[0].find(f"{SVG}title").text == "seed 1, simulated: +90"


def test_the_fragment_is_the_picture_with_its_caption():
    figure = tool()
    text = figure.fragment("cells", figure.cells_picture(SPEC, figure.PAGE), "Each dot is a <cell>.")
    assert text.startswith("<!-- Written by tools/make_policy_figure.py") and "var(--at-sim)" in text
    assert "<figcaption>Each dot is a &lt;cell&gt;.</figcaption>" in text
    assert text.isascii()


def test_the_documentation_s_figures_are_the_tool_s():
    figure = tool()
    spec = json.loads((ROOT / "docs" / "policy_effect.json").read_text())
    assert (ROOT / "docs" / "_static" / "policy-cells.svg").read_text() == figure.cells_picture(spec, figure.LIGHT)
    assert len(spec["cells"]["best"]) == len(spec["cells"]["simulated"]) == len(spec["cells"]["level"])
    assert all(len(row["simulated"]) == len(spec["seeds"]["numbers"]) for row in spec["seeds"]["rows"])
