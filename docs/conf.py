"""Sphinx configuration of the ATGraph documentation.

Every measured number in the pages comes from ``numbers.json`` (one entry per number: value, unit, what was
measured, on what hardware, when, by which clock) and is written in a page as ``{{ name }}``.  A name that is not
in the file fails the build, so a number cannot be typed into a page by hand and drift.
"""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
version_file = HERE.parent / "src" / "atgraph" / "_version.py"
release = version_file.read_text().split('"')[1]
version = release

project = "ATGraph"
author = "the ATGraph authors"
copyright = "2026, the ATGraph authors"

extensions = ["myst_parser"]
source_suffix = {".md": "markdown"}
root_doc = "index"
exclude_patterns = ["_build", "_*.md", "**/_*.md"]  # a page fragment that another page includes starts with "_"
nitpicky = True

numbers = json.loads((HERE / "numbers.json").read_text())["numbers"]
myst_enable_extensions = ["substitution", "colon_fence", "deflist", "dollarmath"]
myst_substitutions = {name: entry["text"] for name, entry in numbers.items()}
myst_heading_anchors = 3

html_theme = "pydata_sphinx_theme"
html_title = "ATGraph"
html_static_path = ["_static"]
html_css_files = ["atgraph.css"]
html_theme_options = {
    "logo": {"text": "ATGraph"},
    "navigation_depth": 2,
    "show_toc_level": 2,
    "navbar_align": "left",
    "footer_start": ["copyright"],
    "footer_end": [],
    "secondary_sidebar_items": ["page-toc"],
}
html_sidebars = {"index": [], "validation/index": []}  # pages that are a section by themselves: no section menu
html_show_sourcelink = False
