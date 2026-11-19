#!/usr/bin/env python3
"""The two figures of a policy's effect, written from the numbers of the demonstration.

    python tools/make_policy_figure.py                 write the files
    python tools/make_policy_figure.py --check         fail if they are not what would be written
    python tools/make_policy_figure.py --from FLOWS    first take the numbers from the flows of a demonstration
                                                       (the directory tools/demonstration/runs.py fills; needs numpy)

``docs/policy_effect.json`` holds the figures' words and numbers.  From it:

* ``docs/_policy-cells.md`` and ``docs/_static/policy-cells.svg``: one pair of runs against the best estimate, cell
  by cell, simulated and at a level, as two panels.  A cell is what ``cells`` names (the walk trips that start in a
  zone, say).  Across: the cell's effect as the mean of the level's other seeds.  Up: the effect one pair of runs
  shows at the seed left out.  A dot on the diagonal is a pair of runs that gives the best estimate.
* ``docs/_policy-seeds.md`` and ``docs/_static/policy-seeds.svg``: each mode's total effect at every seed, simulated
  and at the level.  The totals differ by orders of magnitude and their scatter is what the figure is about, so
  every row is drawn around its own centre, the mean of the level's values, on one scale.

The ``.md`` files are the figures for the documentation, in the pages' own colours (light and dark); the ``.svg``
files are the same pictures for the README.
"""

from __future__ import annotations

import importlib.util
import json
import math
import statistics
import sys
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
SOURCE = DOCS / "policy_effect.json"
LIGHT = {
    "sim": "#8c959f",
    "level": "#2a78d6",
    "line": "#d0d7de",
    "soft": "#57606a",
    "ink": "#24292f",
    "surface": "#ffffff",
}
PAGE = {
    "sim": "var(--at-sim)",
    "level": "var(--at-s1)",
    "line": "var(--at-line)",
    "soft": "var(--at-soft)",
    "ink": "var(--pst-color-text-base)",
    "surface": "var(--pst-color-background)",
}
FONT = "Overpass, system-ui, sans-serif"
# numeric character references keep the written files plain ASCII
MINUS, PLUS_MINUS = "&#8722;", "&#177;"


def ticks(low, high, about=6):
    """Round values that span ``low`` to ``high``."""
    span = high - low
    step = 10 ** math.floor(math.log10(span / about))
    for factor in (1, 2, 5, 10):
        if span / (step * factor) <= about:
            step *= factor
            break
    first = math.ceil(low / step - 1e-9) * step
    values = []
    while first <= high + 1e-9 * span:
        values.append(round(first, 10))
        first += step
    return values


def number(value, signed=False):
    """A count of trips as markup: whole when it is large, one decimal when small; a real minus sign."""
    text = f"{abs(value):,.0f}" if abs(value) >= 100 or float(value).is_integer() else f"{abs(value):,.1f}"
    if value < 0 and float(text.replace(",", "")) != 0:
        return MINUS + text
    return ("+" + text) if signed and value > 0 else text


def root_mean_square(values):
    return math.sqrt(statistics.fmean(v * v for v in values))


def opening(width, height, name, spec, colour):
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
        f'role="img" aria-labelledby="at-{name}-title at-{name}-desc" font-family="{FONT}">',
        f'<title id="at-{name}-title">{escape(spec["title"])}</title>',
        f'<desc id="at-{name}-desc">{escape(spec["description"])}</desc>',
        f'<rect width="{width}" height="{height}" fill="{colour["surface"]}"/>',
    ]


def cells_picture(spec, colour):
    """Two panels: one pair of runs against the best estimate, for every cell."""
    cells = spec["cells"]
    best, level = cells["best"], spec["level"]
    series = (("simulated", cells["simulated"], "sim"), (f"--expect {level}", cells["level"], "level"))
    low = min(min(best), min(cells["simulated"]), min(cells["level"]), 0.0)
    high = max(max(best), max(cells["simulated"]), max(cells["level"]), 0.0)
    pad = 0.04 * (high - low)
    low, high = low - pad, high + pad
    width, left, gap, top, bottom = 680, 60, 30, 46, 64
    side = (width - left - 16 - gap) / 2
    height = round(top + side + bottom)
    marks = ticks(low, high, about=5)

    def across(value, origin):
        return origin + side * (value - low) / (high - low)

    def up(value):
        return top + side - side * (value - low) / (high - low)

    out = opening(width, height, "cells", cells, colour)
    for k, (name, values, role) in enumerate(series):
        origin = left + k * (side + gap)
        out.append(f'<g font-size="13" fill="{colour["soft"]}">')
        for value in marks:
            weight, dashes = ("1.5", "") if value == 0 else ("1", ' stroke-dasharray="2 4"')
            x, y = across(value, origin), up(value)
            out.append(
                f'<path d="M{x:.1f} {top}V{top + side:.1f}M{origin} {y:.1f}H{origin + side:.1f}" fill="none" '
                f'stroke="{colour["line"]}" stroke-width="{weight}"{dashes}/>'
            )
            out.append(f'<text x="{x:.1f}" y="{top + side + 18:.1f}" text-anchor="middle">{number(value)}</text>')
            if k == 0:
                out.append(f'<text x="{origin - 8}" y="{y + 4:.1f}" text-anchor="end">{number(value)}</text>')
        out.append("</g>")
        out.append(
            f'<path d="M{across(low, origin):.1f} {up(low):.1f}L{across(high, origin):.1f} {up(high):.1f}" '
            f'fill="none" stroke="{colour["soft"]}" stroke-width="1"/>'
        )
        # every cell is a zero-length stroke with a round cap: one path for thousands of dots
        dots = "".join(f"M{across(x, origin):.1f} {up(y):.1f}h0" for x, y in zip(best, values))
        out.append(
            f'<path d="{dots}" fill="none" stroke="{colour[role]}" stroke-width="{cells.get("dot", 4)}" '
            f'stroke-linecap="round" stroke-opacity="0.7"/>'
        )
        off = root_mean_square([y - x for x, y in zip(best, values)])
        out.append(f'<circle cx="{origin + 6}" cy="{top - 22}" r="4.5" fill="{colour[role]}"/>')
        out.append(f'<text x="{origin + 17}" y="{top - 17.5}" font-size="14.5" fill="{colour["ink"]}">{name}</text>')
        # the upper left of a panel is empty, the cells lie along the diagonal; a halo keeps the grid out of the words
        halo = f'stroke="{colour["surface"]}" stroke-width="5" stroke-linejoin="round" paint-order="stroke"'
        for line, words in enumerate((f"off the line by {number(off)} {escape(cells['unit'])}", "(root mean square)")):
            out.append(
                f'<text x="{origin + 12}" y="{top + 22 + 16 * line}" font-size="13" fill="{colour["soft"]}" {halo}>'
                f"{words}</text>"
            )
    middle = left + side + gap / 2
    out.append(
        f'<text x="{middle:.1f}" y="{top + side + 42:.1f}" font-size="13" fill="{colour["soft"]}" '
        f'text-anchor="middle">{escape(cells["across"])}</text>'
    )
    out.append(
        f'<text transform="translate(16 {top + side / 2:.1f}) rotate(-90)" font-size="13" fill="{colour["soft"]}" '
        f'text-anchor="middle">{escape(cells["up"])}</text>'
    )
    out.append("</svg>")
    return "\n".join(out) + "\n"


def seeds_picture(spec, colour):
    """One row per mode, two lanes per row: the effect at every seed around the row's centre."""
    seeds, level = spec["seeds"], spec["level"]
    rows, words = seeds["rows"], seeds
    width, labels, right, top, row_height, bottom = 680, 150, 66, 56, 58, 48
    centres = [statistics.fmean(row["level"]) for row in rows]
    reach = 1.08 * max(abs(x - c) for row, c in zip(rows, centres) for x in row["simulated"] + row["level"])
    plot = width - labels - right
    height = top + row_height * len(rows) + bottom

    def across(value):
        return labels + plot * (value + reach) / (2 * reach)

    out = opening(width, height, "seeds", words, colour)
    out.append(f'<g font-size="14" fill="{colour["ink"]}">')
    out.append(f'<circle cx="{labels + 5}" cy="22" r="4.5" fill="{colour["sim"]}"/>')
    out.append(f'<text x="{labels + 16}" y="27">simulated, one dot per seed</text>')
    out.append(f'<circle cx="{labels + 222}" cy="22" r="4.5" fill="{colour["level"]}"/>')
    out.append(f'<text x="{labels + 233}" y="27">--expect {escape(level)}, the same seeds</text>')
    out.append("</g>")
    floor = top + row_height * len(rows)
    out.append(f'<g font-size="13" fill="{colour["soft"]}" text-anchor="middle">')
    for value in ticks(-reach, reach):
        weight, dashes = ("1.5", "") if value == 0 else ("1", ' stroke-dasharray="2 4"')
        out.append(
            f'<line x1="{across(value):.1f}" y1="{top - 6}" x2="{across(value):.1f}" y2="{floor}" '
            f'stroke="{colour["line"]}" stroke-width="{weight}"{dashes}/>'
        )
        out.append(f'<text x="{across(value):.1f}" y="{floor + 18}">{number(value, signed=True)}</text>')
    out.append(f'<text x="{labels + plot / 2:.1f}" y="{floor + 37}">{escape(words["axis"])}</text>')
    out.append("</g>")
    for k, (row, centre) in enumerate(zip(rows, centres)):
        y = top + row_height * k
        if k:
            out.append(
                f'<line x1="14" y1="{y}" x2="{width - 14}" y2="{y}" stroke="{colour["line"]}" stroke-width="1"/>'
            )
        out.append(
            f'<text x="{labels - 16}" y="{y + 25}" font-size="14.5" fill="{colour["ink"]}" text-anchor="end">'
            f"{escape(row['label'])}</text>"
        )
        out.append(
            f'<text x="{labels - 16}" y="{y + 43}" font-size="13" fill="{colour["soft"]}" text-anchor="end">'
            f"{number(centre, signed=True)} {escape(words['unit'])}</text>"
        )
        for name, lane, role, what in (("simulated", 20, "sim", "simulated"), ("level", 39, "level", level)):
            values = row[name]
            out.append(
                f'<line x1="{across(min(values) - centre):.1f}" y1="{y + lane}" '
                f'x2="{across(max(values) - centre):.1f}" y2="{y + lane}" '
                f'stroke="{colour[role]}" stroke-width="2" stroke-opacity="0.35" stroke-linecap="round"/>'
            )
            for seed, value in zip(seeds["numbers"], values):
                out.append(
                    f'<circle cx="{across(value - centre):.1f}" cy="{y + lane}" r="4.5" fill="{colour[role]}" '
                    f'stroke="{colour["surface"]}" stroke-width="1.5">'
                    f"<title>seed {seed}, {what}: {number(value, signed=True)}</title></circle>"
                )
            out.append(
                f'<text x="{width - right + 12}" y="{y + lane + 4}" font-size="13" fill="{colour["soft"]}">'
                f"{PLUS_MINUS}{number(statistics.stdev(values))}</text>"
            )
    out.append("</svg>")
    return "\n".join(out) + "\n"


def fragment(name, picture, caption):
    return (
        "<!-- Written by tools/make_policy_figure.py from docs/policy_effect.json. Do not edit: run the tool. -->\n"
        f'<figure class="at-policy at-policy-{name}">\n{picture}<figcaption>{escape(caption)}</figcaption>\n</figure>\n'
    )


def measured(spec, flows):
    """``spec`` with the numbers of both figures taken from the flows of a demonstration."""
    import numpy as np

    path = ROOT / "tools" / "demonstration" / "policy_effect.py"
    module_spec = importlib.util.spec_from_file_location("policy_effect", path)
    policy_effect = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(policy_effect)
    level, cells, seeds = spec["level"], spec["cells"], spec["seeds"]
    periods = cells.get("periods")
    effects, modes, zones = policy_effect.load(flows, cells["by"], ends=cells["kind"] == "ends", periods=periods)
    numbers = sorted(set(effects["off"]) & set(effects[level]))
    one = cells["seed"]
    if one not in numbers or len(numbers) < 3:
        raise SystemExit(f"the flows need seed {one} and at least two more, simulated and at {level}")
    mode = modes.index(cells["mode"])
    part = (mode, ("origins", "destinations").index(cells["side"])) if cells["kind"] == "ends" else (mode,)
    others = np.mean([effects[level][seed][part] for seed in numbers if seed != one], axis=0).ravel()
    simulated, expected = effects["off"][one][part].ravel(), effects[level][one][part].ravel()
    keep = (np.abs(others) > 1e-9) | (np.abs(simulated) > 1e-9) | (np.abs(expected) > 1e-9)
    cells["others"] = len(numbers) - 1
    cells["count"] = int(keep.sum())
    for name, values in (("best", others), ("simulated", simulated), ("level", expected)):
        cells[name] = [round(float(value), 2) for value in values[keep]]
    seeds["numbers"] = numbers
    seeds["rows"] = []
    for k, name in enumerate(modes):
        both = {}
        for key, which in (("simulated", "off"), ("level", level)):
            values = [effects[which][seed][k] for seed in numbers]
            totals = [float((v[0] if cells["kind"] == "ends" else v).sum()) for v in values]
            both[key] = [round(total, 2) for total in totals]
        if any(abs(value) >= 0.5 for value in both["simulated"] + both["level"]):
            seeds["rows"].append({"label": name, **both})
    return spec


def main(argv):
    spec = json.loads(SOURCE.read_text())
    if "--from" in argv[1:]:
        spec = measured(spec, argv[argv.index("--from") + 1])
        SOURCE.write_text(json.dumps(spec, indent=1) + "\n")
        print(f"make_policy_figure: {spec['cells']['count']:,} cells and {len(spec['seeds']['rows'])} modes taken")
    files = {
        DOCS / "_policy-cells.md": fragment("cells", cells_picture(spec, PAGE), spec["cells"]["caption"]),
        DOCS / "_static" / "policy-cells.svg": cells_picture(spec, LIGHT),
        DOCS / "_policy-seeds.md": fragment("seeds", seeds_picture(spec, PAGE), spec["seeds"]["caption"]),
        DOCS / "_static" / "policy-seeds.svg": seeds_picture(spec, LIGHT),
    }
    if "--check" in argv[1:]:
        stale = [
            str(path.relative_to(ROOT))
            for path, text in files.items()
            if not path.is_file() or path.read_text() != text
        ]
        if stale:
            print(f"make_policy_figure: not current: {', '.join(stale)}; run tools/make_policy_figure.py")
            return 1
        print(f"make_policy_figure: {len(files)} files current")
        return 0
    for path, text in files.items():
        path.write_text(text)
    print(f"make_policy_figure: wrote {len(files)} files")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
