#!/usr/bin/env python3
"""The figures of the documentation's front page, written from their sources.

    python tools/make_front_page.py            write the files
    python tools/make_front_page.py --check    exit 1 when a file is not what the sources give

* ``docs/_front-choice.md`` and ``docs/_static/front-choice.svg``: one choice of the 36-zone example, counted two
  ways.  The numbers are those of ``docs/front_page.json``, which holds what ``atgraph explain`` printed for that
  trip; an end-to-end test compares the file with the command.  The page shows the figure with a switch between
  the two ways; the SVG shows both, for the README.
* ``docs/_front-levels.md`` and ``docs/_static/front-levels.svg``: the model's steps at every expectation level,
  simulated or computed as exact expectations, and how much of the noise in a policy's effect each level leaves.
  The steps are the engine's list, the boundaries ``atgraph.execution``'s, and the measured shares (the stops a
  level integrates, the noise left) entries of ``docs/numbers.json``.  The two groups in front of the stops and
  trips are drawn as one block each, with the share of the block's steps a level integrates by worlds (``stage5``,
  ``stage6``).  The levels still under development (``UNDER_DEVELOPMENT``) are drawn under the others, with what
  a coming level is to integrate hatched; the levels ahead (``NEXT``), when there are any, under those.

The README timing diagram illustrates how schedules are grouped by a trip's departure period or by the pair of
periods when the preceding trip can affect its parking origin. Its links have no numerical weights.

Both pages are fragments that ``docs/index.md`` includes, so the front page cannot say something else than the
software does.
"""

from __future__ import annotations

import html
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
SOURCE = DOCS / "front_page.json"

# The first four slots of the documentation's categorical palette, in their fixed order (light, dark), and the
# colour of a label printed on each fill.  A mode keeps its slot wherever it is drawn.
SLOTS = [("#2a78d6", "#3987e5", "#ffffff"), ("#eb6834", "#d95926", "#ffffff"), ("#1baf7a", "#199e70", "#ffffff")]
SLOTS.append(("#eda100", "#c98500", "#0b0b0b"))
LABEL_FROM = 0.08  # a block narrower than this share prints no label: its value is in the legend


def parts(choice):
    """The alternatives that can be chosen: (name, probability, where its block starts), in the step's order."""
    out, start = [], 0.0
    for name, p in zip(choice["alternatives"], choice["probabilities"]):
        if p > 0:
            out.append((name, p, start))
        start += p
    if len(out) > len(SLOTS):
        raise SystemExit(
            f"{SOURCE.name}: {len(out)} alternatives with a probability; the figure has {len(SLOTS)} colours"
        )
    return out


def percent(p):
    return f"{100 * p:.1f}%"


def choice_fragment(choice):
    segments = parts(choice)
    draw, chosen = choice["draw"], choice["chosen"]
    period = {"EA": "early in the morning", "AM": "in the morning", "MD": "at midday", "PM": "in the afternoon"}
    when = period.get(choice["departure_period"], "in the evening")
    spoken = ", ".join(f"{name} {percent(p)}" for name, p, _ in segments)
    lines = [
        "<!-- Written by tools/make_front_page.py from docs/front_page.json. Do not edit: run the tool. -->",
        '<figure class="at-choice" aria-labelledby="at-choice-title">',
        '<figcaption id="at-choice-title">One trip, counted two ways</figcaption>',
        f'<p class="at-choice-what">Trip {choice["trip"]} of household {choice["household"]} goes from zone '
        f"{choice['origin_zone']} to zone {choice['destination_zone']} {when}. The trip mode choice step gives it "
        "these probabilities.</p>",
        '<div class="at-toggle" role="radiogroup" aria-label="How the trip is counted">',
        '<label><input type="radio" name="at-mode" value="simulate" checked> Simulate</label>',
        '<label><input type="radio" name="at-mode" value="expect"> Expect</label>',
        "</div>",
        '<div class="at-plot">',
        f'<div class="at-bar" role="group" aria-label="Probabilities of the trip\'s mode: {html.escape(spoken)}">',
    ]
    for slot, (name, p, _start) in enumerate(segments, 1):
        classes = f"at-seg at-s{slot}" + (" at-chosen" if name == chosen else "")
        label = f"<b>{percent(p)}</b>" if p >= LABEL_FROM else ""
        tip = f"{name} {percent(p)}"
        lines.append(
            f'<span class="{classes}" style="flex-grow:{p:.6f}" tabindex="0" data-tip="{html.escape(tip)}" '
            f'aria-label="{html.escape(tip)}">{label}</span>'
        )
    lines += [
        "</div>",
        f'<div class="at-draw" style="left:{100 * draw:.3f}%"><span>draw {draw:.3f}</span></div>',
        "</div>",
        '<ul class="at-legend">',
    ]
    for slot, (name, p, _start) in enumerate(segments, 1):
        value = "" if p >= LABEL_FROM else f" <span>{percent(p)}</span>"
        lines.append(f'<li><i class="at-s{slot}"></i>{html.escape(name)}{value}</li>')
    lines += [
        "</ul>",
        f'<p class="at-says at-says-simulate"><code>--expect off</code> The random number {draw:.3f} falls on '
        f"{html.escape(chosen)}. The trip is counted there.</p>",
        '<p class="at-says at-says-expect"><code>--expect stage1</code> Nothing is drawn. The trip is counted in '
        "every mode, by its probability.</p>",
        '<details class="at-numbers"><summary>The numbers</summary>',
        "<table><thead><tr><th>Mode</th><th>Probability</th><th>Running sum</th></tr></thead><tbody>",
    ]
    for name, p, start in segments:
        mark = " (the draw falls here)" if name == chosen else ""
        lines.append(f"<tr><td>{html.escape(name)}{mark}</td><td>{p:.6f}</td><td>{start + p:.6f}</td></tr>")
    lines += [
        "</tbody></table>",
        f"<p>The draw is {draw:.6f}. The other {len(choice['alternatives']) - len(segments)} modes of the model "
        "are not available to this trip and have probability zero.</p>",
        "</details>",
        "</figure>",
    ]
    return "\n".join(lines) + "\n"


def choice_svg(choice):
    """Both ways in one picture, for a page that runs no style sheet of ours: the README."""
    segments = parts(choice)
    draw, chosen = choice["draw"], choice["chosen"]
    width, left, bar_width, height = 760, 20, 720, 28
    ink, soft, mute, paper = "#1b1f24", "#57606a", "#c8ccd1", "#ffffff"

    def bar(y, only):
        out = []
        for slot, (name, p, start) in enumerate(segments):
            x = left + bar_width * start
            w = bar_width * p
            lit = only is None or name == only
            fill = SLOTS[slot][0] if lit else mute
            text = SLOTS[slot][2] if lit else ink
            out.append(
                f'<rect x="{x + 1:.2f}" y="{y}" width="{max(w - 2, 1):.2f}" height="{height}" rx="4" fill="{fill}"/>'
            )
            if p >= LABEL_FROM:
                out.append(
                    f'<text x="{x + 9:.2f}" y="{y + 19}" font-size="13" font-weight="600" fill="{text}">'
                    f"{percent(p)}</text>"
                )
        return out

    x_draw = left + bar_width * draw
    title = "One trip, counted two ways"
    simulate = "Draw one mode. Count the whole trip in that mode."
    expect = "Split the trip count across modes according to their probabilities."
    caption = "Bar widths show the same mode probabilities in both rows."
    body = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} 245" width="{width}" height="245" '
        'role="img" aria-labelledby="choice-title choice-description" '
        'font-family="system-ui, -apple-system, Segoe UI, sans-serif">',
        f'<title id="choice-title">{title}</title>',
        f'<desc id="choice-description">{simulate} Draw {draw:.3f} selects {html.escape(chosen)}. {expect}</desc>',
        f'<rect width="{width}" height="245" fill="{paper}"/>',
        f'<text x="{left}" y="24" font-size="14" font-weight="600" fill="{ink}">Simulate</text>',
        f'<text x="{left + 78}" y="24" font-size="13" fill="{ink}">{simulate}</text>',
        f'<text x="{left + bar_width}" y="24" text-anchor="end" font-size="12" fill="{soft}">--expect off</text>',
        *bar(36, chosen),
        f'<path d="M{x_draw:.2f} 68 l-6 9 h12 z" fill="{ink}"/>',
        f'<text x="{x_draw:.2f}" y="92" font-size="12" text-anchor="middle" fill="{ink}">'
        f"Draw {draw:.3f} &#8594; {html.escape(chosen)}</text>",
        f'<text x="{left}" y="120" font-size="14" font-weight="600" fill="{ink}">Expect</text>',
        f'<text x="{left + 78}" y="120" font-size="13" fill="{ink}">{expect}</text>',
        f'<text x="{left + bar_width}" y="120" text-anchor="end" font-size="12" fill="{soft}">--expect stage1</text>',
        *bar(132, None),
    ]
    x = left
    for slot, (name, p, _start) in enumerate(segments):
        value = "" if p >= LABEL_FROM else f" {percent(p)}"
        body.append(f'<rect x="{x}" y="177" width="12" height="12" rx="3" fill="{SLOTS[slot][0]}"/>')
        body.append(f'<text x="{x + 18}" y="188" font-size="12" fill="{ink}">{html.escape(name)}{value}</text>')
        x += 18 + 7.4 * len(name + value) + 22
    body.extend(
        [
            f'<text x="{left}" y="212" font-size="12" fill="{ink}">{caption}</text>',
            f'<text x="{left}" y="232" font-size="11" fill="{soft}">Trip {choice["trip"]} of household '
            f"{choice['household']} ({html.escape(choice['example'])}).</text>",
        ]
    )
    body.append("</svg>")
    return "\n".join(body) + "\n"


# ---------------------------------------------------------------------------------------- the levels figure
NUMBERS = DOCS / "numbers.json"

# The steps of stops and trips, one cell each: that is where the levels differ, and where half of a run's choices
# are made.  The retry of trip purpose and destination (for the few trips that found no destination) is drawn with
# the destination.  (label, the steps of the cell)
TRIP_CELLS = [
    ("stop frequency", ["stop_frequency"]),
    ("purpose", ["trip_purpose"]),
    ("destination", ["trip_destination", "trip_purpose_and_destination"]),
    ("scheduling", ["trip_scheduling_choice"]),
    ("departure", ["trip_departure_choice"]),
    ("mode", ["trip_mode_choice"]),
    ("parking", ["parking_location"]),
]

# The levels ahead, drawn under the ones the software has.  Not in this version: no option selects them.
# (name, status, what they add, the share of the day pattern and tours block they would integrate, the trip cells
# they would integrate beyond the levels the software has)
NEXT = []

# The steps in front of a level's boundary that a level can integrate (by worlds), by the names
# ``atgraph.execution.INTEGRATED`` gives them.
WORLD_STEPS = {
    "tour_mode_choice_simulate": "tour mode choice",
    "atwork_subtour_mode_choice": "at-work subtour mode choice",
    "stop_frequency": "stop frequency",
}

# the levels whose destination cell is partly computed: the numbers of stops they integrate (docs/numbers.json).
# Inside each of its worlds stage5 integrates the stops stage4 does, and stage6 those stage3 does: their cells show
# those levels' shares, counted on the run's own trips.
STOPS = {
    "stage3": "arc36_stage3_stops",
    "stage4": "arc36_stage4_stops",
    "stage5": "arc36_stage4_stops",
    "stage6": "arc36_stage3_stops",
}
# the noise each level leaves: the Fulton subset's comparison, by the measure the policy page uses on the full
# region (the trips that start and that end in each zone)
NOISE = {
    "stage1": "fulton_policy_stage1_left",
    "stage2": "fulton_policy_stage2_left",
    "stage3": "fulton_policy_stage3_left",
    "stage4": "fulton_policy_stage4_left",
    "stage5": "fulton_policy_stage5_left",
    "stage6": "fulton_policy_stage6_left",
}


# The levels the software has that are still being extended: drawn under the others, below a dashed line.  In
# their rows what a coming level is to integrate is hatched: the steps of PLANNED_DAY in the day pattern and tours,
# every step of the stops and trips they simulate, and of the destinations the share that the other levels compute
# and they do not.  What no level is planned to take on stays grey.
UNDER_DEVELOPMENT = ("stage6",)
# the tours' destinations and times, which a coming level is to integrate after the tour modes
PLANNED_DAY = (
    "mandatory_tour_scheduling",
    "joint_tour_destination",
    "joint_tour_scheduling",
    "non_mandatory_tour_destination",
    "non_mandatory_tour_scheduling",
    "atwork_subtour_destination",
    "atwork_subtour_scheduling",
)
UNDER_DEVELOPMENT_TITLE = "Under development"
PLANNED = "planned or in research"
EXACT = "exact expectation"

NOT_MEASURED = "not measured"  # a level whose noise the comparison has not measured yet
# the names of what is behind the boundaries and of the stops, as ``atgraph.execution.INTEGRATED`` gives them
_BEHIND = [
    ("trip_scheduling_choice", "trip scheduling"),
    ("trip_departure_choice", "trip departure"),
    ("trip_mode_choice", "trip mode choice"),
    ("parking_location", "parking location"),
]
_STOP_NAMES = ["the last stop of each tour leg", "the first stop of each leg with two stops"]


def count(numbers, name):
    return int(numbers[name]["text"].replace(",", ""))


def share(numbers, name):
    text = numbers[name]["text"]
    if not text.endswith("%"):
        raise SystemExit(f"{NUMBERS.name}: {name} is not a share: {text}")
    return float(text[:-1]) / 100


def levels_model(numbers):
    """The figure's content: the groups of steps and, for every level, each group's state."""
    sys.path.insert(0, str(ROOT / "src"))
    from atgraph import execution
    from atgraph.engine.run import steps as engine_steps

    names = [*engine_steps.ADAPTERS, *engine_steps.TAIL]
    first_long, first_day, first_trip = (names.index(n) for n in ("school_location", "cdap_simulate", "stop_frequency"))
    last_choice = names.index("parking_location")
    trip_steps = [step for _, steps in TRIP_CELLS for step in steps]
    if trip_steps != names[first_trip : last_choice + 1]:
        raise SystemExit("make_front_page: the steps of stops and trips are not those of TRIP_CELLS; draw them again")
    groups = {
        "tables": names[:first_long],
        "long": names[first_long:first_day],
        "day": names[first_day:first_trip],
        "outputs": names[last_choice + 1 :],
    }
    destinations = count(numbers, "arc36_trip_destination_choices")
    rows = []
    for level in execution.LEVELS:
        boundary = len(names) - 1 if level == "off" else names.index(execution.BOUNDARY[level])
        if boundary < first_trip:
            raise SystemExit(f"make_front_page: {level} computes steps in front of the stops; draw the blocks again")
        integrated = set(execution.INTEGRATED[level])
        unknown = integrated - set(WORLD_STEPS.values()) - {name for _, name in _BEHIND} - set(_STOP_NAMES)
        if unknown:
            raise SystemExit(f"make_front_page: {level} integrates {sorted(unknown)}; draw them")
        for step in groups["long"]:
            if WORLD_STEPS.get(step) in integrated:
                raise SystemExit(f"make_front_page: {level} integrates a long-term step; draw the block again")
        day = sum(WORLD_STEPS.get(step) in integrated for step in groups["day"]) / len(groups["day"])
        cells = []
        for label, steps in TRIP_CELLS:
            simulated = [names.index(step) <= boundary and WORLD_STEPS.get(step) not in integrated for step in steps]
            if all(simulated) != any(simulated):
                raise SystemExit(f"make_front_page: {level} splits the cell {label}; draw it again")
            computed = 0.0 if simulated[0] else 1.0
            if label == "destination" and level in STOPS:
                computed = count(numbers, STOPS[level]) / destinations
            cells.append((label, steps, computed))
        has_stops = "the last stop of each tour leg" in execution.INTEGRATED[level]
        if has_stops != (level in STOPS):
            raise SystemExit(f"make_front_page: the stops {level} integrates are not those of STOPS")
        planned_day, planned = 0.0, {}
        if level in UNDER_DEVELOPMENT:
            if any(WORLD_STEPS.get(step) in integrated for step in PLANNED_DAY):
                raise SystemExit(f"make_front_page: {level} integrates a step of PLANNED_DAY; draw the block again")
            planned_day = sum(step in PLANNED_DAY for step in groups["day"]) / len(groups["day"])
            others = [r for r in rows if r["level"] not in UNDER_DEVELOPMENT]
            for label, _steps, computed in cells:
                if computed <= 0:
                    planned[label] = 1.0
                elif computed < 1:  # the share the other levels compute and this one does not
                    most = max(dict((c[0], c[2]) for c in r["cells"])[label] for r in others)
                    planned[label] = max(most - computed, 0.0)
        if level == "off":
            noise, noise_text = 1.0, "100%"
        elif level in NOISE and NOISE[level] in numbers and not numbers[NOISE[level]].get("pending"):
            noise, noise_text = share(numbers, NOISE[level]), numbers[NOISE[level]]["text"]
        else:
            noise, noise_text = None, NOT_MEASURED
        rows.append(
            {
                "level": level,
                "default": level == execution.DEFAULT_LEVEL,
                "day": day,
                "cells": cells,
                "planned_day": planned_day,
                "planned": planned,
                "noise": noise,
                "noise_text": noise_text,
            }
        )
    return groups, rows


def computed_style(computed, planned=0.0):
    """The fill of a cell: simulated, an exact expectation, planned, or several (from the left: simulated, planned,
    computed)."""
    simulated = 1 - computed - planned
    if planned >= 1:
        return "at-plan", ""
    if computed >= 1:
        return "at-exp", ""
    if planned <= 0:
        if computed <= 0:
            return "at-sim", ""
        split = 100 * simulated
        return "at-sim", (
            f' style="background:linear-gradient(90deg,var(--at-sim) 0 {split:.1f}%,var(--at-s1) {split:.1f}% 100%)"'
        )
    a, b = 100 * simulated, 100 * (simulated + planned)
    return "at-sim", (
        f' style="background:linear-gradient(90deg,var(--at-sim) 0 {a:.1f}%,transparent {a:.1f}% {b:.1f}%,'
        f'var(--at-s1) {b:.1f}% 100%),repeating-linear-gradient(135deg,var(--at-s1) 0 4px,var(--at-plan) 4px 8px)"'
    )


def percent_text(value):
    return f"{100 * value:.0f}%"


def execution_integrated(level):
    """What ``atgraph.execution`` says a level integrates."""
    sys.path.insert(0, str(ROOT / "src"))
    from atgraph import execution

    return set(execution.INTEGRATED[level])


def levels_fragment(numbers):
    groups, rows = levels_model(numbers)
    n_long, n_day = len(groups["long"]), len(groups["day"])
    head = [
        '<span class="at-end"></span>',
        f'<span class="at-long">long term<br>{n_long} steps</span>',
        f'<span class="at-day">day pattern and tours<br>{n_day} steps</span>',
    ]
    for k, (label, _steps) in enumerate(TRIP_CELLS):
        top, bottom = (label, "&nbsp;") if k % 2 == 0 else ("&nbsp;", label)
        first = " at-first" if k == 0 else ""
        head.append(f'<span class="at-trip{first}">{top}<br>{bottom}</span>')
    head.append('<span class="at-end at-first"></span>')
    lines = [
        "<!-- Written by tools/make_front_page.py from the engine's steps, the levels' boundaries and"
        " docs/numbers.json. Do not edit: run the tool. -->",
        '<div class="at-levels" role="img" aria-label="The model\'s steps at every expectation level: simulated, or '
        "computed as exact expectations, and how much of the noise in a policy's effect each level leaves\">",
        '<div class="at-row at-head"><code></code><small></small><div class="at-strip">'
        + "".join(head)
        + '</div><div class="at-noise">noise left in a<br>policy\'s effect</div></div>',
    ]

    def front(level, plan_day=0.0, day_computed=0.0, day_planned=0.0):
        day_style = ""
        what = "simulated"
        if day_planned:
            _kind, day_style = computed_style(day_computed, day_planned)
            steps = " and ".join(
                WORLD_STEPS[step] for step in groups["day"] if WORLD_STEPS.get(step) in execution_integrated(level)
            )
            what = f"{steps}: {EXACT}, by worlds; the tours' destinations and times: {PLANNED}; the rest simulated"
        elif plan_day:
            split = 100 * (1 - plan_day)
            day_style = (
                f' style="background:linear-gradient(90deg,var(--at-sim) 0 {split:.1f}%,transparent '
                f'{split:.1f}%),repeating-linear-gradient(135deg,var(--at-s1) 0 4px,var(--at-plan) 4px 8px)"'
            )
            what = "planned or in research"
        elif day_computed:
            _kind, day_style = computed_style(day_computed)
            steps = " and ".join(
                WORLD_STEPS[step] for step in groups["day"] if WORLD_STEPS.get(step) in execution_integrated(level)
            )
            what = f"{steps}: {EXACT}, by worlds; the rest simulated"
        tables = '<span class="at-end" title="initializing the tables: no choice"></span>'
        long_ = f'<span class="at-sim at-long" title="long term, {n_long} steps: simulated"></span>'
        day = f'<span class="at-sim at-day"{day_style} title="day pattern and tours, {n_day} steps: {what}"></span>'
        return [tables, long_, day]

    developing = [row for row in rows if row["level"] in UNDER_DEVELOPMENT]
    for row in [row for row in rows if row["level"] not in UNDER_DEVELOPMENT] + developing:
        if developing and row is developing[0]:
            lines.append(f'<div class="at-next"><p>{UNDER_DEVELOPMENT_TITLE}</p>')
        cells = front(row["level"], day_computed=row["day"], day_planned=row["planned_day"])
        for k, (label, steps, computed) in enumerate(row["cells"]):
            planned = row["planned"].get(label, 0.0)
            kind, style = computed_style(computed, planned)
            if planned >= 1:
                what = PLANNED
            elif computed <= 0:
                what = "simulated"
            elif computed >= 1:
                what = EXACT
            elif planned > 0:
                what = (
                    f"{percent_text(computed)} of the stops: {EXACT}; {percent_text(planned)}: {PLANNED}; "
                    "the rest simulated"
                )
            else:
                what = f"{percent_text(computed)} of the stops: {EXACT}; the rest simulated"
            first = " at-first" if k == 0 else ""
            title = " and ".join(step.replace("_", " ") for step in steps)
            cells.append(f'<span class="{kind}{first}"{style} title="{title}: {what}"></span>')
        cells.append('<span class="at-end at-first" title="writing the outputs: no choice"></span>')
        default = "<small>default</small>" if row["default"] else "<small></small>"
        bar = (
            ""
            if row["noise"] is None
            else f'<span class="at-track"><i style="width:{100 * row["noise"]:.1f}%"></i></span>'
        )
        lines.append(
            f'<div class="at-row"><code>{row["level"]}</code>{default}<div class="at-strip">{"".join(cells)}</div>'
            f'<div class="at-noise">{bar}{row["noise_text"]}</div></div>'
        )
    if developing:
        lines.append("</div>")
    if NEXT:
        lines.append('<div class="at-next"><p>What comes next (not in this version)</p>')
    for name, status, adds, plan_day, plan_cells in NEXT:
        cells = front(name, plan_day)
        for k, (label, steps) in enumerate(TRIP_CELLS):
            first = " at-first" if k == 0 else ""
            title = " and ".join(step.replace("_", " ") for step in steps)
            if label in plan_cells:
                cells.append(f'<span class="at-plan{first}" title="{title}: {status}"></span>')
            else:
                cells.append(f'<span class="at-exp{first}" title="{title}: {EXACT}"></span>')
        cells.append('<span class="at-end at-first"></span>')
        lines.append(
            f'<div class="at-row"><code>{name}</code><small>{status}</small><div class="at-strip">{"".join(cells)}'
            f'</div><div class="at-noise at-adds">{adds}</div></div>'
        )
    planned = f' <span><i class="at-plan"></i>{PLANNED}</span>' if NEXT or developing else ""
    lines += [
        *(["</div>"] if NEXT else []),
        f'<p class="at-key"><span><i class="at-sim"></i>simulated</span> <span><i class="at-exp"></i>{EXACT}'
        f'</span>{planned} <span><i class="at-end">'
        "</i>no choice: tables and outputs</span></p>",
        "</div>",
    ]
    return "\n".join(lines) + "\n"


def levels_svg(numbers):
    """The same figure for a page that runs no style sheet of ours: the README."""
    _, rows = levels_model(numbers)
    ink, soft, line, paper, track = "#1b1f24", "#57606a", "#d0d7de", "#ffffff", "#eaeef2"
    sim, exp, plan = "#8c959f", "#2a78d6", "#a9c9ef"
    width, x0, strip_right, noise_x = 780, 128, 640, 656
    gap, sep, cell_h, row_h = 3, 9, 20, 30
    end_w, long_w, day_w = 12, 52, 104
    inner = strip_right - x0 - 2 * end_w - long_w - day_w - 2 * sep - 2 * gap - (len(TRIP_CELLS) - 1) * gap
    trip_w = inner / len(TRIP_CELLS)
    xs, x = {}, x0
    for key, w, after in (("tables", end_w, gap), ("long", long_w, gap), ("day", day_w, sep)):
        xs[key] = (x, w)
        x += w + after
    for label, _steps in TRIP_CELLS:
        xs[label] = (x, trip_w)
        x += trip_w + gap
    xs["outputs"] = (x - gap + sep, end_w)
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} HEIGHT" width="{width}" height="HEIGHT" '
        'role="img" aria-label="The model\'s steps at every expectation level: simulated, or computed as exact '
        "expectations, and how much of the noise in a policy's effect each level leaves\" "
        'font-family="system-ui, -apple-system, Segoe UI, sans-serif">',
        '<defs><pattern id="plan" width="8" height="8" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">'
        f'<rect width="8" height="8" fill="{plan}"/><rect width="4" height="8" fill="{exp}"/></pattern></defs>',
        f'<rect width="{width}" height="HEIGHT" fill="{paper}"/>',
    ]

    def text(words, x, y, size=11.5, fill=soft, anchor="start", weight="", family=""):
        extra = (f' font-weight="{weight}"' if weight else "") + (f' font-family="{family}"' if family else "")
        out.append(
            f'<text x="{x:.1f}" y="{y}" font-size="{size}" fill="{fill}" text-anchor="{anchor}"{extra}>{words}</text>'
        )

    def heading(first, last, words):
        left = xs[first][0]
        right = sum(xs[last])
        x = (left + right) / 2
        baseline = 23 if len(words) == 1 else 13
        for i, word in enumerate(words):
            text(word, x, baseline + 15 * i, size=13, fill=ink, anchor="middle")
        out.append(f'<path d="M{left + 1:.1f} 36.5 H{right - 1:.1f}" stroke="{line}" fill="none"/>')

    heading("long", "long", ("Long-term", "choices"))
    heading("day", "day", ("Day pattern", "and tours"))
    heading(TRIP_CELLS[0][0], TRIP_CELLS[-1][0], ("Stops and trips",))
    text("Noise left", noise_x, 23, size=13, fill=ink)

    def cell(key, y, fill, outline=False):
        x, w = xs[key]
        extra = f' stroke="{line}"' if outline else ""
        out.append(
            f'<rect x="{x + (0.5 if outline else 0):.1f}" y="{y + (0.5 if outline else 0)}" '
            f'width="{w - (1 if outline else 0):.1f}" height="{cell_h - (1 if outline else 0)}" rx="3" '
            f'fill="{fill}"{extra}/>'
        )

    def split(key, y, right_share, right_fill):
        x, w = xs[key]
        cut = w * (1 - right_share)
        out.append(f'<rect x="{x:.1f}" y="{y}" width="{w:.1f}" height="{cell_h}" rx="3" fill="{right_fill}"/>')
        out.append(
            f'<path d="M{x + 3:.1f} {y}h{cut - 3:.1f}v{cell_h}h{-(cut - 3):.1f}a3 3 0 0 1 -3 -3v{-(cell_h - 6)}'
            f'a3 3 0 0 1 3 -3z" fill="{sim}"/>'
        )

    def parts(key, y, computed, planned=0.0):
        """A cell from the left: simulated, planned (hatched), computed; each part only when it has a share."""
        x, w = xs[key]
        fills = [(sim, 1 - computed - planned), ("url(#plan)", planned), (exp, computed)]
        shown = [(fill, size) for fill, size in fills if size > 1e-9]
        if len(shown) == 1:
            cell(key, y, shown[0][0])
            return
        out.append(f'<rect x="{x:.1f}" y="{y}" width="{w:.1f}" height="{cell_h}" rx="3" fill="{shown[-1][0]}"/>')
        edges, total = [], 0.0
        for fill, size in shown[:-1]:
            total += size
            edges.append((fill, w * total))
        for fill, cut in reversed(edges):  # the widest first, each narrower part over it
            out.append(
                f'<path d="M{x + 3:.1f} {y}h{cut - 3:.1f}v{cell_h}h{-(cut - 3):.1f}a3 3 0 0 1 -3 -3v{-(cell_h - 6)}'
                f'a3 3 0 0 1 3 -3z" fill="{fill}"/>'
            )

    def name(level, y, small):
        text(
            level, 20, y + 15, size=13, fill=ink, weight="600", family="ui-monospace, SFMono-Regular, Menlo, monospace"
        )
        if small:
            text(small, 72, y + 15, size=11)

    y = 44
    developing = [row for row in rows if row["level"] in UNDER_DEVELOPMENT]
    for row in [row for row in rows if row["level"] not in UNDER_DEVELOPMENT] + developing:
        if developing and row is developing[0]:
            out.append(
                f'<line x1="20" x2="{width - 20}" y1="{y + 2}" y2="{y + 2}" stroke="{line}" stroke-dasharray="3 3"/>'
            )
            text(UNDER_DEVELOPMENT_TITLE, x0, y + 21)
            y += 30
        name(row["level"], y, "default" if row["default"] else "")
        cell("tables", y, paper, True)
        cell("long", y, sim)
        parts("day", y, row["day"], row["planned_day"])
        for label, _steps, computed in row["cells"]:
            parts(label, y, computed, row["planned"].get(label, 0.0))
        cell("outputs", y, paper, True)
        if row["noise"] is None:
            text(row["noise_text"], noise_x, y + 15, size=11.5)
        else:
            out.append(f'<rect x="{noise_x}" y="{y + 6}" width="56" height="8" rx="4" fill="{track}"/>')
            out.append(
                f'<rect x="{noise_x}" y="{y + 6}" width="{max(56 * row["noise"], 8):.1f}" height="8" rx="4" '
                f'fill="{ink}"/>'
            )
            text(row["noise_text"], noise_x + 64, y + 15, size=12.5, fill=ink)
        y += row_h
    if NEXT:
        out.append(
            f'<line x1="20" x2="{width - 20}" y1="{y + 2}" y2="{y + 2}" stroke="{line}" stroke-dasharray="3 3"/>'
        )
        text("What comes next (not in this version)", x0, y + 21)
        y += 30
    for level, status, adds, plan_day, plan_cells in NEXT:
        name(level, y, status)
        cell("tables", y, paper, True)
        cell("long", y, sim)
        if plan_day:
            split("day", y, plan_day, "url(#plan)")
        else:
            cell("day", y, sim)
        for label, _steps in TRIP_CELLS:
            cell(label, y, "url(#plan)" if label in plan_cells else exp)
        cell("outputs", y, paper, True)
        first, _, rest = adds.partition(", ") if len(adds) > 22 else (adds, "", "")
        if rest:
            text(first + ",", noise_x, y + 9, size=11.5)
            text(rest, noise_x, y + 22, size=11.5)
        else:
            text(first, noise_x, y + 15, size=11.5)
        y += row_h
    y += 10
    x = 20
    key = [("simulated", sim, False), (EXACT, exp, False)]
    if NEXT or developing:
        key.append((PLANNED, "url(#plan)", False))
    key.append(("no choice: tables and outputs", paper, True))
    for words, fill, outline in key:
        extra = f' stroke="{line}"' if outline else ""
        out.append(f'<rect x="{x + 0.5}" y="{y + 0.5}" width="11" height="11" rx="3" fill="{fill}"{extra}/>')
        text(words, x + 18, y + 10.5, size=12)
        x += 18 + 6.1 * len(words) + 16
    y += 32
    seeds = numbers["fulton_policy_seeds"]["text"]
    text(
        "Noise left: the variance between seeds of a policy's effect on the trips that start and that end in each "
        "zone,",
        20,
        y,
        size=11,
    )
    text(
        f"by group of modes, as a share of the simulation's (the Fulton subset of the Atlanta region, {seeds} seeds).",
        20,
        y + 15,
        size=11,
    )
    height = y + 26
    out.append("</svg>")
    return "\n".join(out).replace("HEIGHT", str(height)) + "\n"


# ----------------------------------------------------------------------------------------------- the speed figure
# The same model and inputs, run by ActivitySim and by ATGraph with the same number of processes, every step
# simulated.  (title, its size, the entry of the processes, ActivitySim's time, ATGraph's time; docs/numbers.json)
SPEED = [
    (
        "Full Atlanta region",
        "{full_households} households, {full_zones} zones",
        "speed_region_processes",
        "speed_region_activitysim_time",
        "speed_region_atgraph_time",
    ),
    (
        "Fulton County",
        "{fulton_subset_households} households, {fulton_zones} zones",
        "speed_small_processes",
        "fulton_activitysim_time",
        "speed_fulton_atgraph_time",
    ),
    (
        "36 zones",
        "{arc36_households} households",
        "speed_small_processes",
        "arc36_activitysim_time",
        "speed_arc36_atgraph_time",
    ),
]
LONGEST = 0.74  # the longer bar of a pair takes this share of its track; its time is printed after it
TIMES = "&#215;"  # the multiplication sign, as a character reference: the repository's files are ASCII
WORDS = {1: "one process", 2: "two processes", 4: "four processes", 6: "six processes", 8: "eight processes"}


def measured(numbers, name):
    entry = numbers[name]
    if entry.get("pending") or "seconds" not in entry:
        raise SystemExit(f"make_front_page: {name} is still to be measured")
    return entry["seconds"], entry["text"]


def faster_text(ratio):
    """How many times ActivitySim's time ATGraph's is: one decimal (15.7&#215; faster)."""
    return f"{ratio:.1f}{TIMES} faster"


def speed_pairs(numbers):
    texts = {name: entry["text"] for name, entry in numbers.items()}
    pairs = []
    for title, size, processes, theirs, ours in SPEED:
        (t_theirs, text_theirs), (t_ours, text_ours) = measured(numbers, theirs), measured(numbers, ours)
        n = int(numbers[processes]["text"])
        for name in (theirs, ours):
            if numbers[name].get("workers", numbers[name].get("processes")) != n:
                raise SystemExit(f"make_front_page: {name} was not measured with {n} processes")
        longest = max(t_theirs, t_ours)
        pairs.append(
            {
                "title": title,
                "size": size.format(**texts),
                "processes": WORDS.get(n, f"{n} processes") + " each",
                "faster": faster_text(t_theirs / t_ours),
                "bars": [
                    ("ActivitySim 1.5.1", text_theirs, LONGEST * t_theirs / longest, "at-theirs"),
                    ("ATGraph", text_ours, LONGEST * t_ours / longest, "at-ours"),
                ],
            }
        )
    return pairs


def speed_fragment(numbers):
    lines = [
        "<!-- Written by tools/make_front_page.py from docs/numbers.json. Do not edit: run the tool. -->",
        '<div class="at-speed">',
    ]
    for pair in speed_pairs(numbers):
        lines.append(
            f'<div class="at-pair"><div class="at-what"><b>{pair["title"]}</b><span>{pair["size"]}</span>'
            f'<span>{pair["processes"]}</span></div><div class="at-bars">'
        )
        for who, text, width, kind in pair["bars"]:
            tag = f'<b class="at-x">{pair["faster"]}</b>' if kind == "at-ours" else ""
            lines.append(
                f'<span class="at-who {kind}">{who}</span><span class="at-bar"><i class="{kind}" '
                f'style="--at-w:{width:.4f}"></i><span>{text}</span>{tag}</span>'
            )
        lines.append("</div></div>")
    lines.append("</div>")
    return "\n".join(lines) + "\n"


def speed_svg(numbers):
    """The same figure for the README."""
    pairs = speed_pairs(numbers)
    ink, soft, line, paper = "#1b1f24", "#57606a", "#d0d7de", "#ffffff"
    # the style sheet's --at-context, --at-hero, --at-hero-ink and --at-hero-tint (the tint over white, as one colour)
    context, hero, hero_ink, tint = "#c7ccd2", "#0d8f5f", "#0b6e4f", "#ddefe9"
    width, left, who_x, bar_x, track = 920, 20, 232, 345, 650
    pair_h = 78
    height = 12 + pair_h * len(pairs) + 8
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
        'role="img" aria-label="'
        + "; ".join(
            f"{p['title']}, {p['processes']}: "
            + ", ".join(f"{b[0]} {b[1]}" for b in p["bars"])
            + ", "
            + p["faster"].replace(TIMES, " times")
            for p in pairs
        )
        + '" font-family="system-ui, -apple-system, Segoe UI, sans-serif">',
        f'<rect width="{width}" height="{height}" fill="{paper}"/>',
    ]
    y = 12
    for pair in pairs:
        out.append(f'<line x1="{left}" x2="{width - left}" y1="{y}" y2="{y}" stroke="{line}"/>')
        out.append(
            f'<text x="{left}" y="{y + 24}" font-size="14" font-weight="600" fill="{ink}">{pair["title"]}</text>'
        )
        out.append(f'<text x="{left}" y="{y + 42}" font-size="12" fill="{soft}">{pair["size"]}</text>')
        out.append(f'<text x="{left}" y="{y + 58}" font-size="12" fill="{soft}">{pair["processes"]}</text>')
        for j, (who, text, share, kind) in enumerate(pair["bars"]):
            by = y + 16 + 26 * j
            ours = kind == "at-ours"
            weight = ' font-weight="600"' if ours else ""
            out.append(
                f'<text x="{who_x}" y="{by + 13}" font-size="12.5" fill="{ink if ours else soft}"{weight}>{who}</text>'
            )
            w = max(track * share, 4)
            out.append(
                f'<path d="M{bar_x} {by}h{w - 4:.1f}a4 4 0 0 1 4 4v10a4 4 0 0 1 -4 4h{-(w - 4):.1f}z" '
                f'fill="{hero if ours else context}"/>'
            )
            weight = ' font-weight="600"' if ours else ""
            out.append(
                f'<text x="{bar_x + w + 8:.1f}" y="{by + 13.5}" font-size="13" fill="{hero_ink if ours else soft}"'
                f"{weight}>{text}</text>"
            )
            if ours:
                # the tag after the time; widths estimated generously, since the reader's font decides them
                tag_x = bar_x + w + 8 + 7.4 * len(text) + 10
                tag_w = 6.9 * len(pair["faster"].replace(TIMES, "x")) + 16
                out.append(f'<rect x="{tag_x:.1f}" y="{by}" width="{tag_w:.1f}" height="18" rx="9" fill="{tint}"/>')
                out.append(
                    f'<text x="{tag_x + tag_w / 2:.1f}" y="{by + 13}" font-size="11.5" font-weight="600" '
                    f'fill="{hero_ink}" text-anchor="middle">{pair["faster"]}</text>'
                )
        y += pair_h
    out.append(f'<line x1="{left}" x2="{width - left}" y1="{y}" y2="{y}" stroke="{line}"/>')
    out.append("</svg>")
    return "\n".join(out) + "\n"


def timing_states_svg():
    """A qualitative example of the single-trip and adjacent-trip marginals in expect.dp."""
    ink, muted, rule = "#1b1f24", "#57606a", "#c8d1db"
    blue, tint = "#215d91", "#f5f8fb"
    title = "How schedule probabilities combine"
    description = (
        "All three schedules put this trip in PM. When the previous departure period matters, "
        "A and B share AM to PM, while C belongs to MD to PM."
    )
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 260" width="760" height="260" role="img" '
        'aria-labelledby="timing-title timing-description" '
        'font-family="system-ui, -apple-system, Segoe UI, sans-serif">',
        f'<title id="timing-title">{title}</title><desc id="timing-description">{description}</desc>',
        '<rect width="760" height="260" fill="#ffffff"/>',
    ]

    def label(x, y, value, size=13, color=ink, weight=400):
        out.append(
            f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{weight}">'
            f"{html.escape(value)}</text>"
        )

    label(20, 29, title, 20, weight=600)
    label(20, 63, "Current period", 14, weight=600)
    label(256, 63, "Previous departure", 12, color=muted)
    label(388, 63, "Current departure", 12, color=muted)
    label(578, 63, "Period pair", 14, weight=600)
    out.append(f'<path d="M20 73 H740" fill="none" stroke="{rule}"/>')
    schedules = [
        ("A", "Earlier in AM", "Earlier in PM", 101, 126),
        ("B", "Later in AM", "Later in PM", 151, 126),
        ("C", "Midday", "Earlier in PM", 201, 201),
    ]
    for name, previous, current, y, pair_y in schedules:
        out.append(
            f'<path d="M213 {y} C193 {y}, 185 151, 160 151 M518 {y} C538 {y}, 548 {pair_y}, 566 {pair_y}" '
            f'fill="none" stroke="{blue}" stroke-opacity="0.7" stroke-width="1.6"/>'
        )
        out.append(f'<rect x="213" y="{y - 17}" width="305" height="34" rx="4" fill="{tint}" stroke="{rule}"/>')
        label(226, y + 5, name, 13, color=blue, weight=600)
        label(256, y + 5, previous)
        label(388, y + 5, current)
    for x, y in [(160, 151), (566, 126), (566, 201)]:
        out.append(f'<circle cx="{x}" cy="{y}" r="3.2" fill="{blue}"/>')
    label(20, 148, "PM", 17, color=blue, weight=600)
    label(20, 170, "P(A) + P(B) + P(C)", 13)
    label(578, 123, "AM to PM", 16, color=blue, weight=600)
    label(578, 145, "P(A) + P(B)")
    label(578, 198, "MD to PM", 16, color=blue, weight=600)
    label(578, 220, "P(C)")
    label(
        20, 248, "Illustrative schedules for the same trip. P(A), P(B) and P(C) denote their probabilities.", 12, muted
    )
    out.append("</svg>")
    return "\n".join(out) + "\n"


def main(argv):
    choice = json.loads(SOURCE.read_text())
    numbers = json.loads(NUMBERS.read_text())["numbers"]
    files = {
        DOCS / "_front-choice.md": choice_fragment(choice),
        DOCS / "_static" / "front-choice.svg": choice_svg(choice),
        DOCS / "_static" / "front-timing.svg": timing_states_svg(),
        DOCS / "_front-levels.md": levels_fragment(numbers),
        DOCS / "_static" / "front-levels.svg": levels_svg(numbers),
        DOCS / "_front-speed.md": speed_fragment(numbers),
        DOCS / "_static" / "front-speed.svg": speed_svg(numbers),
    }
    if "--check" in argv[1:]:
        stale = [str(p.relative_to(ROOT)) for p, text in files.items() if not p.is_file() or p.read_text() != text]
        if stale:
            print(f"make_front_page: not current: {', '.join(stale)}; run the tool")
            return 1
        print(f"make_front_page: {len(files)} files current")
        return 0
    for path, text in files.items():
        path.write_text(text)
    print(f"make_front_page: wrote {', '.join(str(p.relative_to(ROOT)) for p in files)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
