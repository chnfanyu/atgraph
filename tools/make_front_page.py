#!/usr/bin/env python3
"""The two figures of the documentation's front page, written from their sources.

    python tools/make_front_page.py            write the files
    python tools/make_front_page.py --check    exit 1 when a file is not what the sources give

* ``docs/_front-choice.md`` and ``docs/_static/front-choice.svg``: one choice of the 36-zone example, counted two
  ways.  The numbers are those of ``docs/front_page.json``, which holds what ``atgraph explain`` printed for that
  trip; an end-to-end test compares the file with the command.  The page shows the figure with a switch between
  the two ways; the SVG shows both, for the README.
* ``docs/_front-levels.md``: every step of the model at every expectation level, simulated or computed as
  probabilities.  The steps are the engine's list and the boundaries are ``atgraph.execution``'s.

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
    body = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} 236" width="{width}" height="236" role="img" '
        f'aria-label="Trip {choice["trip"]}: simulated, the draw {draw:.3f} falls on {chosen}; expected, the trip '
        'is counted in every mode by its probability" font-family="system-ui, -apple-system, Segoe UI, sans-serif">',
        f'<rect width="{width}" height="236" fill="{paper}"/>',
        f'<text x="{left}" y="24" font-size="14" font-weight="600" fill="{ink}">Simulate</text>',
        f'<text x="{left + 72}" y="24" font-size="13" fill="{soft}">--expect off: the random number falls on one '
        "mode; the trip is counted there</text>",
        *bar(36, chosen),
        f'<path d="M{x_draw:.2f} 68 l-6 9 h12 z" fill="{ink}"/>',
        f'<text x="{x_draw:.2f}" y="92" font-size="12" text-anchor="middle" fill="{ink}">draw {draw:.3f}</text>',
        f'<text x="{left}" y="130" font-size="14" font-weight="600" fill="{ink}">Expect</text>',
        f'<text x="{left + 60}" y="130" font-size="13" fill="{soft}">--expect stage1: nothing is drawn; the trip is '
        "counted in every mode, by its probability</text>",
        *bar(142, None),
    ]
    x = left
    for slot, (name, p, _start) in enumerate(segments):
        value = "" if p >= LABEL_FROM else f" {percent(p)}"
        body.append(f'<rect x="{x}" y="196" width="12" height="12" rx="3" fill="{SLOTS[slot][0]}"/>')
        body.append(f'<text x="{x + 18}" y="207" font-size="12" fill="{ink}">{html.escape(name)}{value}</text>')
        x += 18 + 7.4 * len(name + value) + 22
    body.append(
        f'<text x="{left}" y="228" font-size="11" fill="{soft}">Trip {choice["trip"]} of household '
        f"{choice['household']}, 36-zone example: the probabilities of its trip mode choice.</text>"
    )
    body.append("</svg>")
    return "\n".join(body) + "\n"


# the model's steps in groups a reader knows: (label, the first step of the next group)
GROUPS = [
    ("tables", "school_location"),
    ("long term", "cdap_simulate"),
    ("day pattern and tours", "stop_frequency"),
    ("stops and trips", "write_data_dictionary"),
    ("outputs", None),
]


def levels_fragment():
    sys.path.insert(0, str(ROOT / "src"))
    from atgraph import execution
    from atgraph.engine.run import steps as engine_steps

    names = [*engine_steps.ADAPTERS, *engine_steps.TAIL]
    last_choice = names.index("parking_location")
    stop_step = names.index("trip_destination")
    ends = [len(names) if until is None else names.index(until) for _, until in GROUPS]
    starts = [0, *ends[:-1]]
    lines = [
        "<!-- Written by tools/make_front_page.py from the engine's steps and the levels' boundaries. Do not edit. -->",
        '<div class="at-levels" role="img" aria-label="Every step of the model at every expectation level: simulated, '
        'or computed as probabilities">',
        '<div class="at-level at-groups"><code></code><div class="at-steps">'
        + "".join(
            f'<span style="flex-grow:{end - start}">{label}</span>'
            for (label, _), start, end in zip(GROUPS, starts, ends)
        )
        + "</div></div>",
    ]
    for level in execution.LEVELS:
        boundary = len(names) if level == "off" else names.index(execution.BOUNDARY[level])
        cells = []
        for position, name in enumerate(names):
            if position < starts[1]:
                kind, what = "at-out", "prepares the tables; no choice"
            elif position > last_choice:
                kind, what = "at-out", "writes the outputs; no choice"
            elif position <= boundary:
                kind, what = "at-sim", "simulated"
                if position == stop_step and level == "stage3":
                    kind, what = (
                        "at-part",
                        "simulated, except the last stop of each tour leg: computed as probabilities",
                    )
                if position == stop_step and level == "stage4":
                    kind = "at-part at-more"
                    what = "simulated, except the last stop of each tour leg and the first stop of each leg with two"
            else:
                kind, what = "at-exp", "computed as probabilities"
            first = " at-first" if position in starts[1:] else ""
            label = name.replace("_", " ")
            cells.append(f'<span class="{kind}{first}" title="{label}: {what}"></span>')
        default = "<small>default</small>" if level == execution.DEFAULT_LEVEL else ""
        lines.append(
            f'<div class="at-level"><code>{level}</code>{default}<div class="at-steps">{"".join(cells)}</div></div>'
        )
    lines += [
        '<p class="at-key"><span class="at-sim"></span>simulated <span class="at-exp"></span>computed as '
        'probabilities <span class="at-part"></span>both: the stops the level integrates over '
        '<span class="at-out"></span>no choice: tables and outputs</p>',
        "</div>",
    ]
    return "\n".join(lines) + "\n"


def main(argv):
    choice = json.loads(SOURCE.read_text())
    files = {
        DOCS / "_front-choice.md": choice_fragment(choice),
        DOCS / "_static" / "front-choice.svg": choice_svg(choice),
        DOCS / "_front-levels.md": levels_fragment(),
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
