"""``atgraph explain``: one household of a finished run, step by step."""

from __future__ import annotations

import json
import sys
import warnings


def add_parser(commands):
    parser = commands.add_parser(
        "explain",
        help="one household, step by step",
        description="Show how one household of a finished run made each of its choices: the alternatives, their "
        "probabilities, the random number drawn and the alternative it selects. For a run with an expectation level, "
        "show the probabilities that stand behind the boundary instead of draws. The household's shard is run again "
        "for this, which takes the time of one shard, and the result is checked against the run's output tables.",
    )
    parser.add_argument("output", metavar="OUTPUT", help="the output directory of a finished atgraph run")
    parser.add_argument("--household", type=int, required=True, metavar="ID", help="the household's id")
    parser.add_argument(
        "--step",
        default=None,
        metavar="NAME",
        help="show every alternative of this step's choices (a model step such as tour_mode_choice_simulate)",
    )
    parser.add_argument("--top", type=int, default=12, metavar="N", help="with --step: the alternatives shown (0: all)")
    parser.add_argument("--json", action="store_true", help="print the whole record as JSON")
    return parser


def _number(x, digits=4):
    return f"{x:.{digits}f}"


def summary(record):
    """The household's choices, one line each."""
    rows = [
        (c["step"], c["who"], c["alternatives"][c["chosen"]], c["probabilities"][c["chosen"]], c["draw"])
        for c in record["choices"]
    ]
    widths = [max([len(str(r[i])) for r in rows] + [len(h)]) for i, h in enumerate(("step", "who", "chosen"))]
    lines = [f" {'step':<{widths[0]}}  {'who':<{widths[1]}}  {'chosen':<{widths[2]}}  {'p':>6}  {'draw':>6}"]
    for step, who, chosen, p, draw in rows:
        lines.append(
            f" {step:<{widths[0]}}  {who:<{widths[1]}}  {chosen:<{widths[2]}}  {_number(p):>6}  {_number(draw):>6}"
        )
    return lines


def detail(record, step, top):
    """Every alternative of the choices of one step."""
    chosen_steps = [c for c in record["choices"] if c["step"] == step]
    lines = []
    for c in chosen_steps:
        lines.append(f"{c['step']}   {c['who']}")
        if c["note"]:
            lines.append(f"  {c['note']}")
        names = c["alternatives"]
        order = list(range(len(names)))
        shown = order
        if top and len(order) > top:  # the likeliest, and the chosen one, in the step's order
            keep = set(sorted(order, key=lambda i: -c["probabilities"][i])[:top]) | {c["chosen"]}
            shown = [i for i in order if i in keep]
        extras = list(c["extra"])
        width = max(len(str(names[i])) for i in shown)
        head = f"  {'alternative':<{max(width, 11)}}  {'utility':>10}  {'probability':>11}  {'cumulative':>10}"
        lines.append(head + "".join(f"  {e:>13}" for e in extras))
        cumulative, running = [], 0.0
        for p in c["probabilities"]:
            running += p
            cumulative.append(running)
        for i in shown:
            utility = "" if c["utilities"] is None else f"{c['utilities'][i]:.4f}"
            line = f"  {str(names[i]):<{max(width, 11)}}  {utility:>10}  "
            line += f"{c['probabilities'][i]:>11.6f}  {cumulative[i]:>10.6f}"
            line += "".join(f"  {str(c['extra'][e][i]):>13}" for e in extras)
            if i == c["chosen"]:
                line += f"   <- draw {c['draw']:.6f}"
            lines.append(line)
        if len(shown) < len(order):
            lines.append(f"  ... {len(order) - len(shown)} more alternatives (use --top 0 for all)")
        lines.append("")
    if not chosen_steps:
        lines.append(f"the household makes no choice in the step {step!r}")
    return lines


def behind(record):
    """What stands behind the boundary for the household."""
    b = record["behind"]
    lines = [" ---- behind the boundary: probabilities, no draw " + "-" * 30]
    for trip in b["trips"]:
        periods = ", ".join(f"{k} {v:.2f}" for k, v in trip["periods"].items() if v >= 0.005)
        likeliest = sorted(trip["modes"].items(), key=lambda kv: -kv[1])
        modes = ", ".join(f"{k} {v:.2f}" for k, v in likeliest[:4] if v >= 0.005)
        lines.append(f" trip {trip['trip']}  zone {trip['origin']} to {trip['destination']}   departs: {periods}")
        lines.append(f"      mode: {modes}")
    for stop in b["stops"]:
        zones = sorted(stop["zones"].items(), key=lambda kv: -kv[1])
        shown = ", ".join(f"zone {z} {q:.2f}" for z, q in zones[:5])
        lines.append(
            f" trip {stop['trip']}  its destination is {stop['which']}: integrated over {len(zones)} sampled zones "
            f"({shown}{', ...' if len(zones) > 5 else ''}); the table shows the zone drawn, {stop['drawn']}"
        )
    e = b["expected"]
    tables = list(e["by_table"].items())
    shown = ", ".join(f"{name} {value:.3f}" for name, value in tables[:6])
    more = f", and {len(tables) - 6} more matrices" if len(tables) > 6 else ""
    lines.append(f" expected trips, by matrix ({e['cells']} cells): {shown}{more}")
    return lines


def run(args):
    from ..explanation import household as _household

    try:
        with warnings.catch_warnings():  # the libraries' notices about their future versions are not the user's
            warnings.simplefilter("ignore", FutureWarning)
            record = _household.explain(args.output, args.household)
    except _household.ExplainError as error:
        print(f"atgraph explain: {error}", file=sys.stderr)
        return 1
    checks = record["replay_equals_run"]
    same = all(v["verdict"] == "IDENTICAL" for v in checks.values())
    if args.json:
        print(json.dumps(record, indent=1))
        return 0 if same else 1
    home = "" if record["home_zone"] is None else f", home zone {record['home_zone']}"
    persons = f"{record['persons']} person{'s' if record['persons'] != 1 else ''}"
    print(f"household {record['household']}   {persons}{home}   seed {record['seed']}, expectation {record['level']}")
    print()
    if args.step:
        for line in detail(record, args.step, args.top):
            print(line)
    else:
        for line in summary(record):
            print(line)
        if record["behind"]:
            for line in behind(record):
                print(line)
        print()
    parts = ", ".join(f"{name} {v['rows']} row{'s' if v['rows'] != 1 else ''}" for name, v in checks.items())
    verdict = "identical to the output tables" if same else "DIFFERENT from the output tables"
    print(f"this replay is the run: {parts}: {verdict}")
    return 0 if same else 1
