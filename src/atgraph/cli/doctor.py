"""``atgraph doctor``: the environment, compared with the verified ones."""

from __future__ import annotations

import json


def add_parser(commands):
    parser = commands.add_parser(
        "doctor",
        help="the environment, and whether it is a verified one",
        description="Report the Python and library versions, the processor, the numerical settings and the "
        "machine's clocks, and say whether this is an environment the results were verified in. "
        "Exit status 0: a verified environment.",
    )
    parser.add_argument("--json", action="store_true", help="print the report as JSON")
    parser.add_argument("--no-clock-check", action="store_true", help="skip the two-second clock check")
    return parser


def run(args):
    from .. import doctor

    report = doctor.report(check_clocks=not args.no_clock_check)
    if args.json:
        print(json.dumps(report, indent=1))
        return 0 if report["verified_environment"] else 1
    print(f"ATGraph {report['atgraph']}")
    print()
    print("environment")
    print(f"  {'python':<12}{report['python']}")
    for name, versions in report["packages"].items():
        found, verified = versions["found"] or "not installed", versions["verified"]
        note = "" if verified is None or found == verified else f"   verified: {verified}"
        print(f"  {name:<12}{found}{note}")
    cpu = report["processor"]
    avx512 = "yes (not used)" if cpu["avx512"] else "no"
    print(f"  {'platform':<12}{report['platform']}" + (f", {report['libc']}" if report["libc"] else ""))
    avx2 = "yes" if cpu["avx2"] else "no"
    print(f"  {'processor':<12}{cpu['name']}, {cpu['logical_cpus']} logical CPUs, AVX2 {avx2}, AVX-512 {avx512}")
    if report["memory_gb"] is not None:
        print(f"  {'memory':<12}{report['memory_gb']} GB")
    print()
    print("numerical settings")
    if report["numerical_settings"]["in_force"]:
        print("  one thread per process, AVX-512 code paths off, fixed hash seed: in force")
    else:
        print("  NOT in force: " + ", ".join(sorted(report["numerical_settings"]["differing"])))
    if "clocks" in report:
        clocks = report["clocks"]
        print()
        print("clocks")
        ratio = clocks["monotonic_over_reference"]
        if clocks["ok"]:
            print(f"  monotonic clock against real time over {clocks['system_seconds']:.1f} s: {ratio:.4f}, ok")
        else:
            print(f"  monotonic clock against real time over {clocks['system_seconds']:.1f} s: {ratio}")
            print("  Timers on this machine that read the monotonic clock do not show real time.")
            print("  ATGraph times its runs with the system clock; quote those times, not other timers'.")
    print()
    if report["verified_environment"]:
        print("result: a verified environment")
        return 0
    print("result: NOT a verified environment")
    for reason in report["why_not"]:
        print(f"  {reason}")
    print("  Runs work here; in rare cases a choice can differ from a verified environment's")
    print("  where a random number lies within floating-point rounding of a decision boundary.")
    return 1
