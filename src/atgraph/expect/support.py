"""Whether a model can run at an expectation level, decided from its configuration before the run starts.

The expectation code integrates over the steps behind a boundary with the steps' own functions, so most of a
model's specification passes through untouched: coefficients, utility rows, nests, size terms and skims can change
freely.  A few things are assumed about the model's structure, and ``problems`` checks each of them:

* every level: the steps from ``stop_frequency`` to ``parking_location`` are the eight of the prototype_arc model, in
  its order, and the model writes trip matrices;
* every level: the skim periods are five periods over 48 half-hours with the bounds 0, 6, 14, 24, 32, 48
  (``inputs``);
* every level: ``DRIVEALONEFREE`` is one of the modes parking is projected for.  The parking distribution of a trip is
  taken with the trip driving alone (``base.EngineBase.p31``);
* stage3 and stage4: the trip scheduling specification reads the stops of a tour in one way only, through one row
  that multiplies ``main_leg_duration`` by ``main_leg_fft``, the SOV_FREE_TIME skim at MD between the last outbound
  stop and the first inbound stop.  ``laststop`` moves that term with the stop; a specification that reads the stops
  in any other way would be integrated wrongly, so it is refused.

A model that fails a check is refused with the reason; nothing is computed approximately.
"""

from __future__ import annotations

import re

from atgraph.engine import config as _config
from atgraph.engine.los import TimePeriods
from atgraph.engine.run import steps as _steps
from atgraph.engine.steps import parking_location as _m31
from atgraph.engine.steps import trip_scheduling_choice as _m28

from . import base as B
from . import front as F
from . import inputs as I

DRIVING_MODE = "DRIVEALONEFREE"
STOP_SKIMS = "obib_skims"  # #28's wrapper from the last outbound stop to the first inbound stop
FFT_TARGET, FFT_SKIM = "main_leg_fft", ("SOV_FREE_TIME", "MD")
DURATION = "main_leg_duration"


def _squeeze(text):
    return re.sub(r"\s+", "", str(text)).replace('"', "'")


def _names(expression):
    return set(re.findall(r"[A-Za-z_][A-Za-z_0-9]*", str(expression)))


def _steps_problems(models):
    out = []
    try:
        phases = dict(_steps.phases(models, {"school": 1, "workplace": 1}))
    except ValueError as error:
        return [str(error)]
    if tuple(phases["b"]) != B.PHASE_B or tuple(phases["c"]) != B.PHASE_C:
        out.append(
            "the steps from stop_frequency to parking_location are not "
            + ", ".join(B.PHASE_B + B.PHASE_C)
            + " in this order"
        )
    if "write_trip_matrices" not in models:
        out.append("the model has no write_trip_matrices step, so there are no trip matrices to compute")
    return out


def _period_problems(configs):
    tp = TimePeriods.from_configs(configs)
    if (
        tuple(tp.labels) != tuple(I.PERIODS)
        or [int(x) for x in tp.periods] != [int(x) for x in I.PERIOD_BOUNDS]
        or tp.time_window // tp.period_minutes != I.DMAX
    ):
        return [
            "network_los.yaml's skim periods are not the five periods "
            + ", ".join(I.PERIODS)
            + " with the bounds "
            + ", ".join(str(int(x)) for x in I.PERIOD_BOUNDS)
            + " over 48 half-hours"
        ]
    return []


def _parking_problems(configs):
    modes = list(_m31.Model(configs).settings.get("AUTO_MODES") or [])
    if DRIVING_MODE not in modes:
        return [f"parking_location_choice.yaml's AUTO_MODES do not include {DRIVING_MODE}"]
    return []


def scheduling_problems(assignments, rows):
    """The check of the trip scheduling specification on its parts: ``assignments``, the preprocessor's (target,
    expression) pairs in order; ``rows``, the expressions of the specification's rows in use."""
    stop_targets, fft = set(), None
    for target, expression in assignments:
        if STOP_SKIMS in _names(expression) or _names(expression) & stop_targets:
            stop_targets.add(str(target))
        if str(target) == FFT_TARGET:
            fft = _squeeze(expression)
    wanted = _squeeze(f"{STOP_SKIMS}['{FFT_SKIM[0]}', '{FFT_SKIM[1]}']")
    out = []
    if fft != wanted:
        out.append(f"the trip scheduling preprocessor does not define {FFT_TARGET} as {STOP_SKIMS}{list(FFT_SKIM)}")
    reading = [str(e) for e in rows if _names(e) & (stop_targets | {STOP_SKIMS, FFT_TARGET})]
    product = {_squeeze(f"df['{a}']*df['{b}']") for a, b in ((DURATION, FFT_TARGET), (FFT_TARGET, DURATION))}
    plain = [_squeeze(r).lstrip("@").strip("()") for r in reading]
    if len(reading) != 1 or plain[0] not in product:
        out.append(
            "the trip scheduling specification must read a tour's stops through exactly one row, "
            f"{DURATION} times {FFT_TARGET}; it has: " + ("; ".join(reading) if reading else "no such row")
        )
    return out


def _scheduling_problems(configs):
    model = _m28.Model(configs)
    assignments = [
        (target, expression)
        for spec, _tables, _frame in model.preprocessors
        for target, expression in zip(spec["target"], spec["expression"])
    ]
    return scheduling_problems(assignments, list(model.spec.index))


def problems(configs, level):
    """Why the model in the configuration directories ``configs`` cannot run at ``level``: sentences for the user,
    none when it can."""
    if level not in F.LEVELS and level not in ("stage5", "stage6"):
        raise ValueError(f"unknown level {level!r}")
    configs = configs if isinstance(configs, _config.Configs) else _config.Configs([str(c) for c in configs])
    models = list(configs.settings("settings.yaml")["models"])
    out = _steps_problems(models)
    if out:
        return out
    out += _period_problems(configs)
    out += _parking_problems(configs)
    if level in ("stage3", "stage4", "stage5", "stage6"):
        out += _scheduling_problems(configs)
    return out
