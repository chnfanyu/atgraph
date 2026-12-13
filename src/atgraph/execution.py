"""A run of a model, as ``atgraph run`` makes it: plan, run, outputs, manifest.

    output/                         the model's own outputs, where ActivitySim writes them
      final_*.csv, *.omx, data_dict.*, skim_usage.txt
      run_manifest.json             what ran (``atgraph.manifest``)
      atgraph/                      the run's working records
        PLAN.json                   households in order, shards, seed, the inputs' locations
        RUN.json, LEVEL.json        the runner's and the level's records
        sync/                       shadow prices per iteration, population counts, pattern order
        expect/                     the level's tables, per shard and for the region
        shards/                     each shard's state after each phase (removed when the run completes,
                                    unless asked to keep them)
        log/run.log

The expectation level decides where the simulation stops (``LEVELS``).  ``off`` simulates every step.
With a level on, the steps before its boundary are simulated once and the steps behind it are computed
as probabilities (``atgraph.expect``); the model's trip matrices then hold expected trips.

Settings that only change speed never change results: the number of worker processes, and the CPUs
they run on.  The number of shards is part of the plan; its default depends on the number of
households only, so the default plan of a model is the same on every machine.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import textwrap
import time
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

from . import manifest as _manifest

LEVELS = ("off", "stage1", "stage2", "stage3", "stage4", "stage5", "stage6")
WORLD_LEVELS = ("stage5", "stage6")  # the levels that weigh every tour mode (and stop frequency) by worlds
DEFAULT_LEVEL = "stage3"
HOUSEHOLDS_PER_SHARD = 6637
WORK = "atgraph"

# what each level computes as probabilities behind its boundary, and the model step it simulates through
INTEGRATED = {
    "off": (),
    "stage1": ("trip mode choice", "parking location"),
    "stage2": ("trip scheduling", "trip departure", "trip mode choice", "parking location"),
    "stage3": (
        "trip scheduling",
        "trip departure",
        "trip mode choice",
        "parking location",
        "the last stop of each tour leg",
    ),
    "stage4": (
        "trip scheduling",
        "trip departure",
        "trip mode choice",
        "parking location",
        "the last stop of each tour leg",
        "the first stop of each leg with two stops",
    ),
    "stage5": (
        "tour mode choice",
        "at-work subtour mode choice",
        "trip scheduling",
        "trip departure",
        "trip mode choice",
        "parking location",
        "the last stop of each tour leg",
        "the first stop of each leg with two stops",
    ),
    "stage6": (  # the first stop of a leg with two stops stays as drawn (stage 3's law in every world)
        "tour mode choice",
        "at-work subtour mode choice",
        "stop frequency",
        "trip scheduling",
        "trip departure",
        "trip mode choice",
        "parking location",
        "the last stop of each tour leg",
    ),
}
BOUNDARY = {
    "stage1": "trip_departure_choice",
    "stage2": "trip_purpose_and_destination",
    "stage3": "trip_purpose_and_destination",
    "stage4": "trip_purpose_and_destination",
    "stage5": "trip_purpose_and_destination",
    "stage6": "trip_purpose_and_destination",
}


def stages(expect):
    """The stages of a run at a level, for its progress report: [(the runner's phases, what the stage does)]."""
    front = [
        (("a0",), "land use, households, accessibility"),
        (("s", "w"), "school and workplace location"),
        (("a",), "household, person and tour steps"),
    ]
    if expect == "off":
        middle = [(("b",), "stops and trip destinations"), (("c",), "trip scheduling, departure, mode, parking")]
    elif expect == "stage1":
        middle = [
            (("b",), "stops and trip destinations"),
            (("c",), "trip scheduling and departure; expectation behind them"),
        ]
    elif expect == "stage5":
        middle = [
            (("b",), "stops and trip destinations"),
            (("worlds",), "every tour mode, with steps 20-27 again and the expectation behind them"),
        ]
    elif expect == "stage6":
        middle = [
            (("b",), "stops and trip destinations"),
            (("worlds",), "every tour mode and stop frequency, with steps 20-27 again and the expectation behind them"),
        ]
    else:
        middle = [(("b",), "stops and trip destinations; expectation behind them")]
    return front + middle + [(("outputs",), "tables and matrices")]


def lost_worker(error, stopped="The run"):
    """What to tell the user when a worker process ended without its result."""
    return (
        f"{str(error).rstrip('.')}.\n{stopped} stopped. If memory ran out, use fewer workers (--workers): every "
        f"worker holds a shard of the households in memory, and the higher expectation levels hold the most."
    )


class RunError(Exception):
    """A run that cannot start or did not complete; the message is for the user.

    ``kept``: the run stopped on the way, and the phases it completed are kept: the same run can be continued."""

    def __init__(self, message, kept=False):
        super().__init__(message)
        self.kept = kept


def default_shards(households):
    """The default number of shards: about 6,600 households each, whatever the machine."""
    return max(1, -(-int(households) // HOUSEHOLDS_PER_SHARD))


def default_workers(shards):
    """The default number of worker processes: half the logical CPUs, at most one per shard."""
    return max(1, min(int(shards), (os.cpu_count() or 2) // 2))


def skim_store_path(skim_files, cache=None):
    """Where the skim store of these OMX files is kept between runs: in the directory ``cache`` (default: the
    user's cache directory), under a name made from the files' names, sizes and modification times.  One cache
    directory holds the stores of any number of models, and a changed file gets a new store."""
    digest = hashlib.sha256()
    for path in sorted(Path(p) for p in skim_files):
        stat = path.stat()
        digest.update(f"{path.name}\0{stat.st_size}\0{stat.st_mtime_ns}\n".encode())
    if cache:
        root = Path(cache).resolve()
    else:
        root = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "atgraph"
    return root / f"skims-{digest.hexdigest()[:16]}"


def _timestamp(seconds):
    return time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(seconds))


def _prepare_output(output, resume):
    output = Path(output)
    work = output / WORK
    if output.exists() and any(output.iterdir()):
        if not resume:
            raise RunError(
                f"{output} is not empty: choose another output directory, or pass --resume to continue an "
                "interrupted run"
            )
        if not (work / "PLAN.json").is_file():
            raise RunError(f"{output} holds no interrupted run to resume")
    (work / "log").mkdir(parents=True, exist_ok=True)
    return output, work


def execute(
    configs,
    data,
    output,
    expect=DEFAULT_LEVEL,
    workers=None,
    shards=None,
    seed=None,
    cache=None,
    cpus=None,
    keep_states=False,
    resume=False,
    log=print,
    trip_scheduling_chunks=None,
    plain=False,
    passes=False,
):
    """Run the model of ``configs`` on ``data`` into ``output``; returns the manifest written there.

    ``trip_scheduling_chunks`` is for one purpose only, the comparison with an ActivitySim run that was made with
    chunking: the tour ids of each chunk its trip scheduling step took before its last one.  ATGraph's own rule is
    one chunk (ActivitySim's with chunking disabled), and the command line offers nothing else.

    ``plain``: the plain code alone, none of its faster twins (``atgraph.engine.speed``): the same numbers,
    slower.

    ``passes`` (stage5 and stage6 only): the worlds computed one pass at a time, with the level's checks on every
    shard, instead of the fast run's grouping (``atgraph.expect.stage5``, ``atgraph.expect.stage6``): the same tables
    within 1e-9, slower.  It is the verification's second computation of these levels."""
    from . import model_report as _report
    from .engine import speed as _speed

    if plain:
        _speed.switch("off")  # this process and, through the environment, the workers it starts
    from .engine import config as _config
    from .engine.run import plan as _plan
    from .engine.run import region as _region
    from .engine.run import steps as _steps
    from .engine.run import workers as _workers
    from .expect import level as _level
    from .expect import stage5 as _stage5
    from .expect import stage6 as _stage6
    from .expect import support as _support

    if expect not in LEVELS:
        raise RunError(f"--expect must be one of {', '.join(LEVELS)}, not {expect!r}")
    if passes and expect not in WORLD_LEVELS:
        raise RunError(f"passes are a way to compute {' and '.join(WORLD_LEVELS)}, not {expect}")
    configs = [str(Path(c).resolve()) for c in configs]
    data = str(Path(data).resolve())
    for directory in (*configs, data):
        if not Path(directory).is_dir():
            raise RunError(f"not a directory: {directory}")
    t_start = time.time()
    output, work = _prepare_output(output, resume)
    handler = logging.FileHandler(work / "log" / "run.log")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    logging.getLogger().addHandler(handler)
    logging.captureWarnings(True)
    record_line = logging.getLogger("atgraph.run")
    record_line.setLevel(logging.INFO)
    show = log

    def log(message):  # every line shown is also in the run's log file
        record_line.info("%s", message)
        show(message)

    try:
        models = _steps.model_names(configs)
        unsupported = [name for name in models if not _steps.supported(name)]
        if unsupported:
            raise RunError("these steps of the model are not supported yet: " + ", ".join(unsupported))
        try:
            _steps.phases(models, {"school": 1, "workplace": 1})
        except ValueError as error:
            raise RunError(f"this model cannot be run yet: {error}") from None
        refused = _report.step_problems(models, configs, data)
        if refused:
            raise RunError(
                "the configuration of these steps cannot be run yet:\n  - "
                + "\n  - ".join(f"{name}: {reason}" for name, reason in refused.items())
                + "\n`atgraph doctor -c` reports the same for a model before it is run."
            )
        if expect != "off":
            reasons = _support.problems(configs, expect)
            if reasons:
                raise RunError(
                    f"this model cannot run with --expect {expect}:\n  - " + "\n  - ".join(reasons) + "\n"
                    "Run it with --expect off, or with a level that does not need what is listed."
                )
        order = _plan.household_order(configs, data)
        shard_count = int(shards) if shards else default_shards(len(order))
        skim_files = _plan.skim_files(configs, data)
        store = skim_store_path(skim_files, cache)
        store.parent.mkdir(parents=True, exist_ok=True)
        if not store.exists():
            count = f"{len(skim_files)} OMX file{'s' if len(skim_files) != 1 else ''}"
            log(f"skims        reading {count} into the skim store (once; later runs reuse it)")
        plan, summary = _plan.make(
            configs, data, store, shard_count, seed=seed, trip_scheduling_chunks=trip_scheduling_chunks
        )
        saved = work / "PLAN.json"
        if resume and saved.is_file() and json.loads(saved.read_text()) != json.loads(json.dumps(plan)):
            raise RunError(
                f"{output} was started with another plan (inputs, seed or shards): it cannot be resumed with this one"
            )
        worker_count = int(workers) if workers else default_workers(shard_count)
        zones = json.loads((store / "MANIFEST.json").read_text())["Z"]
        log(
            f"model        {len(models)} steps, {zones:,} zones, {summary['households']:,} households in "
            f"{shard_count} {'shard' if shard_count == 1 else 'shards'}, seed {plan['seed']}"
        )
        for line in _describe(expect, models):
            log(line)
        if passes:
            log("arrangement  the worlds one pass at a time, with the level's checks on every shard")
        log(f"workers      {worker_count}")
        if _speed.on("compile") and not any((store.parent / "compiled").glob("rows_*.py")):
            log("kernels      compiling the model's loops as the run reaches them (once; later runs load them)")
        log("")
        if expect == "off":
            record = _region.Run(plan, work, worker_count, list(cpus or []), log=log, output=output).run()
            level_record = None
            if record.get("status") != "COMPLETED":
                raise RunError(f"the run ended with status {record.get('status')}")
        elif expect == "stage5":
            level_record = _stage5.run(
                plan,
                work,
                workers=worker_count,
                cpus=list(cpus or []),
                log=log,
                output=output,
                checks=passes,
                fast=not passes,
            )
            record = json.loads((work / "RUN.json").read_text())
        elif expect == "stage6":
            level_record = _stage6.run(
                plan,
                work,
                workers=worker_count,
                cpus=list(cpus or []),
                log=log,
                output=output,
                checks=passes,
                fast=not passes,
            )
            record = json.loads((work / "RUN.json").read_text())
        else:
            level_record = _level.run(
                plan, work, expect, workers=worker_count, cpus=list(cpus or []), log=log, output=output
            )
            record = json.loads((work / "RUN.json").read_text())
        t_end = time.time()
        settings = _config.Configs(configs).settings("settings.yaml")
        produced = sorted(p for p in output.iterdir() if p.is_file() and p.name != _manifest.NAME)
        store_manifest = json.loads((store / "MANIFEST.json").read_text())
        result = _manifest.build(
            status="completed",
            started=_timestamp(t_start),
            finished=_timestamp(t_end),
            wall_clock_seconds=round(t_end - t_start, 1),
            command={
                "expect": expect,
                "workers": worker_count,
                "shards": shard_count,
                "seed": int(plan["seed"]),
                **({"trip_scheduling_chunks": summary["trip_scheduling_chunks"]} if trip_scheduling_chunks else {}),
                **({"passes": True} if passes else {}),
            },
            model={
                "steps": list(models),
                "households": summary["households"],
                "use_shadow_pricing": bool(record.get("use_shadow_pricing")),
            },
            expectation=_expectation(expect, level_record),
            inputs={
                "configs": [_manifest.directory_record(c) for c in configs],
                "tables": _manifest.files_record(_input_tables(settings, data)),
                "skims": {
                    Path(p).name: {"bytes": int(v["bytes"]), "sha256": v["sha256"]}
                    for p, v in store_manifest["sources"].items()
                },
            },
            outputs=_manifest.files_record(produced, threads=worker_count),
            timing=_timing(record, level_record),
        )
        _manifest.write(output, result)
        if not keep_states:
            remove_states(work)
        return result
    except RunError:
        raise
    except (_workers.WorkerLost, BrokenProcessPool) as error:
        record_line.exception("the run lost a worker process")
        raise RunError(lost_worker(error), kept=True) from error
    except Exception as error:  # a step that failed: the traceback goes to the run's log, the reason to the user
        record_line.exception("the run failed")
        raise RunError(
            f"{type(error).__name__}: {error}\nThe run stopped. The full record is in {work / 'log' / 'run.log'}.",
            kept=True,
        ) from error
    finally:
        logging.captureWarnings(False)
        logging.getLogger().removeHandler(handler)
        handler.close()


def _timing(record, level_record):
    """Seconds by the system clock: the runner's phases, and the writing of the outputs."""
    out = {"phases": {name: phase.get("wall_clock_seconds") for name, phase in record.get("phases", {}).items()}}
    if level_record is None:
        out["outputs"] = (record.get("tail") or {}).get("wall_clock_seconds")
    else:
        out["outputs"] = round(sum((level_record.get("seconds") or {}).values()), 1)
        out["expectation_in_workers"] = level_record.get("shard_seconds")
    return out


def remove_states(work):
    """The large working files of a completed run: every shard's state after every phase, and the level's tables per
    shard and for the region (the matrix files hold the same numbers).  The records stay."""
    shutil.rmtree(work / "shards", ignore_errors=True)
    shutil.rmtree(work / "expect" / "region", ignore_errors=True)
    for path in (work / "expect" / "shards").glob("*/*.np[yz]"):
        path.unlink()
    shards = work / "expect" / "shards"
    for directory in [*shards.glob("*/worlds"), *shards.glob("*/pre19"), *shards.glob("*/tasks")]:
        shutil.rmtree(directory, ignore_errors=True)


def _describe(expect, models):
    """The lines that say what the level does, for the run's header."""
    if expect == "off":
        return ["expectation  off: every step is simulated"]
    if expect == "stage5":
        text = (
            "stage5: every tour takes each of its modes in turn (#19, and #23 for the at-work subtours), weighted by "
            f"its probability; in each, steps 20-{models.index(BOUNDARY[expect]) + 1} run again, and behind them "
            "these are computed as probabilities: " + ", ".join(INTEGRATED[expect][2:])
        )
        lines = textwrap.wrap(text, 84)
        return ["expectation  " + lines[0]] + [" " * 13 + line for line in lines[1:]]
    if expect == "stage6":
        text = (
            "stage6: every tour takes each of its modes in turn (#19, and #23 for the at-work subtours) and each of "
            "its stop frequencies (#24), weighted by their probabilities; in each, steps 20-"
            f"{models.index(BOUNDARY[expect]) + 1} run again, and behind them these are computed as probabilities: "
            + ", ".join(INTEGRATED[expect][3:])
        )
        lines = textwrap.wrap(text, 84)
        return ["expectation  " + lines[0]] + [" " * 13 + line for line in lines[1:]]
    through = models.index(BOUNDARY[expect]) + 1
    text = (
        f"{expect}: steps 1-{through} are simulated once; behind them these are computed as probabilities, "
        "not drawn: " + ", ".join(INTEGRATED[expect])
    )
    lines = textwrap.wrap(text, 84)
    return ["expectation  " + lines[0]] + [" " * 13 + line for line in lines[1:]]


def _expectation(expect, record):
    if expect == "off" or record is None:
        return {"level": "off", "integrated": []}
    region = record.get("region") or {}
    return {
        "level": expect,
        "simulated_through": record.get("last_step"),
        "integrated": list(INTEGRATED[expect]),
        "integrated_stops": record.get("integrated_stops", 0),
        "tables": region.get("tables"),
        "cells": region.get("cells"),
        "expected_total": region.get("total"),
    }


def _input_tables(settings, data):
    """The model's input table files in the data directory (settings.yaml's ``input_table_list``)."""
    files = []
    for entry in settings.get("input_table_list") or []:
        path = Path(data) / str(entry.get("filename", ""))
        if path.is_file():
            files.append(path)
    return files
