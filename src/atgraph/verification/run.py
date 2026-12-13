"""The verification of a model on this machine: what ``atgraph verify`` runs, and its report.

Everything is computed here, from the model's inputs, in the working directory:

    WORK/simulation/      a run with every step simulated (the outputs; states kept under atgraph/)
    WORK/replay/          the second computation of the tables of stage1 to stage4, on the simulation's states
    WORK/stage1/ ...      a run with each level on
    WORK/stage5_passes/   the second computation of stage5 (and stage6): the level again, its worlds one pass
                          at a time with the level's checks on every shard (``execution.execute``'s ``passes``)
    WORK/activitysim/     ActivitySim's own run of the model, when asked for
    WORK/verify_report.json

and compared:

* the simulation against ActivitySim (``compare``): every table, the data dictionary, the skim usage and every
  matrix.  Asked for with ``activitysim=True`` (it needs ActivitySim installed and takes ActivitySim's run time), or
  against an existing ActivitySim output directory (``reference``);
* the second computation against itself (``atgraph.expect.replay``): every probability surface against the step that
  drew from it, and each level with point masses against the level before it;
* each level against the simulation and the second computation (``levels``): the simulated part identical, the
  expected tables equal to the second computation's, the matrix files equal to the tables.  For stage5 and stage6
  the second computation is the level's passes run: its worlds one at a time instead of the fast run's grouping,
  with the level's own checks on every shard (a tour at its drawn modes keeps the run's trips row for row; the
  worlds with point weights add up to the run's own stage4 or stage3 tables);
* the simulation's own draw through the expectation code against the simulation's matrices (``levels``, one-hot);
* the tables computed at a boundary against a complete run's, with other placeholders (``boundary``), on one shard;
* the controls: every comparison is given a planted difference, and must report it.

The verdict is PASS when every comparison passed and every control was caught, FAIL when a comparison failed, and
INVALID when a control was not caught: a comparison that misses a planted difference proves nothing, whatever it
reported.

A run or comparison already in WORK is not made again, so an interrupted verification continues; WORK belongs to one
model, seed and plan.  The simulation keeps every shard's state after every phase, because the second computation and
the comparisons read them; a level's run keeps its states only until it has been compared.  The states are the bulk
of WORK: delete WORK/simulation/atgraph/shards when the verification is done, or WORK altogether.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from .. import execution
from .. import manifest as _manifest
from .._version import __version__

FORMAT = "atgraph-verify-report-v1"
NAME = "verify_report.json"
LEVELS = execution.LEVELS[1:]
WORLD_LEVELS = execution.WORLD_LEVELS  # their second computation: the level's passes run, not expect.replay
REPLAYED = tuple(level for level in LEVELS if level not in WORLD_LEVELS)
# verified unless others are named: the world levels' second computation runs every world one at a time, with the
# level's checks on every shard, which takes many times the fast run's time
DEFAULT_LEVELS = REPLAYED


KEPT = "\nWhat was completed is kept: the same command continues the verification."


class VerifyError(Exception):
    """A verification that cannot start or continue; the message is for the user."""


class Quiet:
    """A reporter that shows nothing (``verify``'s default)."""

    def stage(self, label):
        pass

    def detail(self, message):
        pass

    def done(self):
        pass


def verdict(checks, controls):
    """PASS, FAIL or INVALID from the comparisons made and the planted differences they were given."""
    if not all(control["caught"] for control in controls):
        return "INVALID"
    return "PASS" if checks and all(check["verdict"] == "PASS" for check in checks) else "FAIL"


def _saved(path):
    return json.loads(Path(path).read_text()) if Path(path).is_file() else None


def _save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=1, default=str) + "\n")
    temporary.replace(path)


def _run(configs, data, directory, expect, options, reporter):
    """The run at ``directory`` with level ``expect``, made unless it is there complete; returns its manifest."""
    directory = Path(directory)
    if (directory / _manifest.NAME).is_file():
        manifest = _manifest.read(directory)
        if manifest.get("status") == "completed" and manifest["command"]["expect"] == expect:
            return manifest
    resume = (directory / execution.WORK / "PLAN.json").is_file()
    try:
        return execution.execute(
            configs, data, directory, expect=expect, keep_states=True, resume=resume, log=reporter.detail, **options
        )
    except execution.RunError as error:
        raise VerifyError(f"{error}{KEPT if error.kept else ''}") from None


def _same_inputs(work, simulation):
    """WORK belongs to one model: the inputs and plan of the first simulation made in it."""
    key = {
        "inputs": simulation["inputs"],
        "seed": simulation["command"]["seed"],
        "shards": simulation["command"]["shards"],
    }
    saved = _saved(work / "VERIFY_INPUTS.json")
    if saved is None:
        _save(work / "VERIFY_INPUTS.json", key)
    elif saved != key:
        raise VerifyError(f"{work} holds the verification of another model, seed or plan: use another directory")


def verify(
    configs,
    data,
    work,
    levels=DEFAULT_LEVELS,
    activitysim=False,
    reference=None,
    boundary=True,
    workers=None,
    shards=None,
    seed=None,
    cache=None,
    cpus=None,
    reporter=None,
):
    """Verify the model of ``configs`` and ``data`` in the working directory ``work``; returns the report, which is
    also written to ``work/verify_report.json``."""
    from ..engine.run import workers as _workers
    from ..expect import replay as _replay
    from . import boundary as _boundary
    from . import compare as _compare
    from . import levels as _levels
    from . import reference as _reference

    reporter = reporter or Quiet()
    levels = [level for level in LEVELS if level in set(levels)]
    if not levels:
        raise VerifyError(f"no level to verify: choose among {', '.join(LEVELS)}")
    if activitysim and reference:
        raise VerifyError("give either an ActivitySim output directory or ask for ActivitySim's run, not both")
    if activitysim and _reference.available() != _reference.VERSION:
        raise VerifyError(
            f"the comparison with ActivitySim needs ActivitySim {_reference.VERSION} installed "
            f"(found: {_reference.available() or 'none'}); install it with: pip install activitysim==1.5.1"
        )
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    options = dict(workers=workers, shards=shards, seed=seed, cache=cache, cpus=cpus)
    started = time.time()
    seconds = {}

    def timed(label, key, function):
        reporter.stage(label)
        t0 = time.time()
        value = function()
        seconds[key] = round(time.time() - t0, 1)
        reporter.done()
        return value

    # ---- the runs
    simulation = timed(
        "simulation: every step drawn",
        "simulation",
        lambda: _run(configs, data, work / "simulation", "off", options, reporter),
    )
    _same_inputs(work, simulation)
    sim_out, sim_work = work / "simulation", work / "simulation" / execution.WORK
    worker_count = simulation["command"]["workers"]

    replayed = [level for level in levels if level in REPLAYED]

    def second():
        record = _saved(work / "replay" / "RUN.json")
        if record and record.get("verdict") and set(replayed) <= set(record.get("levels", [])):
            return record
        try:
            return _replay.run(sim_work, work / "replay", levels=replayed, workers=worker_count, log=reporter.detail)
        except _workers.WorkerLost as error:
            raise VerifyError(f"{execution.lost_worker(error, 'The verification')}{KEPT}") from None

    replay = timed("second computation, on the simulation's states", "replay", second)
    runs, level_reports = {}, {}

    def one_level(level):
        runs[level] = _run(configs, data, work / level, level, options, reporter)
        saved = _saved(work / "reports" / f"{level}.json")
        if saved is None:
            reference = work / "replay"
            if level in WORLD_LEVELS:
                reporter.detail(f"{level}: the second computation, the worlds one pass at a time")
                passes = work / f"{level}_passes"
                _run(configs, data, passes, level, dict(options, passes=True), reporter)
                reference = passes / execution.WORK / "expect"
            reporter.detail(f"comparing {level}")
            saved = _levels.check(
                sim_work,
                reference,
                work / level / execution.WORK,
                complete_output=sim_out,
                run_output=work / level,
            )
            _save(work / "reports" / f"{level}.json", saved)
        execution.remove_states(work / level / execution.WORK)
        if level in WORLD_LEVELS:
            execution.remove_states(work / f"{level}_passes" / execution.WORK)
        level_reports[level] = saved

    for level in levels:
        timed(f"{level}: the run and its comparison", level, lambda level=level: one_level(level))
    reference_dir, reference_record = None, None
    if reference:
        reference_dir = Path(reference)
        if not any(reference_dir.glob("final_*.csv")):
            raise VerifyError(f"{reference_dir} holds no output tables (final_*.csv) to compare with")
        reference_record = {"kind": "directory", "name": "the reference outputs"}
    if activitysim:
        reference_dir = work / "activitysim"

        def reference_run():
            done = _saved(reference_dir / "REFERENCE.json")
            if done and done.get("status") == 0:
                return done
            log_file = work / "activitysim.log"
            t0 = time.time()
            status, peak = _reference.start(configs, data, reference_dir, log_file)
            record = {
                "status": status,
                "activitysim": _reference.VERSION,
                "seconds": round(time.time() - t0, 1),
                "peak_memory_bytes": peak,
                "libraries": _reference.libraries(),
            }
            _save(reference_dir / "REFERENCE.json", record)
            if status != 0:
                raise VerifyError(_reference.failure(status, peak, log_file))
            return record

        done = timed(f"ActivitySim {_reference.VERSION}: the reference run", "activitysim", reference_run)
        reference_record = {
            "kind": "run",
            "name": f"ActivitySim {_reference.VERSION}",
            "activitysim": _reference.VERSION,
            "peak_memory_bytes": done.get("peak_memory_bytes"),
            "libraries": done.get("libraries"),
            "seconds": done.get("seconds"),
        }

    # ---- the comparisons
    checks, controls = [], []

    def add(identifier, title, result, ok, detail=None):
        checks.append(dict(id=identifier, title=title, result=result, verdict="PASS" if ok else "FAIL", detail=detail))

    def comparisons():
        if reference_dir is not None:
            a = _compare.outputs(reference_dir, sim_out, control=True)
            _save(work / "reports" / "simulation_vs_activitysim.json", a)
            differing = a["float_cells_differing"]
            if a["identical"]:
                result = "identical"
            elif a["choices_equal"]:
                cells = sum(v["cells"] for v in differing.values())
                largest = max((v["max_abs"] for v in differing.values()), default=0.0)
                result = f"every choice equal ({cells:,} float cells differ, at most {largest:.1e})"
            else:
                result = "differences"
            add(
                "simulation_vs_activitysim",
                f"simulation = {reference_record['name']}   {len(a['tables'])} tables, {a['matrix_count']} matrices",
                result,
                a["verdict"] == "PASS" and a["choices_equal"],
                dict(float_cells_differing=differing),
            )
            controls.append(dict(id="comparison_of_outputs", **a["control"]))
        failed = replay.get("failed") or []
        add(
            "second_computation",
            "second computation: every probability = the step that drew from it",
            "every shard" if not failed else f"{len(failed)} shards failed",
            replay.get("verdict") == "PASS",
            dict(shards=replay.get("shards"), failed=failed),
        )
        for level in levels:
            r = level_reports[level]
            front = r["front_states"]
            tables = r["simulated_tables"]
            before_ok = (
                not front["differing"]
                and bool(tables)
                and all(
                    t.get("byte_identical") or name == "final_checkpoints.csv" or t.get("common_verdict") == "IDENTICAL"
                    for name, t in tables.items()
                )
                and all(t.get("marks", {}).get("ok", True) for t in tables.values())
            )
            add(
                f"{level}_before_boundary",
                f"{level}   before the boundary = simulation",
                "identical" if before_ok else "differences",
                before_ok,
                dict(states_compared=front["compared"]),
            )
            t, m = r["tables"], r["matrices"]
            worst = max(t["shards_max_rel"] or 0.0, t["region_max_rel"] or 0.0)
            tables_ok = (
                t["shards_same_cells"]
                and t["region_same_cells"]
                and worst <= 1e-9
                and m["files_equal"]
                and not m["format_wrong"]
                and m["cells_wrong"] == 0
                and m["region_tables_written"]
            )
            add(
                f"{level}_expected_matrices",
                f"{' ' * len(level)}   expected matrices = second computation",
                f"max diff {worst:.1e}" if worst else "max diff 0",
                tables_ok,
                dict(cells=t["region_cells"], total=t["region_total"], matrices=m["tables"]),
            )
            controls.append(dict(id=f"{level}_tables_swapped", caught=r["control_swapped"]["caught"]))
            if r["verdict"] != "PASS" and before_ok and tables_ok:
                add(f"{level}_other", f"{level}   another test of the level", f"see reports/{level}.json", False)
        reporter.detail("the simulation's draw through the expectation code")
        d = _levels.drawn(sim_work, work / "replay", complete_output=sim_out)
        _save(work / "reports" / "drawn.json", d)
        largest = max((v.get("max_abs") or 0.0 for v in d["files"].values()), default=0.0)
        add(
            "drawn_choices_through_expectation",
            "drawn choices through the expectation code = simulation",
            ("identical" if not largest else f"max diff {largest:.1e}") if d["ok"] else "differences",
            d["ok"],
        )
        if boundary and replayed:
            shard = json.loads((sim_work / "PLAN.json").read_text())["shards"][0]["name"]
            reporter.detail(f"the boundary, on {shard}")
            b = _saved(work / "reports" / "boundary.json")
            if not (b and b.get("levels") == replayed and b.get("shard") == shard):
                b = _boundary.check(sim_work, shard, work / "replay", levels=replayed, progress=reporter.detail)
                _save(work / "reports" / "boundary.json", b)
            add(
                "boundary",
                "nothing behind a boundary is read (placeholders changed)",
                "identical" if b["verdict"] == "PASS" else "differences",
                b["verdict"] == "PASS",
                dict(shard=shard),
            )
            if "control_planted_p30" in b:
                controls.append(dict(id="boundary_planted_probability", caught=b["control_planted_p30"]["caught"]))
            leaf = b["tests"].get("leaf")
            if leaf:
                controls.append(dict(id="stage1_planted_probability", caught=leaf["control_planted_p30"]["caught"]))

    timed("comparisons", "comparisons", comparisons)
    report = dict(
        format=FORMAT,
        atgraph_version=__version__,
        verdict=verdict(checks, controls),
        levels=levels,
        reference=reference_record,
        checks=checks,
        controls=dict(planted=len(controls), caught=sum(c["caught"] for c in controls), each=controls),
        model=simulation["model"],
        command=simulation["command"],
        inputs=simulation["inputs"],
        environment=simulation["environment"],
        outputs={
            "simulation": simulation["outputs"],
            **{level: runs[level]["outputs"] for level in levels},
        },
        seconds=seconds,
        wall_clock_seconds=round(time.time() - started, 1),
    )
    _save(work / NAME, report)
    return report
