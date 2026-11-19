"""A run of a region with every step simulated: ``Run(plan, out).run()``.

PLAN (JSON): ``configs`` (directories, searched in order), ``data`` (directory), ``skims`` (the compact skim store),
``seed``, ``sample_size`` (0 in a full run), ``household_order`` (the households in the order ActivitySim reads them),
``shards`` ([{name, start, stop}]: slices of that order) and, optionally, ``use_shadow_pricing`` (default:
settings.yaml's switch, as ActivitySim reads it) and ``trip_scheduling_chunks`` (for a comparison with an ActivitySim
run made with chunking: the tour ids of each chunk its #28 sorted before the last; ``sync.pattern_order``).

OUT:
  PLAN.json, RUN.json            the plan; status, timing, the syncs' summaries.  ``timeline`` and the phases'
                                 ``wall_seconds`` are read off the process's monotonic clock; ``started``, ``saved``
                                 and every ``wall_clock_seconds`` off the system clock (on a machine whose monotonic
                                 clock is slewed the two differ: the system clock is then the one to cite)
  shared/                        #3's accessibility, computed once from #1's land use (no household enters it)
  shards/<shard>/<phase>/        each shard's state after each phase (``state.EngineState``)
  shards/<shard>/c_to_<step>/    its state after ``last_step``, in a run that ends inside phase c
  sync/shadow/                   {model}_desired, {model}_prices_k (parquet), {model}_iteration_k.json,
                                 {model}_FINAL.json
  sync/COUNTS.npz                #24's whole-population counts
  sync/order/<shard>.parquet     #28's pattern order, the shard's rows
  usage/<phase>.json             the skim keys each phase looked up, in order of first lookup (#33)
  HISTORY.json                   the checkpoints of the run's steps
  output/                        the tail's files (#32-#35): the tables, the trip matrices beside them, the data
                                 dictionary and the skim usage; another directory when ``output`` names one

Phases (``steps.phases``): a0, s1..sK, w1..wK, a, b, c, then the tail in this process.  Shadow pricing: s_k from a0,
w_k from the last school iteration, a from the last workplace iteration; K is ActivitySim's (the fit test, at most
MAX_ITERATIONS).  Workers are processes forked once from this one, each pinned to a CPU, keeping its models and skim
dictionary across tasks.  A task whose state exists is not run again: a run restarted on the same OUT resumes.

``sync_from`` (a reference run's directory, with its ``sync/shadow``, ``sync/COUNTS.npz`` and ``sync/order``):
the run uses the reference's prices, counts and order instead of its own (its own are still computed and compared;
for runs on part of a region, whose own syncs would cover only that part).

``hooks`` ({phase: hook}): what a caller adds to a shard's phase in the worker that runs it, on the live state.  A
hook has ``before(ctx)`` (called before the phase's steps), ``after(ctx, plan, shard, state, parents)`` (after them
and before the state is saved; ``parents``: each step's parent state) and ``done(shard)`` (whether its products of a
shard exist, asked when the shard's state is found saved).  The expectation levels use it
(``atgraph.expect.level``); the engine itself knows nothing of them.  A run stopped after b computes no #28 order.

``last_step`` (a step of phase c other than its last): the run ends after that step.  Phase c then runs to it and
its states go to ``c_to_<step>``, so a state that ends early is never taken for a whole phase c.
"""

from __future__ import annotations

import json
import multiprocessing as mp
from concurrent.futures import ThreadPoolExecutor
import os
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .. import config as _cfg
from .. import skims as _skims
from ..steps import stop_frequency as _m24
from . import merge as M
from . import state as S
from . import steps as T
from . import sync as Y
from . import tail as TL

FORMAT = "atgraph-engine-run-v1"


def need(condition, message):
    if not condition:
        raise ValueError(message)


def _write(path, value):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=1, default=str))
    tmp.replace(path)


def _number(value):
    value = float(value)
    return value if value == value and abs(value) != float("inf") else repr(value)


# ---------------------------------------------------------------- workers

_W = {}


def _init_worker(plan, cpus, precomputed, use_shadow_pricing, hooks=None):
    ident = mp.current_process()._identity
    if cpus:
        os.sched_setaffinity(0, {cpus[(ident[0] - 1) % len(cpus)] if ident else cpus[0]})
    _W["plan"] = plan
    _W["hooks"] = hooks or {}
    _W["ctx"] = T.Context(
        configs=tuple(plan["configs"]),
        data=plan["data"],
        skims=plan["skims"],
        sample_size=int(plan.get("sample_size", 0)),
        precomputed=precomputed,
        use_shadow_pricing=use_shadow_pricing,
    )


def _phase_result(ctx, phase, st, extra):
    """What the parent needs of a finished task for the next sync."""
    kind = phase[0] if phase[0] in "sw" and phase[1:].isdigit() else phase
    if kind == "a0":
        return {
            t: S.fingerprint(st.table(t))
            for t in ("school_destination_size", "workplace_destination_size")
            if t in st.tables
        }
    if kind in ("s", "w"):
        table = extra["modeled_size_table"]
        return st.table(table) if table else None
    if kind == "a":
        model = ctx.model(("stop_frequency",), lambda: _m24.Model(ctx.configs_obj()))
        return _m24.count_tables(st.table("tours")[["tour_type", "household_id"]], model.constants)
    if kind == "b":
        return Y.tour_structure(st.table("tours"), st.table("trips"))
    return None


def _task(args):
    shard, phase, names, parent, out, extra = args
    ctx = _W["ctx"]
    hook = _W.get("hooks", {}).get(phase)
    out = Path(out)
    t0 = time.perf_counter()
    if (out / "state.json").exists():  # resumed: the state is there
        st = S.EngineState.load(out)
        need(
            hook is None or hook.done(shard),
            f"{out}: the state is saved without the phase's other products; remove it to run the shard again",
        )
        return dict(
            shard=shard,
            phase=phase,
            resumed=True,
            steps=[],
            usage=None,
            result=_phase_result(ctx, phase, st, extra),
            seconds=round(time.perf_counter() - t0, 3),
        )
    plan = _W["plan"]
    st = S.EngineState.load(parent) if parent else S.EngineState({}, None, int(plan["seed"]), [])
    ctx.household_ids = extra.get("household_ids")
    ctx.rounds = {o: T.Round(r["iteration"], pd.read_parquet(r["prices"])) for o, r in extra.get("rounds", {}).items()}
    if extra.get("counts"):
        ctx.population_counts = ctx.model(
            ("population_counts", extra["counts"]), lambda: _m24.load_population_counts(extra["counts"])
        )
    ctx.order = pd.read_parquet(extra["order"]) if extra.get("order") else None
    _skims.usage_reset()
    infos, parents = [], {}
    if hook is not None:
        hook.before(ctx)
    for name in names:
        if hook is not None:
            parents[name] = st
        st, info = T.run_step(ctx, st, name)
        infos.append(info)
    if hook is not None:  # on the live state, before it is saved
        t1 = time.perf_counter()
        hook.after(ctx, plan, shard, st, parents)
        infos.append(dict(step=f"{phase} hook", seconds=round(time.perf_counter() - t1, 3)))
    del parents
    usage = [list(k) if isinstance(k, tuple) else k for k in _skims.usage_record()]
    st.info = dict(shard=shard, phase=phase)
    tmp = out.with_name(out.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    st.save(tmp)
    tmp.replace(out)
    return dict(
        shard=shard,
        phase=phase,
        resumed=False,
        steps=infos,
        usage=usage,
        result=_phase_result(ctx, phase, st, extra),
        seconds=round(time.perf_counter() - t0, 3),
    )


# ---------------------------------------------------------------- the run


class Run:
    def __init__(
        self,
        plan,
        out,
        workers=1,
        cpus=None,
        shards=None,
        sync_from=None,
        stop_after=None,
        log=print,
        hooks=None,
        last_step=None,
        output=None,
    ):
        self.plan, self.out = plan, Path(out)
        self.output = Path(output) if output else self.out / "output"
        self.workers, self.cpus, self.log = workers, list(cpus or []), log
        self.hooks = dict(hooks or {})
        self.shards = [s for s in plan["shards"] if not shards or s["name"] in shards]
        self.sync_from = Path(sync_from) if sync_from else None
        need(
            last_step is None or stop_after in (None, "c"),
            f"a run that ends after {last_step} ends inside phase c, not after {stop_after}",
        )
        self.last_step = last_step
        self.stop_after = "c" if last_step else stop_after
        self.use_shadow_pricing = self.shadow_switch()
        self.ctx = T.Context(
            configs=tuple(plan["configs"]),
            data=plan["data"],
            skims=plan["skims"],
            sample_size=int(plan.get("sample_size", 0)),
            workers=workers,
            use_shadow_pricing=self.use_shadow_pricing,
        )
        self.record = dict(format=FORMAT, phases={}, syncs={}, started=time.strftime("%Y-%m-%dT%H:%M:%S"), timeline=[])
        self.usage = {}
        self.t_start, self.t_wall = time.perf_counter(), time.time()

    def mark(self, label):
        """The run's timeline: ``label`` at this many seconds from the start (RUN.json ``timeline``)."""
        self.record["timeline"].append([label, round(time.perf_counter() - self.t_start, 1)])

    # paths
    def state_dir(self, shard, phase):
        cut = phase == "c" and self.last_step
        return self.out / "shards" / shard / (f"c_to_{self.last_step}" if cut else phase)

    def households(self, shard):
        return list(self.plan["household_order"][shard["start"] : shard["stop"]])

    def save_record(self):
        self.record.update(
            saved=time.strftime("%Y-%m-%dT%H:%M:%S"), wall_clock_seconds=round(time.time() - self.t_wall, 1)
        )
        _write(self.out / "RUN.json", self.record)

    # ---------------------------------------------------------------- phases
    def run_phase(self, pool, phase, names, parent_phase, extra_of):
        t0, wall0 = time.perf_counter(), time.time()
        tasks = []
        for s in self.shards:
            parent = str(self.state_dir(s["name"], parent_phase)) if parent_phase else None
            tasks.append((s["name"], phase, names, parent, str(self.state_dir(s["name"], phase)), extra_of(s)))
        results = {}
        done = 0
        self.mark(f"{phase} start")
        self.log(f"{phase}: 0/{len(tasks)}")
        for r in pool.imap_unordered(_task, tasks):
            results[r["shard"]] = r
            done += 1
            self.log(f"{phase}: {done}/{len(tasks)}")
        self.mark(f"{phase} last result")
        ordered = [results[s["name"]] for s in self.shards]
        steps = {}
        for r in ordered:
            for i in r["steps"]:
                steps.setdefault(i["step"], []).append(i["seconds"])
        self.record["phases"][phase] = dict(
            wall_seconds=round(time.perf_counter() - t0, 1),
            wall_clock_seconds=round(time.time() - wall0, 1),
            task_seconds=round(sum(r["seconds"] for r in ordered), 1),
            resumed=sum(r["resumed"] for r in ordered),
            steps={
                k: dict(sum=round(sum(v), 1), median=round(float(np.median(v)), 3), max=round(max(v), 3))
                for k, v in steps.items()
            },
        )
        records = [r["usage"] for r in ordered if r["usage"] is not None]
        if records:
            self.usage[phase] = _skims_merge(records)
            _write(self.out / "usage" / f"{phase}.json", dict(phase=phase, keys=self.usage[phase]))
        elif (self.out / "usage" / f"{phase}.json").exists():
            self.usage[phase] = json.loads((self.out / "usage" / f"{phase}.json").read_text())["keys"]
        self.mark(f"{phase} end")
        self.save_record()
        return ordered

    # ---------------------------------------------------------------- the whole run
    def run(self):
        self.out.mkdir(parents=True, exist_ok=True)
        for d in ("shared", "shards", "sync/shadow", "sync/order", "usage"):
            (self.out / d).mkdir(parents=True, exist_ok=True)
        self.output.mkdir(parents=True, exist_ok=True)
        _write(self.out / "PLAN.json", self.plan)
        models = T.model_names(self.plan["configs"])
        shadow = Y.shadow_settings(self.plan["configs"], [self.plan["data"]], use=self.use_shadow_pricing)
        self.record["use_shadow_pricing"] = shadow["use_shadow_pricing"]
        iterations = {m: shadow["models"][m]["max_iterations"] for m in shadow["models"]}
        self.log("a0: start")
        precomputed = self.step3()
        self.mark("step3")
        phases = dict(T.phases(models, iterations))
        if self.last_step:
            need(
                self.last_step in phases["c"][:-1],
                f"last_step {self.last_step!r} is not a step of phase c before its last ({phases['c']})",
            )
            phases["c"] = phases["c"][: phases["c"].index(self.last_step) + 1]
            self.record["last_step"] = self.last_step
        ctx_args = (self.plan, self.cpus, precomputed, self.use_shadow_pricing, self.hooks)
        with mp.get_context("fork").Pool(self.workers, initializer=_init_worker, initargs=ctx_args) as pool:
            self.mark("pool")
            res = self.run_phase(pool, "a0", phases["a0"], None, lambda s: dict(household_ids=self.households(s)))
            fps = {k: {r["result"][k] for r in res} for k in res[0]["result"]}
            need(all(len(v) == 1 for v in fps.values()), "the destination size tables differ between shards")
            if self.done("a0"):
                return self.record
            parent = "a0"
            for model, ordinal in (("school", 4), ("workplace", 5)):
                info = shadow["models"][model]
                desired = (
                    S.EngineState.load(self.state_dir(self.shards[0]["name"], "a0"))
                    .table(f"{model}_destination_size")
                    .sort_index()
                )
                d = self.out / "sync" / "shadow"
                desired.to_parquet(d / f"{model}_desired.parquet")
                prices = Y.starting_prices(info, desired)
                prices.to_parquet(d / f"{model}_prices_1.parquet")
                final = None
                for k in range(1, info["max_iterations"] + 1):
                    phase = f"{model[0]}{k}"
                    use = self.reference_prices(model, k) or d / f"{model}_prices_{k}.parquet"
                    extra = dict(
                        rounds={ordinal: dict(iteration=k, prices=str(use))},
                        modeled_size_table=info["modeled_size_table"],
                    )
                    res = self.run_phase(
                        pool,
                        phase,
                        ["school_location" if ordinal == 4 else "workplace_location"],
                        parent,
                        lambda s, e=extra: e,
                    )
                    total = Y.total_modeled([r["result"] for r in res], desired)
                    total.to_parquet(d / f"{model}_modeled_{k}.parquet")
                    s = shadow["settings"]
                    fit = Y.check_fit(
                        desired,
                        total,
                        size_threshold=s["SIZE_THRESHOLD"],
                        percent_tolerance=s["PERCENT_TOLERANCE"],
                        fail_threshold=s["FAIL_THRESHOLD"],
                    )
                    is_final = bool(fit["converged"] or k >= info["max_iterations"])
                    rec = dict(
                        model=model,
                        iteration=k,
                        final=is_final,
                        converged=fit["converged"],
                        total_fails=fit["total_fails"],
                        max_fail=fit["max_fail"],
                        num_fail={c: int(v) for c, v in fit["num_fail"].items()},
                        max_abs_diff={c: _number(v) for c, v in fit["max_abs_diff"].items()},
                        max_rel_diff={c: _number(v) for c, v in fit["max_rel_diff"].items()},
                        choosers=int(total.to_numpy().sum()),
                        shards={r["shard"]: int(r["result"].to_numpy().sum()) for r in res},
                        prices_used=str(use),
                    )
                    _write(d / f"{model}_iteration_{k}.json", rec)
                    self.record["syncs"][phase] = {key: rec[key] for key in ("choosers", "converged", "total_fails")}
                    if is_final:
                        final = k
                        _write(d / f"{model}_FINAL.json", dict(model=model, iteration=k, converged=fit["converged"]))
                        break
                    Y.update(pd.read_parquet(use), desired, total, s["DAMPING_FACTOR"]).to_parquet(
                        d / f"{model}_prices_{k + 1}.parquet"
                    )
                    self.mark(f"{phase} prices")
                parent = f"{model[0]}{final}"
                if self.done(parent):
                    return self.record
            res = self.run_phase(pool, "a", phases["a"], parent, lambda s: {})
            counts = Y.population_counts([r["result"] for r in res])
            counts_path = self.out / "sync" / "COUNTS.npz"
            np.savez(
                counts_path,
                **{f"household_id_{k}": v.index.to_numpy(np.int64) for k, v in counts.items()},
                **{f"count_{k}": v.to_numpy(np.int64) for k, v in counts.items()},
            )
            use_counts = self.reference_counts() or counts_path
            self.record["syncs"]["counts"] = dict(
                households={k: int(len(v)) for k, v in counts.items()}, used=str(use_counts)
            )
            self.mark("counts")
            if self.done("a"):
                return self.record
            res = self.run_phase(pool, "b", phases["b"], "a", lambda s: dict(counts=str(use_counts)))
            if self.done("b"):
                return self.record
            t0 = time.perf_counter()
            order, report = Y.pattern_order(
                [r["result"] for r in res], leading=self.plan.get("trip_scheduling_chunks") or ()
            )
            structures = {r["shard"]: r["result"] for r in res}
            del res
            for name, rows in Y.shard_orders(order, {s["name"]: structures[s["name"]] for s in self.shards}):
                rows.to_parquet(self.out / "sync" / "order" / f"{name}.parquet", index=False)
            del order
            self.record["syncs"]["order"] = dict(report, seconds=round(time.perf_counter() - t0, 1))
            self.mark("order")
            self.run_phase(
                pool,
                "c",
                phases["c"],
                "b",
                lambda s: dict(
                    order=str(self.reference_order(s["name"]) or self.out / "sync" / "order" / f"{s['name']}.parquet")
                ),
            )
            self.mark("pool closing")
        self.mark("pool closed")
        if self.done("c"):
            return self.record
        self.log("outputs: start")
        self.tail()
        self.mark("tail")
        self.log("outputs: done")
        self.record["status"] = "COMPLETED"
        self.save_record()
        return self.record

    def shadow_switch(self):
        """Whether #4 and #5 iterate shadow prices.  The plan's ``use_shadow_pricing`` when it names one; otherwise
        settings.yaml's, as ActivitySim reads it (default False).  Never on a sample of the households: ActivitySim's
        ctramp method compares the sizes of the whole population and switches itself off then."""
        plan = self.plan
        if "use_shadow_pricing" in plan:
            switch = bool(plan["use_shadow_pricing"])
        else:
            switch = bool(_cfg.Configs(plan["configs"]).settings("settings.yaml").get("use_shadow_pricing", False))
        return switch and int(plan.get("sample_size", 0)) == 0

    def done(self, phase):
        if self.stop_after == phase:
            self.record["status"] = f"STOPPED_AFTER_{self.last_step or phase}"
            self.save_record()
            return True
        return False

    # ---------------------------------------------------------------- #3 once
    def step3(self):
        """#1 and #3 in this process: no household enters them; every shard's a0 takes this accessibility table
        (checked against the land use its own #1 makes)."""
        path = self.out / "shared" / "accessibility.parquet"
        meta = self.out / "shared" / "STEP3.json"
        if path.exists() and meta.exists():
            m = json.loads(meta.read_text())
            self.usage["a0_step3"] = m["usage"]
            return {
                "compute_accessibility": dict(
                    accessibility=pd.read_parquet(path), land_use_fingerprint=m["land_use_fingerprint"]
                )
            }
        t0 = time.perf_counter()
        st, _ = T.run_step(self.ctx, S.EngineState({}, None, int(self.plan["seed"]), []), "initialize_landuse")
        _skims.usage_reset()
        writes, timing = T.ADAPTERS["compute_accessibility"](self.ctx, st)
        usage = [list(k) if isinstance(k, tuple) else k for k in _skims.usage_record()]
        writes["accessibility"].to_parquet(path)
        fp = S.fingerprint(st.table("land_use"))
        _write(meta, dict(land_use_fingerprint=fp, usage=usage, seconds=round(time.perf_counter() - t0, 1)))
        self.usage["a0_step3"] = usage
        self.record["step3_seconds"] = round(time.perf_counter() - t0, 1)
        return {"compute_accessibility": dict(accessibility=pd.read_parquet(path), land_use_fingerprint=fp)}

    # ---------------------------------------------------------------- a reference run's syncs
    def reference_prices(self, model, k):
        if not self.sync_from:
            return None
        p = self.sync_from / "sync" / "shadow" / f"{model}_prices_{k}.parquet"
        need(p.exists(), f"{p}: the reference has no prices for iteration {k}")
        return p

    def reference_counts(self):
        return (self.sync_from / "sync" / "COUNTS.npz") if self.sync_from else None

    def reference_order(self, shard):
        return (self.sync_from / "sync" / "order" / f"{shard}.parquet") if self.sync_from else None

    # ---------------------------------------------------------------- the tail
    def merged_state(self, phase):
        """The shards' states after ``phase`` as the run's one state, in ActivitySim's row order (``merge``)."""
        names = [s["name"] for s in self.shards]
        docs = {n: json.loads((self.state_dir(n, phase) / "state.json").read_text()) for n in names}
        keys = docs[names[0]]["table_order"]
        need(all(d["table_order"] == keys for d in docs.values()), "the shards' final states hold other tables")
        need(len({d["step"] for d in docs.values()}) == 1, "the shards' states end at different steps")
        order = [h for s in self.shards for h in self.households(s)]
        settings = self.ctx.configs_obj().settings("settings.yaml")
        persons = M.source_person_order(settings, self.plan["data"], order)

        def members_of(name):  # the shards' parts read at once (pyarrow reads outside the GIL)
            def part(n):
                return pd.read_parquet(self.state_dir(n, phase) / docs[n]["files"][name]["file"])

            with ThreadPoolExecutor(max(1, self.workers)) as ex:
                return list(ex.map(part, names))

        merged = M.merge_tables_from(keys, members_of, order, persons)
        history = M.merge_histories([docs[n]["history"] for n in names])
        return S.EngineState(merged, docs[names[0]]["step"], int(self.plan["seed"]), history)

    def tail(self):
        t0, wall0 = time.perf_counter(), time.time()
        st = self.merged_state("c")
        need(st.step == "parking_location", f"the shards' final states end at {st.step}")
        t1 = time.perf_counter()
        sequence = []
        for phase in ["a0", "a0_step3"] + [p for p in self.usage if p not in ("a0", "a0_step3")]:
            if phase in self.usage:
                sequence.append(self.usage[phase])
        omx_paths = sorted(_skims.CompactSkimStore(self.plan["skims"]).manifest["sources"])
        labels = self.ctx.configs_obj().settings("network_los.yaml")["skim_time_periods"]["labels"]
        log = []
        final, files = TL.run_tail(self.ctx, st, self.output, sequence, omx_paths, labels, log, workers=self.workers)
        self.record["tail"] = dict(
            merge_seconds=round(t1 - t0, 1),
            tail_seconds=round(time.perf_counter() - t1, 1),
            wall_clock_seconds=round(time.time() - wall0, 1),
            log=log,
            files=[str(f) for f in files],
            checkpoints=len(final.history),
        )
        _write(self.out / "HISTORY.json", final.history)
        self.save_record()


def replay_shard(out, shard, on_step=None, stop_after=None, last_step=None, prepare=None):
    """One shard of the run in ``out`` again, in this process, with the run's own syncs (its shadow prices, #24's
    counts, #28's order) and #3's table: the shard's states are the run's, bit for bit, whether or not the run kept
    them.  Every step's result is kept until ``on_step(name, parent, state, result, model)`` has seen it (``parent``:
    the state the step started from).  ``stop_after``: the phase to end after (default: c); ``last_step``: a step of
    phase c to end after.  ``prepare(ctx)`` is called once before the first step.  Returns the last state and the
    context (its ``cache`` holds the models and the skim dictionary).

    Only the last shadow-pricing iteration of each location model is run: an iteration starts from the state before
    the model's first one, whatever its number."""
    out = Path(out)
    plan = json.loads((out / "PLAN.json").read_text())
    record = json.loads((out / "RUN.json").read_text())
    spec = next((s for s in plan["shards"] if s["name"] == shard), None)
    need(spec is not None, f"the plan has no shard {shard!r}")
    meta = json.loads((out / "shared" / "STEP3.json").read_text())
    precomputed = {
        "compute_accessibility": dict(
            accessibility=pd.read_parquet(out / "shared" / "accessibility.parquet"),
            land_use_fingerprint=meta["land_use_fingerprint"],
        )
    }
    ctx = T.Context(
        configs=tuple(plan["configs"]),
        data=plan["data"],
        skims=plan["skims"],
        sample_size=int(plan.get("sample_size", 0)),
        precomputed=precomputed,
        use_shadow_pricing=bool(record["use_shadow_pricing"]),
        results={},
    )
    ctx.household_ids = list(plan["household_order"][spec["start"] : spec["stop"]])
    shadow = out / "sync" / "shadow"
    final = {m: int(json.loads((shadow / f"{m}_FINAL.json").read_text())["iteration"]) for m in ("school", "workplace")}
    state = S.EngineState({}, None, int(plan["seed"]), [])
    if prepare is not None:
        prepare(ctx)
    for phase, names in T.phases(T.model_names(plan["configs"]), final):
        if phase[0] in "sw" and phase[1:].isdigit():
            model, ordinal = ("school", 4) if phase[0] == "s" else ("workplace", 5)
            if int(phase[1:]) != final[model]:
                continue
            prices = pd.read_parquet(shadow / f"{model}_prices_{final[model]}.parquet")
            ctx.rounds = {ordinal: T.Round(final[model], prices)}
        elif phase == "b":
            ctx.population_counts = _m24.load_population_counts(str(out / "sync" / "COUNTS.npz"))
        elif phase == "c":
            ctx.order = pd.read_parquet(out / "sync" / "order" / f"{shard}.parquet")
        for name in names:
            parent = state
            state, _ = T.run_step(ctx, state, name)
            result, model_of = ctx.results.pop(name, None), ctx.models.pop(name, None)
            if on_step is not None:
                on_step(name, parent, state, result, model_of)
            del result, parent
            if name == last_step:
                return state, ctx
        if phase == stop_after:
            return state, ctx
    return state, ctx


def _skims_merge(records):
    seen, out = set(), []
    for record in records:
        for key in record:
            k = tuple(key) if isinstance(key, list) else key
            if k not in seen:
                seen.add(k)
                out.append(key)
    return out
