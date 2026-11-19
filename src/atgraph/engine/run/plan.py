"""A run's plan from its inputs (``region``'s PLAN):

    python -m atgraph.engine.run.plan OUT.json -c CONFIGS [-c MORE ...] -d DATA --skims STORE [--shards N]

* ``household_order``: the households ActivitySim loads, in ActivitySim's order: the input table's rows in file order,
  cut to ``hh_ids`` when settings.yaml names such a file (ActivitySim keeps the table's order, not the list's).  A
  random sample (``households_sample_size`` above 0) is refused, as the engine's step 2 refuses it.
* ``shards``: N slices of that order, the first ``households mod N`` of them one household longer, named shard_01,
  shard_02, ...  A run's choices do not depend on N; a logsum can differ in its last bit.
* ``skims``: the compact skim store.  When STORE does not exist it is built from the OMX files that network_los.yaml's
  ``taz_skims`` names in the data directory (``skim_store.build``).  An existing store must have been built from
  files of the same names and sizes.
* ``seed``: settings.yaml's ``rng_base_seed`` (ActivitySim's default 0); ``sample_size``: 0, every household listed.
* ``use_shadow_pricing`` is written only when the caller sets it; without it the run reads settings.yaml's switch.
* ``trip_scheduling_chunks`` (``--trip-scheduling-chunks FILE``, a JSON list of lists of tour ids) only for a
  comparison with an ActivitySim run made with chunking: the tours of each chunk its #28 sorted before the last one
  (``sync.pattern_order``).  A run of its own has none: the region is one chunk.
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import pandas as pd

from .. import config as _cfg
from .. import inputs as _inputs
from .. import skim_store as _store

FORMAT = "atgraph-engine-plan-v1"


def household_order(configs, data):
    """The households of a run, in the order ActivitySim loads them (``abm.tables.households``)."""
    c = _cfg.Configs(configs)
    settings = c.settings("settings.yaml")
    sample = settings.get("households_sample_size", 0) or 0
    table = _inputs.read_input_table(settings, data, "households", shared=True)
    ids = table.index.to_numpy()
    name = settings.get("hh_ids")
    if name:
        found = [p for p in (Path(data) / name, *(Path(d) / name for d in c.directories)) if p.is_file()]
        if not found:
            raise _cfg.ConfigError(f"hh_ids file {name!r} is in neither the data nor the configuration directories")
        listed = pd.read_csv(found[0], comment="#")
        if "household_id" not in listed.columns:
            raise _cfg.ConfigError(f"{found[0]}: no household_id column")
        wanted = listed.household_id.astype(int).unique()
        ids = ids[table.index.isin(wanted)]
        if len(ids) == 0:
            raise _cfg.ConfigError(f"{found[0]}: none of its households is in the input table")
    elif len(table) > int(sample) > 0:
        raise NotImplementedError("random household sampling is not offered yet: list the households in hh_ids")
    return [int(h) for h in ids]


def shards(households, count):
    """``count`` slices of 0..households, the first ``households % count`` one longer (``numpy.array_split``)."""
    if not 1 <= count <= households:
        raise ValueError(f"{count} shards for {households} households")
    base, extra = divmod(households, count)
    out, start = [], 0
    for i in range(count):
        stop = start + base + (1 if i < extra else 0)
        out.append(dict(name=f"shard_{i + 1:02d}", start=start, stop=stop))
        start = stop
    return out


def skim_files(configs, data):
    """The OMX files of the run's one zone system: network_los.yaml's ``taz_skims`` in the data directory, sorted."""
    los = _cfg.Configs(configs).settings("network_los.yaml")
    if int(los.get("zone_system", 1)) != 1:
        raise NotImplementedError("only one-zone systems are supported yet")
    named = los.get("taz_skims")
    if isinstance(named, dict):
        named = named.get("omx")
    if not named:
        raise _cfg.ConfigError("network_los.yaml names no taz_skims")
    files = []
    for pattern in [named] if isinstance(named, str) else list(named):
        hits = sorted(glob.glob(str(Path(data) / pattern)))
        if not hits:
            raise _cfg.ConfigError(f"no skim file matches {pattern!r} in {data}")
        files += hits
    return sorted(set(files))


def skim_store(configs, data, store, log=None):
    """The compact skim store at ``store``: built from the run's OMX files, or checked against them."""
    files = skim_files(configs, data)
    store = Path(store)
    if not store.exists():
        _store.build(files, store, log=log)
        return str(store), "built"
    sources = json.loads((store / "MANIFEST.json").read_text())["sources"]
    have = sorted((Path(p).name, int(v["bytes"])) for p, v in sources.items())
    want = sorted((Path(p).name, Path(p).stat().st_size) for p in files)
    if have != want:
        raise ValueError(f"{store} was built from other skim files: {have} against {want}")
    return str(store), "checked"


def make(configs, data, store, shard_count, seed=None, use_shadow_pricing=None, trip_scheduling_chunks=None, log=None):
    configs = [str(Path(c)) for c in configs]
    settings = _cfg.Configs(configs).settings("settings.yaml")
    if seed is None:
        seed = settings.get("rng_base_seed", 0)
        if seed is None:
            raise NotImplementedError("rng_base_seed: None (a seed drawn at run time) is not supported: name a seed")
    order = household_order(configs, data)
    store, how = skim_store(configs, data, store, log=log)
    plan = dict(
        format=FORMAT,
        configs=configs,
        data=str(Path(data)),
        skims=store,
        seed=int(seed),
        sample_size=0,
        household_order=order,
        shards=shards(len(order), shard_count),
    )
    if use_shadow_pricing is not None:
        plan["use_shadow_pricing"] = bool(use_shadow_pricing)
    summary = dict(households=len(order), shards=shard_count, skims=how, seed=int(seed))
    if trip_scheduling_chunks:
        plan["trip_scheduling_chunks"] = [[int(t) for t in chunk] for chunk in trip_scheduling_chunks]
        summary["trip_scheduling_chunks"] = [len(chunk) for chunk in plan["trip_scheduling_chunks"]]
    return plan, summary


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m atgraph.engine.run.plan")
    ap.add_argument("out")
    ap.add_argument("-c", "--configs", action="append", required=True)
    ap.add_argument("-d", "--data", required=True)
    ap.add_argument("--skims", required=True)
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--use-shadow-pricing", choices=("settings", "on", "off"), default="settings")
    ap.add_argument("--trip-scheduling-chunks", default=None)
    a = ap.parse_args(argv)
    switch = None if a.use_shadow_pricing == "settings" else a.use_shadow_pricing == "on"
    chunks = json.loads(Path(a.trip_scheduling_chunks).read_text()) if a.trip_scheduling_chunks else None
    plan, summary = make(
        a.configs, a.data, a.skims, a.shards, a.seed, switch, chunks, log=lambda m: print(m, flush=True)
    )
    Path(a.out).write_text(json.dumps(plan))
    print(json.dumps(summary), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
