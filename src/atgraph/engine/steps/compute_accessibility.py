"""Step 3, ``compute_accessibility``, as ActivitySim 1.5.1 computes it (``abm.models.accessibility``).

Scope: one-zone systems; the downcasting settings must be off (each refused, not ignored); ``network_los`` is in the
expressions' scope as a name only.

For each origin zone (the accessibility table's index, the land use order) and every destination zone (the land use
order), the assignment spec (``accessibility.csv``) is evaluated over the origin-destination rows: ``orig`` repeated,
``dest`` tiled, the ``land_use_columns`` tiled, the ``land_use_columns_orig`` repeated as ``landuse_orig_<c>``; in
scope the local utilities, ``log`` and ``exp``, the settings' ``CONSTANTS``, ``skim_od`` (orig -> dest) and
``skim_do`` (dest -> orig) over ActivitySim's float32 skims.  Each non-temporary target is then summed over the
destinations and its logarithm taken (``_accumulate_accessibility``, a numba loop): per origin an accumulator that
starts at the integer 0 and adds the destinations' values in land use order (float64 for float values, int64 for
integer ones, numba's type unification), ``log1p`` of the sum in float64, stored in the values' dtype.  The engine
does the same additions in the same order, all origins of a block at once, and ``np.log1p`` of the C library
(numba's ``log1p`` calls the same function).  Elementwise arithmetic stays in numpy whatever the block size
(``expressions.numexpr_threshold(NUMPY)``): the reference table, which ActivitySim evaluated in one chunk, is
numpy's arithmetic, not numexpr's.

ActivitySim evaluates the whole table in one chunk (``chunk_size`` 0); the engine evaluates blocks of origins.  Every
value depends on its own origin-destination row only, and every sum on its own origin, so the blocks change nothing.
With ``workers`` > 1 the blocks are evaluated at once by processes forked from this one and joined in order; each
block's skim lookups are replayed here in block order, so the usage record (#33) is the one-process run's.
The accessibility table must be empty (ActivitySim's check).  ``network_los`` is offered as a name only (no ARC
expression uses it); three-zone systems are not offered.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .. import expressions as _expr
from .. import skims as _skims

STEP = "compute_accessibility"
ORIGINS_PER_BLOCK = 128


class Model:
    """The configuration of step 3, read once."""

    def __init__(self, configs):
        s = configs.settings("accessibility.yaml")
        spec_name = s.get("SPEC", "accessibility.csv")
        self.spec = configs.assignment_spec(spec_name)
        self.constants = dict(s.get("CONSTANTS") or {})
        self.land_use_columns = list(s.get("land_use_columns") or [])
        self.land_use_columns_orig = list(s.get("land_use_columns_orig") or [])
        self.global_constants = configs.global_constants()
        settings = configs.settings("settings.yaml")
        if settings.get("zone_system", 1) not in (1, None) or configs_has_three_zone(configs):
            raise NotImplementedError("compute_accessibility: only one-zone systems are offered")
        for key in ("downcast_int", "downcast_float"):
            if settings.get(key):
                raise NotImplementedError(f"settings {key}: downcasting is not offered")


def configs_has_three_zone(configs):
    try:
        los = configs.settings("network_los.yaml")
    except Exception:
        return False
    return int(los.get("zone_system", 1) or 1) == 3


@dataclass
class Result:
    accessibility: pd.DataFrame
    timing: dict = field(default_factory=dict)


def accumulate(values, n_origins, n_destinations):
    """``_accumulate_accessibility`` for a block: rows are origins, destinations in order.  The accumulator starts
    at 0 and adds each destination's value; float values widen to float64 exactly (numba's int64 + float32 is
    float64), integers and booleans add as int64; then log1p in float64, stored in the values' dtype."""
    a = np.asarray(values)
    if a.ndim != 1 or a.size != n_origins * n_destinations:
        raise ValueError("accessibility values do not have one row per origin and destination")
    block = a.reshape(n_origins, n_destinations)
    kind = a.dtype.kind
    if kind == "f":
        acc = np.zeros(n_origins, dtype=np.float64)
        wide = block.astype(np.float64, copy=False)
    elif kind in "iub":
        acc = np.zeros(n_origins, dtype=np.int64)
        wide = block.astype(np.int64, copy=False)
    else:
        raise TypeError(f"accessibility values of dtype {a.dtype} are not summed by ActivitySim's loop")
    for d in range(n_destinations):
        acc += wide[:, d]
    return np.log1p(acc.astype(np.float64, copy=False)).astype(a.dtype)


def od_frame(origins, land_use_df, orig_land_use_df):
    """``compute_accessibilities_for_zones``' origin-destination rows for a block of origins."""
    n = len(origins)
    dest = land_use_df.index.values
    od = {"orig": np.repeat(origins, len(dest)), "dest": np.tile(dest, n)}
    for c in land_use_df.columns:
        od[c] = np.tile(land_use_df[c].to_numpy(), n)
    if orig_land_use_df is not None:
        for c in orig_land_use_df:
            od[f"landuse_orig_{c}"] = np.repeat(orig_land_use_df[c], len(dest))
    return pd.DataFrame(od)


def _evaluate_block(model, chunk, land_use_df, orig_land_use, skim_dict, zones):
    """One block of origins: (its accessibility rows, seconds evaluating, seconds summing)."""
    origins = chunk.index.values
    t0 = time.perf_counter()
    od = od_frame(origins, land_use_df, orig_land_use.loc[chunk.index] if orig_land_use is not None else None)
    env = _expr.local_utilities(model.global_constants)
    env.update({"log": np.log, "exp": np.exp, "network_los": _expr._Unavailable("network_los")})
    env.update(model.constants)
    skim_od, skim_do = skim_dict.wrap("orig", "dest"), skim_dict.wrap("dest", "orig")
    _skims.set_skim_wrapper_targets(od, [skim_od, skim_do])
    env.update({"skim_od": skim_od, "skim_do": skim_do, "df": od})
    with _expr.numexpr_threshold(_expr.NUMPY):
        results = _expr.assign_variables(model.spec, od, env)
    t1 = time.perf_counter()
    new = {c: accumulate(results[c].to_numpy(), len(origins), zones) for c in results.columns}
    return chunk.assign(**new), t1 - t0, time.perf_counter() - t1


_JOB = {}


def _forked_block(start):
    """A block for a forked process (``_JOB`` inherited): its rows and seconds, and the skim keys it looked up in
    order of first lookup."""
    j = _JOB
    _skims.usage_reset()
    out = _evaluate_block(
        j["model"],
        j["accessibility"].iloc[start : start + j["per_block"]],
        j["land_use_df"],
        j["orig_land_use"],
        j["skim_dict"],
        j["zones"],
    )
    return out + (_skims.usage_record(),)


def run(model, tables, skim_dict, origins_per_block=ORIGINS_PER_BLOCK, workers=1):
    """Step 3 on the land use and (empty) accessibility tables: the accessibility table."""
    accessibility = tables["accessibility"]
    land_use = tables["land_use"]
    if len(accessibility.columns) > 0:
        raise RuntimeError("accessibility table is not empty.")
    land_use_df = land_use[model.land_use_columns]
    orig_land_use = land_use[model.land_use_columns_orig] if model.land_use_columns_orig else None
    zones = len(land_use_df)
    starts = list(range(0, len(accessibility.index), origins_per_block))
    if workers > 1 and len(starts) > 1:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor

        _JOB.update(
            model=model,
            accessibility=accessibility,
            per_block=origins_per_block,
            land_use_df=land_use_df,
            orig_land_use=orig_land_use,
            skim_dict=skim_dict,
            zones=zones,
        )
        try:
            with ProcessPoolExecutor(min(workers, len(starts)), mp_context=mp.get_context("fork")) as ex:
                parts = list(ex.map(_forked_block, starts))
        finally:
            _JOB.clear()
        for *_, usage in parts:  # the lookups in block order: the one-process record
            for key in usage:
                _skims._touch(key)
    else:
        parts = [
            _evaluate_block(
                model, accessibility.iloc[s : s + origins_per_block], land_use_df, orig_land_use, skim_dict, zones
            )
            for s in starts
        ]
    out = pd.concat([p[0] for p in parts])
    return Result(out, dict(evaluate=sum(p[1] for p in parts), accumulate=sum(p[2] for p in parts)))
