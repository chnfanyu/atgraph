"""What the tasks of a shard keep for each other (``atgraph.engine.speed``: share).

Stage 5 computes a shard's tables world by world, in a classes task and a world task per k:

    #19, #23          tour mode choice in a world from kept evaluations: ``atgraph.engine.kept`` (``tasks_of`` names
                      the shard's directory for it)
    after #22         The classes task and the world task k run #19 to #22 with the same world on the same
                      households from the same state and the same streams.  The classes task keeps the tours table
                      and #19's weights of each k in the shard's directory (``keep_after22``), and the world task
                      takes them (``take_after22``) instead of running the steps.
    the Leaf          The structure of the trip tables (``leaf.Leaf``) is made from the configuration, the skims
                      and #30's alternatives: once per process (``leaf_for``, the twin of ``base.leaf_for``).

Everything here hands on results the plain code computed: the same bits.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

from atgraph.engine import kept as _engine_kept
from atgraph.engine.steps import trip_mode_choice as _m30

from . import base as _B
from . import inputs as _I

tasks_of = _engine_kept.tasks_of


def forget(directory):
    """A finished shard: what its tasks kept is removed (#19's evaluation, any state after #22 not taken)."""
    _engine_kept.forget(directory)
    for f in Path(directory).glob("kept_after22_k*"):
        f.unlink()


# ---------------------------------------------------------------- the state after #22 of world k


def _paths22(directory, k):
    d = Path(directory)
    return d / f"kept_after22_k{int(k)}.parquet", d / f"kept_after22_k{int(k)}.npz"


def keep_after22(directory, k, tours, w19, pos19):
    """The classes task's hand-over of world k: the tours table after #22 (the only table #19-#22 write) and #19's
    weights and counts of positive modes, into the shard's directory."""
    pq, nz = _paths22(directory, k)
    tmp_pq, tmp_nz = pq.with_name(pq.name + ".tmp"), nz.with_name(nz.name + ".tmp.npz")
    tours.to_parquet(tmp_pq, engine="pyarrow", index=True)
    np.savez(
        tmp_nz,
        w19_id=w19.index.to_numpy(np.int64),
        w19=w19.to_numpy(np.float64),
        pos19_id=pos19.index.to_numpy(np.int64),
        pos19=pos19.to_numpy(np.int64),
    )
    os.replace(tmp_nz, nz)
    os.replace(tmp_pq, pq)  # the parquet last: a reader that finds it finds both


def take_after22(directory, k):
    """The world task's side: (tours, #19's weights, the counts of positive modes) of world k as the classes task
    kept them, the files then removed; None where they are not there (the world task then runs the steps)."""
    pq, nz = _paths22(directory, k)
    if not pq.exists() or not nz.exists():
        return None
    tours = pd.read_parquet(pq, engine="pyarrow")
    z = np.load(nz)
    w19 = pd.Series(z["w19"], index=pd.Index(z["w19_id"], name="tour_id"))
    pos19 = pd.Series(z["pos19"], index=pd.Index(z["pos19_id"], name="tour_id"))
    os.unlink(pq)
    os.unlink(nz)
    return tours, w19, pos19


# ---------------------------------------------------------------- the Leaf

_LEAVES = {}
STATS_LEAF = dict(calls=0, made=0)


def _leaf_key(base):
    model = base.model(("trip_mode_choice",), lambda: _m30.Model(base.configs()))
    land_use = base.saved(base.last_phase).table("land_use")
    configs = base.configs()
    try:
        hash(configs)
    except TypeError:
        configs = repr(configs)
    return (configs, id(base.skim_dict()), int(land_use.index[0]), tuple(model.alternatives), id(_I.period_index))


def leaf_for(base):
    """The faster twin of ``base.leaf_for``: made once per set of inputs in this process."""
    STATS_LEAF["calls"] += 1
    k = _leaf_key(base)
    leaf = _LEAVES.get(k)
    if leaf is None:
        leaf = _B.leaf_for.plain(base)
        _LEAVES[k] = leaf
        STATS_LEAF["made"] += 1
    return leaf
