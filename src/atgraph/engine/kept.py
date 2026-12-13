"""Evaluations of tour mode choice kept between calls (``speed``: share).

The expected tables run tour mode choice in worlds -- every tour at its k-th mode of positive probability -- and the
worlds repeat the evaluation on the same rows:

    #19 in a world    A block of work that names a directory (``tasks_of``: the tasks of one shard) runs tour mode
                      choice with a world k for k = 1, 2, ... on households with a tour of k or more modes of
                      positive probability, again and again on the same tours.  A tour's utilities, probabilities
                      and logsum are its own row's, so one evaluation serves them all: the first call inside the
                      block is the plain code's and its evaluation is kept (in the process, and in the directory for
                      the tasks that run in other processes); every later call takes its tours' rows from it and
                      does the rest as the plain code does (the run's uniforms, the drawn choice, the k-th positive
                      mode and its weight).
    #23 in a world    At-work subtour mode choice is run once per world (k, j), always from the same state with
                      only j changed; everything before the j-th mode is the same, and is kept from the last call
                      while its inputs are the same objects.

Outside ``tasks_of`` and without a world, ``tour_mode_run`` is the plain code.  What is handed on was computed by
the plain code (or its compiled twin): the same bits.
"""

from __future__ import annotations

import contextlib
import os
from pathlib import Path

import numpy as np
import pandas as pd

from .steps import tour_mode_choice as _m19

SCOPE = [None]  # (a directory, "classes" or "world") while a block of work that reuses #19's evaluation runs


@contextlib.contextmanager
def tasks_of(directory, role):
    """The block in which the tasks of one shard run: #19 in a world takes the evaluation kept in ``directory``."""
    before = SCOPE[0]
    SCOPE[0] = (str(directory), role)
    try:
        yield
    finally:
        SCOPE[0] = before


def forget(directory):
    """The block's work is done: the kept evaluation is removed."""
    directory = Path(directory)
    _KEPT19.pop(str(directory), None)
    if (directory / FILE19).exists():
        (directory / FILE19).unlink()


def tour_mode_run(model, tables, skim_dict, ordinal, base_seed=0, world=None, weigh=False):
    """The faster twin of ``tour_mode_choice.run``."""
    if ordinal == 23 and world is not None:
        return _run23(model, tables, skim_dict, ordinal, base_seed=base_seed, world=world, weigh=weigh)
    return _run19(model, tables, skim_dict, ordinal, base_seed=base_seed, world=world, weigh=weigh)


# ---------------------------------------------------------------- #19 in a world: the kept evaluation

FILE19 = "kept_tour_mode_choice.npz"
_KEPT19 = {}  # the directory -> (position by tour id, U, P, L, alternatives); the last one only
STATS19 = dict(calls=0, kept=0, written=0, loaded=0, plain=0)


def _path19(directory):
    return Path(directory) / FILE19


def _kept19(directory):
    key = str(directory)
    if key in _KEPT19:
        return _KEPT19[key]
    p = _path19(directory)
    if not p.exists():
        return None
    z = np.load(p)
    entry = (pd.Index(z["ids"]), z["U"], z["P"], z["L"], [str(a) for a in z["alternatives"]])
    _KEPT19.clear()
    _KEPT19[key] = entry
    STATS19["loaded"] += 1
    return entry


def _keep19(directory, index, ev):
    ids = index.to_numpy(np.int64)
    p = _path19(directory)
    tmp = p.with_name(p.name + ".tmp.npz")
    np.savez(
        tmp,
        ids=ids,
        U=np.asarray(ev.utilities, np.float64),
        P=np.asarray(ev.probabilities, np.float64),
        L=np.asarray(ev.logsums, np.float64),
        alternatives=np.array([str(a) for a in ev.alternatives]),
    )
    os.replace(tmp, p)
    _KEPT19.clear()
    _KEPT19[str(directory)] = (
        pd.Index(ids),
        np.asarray(ev.utilities),
        np.asarray(ev.probabilities),
        np.asarray(ev.logsums),
        [str(a) for a in ev.alternatives],
    )
    STATS19["written"] += 1


def _run19(model, tables, skim_dict, ordinal, base_seed=0, world=None, weigh=False):
    """``tour_mode_choice.run``; #19 in a world within a shard's classes or world task takes the shard's kept rows."""
    ctx = SCOPE[0]
    if ordinal != 19 or world is None or ctx is None:
        return _m19.run.plain(model, tables, skim_dict, ordinal, base_seed=base_seed, world=world, weigh=weigh)
    STATS19["calls"] += 1
    directory, role = ctx
    plain_t = _m19.plain_tables(tables)
    tours_t = plain_t["tours"]
    entry = _kept19(directory)
    at = None
    # #19's choosers are the tours table's rows in its order (``choosers``: the merge keeps them, and checks it); a
    # table the plain code refuses (school-escort tours, at-work subtours among the primary tours) goes to it
    if (
        entry is not None
        and entry[4] == [str(a) for a in model.alternatives]
        and "school_escort_tours" not in plain_t
        and not (tours_t.tour_category == "atwork").any()
    ):
        at = entry[0].get_indexer(tours_t.index)
        if (at < 0).any():
            at = None
    if at is None:
        STATS19["plain"] += 1
        r = _m19.run.plain(model, tables, skim_dict, ordinal, base_seed=base_seed, world=world, weigh=weigh)
        if role == "classes" and entry is None:
            _keep19(directory, r.tour_mode.index, r.evaluation)
        return r
    index = tours_t.index
    STATS19["kept"] += 1
    U, P, L = entry[1][at], entry[2][at], entry[3][at]
    bad = np.abs(P.sum(axis=1) - 1) > 0.001
    if bad.any():
        raise ValueError(f"{int(bad.sum())} tours have probabilities that do not sum to one")
    ev = _m19.Evaluation(list(model.alternatives), U, P, L, pd.DataFrame(index=index))
    channel = _m19.Channel("tours", _m19.STEPS[ordinal], base_seed)
    rands = channel.random_for_rows(index.to_numpy(), 1)[:, 0]
    choice = _m19._logit.make_choices(P, rands)
    choice, weight = _m19.kth_positive(P, choice, world)
    positive = (P > 0).sum(axis=1)
    alts = np.asarray(ev.alternatives, dtype=object)
    mode = pd.Series(alts[choice], index=index).astype(pd.CategoricalDtype([""] + list(ev.alternatives)))
    new = pd.DataFrame({"tour_mode": mode})
    logsum = None
    if model.logsum_column:
        logsum = pd.Series(L, index=index)
        new[model.logsum_column] = logsum
    tours = plain_t["tours"].copy()
    _m19._expr.assign_in_place(tours, new.copy())
    _m19._expr.assign_in_place(tours, new.copy())  # #19: ActivitySim assigns twice (primary_tours, then all_tours)
    return _m19.Result(ev, rands, choice, mode, logsum, tours, weight, positive)


# ---------------------------------------------------------------- #23 in a world: the last evaluation

_LAST23 = [None]
STATS23 = dict(calls=0, hits=0)


def _same(entry, model, skim_dict, base_seed, names, objs):
    return (
        entry is not None
        and entry["model"] is model
        and entry["skims"] is skim_dict
        and entry["seed"] == base_seed
        and entry["names"] == names
        and all(a is b for a, b in zip(entry["objs"], objs))
    )


def _run23(model, tables, skim_dict, ordinal, base_seed=0, world=None, weigh=False):
    """``tour_mode_choice.run``; #23 in a world from the last evaluation while its inputs are the same objects."""
    if ordinal != 23 or world is None:
        return _run19(model, tables, skim_dict, ordinal, base_seed=base_seed, world=world, weigh=weigh)
    STATS23["calls"] += 1
    names = tuple(sorted(tables))
    objs = tuple(tables[n] for n in names)
    entry = _LAST23[0]
    if _same(entry, model, skim_dict, base_seed, names, objs):
        STATS23["hits"] += 1
    else:
        _LAST23[0] = None  # the old entry's tables are let go before the new evaluation
        plain_t = _m19.plain_tables(tables)
        merged = _m19.choosers(model, plain_t, ordinal)
        ev = _m19.evaluate(model, merged, plain_t, skim_dict, ordinal)
        bad = np.abs(ev.probabilities.sum(axis=1) - 1) > 0.001
        if bad.any():
            raise ValueError(f"{int(bad.sum())} tours have probabilities that do not sum to one")
        channel = _m19.Channel("tours", _m19.STEPS[ordinal], base_seed)
        rands = channel.random_for_rows(merged.index.to_numpy(), 1)[:, 0]
        drawn = _m19._logit.make_choices(ev.probabilities, rands)
        entry = dict(
            model=model,
            skims=skim_dict,
            seed=base_seed,
            names=names,
            objs=objs,
            plain=plain_t,
            merged=merged,
            ev=ev,
            rands=rands,
            drawn=drawn,
        )
        _LAST23[0] = entry
    plain_t, merged, ev, rands, drawn = (entry[n] for n in ("plain", "merged", "ev", "rands", "drawn"))
    choice, weight = _m19.kth_positive(ev.probabilities, drawn, world)
    positive = (ev.probabilities > 0).sum(axis=1)
    alts = np.asarray(ev.alternatives, dtype=object)
    mode = pd.Series(alts[choice], index=merged.index).astype(pd.CategoricalDtype([""] + list(ev.alternatives)))
    new = pd.DataFrame({"tour_mode": mode})
    logsum = None
    if model.logsum_column:
        logsum = pd.Series(ev.logsums, index=merged.index)
        new[model.logsum_column] = logsum
    tours = plain_t["tours"].copy()
    _m19._expr.assign_in_place(tours, new.copy())
    return _m19.Result(ev, rands, choice, mode, logsum, tours, weight, positive)
