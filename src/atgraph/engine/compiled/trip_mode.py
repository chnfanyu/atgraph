"""Trip mode choice (#30) with the spec compiled.

``trip_mode_choice.evaluate`` per segment: the preprocessor on the choosers, the spec's expression values, the
utilities, the nested logit.  Here the same steps with the compiled preprocessor (``rows.CompiledPre``), the compiled
rows (``rows.Compiled``) and the nested logit as one loop (``rows.nested_logit``); with one preprocessor that writes
none of the skims' key columns, its columns go to the compiled rows as arrays and are not assigned into the choosers
first.  The utilities, probabilities and logsums are the plain code's bit for bit (``check=True`` computes the
plain utilities and nested logit as well and counts the rows that differ in any bit).

``p30`` is the expected tables' request (``EngineBase.p30``): the probabilities of synthetic trips -- rows of the
trips table with other origins, destinations or departures -- in chunks.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .. import expressions as _expr
from .. import logit as _logit
from ..steps import trip_mode_choice as _m30
from ..tables import plain
from . import rows as R


def evaluate(model, merged, tables, skim_dict, check=False):
    """``trip_mode_choice.evaluate`` with each segment's expression values and utilities from ``rows.Compiled``:
    (the evaluation, a report).  With ``check``, the plain utilities and nested logit too, and the report counts
    the rows whose utilities, or probabilities and logsum, differ in any bit."""
    n, A = len(merged), len(model.alternatives)
    U = np.full((n, A), np.nan)
    P = np.full((n, A), np.nan)
    L = np.full(n, np.nan)
    constants = dict(model.constants)
    constants.update(
        ORIGIN="origin",
        DESTINATION="destination",
        MIN_PER_PERIOD=model.periods.period_minutes,
        PERIODS_PER_HOUR=60 / model.periods.period_minutes,
    )
    utilities_locals = _expr.local_utilities(model.global_constants)
    done, report = 0, dict(differ=0, fallback=None)
    for segment, rows in merged.groupby(_m30.SEGMENT, observed=True):
        rows = rows.copy()
        coefficients, spec, nests = model.segment(segment)
        if list(spec.columns) != model.alternatives:
            raise ValueError("segment spec columns differ from the alternatives")
        locals_dict = dict(constants)
        locals_dict.update(coefficients)
        skims = _m30._skim_wrappers(skim_dict)
        factory = lambda: _m30._skim_wrappers(skim_dict)  # a build's own wrappers
        gathered = {}  # skim values by (wrapper, key): the preprocessor's and the rows' (the keys' columns unchanged)
        comp, extra = None, None
        if model.preprocessors and len(model.preprocessors) == 1 and not check:
            _expr.set_targets(rows, skims)
            pre_locals = dict(utilities_locals)
            pre_locals.update(locals_dict)
            pre_locals.update(skims)
            pre_locals["skim_dict"] = skim_dict
            pre_spec, table_names = model.preprocessors[0]
            helpers = {t: plain(tables[t]) for t in table_names}
            cp = R.compiled_preprocessor(model, segment, pre_spec, rows, pre_locals, helpers, skim_dict, factory)
            if cp is not None and not (set(cp.targets) & {"origin", "destination", "trip_period"}):
                spec_locals = dict(locals_dict)
                spec_locals.update(skims)
                spec_locals["timeframe"] = "trip"
                env = dict(utilities_locals)
                env.update(spec_locals)
                comp = R.compiled_spec_after(
                    model, segment, spec, rows, env, pre_spec, pre_locals, helpers, skim_dict, factory
                )
                env_pre = dict(pre_locals)
                env_pre.update(helpers)
                env_pre["df"] = rows
                R.prefetch(env_pre, list(dict.fromkeys(cp.skim_keys() + comp.skim_keys())), gathered)
                values = cp.compute(rows, env_pre, gathered, as_dict=True)
                safe = (
                    not (set(values) & set(rows.columns))
                    and not comp.reads_df_in_fallback()
                    and all(
                        np.asarray(v).dtype.kind in "biuf"
                        and not isinstance(getattr(v, "dtype", None), pd.CategoricalDtype)
                        for v in values.values()
                    )
                )
                if safe:
                    extra = values
                else:
                    results = pd.DataFrame.from_dict(values)
                    results.index = rows.index
                    _expr.assign_in_place(rows, results)
                model_pre_done = True
            else:
                model_pre_done = False
        else:
            model_pre_done = False
        if model.preprocessors and not model_pre_done:
            _expr.set_targets(rows, skims)
            pre_locals = dict(utilities_locals)
            pre_locals.update(locals_dict)
            pre_locals.update(skims)
            pre_locals["skim_dict"] = skim_dict
            for pre_spec, table_names in model.preprocessors:
                helpers = {t: plain(tables[t]) for t in table_names}
                cp = R.compiled_preprocessor(model, segment, pre_spec, rows, pre_locals, helpers, skim_dict, factory)
                if cp is None:
                    results = _expr.compute_columns(rows, pre_spec.copy(), helpers, pre_locals)
                    gathered.clear()
                else:
                    env_pre = dict(pre_locals)
                    env_pre.update(helpers)
                    env_pre["df"] = rows
                    results = cp.compute(rows, env_pre, gathered)
                    if set(results.columns) & {"origin", "destination", "trip_period"}:
                        gathered.clear()
                _expr.assign_in_place(rows, results)
        locals_dict.update(skims)
        locals_dict["timeframe"] = "trip"
        _expr.set_targets(rows, skims)
        env = dict(utilities_locals)
        env.update(locals_dict)
        if comp is None:
            comp = R.compiled_spec(model, segment, spec, rows, env, skims, skim_dict, factory)
        u = comp.utilities(rows, env, spec.to_numpy(), gathered, extra)
        if check:
            ref = _expr.utilities(_expr.expression_values(spec, rows, env), spec.to_numpy())
            report["differ"] += int((~(u.view(np.int64) == ref.view(np.int64)).all(axis=1)).sum())
        report["fallback"] = comp.fallback
        p, ls = R.nested_logit(u, model.alternatives, nests)
        if check:
            p0, ls0 = _logit.nested_logit(u, model.alternatives, nests)
            report["nl_differ"] = report.get("nl_differ", 0) + int(
                (
                    ~((p.view(np.int64) == p0.view(np.int64)).all(axis=1) & (ls.view(np.int64) == ls0.view(np.int64)))
                ).sum()
            )
        at = merged.index.get_indexer(rows.index)
        if (at < 0).any():
            raise ValueError("segment rows not found in the choosers")
        U[at], P[at], L[at] = u, p, ls
        done += len(rows)
    if done != n:
        raise ValueError(f"{n - done} choosers have no {_m30.SEGMENT}")
    return _m30.Evaluation(list(model.alternatives), U, P, L, {}), report


def p30_reports(base, src, origin=None, destination=None, depart=None, chunk=250_000, check=False):
    """``EngineBase.p30`` with ``evaluate`` above: (the step's alternatives, P rows in the order of ``src``, the
    chunks' reports)."""
    model = base.model(("trip_mode_choice",), lambda: _m30.Model(base.configs()))
    tables = base.parent_tables(
        "trip_mode_choice", ("trips", "tours", "persons", "households", "land_use", "accessibility")
    )
    trips = tables["trips"]
    src = np.asarray(src, dtype=np.int64)
    n = len(src)
    P = np.empty((n, len(model.alternatives)))
    base_id = int(trips.index.max()) + 1
    reports = []
    for a in range(0, n, chunk):
        b = min(a + chunk, n)
        syn = trips.loc[src[a:b]].copy()
        for col, v in (("origin", origin), ("destination", destination), ("depart", depart)):
            if v is not None:
                syn[col] = np.asarray(v[a:b]).astype(syn[col].dtype)
        syn.index = pd.Index(np.arange(base_id + a, base_id + b, dtype=np.int64), name=trips.index.name)
        tab = dict(tables, trips=syn)
        merged = _m30.choosers(model, tab)
        ev, rep = evaluate(model, merged, tab, base.skim_dict(), check=check)
        P[a:b] = ev.probabilities
        reports.append(rep)
    return list(model.alternatives), P, reports


def p30(base, src, origin=None, destination=None, depart=None, chunk=250_000):
    """The faster twin of ``EngineBase.p30``: (the step's alternatives, P rows in the order of ``src``)."""
    return p30_reports(base, src, origin=origin, destination=destination, depart=depart, chunk=chunk)[:2]
