"""Tour and at-work subtour mode choice (#19, #23) with the spec compiled.

``tour_mode_choice.evaluate`` per segment: the periods (in_period, out_period), the preprocessor on the choosers
(``compute_columns``, the frame as ``df``), the spec's expression values, the utilities, the nested logit.  Here the
same steps with the compiled preprocessor (``rows.CompiledPre``: the targets the compiler does not cover by pandas
first), the compiled rows (``rows.Compiled``) and the nested logit as one loop; the columns the evaluation returns
(the periods and the preprocessor's columns) are the plain code's.  With one preprocessor, its columns go to the
compiled rows as arrays and are not assigned into the choosers first (``_fused``).  U, P, the logsums and the
returned columns are the plain code's bit for bit.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from .. import expressions as _expr
from ..steps import tour_mode_choice as _m19
from ..tables import plain
from . import rows as R


def evaluate(model, merged, tables, skim_dict, ordinal):
    """``tour_mode_choice.evaluate`` with the compiled preprocessor, rows and nested logit."""
    n, A = len(merged), len(model.alternatives)
    U = np.full((n, A), np.nan)
    P = np.full((n, A), np.nan)
    L = np.full(n, np.nan)
    utilities_locals = _expr.local_utilities(model.global_constants)
    timing = dict(preprocessor=0.0, expressions=0.0, utilities=0.0, logit=0.0)
    groups = merged.groupby(_m19.SEGMENT, observed=True) if ordinal == 19 else [("atwork", merged)]
    columns, done = [], 0
    for segment, rows in groups:
        rows = rows.copy()
        coefficients, spec, nests = model.segment(str(segment))
        if list(spec.columns) != model.alternatives:
            raise ValueError("segment spec columns differ from the alternatives")
        skims = _m19._skims(skim_dict, ordinal)
        wrappers = {k: v for k, v in skims.items() if not isinstance(v, str)}
        factory = lambda: {k: v for k, v in _m19._skims(skim_dict, ordinal).items() if not isinstance(v, str)}
        locals_dict = dict(model.constants)
        locals_dict.update(skims)
        locals_dict.update(coefficients)
        t0 = time.perf_counter()
        if "in_period" in rows or "out_period" in rows:
            raise ValueError("the choosers already have in_period or out_period")
        rows["in_period"] = model.periods.label(rows[skims["in_time_col_name"]], as_cat=True)
        rows["out_period"] = model.periods.label(rows[skims["out_time_col_name"]], as_cat=True)
        before = list(rows.columns)
        _expr.set_targets(rows, skims)
        keys = {getattr(w, k, None) for w in wrappers.values() for k in ("orig_key", "dest_key", "dim3_key")} - {None}
        gathered = {}
        fused = None
        if len(model.preprocessors) == 1 and model.preprocessors[0][2] in (None, "df", "choosers"):
            fused = _fused(
                model,
                ordinal,
                segment,
                rows,
                before,
                tables,
                skims,
                skim_dict,
                factory,
                utilities_locals,
                locals_dict,
                keys,
                gathered,
                spec,
            )
        if fused is not None:
            u, cols_frame = fused
            t1 = t3 = time.perf_counter()
            p, ls = R.nested_logit(u, model.alternatives, nests)
            t4 = time.perf_counter()
            timing["preprocessor"] += t1 - t0
            timing["logit"] += t4 - t3
            at = merged.index.get_indexer(rows.index)
            if (at < 0).any():
                raise ValueError("segment rows not found in the choosers")
            U[at], P[at], L[at] = u, p, ls
            columns.append(cols_frame)
            done += len(rows)
            continue
        for pre_spec, table_names, alias in model.preprocessors:
            pre_locals = dict(utilities_locals)
            pre_locals.update(locals_dict)
            pre_locals.update(skims)
            pre_locals["skim_dict"] = skim_dict
            helpers = {t: plain(tables[t]) for t in table_names}
            cp = None
            if alias in (None, "df", "choosers"):
                cp = R.compiled_preprocessor(
                    model,
                    ("t19", ordinal, str(segment), str(alias)),
                    pre_spec,
                    rows,
                    pre_locals,
                    helpers,
                    skim_dict,
                    factory,
                )
            if cp is None:
                results = _expr.compute_columns(rows, pre_spec.copy(), helpers, pre_locals, df_alias=alias)
                gathered.clear()
            else:
                env_pre = dict(pre_locals)
                env_pre.update(helpers)
                env_pre["df"] = rows
                if alias:
                    env_pre[alias] = rows
                results = cp.compute(rows, env_pre, gathered)
                if set(results.columns) & keys:
                    gathered.clear()
            _expr.assign_in_place(rows, results)
        if rows.index.name not in rows:
            rows[rows.index.name] = rows.index
        _expr.set_targets(rows, skims)
        env = dict(utilities_locals)
        env.update(locals_dict)
        t1 = time.perf_counter()
        comp = R.compiled_spec(model, ("t19", ordinal, str(segment)), spec, rows, env, skims, skim_dict, factory)
        u = comp.utilities(rows, env, spec.to_numpy(), gathered)
        t3 = time.perf_counter()
        p, ls = R.nested_logit(u, model.alternatives, nests)
        t4 = time.perf_counter()
        timing["preprocessor"] += t1 - t0
        timing["expressions"] += t3 - t1
        timing["logit"] += t4 - t3
        at = merged.index.get_indexer(rows.index)
        if (at < 0).any():
            raise ValueError("segment rows not found in the choosers")
        U[at], P[at], L[at] = u, p, ls
        columns.append(rows[["in_period", "out_period"] + [c for c in rows.columns if c not in before]])
        done += len(rows)
    if done != n:
        raise ValueError(f"{n - done} choosers have no {_m19.SEGMENT}")
    cols = pd.concat(columns).reindex(merged.index) if columns else pd.DataFrame(index=merged.index)
    return _m19.Evaluation(list(model.alternatives), U, P, L, cols, timing)


_FUSE_OK = {}  # (model, ordinal, segment) -> whether its preprocessor's columns can go to the utilities unassigned
NOT_FUSED = []  # (segment, why) of each build that fell back to the assigning way


def _fused(
    model,
    ordinal,
    segment,
    rows,
    before,
    tables,
    skims,
    skim_dict,
    factory,
    utilities_locals,
    locals_dict,
    keys,
    gathered,
    spec,
):
    """The segment's utilities and returned columns with the one preprocessor's columns handed to the compiled rows
    (as the destination logsums' legs), not assigned into the rows: (U, the columns the plain code returns) or None
    where that does not apply (then the assigning way).  The plain code adds the index as a column after the
    preprocessor; here before it (the
    rows' sample for the build needs it) -- a preprocessor that wrote a column of that name goes the assigning way."""
    tag = (id(model), ordinal, str(segment))
    if _FUSE_OK.get(tag) is False:
        return None
    pre_spec, table_names, alias = model.preprocessors[0]
    idx = rows.index.name
    if idx is None or idx in rows or idx in set(map(str, pre_spec["target"])):
        _FUSE_OK[tag] = False
        return None
    pre_locals = dict(utilities_locals)
    pre_locals.update(locals_dict)
    pre_locals.update(skims)
    pre_locals["skim_dict"] = skim_dict
    helpers = {t: plain(tables[t]) for t in table_names}
    cp = R.compiled_preprocessor(
        model, ("t19", ordinal, str(segment), str(alias)), pre_spec, rows, pre_locals, helpers, skim_dict, factory
    )
    if cp is None or R.reads_own_targets(pre_spec) or (set(cp.targets) & keys):
        _FUSE_OK[tag] = False
        return None
    head = rows.iloc[: R.SAMPLE].copy()  # the build's rows: the index already a column, as the plain code has it then
    head[idx] = head.index
    env = dict(utilities_locals)
    env.update(locals_dict)
    try:
        comp = R.compiled_spec_after(
            model, ("t19", ordinal, str(segment)), spec, head, env, pre_spec, pre_locals, helpers, skim_dict, factory
        )
    except Exception as why:  # Unsupported, or the sample's preprocessor: the assigning way
        NOT_FUSED.append((str(segment), f"{type(why).__name__}: {str(why)[:120]}"))
        comp = None
    if comp is None or comp.reads_df_in_fallback():
        _FUSE_OK[tag] = False
        return None
    env_pre = dict(pre_locals)
    env_pre.update(helpers)
    env_pre["df"] = rows
    if alias:
        env_pre[alias] = rows
    R.prefetch(env_pre, list(dict.fromkeys(cp.skim_keys() + comp.skim_keys())), gathered)
    values = cp.compute(rows, env_pre, gathered, as_dict=True)
    if not all(
        np.asarray(v).dtype.kind in "biuf" and not isinstance(getattr(v, "dtype", None), pd.CategoricalDtype)
        for v in values.values()
    ):
        _FUSE_OK[tag] = False
        return None
    _FUSE_OK[tag] = True
    rows[idx] = rows.index  # from here the fused way: the rows as the kernel reads them
    u = comp.utilities(rows, env, spec.to_numpy(), gathered, values)
    new = [c for c in values if c not in before]
    parts = {"in_period": rows["in_period"], "out_period": rows["out_period"]}
    for c in new:
        parts[c] = values[c]
    parts[idx] = rows[idx]
    return u, pd.DataFrame(parts, index=rows.index)
