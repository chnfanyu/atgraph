"""ActivitySim's expression files, evaluated with the same Python and pandas semantics.

Two kinds of files:

* assignment files (preprocessors, annotations): ``activitysim.core.assign.assign_variables``.  Every
  expression is Python, evaluated in order with ``df``, the helper tables, the locals and every earlier
  target in scope.  ``_name`` targets are temporaries; ``_NAME`` targets are scalars.
* utility specs: ``activitysim.core.simulate.eval_utilities``.  An expression starting with ``@`` is
  Python; any other is a pandas expression over the chooser columns (``DataFrame.eval``).

The values are those ActivitySim computes because the code that computes them is the same code: the
same objects (pandas Series of the same dtypes, float32 skim values), the same operators.  Only the step
from expression values to utilities differs (``utilities``, below).

Definitions marked ``Adapted from ActivitySim`` are copied or adapted from its source; see ``THIRD_PARTY_NOTICES.md``.
"""

from __future__ import annotations

import logging
from collections import OrderedDict
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.core.computation import expressions as _pandas_expressions

from . import skims as _skims


# Adapted from ActivitySim 1.5.1: activitysim/core/util.py (BSD-3-Clause).
def reindex(series1, series2):
    """``activitysim.core.util.reindex``: series1's values at series2's keys, on series2's index."""
    result = series1.reindex(series2)
    try:
        result.index = series2.index
    except AttributeError:
        pass
    return result


# Adapted from ActivitySim 1.5.1: activitysim/core/util.py (BSD-3-Clause).
def reindex_i(series1, series2, dtype=np.int8):
    """``activitysim.core.util.reindex_i``."""
    return reindex(series1, series2).fillna(0).astype(dtype)


# Adapted from ActivitySim 1.5.1: activitysim/core/util.py (BSD-3-Clause).
def other_than(groups, bools):
    """``activitysim.core.util.other_than``: for each row, whether another row of its group has the property.

    ActivitySim's toolz pipeline written out with the same pandas calls: counts per group among the rows with the
    property, merged back on the group column (how="right"), missing values False; a row with the property
    needs a second one in its group.
    """
    counts = groups[bools].value_counts()
    merge_col = groups.to_frame(name="right")

    def pipeline(x):
        frame = pd.Series.to_frame(x, name="left")
        merged = pd.DataFrame.merge(frame, right=merge_col, how="right", left_index=True, right_on="right")
        return pd.Series.fillna(merged["left"], value=False)

    gt0 = pipeline(counts > 0)
    gt1 = pipeline(counts > 1)
    return gt1.where(bools, other=gt0)


class _Unavailable:
    """A local that ActivitySim offers but the engine does not (yet): any use is an error, never a guess."""

    def __init__(self, name):
        self._name = name

    def __getattr__(self, attr):
        raise NotImplementedError(f"expression uses {self._name}.{attr}, which the engine does not offer yet")

    def __call__(self, *args, **kwargs):
        raise NotImplementedError(f"expression calls {self._name}(), which the engine does not offer yet")


class _Setting:
    """``setting(name)``: ActivitySim's ``state.settings._get_attr(name)`` for a key the settings files set (their
    merged value, as the yaml reader gives it).  A key they do not set would give ActivitySim's field default or None;
    here it is an error, never a guess."""

    def __init__(self, settings):
        self._settings = dict(settings)

    def __call__(self, *args):
        if len(args) != 1:
            raise TypeError("setting() takes one name")
        if args[0] not in self._settings:
            raise NotImplementedError(f"setting({args[0]!r}): the settings files do not set it")
        return self._settings[args[0]]


def local_utilities(global_constants, settings=None):
    """``activitysim.core.assign.local_utilities``: modules, helpers and the global constants; ``setting`` when the
    caller passes the merged settings (the initialization steps' annotations use it)."""
    d = {
        "pd": pd,
        "np": np,
        "reindex": reindex,
        "reindex_i": reindex_i,
        "setting": _Setting(settings) if settings is not None else _Unavailable("setting"),
        "other_than": other_than,
        "rng": _Unavailable("rng"),
    }
    d.update(global_constants)
    return d


# Adapted from ActivitySim 1.5.1: activitysim/core/assign.py (BSD-3-Clause).
def _is_throwaway(target):
    return target == "_"


# Adapted from ActivitySim 1.5.1: activitysim/core/assign.py (BSD-3-Clause).
def _is_temp_scalar(target):
    return target.startswith("_") and target.isupper()


# Adapted from ActivitySim 1.5.1: activitysim/core/assign.py (BSD-3-Clause).
def _is_temp(target):
    return target.startswith("_")


# ``activitysim.core.assign`` evaluates temporary scalars (targets like ``_PERSON_TOUR_COUNT``) with its own module
# globals, so a lambda defined there sees numpy and pandas (ARC's ``annotate_persons_mtf`` relies on it); every
# other expression gets empty globals.  Its ActivitySim modules are not offered: any use is an error.
_ASSIGN_GLOBALS = {
    "np": np,
    "pd": pd,
    "logging": logging,
    "OrderedDict": OrderedDict,
    "Path": Path,
    "chunk": _Unavailable("chunk"),
    "timing": _Unavailable("timing"),
    "util": _Unavailable("util"),
    "workflow": _Unavailable("workflow"),
}


# Adapted from ActivitySim 1.5.1: activitysim/core/assign.py (BSD-3-Clause).
def assign_variables(spec, df, locals_dict):
    """Evaluate an assignment spec over ``df``; returns the non-temporary targets as a DataFrame.

    ``locals_dict`` already holds the local utilities, the helper tables and ``df`` (as
    ``activitysim.core.expressions.compute_columns`` builds it).
    """
    if any("rng.lognormal_for_df(df," in str(e) for e in spec["expression"]):
        raise NotImplementedError("assignment specs with rng.lognormal_for_df are not supported yet")
    env = dict(locals_dict)
    variables = {}

    def to_series(x):
        if np.isscalar(x):
            return pd.Series(x, index=df.index)
        if x is None:
            return pd.Series([x] * len(df.index), index=df.index)
        return x

    for target, expression in zip(spec["target"], spec["expression"]):
        if not isinstance(target, str):
            raise ValueError(f"target {target!r} of expression {expression!r} is not a string")
        if _is_temp_scalar(target) or _is_throwaway(target):
            x = eval(expression, dict(_ASSIGN_GLOBALS), env)
            if not _is_throwaway(target):
                env[target] = x
            continue
        with np.errstate(all="ignore"):  # ActivitySim logs numpy warnings and carries on
            values = to_series(eval(expression, {}, env))
        if not _is_temp(target):
            variables[target] = values
        env[target] = values
    if not variables:
        raise ValueError("no non-temporary variables were assigned")
    return _frame_from_dict(variables, df.index)


def _frame_from_dict(values, index):
    """``activitysim.core.util.df_from_dict``: one column per target, on ``index``."""
    out = pd.DataFrame.from_dict(values)
    out.index = index
    return out


def compute_columns(df, spec, tables, locals_dict, df_alias="df"):
    """``activitysim.core.expressions.compute_columns`` for a spec already read.

    The chooser table is in scope under its ``DF`` alias and as ``df``; the helper ``TABLES`` too.
    """
    if df_alias in tables:
        raise ValueError(f"DF alias {df_alias!r} is also a helper table")
    env = dict(locals_dict)
    env.update(tables)
    env[df_alias] = df
    env["df"] = df
    return assign_variables(spec, df, env)


# Adapted from ActivitySim 1.5.1: activitysim/core/util.py (BSD-3-Clause).
def assign_in_place(df, df2):
    """``activitysim.core.util.assign_in_place`` without downcasting (``downcast_int`` and ``downcast_float`` off)."""
    if len(df2.index.difference(df.index)):
        raise ValueError("assign_in_place: rows not in the target")
    common = df2.columns.intersection(df.columns)
    if len(common):
        old = [df[c].dtype for c in common]
        for c in common:
            if isinstance(df[c].dtype, pd.CategoricalDtype):
                from pandas.api.types import union_categoricals

                if not isinstance(df2[c].dtype, pd.CategoricalDtype):
                    df2[c] = df2[c].astype("category")
                uc = union_categoricals([df[c], df2[c]], sort_categories=True)
                df[c] = pd.Categorical(df[c], categories=uc.categories)
                df2[c] = pd.Categorical(df2[c], categories=uc.categories)
        df.update(df2)
        for c, old_dtype in zip(common, old):
            if (old_dtype == df2[c].dtype) and (df[c].dtype != old_dtype):
                df[c] = df[c].astype(old_dtype)
            if isinstance(old_dtype, pd.CategoricalDtype):
                continue
            if (
                np.issubdtype(old_dtype, np.integer)
                and np.issubdtype(df2[c].dtype, np.integer)
                and not np.issubdtype(df[c].dtype, np.integer)
            ):
                df[c] = df[c].astype(old_dtype)
    new = [c for c in df2.columns if c not in df.columns]
    df[new] = df2[new]
    for c in new:
        if pd.api.types.is_object_dtype(df[c]):
            df[c] = df[c].astype("category")


def expression_values(spec, choosers, locals_dict):
    """Expression values of a utility spec, float64 (n_expressions, n_choosers), as ``eval_utilities`` fills them.

    ``@`` expressions are Python with ``df`` = choosers; the others are pandas expressions over the
    chooser columns.  Each result is written into a float64 row, which is how ActivitySim stores it
    (booleans become 0/1, float32 values widen exactly).
    """
    env = dict(locals_dict)
    env["df"] = choosers
    exprs = spec.index.get_level_values(0) if isinstance(spec.index, pd.MultiIndex) else spec.index
    out = np.empty((len(exprs), len(choosers)))
    resolvers = None
    for i, expr in enumerate(exprs):
        with np.errstate(all="ignore"):
            if expr.startswith("@"):
                value = eval(expr[1:], {}, env)
            else:
                if resolvers is None:
                    resolvers = column_resolvers(choosers)
                value = pd.eval(expr, resolvers=fresh(resolvers), target=choosers)
        out[i] = value
    return out


NUMPY = 2**62  # a numexpr threshold no array reaches: pandas keeps every elementwise operation in numpy


@contextmanager
def numexpr_threshold(min_elements):
    """pandas evaluates elementwise Series arithmetic with numexpr above ``_MIN_ELEMENTS`` (1,000,000) elements when
    numexpr is installed, and numexpr computes float32 operands with a Python float in double; numpy keeps float32.
    So the same expression gives different bits on batches above and below the threshold.  Inside, the threshold is
    ``min_elements``: ``NUMPY`` keeps everything in numpy, the arithmetic of the ActivitySim reference runs (their tour
    destination logsums are reproduced bit for bit so, and by no numexpr arithmetic); 0 sends every eligible operation
    to numexpr;
    None leaves pandas' threshold."""
    if min_elements is None:
        yield
        return
    saved = _pandas_expressions._MIN_ELEMENTS
    _pandas_expressions._MIN_ELEMENTS = int(min_elements)
    try:
        yield
    finally:
        _pandas_expressions._MIN_ELEMENTS = saved


# Adapted from ActivitySim 1.5.1: activitysim/core/fast_eval.py (BSD-3-Clause).
def column_resolvers(df):
    """The resolvers of ``activitysim.core.fast_eval.fast_eval``: columns (as Series) and the index.

    The Series are collected once per chooser table instead of once per expression (``DataFrame.eval``
    collects them on every call); each evaluation gets fresh mappings over them (``fresh``).
    """
    from pandas.core.computation.parsing import clean_column_name

    columns = {clean_column_name(k): v for k, v in df.items() if not isinstance(k, int)}
    return (columns, df._get_index_resolvers())


def fresh(resolvers):
    """New mappings over the same columns, for one evaluation.

    pandas' eval writes the arrays it aligns back into the resolver that held the name (``Term.update`` ->
    ``Scope.swapkey``), so with shared mappings a column used by one expression reaches the next one as a bare
    array, and an ``in`` evaluated in Python then fails (``ptype in [4, 5]`` after ``ptype==1``, ARC's #20).
    ``DataFrame.eval`` builds its column resolvers on every call; the locals that ActivitySim passes as a
    resolver stay shared, as they are there.
    """
    return tuple(dict(r) for r in resolvers)


def utilities(values, coefficients):
    """U[n, a] = sum over k, in spec-row order, of X[k, n] * C[k, a]; float64, no BLAS.

    ActivitySim computes ``np.dot(X.T, C)``, whose last bits depend on how the rows are batched (the
    BLAS kernels treat a batch's remainder rows differently).  A fixed-order sum gives the same bits
    for a chooser whatever batch it is in; it differs from ActivitySim in the last place only.
    """
    C = np.asarray(coefficients, dtype=np.float64)
    U = np.zeros((C.shape[1], values.shape[1]))  # one contiguous row per alternative while summing
    for k in range(values.shape[0]):
        x = values[k]
        row = C[k]
        # A zero coefficient adds x * 0 = +-0.0, which leaves U's bits unchanged (U is never -0.0), so it
        # is skipped -- unless x has a NaN or an infinity, which ActivitySim's product carries into U.
        for a in range(len(row)) if not np.isfinite(x).all() else np.flatnonzero(row):
            U[a] += x * row[a]
    return np.ascontiguousarray(U.T)  # (n, A) in C order, as ActivitySim's np.dot gives it


def set_targets(df, skim_wrappers):
    """Point the skim wrappers at ``df`` (``simulate.set_skim_wrapper_targets``)."""
    _skims.set_skim_wrapper_targets(df, skim_wrappers)
