"""Stop frequency (#24) with each segment's spec compiled.

The step takes, per segment, the spec's expression values over the segment's tours and their sum into the utilities
(``stop_frequency.segment_utilities``).  Here the compiled rows give the utilities at once (``rows.Compiled``: the
same numbers bit for bit); a spec the compiler cannot build goes the plain way.  The compiled spec is kept by its
content: the step makes its segments' specs anew for every call.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..steps import stop_frequency as _m24
from . import rows as R

_COMPILED = {}
_MISS = object()
NOT_COMPILED = []  # why, of each spec left to the plain code


def _key(spec, rows, env):
    """By content: the step builds its segments' specs anew for every call, so an id would miss and every call
    would build again."""
    exprs = spec.index.get_level_values(0) if isinstance(spec.index, pd.MultiIndex) else spec.index
    return (
        tuple(exprs),
        tuple(spec.columns),
        np.ascontiguousarray(spec.to_numpy(dtype=np.float64)).tobytes(),
        R.dtype_key(rows),
        tuple(sorted((k, repr(v)) for k, v in env.items() if isinstance(v, (int, float, bool, str)))),
    )


def _compiled(spec, rows, env):
    key = _key(spec, rows, env)
    hit = _COMPILED.get(key, _MISS)
    if hit is _MISS:
        sample = rows.iloc[: R.SAMPLE].copy()
        env_s = dict(env)
        env_s["df"] = sample
        try:
            comp = R.Compiled(spec, sample, env_s)
        except Exception as why:
            NOT_COMPILED.append(f"{type(why).__name__}: {str(why)[:120]}")
            comp = None
        hit = _COMPILED[key] = comp
    return hit


def segment_utilities(spec, rows, env):
    """The faster twin of ``stop_frequency.segment_utilities``: the segment's utilities from the compiled rows."""
    comp = _compiled(spec, rows, env)
    if comp is None:
        return _m24.segment_utilities.plain(spec, rows, env)
    env = dict(env)
    env["df"] = rows
    return comp.utilities(rows, env, np.asarray(spec.to_numpy(), dtype=np.float64))
