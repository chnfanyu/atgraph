"""Trip destination's mode choice logsums (#26) with the trip mode choice spec compiled.

``trip_destination._logsums`` computes, for every row of a destination sample, the trip mode choice logsum from the
trip's origin to the sampled zone (od) and from the zone to the tour's primary destination (dp) -- the plain code on
the grid of each trip's sampled zones (``trip_mode_choice.leg_logsums_grid``).  Here the long table itself -- the
sample's rows with the trips' columns, a clash suffixed ``_r``, as ActivitySim merges them -- in chunks, each leg
with the compiled preprocessor (its columns assigned in place where the next leg may read them, as ActivitySim's
choosers carry them), the compiled utilities and the nested logit's root logsum.  The logsums are the plain code's
bit for bit.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .. import expressions as _expr
from ..steps import trip_destination as _m26
from ..tables import plain
from . import rows as R

ROWS_PER_CHUNK = 200_000  # rows of the long table evaluated at once


def _leg_wrappers(skim_dict, model, leg):
    s = _m26._logsum_skims(skim_dict, model.trip_origin, model.alt_dest, model.primary_dest)
    if leg == "od":
        return {"odt_skims": s["odt_skims"], "dot_skims": s["dot_skims"], "od_skims": s["od_skims"]}
    return {"odt_skims": s["dpt_skims"], "dot_skims": s["pdt_skims"], "od_skims": s["dp_skims"]}


def logsums(model, purpose, trips, sample, tours_m, tables, skim_dict):
    """``trip_destination._logsums``: the sample with its od_logsum and dp_logsum columns."""
    trips_merged = pd.merge(trips, tours_m, left_on="tour_id", right_index=True, how="left")
    if not trips_merged.index.equals(trips.index):
        raise ValueError("trips_merged lost or reordered trips")
    mm = model.mode
    coefficients, spec, nests = mm.segment(str(purpose))
    base_locals = dict(mm.constants)
    base_locals.update(coefficients)
    od_names = {"ORIGIN": model.trip_origin, "DESTINATION": model.alt_dest, "timeframe": "trip"}
    dp_names = {"ORIGIN": model.alt_dest, "DESTINATION": model.primary_dest}
    utilities_locals = _expr.local_utilities(mm.global_constants)
    sample = sample.copy()
    n = len(sample)
    od = np.empty(n)
    dp = np.empty(n)
    for a in range(0, n, ROWS_PER_CHUNK):
        b = min(a + ROWS_PER_CHUNK, n)
        ch = pd.merge(
            sample.iloc[a:b], trips_merged, left_index=True, right_index=True, how="left", suffixes=("", "_r")
        )
        locals_dict = dict(base_locals)
        for leg, names, out in (("od", od_names, od), ("dp", dp_names, dp)):
            wr = _leg_wrappers(skim_dict, model, leg)
            locals_dict.update(names)
            locals_dict.update(wr)  # ActivitySim updates the same dict: the od leg's timeframe stays
            factory = lambda leg=leg: _leg_wrappers(skim_dict, model, leg)
            keys = {getattr(w, k, None) for w in wr.values() for k in ("orig_key", "dest_key", "dim3_key")} - {None}
            gathered = {}
            comp, extra = None, None
            seg = ("logsum", leg, str(purpose))
            env = dict(utilities_locals)
            env.update(locals_dict)
            if mm.preprocessors:
                _expr.set_targets(ch, wr)
                pre_locals = dict(utilities_locals)
                pre_locals.update(locals_dict)
                pre_locals.update(wr)
                pre_locals["skim_dict"] = skim_dict
                if len(mm.preprocessors) == 1:
                    # the fused way (trip mode choice's twin does the same): the preprocessor's columns handed to the
                    # utilities, not
                    # assigned -- when none of its rows reads its own targets through df, the dp leg's run does not
                    # read the od leg's columns, so each leg's are its own
                    pre_spec, table_names = mm.preprocessors[0]
                    helpers = {t: plain(tables[t]) for t in table_names}
                    cp = R.compiled_preprocessor(mm, seg, pre_spec, ch, pre_locals, helpers, skim_dict, factory)
                    if cp is not None and not R.reads_own_targets(pre_spec) and not (set(cp.targets) & keys):
                        comp = R.compiled_spec_after(
                            mm, seg, spec, ch, env, pre_spec, pre_locals, helpers, skim_dict, factory
                        )
                        env_pre = dict(pre_locals)
                        env_pre.update(helpers)
                        env_pre["df"] = ch
                        R.prefetch(env_pre, list(dict.fromkeys(cp.skim_keys() + comp.skim_keys())), gathered)
                        values = cp.compute(ch, env_pre, gathered, as_dict=True)
                        if not comp.reads_df_in_fallback() and all(
                            np.asarray(v).dtype.kind in "biuf"
                            and not isinstance(getattr(v, "dtype", None), pd.CategoricalDtype)
                            for v in values.values()
                        ):
                            extra = values
                        else:
                            comp = None
                            results = pd.DataFrame.from_dict(values)
                            results.index = ch.index
                            _expr.assign_in_place(ch, results)
                            extra = False  # assigned
                if extra is None:
                    for pre_spec, table_names in mm.preprocessors:
                        helpers = {t: plain(tables[t]) for t in table_names}
                        cp = R.compiled_preprocessor(mm, seg, pre_spec, ch, pre_locals, helpers, skim_dict, factory)
                        if cp is None:
                            results = _expr.compute_columns(ch, pre_spec.copy(), helpers, pre_locals)
                            gathered.clear()
                        else:
                            env_pre = dict(pre_locals)
                            env_pre.update(helpers)
                            env_pre["df"] = ch
                            results = cp.compute(ch, env_pre, gathered)
                            if set(results.columns) & keys:
                                gathered.clear()  # a skim key's column changed: the values gathered before are stale
                        _expr.assign_in_place(ch, results)
                if extra is False:
                    extra = None
            _expr.set_targets(ch, wr)
            if comp is None:
                comp = R.compiled_spec(mm, seg, spec, ch, env, wr, skim_dict, factory)
            u = comp.utilities(ch, env, spec.to_numpy(), gathered, extra)
            _p, ls = R.nested_logit(u, mm.alternatives, nests)
            out[a:b] = ls
    sample["od_logsum"], sample["dp_logsum"] = od, dp
    return sample
