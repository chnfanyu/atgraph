"""Choices among alternatives joined to each chooser, following ActivitySim 1.5.1 ``interaction_simulate``.

Sharrow off, no sampling of alternatives, no skims, no estimation and no tracing, as ARC runs it:

* ``drop_unused_columns`` (``activitysim.core.util``): the choosers keep only the columns whose names occur in the
  spec's expressions (identifiers by ActivitySim's regular expression), plus the names ActivitySim adds from the locals;
* the utilities ActivitySim computes on its long table (``interaction_dataset``: every alternative for every chooser;
  ``eval_interaction_utilities``), here on the chooser-by-alternative grid (``grid.utilities``, bit for bit the long
  table's), in blocks of ``grid.BLOCK_ELEMENTS`` cells, one row per chooser; ``utils_to_probs``; one uniform per
  chooser from the channel; the chosen alternative's index.

Definitions marked ``Adapted from ActivitySim`` are copied or adapted from its source; see ``THIRD_PARTY_NOTICES.md``.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from . import logit as _logit

_IDENTIFIER = r"[a-zA-Z_][a-zA-Z0-9_]*"
_NAMES = {}  # a spec's identifiers by its expressions: they depend on nothing else, and a step asks for them often


def _spec_names(spec):
    key = (tuple(spec.index), tuple(spec["Expression"]) if "Expression" in spec.columns else None)
    names = _NAMES.get(key)
    if names is None:
        found = spec.reset_index()["Expression"].apply(lambda x: re.findall(_IDENTIFIER, x)).sum()
        names = _NAMES[key] = frozenset(found)
    return names


# Adapted from ActivitySim 1.5.1: activitysim/core/util.py (BSD-3-Clause).
def drop_unused_columns(choosers, spec, locals_d, additional_columns=None):
    names = set(_spec_names(spec))
    names |= set(additional_columns or [])
    if locals_d:
        names.add(locals_d.get("orig_col_name", None))
        names.add(locals_d.get("dest_col_name", None))
        if locals_d.get("timeframe") == "trip":
            # ActivitySim: the skim wrappers' key columns (od, dp, dnt), PARKING, and trip_period
            orig_col_name = locals_d.get("ORIGIN", None)
            dest_col_name = locals_d.get("DESTINATION", None)
            stop_col_name = None
            parking_col_name = locals_d.get("PARKING", None)
            primary_origin_col_name = None
            if orig_col_name is None and "od_skims" in locals_d:
                orig_col_name = locals_d["od_skims"].orig_key
            if dest_col_name is None and "od_skims" in locals_d:
                dest_col_name = locals_d["od_skims"].dest_key
            if stop_col_name is None and "dp_skims" in locals_d:
                stop_col_name = locals_d["dp_skims"].dest_key
            if primary_origin_col_name is None and "dnt_skims" in locals_d:
                primary_origin_col_name = locals_d["dnt_skims"].dest_key
            names |= {
                orig_col_name,
                dest_col_name,
                parking_col_name,
                primary_origin_col_name,
                stop_col_name,
                "trip_period",
            }
        names.add("last_outbound_stop")
        names.add("last_inbound_stop")
    return choosers[[c for c in choosers.columns if c in names]]


def _grid_utilities(choosers, alternatives, spec, locals_d):
    """The long table's utilities on the grid, one row per chooser, in blocks of ``grid.BLOCK_ELEMENTS`` cells."""
    from . import grid as _grid

    if not choosers.index.is_unique:
        raise ValueError("interaction_simulate: choosers index is not unique")
    if not alternatives.index.is_unique:
        raise ValueError("interaction_simulate: alternatives index is not unique")
    columns = _grid.Columns(choosers, alternatives)
    n, m = len(choosers), len(alternatives)
    utilities = np.empty((n, m))
    step = max(1, _grid.BLOCK_ELEMENTS // max(m, 1))
    for a in range(0, n, step):
        b = min(a + step, n)
        utilities[a:b] = _grid.utilities(
            spec, columns.rows(a, b), None, locals_d, frame=choosers.iloc[a:b], alt_frame=alternatives
        )
    return utilities


def interaction_simulate(choosers, alternatives, spec, channel, locals_d=None):
    """ActivitySim's ``_interaction_simulate``; returns the choices (alternatives' index values, on the choosers' index)
    with the utilities, probabilities, uniforms and positions that gave them (one row per chooser)."""
    if len(spec.columns) > 1:
        raise ValueError("interaction_simulate: spec must have only one column")
    choosers = drop_unused_columns(choosers, spec, locals_d)
    utilities = _grid_utilities(choosers, alternatives, spec, locals_d)
    probabilities = _logit.utils_to_probs(utilities)
    bad = np.abs(probabilities.sum(axis=1) - 1) > 0.001
    if bad.any():
        raise ValueError(f"interaction_simulate: {int(bad.sum())} choosers have probabilities that do not sum to one")
    rands = channel.random_for_rows(choosers.index.to_numpy(), 1)[:, 0]
    positions = _logit.make_choices(probabilities, rands)
    choices = pd.Series(alternatives.index.take(positions), index=choosers.index)  # the long table's index
    return choices, utilities, probabilities, rands, positions
