"""ActivitySim's derived tables (``activitysim.abm.tables``): the joins that models read.

Definitions marked ``Adapted from ActivitySim`` are copied or adapted from its source; see ``THIRD_PARTY_NOTICES.md``.
"""

from __future__ import annotations

import pandas as pd
from pandas.api.types import union_categoricals


def plain(df):
    """A shallow copy without ``attrs``.

    Tables read from parquet can carry large ``attrs`` (writer metadata), which pandas deep-copies into
    every derived Series and frame; ActivitySim's pipeline tables carry none.  Values are untouched.
    """
    out = df.copy(deep=False)
    out.attrs = {}
    return out


def plain_tables(tables):
    return {name: plain(t) for name, t in tables.items()}


# Adapted from ActivitySim 1.5.1: activitysim/abm/tables/util.py (BSD-3-Clause).
def simple_table_join(left, right, left_on):
    """``activitysim.abm.tables.util.simple_table_join``: duplicate right columns are dropped, not renamed."""
    intersection = set(left.columns).intersection(right.columns)
    intersection.discard(left_on)
    right = right.drop(intersection, axis=1)
    return pd.merge(left, right, left_on=left_on, right_index=True)


def households_merged(households, land_use, accessibility):
    """``activitysim.abm.tables.households.households_merged``: households with land use and accessibility."""
    hh = simple_table_join(households, land_use, left_on="home_zone_id")
    return simple_table_join(hh, accessibility, left_on="home_zone_id")


def persons_merged(persons, households, land_use, accessibility):
    """``activitysim.abm.tables.persons.persons_merged`` (no disaggregate accessibility)."""
    n = len(persons)
    hh = simple_table_join(households, land_use, left_on="home_zone_id")
    hh = simple_table_join(hh, accessibility, left_on="home_zone_id")
    merged = simple_table_join(persons, hh, left_on="household_id")
    if len(merged) != n:
        raise ValueError("number of persons changed in persons_merged")
    return merged


def tours_merged(tours, persons_merged_table):
    """``activitysim.abm.tables.tours.tours_merged``."""
    return simple_table_join(tours, persons_merged_table, left_on="person_id")


# Adapted from ActivitySim 1.5.1: activitysim/core/workflow/state.py (BSD-3-Clause).
def extend_table(table_df, df, axis=0):
    """``activitysim.core.workflow.State.extend_table`` on an existing table; neither input is changed.

    The rows (axis 0; the indexes must not overlap) or the new columns (axis 1; the same index) of ``df`` added
    to ``table_df``: categoricals in both are unioned, categories sorted; for rows, the columns ``df`` lacks get
    '' where ``table_df`` holds text, or a categorical with '' among its categories; ``pd.concat`` keeps
    ``table_df``'s columns first.
    """
    if axis not in (0, 1):
        raise ValueError(f"extend_table: axis {axis!r}")
    table_df = table_df.copy()
    df = df.copy()
    if axis == 0:
        if len(table_df.index.intersection(df.index)):
            raise ValueError("extend_table: the new rows' index overlaps the table's")
        missing = [c for c in table_df.columns if c not in df.columns and table_df[c].dtype == "O"]
    else:
        if not table_df.index.equals(df.index):
            raise ValueError("extend_table: the new columns' index differs from the table's")
        df = df[[c for c in df.columns if c not in table_df.columns]]
        missing = []
    for c in table_df.columns:
        if c in df.columns:
            if isinstance(table_df[c].dtype, pd.CategoricalDtype) and isinstance(df[c].dtype, pd.CategoricalDtype):
                uc = union_categoricals([table_df[c], df[c]], sort_categories=True)
                table_df[c] = pd.Categorical(table_df[c], categories=uc.categories)
                df[c] = pd.Categorical(df[c], categories=uc.categories)
        elif isinstance(table_df[c].dtype, pd.CategoricalDtype) and "" in table_df[c].cat.categories:
            missing.append(c)
    out = pd.concat([table_df, df], sort=False, axis=axis)
    if axis == 0:
        for c in missing:
            out[c] = out[c].fillna("")
    return out
