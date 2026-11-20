"""Input tables, read the way ActivitySim 1.5.1 reads them (``activitysim.core.input``).

``read_input_table(settings, data_dir, tablename, tables)`` follows ``read_input_table`` and
``read_from_table_info``: the table's entry in ``settings.yaml``'s ``input_table_list`` (the last entry of that
name); the file found in the data directory (or the same name with ``.csv.gz`` or ``.parquet``); a CSV read whole
with ``pd.read_csv(path, comment="#", dtype=dtypes)``, cp1252 after a UTF-8 decode error, the declared dtypes cast
again; ``drop_columns``; ``rename_columns``; ``recode_columns`` only when ``recode_pipeline_columns`` is set (its
default is False, and ARC does not set it): zero-based recoding, or a lookup in an earlier table; the index column
(no duplicates; a canonical index must hold integers and is cast to int64); ``keep_columns``; no duplicate column
names.  HDF5 and parquet inputs are not offered (ARC's inputs are CSV): a run that names one fails here.

The region's files are large and a process may read them for several shards, so the parsed CSV is kept per
process (``_RAW``: path, size, modification time, dtypes) and each call cleans a copy of it.  The values are those of
a fresh read: nothing after ``pd.read_csv`` depends on the cache.  A caller that only takes rows of a table asks for
it ``shared``: the cleaned table itself, kept per process (``_CLEAN``; the raw parse is then let go), which it must
not change -- a shard takes its households' rows from it instead of cleaning a copy of the whole region's table.

Definitions marked ``Adapted from ActivitySim`` are copied or adapted from its source; see ``THIRD_PARTY_NOTICES.md``.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

# activitysim.abm.models.util.canonical_ids.CANONICAL_TABLE_INDEX_NAMES
# Adapted from ActivitySim 1.5.1: activitysim/abm/models/util/canonical_ids.py (BSD-3-Clause).
CANONICAL_TABLE_INDEX_NAMES = {
    "households": "household_id",
    "persons": "person_id",
    "tours": "tour_id",
    "joint_tour_participants": "participant_id",
    "trips": "trip_id",
    "land_use": "zone_id",
}

_RAW = {}
_RAW_FILES = 3  # land use, households, persons
_CLEAN = {}


class InputError(Exception):
    """An input table the engine cannot read as ActivitySim would."""


def table_info(settings, tablename, required=True):
    """The ``input_table_list`` entry of ``tablename`` (ActivitySim keeps the last one of that name), or None."""
    table_list = settings.get("input_table_list")
    if table_list is None:
        if required:
            raise InputError("no input_table_list found in settings")
        return None
    info = None
    for item in table_list:
        if item.get("tablename") == tablename:
            info = dict(item)
    if info is None and required:
        raise InputError(f"could not find info for tablename {tablename} in settings file")
    return info


def data_file_path(data_dir, file_name):
    """``FileSystem.get_data_file_path`` with ``alternative_suffixes=(".csv.gz", ".parquet")``."""
    path = Path(data_dir) / file_name
    if path.exists():
        return path
    for suffix in (".csv.gz", ".parquet"):
        alt = Path(data_dir) / Path(file_name).with_suffix(suffix)
        if alt.exists():
            return alt
    raise InputError(f"input file not found: {path}")


def _raw_key(path, dtypes):
    st = os.stat(path)
    return str(Path(path).resolve()), st.st_size, st.st_mtime_ns, tuple(sorted((dtypes or {}).items()))


def _read_csv(path, dtypes):
    """``_read_csv_with_fallback_encoding``, kept per process; returns a copy the caller may change."""
    key = _raw_key(path, dtypes)
    hit = _RAW.get(key)
    if hit is None:
        try:
            hit = pd.read_csv(path, comment="#", dtype=dtypes or None)
        except UnicodeDecodeError:
            hit = pd.read_csv(path, comment="#", encoding="cp1252", dtype=dtypes or None)
        if dtypes:
            for c, dtype in dtypes.items():
                hit[c] = hit[c].astype(dtype)
        while len(_RAW) >= _RAW_FILES:  # a few files at a time: the region's tables are large
            _RAW.pop(next(iter(_RAW)))
        _RAW[key] = hit
    return hit.copy()


# Adapted from ActivitySim 1.5.1: activitysim/core/input.py (BSD-3-Clause).
def read_input_table(settings, data_dir, tablename, tables=None, required=True, shared=False):
    """A cleaned input table (see the module docstring), or None for an optional table that is not listed.
    ``shared``: the cleaned table kept per process for the same file, dtypes and table entry (not when columns are
    recoded from earlier tables), which the caller must not change."""
    info = table_info(settings, tablename, required=required)
    if info is None:
        return None
    tables = tables or {}
    file_name = info.get("filename") or settings.get("input_store")
    if file_name is None:
        raise InputError(f"no input file provided for {tablename}")
    if settings.get("create_input_store"):
        raise InputError("the input store functionality has been disabled")
    path = data_file_path(data_dir, file_name)
    if not (str(path).endswith(".csv") or str(path).endswith(".csv.gz")):
        raise NotImplementedError(f"{tablename}: only CSV inputs are offered, not {path.name}")
    keep_columns = list(info["keep_columns"]) if info.get("keep_columns") else None
    drop_columns = info.get("drop_columns")
    rename_columns = info.get("rename_columns")
    recode_columns = info.get("recode_columns")
    canonical = CANONICAL_TABLE_INDEX_NAMES.get(tablename)
    index_col = info.get("index_col", "NOTSET")
    if index_col != "NOTSET":
        if canonical and index_col and index_col != canonical:
            raise InputError(f"{tablename} index_col {index_col} should be {canonical}")
    else:
        index_col = canonical

    dtypes = info.get("dtypes") or {}
    key = None
    if shared and not (recode_columns and settings.get("recode_pipeline_columns", False)):
        key = (_raw_key(path, dtypes), tablename, json.dumps(info, sort_keys=True, default=str))
        hit = _CLEAN.get(key)
        if hit is not None:
            return hit
    df = _read_csv(path, dtypes)
    if drop_columns:
        df.drop(columns=drop_columns, inplace=True, errors="ignore")
    if rename_columns:
        df.rename(columns=rename_columns, inplace=True)
    if recode_columns and settings.get("recode_pipeline_columns", False):
        for colname, instruction in recode_columns.items():
            if instruction == "zero-based":
                if f"_original_{colname}" in df:
                    if (df[colname] != pd.RangeIndex(len(df))).any():
                        raise ValueError("column already recoded as non-zero-based")
                else:
                    remapper = {j: i for i, j in enumerate(sorted(set(df[colname])))}
                    df[f"_original_{colname}"] = df[colname]
                    df[colname] = df[colname].apply(remapper.get)
                    if keep_columns and f"_original_{colname}" not in keep_columns:
                        keep_columns.append(f"_original_{colname}")
            else:
                source_table, lookup_col = instruction.split(".")
                parent = tables[source_table]
                try:
                    map_col = parent[f"_original_{lookup_col}"]
                except KeyError:
                    map_col = parent[lookup_col]
                remapper = dict(zip(map_col, parent.index))
                df[colname] = df[colname].apply(remapper.get)
    if index_col is not None:
        if index_col not in df.columns:
            raise InputError(f"index_col '{index_col}' not in {tablename} table!")
        if df.duplicated(index_col).any():
            raise InputError(f"duplicate {index_col} in {tablename}")
        if canonical:
            if not (df[index_col] == df[index_col].astype(int)).all():
                raise InputError(f"Index col '{index_col}' has non-integer values")
            df[index_col] = df[index_col].astype(np.int64)
        df.set_index(index_col, inplace=True)
    if keep_columns:
        missing = set(keep_columns).difference(df.columns)
        if missing:
            raise InputError(f"Required columns missing from {tablename} table: {sorted(missing)}")
        df = df[keep_columns]
    if df.columns.duplicated().any():
        raise InputError(f"duplicate columns names in {tablename}")
    if key is not None:
        _RAW.pop(key[0], None)  # its cleaned table is what the next calls take
        while len(_CLEAN) >= _RAW_FILES:
            _CLEAN.pop(next(iter(_CLEAN)))
        _CLEAN[key] = df
    return df
