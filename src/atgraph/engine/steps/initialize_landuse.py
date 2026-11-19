"""Step 1, ``initialize_landuse``, as ActivitySim 1.5.1 computes it (``abm.models.initialize``,
``abm.tables.landuse``, ``abm.tables.accessibility``).

Scope: input tables in CSV files; a precomputed accessibility table among the inputs is not offered; the downcasting
settings must be off (each refused, not ignored).

1. ``land_use``: the input table (``atgraph.engine.inputs.read_input_table``), sorted by its index if it is not
   increasing; with ``sharrow`` set, the index must be 0..n-1 (ActivitySim's assertions).
2. ``annotate_tables`` of ``initialize_landuse.yaml``, in order: an entry's ``column_map`` renames columns
   (ActivitySim's deprecated setting), its ``annotate`` assignment spec is evaluated (``expressions.assign_columns``:
   the local utilities with the global constants and ``setting()``, the helper ``TABLES`` as they stand, the table under
   its ``DF`` alias and as ``df``) and its results assigned in place.  An entry's ``rename_columns`` is not a setting
   of ActivitySim's ``AnnotateTableSettings`` (pydantic ignores it): ARC's ``county: county_id`` is not applied, by
   ActivitySim or here.
3. ``accessibility``: not in ``input_table_list``, so the skeleton, an empty table on the land use index (a listed
   precomputed accessibility table is not offered yet).

No random numbers are drawn.  Downcasting settings must be off.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from .. import config as _config
from .. import expressions as _expr
from .. import inputs as _inputs

STEP = "initialize_landuse"
_ANNOTATE_KEYS = {"tablename", "annotate", "column_map", "rename_columns"}


def annotate_items(configs, settings_file):
    """The ``annotate_tables`` entries of a settings file: (table, column_map, spec, helper tables, DF alias)."""
    items = []
    for entry in configs.settings(settings_file).get("annotate_tables") or []:
        unknown = set(entry) - _ANNOTATE_KEYS
        if unknown:
            raise _config.ConfigError(f"{settings_file}: annotate_tables entry keys {sorted(unknown)}")
        a = entry.get("annotate")
        spec = None
        if a:
            extra = sorted(set(a) - {"SPEC", "DF", "TABLES"})
            if extra:
                raise _config.ConfigError(f"{settings_file}: annotate settings {extra}")
            spec = (configs.assignment_spec(a["SPEC"]), list(a.get("TABLES") or []), a.get("DF", "df"))
        items.append((entry["tablename"], dict(entry.get("column_map") or {}), spec))
    return items


def annotate_tables(items, tables, global_constants, settings):
    """``abm.models.initialize.annotate_tables`` on a dict of the pipeline's current tables (changed in place);
    ``setting()`` reads the merged settings (ARC's ``annotate_households`` reads four value-of-time settings into
    temporary scalars it does not use further)."""
    for name, column_map, spec in items:
        df = tables[name]
        if column_map:
            df.rename(columns=column_map, inplace=True)
        if spec is not None:
            assignment, helper_names, alias = spec
            helpers = {t: tables[t] for t in helper_names}
            env = _expr.local_utilities(global_constants, settings)
            with _expr.numexpr_threshold(_expr.NUMPY):  # numpy whatever the table's size
                results = _expr.compute_columns(df, assignment.copy(), helpers, env, df_alias=alias)
            _expr.assign_in_place(df, results)
        tables[name] = df
    return tables


def check_settings(settings):
    """Downcasting is not offered: the settings must leave it off."""
    for key in ("downcast_int", "downcast_float"):
        if settings.get(key):
            raise NotImplementedError(f"settings {key}: downcasting is not offered")


class Model:
    """The configuration of step 1, read once."""

    def __init__(self, configs, data_dir):
        self.configs = configs
        self.data_dir = Path(data_dir)
        self.settings = configs.settings("settings.yaml")
        check_settings(self.settings)
        self.annotate = annotate_items(configs, "initialize_landuse.yaml")
        self.global_constants = configs.global_constants()
        if _inputs.table_info(self.settings, "accessibility", required=False) is not None:
            raise NotImplementedError("a precomputed accessibility input table is not offered yet")


@dataclass
class Result:
    land_use: pd.DataFrame
    accessibility: pd.DataFrame
    timing: dict = field(default_factory=dict)


def land_use_table(model):
    """``abm.tables.landuse.land_use``."""
    df = _inputs.read_input_table(model.settings, model.data_dir, "land_use")
    if not df.index.is_monotonic_increasing:
        df = df.sort_index()
    if model.settings.get("sharrow", False):
        if not (
            df.index.is_monotonic_increasing
            and df.index[0] == 0
            and df.index[-1] == len(df.index) - 1
            and df.index.dtype.kind == "i"
        ):
            raise _inputs.InputError("a zero-based land_use index is required for sharrow")
    return df


def run(model):
    """Step 1: the annotated land use table and the empty accessibility table."""
    t0 = time.perf_counter()
    tables = {"land_use": land_use_table(model)}
    t1 = time.perf_counter()
    annotate_tables(model.annotate, tables, model.global_constants, model.settings)
    land_use = tables["land_use"]
    accessibility = pd.DataFrame(index=land_use.index)
    return Result(land_use, accessibility, dict(read=t1 - t0, annotate=time.perf_counter() - t1))
