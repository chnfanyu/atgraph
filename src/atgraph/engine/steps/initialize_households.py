"""Step 2, ``initialize_households``, as ActivitySim 1.5.1 computes it (``abm.models.initialize``,
``abm.tables.households``, ``abm.tables.persons``, ``abm.tables.shadow_pricing.add_size_tables``,
``abm.tables.time_windows``).

Scope: every household of the input table, or the households that ``hh_ids`` names; random household sampling and a
precomputed disaggregate accessibility table are not offered; the downcasting settings must be off (each refused, not
ignored).

1. ``households``: the input table read whole; with override household ids (a shard's roster) the rows whose id
   is among them, in the file's order (``df_full[df_full.index.isin(ids)]``); a trace household alone when the
   sample size is 1; random household sampling (an external RNG) is not offered.  ``sample_rate``, unless the input
   has it: 1 when the run's sample size is 0, else ``round(size / households in the file, 3)``.  The run's sample
   size is the caller's: a shard is a slice of a full run and passes its roster's ``sample_size`` (0), the
   value ActivitySim's ``households_sample_size`` has in a full run.
2. ``persons``: the input table, restricted to the households' rows when they were sliced (file order); ActivitySim's
   checks (unique ids, every person's household present, every household with a person).
3. ``annotate_tables`` of ``initialize_households.yaml`` in order (persons, households, persons again), each with
   its helper tables as they stand (``initialize_landuse.annotate_tables``).
4. Destination size tables (``add_size_tables``): for each shadow-pricing model, the land use size terms of its
   selector (``tour_destination_size_terms``), scaled to the chooser counts only when shadow pricing is on, the run
   is a full run and ``SCALE_SIZE_TABLE`` is set (ARC sets none of the latter: the tables are the raw size terms).
   ActivitySim's ``disaggregate_suffixes`` is constant in 1.5.1 (no suffix); a precomputed disaggregate accessibility
   table is not offered.  A size term is ActivitySim's ``land_use[columns].dot(coefficients)``, a BLAS product whose
   last bits depend on OpenBLAS's kernel and threads: with ``OPENBLAS_CORETYPE=Zen`` and one thread (the settings of
   ``atgraph._env``) they are the reference run's; under another kernel 2-4 ulp can differ.
5. ``person_windows``: ``create_timetable_windows(persons, tdd_alts)`` (int8 zeros).

The RNG channels ActivitySim adds here (households, persons) start at offset 0 and draw nothing in this step; the
engine's channels are stateless.  Downcasting settings must be off.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .. import config as _config
from .. import inputs as _inputs
from .. import timetable as _tt
from . import initialize_landuse as _m1
from . import tour_destination as _td

STEP = "initialize_households"


class Model:
    """The configuration of step 2, read once."""

    def __init__(self, configs, data_dir):
        self.configs = configs
        self.data_dir = Path(data_dir)
        self.settings = configs.settings("settings.yaml")
        _m1.check_settings(self.settings)
        if _inputs.table_info(self.settings, "proto_disaggregate_accessibility", required=False) is not None:
            raise NotImplementedError("precomputed disaggregate accessibility is not offered yet")
        self.annotate = _m1.annotate_items(configs, "initialize_households.yaml")
        self.global_constants = configs.global_constants()
        self.use_shadow_pricing = bool(self.settings.get("use_shadow_pricing", False))
        self.trace_hh_id = self.settings.get("trace_hh_id")
        shadow = configs.settings("shadow_pricing.yaml")
        self.scale_size_table = bool(shadow.get("SCALE_SIZE_TABLE", False))
        self.size_models = []
        for selector, model_name in (shadow.get("shadow_pricing_models") or {}).items():
            ms = configs.settings(model_name if model_name.endswith(".yaml") else f"{model_name}.yaml")
            if ms.get("MODEL_SELECTOR") != selector:
                raise _config.ConfigError(f"{model_name}: MODEL_SELECTOR {ms.get('MODEL_SELECTOR')} is not {selector}")
            self.size_models.append(
                dict(
                    selector=selector,
                    segment_ids=dict(ms["SEGMENT_IDS"]),
                    chooser_table=ms["CHOOSER_TABLE_NAME"],
                    segment_column=ms["CHOOSER_SEGMENT_COLUMN_NAME"],
                    filter_column=ms.get("CHOOSER_FILTER_COLUMN_NAME"),
                )
            )
        self.has_shadow_pricing_models = shadow.get("shadow_pricing_models") is not None
        self.size_terms = _td.size_terms_table(configs) if self.size_models else None
        self.tdd_alts = _tt.tdd_alts(configs)


@dataclass
class Result:
    households: pd.DataFrame
    persons: pd.DataFrame
    person_windows: pd.DataFrame
    size_tables: dict  # "<selector>_destination_size" -> table
    info: dict = field(default_factory=dict)
    timing: dict = field(default_factory=dict)


def households_table(model, household_ids, sample_size):
    """``abm.tables.households.households``: (table, sliced)."""
    df_full = _inputs.read_input_table(model.settings, model.data_dir, "households", shared=True)  # not changed
    total = df_full.shape[0]
    if household_ids is not None:
        ids = np.unique(np.asarray(household_ids).astype(int))
        df = df_full[df_full.index.isin(ids)].copy()
        sliced = True
        if df.shape[0] == 0:
            raise _inputs.InputError("No override households found in store")
    elif model.trace_hh_id and sample_size == 1:
        df = df_full[df_full.index.isin([model.trace_hh_id])].copy()  # tracing.slice_ids
        sliced = True
    elif sample_size is not None and total > sample_size > 0:
        raise NotImplementedError("random household sampling is not offered yet")
    else:
        df, sliced = df_full.copy(), False
    if "sample_rate" not in df.columns:
        if sample_size is None:
            raise _config.ConfigError("the run's households_sample_size is not set")
        with pd.option_context("mode.chained_assignment", None):  # ActivitySim: abm.misc sets it globally
            df["sample_rate"] = 1 if sample_size == 0 else round(sample_size / total, 3)
    return df, sliced, total


def persons_table(model, households, sliced):
    """``abm.tables.persons.persons`` with its checks."""
    df = _inputs.read_input_table(model.settings, model.data_dir, "persons", shared=True)  # not changed
    df = df[df.household_id.isin(households.index)].copy() if sliced else df.copy()
    if households.index.duplicated().any() or df.index.duplicated().any():
        raise _inputs.InputError("duplicate household or person ids")
    if (~df.household_id.isin(households.index)).any():
        raise _inputs.InputError("persons with bad household_id")
    if df.groupby("household_id").size().reindex(households.index).isnull().any():
        raise _inputs.InputError("households with no persons")
    return df


def size_tables(model, tables, sample_size):
    """``abm.tables.shadow_pricing.add_size_tables`` (no disaggregate suffix): the destination size tables."""
    out = {}
    if not model.has_shadow_pricing_models:
        return out
    full_model_run = sample_size == 0
    for m in model.size_models:
        choosers = tables[m["chooser_table"]]
        if m["filter_column"]:
            choosers = choosers[choosers[m["filter_column"]] != 0]
        raw_size = _td.tour_destination_size_terms(tables["land_use"], model.size_terms, m["selector"])
        if set(raw_size.columns) != set(m["segment_ids"].keys()):
            raise _config.ConfigError(f"size terms of {m['selector']} do not match its SEGMENT_IDS")
        if (model.use_shadow_pricing and full_model_run) and model.scale_size_table:
            factors = {}
            for c in raw_size:
                desired = raw_size[c].astype(np.float64).sum()
                count = (choosers[m["segment_column"]] == m["segment_ids"][c]).sum()
                factors[c] = count / np.maximum(desired, 1)
                if factors[c] <= 0:
                    factors[c] = 1
            scaled = raw_size * factors
        else:
            scaled = raw_size
        if not scaled.index.is_monotonic_increasing:
            raise ValueError(f"size table {m['selector']}_destination_size not is_monotonic_increasing")
        out[f"{m['selector']}_destination_size"] = scaled
    return out


def run(model, tables, household_ids=None, sample_size=None):
    """Step 2 on the land use and accessibility tables of step 1.  ``household_ids``: the run's override ids (a
    shard's roster); ``sample_size``: the run's households_sample_size (the settings' value when None)."""
    if sample_size is None:
        sample_size = model.settings.get("households_sample_size")
    t0 = time.perf_counter()
    households, sliced, total = households_table(model, household_ids, sample_size)
    persons = persons_table(model, households, sliced)
    t1 = time.perf_counter()
    current = {
        "land_use": tables["land_use"],
        "accessibility": tables["accessibility"],
        "households": households,
        "persons": persons,
    }
    _m1.annotate_tables(model.annotate, current, model.global_constants, model.settings)
    t2 = time.perf_counter()
    sizes = size_tables(model, current, sample_size)
    windows = _tt.create_timetable_windows(current["persons"], model.tdd_alts)
    info = dict(
        households=int(len(current["households"])),
        persons=int(len(current["persons"])),
        households_in_file=int(total),
        sliced=bool(sliced),
        sample_size=sample_size,
    )
    return Result(
        current["households"],
        current["persons"],
        windows,
        sizes,
        info,
        dict(read=t1 - t0, annotate=t2 - t1, tables=time.perf_counter() - t2),
    )
