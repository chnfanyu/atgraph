"""#34 write_trip_matrices, following ActivitySim 1.5.1 ``activitysim.abm.models.trip_matrices`` (one-zone system).

Scope: one-zone systems (tap matrices are skipped there, as ActivitySim's); ``SAVE_TRIPS_TABLE`` false (refused if
true); no ``output_file_prefix``.

On a copy of the trips table (ActivitySim's ``copy_tables=["trips"]``):

1. ``annotate_trips``: ``trip_period`` from ``depart`` (ActivitySim's ``skim_time_period_label``, string labels), the
   ``od_skims`` and ``odt_skims`` wrappers targeted at the trips, the model's ``CONSTANTS`` as locals, each
   preprocessor's columns (its ``DF`` alias, its ``TABLES``, ``skim_dict``) assigned in place; the legacy skim
   dictionary has no ``map_time_periods_from_series``, so ``trip_period`` stays a label, as ActivitySim's; the
   households' expansion weight column mapped onto the trips when they lack it;
2. with ``parking_location`` among the run's models: ``true_origin`` / ``true_destination`` kept, the origin parking
   zone (the previous trip's parking zone where the previous row is of the same tour and the trip's mode is an auto
   mode, else -1), destinations replaced by the trip's parking zone where it is positive, origins by the origin
   parking zone where it is positive;
3. ``groupby(["origin", "destination"], sort=False).sum(numeric_only=True)``, the expansion weight its group mean;
4. for each matrix file (opened with ``"w"``, overwriting) and table: the data field divided by the weight, written
   into a zones x zones float64 array at the groups' land-use positions; the zone mapping (land use's
   ``_original_zone_id`` if it has one, else its index) added to each file; OMX through ``openmatrix``.

ActivitySim behaviour kept as it is: a table whose data field is missing logs an error and ends the step's writing there
(that file has no mapping; ActivitySim leaves it open until exit, here it is closed, same content); the parking warning
when no trip has an auto mode is logged and changes nothing.  The run's tables are not changed.

ActivitySim's division of a data field by the weight is in place, so a field named twice is divided twice: the values of
every table are taken in ActivitySim's order first (``_plan``), then the files are written, at once with ``workers`` > 1
(processes forked from this one; each file's own writes in ActivitySim's order).

Definitions marked ``Adapted from ActivitySim`` are copied or adapted from its source; see ``THIRD_PARTY_NOTICES.md``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .. import expressions as _expr
from ..los import TimePeriods
from ..skims import set_skim_wrapper_targets
from ..tables import plain

STEP = "write_trip_matrices"


class Model:
    def __init__(self, configs, settings_file="write_trip_matrices.yaml"):
        s = configs.settings(settings_file)
        if s.get("SAVE_TRIPS_TABLE"):
            raise NotImplementedError("write_trip_matrices: SAVE_TRIPS_TABLE is not supported yet")
        self.settings = s
        pre = s.get("preprocessor") or []
        pre = pre if isinstance(pre, list) else [pre]
        self.preprocessors = [
            (configs.assignment_spec(p["SPEC"]), list(p.get("TABLES") or []), p.get("DF", "df")) for p in pre
        ]
        self.constants = dict(s.get("CONSTANTS") or {})
        self.hh_weight_col = s.get("HH_EXPANSION_WEIGHT_COL", "sample_rate")
        self.matrices = list(s.get("MATRICES") or [])
        self.periods = TimePeriods.from_configs(configs)
        los = configs.settings("network_los.yaml")
        if los.get("zone_system", 1) != 1:
            raise NotImplementedError("write_trip_matrices: only one-zone systems are supported yet")
        self.global_constants = configs.global_constants()
        self.run_settings = configs.settings("settings.yaml")
        self.models = list(self.run_settings.get("models") or [])
        self.parking = None
        if "parking_location" in self.models:
            ps = configs.settings("parking_location_choice.yaml")
            self.parking = (ps.get("ALT_DEST_COL_NAME", "parking_zone"), list(ps["AUTO_MODES"]))


def annotate_trips(model, tables, skim_dict):
    trips_df = plain(tables["trips"]).copy()
    if "trip_period" not in trips_df:
        trips_df["trip_period"] = model.periods.label(trips_df.depart, as_cat=False)
    skims = {
        "od_skims": skim_dict.wrap("origin", "destination"),
        "odt_skims": skim_dict.wrap_3d("origin", "destination", "trip_period"),
    }
    locals_d = dict(_expr.local_utilities(model.global_constants, model.run_settings))
    locals_d.update(model.constants)
    set_skim_wrapper_targets(trips_df, skims)
    locals_d.update(skims)
    locals_d["skim_dict"] = skim_dict
    for spec, table_names, df_alias in model.preprocessors:
        helpers = {t: plain(tables[t]) for t in table_names}
        results = _expr.compute_columns(trips_df, spec.copy(), helpers, locals_d, df_alias=df_alias)
        _expr.assign_in_place(trips_df, results)
    col = model.hh_weight_col
    if col and col not in trips_df:
        trips_df[col] = trips_df.household_id.map(tables["households"][col])
    return trips_df


# Adapted from ActivitySim 1.5.1: activitysim/abm/models/trip_matrices.py (BSD-3-Clause).
def project_parking(trips_df, parking_col, auto_modes):
    trips_df["true_origin"] = trips_df["origin"]
    trips_df["true_destination"] = trips_df["destination"]
    trips_df["origin_parking_zone"] = np.where(
        (trips_df["tour_id"] == trips_df["tour_id"].shift(1)) & trips_df["trip_mode"].isin(auto_modes),
        trips_df[parking_col].shift(1),
        -1,
    )
    trips_df.loc[trips_df[parking_col] > 0, "destination"] = trips_df[parking_col]
    trips_df.loc[trips_df["origin_parking_zone"] > 0, "origin"] = trips_df["origin_parking_zone"]
    return trips_df


# Adapted from ActivitySim 1.5.1: activitysim/abm/models/trip_matrices.py (BSD-3-Clause).
def aggregate(trips_df, hh_weight_col):
    aggregate_trips = trips_df.groupby(["origin", "destination"], sort=False).sum(numeric_only=True)
    aggregate_weight = (
        trips_df[["origin", "destination", hh_weight_col]].groupby(["origin", "destination"], sort=False).mean()
    )
    aggregate_trips[hh_weight_col] = aggregate_weight[hh_weight_col]
    return aggregate_trips


def _plan(model, aggregate_trips, zone_index, out, log, is_tap=False):
    """ActivitySim's loop over the matrix files and their tables without the writes: [(path, [(name, values)], mapping
    or None)], each table's values as ActivitySim's in-place division leaves them at its turn; a missing data field ends
    the list there (its file without mapping)."""
    plans = []
    if not model.matrices:
        log.append("error: Missing MATRICES setting in write_trip_matrices.yaml")
    for matrix in model.matrices:
        if bool(matrix.get("is_tap", False)) != is_tap:
            continue
        tables, stopped = [], False
        for table in matrix.get("tables") or []:
            name, col = table["name"], table["data_field"]
            if col not in aggregate_trips:
                log.append(f"error: missing {col} column in aggregate_trips DataFrame")
                stopped = True
                break
            if model.hh_weight_col:
                aggregate_trips[col] = aggregate_trips[col] / aggregate_trips[model.hh_weight_col]
            tables.append((name, aggregate_trips[col].to_numpy(copy=True)))
        plans.append(
            (out / str(matrix["file_name"]), tables, None if stopped else (zone_index.name, zone_index.to_numpy()))
        )
        if stopped:
            break
    return plans


_JOB = {}


def _write_file(i):
    """One matrix file of ``_JOB`` (inherited by a forked process): zones x zones float64 arrays, as ActivitySim."""
    import openmatrix as omx

    path, tables, mapping = _JOB["plans"][i]
    orig_index, dest_index, zones = _JOB["orig"], _JOB["dest"], _JOB["zones"]
    f = omx.open_file(str(path), "w")
    try:
        for name, values in tables:
            data = np.zeros((zones, zones))
            data[orig_index, dest_index] = values
            f[name] = data
        if mapping is not None:
            f.create_mapping(*mapping)
    finally:
        f.close()
    return str(path)


def write_matrices(model, aggregate_trips, zone_index, orig_index, dest_index, out_dir, log, is_tap=False, workers=1):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    plans = _plan(model, aggregate_trips, zone_index, out, log, is_tap)
    _JOB.update(plans=plans, orig=orig_index, dest=dest_index, zones=len(zone_index))
    try:
        if workers > 1 and len(plans) > 1:
            import multiprocessing as mp
            from concurrent.futures import ProcessPoolExecutor

            with ProcessPoolExecutor(min(workers, len(plans)), mp_context=mp.get_context("fork")) as ex:
                list(ex.map(_write_file, range(len(plans))))
        else:
            for i in range(len(plans)):
                _write_file(i)
    finally:
        _JOB.clear()
    return [path for path, _, _ in plans]


def run(model, tables, skim_dict, out_dir, log=None, workers=1):
    """The step on the run's tables (unchanged); returns the OMX files written and the aggregate table.  ``log``
    collects ActivitySim's warnings and errors (a list); ``workers``: the files written at once."""
    log = [] if log is None else log
    trips = tables.get("trips")
    if trips is None:
        log.append("warning: write_trip_matrices returning empty-handed because there is no trips table")
        return [], None
    trips_df = annotate_trips(model, tables, skim_dict)
    if model.parking is not None:
        parking_col, auto_modes = model.parking
        if not trips_df["trip_mode"].isin(auto_modes).any():
            log.append(
                f"warning: Parking location choice model is enabled, but none of {auto_modes} auto modes "
                "found in trips table."
            )
        if parking_col in trips_df:
            trips_df = project_parking(trips_df, parking_col, auto_modes)
    agg = aggregate(trips_df, model.hh_weight_col)
    land_use = tables["land_use"]
    orig_vals = agg.index.get_level_values("origin")
    dest_vals = agg.index.get_level_values("destination")
    zone_index = land_use.index
    if not (orig_vals.isin(zone_index).all() and dest_vals.isin(zone_index).all()):
        raise ValueError("write_trip_matrices: a trip zone is not in land use")
    _, orig_index = zone_index.reindex(orig_vals)
    _, dest_index = zone_index.reindex(dest_vals)
    try:
        zone_labels = land_use[f"_original_{land_use.index.name}"]
    except KeyError:
        zone_labels = land_use.index
    files = write_matrices(model, agg.copy(), zone_labels, orig_index, dest_index, out_dir, log, workers=workers)
    return files, agg
