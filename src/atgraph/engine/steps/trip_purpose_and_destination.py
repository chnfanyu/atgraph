"""#27 trip_purpose_and_destination, following ActivitySim 1.5.1 ``trip_purpose_and_destination``: the trips
whose destination #26 failed are chosen again, purpose and destination, with their leg mates.

Scope: no destination sample tables (ARC does not want them), no estimation, no testing switch.

ActivitySim's steps:
1. No trips, or a destination column without ``failed``: nothing changes.  ``failed`` without a failed trip: the
   column is dropped.
2. Otherwise every trip of a leg with a failed trip is flagged failed (``flag_failed_trip_leg_mates``, on the trips
   table itself); the flagged trips are retried, with the tours they belong to.
3. Up to MAX_ITERATIONS rounds, all on the trips channel of this step: the result columns (purpose, destination,
   origin, failed) dropped; #25's ``run_trip_purpose`` on the round's trips; #26's ``run_trip_destination`` (which
   first sets destination, origin and failed from the half-tour, as ActivitySim does in this step only); a round without
   failures ends the loop, the last round keeps its failures; otherwise the failed trips' leg mates are flagged, the
   others are done and the failed ones go to the next round.
4. The rounds' result columns assigned to the trips (no downcasting); ``cleanup_failed_trips``: a still failed trip
   dropped, its leg mates renumbered (trip_num, trip_count) and every trip's origin re-chained from the previous
   trip's destination (the tour's first outbound trip keeps its own); ``failed`` dropped.

``CLEANUP`` in ARC's settings is read by nothing in 1.5.1 (the cleanup always runs); the step accepts it.

Definitions marked ``Adapted from ActivitySim`` are copied or adapted from its source; see ``THIRD_PARTY_NOTICES.md``.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .. import config as _config
from .. import expressions as _expr
from ..random import Channel
from ..tables import persons_merged, plain_tables, tours_merged
from . import trip_destination as _td
from . import trip_purpose as _tp

STEP = "trip_purpose_and_destination"
TRIP_RESULT_COLUMNS = ["purpose", "destination", "origin", "failed"]


class Model:
    """The configuration of #27 (and the #25, #26 models it runs), read once."""

    def __init__(self, configs):
        s = dict(configs.settings("trip_purpose_and_destination.yaml"))
        unknown = set(s) - {"MAX_ITERATIONS", "CLEANUP"}
        if unknown:
            raise _config.ConfigError(f"trip_purpose_and_destination.yaml: unknown settings {sorted(unknown)}")
        self.max_iterations = int(s.get("MAX_ITERATIONS", 5))
        if self.max_iterations <= 0:
            raise _config.ConfigError("trip_purpose_and_destination: MAX_ITERATIONS must be positive")
        self.purpose = _tp.Model(configs)
        self.destination = _td.Model(configs)
        self.tables = tuple(
            dict.fromkeys(
                ("trips", "tours", "persons", "households", "land_use", "accessibility")
                + self.purpose.tables
                + tuple(_td.TABLES)
            )
        )


@dataclass
class Round:
    """One retry round: what the referees compare."""

    number: int
    trips: pd.Index  # the round's trips (sorted, as run_trip_destination leaves them)
    purpose: pd.Series  # the round's purposes (last trips, then the drawn ones)
    anchors: pd.Index  # the round's last trips (not drawn)
    purpose_draws: object  # trip_purpose.Draws or None
    destination_batches: list
    failed: pd.Index  # still failed after the round
    offsets: dict  # the trips channel's offsets of the round's trips: start, purpose (after it), end
    leg_mates: pd.Index = None  # flagged after the round (their failed trips' leg mates)
    next_retry: pd.Index = None  # the next round's trips


@dataclass
class Result:
    trips: pd.DataFrame
    case: str  # "no_trips", "no_failed_column", "no_failures", "retried"
    initial: dict
    rounds: list
    offsets: dict
    removed: pd.Index = None  # still failed after the last round: dropped by the cleanup
    timing: dict = field(default_factory=dict)


# Adapted from ActivitySim 1.5.1: activitysim/abm/models/util/trip.py (BSD-3-Clause).
def failed_trip_cohorts(trips, failed):
    """ActivitySim's ``failed_trip_cohorts``: the trips of a leg (tour and direction) with a failed trip."""
    bad_outbound_trips = trips.outbound & (trips.tour_id.isin(trips.tour_id[failed & trips.outbound]))
    bad_inbound_trips = ~trips.outbound & (trips.tour_id.isin(trips.tour_id[failed & ~trips.outbound]))
    return bad_outbound_trips | bad_inbound_trips


# Adapted from ActivitySim 1.5.1: activitysim/abm/models/util/trip.py (BSD-3-Clause).
def flag_failed_trip_leg_mates(trips_df, col_name):
    """ActivitySim's ``flag_failed_trip_leg_mates``, in place."""
    failed_trip_leg_mates = failed_trip_cohorts(trips_df, trips_df.failed) & ~trips_df.failed
    trips_df.loc[failed_trip_leg_mates, col_name] = True


# Adapted from ActivitySim 1.5.1: activitysim/abm/models/util/trip.py (BSD-3-Clause).
def cleanup_failed_trips(trips):
    """ActivitySim's ``cleanup_failed_trips`` (no downcasting)."""
    if trips.failed.any():
        trips["patch"] = False
        flag_failed_trip_leg_mates(trips, "patch")
        trips = trips[~trips.failed]
        patch_trips = trips[trips.patch].sort_index()
        grouped = patch_trips.groupby(["tour_id", "outbound"])
        patch_trips["trip_num"] = grouped.cumcount() + 1
        patch_trips["trip_count"] = patch_trips["trip_num"] + grouped.cumcount(ascending=False)
        _expr.assign_in_place(trips, patch_trips[["trip_num", "trip_count"]])
        trips["origin"] = np.where(
            (trips["trip_num"] == 1) & (trips["outbound"] == True),  # noqa: E712 (ActivitySim)
            trips["origin"],
            trips.groupby("tour_id")["destination"].shift(),
        ).astype(int)
        del trips["patch"]
    del trips["failed"]
    return trips


def run(model, tables, skim_dict, base_seed=0):
    t_start = time.perf_counter()
    tables = plain_tables(tables)
    trips = tables["trips"].copy()
    channel = Channel("trips", STEP, base_seed)
    if trips.empty:
        return Result(trips, "no_trips", {}, [], {}, timing=dict(step=time.perf_counter() - t_start))
    initial = {}
    tours_m = tours_merged(
        tables["tours"],
        persons_merged(tables["persons"], tables["households"], tables["land_use"], tables["accessibility"]),
    )
    tours_m = tours_m[model.destination.tours_columns]
    if "destination" in trips:
        if "failed" not in trips.columns:
            return Result(trips, "no_failed_column", {}, [], {}, timing=dict(step=time.perf_counter() - t_start))
        if not trips.failed.any():
            trips.drop(columns="failed", inplace=True)
            return Result(trips, "no_failures", {}, [], {}, timing=dict(step=time.perf_counter() - t_start))
        failed_ids = trips.index[trips.failed]
        flag_failed_trip_leg_mates(trips, "failed")
        trips_df = trips[trips.failed]
        tours_m = tours_m[tours_m.index.isin(trips_df.tour_id)]
        initial = dict(failed=failed_ids, leg_mates=trips_df.index.difference(failed_ids), retry=trips_df.index)
    else:
        trips_df = trips
    processed, rounds, i = [], [], 0
    while True:
        i += 1
        trips_df = trips_df.copy()
        for c in TRIP_RESULT_COLUMNS:
            if c in trips_df:
                del trips_df[c]
        ids = [int(t) for t in trips_df.index]
        offsets = dict(start={t: channel.offsets.get(t, 0) for t in ids})
        choices, anchors, draws = _tp.run_trip_purpose(model.purpose, trips_df, tables, skim_dict, channel)
        offsets["purpose"] = {t: channel.offsets.get(t, 0) for t in ids}
        trips_df["purpose"] = choices
        trips_df, batches, _ = _td.run_trip_destination(
            model.destination, trips_df, tours_m, tables, skim_dict, channel, tours_od=tables["tours"]
        )
        offsets["end"] = {t: channel.offsets.get(t, 0) for t in ids}
        rnd = Round(
            i,
            trips_df.index,
            choices,
            anchors,
            draws,
            batches,
            trips_df.index[trips_df.failed],
            offsets,
            pd.Index([], dtype=trips_df.index.dtype),
            pd.Index([], dtype=trips_df.index.dtype),
        )
        rounds.append(rnd)
        if int(trips_df.failed.sum()) == 0:
            processed.append(trips_df[TRIP_RESULT_COLUMNS])
            break
        if i >= model.max_iterations:
            processed.append(trips_df[TRIP_RESULT_COLUMNS])
            break
        flag_failed_trip_leg_mates(trips_df, "failed")
        rnd.next_retry = trips_df.index[trips_df.failed]
        rnd.leg_mates = rnd.next_retry.difference(rnd.failed)
        processed.append(trips_df[~trips_df.failed][TRIP_RESULT_COLUMNS])
        trips_df = trips_df[trips_df.failed]
        tours_m = tours_m[tours_m.index.isin(trips_df.tour_id)]
    processed = pd.concat(processed)
    removed = processed.index[processed.failed.to_numpy(dtype=bool)]
    _expr.assign_in_place(trips, processed)
    trips = cleanup_failed_trips(trips)
    return Result(
        trips, "retried", initial, rounds, dict(channel.offsets), removed, dict(step=time.perf_counter() - t_start)
    )
