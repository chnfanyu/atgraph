"""Trips from tours, following ActivitySim 1.5.1 ``activitysim.abm.models.util.trip.initialize_from_tours``.

Each tour's stop frequency (its alternative's outbound and inbound stop counts) gives count + 1 trips per leg,
numbered from 1 within the leg; person, household and primary purpose come from the tour; outbound trips go
from the tour's origin to its destination, inbound trips back; ``failed`` False; canonical trip ids
(``canonical_ids.set_trip_index``), on the tour id unless two rows share a tour, leg and trip number (then on
the tour's position, as ActivitySim does).  ActivitySim's pandas operations are kept as written.

Adapted from ActivitySim 1.5.1: activitysim/abm/models/util/trip.py (BSD-3-Clause).
"""

from __future__ import annotations

import numpy as np

from .canonical_ids import set_trip_index
from .expressions import reindex

OUTBOUND_ALT = "out"


def initialize_from_tours(tours, stop_frequency_alts, max_trips_per_leg, addtl_tour_cols_to_preserve=None):
    if OUTBOUND_ALT not in stop_frequency_alts.columns:
        raise ValueError("initialize_from_tours: the stop frequency alternatives have no 'out' column")
    trips = stop_frequency_alts.loc[tours.stop_frequency]
    unique_tours = tours.copy().reset_index()
    trips.index = unique_tours.index
    trips = trips.stack().reset_index()
    trips.columns = ["tour_temp_index", "direction", "trip_count"]
    trips.trip_count += 1
    trips["outbound"] = trips.direction == OUTBOUND_ALT
    trips = trips.take(np.repeat(trips.index.values, trips.trip_count.values))
    trips = trips.reset_index(drop=True)
    grouped = trips.groupby(["tour_temp_index", "outbound"])
    trips["trip_num"] = grouped.cumcount() + 1
    trips["person_id"] = reindex(unique_tours.person_id, trips.tour_temp_index)
    trips["household_id"] = reindex(unique_tours.household_id, trips.tour_temp_index)
    trips["primary_purpose"] = reindex(unique_tours.primary_purpose, trips.tour_temp_index)
    if addtl_tour_cols_to_preserve is None:
        addtl_tour_cols_to_preserve = []
    for col in addtl_tour_cols_to_preserve:
        trips[col] = reindex(unique_tours[col], trips.tour_temp_index)
    trips = trips[
        ["person_id", "household_id", "tour_temp_index", "primary_purpose", "trip_num", "outbound", "trip_count"]
        + addtl_tour_cols_to_preserve
    ]
    tour_destination = reindex(unique_tours.destination, trips.tour_temp_index).astype(np.int64)
    tour_origin = reindex(unique_tours.origin, trips.tour_temp_index).astype(np.int64)
    trips["destination"] = np.where(trips.outbound, tour_destination, tour_origin)
    trips["origin"] = np.where(trips.outbound, tour_origin, tour_destination)
    trips["failed"] = False
    trips["tour_id"] = reindex(unique_tours.tour_id, trips.tour_temp_index)
    if trips.groupby(["tour_id", "outbound", "trip_num"])["person_id"].count().max() > 1:
        trip_index_tour_id = "tour_temp_index"
    else:
        trip_index_tour_id = "tour_id"
    set_trip_index(trips, max_trips_per_leg, trip_index_tour_id)
    del trips["tour_temp_index"]
    return trips
