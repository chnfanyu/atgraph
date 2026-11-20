"""Canonical tour ids, following ActivitySim 1.5.1 ``activitysim.abm.models.util.canonical_ids`` (tours).

``canonical_tours`` lists every possible tour label (tour type and number, with the joint, at-work and
school-escort prefixes and suffixes) in sorted order; ``set_tour_index`` turns each tour's label into its
position in that list and gives the tour id ``person_id * len(list) + position``.  ActivitySim's functions are kept as
written, warnings left out; a tour label that is not canonical is an error, as ActivitySim's ``to_numeric`` makes it.

Adapted from ActivitySim 1.5.1: activitysim/abm/models/util/canonical_ids.py (BSD-3-Clause).
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from .config import ConfigError


def enumerate_tour_types(tour_flavors):
    return [
        tour_type + str(tour_num)
        for tour_type, max_count in tour_flavors.items()
        for tour_num in range(1, max_count + 1)
    ]


def read_alts_file(configs, file_name, set_index=None):
    try:
        return configs.model_alts(file_name, set_index=set_index)
    except (ConfigError, FileNotFoundError):
        return pd.DataFrame()


def parse_tour_flavor_from_columns(columns, tour_flavor):
    tour_numbers = [(re.findall(r"\d+", col)) for col in columns if tour_flavor in col]
    tour_numbers = [int(item) for sublist in tour_numbers for item in sublist]
    try:
        return max(tour_numbers)
    except ValueError:
        return -1


def determine_mandatory_tour_flavors(mtf_settings, model_spec, default_flavors):
    provided_flavors = mtf_settings.get("MANDATORY_TOUR_FLAVORS", None)
    mandatory_tour_flavors = {
        "work": parse_tour_flavor_from_columns(model_spec.columns, "work"),
        "school": parse_tour_flavor_from_columns(model_spec.columns, "school"),
    }
    valid_flavors = (mandatory_tour_flavors["work"] >= 1) & (mandatory_tour_flavors["school"] >= 1)
    if provided_flavors is not None:
        return provided_flavors
    if not valid_flavors:
        return default_flavors
    return mandatory_tour_flavors


def determine_non_mandatory_tour_max_extension(model_settings, extension_probs, default_max_extension=2):
    provided_max_extension = model_settings.get("MAX_EXTENSION", None)
    max_extension = parse_tour_flavor_from_columns(extension_probs.columns, "tour")
    if provided_max_extension is not None:
        return provided_max_extension
    if (max_extension >= 0) & isinstance(max_extension, int):
        return max_extension
    return default_max_extension


def determine_flavors_from_alts_file(alts, provided_flavors, default_flavors, max_extension=0):
    try:
        flavors = {
            c: int(alts[c].max() + max_extension)
            for c in alts.columns
            if all(alts[c].astype(str).str.isnumeric()) and (c != "tot_tours")
        }
        valid_flavors = all([(isinstance(flavor, str) & (num >= 0)) for flavor, num in flavors.items()]) & (
            len(flavors) > 0
        )
    except (ValueError, AttributeError):
        valid_flavors = False
    if provided_flavors is not None:
        return provided_flavors
    if not valid_flavors:
        return default_flavors
    return flavors


def canonical_tours(configs, school_escort_tours=False):
    """Every possible tour label, sorted (ActivitySim's ``canonical_tours``).

    ``school_escort_tours`` says whether the state has a ``school_escort_tours`` table; with the settings'
    ``models`` list it decides whether the school-escort labels belong to the list, as ActivitySim.
    """
    nm_settings = configs.settings("non_mandatory_tour_frequency.yaml")
    nm_alts = read_alts_file(configs, "non_mandatory_tour_frequency_alternatives.csv")
    try:
        extension_probs = pd.read_csv(configs.path("non_mandatory_tour_frequency_extension_probs.csv"), comment="#")
    except (ConfigError, FileNotFoundError):
        extension_probs = pd.DataFrame()
    max_extension = determine_non_mandatory_tour_max_extension(nm_settings, extension_probs, default_max_extension=2)
    provided_nm_tour_flavors = nm_settings.get("NON_MANDATORY_TOUR_FLAVORS", None)
    default_nm_tour_flavors = {
        "escort": 2 + max_extension,
        "shopping": 1 + max_extension,
        "othmaint": 1 + max_extension,
        "othdiscr": 1 + max_extension,
        "eatout": 1 + max_extension,
        "social": 1 + max_extension,
    }
    non_mandatory_tour_flavors = determine_flavors_from_alts_file(
        nm_alts, provided_nm_tour_flavors, default_nm_tour_flavors, max_extension
    )
    non_mandatory_channels = enumerate_tour_types(non_mandatory_tour_flavors)

    mtf_settings = configs.settings("mandatory_tour_frequency.yaml")
    mtf_spec = mtf_settings.get("SPEC", "mandatory_tour_frequency.csv")
    mtf_model_spec = read_alts_file(configs, mtf_spec)
    mandatory_tour_flavors = determine_mandatory_tour_flavors(mtf_settings, mtf_model_spec, {"work": 2, "school": 2})
    mandatory_channels = enumerate_tour_types(mandatory_tour_flavors)

    atwork_settings = configs.settings("atwork_subtour_frequency.yaml")
    atwork_alts = read_alts_file(configs, "atwork_subtour_frequency_alternatives.csv")
    provided_atwork_flavors = atwork_settings.get("ATWORK_SUBTOUR_FLAVORS", None)
    atwork_subtour_flavors = determine_flavors_from_alts_file(
        atwork_alts, provided_atwork_flavors, {"eat": 1, "business": 2, "maint": 1}
    )
    atwork_subtour_channels = enumerate_tour_types(atwork_subtour_flavors)
    max_work_tours = mandatory_tour_flavors["work"]
    atwork_subtour_channels = ["%s_%s" % (c, i + 1) for c in atwork_subtour_channels for i in range(max_work_tours)]

    jtf_settings = configs.settings("joint_tour_frequency.yaml")
    jtf_alts = read_alts_file(configs, "joint_tour_frequency_alternatives.csv")
    provided_joint_flavors = jtf_settings.get("JOINT_TOUR_FLAVORS", None)
    joint_tour_flavors = determine_flavors_from_alts_file(
        jtf_alts, provided_joint_flavors, {"shopping": 2, "othmaint": 2, "othdiscr": 2, "eatout": 2, "social": 2}
    )
    joint_tour_channels = ["j_%s" % c for c in enumerate_tour_types(joint_tour_flavors)]

    sub_channels = non_mandatory_channels + mandatory_channels + atwork_subtour_channels + joint_tour_channels
    models = configs.settings("settings.yaml", mandatory=False).get("models")
    if school_escort_tours | (models is not None and "school_escorting" in models):
        num_escortees = configs.settings("school_escorting.yaml").get("NUM_ESCORTEES", 3)
        sub_channels = sub_channels + ["se_%s" % c for c in enumerate_tour_types({"escort": 2 * num_escortees})]
    sub_channels.sort()
    return sub_channels


def set_tour_index(tours, possible_tours, parent_tour_num_col=None, is_joint=False, is_school_escorting=False):
    """ActivitySim's ``set_tour_index`` on the list ``canonical_tours`` gives; modifies ``tours`` and returns it."""
    tour_num_col = "tour_type_num"
    possible_tours_count = len(possible_tours)
    if tour_num_col not in tours.columns:
        raise ValueError("set_tour_index: tours have no tour_type_num")
    tours["tour_id"] = tours.tour_type.astype(str) + tours[tour_num_col].map(str)
    if parent_tour_num_col:
        parent_tour_num = tours[parent_tour_num_col]
        if parent_tour_num.dtype != "int64":
            parent_tour_num = parent_tour_num.astype(np.int64)
        tours["tour_id"] = tours["tour_id"] + "_" + parent_tour_num.map(str)
    if is_joint:
        tours["tour_id"] = "j_" + tours["tour_id"]
    if is_school_escorting:
        tours["tour_id"] = "se_" + tours["tour_id"]
    tours.tour_id = tours.tour_id.replace(to_replace=possible_tours, value=list(range(possible_tours_count)))
    tours.tour_id = pd.to_numeric(tours.tour_id, errors="raise").astype(np.int64)
    tours.tour_id = (tours.person_id * possible_tours_count) + tours.tour_id
    if tours.tour_id.duplicated().any():
        raise ValueError("set_tour_index: tour ids are not unique")
    tours.set_index("tour_id", inplace=True, verify_integrity=True)
    return tours


def determine_max_trips_per_leg(configs, default_max_trips_per_leg=4):
    """ActivitySim's: the largest count among the stop frequency alternatives' numeric columns plus one, unless the
    settings give ``MAX_TRIPS_PER_LEG`` (which wins); the default when the alternatives give none."""
    model_settings = configs.settings("stop_frequency.yaml")
    provided_max_trips_per_leg = model_settings.get("MAX_TRIPS_PER_LEG", None)
    valid_max_trips = None
    try:
        alts = read_alts_file(configs, "stop_frequency_alternatives.csv")
        trips_per_leg = [int(alts[c].max()) for c in alts.columns if all(alts[c].astype(str).str.isnumeric())]
        max_trips_per_leg = max(trips_per_leg) + 1
        if max_trips_per_leg > 1:
            valid_max_trips = True
    except (ValueError, RuntimeError):
        valid_max_trips = False
    if valid_max_trips is None:
        # ActivitySim leaves its flag unset when the largest count is zero and then fails on it (NameError)
        raise NotImplementedError("determine_max_trips_per_leg: the alternatives give no stops")
    if provided_max_trips_per_leg is not None:
        return provided_max_trips_per_leg
    if valid_max_trips:
        return max_trips_per_leg
    return default_max_trips_per_leg


def set_trip_index(trips, max_trips_per_leg, tour_id_column="tour_id"):
    """ActivitySim's canonical trip ids: tour id x 2 x max trips per leg + (inbound x max trips per leg) + trip
    number."""
    canonical_trip_num = (~trips.outbound * max_trips_per_leg) + trips.trip_num
    trips["trip_id"] = trips[tour_id_column] * (2 * max_trips_per_leg) + canonical_trip_num
    trips.set_index("trip_id", inplace=True, verify_integrity=True)
    return trips
