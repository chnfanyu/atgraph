"""Tours from tour-frequency choices, following ActivitySim 1.5.1 ``activitysim.abm.models.util.tour_frequency``.

``create_tours`` expands one row of counts per parent (one column per tour type) into one row per tour with
``tour_type_num``, ``tour_type_count``, ``tour_num``, ``tour_count``, ``tour_category`` and
``number_of_participants`` (ActivitySim's pandas operations and int8 casts, kept as written); ``process_tours`` looks
the counts up in the alternatives; ``process_mandatory_tours`` adds the order of work and school tours, the
destination, origin and household and the canonical tour ids; ``process_atwork_subtours`` makes the subtours of
work tours (person, household and the parent's tour number from the work tour, whose destination is the origin;
canonical ids with the parent's tour number); ``process_joint_tours`` makes a household's joint tours (a temporary
point person gives each its person and origin; canonical ids with the 'j_' prefix); ``process_non_mandatory_tours``
makes the non-mandatory tours from counts per person (household and origin from the person; canonical ids).

Adapted from ActivitySim 1.5.1: activitysim/abm/models/util/tour_frequency.py (BSD-3-Clause).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .canonical_ids import set_tour_index
from .expressions import reindex


def create_tours(tour_counts, tour_category, parent_col="person_id"):
    tours = tour_counts.stack().reset_index()
    tours.columns = [parent_col, "tour_type", "tour_type_count"]
    tours = tours.take(np.repeat(tours.index.values, tours.tour_type_count.values))
    grouped = tours.groupby([parent_col, "tour_type"])
    tours["tour_type_num"] = grouped.cumcount() + 1
    tours["tour_type_count"] = tours["tour_type_num"] + grouped.cumcount(ascending=False)
    grouped = tours.groupby(parent_col)
    tours["tour_num"] = grouped.cumcount() + 1
    tours["tour_count"] = tours["tour_num"] + grouped.cumcount(ascending=False)
    tours["tour_category"] = tour_category
    cat_tour_category = pd.api.types.CategoricalDtype(["mandatory", "joint", "non_mandatory", "atwork"], ordered=False)
    tours["tour_category"] = tours["tour_category"].astype(cat_tour_category)
    tours["number_of_participants"] = 1
    tours.reset_index(drop=True, inplace=True)
    tours["tour_count"] = tours["tour_count"].astype("int8")
    tours["tour_num"] = tours["tour_num"].astype("int8")
    tours["tour_type_num"] = tours["tour_type_num"].astype("int8")
    tours["tour_type_count"] = tours["tour_type_count"].astype("int8")
    tours["number_of_participants"] = tours["number_of_participants"].astype("int8")
    return tours


def process_tours(tour_frequency, tour_frequency_alts, tour_category, parent_col="person_id"):
    tour_counts = tour_frequency_alts.loc[tour_frequency]
    tour_counts.index = tour_frequency.index
    return create_tours(tour_counts, tour_category, parent_col)


def process_mandatory_tours(persons, mandatory_tour_frequency_alts, possible_tours):
    person_columns = [
        "mandatory_tour_frequency",
        "is_worker",
        "school_zone_id",
        "workplace_zone_id",
        "home_zone_id",
        "household_id",
    ]
    if persons.mandatory_tour_frequency.isnull().any():
        raise ValueError("process_mandatory_tours: a chooser has no mandatory_tour_frequency")
    tours = process_tours(
        persons.mandatory_tour_frequency.dropna(), mandatory_tour_frequency_alts, tour_category="mandatory"
    )
    tours_merged = pd.merge(
        tours[["person_id", "tour_type"]], persons[person_columns], left_on="person_id", right_index=True
    )
    work_and_school_and_student = (tours_merged.mandatory_tour_frequency == "work_and_school") & ~tours_merged.is_worker
    tours.tour_num = tours.tour_num.where(~work_and_school_and_student, 3 - tours.tour_num)
    tours["destination"] = tours_merged.workplace_zone_id.where(
        (tours_merged.tour_type == "work"), tours_merged.school_zone_id
    )
    tours["origin"] = tours_merged.home_zone_id
    tours["household_id"] = tours_merged.household_id
    set_tour_index(tours, possible_tours)
    return tours


def process_atwork_subtours(work_tours, atwork_subtour_frequency_alts, possible_tours):
    parent_col = "parent_tour_id"
    tours = process_tours(
        work_tours.atwork_subtour_frequency.dropna(),
        atwork_subtour_frequency_alts,
        tour_category="atwork",
        parent_col=parent_col,
    )
    work_tours = work_tours[["person_id", "household_id", "tour_num", "destination"]]
    work_tours = work_tours.rename(columns={"tour_num": "parent_tour_num", "destination": "origin"})
    tours = pd.merge(tours, work_tours, left_on=parent_col, right_index=True)
    set_tour_index(tours, possible_tours, parent_tour_num_col="parent_tour_num")
    del tours["parent_tour_num"]
    return tours


def process_joint_tours(joint_tour_frequency, joint_tour_frequency_alts, point_persons, possible_tours):
    if joint_tour_frequency.isnull().any():
        raise ValueError("process_joint_tours: a household has no joint_tour_frequency")
    tours = process_tours(
        joint_tour_frequency.dropna(), joint_tour_frequency_alts, tour_category="joint", parent_col="household_id"
    )
    if tours.index.duplicated().any():
        raise ValueError("process_joint_tours: duplicate rows")
    if point_persons.index.name != "household_id":
        raise ValueError("process_joint_tours: point persons are not indexed by household_id")
    tours["person_id"] = reindex(point_persons.person_id, tours.household_id)
    tours["origin"] = reindex(point_persons.home_zone_id, tours.household_id)
    set_tour_index(tours, possible_tours, is_joint=True)
    return tours


def process_non_mandatory_tours(persons, tour_counts, possible_tours):
    tours = create_tours(tour_counts, tour_category="non_mandatory")
    tours["household_id"] = reindex(persons.household_id, tours.person_id)
    tours["origin"] = reindex(persons.home_zone_id, tours.person_id)
    set_tour_index(tours, possible_tours)
    return tours
