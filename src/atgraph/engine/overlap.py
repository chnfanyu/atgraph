"""Time-window overlaps, following ActivitySim 1.5.1 ``activitysim.abm.models.util.overlap``.

The time table is passed in where ActivitySim reads the ``timetable`` injectable; the pandas and numpy operations are
ActivitySim's, kept as written.  ``rle`` finds the runs of equal values in each row of a two-dimensional array, the
first and last columns being buffers; a pair's overlap is its longest run of periods available to both persons;
a household's, the largest over its pairs of each kind (adult-adult 'aa', child-child 'cc', adult-child 'ac'),
int8, 0 where it has no such pair; a person's (``person_time_window_overlap``), the largest over the pairs it is in,
by kind, int8, 0 where it has none.  A person's own longest run of available periods (``person_max_window``,
float64) and the count of available periods, all or the longest consecutive run, within a window of periods
(``person_available_periods``).

Adapted from ActivitySim 1.5.1: activitysim/abm/models/util/overlap.py (BSD-3-Clause).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def rle(a):
    a = np.asarray(a)
    changed = np.array(a[..., :-1] != a[..., 1:])
    changed[..., 0] = True
    changed[..., -1] = True
    i = np.where(changed)
    row_id = i[0][1:]
    row_changed, run_length = np.diff(i)
    start_pos = np.cumsum(np.append(0, run_length))[:-1] + 1
    real_rows = np.where(1 - row_changed)[0]
    row_id = row_id[real_rows]
    run_length = run_length[real_rows]
    start_pos = start_pos[real_rows]
    run_val = a[(row_id, start_pos)]
    return row_id, start_pos, run_length, run_val


def p2p_time_window_overlap(timetable, p1_ids, p2_ids):
    if len(p1_ids) != len(p2_ids) or not (p1_ids.index == p2_ids.index).all():
        raise ValueError("p2p_time_window_overlap: the two person columns do not line up")
    available = timetable.pairwise_available(p1_ids, p2_ids)
    row_ids, start_pos, run_length, run_val = rle(available)
    target_rows = np.where(run_val == 1)
    row_ids = row_ids[target_rows]
    run_length = run_length[target_rows]
    df = pd.DataFrame({"row_ids": row_ids, "run_length": run_length})
    max_overlap = df.groupby("row_ids").run_length.max()
    input_row_ids = np.arange(len(p1_ids))
    max_overlap = max_overlap.reindex(input_row_ids).fillna(0)
    max_overlap.index = p1_ids.index
    return max_overlap


def person_pairs(persons):
    p = persons[["household_id", "adult"]].reset_index()
    p2p = pd.merge(p, p, left_on="household_id", right_on="household_id", how="outer")
    p2p = p2p.rename(columns={"%s_x" % persons.index.name: "person1", "%s_y" % persons.index.name: "person2"})
    p2p = p2p[p2p.person1 < p2p.person2]
    p2p = p2p.reset_index(drop=True)
    p2p["p2p_type"] = (p2p.adult_x * 1 + p2p.adult_y * 1).map({0: "cc", 1: "ac", 2: "aa"})
    p2p = p2p[["household_id", "person1", "person2", "p2p_type"]]
    return p2p


def hh_time_window_overlap(timetable, households, persons):
    p2p = person_pairs(persons)
    p2p["max_overlap"] = p2p_time_window_overlap(timetable, p2p.person1, p2p.person2)
    hh_overlap = p2p.groupby(["household_id", "p2p_type"]).max_overlap.max().unstack(level=-1, fill_value=0)
    hh_overlap = hh_overlap.reindex(households.index).fillna(0).astype(np.int8)
    for c in ["aa", "cc", "ac"]:
        if c not in hh_overlap.columns:
            hh_overlap[c] = 0
    return hh_overlap


def person_time_window_overlap(timetable, persons):
    p2p = person_pairs(persons)
    p2p["max_overlap"] = p2p_time_window_overlap(timetable, p2p.person1, p2p.person2)
    p_overlap = (
        pd.concat(
            [
                p2p[["person1", "p2p_type", "max_overlap"]].rename(columns={"person1": "person_id"}),
                p2p[["person2", "p2p_type", "max_overlap"]].rename(columns={"person2": "person_id"}),
            ]
        )
        .groupby(["person_id", "p2p_type"])
        .max_overlap.max()
    )
    p_overlap = p_overlap.unstack(level=-1, fill_value=0)
    for c in ["aa", "cc", "ac"]:
        if c not in p_overlap.columns:
            p_overlap[c] = 0
    p_overlap = p_overlap.reindex(persons.index).fillna(0).astype(np.int8)
    return p_overlap


def person_max_window(timetable, persons):
    s = pd.Series(persons.index.values, index=persons.index)
    available = timetable.individually_available(s)
    row_ids, start_pos, run_length, run_val = rle(available)
    target_rows = np.where(run_val == 1)
    row_ids = row_ids[target_rows]
    run_length = run_length[target_rows]
    df = pd.DataFrame({"row_ids": row_ids, "run_length": run_length})
    max_overlap = df.groupby("row_ids").run_length.max()
    input_row_ids = np.arange(persons.shape[0])
    max_window = max_overlap.reindex(input_row_ids).fillna(0)
    max_window.index = persons.index
    return max_window


def calculate_consecutive(array):
    append1 = np.zeros((array.shape[0], 1), dtype=int)
    array_ext = np.column_stack((append1, array, append1))
    diffs = np.diff((array_ext == 1).astype(int), axis=1)
    starts = np.argwhere(diffs == 1)
    stops = np.argwhere(diffs == -1)
    intvs = stops[:, 1] - starts[:, 1]
    c = np.bincount(starts[:, 0], minlength=array.shape[0])
    mask = np.arange(c.max()) < c[:, None]
    intvs2D = mask.astype(float)
    intvs2D[mask] = intvs
    out = intvs2D.max(1).astype(int)
    return out


def person_available_periods(timetable, persons, start_bin=None, end_bin=None, continuous=False):
    s = pd.Series(persons.index.values, index=persons.index)
    available = timetable.individually_available(s)
    mask = np.ones(available.shape[1], dtype=bool)
    mask[0] = False
    mask[len(mask) - 1] = False
    if start_bin is not None:
        mask[: start_bin + 1] = False
    if end_bin is not None:
        mask[end_bin + 2 :] = False
    masked_array = available[:, mask]
    availability = np.sum(masked_array, axis=1)
    if continuous:
        availability = calculate_consecutive(masked_array)
    availability = pd.Series(availability, index=persons.index)
    return availability
