"""Person time windows, following ActivitySim 1.5.1 ``activitysim.core.timetable``.

ActivitySim keeps a window per row (a person, a parent tour or a joint tour): one int8 code per period from the first
tdd start - 1 to the last tdd end + 1 (two padding columns), coded I_EMPTY 0, I_START 2, I_END 4, I_START_END 6,
I_MIDDLE 7.  A tdd alternative's footprint is EMPTY before its start, START, MIDDLE for the periods inside, END (or
START_END when start equals end), EMPTY after.  A tour is available to a row unless its footprint collides with the
row's window (ActivitySim's COLLISIONS, encoded tour code + (window code << 3)); assigning a tour ORs its footprint into
the window.  The functions the scheduling specs call (``tt.*``) return ActivitySim's dtypes, which the specs' arithmetic
depends on.  ActivitySim evaluates these with numba; the logic is all integer, so numpy gives the same numbers.

Definitions marked ``Adapted from ActivitySim`` are copied or adapted from its source; see ``THIRD_PARTY_NOTICES.md``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Adapted from ActivitySim 1.5.1: activitysim/core/timetable.py (BSD-3-Clause).
I_EMPTY, I_END, I_START, I_MIDDLE, I_START_END = 0x0, 0x4, 0x2, 0x7, 0x6
I_BIT_SHIFT = 3
COLLISIONS = [
    [I_START, I_START],
    [I_END, I_END],
    [I_MIDDLE, I_MIDDLE],
    [I_START, I_MIDDLE],
    [I_MIDDLE, I_START],
    [I_END, I_MIDDLE],
    [I_MIDDLE, I_END],
    [I_START_END, I_MIDDLE],
    [I_MIDDLE, I_START_END],
]
COLLISION_ARRAY = np.asarray([a + (b << I_BIT_SHIFT) for a, b in COLLISIONS])


# Adapted from ActivitySim 1.5.1: activitysim/abm/tables/time_windows.py (BSD-3-Clause).
def tdd_alts(configs):
    """ActivitySim's ``tdd_alts``: the alternatives file, ``duration`` = end - start, everything int8."""
    df = pd.read_csv(configs.path("tour_departure_and_duration_alternatives.csv"))
    df["duration"] = df.end - df.start
    return df.astype(np.int8)


def create_timetable_windows(rows, alts):
    """ActivitySim's ``create_timetable_windows``: int8 zeros, columns str(period) for the first start - 1 .. last end +
    1."""
    if rows.index is None:
        raise ValueError("create_timetable_windows: rows need an index")
    windows = list(range(alts.start.min() - 1, alts.end.max() + 2))
    return pd.DataFrame(data=0, index=rows.index, columns=[str(w) for w in windows], dtype=np.int8)


class _Mapper:
    """ActivitySim's FastMapping for integer ids: positions of ids, KeyError for an id not in the table."""

    def __init__(self, ids):
        ids = np.asarray(ids, dtype=np.int64)
        self._order = np.argsort(ids, kind="stable")
        self._sorted = ids[self._order]
        self.n = len(ids)

    def apply_to(self, ids):
        z = np.asarray(ids, dtype=np.int64)
        if not self.n:
            if z.size:
                raise KeyError("no rows")
            return z.astype(np.int64)
        i = np.minimum(np.searchsorted(self._sorted, z), self.n - 1)
        if z.size and not (self._sorted[i] == z).all():
            raise KeyError(f"{int((self._sorted[i] != z).sum())} ids not in the timetable")
        return self._order[i]


class TimeTable:
    """ActivitySim's ``TimeTable``: windows (int8 rows by period) and the tdd alternatives' footprints.

    Without ``tdd_alts_df`` the table has no footprints: the steps that read windows only (the overlap functions of
    #11, #12, #13 and #16: pairwise and individual availability) build it so; ``tour_available`` and the ``assign``
    functions need the footprints.
    """

    def __init__(self, windows_df, tdd_alts_df=None, table_name=None):
        self.windows_table_name = table_name
        self.index = windows_df.index
        self.columns = list(windows_df.columns)
        self.windows = np.array(windows_df.to_numpy(), dtype=np.int8)  # the engine's own copy
        self.window_row_ix = _Mapper(windows_df.index)
        periods = [int(c) for c in windows_df.columns]
        self.time_ix = _Mapper(periods)
        self.tdd_footprints = None
        if tdd_alts_df is None:
            return
        lo, hi = min(periods), max(periods)
        if not (tdd_alts_df.index == list(range(tdd_alts_df.shape[0]))).all():
            raise ValueError("tdd alternatives must be indexed 0..n-1")
        rows = []
        for start, end, duration in zip(
            tdd_alts_df.start.astype(int), tdd_alts_df.end.astype(int), tdd_alts_df.duration.astype(int)
        ):
            rows.append(
                [I_EMPTY] * (start - lo)
                + ([I_START] + [I_MIDDLE] * (duration - 1) if duration > 0 else [])
                + ([I_END] if duration > 0 else [I_START_END])
                + [I_EMPTY] * (hi - end)
            )
        self.tdd_footprints = np.asarray(rows).astype(int)

    def attach_state(self, state=None):
        return self

    def get_windows_df(self):
        return pd.DataFrame(self.windows.copy(), index=self.index, columns=self.columns)

    def slice_windows_by_row_id(self, window_row_ids):
        ids = window_row_ids.values if isinstance(window_row_ids, (pd.Series, pd.Index)) else window_row_ids
        return self.windows[self.window_row_ix.apply_to(ids)]

    def slice_windows_by_row_id_and_period(self, window_row_ids, periods):
        return self.windows[
            self.window_row_ix.apply_to(np.asarray(window_row_ids)), self.time_ix.apply_to(np.asarray(periods))
        ]

    def tour_available(self, window_row_ids, tdds, block=100_000):
        """ActivitySim's ``_fast_tour_available``, in blocks of rows (the result does not depend on the block)."""
        tdds = np.asarray(tdds).astype(np.int32)
        rows = self.window_row_ix.apply_to(np.asarray(window_row_ids).astype(np.int64))
        out = np.ones(len(tdds), dtype=np.bool_)
        for s in range(0, len(tdds), block):
            x = self.tdd_footprints[tdds[s : s + block]] + (
                self.windows[rows[s : s + block]].astype(np.int64) << I_BIT_SHIFT
            )
            out[s : s + block] = ~np.isin(x, COLLISION_ARRAY).any(axis=1)
        return out

    # Adapted from ActivitySim 1.5.1: activitysim/core/timetable.py (BSD-3-Clause).
    def assign(self, window_row_ids, tdds):
        if len(window_row_ids) != len(tdds):
            raise ValueError("assign: lengths differ")
        if len(window_row_ids.index) != len(np.unique(window_row_ids.values)):
            raise ValueError("assign: window rows must be unique")
        footprints = self.tdd_footprints[tdds.values.astype(int)]
        rows = self.window_row_ix.apply_to(window_row_ids)
        self.windows[rows] = np.bitwise_or(self.windows[rows], footprints)

    # Adapted from ActivitySim 1.5.1: activitysim/core/timetable.py (BSD-3-Clause).
    def assign_subtour_mask(self, window_row_ids, tdds):
        if len(window_row_ids) != self.window_row_ix.n or len(window_row_ids) != len(tdds):
            raise ValueError("assign_subtour_mask: one tdd per window row")
        self.windows.fill(0)
        self.assign(window_row_ids, tdds)
        footprints = self.tdd_footprints[tdds.values.astype(int)]
        rows = self.window_row_ix.apply_to(window_row_ids)
        self.windows[rows] = (footprints == 0) * I_MIDDLE

    def assign_footprints(self, window_row_ids, footprints):
        if len(window_row_ids) != footprints.shape[0] or self.windows.shape[1] != footprints.shape[1]:
            raise ValueError("assign_footprints: shapes differ")
        if len(window_row_ids.values) != len(np.unique(window_row_ids.values)):
            raise ValueError("assign_footprints: window rows must be unique")
        rows = self.window_row_ix.apply_to(window_row_ids)
        self.windows[rows] = np.bitwise_or(self.windows[rows], footprints)

    # Adapted from ActivitySim 1.5.1: activitysim/core/timetable.py (BSD-3-Clause).
    def pairwise_available(self, window1_row_ids, window2_row_ids):
        a1 = (self.slice_windows_by_row_id(window1_row_ids) != I_MIDDLE) * 1
        a2 = (self.slice_windows_by_row_id(window2_row_ids) != I_MIDDLE) * 1
        return a1 * a2

    # Adapted from ActivitySim 1.5.1: activitysim/core/timetable.py (BSD-3-Clause).
    def individually_available(self, window_row_ids):
        return (self.slice_windows_by_row_id(window_row_ids) != I_MIDDLE) * 1

    def adjacent_window_run_length(self, window_row_ids, periods, before):
        """ActivitySim's ``_available_run_length_2``: periods next to ``period`` (before or after) whose code is not
        MIDDLE, the two padding columns counting as unavailable; int32."""
        if len(window_row_ids) != len(periods):
            raise ValueError("adjacent_window_run_length: lengths differ")
        rows = self.window_row_ix.apply_to(window_row_ids.values)
        cols = self.time_ix.apply_to(np.asarray(periods.to_numpy()))
        windows = self.windows[rows]
        n = windows.shape[1]
        available = windows != I_MIDDLE
        available[:, 0] = False
        available[:, -1] = False
        ix = np.arange(n)
        if before:
            mask = ix[None, :] < cols[:, None]
            first = np.where(~available & mask, ix[None, :], 0).max(axis=1)
            out = cols - first - 1
        else:
            mask = ix[None, :] > cols[:, None]
            first = np.where(~available & mask, ix[None, :], n).min(axis=1)
            out = first - cols - 1
        return pd.Series(out.astype(np.int32), index=window_row_ids.index)

    # Adapted from ActivitySim 1.5.1: activitysim/core/timetable.py (BSD-3-Clause).
    def adjacent_window_before(self, window_row_ids, periods):
        return self.adjacent_window_run_length(window_row_ids, periods, before=True)

    # Adapted from ActivitySim 1.5.1: activitysim/core/timetable.py (BSD-3-Clause).
    def adjacent_window_after(self, window_row_ids, periods):
        return self.adjacent_window_run_length(window_row_ids, periods, before=False)

    # Adapted from ActivitySim 1.5.1: activitysim/core/timetable.py (BSD-3-Clause).
    def window_periods_in_states(self, window_row_ids, periods, states):
        if len(window_row_ids) != len(periods):
            raise ValueError("window_periods_in_states: lengths differ")
        window = self.slice_windows_by_row_id_and_period(window_row_ids, periods)
        return pd.Series(np.isin(window, states), window_row_ids.index)

    # Adapted from ActivitySim 1.5.1: activitysim/core/timetable.py (BSD-3-Clause).
    def previous_tour_ends(self, window_row_ids, periods):
        return self.window_periods_in_states(window_row_ids, periods, [I_END, I_START_END])

    # Adapted from ActivitySim 1.5.1: activitysim/core/timetable.py (BSD-3-Clause).
    def previous_tour_begins(self, window_row_ids, periods):
        return self.window_periods_in_states(window_row_ids, periods, [I_START, I_START_END])

    def remaining_periods_available(self, window_row_ids, starts, ends):
        """ActivitySim's ``tt_remaining_periods_available``: the row's non-MIDDLE periods - 2 - the tour's inside
        periods; int64 (a Series when the ids are).  Arrays broadcast (the grid's (n, 1) rows with (1, m)
        alternatives)."""
        rows = self.window_row_ix.apply_to(np.asarray(window_row_ids))
        result = (self.windows[rows] != I_MIDDLE).sum(axis=-1).astype(np.int64) - 2
        block = np.asarray(ends, dtype=np.int64) - np.asarray(starts, dtype=np.int64) - 1
        result = result - np.where(block > 0, block, 0)
        return pd.Series(result, index=window_row_ids.index) if isinstance(window_row_ids, pd.Series) else result

    def available_grid(self, window_row_ids, tdd_alts_df):
        """``tour_available`` for every window row with every alternative of ``tdd_alts_df`` (its rows in order):
        (rows, alternatives) bool.  ActivitySim's COLLISIONS read per footprint code: a tour's START collides with a
        window's START or MIDDLE, its END with END or MIDDLE, its START_END with MIDDLE, and its MIDDLE periods with
        anything but EMPTY (windows hold only EMPTY, START, END, START_END and MIDDLE)."""
        rows = self.window_row_ix.apply_to(np.asarray(window_row_ids).astype(np.int64))
        s = self.time_ix.apply_to(tdd_alts_df.start.to_numpy().astype(np.int64))
        e = self.time_ix.apply_to(tdd_alts_df.end.to_numpy().astype(np.int64))
        w = self.windows[rows]
        busy = np.cumsum(w != I_EMPTY, axis=1, dtype=np.int32)  # periods 0..p not EMPTY
        inside = busy[:, np.maximum(e - 1, s)] - busy[:, s]  # periods s+1 .. e-1
        start = np.where(s == e, w[:, s] == I_MIDDLE, (w[:, s] == I_START) | (w[:, s] == I_MIDDLE))
        end = np.where(s == e, False, (w[:, e] == I_END) | (w[:, e] == I_MIDDLE))
        return ~(start | end | (inside > 0))

    def max_time_block_available(self, window_row_ids):
        """ActivitySim's ``_max_time_blocks_available_1``: the longest run of non-MIDDLE periods inside the padding;
        uint8."""
        rows = self.window_row_ix.apply_to(np.asarray(window_row_ids))
        inner = self.windows[rows][:, 1:-1] != I_MIDDLE
        best = np.zeros(len(rows), dtype=np.int64)
        run = np.zeros(len(rows), dtype=np.int64)
        for j in range(inner.shape[1]):
            run = np.where(inner[:, j], run + 1, 0)
            best = np.maximum(best, run)
        return pd.Series(best.astype(np.uint8), index=window_row_ids.index)
