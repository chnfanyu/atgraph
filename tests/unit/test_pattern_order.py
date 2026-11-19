"""Trip scheduling's pattern order over shards and chunks, against ActivitySim's own loop.

ActivitySim's ``run_trip_scheduling_choice`` takes the tours with stops chunk by chunk and, per chunk, sorts the
chunk's tours by id, generates their patterns, numbers them and sorts them by tour id with pandas' default sort,
which is not stable: the order of a tour's patterns follows the chunk it is in.  The runner computes the order once
for the region (``sync.pattern_order``) and hands each shard its rows.

Random tours in three shards:

* one chunk (ATGraph's own rule, ActivitySim's with chunking disabled): the order is that of the whole set;
* a first chunk of 100 tours, a second of 37, then the rest: each chunk's rows are the loop's for that chunk, with
  the chunk's own widest tour, and the step is handed each chunk's tours and patterns row for row;
* controls: what must be refused is refused, and the chunks do change the order.
"""

import numpy as np
import pandas as pd
import pytest

from atgraph.engine.run import sync
from atgraph.engine.steps import trip_scheduling_choice as step

DURATIONS = (step.MAIN, step.OB, step.IB)


def loop_rows(tours):
    """ActivitySim's loop body for one chunk: (tour id, schedule id, the three durations) in its order."""
    schedules = step.generate_schedule_alternatives(tours.sort_index()).sort_index()
    columns = [schedules.index.to_numpy(np.int64)]
    columns += [schedules[c].to_numpy(np.int64) for c in (step.SCHEDULE_ID, *DURATIONS)]
    return np.column_stack(columns)


def rows_of(frame):
    return np.column_stack([frame[c].to_numpy(np.int64) for c in ("tour_id", step.SCHEDULE_ID, *DURATIONS)])


class Case:
    def __init__(self):
        rng = np.random.default_rng(20261118)
        n = 6000
        ids = np.sort(rng.choice(10**8, n, replace=False))
        self.tours = pd.DataFrame(
            {
                "household_id": rng.integers(1, 2000, n),
                "duration": rng.integers(0, 30, n).astype(np.int8),
                step.HAS_OB: rng.random(n) < 0.45,
                step.HAS_IB: rng.random(n) < 0.45,
            },
            index=pd.Index(ids, name="tour_id"),
        )
        shard = rng.integers(0, 3, n)
        self.structures = [self.tours[shard == k] for k in range(3)]
        self.with_stops = self.tours[self.tours[step.HAS_OB] | self.tours[step.HAS_IB]]
        stops = self.with_stops.index.to_numpy()
        self.order, self.report = sync.pattern_order(self.structures)
        self.picked = rng.permutation(stops)
        self.leading = [self.picked[:100], self.picked[100:137]]
        self.chunked, self.chunk_report = sync.pattern_order(self.structures, leading=self.leading)
        self.members = [np.sort(self.leading[0]), np.sort(self.leading[1]), np.setdiff1d(stops, self.picked[:137])]
        names = {f"s{k}": self.structures[k] for k in range(3)}
        self.by_shard = dict(sync.shard_orders(self.chunked, names))
        self.one_by_shard = dict(sync.shard_orders(self.order, names))

    def choosers(self, k):
        mine = self.structures[k]
        return mine[mine[step.HAS_OB] | mine[step.HAS_IB]].sort_index()


@pytest.fixture(scope="module")
def case():
    return Case()


def test_one_chunk_is_the_loop_over_the_whole_set(case):
    assert tuple(case.order.columns) == step.ORDER_COLUMNS
    assert np.array_equal(rows_of(case.order), loop_rows(case.with_stops))
    counts = case.order.groupby("tour_id").size()
    assert case.order.width.nunique() == 1
    assert int(case.order.width.iloc[0]) == int(counts.max()) == case.report["width"]


def test_each_chunk_is_the_loop_over_that_chunk(case):
    assert tuple(case.chunked.columns) == step.ORDER_COLUMNS + (step.CHUNK,)
    for k, tour_ids in enumerate(case.members):
        part = case.chunked[case.chunked[step.CHUNK] == k]
        want = loop_rows(case.with_stops.loc[tour_ids])
        widest = int(pd.Series(want[:, 0]).value_counts().max())
        assert np.array_equal(rows_of(part), want)
        assert part.width.nunique() == 1
        assert int(part.width.iloc[0]) == widest == case.chunk_report["chunks"][k]["width"]
        assert np.array_equal(part.position.to_numpy(), part.groupby("tour_id").cumcount().to_numpy())
        assert case.chunk_report["chunks"][k]["tours"] == len(tour_ids)


def test_every_tour_with_stops_is_in_exactly_one_chunk(case):
    assert case.chunked.groupby("tour_id")[step.CHUNK].nunique().eq(1).all()
    assert np.array_equal(np.sort(case.chunked.tour_id.unique()), np.sort(case.with_stops.index.to_numpy()))


def test_the_chunks_change_the_order_and_not_the_patterns(case):
    keys = ["tour_id", *DURATIONS]
    assert (
        case.chunked.sort_values(keys)[keys].to_numpy().tolist()
        == case.order.sort_values(keys)[keys].to_numpy().tolist()
    )
    one = case.order.groupby("tour_id")[list(DURATIONS)].apply(lambda d: d.to_numpy().tolist())
    more = case.chunked.groupby("tour_id")[list(DURATIONS)].apply(lambda d: d.to_numpy().tolist())
    assert int((one != more.reindex(one.index)).sum()) > 0  # the sort is not stable: that is why the chunks matter


def test_the_shards_rows_partition_the_order(case):
    assert sum(len(rows) for rows in case.by_shard.values()) == len(case.chunked)
    for k, rows in enumerate(case.by_shard.values()):
        assert set(rows.tour_id) <= set(case.structures[k].index)


def test_the_step_gets_each_chunks_tours_and_patterns(case):
    for k in range(3):
        choosers = case.choosers(k)
        parts = step._schedules_from_order(choosers, case.by_shard[f"s{k}"])
        assert len(parts) == 3
        seen = 0
        for part, schedules, width in parts:
            chunk = int(case.chunked.loc[case.chunked.tour_id == part.index[0], step.CHUNK].iloc[0])
            whole = loop_rows(case.with_stops.loc[case.members[chunk]])
            want = whole[np.isin(whole[:, 0], part.index.to_numpy())]
            have = np.column_stack(
                [schedules.index.to_numpy(np.int64)]
                + [schedules[c].to_numpy(np.int64) for c in (step.SCHEDULE_ID, *DURATIONS)]
            )
            assert np.array_equal(have, want)
            assert width == case.chunk_report["chunks"][chunk]["width"]
            assert part.index.is_monotonic_increasing and schedules.index.is_monotonic_increasing
            seen += len(part)
        assert seen == len(choosers)


def test_one_chunk_hands_the_step_its_choosers_as_they_are(case):
    choosers = case.choosers(0)
    parts = step._schedules_from_order(choosers, case.one_by_shard["s0"])
    assert len(parts) == 1 and parts[0][0] is choosers


def test_wrong_chunks_are_refused(case):
    tours, picked = case.tours, case.picked
    no_stops = tours.index[~(tours[step.HAS_OB] | tours[step.HAS_IB])][0]
    with pytest.raises(ValueError):  # a tour without stops
        sync.pattern_order(case.structures, leading=[np.r_[picked[:5], no_stops]])
    with pytest.raises(ValueError):  # a tour in two chunks
        sync.pattern_order(case.structures, leading=[picked[:5], picked[4:9]])
    with pytest.raises(ValueError):  # a tour twice in a chunk
        sync.pattern_order(case.structures, leading=[np.r_[picked[:5], picked[0]]])


def test_wrong_rows_are_refused_by_the_step(case):
    choosers = case.choosers(0)
    rows = case.by_shard["s0"]
    first = int(rows[step.CHUNK].min())
    two_widths = rows.copy()
    row = np.flatnonzero((two_widths[step.CHUNK] == first).to_numpy())[0]
    two_widths.iloc[row, two_widths.columns.get_loc("width")] += 1
    with pytest.raises(ValueError):
        step._schedules_from_order(choosers, two_widths)
    split = rows.copy()
    other = np.flatnonzero((split[step.CHUNK] != first).to_numpy())
    tour = next(t for t in split.tour_id.to_numpy()[other] if (split.tour_id == t).sum() > 1)
    half = np.flatnonzero((split.tour_id == tour).to_numpy())
    split.iloc[half[0], split.columns.get_loc(step.CHUNK)] = first
    with pytest.raises(ValueError):  # one tour's patterns in two chunks
        step._schedules_from_order(choosers, split)
