"""The groupings of the stage 3 and stage 4 inputs (``laststop._p28_by_tour``, ``twostop._by_trip``) against the
pandas groupby they replace: the same groups in the same order, each group's rows in theirs."""

import numpy as np
import pandas as pd

from atgraph.expect import laststop as L
from atgraph.expect import twostop as TS


def records(rng, n):
    tours = rng.choice(rng.integers(1, 10_000, 40), n)  # tours interleaved, in no order
    return pd.DataFrame(
        {
            "tour_id": tours,
            "outbound_duration": rng.integers(0, 30, n),
            "main_leg_duration": rng.integers(0, 30, n),
            "inbound_duration": rng.integers(0, 30, n),
            "U": rng.normal(size=n),
            "P": rng.random(n),
        }
    )


def test_28s_records_by_tour_are_the_groupby():
    rng = np.random.default_rng(0)
    for n in (0, 1, 7, 300):
        joint = records(rng, n)
        got = L._p28_by_tour(joint)
        want = {
            int(t): tuple(g[c].to_numpy(dt) for c, dt in zip(joint.columns[1:], [np.int64] * 3 + [np.float64] * 2))
            for t, g in joint.groupby("tour_id", sort=False)
        }
        assert list(got) == list(want)
        for t in want:
            for a, b in zip(got[t], want[t]):
                assert a.dtype == b.dtype and np.array_equal(a, b)
                assert a.base is None  # each tour's arrays its own


def test_the_counterfactual_rows_by_trip_are_the_groupby():
    rng = np.random.default_rng(1)
    for n in (0, 1, 50):
        trips = rng.choice([11, 5, 7, 300], n)
        cf = pd.DataFrame(
            {
                "trip_id": trips,
                "origin": rng.integers(1, 99, n),
                "ids": [rng.integers(1, 99, rng.integers(1, 5)) for _ in range(n)],
                "P": [rng.random(3) for _ in range(n)],
            }
        )
        got = TS._by_trip(cf)
        want = [(int(t), g) for t, g in cf.groupby("trip_id", sort=False)]
        assert [t for t, _ in got] == [t for t, _ in want]
        for (_, (origins, ids, P)), (_, g) in zip(got, want):
            assert np.array_equal(origins, g["origin"].to_numpy())
            assert all(np.array_equal(a, b) for a, b in zip(ids, g["ids"]))
            assert all(np.array_equal(a, b) for a, b in zip(P, g["P"]))
