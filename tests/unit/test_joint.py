"""The joint pass's helpers (``atgraph.expect.joint``) on small synthetic tables: which configurations a set of copies
can make, a configuration's trips, and #28's frame split by tour.  The joint pass itself is compared with the passes
on the 36-zone example (``atgraph verify``) and its compiled twin with its plain code row by row."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from test_copies import M, stop_frequency, top_copy_trips

from atgraph.engine.run import state as S
from atgraph.expect import copies as CP
from atgraph.expect import joint as J

SHAPES = [(o, i) for o in range(4) for i in range(4)]


def copies_of(top_trips, ss, top=3):
    out = []
    for s in ss:
        trips = CP.cut_trips(top_trips, s, top)
        out.append(SimpleNamespace(s=s, state=S.EngineState({"trips": trips}, "x", 0, [], {})))
    return out


def test_the_configurations_two_copies_make():
    d = CP.Diagonal.of(stop_frequency(SHAPES))
    cs = copies_of(top_copy_trips(3), [0, 1])
    assert J.available(d, cs) == ["0out_0in", "0out_1in", "1out_0in", "1out_1in"]
    assert len(J.available(d, copies_of(top_copy_trips(3), [0, 1, 2, 3]))) == 16


def test_a_configuration_is_one_copy_s_outbound_legs_and_another_s_inbound_legs():
    cs = copies_of(top_copy_trips(3), [1, 3])
    t = J.config_trips(cs, 1, 3, M, lambda x: np.asarray(x, np.int64) * 16 + 5)
    for tour in (10, 11):
        new = tour * 16 + 5
        mine = t[t["tour_id"] == new]
        assert list(mine["outbound"]) == [True] * 2 + [False] * 4  # copy 1's two trips out, copy 3's four back
        assert list(mine["trip_num"]) == [1, 2, 1, 2, 3, 4]
        offsets = np.asarray(mine.index) - new * 2 * M
        assert list(offsets) == [1, 2, M + 1, M + 2, M + 3, M + 4]  # the canonical ids follow the new tour id
    assert t.index.is_monotonic_increasing


def test_28_s_frame_by_tour_keeps_each_tour_s_rows_in_order():
    frame = pd.DataFrame(
        {
            "tour_id": [7, 7, 7, 3, 3],
            "outbound_duration": [0, 1, 2, 0, 0],
            "main_leg_duration": [5, 4, 3, 6, 6],
            "inbound_duration": [0, 0, 0, 0, 1],
            "U": [0.1, 0.2, 0.3, 0.4, 0.5],
            "P": [0.2, 0.3, 0.5, 0.6, 0.4],
        }
    )
    got = J.by_tour(frame)
    assert [t for t, _ in got] == [7, 3]  # the order the tours first come
    d_ob, main, d_ib, U, P = got[0][1]
    assert list(d_ob) == [0, 1, 2] and list(main) == [5, 4, 3] and U.dtype == np.float64 and d_ob.dtype == np.int64
    assert J.by_tour(frame.iloc[:0]) == []
    with pytest.raises(ValueError, match="not together"):
        J.by_tour(frame.iloc[[0, 3, 1, 4, 2]])
