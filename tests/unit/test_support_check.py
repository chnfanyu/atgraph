"""The support check of stage5's fast run (``stage5.support_check``, ``stage5.support_failure``): the method's
assumption -- after #19 no step reads another tour's mode -- read from the first shard's worlds as the checks run
makes them, the rows and totals checks."""

import numpy as np

from atgraph.expect import replay as RUN
from atgraph.expect import stage5 as S5


def _tables(cells):
    """{table: (origins, destinations, values)} from {table: [(o, d, v), ...]}."""
    return {
        n: tuple(np.array(c, dtype=t) for c, t in zip(zip(*rows), (np.int64, np.int64, np.float64)))
        for n, rows in cells.items()
    }


def _shard(tmp_path, worlds, reference):
    out, shard = tmp_path / "atgraph", "shard_01"
    d = S5.shard_dir(out, shard)
    (d / "worlds_support").mkdir(parents=True)
    for (k, j), cells in worlds.items():
        RUN.save_tables(d / "worlds_support" / f"p_{k}_{j}.npz", _tables(cells))
    RUN.save_tables(d / "tables_stage4_support.npz", _tables(reference))
    return out, shard


def _record(k, j, trips=10, choices=0, floats=()):
    return dict(
        k=k,
        j=j,
        written=True,
        r4_tours=3,
        r4_trips=trips,
        r4_trips_differ=choices + len(floats),
        r4_choices_differ=choices,
        r4_float_columns=list(floats),
        r4_float_max_relative=1e-16 if floats else 0.0,
        seconds=1.0,
    )


def test_a_model_inside_the_method_passes(tmp_path):
    worlds = {(1, 1): {"auto": [(0, 1, 2.0), (1, 1, 0.5)]}, (2, 1): {"auto": [(0, 1, 1.0)], "walk": [(1, 0, 3.0)]}}
    reference = {"auto": [(0, 1, 3.0), (1, 1, 0.5)], "walk": [(1, 0, 3.0)]}
    out, shard = _shard(tmp_path, worlds, reference)
    check = S5.support_check(out, shard, [_record(1, 1), _record(2, 1, floats=("destination_logsum",))], 2)
    assert check["worlds"] == 2 and check["r4_trips"] == 20 and check["r4_choices_differ"] == 0
    assert check["r2"]["max_abs_difference"] == 0.0 and check["r2"]["largest_cell"] == 3.0
    assert check["r4_float_columns"] == ["destination_logsum"]
    assert S5.support_failure(check) is None


def test_a_choice_that_moves_with_the_other_tours_fails(tmp_path):
    out, shard = _shard(tmp_path, {(1, 1): {"auto": [(0, 1, 1.0)]}}, {"auto": [(0, 1, 1.0)]})
    check = S5.support_check(out, shard, [_record(1, 1, trips=40, choices=2)], 2)
    why = S5.support_failure(check)
    assert why is not None and "2 of 40 trips" in why


def test_tables_beyond_the_line_fail(tmp_path):
    out, shard = _shard(tmp_path, {(1, 1): {"auto": [(0, 1, 1.0 + 1e-8)]}}, {"auto": [(0, 1, 1.0)]})
    check = S5.support_check(out, shard, [_record(1, 1)], 2)
    assert check["r2"]["relative"] > S5.SUPPORT_LINE
    assert "of the largest cell" in S5.support_failure(check)


def test_tables_within_the_line_pass(tmp_path):
    out, shard = _shard(tmp_path, {(1, 1): {"auto": [(0, 1, 1.0 + 1e-12)]}}, {"auto": [(0, 1, 1.0)]})
    check = S5.support_check(out, shard, [_record(1, 1)], 2)
    assert 0 < check["r2"]["relative"] <= S5.SUPPORT_LINE and S5.support_failure(check) is None


def _shard6(tmp_path, passes, reference):
    out, shard = tmp_path / "atgraph", "shard_01"
    d = S5.shard_dir(out, shard)
    (d / "worlds_support").mkdir(parents=True)
    for (k, j, f), cells in passes.items():
        RUN.save_tables(d / "worlds_support" / f"p_{k}_{j}_{f}.npz", _tables(cells))
    RUN.save_tables(d / "tables_stage3_support.npz", _tables(reference))
    return out, shard


def _record6(k, j, f, choices=0, nested=0):
    return dict(_record(k, j, choices=choices), f=f, nested_stops=7, nested_stops_differ=nested)


def test_stage6_inside_the_method_passes(tmp_path):
    from atgraph.expect import stage6 as S6

    passes = {(1, 1, 1): {"auto": [(0, 1, 2.0)]}, (1, 1, 2): {"auto": [(0, 1, 1.0)]}}
    out, shard = _shard6(tmp_path, passes, {"auto": [(0, 1, 3.0)]})
    check = S6.support_check(out, shard, [_record6(1, 1, 1), _record6(1, 1, 2)], 2)
    assert check["passes"] == 2 and check["worlds"] == 1 and check["nested_stops"] == 14
    assert check["r2"]["cells_beyond"] == 0 and S6.support_failure(check) is None


def test_stage6_a_stop_that_moves_with_the_other_tours_fails(tmp_path):
    from atgraph.expect import stage6 as S6

    out, shard = _shard6(tmp_path, {(1, 1, 1): {"auto": [(0, 1, 1.0)]}}, {"auto": [(0, 1, 1.0)]})
    check = S6.support_check(out, shard, [_record6(1, 1, 1, nested=1)], 2)
    assert "1 of 7 stops" in S6.support_failure(check)
    check = S6.support_check(out, shard, [_record6(1, 1, 1, choices=3)], 2)
    assert "3 of 10 trips" in S6.support_failure(check)


def test_stage6_a_cell_beyond_the_line_fails(tmp_path):
    from atgraph.expect import stage6 as S6

    out, shard = _shard6(tmp_path, {(1, 1, 1): {"auto": [(0, 1, 1.0 + 1e-8)]}}, {"auto": [(0, 1, 1.0)]})
    check = S6.support_check(out, shard, [_record6(1, 1, 1)], 2)
    assert check["r2"]["cells_beyond"] == 1 and "cells" in S6.support_failure(check)
