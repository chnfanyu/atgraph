"""``table_sums.sum_tables`` (the faster twin of ``stage5.sum_tables``): the same tables -- names, order, cells and
sums by bits -- as the plain function's dense np.bincount, on made-up table files: cells repeated within a file and
across files, sums that cancel to 0.0 (left out by both), zero and non-finite values, tables only some files hold,
empty tables, keys out of range (to the plain function)."""

import numpy as np
import pytest

from atgraph.engine import speed
from atgraph.expect import replay as RUN
from atgraph.expect import stage5 as S5
from atgraph.expect import table_sums as TS


def write(path, tabs):
    RUN.save_tables(path, tabs)
    return path


def made_up(tmp_path, seed, z=23, files=5, cells=400):
    rng = np.random.default_rng(seed)
    paths = []
    for f in range(files):
        tabs = {}
        for name in ("CAR_AM", "WALK_PM", "BIKE_EA", "TAXI_MD")[: 2 + (f + seed) % 3]:
            m = rng.integers(0, cells)
            o = rng.integers(0, z, m)
            d = rng.integers(0, z, m)
            v = rng.normal(size=m) * rng.choice([1e-6, 1.0, 1e6], m)
            v[::7] = 0.0
            if f == 1 and m > 3:  # a cell added and taken away again: its sum is 0.0, left out by both
                o[:2], d[:2], v[0], v[1] = 3, 4, 2.5, -2.5
            tabs[name] = (o.astype(np.int32 if f % 2 else np.int64), d, v)
        paths.append(write(tmp_path / f"t{seed}_{f}.npz", tabs))
    return paths, z


def same(a, b):
    if list(a) != list(b):
        return False
    for n in a:
        for x, y in zip(a[n], b[n]):
            x, y = np.asarray(x), np.asarray(y)
            if x.dtype != y.dtype or x.shape != y.shape or not np.array_equal(x.view(np.uint8), y.view(np.uint8)):
                return False
    return True


@pytest.mark.parametrize("seed", range(5))
def test_the_twin_is_the_plain_function_by_bits(tmp_path, seed):
    paths, z = made_up(tmp_path, seed)
    want = S5.sum_tables.plain(paths, z)
    got = TS.sum_tables(paths, z)
    assert same(got, want) and sum(len(v[2]) for v in want.values()) > 100


def test_non_finite_values_and_one_file(tmp_path):
    tabs = {
        "CAR_AM": (
            np.array([0, 1, 1, 2, 2, 5]),
            np.array([0, 1, 1, 2, 2, 5]),
            np.array([np.inf, 1.0, -np.inf, np.nan, 3.0, -0.0]),
        )
    }
    paths = [write(tmp_path / "one.npz", tabs)]
    assert same(TS.sum_tables(paths, 6), S5.sum_tables.plain(paths, 6))


def test_empty_tables_and_no_files(tmp_path):
    empty = np.zeros(0, np.int64)
    paths = [write(tmp_path / "e.npz", {"CAR_AM": (empty, empty, np.zeros(0))})]
    assert same(TS.sum_tables(paths, 4), S5.sum_tables.plain(paths, 4))
    assert TS.sum_tables([], 4) == S5.sum_tables.plain([], 4) == {}


def test_keys_out_of_range_go_to_the_plain_function(tmp_path, monkeypatch):
    tabs = {"CAR_AM": (np.array([0, 7]), np.array([1, 2]), np.array([1.0, 2.0]))}
    paths = [write(tmp_path / "big.npz", tabs)]
    called = []
    monkeypatch.setattr(TS, "_add", lambda *a: called.append(1))
    assert same(TS.sum_tables(paths, 4), S5.sum_tables.plain(paths, 4)) and not called


def test_the_twin_is_declared_and_the_switch_takes_the_plain_function(tmp_path, monkeypatch):
    pairs = {(plain, twin) for _m, plain, twin in speed.pairs()}
    assert ("atgraph.expect.stage5.sum_tables", "atgraph.expect.table_sums.sum_tables") in pairs
    paths, z = made_up(tmp_path, 9)
    want = S5.sum_tables.plain(paths, z)
    with speed.switched("on"):
        assert same(S5.sum_tables(paths, z), want)
    called = []
    monkeypatch.setattr(TS, "_add", lambda *a: called.append(1))
    with speed.switched("off:compile"):
        assert same(S5.sum_tables(paths, z), want) and not called
