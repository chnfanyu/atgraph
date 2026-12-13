"""The expected tables' cells (``atgraph.expect.cells._cells``): every cell's sum is the additions of its terms in
the rows' order from 0.0 -- compared with a dictionary filled the same way -- whatever size the hash starts with.
And its faster twin, the cells with one look-up for a block's auto modes (``atgraph.expect.cell_pairs``): the keys
and, by bits, the sums of the plain function and of the dictionary -- whatever the hashes' sizes, with parking
options on either end, modes without tables, periods no table counts, weights of zero."""

import numpy as np
import pytest

from atgraph.engine import speed
from atgraph.expect import cell_pairs as CP
from atgraph.expect import cells as C


def case(seed, z=23, npos=40, rows=300, periods=5, modes=6):
    """A shard's arrays as ``cells.tables`` hands them to the kernel, of small sizes and every kind of row."""
    rng = np.random.default_rng(seed)
    pos = rng.integers(0, npos, rows)
    kk = rng.integers(0, periods, rows)
    jj = np.where(rng.random(rows) < 0.5, rng.integers(0, periods, rows), -1)
    prev = rng.integers(0, npos, rows)
    w = rng.random(rows) * 3
    key = pos * periods + kk
    order = np.argsort(key, kind="stable").astype(np.int64)
    ks = key[order]
    starts = np.r_[0, np.flatnonzero(ks[1:] != ks[:-1]) + 1, len(ks)].astype(np.int64)
    P30 = np.where(rng.random((npos, periods, modes)) < 0.25, 0.0, rng.random((npos, periods, modes)))
    counts = rng.integers(0, 4, npos)
    park_ptr = np.r_[0, np.cumsum(counts)].astype(np.int64)
    park_zone = rng.integers(0, z, park_ptr[-1])
    park_p = rng.random(park_ptr[-1]) * 0.3
    has_park = (counts > 0) & (rng.random(npos) < 0.7)
    return dict(
        order=order,
        starts=starts,
        pos=pos.astype(np.int64),
        prev=prev.astype(np.int64),
        jj=jj.astype(np.int64),
        kk=kk.astype(np.int64),
        w=w,
        P30=P30,
        origin=rng.integers(0, z, npos),
        dest=rng.integers(0, z, npos),
        part=rng.integers(1, 4, npos),
        has_park=has_park,
        park_ptr=park_ptr,
        park_zone=park_zone.astype(np.int64),
        park_p=park_p,
        is_auto=np.array([True, True, False, True, False, False][:modes]),
        in_matrix=np.array([True, True, True, False, True, True][:modes]),
        occ=np.array([1.0, 2.0, 0.0, 3.5, 1.0, 0.0][:modes]),
        covers=rng.random((3, periods)) < 0.6,
        z=z,
    )


def by_dictionary(a):
    """The kernel's loops with a dictionary for the hash: {key: sum}, every sum from 0.0 in the order of the terms."""
    out = {}
    z, P30, ntp = a["z"], a["P30"], a["covers"].shape[0]
    auto = np.flatnonzero(a["is_auto"])
    for g in range(len(a["starts"]) - 1):
        lo, hi = a["starts"][g], a["starts"][g + 1]
        r0 = a["order"][lo]
        p, k = a["pos"][r0], a["kk"][r0]
        o_trip = a["origin"][p]
        A, wsum = {}, 0.0
        for i in range(lo, hi):
            r = a["order"][i]
            wr = a["w"][r]
            wsum += wr
            if a["jj"][r] >= 0:
                q0, j = a["prev"][r], a["jj"][r]
                pa = 0.0
                for c, col in enumerate(auto):
                    pa = P30[q0, j, col] if c == 0 else pa + P30[q0, j, col]
                s0, s1 = a["park_ptr"][q0], a["park_ptr"][q0 + 1]
                tot = 0.0
                for t in range(s0, s1):
                    tot = tot + pa * a["park_p"][t]
                rest = 1.0 - tot
                matched = False
                for t in range(s0, s1):
                    zo = a["park_zone"][t]
                    q = pa * a["park_p"][t]
                    if zo == o_trip and rest != 0.0:
                        q = q + rest
                        matched = True
                    A[zo] = A.get(zo, 0.0) + wr * q
                if rest != 0.0 and not matched:
                    A[o_trip] = A.get(o_trip, 0.0) + wr * rest
            else:
                A[o_trip] = A.get(o_trip, 0.0) + wr
        d0, d1 = a["park_ptr"][p], a["park_ptr"][p + 1]
        for col in range(P30.shape[2]):
            pe = P30[p, k, col]
            if not a["in_matrix"][col] or not pe > 0:
                continue
            s = pe * (a["part"][p] / a["occ"][col] if a["occ"][col] > 0 else a["part"][p] * 1.0)
            for tp in range(ntp):
                if not a["covers"][tp, k]:
                    continue
                base = (col * ntp + tp) * z * z
                if a["is_auto"][col]:
                    for oz, value in A.items():  # in the order the zones were first met
                        av = s * value
                        if a["has_park"][p]:
                            for t in range(d0, d1):
                                key = base + oz * z + a["park_zone"][t]
                                out[key] = out.get(key, 0.0) + av * a["park_p"][t]
                        else:
                            key = base + oz * z + a["dest"][p]
                            out[key] = out.get(key, 0.0) + av
                else:
                    key = base + o_trip * z + a["dest"][p]
                    out[key] = out.get(key, 0.0) + s * wsum
    keys = np.array(sorted(out), dtype=np.int64)
    return keys, np.array([out[int(k)] for k in keys], dtype=np.float64)


NAMES = (
    "order", "starts", "pos", "prev", "jj", "kk", "w", "P30", "origin", "dest", "part", "has_park", "park_ptr",
    "park_zone", "park_p", "is_auto", "in_matrix", "occ", "covers", "z",
)  # fmt: skip


def args(a):
    a = dict(a, origin=a["origin"].astype(np.int64), dest=a["dest"].astype(np.int64), part=a["part"].astype(np.int64))
    return tuple(a[name] for name in NAMES)


def same(got, want):
    return (
        np.array_equal(got[0], want[0])
        and got[1].dtype == np.float64
        and np.array_equal(got[1].view(np.int64), want[1].view(np.int64))
    )


@pytest.mark.parametrize("seed", range(4))
def test_every_cell_is_its_terms_added_in_the_rows_order(seed):
    a = case(seed)
    want = by_dictionary(a)
    assert len(want[0]) > 200
    for cap_bits in (None, 22, 12, 9, 4, 1):  # room for all; then filled again with twice the slots, once and often
        got = C._cells.plain(*args(a), cap_bits)
        assert got[2] == 0 and same(got, want), cap_bits


def test_the_kernel_stops_before_a_new_cell_would_take_the_hash_past_half_full():
    a = case(11, z=40, npos=120, rows=2500)
    for cap_bits in (1, 3, 8):
        keys, vals, used, nused, bad = C._accumulate(*args(a), cap_bits)
        assert nused == -1 and len(keys) == 1 << cap_bits and int(used.sum()) * 2 <= len(keys)  # a slot stays free
    keys, vals, used, nused, bad = C._accumulate(*args(a), 20)
    assert nused == int(used.sum()) > 1000 and bad == 0


def test_the_plain_function_remembers_the_last_table_s_size():
    a = case(13, z=60, npos=200, rows=5000)
    cells = len(C._cells.plain(*args(a))[0])
    assert C._LAST_CELLS[0] == cells > 500


@pytest.mark.parametrize("seed", range(6))
def test_the_cells_are_the_plain_function_s_and_the_dictionary_s_by_bits(seed):
    a = case(seed)
    want = by_dictionary(a)
    assert len(want[0]) > 200
    plain = C._cells.plain(*args(a))
    assert plain[2] == 0 and same(plain, want)
    for cap_bits in (None, 20, 9, 4, 1):  # the process's sizes; room for all; doubled where it is, once and often
        got = CP.cells(*args(a), cap_bits)
        assert got[2] == 0 and same(got, want), cap_bits


@pytest.mark.parametrize(
    "shape",
    [
        dict(z=7, npos=30, rows=2000),  # few zones: every pair many times
        dict(z=300, npos=400, rows=6000),  # many pairs, few terms each
        dict(z=40, npos=25, rows=4000, modes=3),  # two auto modes and one other
        dict(z=40, npos=60, rows=1500, periods=2),
    ],
)
def test_the_shapes_of_a_table(shape):
    a = case(21, **shape)
    want = by_dictionary(a)
    assert same(C._cells.plain(*args(a)), want)
    for cap_bits in (None, 3):
        assert same(CP.cells(*args(a), cap_bits), want), (shape, cap_bits)


def test_parking_on_every_trip_and_on_none():
    a = case(5, z=30, npos=50, rows=3000)
    every = dict(a, has_park=np.diff(a["park_ptr"]) > 0)
    none = dict(a, has_park=np.zeros_like(a["has_park"]), jj=np.full_like(a["jj"], -1))
    for b in (every, none):
        want = by_dictionary(b)
        assert len(want[0]) > 100 and same(CP.cells(*args(b), 5), want) and same(C._cells.plain(*args(b)), want)


def test_the_same_parking_zone_twice_adds_twice_in_its_order():
    a = case(8, z=12, npos=30, rows=1500)
    a["park_zone"] = (a["park_zone"] % 3).astype(np.int64)  # a trip's options often name one zone twice
    want = by_dictionary(a)
    assert same(CP.cells(*args(a), 6), want) and same(C._cells.plain(*args(a)), want)


def test_a_zero_term_still_makes_its_cell():
    a = case(3)
    a["w"] = np.where(np.arange(len(a["w"])) % 3 == 0, 0.0, a["w"])
    a["park_p"] = np.where(np.arange(len(a["park_p"])) % 4 == 0, 0.0, a["park_p"])
    want = by_dictionary(a)
    got = CP.cells(*args(a), 8)
    assert same(got, want) and (got[1] == 0.0).any()
    a["w"] = np.zeros_like(a["w"])  # every sum a zero: the cells are there all the same
    want = by_dictionary(a)
    got = CP.cells(*args(a), 8)
    assert len(want[0]) > 200 and same(got, want) and not got[1].any()


def test_only_auto_modes_only_other_modes_and_no_mode_with_tables():
    a = case(4)
    for is_auto, in_matrix in (
        (np.ones(6, bool), np.ones(6, bool)),
        (np.zeros(6, bool), np.ones(6, bool)),
        (a["is_auto"], np.zeros(6, bool)),
        (np.ones(6, bool), np.array([False, False, True, False, False, False])),
    ):
        b = dict(a, is_auto=is_auto, in_matrix=in_matrix)
        want = by_dictionary(b)
        assert same(CP.cells(*args(b), 7), want) and same(C._cells.plain(*args(b)), want)
    assert len(by_dictionary(dict(a, in_matrix=np.zeros(6, bool)))[0]) == 0


def test_no_rows_no_cells():
    a = case(2)
    empty = np.zeros(0, np.int64)
    b = dict(a, order=empty, starts=np.zeros(1, np.int64), pos=empty, prev=empty, jj=empty, kk=empty, w=np.zeros(0))
    for got in (CP.cells(*args(b)), C._cells.plain(*args(b))):
        assert len(got[0]) == 0 and len(got[1]) == 0 and got[2] == 0


def test_probabilities_that_are_not_finite_are_counted_alike():
    a = case(6)
    a["P30"] = a["P30"].copy()
    a["P30"][::3, 1, 0] = np.nan
    a["P30"][1::4, 2, 4] = np.inf
    plain = C._cells.plain(*args(a))
    got = CP.cells(*args(a), 6)
    assert plain[2] > 0 and got[2] == plain[2]
    assert np.array_equal(got[0], plain[0]) and np.array_equal(got[1].view(np.int64), plain[1].view(np.int64))


def test_sums_that_are_not_finite_keep_their_bits():
    a = case(9)
    a["w"] = a["w"].copy()
    a["w"][::17] = np.inf
    a["park_p"] = a["park_p"].copy()
    a["park_p"][::5] = -a["park_p"][::5]  # terms of either sign: sums that depend on the order
    plain = C._cells.plain(*args(a))
    got = CP.cells(*args(a), 5)
    assert not np.isfinite(plain[1]).all()
    assert np.array_equal(got[0], plain[0]) and np.array_equal(got[1].view(np.int64), plain[1].view(np.int64))


def test_more_auto_modes_than_a_mark_has_bits_go_to_the_plain_function(monkeypatch):
    a = case(1, modes=6)
    modes = CP.MODES + 3
    rng = np.random.default_rng(0)
    P30 = np.where(rng.random(a["P30"].shape[:2] + (modes,)) < 0.5, 0.0, rng.random(a["P30"].shape[:2] + (modes,)))
    b = dict(a, P30=P30, is_auto=np.ones(modes, bool), in_matrix=np.ones(modes, bool), occ=np.ones(modes))
    want = C._cells.plain(*args(b))
    called = []
    monkeypatch.setattr(CP, "_fill", lambda *x: called.append(1))
    assert same(CP.cells(*args(b)), want) and not called


def test_the_sizes_follow_the_last_table():
    a = case(13, z=60, npos=200, rows=5000)
    CP.cells(*args(a))
    pairs, others = CP._LAST
    assert pairs > 500 and others > 100
    want = by_dictionary(a)
    assert same(CP.cells(*args(a)), want)  # sized to the table before it
    CP._LAST[:] = [0, 0]
    assert same(CP.cells(*args(a)), want)  # from the least size


def test_a_hash_grown_keeps_every_slot_as_it_is():
    rng = np.random.default_rng(3)
    width, bits = 5, 4
    rf = np.zeros((1 << bits) * width)
    ri = rf.view(np.int64)
    keys = rng.choice(10**9, 7, replace=False) + 1
    for key1 in keys:
        sb = CP._find(ri, key1, 64 - bits, (1 << bits) - 1, width) * width
        ri[sb] = key1
        ri[sb + 1] = rng.integers(1, 8)
        rf[sb + 2 : sb + width] = rng.normal(size=width - 2)
    rf2 = CP._grown(rf, width, bits + 3)
    ri2 = rf2.view(np.int64)
    assert len(rf2) == (1 << (bits + 3)) * width and (ri2[::width] != 0).sum() == len(keys)
    for key1 in keys:
        sb = CP._find(ri, key1, 64 - bits, (1 << bits) - 1, width) * width
        sb2 = CP._find(ri2, key1, 64 - bits - 3, (1 << (bits + 3)) - 1, width) * width
        assert np.array_equal(ri[sb : sb + width], ri2[sb2 : sb2 + width])


@pytest.mark.parametrize(
    "n, top",
    [
        (0, 10),
        (1, 10),
        (2, 3),
        (17, 40),
        (1000, 2047),
        (1000, 2048),
        (5000, 2**22),
        (60000, 2**33),
        (3000, 2**44),
        (3000, 2**55),
        (3000, 2**62),
        (3000, 2**63 - 1),
    ],
)
def test_the_cells_in_order_by_counting_are_numpy_s_sort(n, top):
    rng = np.random.default_rng(n + 7)
    keys = np.unique(rng.integers(0, top, 2 * n + 4))[:n] if n else np.zeros(0, np.int64)
    rng.shuffle(keys)
    keys = keys.astype(np.int64)
    vals = rng.normal(size=len(keys))
    if len(vals) > 3:
        vals[:3] = [np.nan, -0.0, np.inf]
    k, v, ordered = CP._in_order(keys, vals)
    o = np.argsort(keys)
    assert ordered and k.dtype == np.int64 and v.dtype == np.float64
    assert np.array_equal(k, keys[o]) and np.array_equal(v.view(np.int64), vals[o].view(np.int64))
    if len(keys) > 2:  # at the top of the range, and far from zero
        far = keys - keys.min() + (2**63 - 1 - (keys.max() - keys.min()))
        k, v, ordered = CP._in_order(far, vals)
        assert ordered and np.array_equal(k, far[o]) and np.array_equal(v.view(np.int64), vals[o].view(np.int64))


def test_a_negative_key_is_left_to_the_caller_s_sort():
    keys = np.array([5, -1, 3], np.int64)
    vals = np.array([1.0, 2.0, 3.0])
    k, v, ordered = CP._in_order(keys, vals)
    assert not ordered and np.array_equal(k, keys) and np.array_equal(v, vals)


def test_an_empty_hash_is_zeros_whatever_its_size():
    for slots, width in ((1, 2), (4096, 8), (1 << 20, 8)):  # the last one is 64 MB: above NumPy's large-page size
        rf = CP._hash(slots, width)
        assert rf.dtype == np.float64 and rf.shape == (slots * width,) and not rf.view(np.int64).any()


def test_the_twin_is_declared_and_the_switch_takes_the_plain_function(monkeypatch):
    pairs = {(plain, twin) for _mechanism, plain, twin in speed.pairs()}
    assert ("atgraph.expect.cells._cells", "atgraph.expect.cell_pairs.cells") in pairs
    assert ("batch", "atgraph.expect.cells._cells", "atgraph.expect.cell_pairs.cells") in speed.pairs()
    a = case(7)
    want = by_dictionary(a)
    with speed.switched("on"):
        assert same(C._cells(*args(a)), want)
    calls = []
    monkeypatch.setattr(CP, "_fill", lambda *x: calls.append(1))
    with speed.switched("off:batch"):
        assert same(C._cells(*args(a)), want) and not calls
    with speed.switched("off"):
        assert same(C._cells(*args(a)), want) and not calls
