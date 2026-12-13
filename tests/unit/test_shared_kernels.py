"""The faster twins of the helpers both levels' per-tour code calls (``laststop._by_law``, ``_emit_many``,
``_unique_rows``, ``joint.p28_pairs``, ``cells._stable_order``, ``cells.zone_positions``) against their plain code, bit
for bit, on small synthetic inputs; and ``joint``'s sums of tables by a one-dimensional cell key against the
two-column ``np.unique`` and ``np.add.at`` they replace.  The whole of Stage 6 with and without the twins is compared
on the 36-zone example (every table file the same bytes)."""

import numpy as np
import pytest

from atgraph.engine import speed
from atgraph.expect import cells as C
from atgraph.expect import joint as J
from atgraph.expect import laststop as L
from atgraph.expect import tour_rows as R


def same(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    if a.dtype.kind == "f":
        return np.array_equal(a.view(np.int64), b.view(np.int64))
    return np.array_equal(a, b)


@pytest.mark.parametrize("seed", range(6))
def test_the_sums_by_law_are_np_add_at_s(seed):
    rng = np.random.default_rng(seed)
    for _ in range(20):
        X, A = int(rng.integers(1, 9)), int(rng.integers(1, 60))
        U = int(rng.integers(1, A + 1))
        q = rng.random((X, A)) * 10.0 ** rng.integers(-6, 3, (X, A))
        q[rng.random((X, A)) < 0.2] = 0.0
        inverse = rng.integers(0, U, A).astype(np.int64)
        got, plain = R.by_law(q, inverse, U), L._by_law.plain(q, inverse, U)
        assert same(got, plain) and got.strides == plain.strides


def test_a_law_index_out_of_its_range_goes_to_the_plain_code():
    q = np.ones((2, 3))
    with pytest.raises(IndexError):
        R.by_law(q, np.array([0, 1, 3], dtype=np.int64), 3)
    assert same(R.by_law(q, np.array([0, 1, 1]), 2), L._by_law.plain(q, np.array([0, 1, 1]), 2))  # not int64


@pytest.mark.parametrize("seed", range(6))
def test_the_rows_emitted_are_the_plain_code_s(seed):
    rng = np.random.default_rng(10 + seed)
    for K in (1, 3, 5):
        X = int(rng.integers(0, 12))
        me = rng.integers(0, 50, X).astype(np.int64)
        pv = rng.integers(-1, 50, X).astype(np.int64)
        singles = rng.random((X, K)) * (rng.random((X, K)) < 0.6)
        pairs = rng.random((X, K * K)) * (rng.random((X, K * K)) < 0.4)
        carry = rng.random(X) < 0.5
        w = rng.random(X) * 3
        got, plain = [], []
        R.emit_many(got, me, pv, singles, pairs, carry, w)
        L._emit_many.plain(plain, me, pv, singles, pairs, carry, w)
        assert len(got) == len(plain) == 1
        assert all(same(a, b) for a, b in zip(got[0], plain[0]))


def test_rows_of_another_dtype_go_to_the_plain_code():
    out = []
    R.emit_many(
        out, np.array([1, 2]), np.array([-1, 0]), np.ones((2, 2)), np.ones((2, 4)), np.array([1, 0]), np.ones(2)
    )
    plain = []
    L._emit_many.plain(
        plain, np.array([1, 2]), np.array([-1, 0]), np.ones((2, 2)), np.ones((2, 4)), np.array([1, 0]), np.ones(2)
    )
    assert all(same(a, b) for a, b in zip(out[0], plain[0]))


@pytest.mark.parametrize("seed", range(6))
def test_the_distinct_rows_are_np_unique_s(seed):
    rng = np.random.default_rng(20 + seed)
    for _ in range(20):
        n, c = int(rng.integers(1, 200)), int(rng.integers(1, 5))
        keys = rng.integers(-3, int(rng.integers(1, 40)), (n, c)).astype(np.int64)
        values, inverse = R.unique_rows(keys)
        rv, ri = np.unique(keys, axis=0, return_inverse=True)
        assert same(values, rv) and same(inverse, ri.reshape(-1))
        pv, pi = L._unique_rows.plain(keys)
        assert same(values, pv) and same(inverse, pi)


def test_rows_too_wide_to_pack_are_np_unique_s():
    keys = np.array([[0, -(2**40)], [2**40, 0], [0, -(2**40)], [5, 2**40]], dtype=np.int64)
    values, inverse = R.unique_rows(keys)
    rv, ri = np.unique(keys, axis=0, return_inverse=True)
    assert same(values, rv) and same(inverse, ri.reshape(-1))


def test_the_softmax_of_28_by_pairs_is_the_plain_lines():
    rng = np.random.default_rng(30)
    for A in (2, 5, 17, 200):
        U = rng.normal(size=A) * 3
        c = rng.normal(size=A)
        f = rng.random((3, 7)) * 40
        assert same(R.p28_pairs(U, c, f, 9.5), J.p28_pairs.plain(U, c, f, 9.5))
        with speed.switched("on"):
            assert same(J.p28_pairs(U, c, f, 9.5), J.p28_pairs.plain(U, c, f, 9.5))


@pytest.mark.parametrize("seed", range(6))
def test_the_counting_order_is_the_stable_sort_s(seed):
    rng = np.random.default_rng(40 + seed)
    for n in (1, 2, 17, 1000):
        top = int(rng.choice([1, 7, 300, 2**26 - 1]))
        key = rng.integers(0, top + 1, n).astype(np.int64)
        got = R.stable_order(key)
        assert same(got, np.argsort(key, kind="stable").astype(np.int64))
        assert same(got, C._stable_order.plain(key))


def test_keys_outside_the_counting_range_are_sorted_by_the_plain_code():
    for key in (np.array([3, -1, 3, 0]), np.array([2**26, 1, 2**26]), np.array([3, 1, 3], dtype=np.int32)):
        assert same(R.stable_order(np.asarray(key)), np.argsort(key, kind="stable").astype(np.int64))


def test_the_zone_positions_kept_are_the_plain_code_s_and_handed_out_again():
    zones = np.array([40, 10, 30, 20], dtype=np.int64)
    ids = np.array([20, 20, 40, 10, 30], dtype=np.int64)
    with speed.switched("on"):
        first = C.zone_positions(zones, ids)
        assert same(first, C.zone_positions.plain(zones, ids))
        assert C.zone_positions(zones, ids) is first  # the same arrays: the result kept
        other = ids.copy()
        again = C.zone_positions(zones, other)  # equal values, another array: computed
        assert again is not first and same(again, first)
        for _ in range(4):  # more pairs than are kept: the store emptied, the results still right
            more = np.array([10, 30], dtype=np.int64)
            assert same(C.zone_positions(zones, more), np.array([1, 2]))
        with pytest.raises(ValueError):
            C.zone_positions(zones, np.array([10, 50], dtype=np.int64))
    with speed.switched("off"):
        assert C.zone_positions(zones, ids) is not first and same(C.zone_positions(zones, ids), first)


def two_column_sum(parts):
    """The sums the one-dimensional key replaced: ``np.unique`` of the (origin, destination) rows and np.add.at."""
    out = {}
    for n in sorted({n for t in parts for n in t}):
        o = np.concatenate([np.asarray(t[n][0], np.int64) for t in parts if n in t])
        d = np.concatenate([np.asarray(t[n][1], np.int64) for t in parts if n in t])
        v = np.concatenate([np.asarray(t[n][2], np.float64) for t in parts if n in t])
        if not len(v):
            continue
        cells, inverse = np.unique(np.stack([o, d], axis=1), axis=0, return_inverse=True)
        total = np.zeros(len(cells))
        np.add.at(total, inverse.reshape(-1), v)
        out[n] = (cells[:, 0].copy(), cells[:, 1].copy(), total)
    return out


def tables_same(a, b):
    return sorted(a) == sorted(b) and all(same(x, y) for n in a for x, y in zip(a[n], b[n]))


def random_parts(rng, zones, names=("auto_am", "bike_md", "walk_pm")):
    parts = []
    for _ in range(int(rng.integers(1, 6))):
        part = {}
        for n in names:
            if rng.random() < 0.25:
                continue
            m = int(rng.integers(0, 40))
            v = rng.random(m) * 10.0 ** rng.integers(-12, 2, m)
            v[rng.random(m) < 0.1] = -0.0
            part[n] = (rng.integers(0, zones, m), rng.integers(0, zones, m), v)
        parts.append(part)
    return parts


@pytest.mark.parametrize("seed", range(8))
def test_tables_summed_by_one_key_are_the_two_column_sums(seed):
    rng = np.random.default_rng(50 + seed)
    for zones in (3, 50, 2**31):
        parts = random_parts(rng, zones)
        assert tables_same(J.merge_tables_world(parts), two_column_sum(parts))
        merged = J.merge_tables(parts)
        if len(parts) == 1:
            assert merged is parts[0]
        else:
            assert tables_same(merged, two_column_sum(parts))


def test_positions_beyond_the_key_are_summed_by_the_two_columns():
    v = np.array([1.0, 2.0, 0.5, -0.0])
    parts = [
        {"t": (np.array([2**31, 0]), np.array([1, 2**32]), v[:2])},
        {"t": (np.array([-1, 0]), np.array([1, 2**32]), v[2:])},
    ]
    assert tables_same(J.merge_tables(parts), two_column_sum(parts))
    assert tables_same(J.merge_tables_world(parts[:1]), two_column_sum(parts[:1]))


@pytest.mark.parametrize("seed", range(6))
def test_the_cells_where_the_legs_meet_are_np_add_reduceat_s(seed):
    """Stage 6's inbound first trip: the kept alternatives summed by cell, for every pair of zones (#28's P) and for
    every path (Q2), against ``laststop._cell_sums`` on the operands the plain code makes (``P[:, :, idx]``,
    ``Q2[:, idx]``)."""
    rng = np.random.default_rng(60 + seed)
    for _ in range(10):
        nL, nF, X2 = (int(v) for v in rng.integers(1, 6, 3))
        A = int(rng.choice([2, 7, 30, 140, 400]))  # cells of many terms: NumPy's pairwise sum past 8 and 128
        K = int(rng.choice([2, 3, 6, 48]))
        P = rng.random((nL, nF, A)) * 10.0 ** rng.integers(-8, 1, (nL, nF, A))
        Q2 = rng.random((X2, A)) * 10.0 ** rng.integers(-8, 1, (X2, A))
        idx = np.flatnonzero(rng.random(A) < 0.8).astype(np.int64)
        cell = rng.integers(0, K * K, len(idx)).astype(np.int64)
        assert same(R._pair_cells(P, idx, cell, K * K), L._cell_sums(P[:, :, idx], cell, K * K))
        q2 = np.ascontiguousarray(Q2[:, idx])
        assert same(R._row_cells(q2, cell % K, K), L._cell_sums(Q2[:, idx], cell % K, K))
        assert same(R._row_cells(q2, cell, K * K), L._cell_sums(Q2[:, idx], cell, K * K))


def _rows(out):
    """Emitted parts joined as ``joint._joined`` joins them."""
    return J._joined(out)


def _leg_case(rng):
    A = int(rng.integers(1, 40))
    d_ob = rng.integers(0, 12, A).astype(np.int64)
    d_ib = rng.integers(0, 12, A).astype(np.int64)
    idx = np.flatnonzero(rng.random(A) < 0.7).astype(np.int64)
    if not len(idx):
        idx = np.array([0], dtype=np.int64)
    return d_ob, d_ib, idx


@pytest.mark.parametrize("seed", range(6))
def test_a_leg_s_keys_and_sums_in_one_call_are_leg_add_s(seed):
    """Stage 6's part of a configuration in a leg (``_leg_keys``, ``_leg_sums``): the keys and the sums by law
    ``_leg_add`` makes -- a vector leg's four columns, an outbound leg's one, an inbound leg's two -- from the same
    kept alternatives and weights, bit for bit, the keys in the order ``_Leg.add`` numbers them."""
    from types import SimpleNamespace

    rng = np.random.default_rng(80 + seed)
    for _ in range(25):
        d_ob, d_ib, idx = _leg_case(rng)
        X = int(rng.integers(1, 9))
        q = rng.random((X, len(idx))) * 10.0 ** rng.integers(-8, 1, (X, len(idx)))
        w = float(rng.random())
        start, end = int(rng.integers(0, 10)), int(rng.integers(20, 40))
        n_o, n_i = (int(v) for v in rng.integers(1, 4, 2))
        for vec in (False, True):
            for outbound in (True, False):
                leg = SimpleNamespace(vec=vec, outbound=outbound, col={}, parts=[], keys=[])
                R._leg_add(leg, start, end, n_o, n_i, (d_ob, None, d_ib, None, None), idx, q * w)
                k = R._leg_keys(d_ob, d_ib, idx, vec, outbound, start, end, n_o, n_i)
                keys, sums, fitted = R._leg_sums(k, q, w)
                assert fitted
                assert [tuple(r) for r in keys.tolist()] == leg.keys
                cols, Qu = leg.parts[0]
                assert list(cols) == list(range(len(leg.keys)))
                assert same(sums.T, Qu)


def _numpy_rows(branch, P, idx, q2, c0, c1, iL, iF, dep, W1a, W2a, pv_a, me, r, q, carry, w, K):
    """The inbound first trip's rows as ``_joint_entry`` makes them with NumPy, from ``_head``'s results."""
    out = []
    ccell = c0 * K + c1
    X1, X2 = len(W1a), len(W2a)
    if branch == 0:
        PPu = L._cell_sums(P[:, :, idx], ccell, K * K)
        PP = PPu[iL][:, iF if dep else np.zeros(X2, dtype=np.int64)]
        ww = (W1a[:, None] * W2a[None, :]).reshape(-1) * w
        L._emit_many.plain(
            out,
            np.tile(me, X1),
            np.repeat(pv_a, X2),
            np.zeros((X1 * X2, K)),
            PP.reshape(X1 * X2, K * K),
            np.ones(X1 * X2, dtype=bool),
            ww,
        )
        return _rows(out)
    single_c = L._cell_sums(q2, c1, K)
    if branch == 1:
        single = np.einsum("r,rk->k", W2a, single_c)
        pair = L._cell_sums(np.einsum("x,xa->a", W2a, q2), ccell, K * K).reshape(K, K) if carry else None
        L._emit(out, r, q, single, pair, carry, w)
        return _rows(out)
    pv = np.full(X2, q, dtype=np.int64)
    flags = np.full(X2, carry)
    pairs = np.where(flags[:, None], L._cell_sums(q2, ccell, K * K), np.zeros((X2, K * K)))
    L._emit_many.plain(out, me, pv, single_c, pairs, flags, W2a * w)
    return _rows(out)


@pytest.mark.parametrize("seed", range(8))
def test_a_configuration_in_one_call_is_the_per_step_lines(seed):
    """``_config_x`` (one configuration of a tour: ``_head``, both legs' keys and sums, the inbound first trip's rows
    in each of its three branches, with and without parking) against ``_head`` and the NumPy lines of
    ``_joint_entry`` on the same arrays, bit for bit; the one case NumPy sums along the contiguous axis (one kept
    alternative carrying parking over several paths) is handed back (status 2) with the legs done."""
    from atgraph.expect import dp as DP
    from atgraph.expect import inputs as I

    K = DP.NPER
    period_of = np.ascontiguousarray(np.asarray(I._PERIOD_OF), dtype=np.int64)
    rng = np.random.default_rng(90 + seed)
    statuses = set()
    for _ in range(40):
        A = int(rng.choice([1, 2, 3, 7, 25]))
        nZ = 9
        fft = rng.random((nZ, nZ)) * 40
        nL, nF = (int(v) for v in rng.integers(1, 5, 2))
        zL = rng.choice(nZ, nL, replace=False).astype(np.int64)
        zF = rng.choice(nZ, nF, replace=False).astype(np.int64)
        X1, X2 = int(rng.integers(1, 6)), int(rng.integers(1, 6))
        iL = rng.integers(0, nL, X1).astype(np.int64)
        iF = rng.integers(0, nF, X2).astype(np.int64)
        W1a, W2a = rng.random(X1), rng.random(X2)
        W1u = np.bincount(iL, weights=W1a, minlength=nL)
        dep = bool(rng.random() < 0.6)
        W2u = np.bincount(iF, weights=W2a, minlength=nF) if dep else np.ones(1)
        if not dep:
            nF, zF, iF = 1, zF[:1], np.zeros(X2, dtype=np.int64)
        U, cm = rng.normal(size=A) * 2, rng.normal(size=A) * 0.1
        Prec = rng.random(A)
        Prec /= Prec.sum()
        d_ob, d_ib = rng.integers(0, 6, A).astype(np.int64), rng.integers(0, 6, A).astype(np.int64)
        start, end = int(rng.integers(5, 15)), int(rng.integers(25, 40))
        n_o, n_i = (int(v) for v in rng.integers(1, 4, 2))
        hl, hf = (int(rng.integers(0, nL)), int(rng.integers(0, nF))) if rng.random() < 0.5 else (-1, -1)
        f0 = float(rng.random() * 40)
        w = float(rng.random())
        branch = int(rng.integers(0, 3))
        carry = True if branch == 0 else bool(rng.random() < 0.5)
        pv_a = rng.integers(0, 50, X1).astype(np.int64)
        me = rng.integers(0, 50, X2).astype(np.int64)
        r, q = 31, 30
        vec_o, vec_i = bool(rng.random() < 0.5), bool(rng.random() < 0.5)
        args = (
            U,
            cm,
            fft,
            zL,
            zF,
            f0,
            hl,
            hf,
            Prec,
            W1u,
            W2u,
            iL,
            iF,
            X2,
            dep,
            d_ob,
            d_ib,
            start,
            end,
            n_o,
            n_i,
            period_of,
        )
        # _config_x is Stage 6's per configuration kernel: its #28 takes the table's exponentials, as _head's fast form
        P, Q2, idx, q1, q2, c0, c1 = R._head(*args, True)
        res = R._config_x(
            U,
            cm,
            fft,
            zL,
            zF,
            f0,
            hl,
            hf,
            Prec,
            W1u,
            W2u,
            iL,
            iF,
            W1a,
            W2a,
            dep,
            d_ob,
            d_ib,
            start,
            end,
            n_o,
            n_i,
            period_of,
            w,
            vec_o,
            vec_i,
            branch,
            pv_a,
            me,
            r,
            q,
            carry,
            K,
        )
        status = res[0]
        statuses.add(status)
        if not len(idx):
            assert status == 1
            continue
        for vec, outbound, qq, keys, sums in ((vec_o, True, q1, res[1], res[2]), (vec_i, False, q2, res[3], res[4])):
            k = R._leg_keys(d_ob, d_ib, idx, vec, outbound, start, end, n_o, n_i)
            values, inverse = L._unique_rows.plain(k)
            assert np.array_equal(keys, values)
            assert same(sums.T, L._by_law.plain(qq * w, np.asarray(inverse, dtype=np.int64).reshape(-1), len(values)))
        if status == 2:
            assert branch == 1 and carry and len(idx) == 1 and X2 > 1
            continue
        assert status == 0
        want = _numpy_rows(branch, P, idx, q2, c0, c1, iL, iF, dep, W1a, W2a, pv_a, me, r, q, carry, w, K)
        got = tuple(np.asarray(a) for a in res[5:10])
        for a, b in zip(got[:4], want[:4]):
            assert np.array_equal(a, b)
        assert same(got[4], want[4])
    assert 0 in statuses


@pytest.mark.parametrize("seed", range(8))
def test_a_leg_s_rows_in_one_call_are_emit_leg_s(seed):
    """``_emit_leg_x`` (a leg variant's trips' rows in one compiled call) against ``joint._emit_leg``: outbound and
    inbound legs of one to four trips, trips fixed or moving with the paths (their rows and the rows before them from
    the paths' columns or fixed), parking carried or not -- the same rows, in the same order, bit for bit."""
    from types import SimpleNamespace

    from atgraph.expect import dp as DP
    from atgraph.expect import twostop as TS

    K = DP.NPER
    rng = np.random.default_rng(120 + seed)
    for _ in range(30):
        n = int(rng.integers(1, 5))
        lo = int(rng.integers(0, 3))
        outbound = bool(rng.random() < 0.5)
        X = int(rng.integers(1, 7))
        npos = 60
        positions = np.sort(rng.choice(np.arange(5, npos - 5), n, replace=False)).astype(np.int64)
        moving = [lo + li for li in range(n) if rng.random() < 0.5]
        keys = tuple(moving)
        rows = rng.integers(1, npos, (X, len(keys))).astype(np.int64)
        P = TS.Paths(rng.random(X), rows if len(keys) else np.zeros((X, 0), np.int64), None, None, 0, False, keys)
        leg = SimpleNamespace(P=P, n=n, lo=lo, positions=positions, outbound=outbound)
        Ms = rng.random((X, n, K)) * (rng.random((X, n, K)) < 0.7)
        Mp = rng.random((X, n, K, K)) * (rng.random((X, n, K, K)) < 0.5)
        sh = SimpleNamespace(has_park=rng.random(npos) < 0.5)
        npark = rng.integers(0, 3, npos).astype(np.int64)
        want, got = [], []
        J._emit_leg(want, leg, Ms, Mp, sh, npark)
        R._emit_leg_x(got, leg, Ms, Mp, sh, npark)
        a, b = J._joined(want), J._joined(got)
        for x, y in zip(a[:4], b[:4]):
            assert np.array_equal(x, y)
        assert same(a[4], b[4])


def test_the_twins_are_declared():
    pairs = {(plain, twin) for _mechanism, plain, twin in speed.pairs()}
    for plain, twin in (
        ("laststop._by_law", "tour_rows.by_law"),
        ("laststop._emit_many", "tour_rows.emit_many"),
        ("laststop._unique_rows", "tour_rows.unique_rows"),
        ("joint.p28_pairs", "tour_rows.p28_pairs"),
        ("cells._stable_order", "tour_rows.stable_order"),
        ("cells.zone_positions", "cells._kept_zone_positions.<locals>.zone_positions_kept"),
        ("joint.tour_joint_g", "tour_rows.tour_joint_g"),
    ):
        assert (f"atgraph.expect.{plain}", f"atgraph.expect.{twin}") in pairs
