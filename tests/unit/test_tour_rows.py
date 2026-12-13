"""The compiled steps of a tour's rows (``atgraph.expect.tour_rows``) against the NumPy operations they stand for, bit
for bit.  The twins themselves are compared with the plain code on the 36-zone example (tests/e2e: the plain code
alone writes the same files)."""

import numpy as np
import pytest

from atgraph.engine import speed
from atgraph.expect import dp as DP
from atgraph.expect import inputs as I
from atgraph.expect import laststop as L
from atgraph.expect import tour_rows as R

PERIOD_OF = np.ascontiguousarray(np.asarray(I._PERIOD_OF), dtype=np.int64)
K = DP.NPER


def same(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return a.shape == b.shape and np.array_equal(a.view(np.int64), b.view(np.int64))


@pytest.mark.parametrize("n", [0, 1, 7, 8, 9, 31, 128, 129, 250, 1000, 5000])
def test_the_pairwise_sum_is_numpys(n):
    rng = np.random.default_rng(n)
    a = rng.random(n) * 10.0 ** rng.integers(-4, 4, n)
    assert same(R._pairwise(a, 0, n), np.add.reduce(a))


def test_the_softmax_of_28_is_the_numpy_lines():
    rng = np.random.default_rng(0)
    for A in (2, 3, 9, 40, 300):
        U = rng.normal(size=A) * 3
        c = rng.normal(size=A)
        f = rng.random((4, 3)) * 30
        f0 = 12.5
        Ua = U[None, None, :] + c[None, None, :] * (f - f0)[:, :, None]
        e = np.exp(Ua - Ua.max(axis=2, keepdims=True))
        assert same(R._p28u(U, c, f, f0), e / e.sum(axis=2, keepdims=True))


def plain_head(P, W1u, W2u, iL, iF, X2, dep):
    """The plain code's lines after #28: Q1, Q2 and the alternatives with any mass."""
    if dep:
        Q1 = np.einsum("lfa,f->la", P, W2u)[iL]
        Q2 = np.einsum("lfa,l->fa", P, W1u)[iF]
    else:
        Q1 = P[:, 0, :][iL]
        Q2 = np.repeat(np.einsum("la,l->a", P[:, 0, :], W1u)[None, :], X2, axis=0)
    idx = np.flatnonzero((Q1 > 0).any(axis=0) | (Q2 > 0).any(axis=0))
    return Q1, Q2, idx


@pytest.mark.parametrize("dep", [True, False])
def test_q1_q2_and_the_alternatives_kept_are_the_plain_codes(dep):
    rng = np.random.default_rng(1 if dep else 2)
    fft = rng.random((6, 6)).astype(np.float32) * 40
    for _ in range(40):
        A = int(rng.integers(2, 120))
        U = rng.normal(size=A) * 2
        U[rng.random(A) < 0.3] = -np.inf  # alternatives without mass
        U[0] = 0.0
        c = rng.normal(size=A) * 0.1
        nL, nF = int(rng.integers(1, 5)), int(rng.integers(1, 5)) if dep else 1
        zL, zF = rng.integers(0, 6, nL), rng.integers(0, 6, nF)
        X1 = int(rng.integers(1, 7))
        X2 = int(rng.integers(1, 7)) if not dep else int(rng.integers(1, 7))
        iL = rng.integers(0, nL, X1)
        iF = rng.integers(0, nF, X2)
        W1u, W2u = rng.random(nL), rng.random(nF)
        Prec = rng.dirichlet(np.ones(A))
        d_ob, d_ib = rng.integers(0, 20, A), rng.integers(0, 20, A)
        start, end, n_o, n_i = 10, 40, int(rng.integers(1, 4)), int(rng.integers(1, 4))
        P, Q2, idx, q1, q2, c0, c1 = R._head(
            U,
            c,
            fft,
            zL,
            zF,
            3.0,
            0,
            0,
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
            PERIOD_OF,
            False,
        )
        f = fft[zL[:, None], zF[None, :]].astype(np.float64)
        Pr = R._p28u(U, c, f, 3.0)
        Pr[0, 0] = Prec
        assert same(P, Pr)
        rQ1, rQ2, ridx = plain_head(Pr, W1u, W2u, iL, iF, X2, dep)
        assert np.array_equal(idx, ridx)
        assert same(Q2, rQ2) and same(q1, rQ1[:, ridx]) and same(q2, rQ2[:, ridx])
        cross = L._cross_labels((d_ob, None, d_ib), ridx, start, end, n_o, n_i)
        assert np.array_equal(np.stack([c0, c1], axis=1).reshape(-1, 2), cross)


def test_the_cells_of_a_row_are_the_plain_cell_sums():
    rng = np.random.default_rng(3)
    for _ in range(200):
        A = int(rng.integers(1, 300))
        cells = rng.integers(0, K * K, A) if rng.random() < 0.5 else rng.integers(0, 3, A)
        q = rng.random(A)
        out = np.empty(K * K)
        R._cells_of(q, cells, K * K, out)
        assert same(out, L._cell_sums(q, cells, K * K))


@pytest.mark.parametrize("outbound", [True, False])
@pytest.mark.parametrize("n", [1, 2])
def test_a_leg_of_one_or_two_trips_is_the_plain_contraction(outbound, n):
    rng = np.random.default_rng(10 * n + outbound)
    for _ in range(50):
        A = int(rng.integers(1, 80))
        d_ob, d_ib = rng.integers(0, 30, A), rng.integers(0, 30, A)
        idx = np.flatnonzero(rng.random(A) < 0.7)
        if not len(idx):
            continue
        X = int(rng.integers(1, 6))
        q = rng.random((X, len(idx)))
        start, end = 8, 41
        n_o, n_i = (n, 2) if outbound else (2, n)
        ok, S, P = R._leg_simple(q, d_ob, d_ib, idx, outbound, n, start, end, PERIOD_OF, K)
        rS, rP = L._leg_contracted(None, 1, outbound, start, end, n_o, n_i, (d_ob, None, d_ib), idx, q)
        assert ok and same(S, rS) and same(P, rP)


class _Alternatives:
    """The interface ``dp.tour_marginals`` reads, for legs of one or two trips (no leg law is asked for)."""

    def __init__(self, alts):
        self.alts = alts

    def alternatives(self, tour_id, start, end):
        return self.alts

    def leg(self, *args):
        raise AssertionError("a leg of one or two trips has no law to ask for")


@pytest.mark.parametrize("n_o", [1, 2])
@pytest.mark.parametrize("n_i", [1, 2])
def test_the_marginals_of_a_tour_without_middle_trips_are_dp_tour_marginals(n_o, n_i):
    rng = np.random.default_rng(5 * n_o + n_i)
    for _ in range(30):
        A = int(rng.integers(1, 60))
        d_ob, d_ib = rng.integers(0, 15, A), rng.integers(0, 15, A)
        q = rng.random(A) * (rng.random(A) < 0.7)
        start, end = 12, 37
        single, pair = R._marg_simple(d_ob, d_ib, q, n_o, n_i, start, end, PERIOD_OF, K)
        law = _Alternatives(L._alts((d_ob, np.zeros(A, dtype=np.int64), d_ib), q))
        rs, rp = DP.tour_marginals(law, 1, start, end, n_o, n_i)
        assert same(single, rs) and same(pair, rp)


def test_keys_that_do_not_fit_eight_bits_go_back_to_the_plain_function():
    keys, inverse, ok = R._distinct(np.array([[3, 300], [1, 2]], dtype=np.int64))
    assert not ok
    keys, inverse, ok = R._distinct(np.array([[3, 1], [1, 2], [3, 1], [0, 9]], dtype=np.int64))
    values, rinverse = L._unique_rows(np.array([[3, 1], [1, 2], [3, 1], [0, 9]], dtype=np.int64))
    assert ok and np.array_equal(keys, values) and np.array_equal(inverse, rinverse)


@pytest.mark.parametrize("seed", range(4))
def test_the_stable_order_of_codes_is_np_argsorts(seed):
    rng = np.random.default_rng(seed)
    cases = [np.zeros(0, np.int64), np.array([5]), np.arange(40), np.arange(40, 0, -1), np.full(300, 7)]
    for n in (2, 15, 16, 17, 18, 63, 64, 65, 200, 861, 2049, 6000):  # by insertion up to 16, counting passes above
        for top in (0, 1, 3, 15, 16, 255, 256, 4095, 2**16, 2**18, 2**24 - 1, 2**24, 2**31, 2**44, 2**62):
            cases.append(rng.integers(0, top + 1, n))  # one to four passes of 4 to 11 bits, or the sort itself
        cases.append(rng.integers(-(2**40), 2**40, n))
        cases.append(rng.integers(-3, 4, n) + 2**62)  # a narrow band far from 0
        cases.append(np.sort(rng.integers(0, 50, n)))
        cases.append(np.repeat(rng.integers(0, 2**20, 5), n)[:n])  # a few values, each many times
    cases.append(np.array([2**62, -(2**62)] * 20))  # the span is wider than an int64 holds
    cases.append(np.array([np.iinfo(np.int64).max, np.iinfo(np.int64).min, 0] * 9))
    for a in cases:
        a = np.ascontiguousarray(a, dtype=np.int64)
        got, want = R._order(a), np.argsort(a, kind="stable")
        assert got.dtype == want.dtype and np.array_equal(got, want), (len(a), int(a.min()) if len(a) else None)


@pytest.mark.parametrize("seed", range(3))
def test_the_distinct_rows_of_keys_are_np_uniques_at_every_size(seed):
    rng = np.random.default_rng(seed)
    for n in (1, 5, 16, 17, 64, 300, 900):
        for spans in ((40,), (6, 30), (48, 48, 3, 48), (200, 1, 200, 200), (2**20, 2**20, 2**20)):
            keys = np.stack([rng.integers(-3, s, n) for s in spans], axis=1).astype(np.int64)
            first, inverse, fitted = R._unique_kernel(keys)
            values, winverse = np.unique(keys, axis=0, return_inverse=True)
            assert fitted and np.array_equal(keys[first], values) and np.array_equal(inverse, winverse.reshape(-1))
            # each distinct row's first index is its earliest row
            assert all(first[u] == np.flatnonzero(inverse == u)[0] for u in range(len(first)))
            got, ginverse = R.unique_rows(keys)
            want, linverse = L._unique_rows.plain(keys)
            assert np.array_equal(got, want) and np.array_equal(ginverse, linverse)
        small = rng.integers(0, 256, (n, 3)).astype(np.int64)
        keys3, inverse3, ok = R._distinct(small)
        values, winverse = np.unique(small, axis=0, return_inverse=True)
        assert ok and np.array_equal(keys3, values) and np.array_equal(inverse3, winverse.reshape(-1))


@pytest.mark.parametrize("seed", range(4))
def test_the_distinct_zones_and_their_places_are_np_uniques(seed):
    rng = np.random.default_rng(seed)
    cases = [rng.integers(-5, 40, n) for n in (1, 2, 3, 17, 500)]
    cases += [np.full(9, 7, np.int64), np.arange(30, 0, -1), np.array([2**62, -(2**62), 0, 2**62])]
    for a in cases:
        a = np.asarray(a, dtype=np.int64)
        u, inverse = R._unique_inverse(a)
        wu, winverse = np.unique(a, return_inverse=True)
        assert u.dtype == wu.dtype and inverse.dtype == winverse.dtype
        assert np.array_equal(u, wu) and np.array_equal(inverse, winverse)
        step = R._unique_inverse(a[::2])  # not contiguous
        assert all(np.array_equal(x, y) for x, y in zip(step, np.unique(a[::2], return_inverse=True)))
    for other in (np.zeros(0, np.int64), np.array([3, 1, 3], np.int32), np.array([[1, 2], [2, 1]]), [5, 5, 1]):
        got, want = R._unique_inverse(other), np.unique(other, return_inverse=True)  # np.unique's own answer
        assert all(np.array_equal(x, y) and x.dtype == y.dtype for x, y in zip(got, want))


def test_paths_moved_to_another_configuration_are_dataclasses_replaces():
    import dataclasses

    from atgraph.expect import twostop as TS

    W, rows = np.array([0.25, 0.75]), np.arange(6).reshape(2, 3)
    paths = TS.Paths(W, rows, [None, None], np.array([4, 9]), 1, True, (2, 3, 4))
    moved, want = R._moved(paths, (5, 6, 7)), dataclasses.replace(paths, keys=(5, 6, 7))
    assert type(moved) is TS.Paths and moved.keys == want.keys == (5, 6, 7)
    for f in dataclasses.fields(TS.Paths):
        if f.name != "keys":
            assert getattr(moved, f.name) is getattr(want, f.name) is getattr(paths, f.name)

    @dataclasses.dataclass
    class Other:
        W: object
        keys: tuple = ()

    assert R._moved(Other(W, (1,)), (2,)) == Other(W, (2,))  # another class: dataclasses.replace itself


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int64])
def test_the_candidates_results_stacked_are_np_stacks(dtype):
    rng = np.random.default_rng(3)
    for n, k in ((1, 1), (5, 9), (300, 21)):
        column = np.empty(n, dtype=object)
        for i in range(n):
            column[i] = (rng.normal(size=k) * 100).astype(dtype)
        got, want = L._stack_rows(column), np.stack(column).astype(np.float64)
        assert got.dtype == want.dtype and same(got, want)
    two = np.empty(2, dtype=object)
    two[0], two[1] = np.zeros((2, 3)), np.ones((2, 3))  # not 1-d: np.stack's own answer
    assert same(L._stack_rows(two), np.stack(two).astype(np.float64))
    ragged = np.empty(2, dtype=object)
    ragged[0], ragged[1] = np.zeros(3), np.zeros(4)
    with pytest.raises(ValueError):
        L._stack_rows(ragged)
    with pytest.raises(ValueError):
        np.stack(ragged)
    mixed = np.empty(2, dtype=object)
    mixed[0], mixed[1] = np.zeros(3, np.float32), np.ones(3, np.float64)  # np.stack's result dtype, then float64
    assert same(L._stack_rows(mixed), np.stack(mixed).astype(np.float64))


def test_the_twins_are_declared():
    pairs = {(plain, twin) for _mechanism, plain, twin in speed.pairs()}
    for name in ("laststop.tour_expansion_fast_g", "laststop.tour_expansion_exact", "twostop.tour_expansion_paths_g"):
        assert (f"atgraph.expect.{name}", f"atgraph.expect.tour_rows.{name.split('.')[1]}") in pairs
