"""``laststop._finish_loop`` with the rows innermost: S and P are the plain loop's bit for bit -- the plain loop kept
here as it was written before it was compiled -- on made-up legs of every shape: rows 0 to 64, one law or many, legs of
one to six trips, W with one row or a row per path, zero and non-finite terms."""

import numba as nb
import numpy as np
import pytest

from atgraph.expect import laststop as L


@nb.njit
def plain_loop(q, inverse, nlaw, law_of, fv, lv, pats, W, n, K, period_of):
    nday = period_of.shape[0]
    X, A = q.shape
    Qu = np.zeros((X, nlaw))
    for a in range(A):
        u = inverse[a]
        for x in range(X):
            Qu[x, u] += q[x, a]
    Ptot = law_of.shape[0]
    lab = np.empty((Ptot, n), np.int64)
    for p in range(Ptot):
        u = law_of[p]
        dep = fv[u]
        lab[p, 0] = period_of[dep % nday]
        if n > 1:
            for i in range(1, n - 1):
                dep += pats[p, i - 1]
                lab[p, i] = period_of[dep % nday]
            lab[p, n - 1] = period_of[lv[u] % nday]
    S = np.zeros((X, n, K))
    P = np.zeros((X, n, K, K))
    one = W.shape[0] == 1
    for x in range(X):
        wx = 0 if one else x
        for p in range(Ptot):
            w = Qu[x, law_of[p]] * W[wx, p]
            for i in range(n):
                S[x, i, lab[p, i]] += w
                if i > 0:
                    P[x, i, lab[p, i - 1], lab[p, i]] += w
    return S, P


def leg(rng, X, nlaw, k, n, A, one, special=False):
    inverse = rng.integers(0, nlaw, A).astype(np.int64)
    law_of = np.repeat(np.arange(nlaw, dtype=np.int64), k)
    Ptot = len(law_of)
    q = rng.random((X, A)) * rng.choice([1e-3, 1.0, 1e3], (X, A))
    q[:, ::5] = 0.0
    W = rng.random((1 if one else X, Ptot))
    if special and q.size and W.size:
        q.flat[:: max(1, q.size // 3)] = np.inf
        W.flat[:: max(1, W.size // 4)] = np.nan
        q.flat[1 :: max(1, q.size // 2)] = -q.flat[1 :: max(1, q.size // 2)]
    fv = rng.integers(0, 48, nlaw).astype(np.int64)
    lv = (fv + rng.integers(0, 60, nlaw)).astype(np.int64)
    pats = rng.integers(0, 9, (Ptot, max(n - 2, 0))).astype(np.int64)
    period_of = np.repeat(np.arange(5, dtype=np.int64), 10)[:48]
    return (q, inverse, nlaw, law_of, fv, lv, pats, W, n, 5, period_of)


def same(a, b):
    return all(x.shape == y.shape and np.array_equal(x.view(np.int64), y.view(np.int64)) for x, y in zip(a, b))


@pytest.mark.parametrize("X", [0, 1, 3, 4, 5, 13, 64])
@pytest.mark.parametrize("n", [1, 2, 3, 6])
def test_the_rows_innermost_are_the_plain_loop_s_bits(X, n):
    rng = np.random.default_rng(100 * X + n)
    for nlaw, k in ((1, 1), (1, 40), (9, 30)):
        for A in (1, 37):
            for one in (True, False):
                for special in (False, True):
                    args = leg(rng, X, nlaw, k, n, A, one, special)
                    assert same(L._finish_loop(*args), plain_loop(*args)), (X, n, nlaw, k, A, one, special)


def test_many_patterns_in_one_period_and_departures_past_the_day():
    rng = np.random.default_rng(7)
    args = list(leg(rng, 11, 3, 400, 4, 20, False))
    args[4] = np.array([40, 47, 95], dtype=np.int64)  # departures past the day's end wrap round (dep % nday)
    args[5] = args[4] + 100
    assert same(L._finish_loop(*args), plain_loop(*args))
