"""#29's laws in batches: the same bits as one leg at a time."""

import types

import numpy as np
import pytest

from atgraph.engine import logit
from atgraph.expect import base as B
from atgraph.expect import laststop as L


def _bits(a):
    return np.asarray(a, dtype=np.float64).view(np.int64)


@pytest.mark.parametrize("seed", range(6))
def test_probabilities_in_place_are_utils_to_probs_bit_for_bit(seed):
    rng = np.random.default_rng(seed)
    for case in range(200):
        shape = (int(rng.integers(1, 60)), int(rng.integers(1, 90)))
        u = rng.normal(scale=float(rng.choice([0.1, 1, 10, 300, 800])), size=shape)
        kind = case % 6
        if kind == 0:
            u[rng.random(u.shape) < 0.5] = -999.0  # #29's unavailable patterns
        elif kind == 1:
            m = rng.random(u.shape) < 0.4
            u[m] = rng.uniform(-760.0, -680.0, size=int(m.sum()))  # around the floor and EXP_UTIL_MIN
            u[:, 0] = 0.0
        elif kind == 2:
            u[:, -1] = -np.inf
        elif kind == 3:
            u[rng.random(u.shape) < 0.05] = np.nan
        elif kind == 4:
            u = u.astype(np.float32)
        assert np.array_equal(_bits(B._probs_in_place(u.copy())), _bits(logit.utils_to_probs(u)))


def _toy_shard(rng, n_rows=40, legs=3):
    U0 = rng.normal(size=(n_rows, B.DMAX + 1))
    Upen = np.where(rng.random(U0.shape) < 0.5, -999.0, U0 - 3.0)
    return types.SimpleNamespace(U0=U0, Upen=Upen, leg_row=rng.integers(0, legs, size=n_rows))


@pytest.mark.parametrize("seed", range(4))
def test_a_batch_of_requests_has_each_request_s_laws_bit_for_bit(seed):
    rng = np.random.default_rng(100 + seed)
    sh = _toy_shard(rng)
    # the widest other leg: some legs padded beyond their own pattern count, as the engine's batch pads them
    law = B.Law29(width_others=np.array([0, 40, 400]), legs=None)
    requests = []
    for _ in range(25):
        m = int(rng.integers(1, 3))
        last = rng.choice(sh.U0.shape[0], size=int(rng.integers(1, 12)), replace=False)
        mid = [int(rng.integers(0, sh.U0.shape[0]))] if m == 2 else []
        durations = rng.integers(0, 20, size=int(rng.integers(1, 5)))
        keys = sorted({(int(D), int(min(D, rng.integers(0, D + 1)))) for D in durations})
        requests.append(L.LawRequest(sh, mid, last, keys, bool(rng.integers(0, 2))))
    batch = law.patterns_vec_batch(sh, requests)
    for r, laws in zip(requests, batch):
        alone = law.patterns_vec_many(sh, r.mid_rows, r.last_rows, r.keys)
        assert len(laws) == len(alone)
        for (p1, w1), (p2, w2) in zip(laws, alone):
            assert np.array_equal(p1, p2) and np.array_equal(_bits(w1), _bits(w2))


def test_many_tours_are_driven_in_their_order_with_their_own_laws():
    class Law:  # a law without batches: each request alone
        def patterns_vec_many(self, sh, mid_rows, last_rows, keys):
            return [(k, k) for k in keys]

    def tour(i):
        if i % 3 == 0:
            return [("tour", i)]
            yield  # a tour that asks for nothing
        got = yield [L.LawRequest(None, [], [0], [(i, 0)], True), L.LawRequest(None, [], [0], [(i, 1)], False)]
        return [("tour", i, got[0][0][0], got[1][0][0])]

    rows = L.drive_many((tour(i) for i in range(10)), Law(), chunk=4)
    assert rows == [[("tour", i)] if i % 3 == 0 else [("tour", i, (i, 0), (i, 1))] for i in range(10)]
