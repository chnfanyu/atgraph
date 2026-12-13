"""Rows shared within a pool task (``atgraph.engine.memo``): the column plan's rules, the store's bookkeeping with a
channel's streams, the modes, and that ``verify`` catches a key that misses an input the computation reads."""

import numpy as np
import pandas as pd
import pytest

from atgraph.engine import memo as M
from atgraph.engine.random import Channel


def plan(exprs, columns, **kw):
    return M.column_plan(exprs, columns, **kw)


def test_plan_comparisons_and_values():
    exprs = [
        "_od@od_skims['DIST']",
        "@(df.tour_mode=='WALK') & (od_skims['DIST'] > max_walk)",
        "@np.where(df.tour_mode.isin(['A', 'B']), 1, 0)",
        "@np.log1p(size_terms.get(df.dest_zone_id, df.purpose))",
        "@df['hour'] != 3",
    ]
    p = plan(exprs, ["tour_mode", "purpose", "origin", "hour"], known=["dest_zone_id"])
    assert p["tour_mode"] == (("==", "WALK"), ("in", ("A", "B")))
    assert p["purpose"] is None  # read by its value
    assert p["origin"] is None  # named by no expression: a skim's key column
    assert p["hour"] == (("!=", 3),)


def test_plan_errs_towards_the_value():
    # a second read that is no comparison
    assert plan(["@df.m == 'W'", "@f(df.m)"], ["m"])["m"] is None
    # forced by the caller (a wrapper's key column)
    assert plan(["@df.m == 'W'"], ["m"], raw=["m"])["m"] is None
    # the long table's name for the chooser's column
    assert plan(["@df.m == 'W'", "@df.m_chooser * 2"], ["m"], known=["m_chooser"])["m"] is None
    # the frame as a whole, or an attribute that is no column: every column by its value
    assert plan(["@df.m == 'W'", "@df.sum(axis=1)"], ["m", "x"]) == {"m": None, "x": None}
    assert plan(["@df.m == 'W'", "@g(df)"], ["m", "x"]) == {"m": None, "x": None}
    # named, but not as a read of the column
    assert plan(["@df.x == 1", "@h('x')"], ["x"])["x"] is None
    # a comparison with something that is no constant, a chained one, an ordering
    assert plan(["@df.x == df.y"], ["x", "y"]) == {"x": None, "y": None}
    assert plan(["@1 < df.x < 3"], ["x"])["x"] is None
    assert plan(["@df.x > 3"], ["x"])["x"] is None
    # an expression that does not parse
    assert plan(["@df.x == 1", "@df.x ==== 2"], ["x", "y"]) == {"x": None, "y": None}
    assert plan(["x == 1", "x ==== 2"], ["x"])["x"] is None


def test_plan_pandas_rows_and_locals():
    p = plan(
        ["mode == 'W'", "kind in ['a', 'b']", "n != LIMIT", "other + 1"],
        ["mode", "kind", "n", "other"],
        env={"LIMIT": 4},
    )
    assert p == {"mode": (("==", "W"),), "kind": (("in", ("a", "b")),), "n": (("!=", 4),), "other": None}


def test_stream_positions_are_the_streams():
    ch = Channel("trips", "a_step", 7)
    ids = np.array([5, 11, 2**33 + 1])
    seeds, offsets = ch.stream_positions(ids)
    assert offsets.tolist() == [0, 0, 0]
    r = ch.random_for_rows(ids, 3)
    for seed, row in zip(seeds.tolist(), r):
        assert np.array_equal(np.random.RandomState(seed).rand(3), row)
    ch.stream_advance(ids[:2], [2, 0])
    _, offsets = ch.stream_positions(ids)
    assert offsets.tolist() == [5, 3, 3]
    r2 = ch.random_for_rows(ids[:1], 1)
    assert np.array_equal(np.random.RandomState(int(seeds[0])).rand(6)[5:], r2[0])
    ch.stream_set(ids, [0, 3, 1])
    assert 5 not in ch.offsets and ch.offsets[11] == 3 and ch.offsets[2**33 + 1] == 1


def frame(n, seed):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "a": rng.integers(0, 4, n),
            "mode": pd.Categorical(rng.choice(["W", "B", "D", "T"], n)),
            "b": rng.choice([0.5, 1.5, np.nan], n),
            "extra": rng.integers(0, 2, n),
        },
        index=pd.Index(np.arange(100, 100 + n), name="row"),
    )


SPEC = pd.DataFrame(
    {"c": [1.0, -2.0, 0.5]}, index=pd.Index(["@df.a * K", "@df['mode'] == 'W'", "@df.b"], name="Expression")
)


def compute_on(df, channel, rows, draws=2, reads_extra=False):
    """A row-separable computation that draws: a value from a, (mode == 'W') and b, and ``draws`` uniforms for the
    rows with a > 0 (the others draw nothing)."""
    sub = df.iloc[rows]
    v = sub["a"].to_numpy() * 3.0 - 2.0 * (sub["mode"] == "W").to_numpy() + 0.5 * np.nan_to_num(sub["b"].to_numpy())
    if reads_extra:
        v = v + sub["extra"].to_numpy()
    drawing = sub["a"].to_numpy() > 0
    u = np.zeros((len(sub), draws))
    if drawing.any():
        u[drawing] = channel.random_for_rows(sub.index.to_numpy()[drawing], draws)
    return v, u, drawing


def run(df, channel, memo, reads_extra=False, columns=("a", "mode", "b")):
    everyone = np.arange(len(df))
    if memo is None:
        return compute_on(df, channel, everyone, reads_extra=reads_extra)
    call = memo.call("toy", len(df))
    ok = call.group(
        everyone,
        ("toy inputs", 2),
        df[list(columns)],
        spec=SPEC,
        env={"K": 3},
        channel=channel,
        ids=df.index.to_numpy(),
    )
    assert ok
    return call.run(lambda rows: compute_on(df, channel, rows, reads_extra=reads_extra))


@pytest.mark.parametrize("mode", ["on", "verify"])
def test_shared_rows_are_the_rows(mode):
    frames = [frame(60, s) for s in (1, 1, 2, 1)]  # the same rows come again, with other rows between
    plain = []
    ch = Channel("t", "s", 0)
    for df in frames:
        ch.offsets.clear()  # every call from the streams' start, as every world of a shard
        plain.append((run(df, ch, None), dict(ch.offsets)))
    with M.sharing(mode) as memo:
        ch = Channel("t", "s", 0)
        for df, (want, offsets) in zip(frames, plain):
            ch.offsets.clear()
            got = run(df, ch, memo)
            for g, w in zip(got, want):
                assert g.dtype == w.dtype and np.array_equal(g, w, equal_nan=True)
            assert dict(ch.offsets) == offsets
        s = memo.report()["entries"]["toy"]
    assert s["calls"] == 4 and s["rows"] == 240 and s["not_shared"] == 0
    assert s["hits"] >= 120  # the second and the fourth call whole
    assert s["hits"] + s["repeats"] + s["computed"] == 240
    assert s["verified"] == (240 if mode == "verify" else 0)


def test_mode_enters_as_its_comparison():
    df = frame(40, 3)
    other = df.copy()
    other["mode"] = pd.Categorical(np.where(df["mode"] == "W", "W", "D"), categories=df["mode"].cat.categories)
    with M.sharing("verify") as memo:
        ch = Channel("t", "s", 0)
        first = run(df, ch, memo)
        ch.offsets.clear()
        second = run(other, ch, memo)
        s = memo.report()["entries"]["toy"]
    assert s["hits"] == 40  # every row of the second call: its mode differs, its comparison with 'W' does not
    assert all(np.array_equal(a, b, equal_nan=True) for a, b in zip(first, second))


def test_verify_catches_a_key_that_misses_an_input():
    df = frame(50, 4)
    changed = df.copy()
    changed["extra"] = 1 - df["extra"]
    with M.sharing("verify") as memo:
        ch = Channel("t", "s", 0)
        run(df, ch, memo, reads_extra=True)  # the computation reads ``extra``; the key does not hold it
        ch.offsets.clear()
        with pytest.raises(M.Mismatch):
            run(changed, ch, memo, reads_extra=True)
    with M.sharing("on") as memo:  # with the column in the key the rows are other rows
        ch = Channel("t", "s", 0)
        run(df, ch, memo, reads_extra=True, columns=("a", "mode", "b", "extra"))
        ch.offsets.clear()
        got = run(changed, ch, memo, reads_extra=True, columns=("a", "mode", "b", "extra"))
        ch.offsets.clear()
        want = run(changed, ch, None, reads_extra=True)
        assert np.array_equal(got[0], want[0]) and np.array_equal(got[1], want[1])


def test_what_cannot_be_keyed_runs_without_sharing():
    df = frame(10, 5)
    with M.sharing("on") as memo:
        call = memo.call("toy", len(df))
        ok = call.group(np.arange(10), (object(),), df[["a"]], spec=SPEC, env={"K": 3})
        assert not ok
        out = call.run(lambda rows: (df["a"].to_numpy()[rows] * 1.0,))
        assert np.array_equal(out[0], df["a"].to_numpy() * 1.0)
        s = memo.report()["entries"]["toy"]
        assert s["not_shared"] == 1 and "object" in next(iter(s["reasons"]))
    assert M.active() is None
    with M.sharing("off") as memo:
        assert memo is None and M.active() is None


def test_the_store_is_bounded():
    df = frame(30, 6)
    with M.sharing("on", max_bytes=1) as memo:
        ch = Channel("t", "s", 0)
        run(df, ch, memo)  # kept: the store was empty
        ch.offsets.clear()
        run(frame(30, 7), ch, memo)  # full: not shared
        s = memo.report()["entries"]["toy"]
    assert s["not_shared"] == 1 and "full" in next(iter(s["reasons"]))
