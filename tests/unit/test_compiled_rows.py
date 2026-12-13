"""The compiler of spec rows (``atgraph.engine.compiled.rows``): the loop of a spec gives the plain evaluation's
utilities bit for bit over mixed row kinds and dtypes; a row it does not cover goes the plain way; a preprocessor as
one loop gives ``compute_columns``' columns; the nested logit as one loop gives ``logit.nested_logit``'s bits."""

import ast

import numpy as np
import pandas as pd
import pytest

from atgraph.engine import expressions as E
from atgraph.engine import logit
from atgraph.engine.compiled import rows as R


@pytest.fixture(autouse=True)
def kernels_in_the_test_directory(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "CACHE", tmp_path / "compiled")


def _bits(a):
    return np.ascontiguousarray(np.asarray(a, dtype=np.float64)).view(np.int64)


def frame(n, seed, modes=("W", "B", "D", "T")):
    rng = np.random.default_rng(seed)
    y = rng.normal(size=n)
    y[rng.random(n) < 0.1] = np.nan
    return pd.DataFrame(
        {
            "a": rng.integers(0, 5, n).astype(np.int8),
            "big": rng.integers(-(2**40), 2**40, n),
            "x32": rng.normal(size=n).astype(np.float32),
            "y64": y,
            "flag": rng.random(n) < 0.4,
            "tmode": pd.Categorical(rng.choice(list(modes), n), categories=list(modes)),
        },
        index=pd.Index(np.arange(1000, 1000 + n), name="trip_id"),
    )


ROWS = [
    "@df.a * 2",
    "@df.x32 * df.y64",
    "@(df.tmode == 'W') & (df.a > 1)",
    "@np.where(df.flag, df.x32, 1.5)",
    "@np.minimum(df.y64, 3) + np.maximum(df.x32, 0.25)",
    "@df.tmode.isin(['B', 'T'])",
    "@df.a / K",
    "@-df.x32",
    "@(df.big - df.a) * SCALE",
    "@df.x32 * df.x32 - df.x32",
    "@~df.flag | (df['tmode'] != 'D')",
    "flag & (a > 2)",
    "@np.log1p(np.abs(df.y64))",  # a call the compiler does not cover: the plain evaluation's row
    "@df.y64",  # NaN: a value that is not finite adds into every alternative
]


def spec_of(rows, seed):
    rng = np.random.default_rng(seed)
    c = rng.normal(size=(len(rows), 3))
    c[rng.random(c.shape) < 0.4] = 0.0
    return pd.DataFrame(c, index=pd.Index(rows, name="Expression"), columns=["A", "B", "C"])


def plain_utilities(spec, df, env):
    return E.utilities(E.expression_values(spec, df, env), spec.to_numpy())


def compiled_for(spec, df, env):
    sample = df.iloc[: R.SAMPLE].copy()
    return R.Compiled(spec, sample, dict(env, df=sample))


@pytest.mark.parametrize("seed", range(3))
def test_a_spec_s_loop_gives_the_plain_utilities_bit_for_bit(seed):
    env = {"K": 3, "SCALE": 0.25, "np": np}
    spec = spec_of(ROWS, seed)
    df = frame(500, seed)
    comp = compiled_for(spec, df, env)
    assert [ROWS[k] for k, _why in comp.fallback] == ["@np.log1p(np.abs(df.y64))"]
    assert len(comp.covered) == len(ROWS) - 1
    for rows in (df, frame(77, seed + 10), frame(300, seed + 20, modes=("D", "W")), df.iloc[:0]):
        got = comp.utilities(rows, dict(env), spec.to_numpy())
        want = plain_utilities(spec, rows, env)
        assert got.shape == want.shape and np.array_equal(_bits(got), _bits(want))


CONSTANT_ROWS = [
    "1",  # a pandas row: an alternative's constant
    "1 # (2)",  # the same with a comment, as a spec writes its second one
    "@K * -17.5",
    "@np.where((K == 0), SCALE * 2, 7)",  # a 0-d array
    "@True",
    "@max(K, 5) * SCALE",  # a builtin
    "@K32W",  # a float kept by the build's key, here one that came from a float32
]


@pytest.mark.parametrize("seed", range(3))
def test_a_constant_row_is_a_parameter_of_the_loop_with_the_plain_bits(seed):
    env = {"K": 3, "SCALE": 0.25, "K32W": float(np.float32(1) / np.float32(3)), "np": np}
    rows = ROWS[:4] + CONSTANT_ROWS[:4] + ROWS[4:8] + CONSTANT_ROWS[4:] + ["@df.y64"]
    spec = spec_of(rows, seed)
    df = frame(400, seed)
    comp = compiled_for(spec, df, env)
    assert comp.fallback == [] and len(comp.covered) == len(rows)
    for chosen in (df, frame(61, seed + 10), df.iloc[:1], df.iloc[:0]):
        got = comp.utilities(chosen, dict(env), spec.to_numpy())
        want = plain_utilities(spec, chosen, env)
        assert got.shape == want.shape and np.array_equal(_bits(got), _bits(want))
    alone = spec_of(CONSTANT_ROWS, seed)  # a spec of constants only
    comp = compiled_for(alone, df, env)
    assert comp.fallback == [] and comp.cols == [] and comp.skims == []
    got = comp.utilities(df, dict(env), alone.to_numpy())
    assert np.array_equal(_bits(got), _bits(plain_utilities(alone, df, env)))


def test_a_constant_row_reads_only_what_a_build_is_kept_by():
    """A build is kept by the int, float, bool and str values of its names: a constant row that reads another kind
    of value stays with the plain evaluation, which reads it at every call."""
    env = {"K": 3, "K32": np.float32(1.5), "ARR": np.asarray(2.0), "NAN": float("nan"), "TEXT": "w", "np": np}
    rows = ["@df.a * 2", "@K32 * 2", "@ARR + 1", "@K + 1", "@NAN"]
    spec = spec_of(rows, 0)
    spec.iloc[:, :] = [[1.0, 0.0, 2.0], [0.5, 1.0, 0.0], [0.0, 3.0, 1.0], [1.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    df = frame(30, 0)
    comp = compiled_for(spec, df, env)
    assert [(rows[k], why) for k, why in comp.fallback] == [
        ("@K32 * 2", "a constant row that reads K32"),
        ("@ARR + 1", "a constant row that reads ARR"),
        ("@NAN", "a constant row that is not finite"),
    ]
    for k32 in (np.float32(1.5), np.float32(-4.25)):  # the value changes under the same build
        env2 = dict(env, K32=k32)
        got = comp.utilities(df, dict(env2), spec.to_numpy())
        assert np.array_equal(_bits(got), _bits(plain_utilities(spec, df, env2)))
    assert R.constant_row(ast.parse("K + 1", mode="eval").body, 4, env) == 4.0
    assert R.constant_row(ast.parse("True", mode="eval").body, True, env) == 1.0
    third = np.float32(1) / np.float32(3)
    assert R.constant_row(ast.parse("0.5", mode="eval").body, third, env) == float(np.float64(third))
    with pytest.raises(R.Unsupported, match="not a number"):
        R.constant_row(ast.parse("TEXT", mode="eval").body, "w", env)
    with pytest.raises(R.Unsupported, match="reads other"):
        R.constant_row(ast.parse("other", mode="eval").body, 1.0, env)


def test_the_kernels_are_made_for_one_pattern_of_zero_coefficients():
    env = {"K": 3, "SCALE": 0.25, "np": np}
    spec = spec_of(ROWS[:4], 0)
    df = frame(50, 0)
    comp = compiled_for(spec, df, env)
    other = spec.to_numpy().copy()
    other[other == 0] = 1.0
    with pytest.raises(ValueError, match="pattern of zeros"):
        comp.utilities(df, dict(env), other)
    scaled = spec.to_numpy() * 2.0  # other values, the same zeros: the same kernels
    want = E.utilities(E.expression_values(spec, df, env), scaled)
    assert np.array_equal(_bits(comp.utilities(df, dict(env), scaled)), _bits(want))


def test_the_generated_source_is_kept_by_its_content_and_made_once(tmp_path):
    env = {"K": 3, "SCALE": 0.25, "np": np}
    spec = spec_of(ROWS[:6], 1)
    df = frame(40, 1)
    first = compiled_for(spec, df, env)
    files = sorted(p.name for p in R.CACHE.glob("rows_*.py"))
    assert files and all((R.CACHE / f).read_text() for f in files)
    again = compiled_for(spec, df, env)
    assert again.source == first.source and sorted(p.name for p in R.CACHE.glob("rows_*.py")) == files
    assert [f for f, _ in again.kernel_fns] == [f for f, _ in first.kernel_fns]  # the same module, not loaded twice


def test_a_preprocessor_as_one_loop_gives_compute_columns_columns():
    spec = pd.DataFrame(
        {
            "target": ["_half", "twice", "is_walk", "mixed", "capped"],
            "expression": [
                "df.x32 * 0.5",
                "df.a * 2",
                "df['tmode'] == 'W'",
                "_half + df.y64",
                "np.minimum(twice, LIMIT)",
            ],
        }
    )
    env = {"LIMIT": 5, "np": np}
    df = frame(200, 4)
    sample = df.iloc[: R.SAMPLE].copy()
    pre = R.CompiledPre(spec, sample, dict(env, df=sample))
    for rows in (df, frame(60, 5, modes=("B", "W"))):
        want = E.compute_columns(rows, spec.copy(), {}, env)
        got = pre.compute(rows, dict(env, df=rows), {})
        assert list(got.columns) == list(want.columns) and got.index.equals(want.index)
        for c in want.columns:
            assert got[c].dtype == want[c].dtype, c
            if want[c].dtype.kind == "f":
                bits = np.int64 if want[c].dtype.itemsize == 8 else np.int32
                assert np.array_equal(got[c].to_numpy().view(bits), want[c].to_numpy().view(bits)), c
            else:
                assert got[c].equals(want[c]), c


NESTS = {
    "name": "root",
    "coefficient": 1.0,
    "alternatives": [
        {
            "name": "AUTO",
            "coefficient": 0.72,
            "alternatives": ["DRIVE", {"name": "SHARED", "coefficient": 0.35, "alternatives": ["S2", "S3"]}],
        },
        {"name": "NONMOTOR", "coefficient": 0.72, "alternatives": ["WALK", "BIKE"]},
        "TRANSIT",
    ],
}


@pytest.mark.parametrize("seed", range(3))
def test_the_nested_logit_as_one_loop_gives_the_plain_bits(seed):
    alternatives = ["DRIVE", "S2", "S3", "WALK", "BIKE", "TRANSIT"]
    rng = np.random.default_rng(seed)
    U = rng.normal(scale=float(rng.choice([0.5, 3.0, 40.0])), size=(400, len(alternatives)))
    U[rng.random(U.shape) < 0.15] = -999.0  # unavailable alternatives
    U[5] = -999.0  # every alternative unavailable
    with np.errstate(all="ignore"):
        want_p, want_l = logit.nested_logit(U, alternatives, NESTS)
    got_p, got_l = R.nested_logit(U, alternatives, NESTS)
    assert np.array_equal(_bits(got_p), _bits(want_p)) and np.array_equal(_bits(got_l), _bits(want_l))
