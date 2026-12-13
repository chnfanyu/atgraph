"""The compiler of interaction specs on the grid (``atgraph.engine.compiled.grid``): the kernels of a spec give
``grid.utilities``' numbers bit for bit, however many rows a kernel holds; a temporary read by the rows of a later
kernel is computed again there; a row the compiler does not cover keeps the grid's own value; a function NumPy
computes with code of its own runs in NumPy on the loop's values."""

import numpy as np
import pandas as pd
import pytest

from atgraph.engine import grid as plain
from atgraph.engine.compiled import grid as G
from atgraph.engine.compiled import rows as R


@pytest.fixture(autouse=True)
def kernels_in_the_test_directory(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "CACHE", tmp_path / "compiled")
    monkeypatch.setattr(G, "_COMPILED", {})


def _bits(a):
    return np.ascontiguousarray(np.asarray(a, dtype=np.float64)).view(np.int64)


def columns(n, m, seed):
    rng = np.random.default_rng(seed)
    income = rng.normal(size=n)
    income[rng.random(n) < 0.1] = np.nan
    choosers = pd.DataFrame(
        {
            "a": rng.integers(0, 5, n).astype(np.int8),
            "x32": rng.normal(size=n).astype(np.float32),
            "income": income,
            "flag": rng.random(n) < 0.4,
        }
    )
    alternatives = pd.DataFrame(
        {
            "size": rng.random(m) * 100,
            "far": rng.random(m) < 0.3,
            "rank": rng.integers(0, 9, m).astype(np.int16),
        }
    )
    return plain.Columns(choosers, alternatives, cells={"logsum": rng.normal(size=(n, m))})


ROWS = [
    "@df.a * df['size']",
    "_t@(df.x32 * df['rank'])",  # a temporary: float32 times int16
    "@_t + df.logsum",
    "@df.far & df.flag",
    "_u@(np.where(df.far, _t, df.income))",  # a temporary that reads the one before it
    "@np.minimum(_u, K)",
    "@df.logsum * df.income",
    "@(df['rank'] > 3) & (df.a < 2)",
    "@np.log1p(df['size'])",
    "@np.sign(df.x32) * df.logsum",  # a call the compiler does not cover: the grid's own value
    "@_u * _t",
    "@df.x32 - df['rank']",
    "@np.maximum(df.income, 0.5) * SCALE",
    "@_t",
]


def spec_of(rows, seed):
    c = np.random.default_rng(seed).normal(size=len(rows))
    return pd.DataFrame({"coefficient": c}, index=pd.Index(rows, name="Expression"))


LOCALS = {"K": 2, "SCALE": 0.125}


@pytest.mark.parametrize("chunk", [3, 5, 32])
@pytest.mark.parametrize("starts", [None, [0.0, -1.5, 7.25]])
def test_a_grid_spec_s_kernels_give_the_grid_s_utilities_bit_for_bit(monkeypatch, chunk, starts):
    monkeypatch.setattr(G, "CHUNK", chunk)
    cols, spec = columns(37, 6, 1), spec_of(ROWS, 2)
    expected = plain.utilities.plain(spec, cols, None, LOCALS, starts=starts)
    got = G.utilities(spec, cols, None, LOCALS, starts=starts)
    (compiled,) = G._COMPILED.values()
    assert compiled is not None, G.NOT_COMPILED[-1:]
    assert len(compiled.kernels) == -(-len(ROWS) // chunk)
    assert [k for k, _temporaries in compiled.fallback] == [9]
    if starts is None:
        expected, got = [expected], [got]
    assert len(got) == len(expected)
    for mine, theirs in zip(got, expected):
        assert np.array_equal(_bits(mine), _bits(theirs))


def test_a_temporary_is_computed_again_in_each_kernel_whose_rows_read_it(monkeypatch):
    monkeypatch.setattr(G, "CHUNK", 3)
    cols, spec = columns(8, 4, 3), spec_of(ROWS, 4)
    G.utilities(spec, cols, None, LOCALS)
    (compiled,) = G._COMPILED.values()
    kernels = compiled.source.split("@nb.njit")[1:]
    assert len(kernels) == 5
    t, u = "q1 = ", "q4 = "  # the locals of the temporaries of rows 1 and 4
    assert [t in k for k in kernels] == [True, True, False, True, True]  # _u of the second kernel reads _t
    assert [u in k for k in kernels] == [False, True, False, True, False]
    # a kernel takes the inputs its own rows read, no others
    assert all(len(used) < len(compiled.args) for _name, used in compiled.kernels)


ITSELF_ROWS = [
    "_t@(df.x32 * df['rank'])",  # float32
    "@np.log(df.x32 * df.x32 + 1)",  # NumPy's float32 logarithm: its own vector code
    "@df.a * df['size']",
    "@np.log(df.x32 * df.x32 + 1) # (2)",  # the same call again: one input
    "@np.exp(_t / 50)",
    "@np.where(df.far, np.log(np.minimum(np.absolute(_t), 50)), 0)",  # a call inside a call
    "@df.logsum * np.sin(2 * np.pi * (df.a / 5))",
    "@np.cos(df['size'] / 7) + np.sin(df.x32)",  # float64 and float32
    "@np.abs(df.income - 0.5)",  # NaN among the values
    "_w@np.log(np.maximum(df.x32, 0.01))",  # a temporary that is such a call
    "@_w * df['rank']",
    "@np.exp(_w)",  # an argument that reads a temporary that reads a call's result
    "@np.log(df['rank'] + 1)",  # an integer argument: NumPy's float32 loop
    "@np.sign(df.x32) * df.logsum",  # not covered: the grid's own value
    "@np.sin(df.a)",  # float16 by NumPy: the grid's own value
    "@_t",
]
ITSELF_LEFT = [13, 14]


@pytest.mark.parametrize("chunk", [3, 5, 32])
@pytest.mark.parametrize("starts", [None, [0.0, -1.5]])
def test_numpys_own_functions_run_in_numpy_on_the_loops_values(monkeypatch, chunk, starts):
    monkeypatch.setattr(G, "CHUNK", chunk)
    cols, spec = columns(41, 9, 7), spec_of(ITSELF_ROWS, 8)
    expected = plain.utilities.plain(spec, cols, None, LOCALS, starts=starts)
    got = G.utilities(spec, cols, None, LOCALS, starts=starts)
    (compiled,) = G._COMPILED.values()
    assert compiled is not None, G.NOT_COMPILED[-1:]
    assert [k for k, _temporaries in compiled.fallback] == ITSELF_LEFT
    calls = [(func, str(adt), str(rdt)) for _name, func, adt, rdt, _kernel, _used in compiled.itself]
    assert calls == [
        ("log", "float32", "float32"),  # rows 1 and 3: one input
        ("exp", "float32", "float32"),
        ("absolute", "float32", "float32"),
        ("log", "float32", "float32"),  # of the minimum, reading the absolute value's result
        ("sin", "float64", "float64"),
        ("cos", "float64", "float64"),
        ("sin", "float32", "float32"),
        ("abs", "float64", "float64"),
        ("log", "float32", "float32"),  # the temporary _w
        ("exp", "float32", "float32"),
        ("log", "int16", "float32"),
    ]
    assert "p2" in compiled.itself[3][5] and "p8" in compiled.itself[9][5]  # an argument's kernel reads a result
    if starts is None:
        expected, got = [expected], [got]
    for mine, theirs in zip(got, expected):
        assert np.array_equal(_bits(mine), _bits(theirs))
    for n, m in ((3, 2), (1, 1), (1, 17), (130, 1)):  # other grids through the same kernels
        small = columns(n, m, 9 + n)
        mine = G.utilities(spec, small, None, LOCALS)
        assert np.array_equal(_bits(mine), _bits(plain.utilities.plain(spec, small, None, LOCALS)))


def test_a_function_whose_bits_follow_the_layout_keeps_the_grid_s_own_value(monkeypatch):
    for name, dtypes in G._ITSELF.items():
        assert all(G.layout_free(name, dt) for dt in dtypes), name  # on this machine, with this NumPy
    monkeypatch.setattr(G, "layout_free", lambda name, dtype: name != "log")
    cols, spec = columns(12, 5, 3), spec_of(ITSELF_ROWS, 4)
    got = G.utilities(spec, cols, None, LOCALS)
    (compiled,) = G._COMPILED.values()
    # the logarithms' rows, and the rows that read the temporary _w, go the grid's way
    assert [k for k, _temporaries in compiled.fallback] == [1, 3, 5, 10, 11, 12] + ITSELF_LEFT
    assert np.array_equal(_bits(got), _bits(plain.utilities.plain(spec, cols, None, LOCALS)))


def size_columns(n, m, seed):
    """A grid whose alternatives are zones and whose choosers have a purpose: what size terms are read by."""
    rng = np.random.default_rng(seed)
    choosers = pd.DataFrame(
        {
            "purpose": rng.choice(["work", "shop", "other"], n),
            "x32": rng.normal(size=n).astype(np.float32),
        }
    )
    alternatives = pd.DataFrame({"zone": rng.permutation(np.arange(101, 101 + m)), "rank": rng.integers(0, 9, m)})
    return plain.Columns(choosers, alternatives, cells={"logsum": rng.normal(size=(n, m))})


def size_terms(m, seed, dtype=np.float64):
    from atgraph.engine.steps.trip_destination import SizeTermMatrix

    rng = np.random.default_rng(seed)
    table = np.where(rng.random((m + 5, 3)) < 0.3, 0.0, rng.random((m + 5, 3)) * 4000).astype(dtype)
    return SizeTermMatrix(pd.DataFrame(table, index=np.arange(99, 99 + m + 5)[::-1], columns=["shop", "work", "other"]))


SIZE_ROWS = [
    "@np.log1p(size_terms.get(df.zone, df.purpose))",
    "@df.x32 * df['rank']",
    "@np.where(size_terms.get(df.zone, df.purpose) == 0, 1, 0)",
    "@np.sqrt(size_terms.get(df.zone, df.purpose)) * df.logsum",
    "@np.log1p(size_terms.get(df.zone, df.purpose)) # (2)",
    "_s@np.log1p(size_terms.get(df.zone, df.purpose))",
    "@_s * df.x32",
]


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_a_function_of_a_size_term_is_read_from_the_table_made_once(dtype):
    cols, spec = size_columns(23, 40, 1), spec_of(SIZE_ROWS, 2)
    sizes = size_terms(40, 3, dtype)
    local = dict(LOCALS, size_terms=sizes)
    got = G.utilities(spec, cols, None, local)
    (compiled,) = G._COMPILED.values()
    assert compiled is not None, G.NOT_COMPILED[-1:]
    assert compiled.fallback == []
    result = "float64" if dtype is np.float64 else "float32"
    assert [(name, str(rdt)) for name, _z, rdt, _kernel in compiled.derived] == [
        (f"z0_log1p_{result}", result),  # the three rows that take the logarithm: one table
        (f"z0_sqrt_{result}", result),
    ]
    assert "np.log1p(z0_lut" not in compiled.source.split("def kgrid_0")[1]  # a cell reads the table, calls nothing
    assert np.array_equal(_bits(got), _bits(plain.utilities.plain(spec, cols, None, local)))
    with np.errstate(all="ignore"):
        table = compiled._tables[f"z0_log1p_{result}"][1]
        assert table.dtype == np.dtype(result) and np.array_equal(table, np.log1p(sizes.data))
    # the same size terms made anew (the step makes them for every call): the table is not made again
    again = dict(LOCALS, size_terms=size_terms(40, 3, dtype))
    other = size_columns(7, 40, 5)
    mine = G.utilities(spec, other, None, again)
    assert compiled._tables[f"z0_log1p_{result}"][1] is table
    assert np.array_equal(_bits(mine), _bits(plain.utilities.plain(spec, other, None, again)))

    # size terms that do not say what they hold: the table is made for the call, the one kept stays
    class Bare:
        def __init__(self, of):
            self.data, self.cols_to_indexes, self.get_rows, self.get_cols, self.get = (
                of.data * 2,
                of.cols_to_indexes,
                of.get_rows,
                of.get_cols,
                lambda rows, cols: of.get(rows, cols) * 2,
            )

    bare = dict(LOCALS, size_terms=Bare(sizes))
    mine = G.utilities(spec, cols, None, bare)
    assert compiled._tables[f"z0_log1p_{result}"][1] is table and len(G._COMPILED) == 1
    assert np.array_equal(_bits(mine), _bits(plain.utilities.plain(spec, cols, None, bare)))
    # other size terms: another table
    changed = dict(LOCALS, size_terms=size_terms(40, 4, dtype))
    mine = G.utilities(spec, cols, None, changed)
    assert compiled._tables[f"z0_log1p_{result}"][1] is not table and len(G._COMPILED) == 1
    assert np.array_equal(_bits(mine), _bits(plain.utilities.plain(spec, cols, None, changed)))


def test_a_spec_of_no_rows_is_its_starts():
    cols = columns(5, 3, 5)
    spec = spec_of([], 6)
    out = G.utilities(spec, cols, None, LOCALS, starts=[1.0, 2.0])
    assert [float(u[0, 0]) for u in out] == [1.0, 2.0] and out[0].shape == (5, 3)
