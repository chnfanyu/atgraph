"""A period's sparse matrices by cell (``atgraph.engine.skims``: ``_by_cell``, ``_cells_into``,
``CompactSkimStore.by_cell`` and ``into_by_cell``): every matrix's stored float32 bits found by one search per cell,
+0.0 where a matrix does not store the cell -- what ``CompactSkimStore.into`` gives matrix by matrix."""

import json

import numpy as np
import pytest

from atgraph.engine import skim_store
from atgraph.engine import skims as S


def members(z, count, seed):
    """``count`` sparse matrices as the store keeps them (ascending int32 cell keys, float32 values without +0.0),
    of different densities, some sharing cells, one with a single cell, with -0.0 and NaN among the values."""
    rng = np.random.default_rng(seed)
    out = []
    for j in range(count):
        size = 1 if j == 3 else max(1, int(z * z * rng.choice([0.002, 0.05, 0.3, 0.5])))
        keys = np.unique(rng.integers(0, z * z, size=size, dtype=np.int64)).astype(np.int32)
        vals = rng.normal(size=len(keys)).astype(np.float32)
        vals[vals == 0] = 1.0
        if len(vals) > 4:
            vals[1], vals[2] = np.float32(-0.0), np.float32(np.nan)
        out.append((keys, vals))
    return out


def one_by_one(z, matrices, cells, at, n):
    """The matrices' values at the cells, each by its own search (``_sparse_into``): a row per matrix."""
    out = np.zeros((len(matrices), n), dtype=np.float32)
    for j, (keys, vals) in enumerate(matrices):
        indptr = np.searchsorted(keys, (np.arange(z + 1, dtype=np.int64) * z).astype(np.int32)).astype(np.int64)
        S._sparse_into(keys, vals, indptr, z, cells, at, out[j])
    return out


@pytest.mark.parametrize("z, count", [(7, 3), (40, 5), (40, 64), (40, 65), (25, 130)])
def test_the_matrices_by_cell_hold_every_stored_cell_once(z, count):
    matrices = members(z, count, z + count)
    union, mask, start, vals = S._by_cell(z, matrices)
    assert np.array_equal(union, np.unique(np.concatenate([k for k, _ in matrices])))
    assert mask.shape == (len(union), (count + 63) // 64) and mask.dtype == np.uint64
    assert start[0] == 0 and start[-1] == len(vals) == sum(len(k) for k, _ in matrices)
    for j, (keys, values) in enumerate(matrices):  # each matrix read back from the cells: its keys and its bits
        has = (mask[:, j >> 6] >> np.uint64(j & 63)) & np.uint64(1) == 1
        assert np.array_equal(union[has], keys)
        before = np.zeros(len(union), dtype=np.int64)
        for b in range(j):
            before += ((mask[:, b >> 6] >> np.uint64(b & 63)) & np.uint64(1)).astype(np.int64)
        got = vals[(start[:-1] + before)[has]]
        assert np.array_equal(got.view(np.int32), values.view(np.int32))
    S._by_cell_check(matrices, union, mask, start, vals)  # the build's own check agrees


def test_the_build_s_check_refuses_arrays_that_are_not_the_matrices():
    z, matrices = 30, members(30, 5, 9)
    union, mask, start, vals = S._by_cell(z, matrices)
    S._by_cell_check(matrices, union, mask, start, vals)
    wrong = vals.copy()
    wrong[len(wrong) // 2] = np.nextafter(wrong[len(wrong) // 2], np.float32(np.inf))  # one bit of one value
    with pytest.raises(ValueError, match="values"):
        S._by_cell_check(matrices, union, mask, start, wrong)
    swapped = mask.copy()
    p = int(np.flatnonzero((mask[:, 0] & np.uint64(3)) == np.uint64(1))[0])  # a cell of matrix 0 and not of matrix 1
    swapped[p, 0] ^= np.uint64(3)  # given to matrix 1 instead
    with pytest.raises(ValueError, match="cells"):
        S._by_cell_check(matrices, union, swapped, start, vals)


@pytest.mark.parametrize("z, count", [(7, 3), (40, 5), (40, 64), (40, 65), (25, 130)])
@pytest.mark.parametrize("order", ["ascending", "any"])
def test_one_search_per_cell_gives_what_a_search_per_matrix_gives(z, count, order):
    matrices = members(z, count, 2 * z + count)
    union, mask, start, vals = S._by_cell(z, matrices)
    indptr = np.searchsorted(union, (np.arange(z + 1, dtype=np.int64) * z).astype(np.int32)).astype(np.int64)
    rng = np.random.default_rng(5)
    cells = np.concatenate([rng.choice(union, size=300), rng.integers(0, z * z, size=300), [0, z * z - 1, z - 1]])
    cells = np.concatenate([cells, cells[:80]])  # repeats
    cells = np.sort(cells) if order == "ascending" else rng.permutation(cells)
    cells = np.ascontiguousarray(cells.astype(np.int32))
    at = rng.permutation(len(cells)).astype(np.int64)
    asked = rng.permutation(count)[: max(1, count * 2 // 3)]  # some of the matrices, in any order
    by_bit = np.sort(asked)
    rows = np.array([int(np.flatnonzero(asked == b)[0]) for b in by_bit], dtype=np.int64)
    out = np.zeros((len(asked), len(cells)), dtype=np.float32)
    S._cells_into(
        union, indptr, mask, start, vals, z, cells, at, by_bit >> 6, (by_bit & 63).astype(np.uint64), rows, out
    )
    expected = one_by_one(z, [matrices[j] for j in asked], cells, at, len(cells))
    assert np.array_equal(out.view(np.int32), expected.view(np.int32))


def test_the_bit_count():
    rng = np.random.default_rng(0)
    values = rng.integers(0, 2**63, size=500, dtype=np.int64).astype(np.uint64).tolist()
    for x in [*values, 0, 1, 2**63, 2**64 - 1, 0x5555555555555555, 0xAAAAAAAAAAAAAAAA]:
        assert int(S._bits_set(np.uint64(x))) == bin(x).count("1")


def store_of(tmp_path, z, matrices):
    """A store on disk as ``skim_store.build`` leaves it: {name: a (z, z) float32 matrix}."""
    d = tmp_path / "skims"
    d.mkdir()
    record = {}
    for name, m in matrices.items():
        flat = np.ascontiguousarray(m, dtype="<f4").reshape(-1)
        keys = np.flatnonzero(flat.view(np.uint32) != 0)
        row = dict(nnz=int(len(keys)), nnz_fraction=len(keys) / flat.size, source_sha256=f"{name}-source")
        if not len(keys):
            row["kind"] = "zero"
        elif len(keys) > 0.5 * flat.size:
            row["kind"] = "dense"
            (d / f"{name}.f32").write_bytes(flat.tobytes())
        else:
            row["kind"] = "sparse"
            (d / f"{name}.keys.i32").write_bytes(keys.astype("<i4").tobytes())
            (d / f"{name}.vals.f32").write_bytes(flat[keys].tobytes())
        record[name] = row
    manifest = dict(format=skim_store.FORMAT, Z=z, labels=list(range(1, z + 1)), matrices=record)
    (d / "MANIFEST.json").write_text(json.dumps(manifest))
    return S.CompactSkimStore(d)


def some_matrices(z, seed):
    rng = np.random.default_rng(seed)
    out = {}
    for label in ("AM", "MD"):
        for j, density in enumerate([0.0, 0.01, 0.2, 0.4, 0.9, 0.3]):
            m = rng.normal(size=(z, z)).astype(np.float32)
            m[rng.random((z, z)) >= density] = 0.0
            out[f"K{j}__{label}"] = m
    out["FLAT"] = rng.normal(size=(z, z)).astype(np.float32)
    return out


def test_the_store_s_period_by_cell_is_built_once_and_gives_the_matrices_values(tmp_path):
    z = 30
    matrices = some_matrices(z, 11)
    store = store_of(tmp_path, z, matrices)
    assert [store.kind[f"K{j}__AM"] for j in range(6)] == ["zero", "sparse", "sparse", "sparse", "dense", "sparse"]
    cells = store.by_cell("AM")
    assert sorted(cells.bit) == ["K1", "K2", "K3", "K5"]
    files = sorted(p.name for p in store.cells_directory.iterdir())
    assert len(files) == 6 and sum(name.endswith(".json") for name in files) == 1  # four arrays, the record, a lock
    stamp = {p.name: p.stat().st_mtime_ns for p in store.cells_directory.iterdir()}
    again = S.CompactSkimStore(store.directory)
    again.by_cell("AM")  # the files are there: opened, not built again
    assert {p.name: p.stat().st_mtime_ns for p in again.cells_directory.iterdir()} == stamp
    rng = np.random.default_rng(3)
    r, c = rng.integers(0, z, size=500), rng.integers(0, z, size=500)
    order, ks = again.plan(r, c)
    asked = ("K5", "K1", "K3")
    out = np.zeros((4, 500), dtype=np.float32)
    again.into_by_cell("AM", asked, ks, order, [3, 0, 2], out)
    for row, key in zip([3, 0, 2], asked):
        assert np.array_equal(out[row].view(np.int32), matrices[f"{key}__AM"][r, c].view(np.int32))
    assert not out[1].any()
    assert store.by_cell("EV") is None  # no sparse matrix of that period
    again.into_by_cell("EV", ("K1",), ks, order, [1], out)  # nothing to read: out as it was
    assert not out[1].any()


def test_another_set_of_matrices_gets_its_own_files(tmp_path):
    z = 12
    matrices = some_matrices(z, 4)
    first = store_of(tmp_path, z, matrices)
    first.by_cell("MD")
    names = {p.name for p in first.cells_directory.iterdir()}
    manifest = json.loads((first.directory / "MANIFEST.json").read_text())
    manifest["matrices"]["K2__MD"]["source_sha256"] = "another source"
    (first.directory / "MANIFEST.json").write_text(json.dumps(manifest))
    second = S.CompactSkimStore(first.directory)
    second.by_cell("MD")
    assert len({p.name for p in second.cells_directory.iterdir()} - names) == 6
