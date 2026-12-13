"""The store's sparse lookup (``atgraph.engine.skims._sparse_into``): every stored cell's float32 bits, a cell not
stored left as it was, whatever the cells' order, their repeats and the rows' lengths."""

import numpy as np
import pytest

from atgraph.engine import skims as S


def matrix(z, density, seed):
    """A sparse matrix as the store keeps it: ascending int32 cell keys, float32 values (no +0.0), row pointers."""
    rng = np.random.default_rng(seed)
    keys = np.unique(rng.integers(0, z * z, size=max(1, int(z * z * density)), dtype=np.int64)).astype(np.int32)
    vals = rng.normal(size=len(keys)).astype(np.float32)
    vals[vals == 0] = 1.0
    indptr = np.searchsorted(keys // z, np.arange(z + 1)).astype(np.int64)
    return keys, vals, indptr


def reference(keys, vals, cells, fill):
    i = np.searchsorted(keys, cells)
    found = (i < len(keys)) & (keys[np.minimum(i, len(keys) - 1)] == cells)
    return np.where(found, vals[np.minimum(i, len(keys) - 1)], fill).astype(np.float32)


@pytest.mark.parametrize("z, density", [(7, 0.5), (60, 0.03), (60, 0.6), (300, 0.002)])
@pytest.mark.parametrize("order", ["ascending", "any", "descending"])
def test_every_cell_gets_the_stored_bits_or_is_left_as_it_was(z, density, order):
    keys, vals, indptr = matrix(z, density, z)
    rng = np.random.default_rng(1)
    stored = rng.choice(keys, size=400).astype(np.int64)
    others = rng.integers(0, z * z, size=400)
    cells = np.concatenate([stored, others, stored[:50], [0, z * z - 1, z - 1, z * (z - 1)]])
    cells = {"ascending": np.sort(cells), "any": rng.permutation(cells), "descending": np.sort(cells)[::-1]}[order]
    cells = np.ascontiguousarray(cells.astype(np.int32))
    at = rng.permutation(len(cells)).astype(np.int64)
    out = np.full(len(cells), -7.0, dtype=np.float32)
    S._sparse_into(keys, vals, indptr, z, cells, at, out)
    expected = np.empty(len(cells), dtype=np.float32)
    expected[at] = reference(keys, vals, cells.astype(np.int64), np.float32(-7.0))
    assert np.array_equal(out.view(np.int32), expected.view(np.int32))


def test_empty_rows_and_a_matrix_with_one_cell():
    z = 9
    keys = np.array([4 * z + 3], dtype=np.int32)
    vals = np.array([2.5], dtype=np.float32)
    indptr = np.searchsorted(keys // z, np.arange(z + 1)).astype(np.int64)
    cells = np.array([0, 4 * z + 2, 4 * z + 3, 4 * z + 3, 4 * z + 4, z * z - 1], dtype=np.int32)
    out = np.zeros(len(cells), dtype=np.float32)
    S._sparse_into(keys, vals, indptr, z, cells, np.arange(len(cells), dtype=np.int64), out)
    assert out.tolist() == [0.0, 0.0, 2.5, 2.5, 0.0, 0.0]
