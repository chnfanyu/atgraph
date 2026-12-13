"""The sum of a shard's table files in one buffer kept from table to table: the faster twin of ``stage5.sum_tables``.

``stage5.sum_tables`` makes, for every table, a zones x zones array by ``np.bincount`` of all the files' cells (in
the files' order, each file's cells in their order), and then scans it for the cells that are not zero: a region of
5,922 zones has 35 million cells a table, so every table costs a fresh array of 280 MB and a scan of all of it.  Here
one such array is kept for the whole call, the cells are added into it by a compiled loop in the same order --
np.bincount adds each weight to its bin one after the other, from 0.0 -- the cells touched are noted as they come,
and afterwards only they are read, in the order of their keys, and set back to 0.0.  A cell's sum is the same
additions in the same order, so the same bits; the cells kept are those whose sum is not 0.0, as before, in the
order of their keys.  Keys outside the zones x zones range go to the plain function (np.bincount would make room
for them, or refuse a negative one).
"""

from __future__ import annotations

import numba as nb
import numpy as np

from . import replay as RUN


@nb.njit(cache=True)
def _add(dense, touched, order, m, keys, values):
    """keys' values added into dense one after the other; a key met for the first time is noted in order[m]."""
    for i in range(keys.shape[0]):
        k = keys[i]
        if not touched[k]:
            touched[k] = True
            order[m] = k
            m += 1
        dense[k] += values[i]
    return m


@nb.njit(cache=True)
def _taken(dense, touched, keys, z):
    """For the touched keys in ascending order: the cells whose sum is not 0.0, as (o, d, v); every touched cell set
    back to 0.0 and not touched."""
    n = 0
    for j in range(keys.shape[0]):
        if dense[keys[j]] != 0.0:
            n += 1
    o = np.empty(n, np.int64)
    d = np.empty(n, np.int64)
    v = np.empty(n, np.float64)
    n = 0
    for j in range(keys.shape[0]):
        k = keys[j]
        x = dense[k]
        if x != 0.0:
            o[n] = k // z
            d[n] = k % z
            v[n] = x
            n += 1
        dense[k] = 0.0
        touched[k] = False
    return o, d, v


def sum_tables(paths, zones):
    """``stage5.sum_tables``: the sum of the tables in ``paths``, in their order, table by table."""
    from . import stage5 as S5

    z = int(zones)
    zz = z * z
    parts = {}
    for path in paths:
        for name, (o, dd, v) in RUN.load_tables(path).items():
            k = np.asarray(o, np.int64) * z + np.asarray(dd, np.int64)
            if len(k) and (int(k.min()) < 0 or int(k.max()) >= zz):
                return S5.sum_tables.plain(paths, zones)
            parts.setdefault(name, []).append((k, np.ascontiguousarray(v, dtype=np.float64)))
    out = {}
    if not parts:
        return out
    dense = np.zeros(zz)
    touched = np.zeros(zz, dtype=np.bool_)
    for name, items in parts.items():
        total = sum(len(k) for k, _ in items)
        if total == 0:  # np.bincount of no cells gives integer zeros, whatever the weights: an empty table's v is int64
            out[name] = (np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0, np.int64))
            continue
        order = np.empty(total, dtype=np.int64)
        m = 0
        for k, v in items:
            m = _add(dense, touched, order, m, k, v)
        out[name] = _taken(dense, touched, np.sort(order[:m]), z)
    return out
