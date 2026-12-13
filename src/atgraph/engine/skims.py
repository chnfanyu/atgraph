"""Skims: an exact float32 store and ActivitySim's skim wrappers.

ActivitySim 1.5.1 holds every skim as float32 (``Network_LOS.skim_dtype_name``) and its wrappers return
pandas Series of those float32 values, so expressions do float32 arithmetic wherever a skim meets a
Python scalar.  The wrappers here return the same values with the same dtype.

The store (``CompactSkimStore``) keeps each matrix in its smallest exact form: all-zero matrices are not
stored, dense ones as raw little-endian float32, sparse ones as sorted int32 cell keys with their float32
values (every cell whose bits are not +0.0).  Files are memory-mapped read-only, so worker processes
share one copy.  It is built once from the OMX files (``skim_store.build``) and its manifest records each
source's SHA-256.

A sparse lookup finds each cell by a binary search in the cell's row only (the matrix's row pointers), in a small
compiled loop (``_sparse_into``, numba: integer comparisons and a copy of the stored float32 bits, no arithmetic on
the values).  Lookups of the same cells in several matrices share the cells' sort (a plan per wrapper target), so
the searches walk the rows in order.  (ARC's 384 sparse matrices have 229 distinct key arrays, 191 of them used by
one matrix only, so sharing positions between matrices saves few searches; a search in the cell's row is about
six times faster than one over the whole key array.)

Besides single cells, the store hands out whole rows (``rows``: M[r, :]) and whole columns as rows (``rows_t``:
M[:, c]), the two ways the chooser-by-alternative grid reads a matrix (``grid``).  Columns come from a transposed
copy of the matrix, built on first use into ``<store>.transposed`` (the exact float32 bits, rearranged; one file per
matrix and source SHA-256, built under a lock and memory-mapped, so worker processes share it).

A mode choice spec asks a hundred matrices of one period for the same cells (each chooser's origin and
destination).  For such lookups the store also keeps a period's sparse matrices *by cell* (``by_cell``): the union
of their stored cells in ascending order and, for every such cell, a bit mask of the matrices that store it and
their values in the matrices' order -- the same stored cells, "per cell, its matrices" instead of "per matrix, its
cells".  One search then finds the cell for all the matrices asked (``_cells_into``: integer comparisons, bit
counts and copies of the stored float32 bits).  Like the transposed copies it is the store's own bits rearranged:
built on first use into ``<store>.cells`` under a lock (one set of files per period and the SHA-256 of its matrices'
names and sources) and memory-mapped.  It is smaller than the matrices' own files (a cell's key is kept once, not
once per matrix).

Definitions marked ``Adapted from ActivitySim`` are copied or adapted from its source; see ``THIRD_PARTY_NOTICES.md``.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
from pathlib import Path

import numba
import numpy as np
import pandas as pd

from .skim_store import FORMAT as STORE_FORMAT

CELLS_FORMAT = "atgraph-skim-cells-v1"  # a period's sparse matrices by cell (``CompactSkimStore.by_cell``)

# ActivitySim's one ``skim_dict`` records every key it looks up (``SkimDict.usage``, a set), and ``track_skim_usage``
# (#33) prints that set.  The engine's steps hold several SkimDict objects; ``usage_record`` is their union over this
# process in the order of first lookup, from which #33 rebuilds ActivitySim's set with ActivitySim's insertion order.
_USAGE_ORDER = []
_USAGE_SEEN = set()


def _touch(key):
    if key not in _USAGE_SEEN:
        _USAGE_SEEN.add(key)
        _USAGE_ORDER.append(key)


def usage_record():
    """This process's skim keys in order of first lookup: 2-D names, (name, period) tuples, 3-D base names."""
    return list(_USAGE_ORDER)


def usage_reset():
    """Start this process's record again (the engine's runner records each task's first lookups on their own)."""
    _USAGE_ORDER.clear()
    _USAGE_SEEN.clear()


class CompactSkimStore:
    """Exact float32 skims: zero / dense / sparse per matrix, memory-mapped."""

    def __init__(self, directory, transposed=None):
        self.directory = Path(directory)
        self.manifest = json.loads((self.directory / "MANIFEST.json").read_text())
        if self.manifest.get("format") != STORE_FORMAT:
            raise ValueError(f"{directory}: not a skim store of this version (format {self.manifest.get('format')!r})")
        self.Z = int(self.manifest["Z"])
        self.labels = np.asarray(self.manifest["labels"], dtype=np.int64)
        self.kind = {name: row["kind"] for name, row in self.manifest["matrices"].items()}
        self._source = {name: row.get("source_sha256", "") for name, row in self.manifest["matrices"].items()}
        self._maps = {}
        self._tmaps = {}
        self._ptrs = {}
        self._cells = {}
        self.transposed = Path(transposed) if transposed else Path(f"{self.directory}.transposed")
        self.cells_directory = Path(f"{self.directory}.cells")
        # zone id -> position, vectorised (zone ids are not assumed contiguous)
        self._order = np.argsort(self.labels, kind="stable")
        self._sorted = self.labels[self._order]

    def memo_key(self):
        """What the store's values are, for results kept by their inputs (``memo``): its directory and its manifest
        (each matrix's kind and the checksum of its source)."""
        key = getattr(self, "_memo_key", None)
        if key is None:
            text = json.dumps(self.manifest, sort_keys=True).encode()
            key = self._memo_key = ("skim store", str(self.directory), hashlib.sha256(text).hexdigest())
        return key

    def positions(self, zone_ids):
        z = np.asarray(zone_ids, dtype=np.int64)
        i = np.searchsorted(self._sorted, z)
        i_c = np.minimum(i, len(self._sorted) - 1)
        if not (self._sorted[i_c] == z).all():
            bad = z[self._sorted[i_c] != z]
            raise KeyError(f"zone ids not in the skims: {bad[:5].tolist()}")
        return self._order[i_c]

    def _arrays(self, name):
        hit = self._maps.get(name)
        if hit is None:
            kind = self.kind[name]
            if kind == "dense":
                hit = np.memmap(self.directory / f"{name}.f32", dtype="<f4", mode="r", shape=(self.Z, self.Z)).view(
                    np.ndarray
                )
            elif kind == "sparse":
                keys = np.memmap(self.directory / f"{name}.keys.i32", dtype="<i4", mode="r").view(np.ndarray)
                vals = np.memmap(self.directory / f"{name}.vals.f32", dtype="<f4", mode="r").view(np.ndarray)
                hit = (keys, vals)
            self._maps[name] = hit
        return hit

    def has(self, name):
        return name in self.kind

    def cells(self, name, rows, cols, plan=None):
        """float32 values M[rows, cols] (positions), exact source bits.  ``plan``, a one-item list shared by lookups
        of the same cells in several matrices, holds the cells' sort for the sparse ones (filled by the first)."""
        kind = self.kind[name]
        r = np.asarray(rows, dtype=np.int64)
        c = np.asarray(cols, dtype=np.int64)
        if kind == "zero":
            return np.zeros(r.shape, dtype=np.float32)
        if kind == "dense":
            return np.asarray(self._arrays(name)[r, c], dtype=np.float32)
        out = np.zeros(r.shape, dtype=np.float32)
        if out.size:
            if plan is None:
                order, ks = self.plan(r, c)
            else:
                if plan[0] is None:
                    plan[0] = self.plan(r, c)
                order, ks = plan[0]
            self.into(name, ks, order, out.reshape(-1))
        return out

    def into(self, name, keys, at, out):
        """M's cells written into ``out`` (flat float32, +0.0 where they go): ``out[at[i]]`` = M at the cell key
        ``keys[i]`` (row * Z + column, int32; in ascending order the searches walk the rows in order).  A sparse
        matrix's cells that are not stored are +0.0 and are not written; an all-zero matrix writes nothing."""
        kind = self.kind[name]
        if kind == "zero" or not len(keys):
            return
        if kind == "dense":
            out[at] = self._arrays(name).reshape(-1)[keys]
            return
        k, v = self._arrays(name)
        if len(k):
            _sparse_into(k, v, self._indptr(name, k), self.Z, keys, at, out)

    def rows(self, name, rows):
        """float32 M[rows, :] (row positions), shape (len(rows), Z), exact source bits."""
        r = np.asarray(rows, dtype=np.int64)
        kind = self.kind[name]
        if kind == "zero":
            return np.zeros((len(r), self.Z), dtype=np.float32)
        if kind == "dense":
            return np.asarray(self._arrays(name)[r], dtype=np.float32)
        keys, vals = self._arrays(name)
        return _sparse_rows(keys, vals, self._indptr(name, keys), r, self.Z)

    def _indptr(self, name, keys, transposed=False):
        """Row pointers of a sparse matrix (or of its transposed copy): row r's cells are keys[p[r]:p[r + 1]]."""
        hit = self._ptrs.get((name, transposed))
        if hit is None:
            hit = self._ptrs[(name, transposed)] = np.searchsorted(
                keys, (np.arange(self.Z + 1, dtype=np.int64) * self.Z).astype(np.int32)
            )
        return hit

    def plan(self, rows, cols):
        """What sparse lookups of the cells M[rows, cols] share, whatever the matrix: the cell keys in ascending order
        and that order (``cells``' ``plan``)."""
        k = (np.asarray(rows, dtype=np.int64) * self.Z + np.asarray(cols, dtype=np.int64)).astype(np.int32)
        order = np.argsort(k, kind="stable")
        return order, k[order]

    def rows_t(self, name, cols):
        """float32 M[:, cols].T (column positions), shape (len(cols), Z), exact source bits: row i is column
        cols[i], read from the transposed copy."""
        c = np.asarray(cols, dtype=np.int64)
        kind = self.kind[name]
        if kind == "zero":
            return np.zeros((len(c), self.Z), dtype=np.float32)
        hit = self._tmaps.get(name)
        if hit is None:
            hit = self._tmaps[name] = self._open_transposed(name)
        if kind == "dense":
            return np.asarray(hit[c], dtype=np.float32)
        return _sparse_rows(hit[0], hit[1], self._indptr(name, hit[0], transposed=True), c, self.Z)

    def _open_transposed(self, name):
        """The transposed copy of a matrix, memory-mapped; built (under a lock, written whole, then renamed into
        place) when it is not there yet."""
        stem = f"{name}.{self._source[name][:16]}"
        paths = (
            [self.transposed / f"{stem}.T.f32"]
            if self.kind[name] == "dense"
            else [self.transposed / f"{stem}.T.keys.i32", self.transposed / f"{stem}.T.vals.f32"]
        )
        if not all(p.exists() for p in paths):
            self.transposed.mkdir(parents=True, exist_ok=True)
            with open(self.transposed / f"{stem}.lock", "a+") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                if not all(p.exists() for p in paths):
                    if self.kind[name] == "dense":
                        arrays = [np.ascontiguousarray(self._arrays(name).T)]
                    else:
                        keys, vals = self._arrays(name)
                        k = keys.astype(np.int64)
                        tkeys = (k % self.Z) * self.Z + k // self.Z
                        order = np.argsort(tkeys, kind="stable")
                        arrays = [tkeys[order].astype(np.int32), vals[order]]
                    for path, array in zip(paths, arrays):
                        tmp = path.with_name(f"{path.name}.tmp{os.getpid()}")
                        array.astype(array.dtype.newbyteorder("<")).tofile(tmp)
                        os.replace(tmp, path)
        if self.kind[name] == "dense":
            return np.memmap(paths[0], dtype="<f4", mode="r", shape=(self.Z, self.Z)).view(np.ndarray)
        keys = np.memmap(paths[0], dtype="<i4", mode="r").view(np.ndarray)
        vals = np.memmap(paths[1], dtype="<f4", mode="r").view(np.ndarray)
        if len(keys) != len(self._arrays(name)[0]):
            raise ValueError(f"{paths[0]}: transposed copy does not match {name}")
        return keys, vals

    def by_cell(self, label):
        """The sparse matrices ``<key>__<label>`` by cell (module docstring; ``ByCell``), memory-mapped; built when
        they are not there yet.  None when the period has no sparse matrix."""
        hit = self._cells.get(label, False)
        if hit is False:
            hit = self._cells[label] = self._open_by_cell(label)
        return hit

    def _open_by_cell(self, label):
        suffix = f"__{label}"
        names = sorted(n for n, kind in self.kind.items() if kind == "sparse" and n.endswith(suffix))
        if not names:
            return None
        about = dict(
            format=CELLS_FORMAT, label=str(label), Z=self.Z, names=names, sources=[self._source[n] for n in names]
        )
        sig = hashlib.sha256(json.dumps(about, sort_keys=True).encode()).hexdigest()[:16]
        stem = f"{''.join(c if c.isalnum() else '_' for c in str(label))}.{sig}"
        directory = self.cells_directory
        parts = (("keys", "<i4", "i32"), ("mask", "<u8", "u64"), ("start", "<i8", "i64"), ("vals", "<f4", "f32"))
        paths = {part: directory / f"{stem}.{part}.{ext}" for part, _dtype, ext in parts}
        meta = directory / f"{stem}.json"  # written last: the set is whole, and checked, when it is there
        if not meta.exists():
            directory.mkdir(parents=True, exist_ok=True)
            with open(directory / f"{stem}.lock", "a+") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                if not meta.exists():
                    matrices = [self._arrays(n) for n in names]
                    arrays = dict(zip(("keys", "mask", "start", "vals"), _by_cell(self.Z, matrices)))
                    _by_cell_check(matrices, **arrays)  # every matrix read back: its cells and its bits
                    for part, dtype, _ext in parts:
                        tmp = paths[part].with_name(f"{paths[part].name}.tmp{os.getpid()}")
                        arrays[part].astype(dtype, copy=False).tofile(tmp)
                        os.replace(tmp, paths[part])
                    about.update(
                        cells=len(arrays["keys"]), words=int(arrays["mask"].shape[1]), stored=len(arrays["vals"])
                    )
                    tmp = meta.with_name(f"{meta.name}.tmp{os.getpid()}")
                    tmp.write_text(json.dumps(about, indent=1))
                    os.replace(tmp, meta)
        about = json.loads(meta.read_text())
        if about.get("format") != CELLS_FORMAT or about.get("names") != names:
            raise ValueError(f"{meta}: not this period's matrices by cell")
        cells, words, stored = int(about["cells"]), int(about["words"]), int(about["stored"])
        maps = {part: np.memmap(paths[part], dtype=dtype, mode="r").view(np.ndarray) for part, dtype, _ext in parts}
        if (
            len(maps["keys"]) != cells
            or len(maps["mask"]) != cells * words
            or len(maps["start"]) != cells + 1
            or len(maps["vals"]) != stored
            or stored != sum(int(self.manifest["matrices"][n]["nnz"]) for n in names)
        ):
            raise ValueError(f"{meta}: the files do not match the store")
        indptr = np.searchsorted(maps["keys"], (np.arange(self.Z + 1, dtype=np.int64) * self.Z).astype(np.int32))
        return ByCell(
            maps["keys"],
            indptr.astype(np.int64),
            maps["mask"].reshape(cells, words),
            maps["start"],
            maps["vals"],
            {n[: -len(suffix)]: j for j, n in enumerate(names)},
        )

    def into_by_cell(self, label, keys, cell_keys, at, rows, out):
        """``into`` for several sparse matrices of one period at once: ``out[rows[j], at[i]]`` = the matrix
        ``<keys[j]>__<label>`` at the cell key ``cell_keys[i]``.  ``out`` (float32, a row per matrix) is +0.0 where
        the cells go: a cell a matrix does not store has +0.0 there afterwards, as ``into`` leaves it.  One search
        per cell, and none for a cell equal to the one before it (ascending cell keys put equal cells together)."""
        cells = self.by_cell(label)
        if cells is None or not len(keys) or not len(cell_keys):
            return
        ask = cells.asked.get(keys)
        if ask is None:
            bits = np.array([cells.bit[key] for key in keys], dtype=np.int64)
            order = np.argsort(bits, kind="stable")
            ask = cells.asked[keys] = (order, bits[order] >> 6, (bits[order] & 63).astype(np.uint64))
        order, word, bit = ask
        _cells_into(
            cells.keys,
            cells.indptr,
            cells.mask,
            cells.start,
            cells.vals,
            self.Z,
            cell_keys,
            at,
            word,
            bit,
            np.asarray(rows, dtype=np.int64)[order],
            out,
        )


class ByCell:
    """A period's sparse matrices by cell: ``keys`` the union of their stored cells (ascending cell keys), ``indptr``
    its row pointers, ``mask[p]`` the matrices that store cell ``keys[p]`` (bit ``b`` of word ``w``: matrix
    ``64 w + b`` of the period's sparse matrices in sorted name order), ``vals[start[p]:start[p + 1]]`` their values
    in that order; ``bit`` each matrix's number by its key (its name without the period)."""

    __slots__ = ("asked", "bit", "indptr", "keys", "mask", "start", "vals")

    def __init__(self, keys, indptr, mask, start, vals, bit):
        self.keys, self.indptr, self.mask, self.start, self.vals, self.bit = keys, indptr, mask, start, vals, bit
        self.asked = {}  # a tuple of keys -> their order by bit, words and bits (``into_by_cell``)


def _by_cell(z, matrices):
    """Sparse matrices of one zone system ([(ascending int32 cell keys, float32 values)], in the order of their
    bits) by cell: (the union of their cells, ascending; each cell's bit mask, a uint64 word per 64 matrices; each
    cell's first value's place, with the total at the end; the values, cell by cell in the matrices' order)."""
    mark = np.zeros(z * z, dtype=np.bool_)
    for keys, _vals in matrices:
        mark[keys] = True
    union = np.flatnonzero(mark).astype(np.int32)
    rank = np.cumsum(mark, dtype=np.int64) - 1  # a cell's place in the union
    del mark
    n = len(union)
    words = max(1, (len(matrices) + 63) // 64)
    mask = np.zeros((n, words), dtype=np.uint64)
    count = np.zeros(n, dtype=np.int64)
    for j, (keys, _vals) in enumerate(matrices):
        at = rank[keys]
        count[at] += 1  # a matrix stores a cell once
        mask[at, j >> 6] |= np.uint64(1) << np.uint64(j & 63)
    start = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(count, out=start[1:])
    del count
    vals = np.empty(int(start[-1]), dtype=np.float32)
    cursor = start[:-1].copy()
    for keys, values in matrices:  # in the bits' order: a cell's values come in the order of its bits
        at = rank[keys]
        vals[cursor[at]] = values
        cursor[at] += 1
    if not np.array_equal(cursor, start[1:]):
        raise ValueError("by cell: a stored cell was lost")
    return union, mask, start, vals


def _by_cell_check(matrices, keys, mask, start, vals):
    """Every matrix read back from the cells (``_by_cell``'s arrays): the cells whose mask has its bit are its cell
    keys, and their values at the places the bits give are its float32 bits.  Raises where one is not."""
    cursor = start[:-1].copy()
    for j, (own_keys, own_vals) in enumerate(matrices):
        has = ((mask[:, j >> 6] >> np.uint64(j & 63)) & np.uint64(1)).astype(np.bool_)
        if not np.array_equal(keys[has], own_keys):
            raise ValueError(f"by cell: matrix {j} does not come back with its cells")
        at = cursor[has]
        if not np.array_equal(vals[at].view(np.int32), np.asarray(own_vals).view(np.int32)):
            raise ValueError(f"by cell: matrix {j} does not come back with its values")
        cursor[has] = at + 1
    if not np.array_equal(cursor, start[1:]):
        raise ValueError("by cell: values that belong to no matrix")


_ONE = np.uint64(1)
_B1, _B2, _B4 = np.uint64(0x5555555555555555), np.uint64(0x3333333333333333), np.uint64(0x0F0F0F0F0F0F0F0F)
_B8, _S1, _S2, _S4, _S56 = np.uint64(0x0101010101010101), np.uint64(1), np.uint64(2), np.uint64(4), np.uint64(56)


@numba.njit(cache=True, nogil=True, inline="always")
def _bits_set(x):
    """The number of bits set in a uint64 (integer arithmetic)."""
    x = x - ((x >> _S1) & _B1)
    x = (x & _B2) + ((x >> _S2) & _B2)
    x = (x + (x >> _S4)) & _B4
    return np.int64((x * _B8) >> _S56)


@numba.njit(cache=True, nogil=True)
def _cells_into(keys, indptr, mask, start, vals, z, cells, at, word, bit, rows, out):
    """out[rows[j], at[i]] = the value of cell ``cells[i]`` (row * z + column) in the matrix of bit ``bit[j]`` of
    word ``word[j]`` (the matrices asked, in the order of their bits; ``ByCell``): a binary search for the cell
    among its row's cells of the union, then for each matrix asked a bit test and, where the bit is set, the count
    of the bits below it -- the value's place among the cell's values.  A cell equal to the one before takes its
    values; a cell that is not in the union leaves ``out`` as it is, a matrix that does not store a cell of the
    union gets +0.0."""
    n = rows.shape[0]
    buf = np.zeros(n, dtype=np.float32)
    prev = -1
    found = False
    for i in range(cells.shape[0]):
        k = cells[i]
        if k != prev:
            prev = k
            r = k // z
            lo = indptr[r]
            end = indptr[r + 1]
            hi = end
            while lo < hi:
                mid = (lo + hi) >> 1
                if keys[mid] < k:
                    lo = mid + 1
                else:
                    hi = mid
            found = lo < end and keys[lo] == k
            if found:
                base = start[lo]
                done = 0
                below = 0  # the bits set in the words before word ``done``
                for j in range(n):
                    w = word[j]
                    while done < w:
                        below += _bits_set(mask[lo, done])
                        done += 1
                    m = mask[lo, w]
                    b = bit[j]
                    if (m >> b) & _ONE:
                        buf[j] = vals[base + below + _bits_set(m & ((_ONE << b) - _ONE))]
                    else:
                        buf[j] = 0.0
        if found:
            t = at[i]
            for j in range(n):
                out[rows[j], t] = buf[j]


@numba.njit(cache=True, nogil=True)
def _sparse_into(keys, vals, indptr, z, cells, at, out):
    """out[at[i]] = the stored value of cell ``cells[i]`` (row * z + column) for each stored cell: a binary search
    for the cell key among its row's keys (``keys[indptr[row]:indptr[row + 1]]``, ascending); a cell not stored
    leaves out as it is."""
    for i in range(cells.shape[0]):
        k = cells[i]
        r = k // z
        lo = indptr[r]
        end = indptr[r + 1]
        hi = end
        while lo < hi:
            mid = (lo + hi) >> 1
            if keys[mid] < k:
                lo = mid + 1
            else:
                hi = mid
        if lo < end and keys[lo] == k:
            out[at[i]] = vals[lo]


def _sparse_rows(keys, vals, indptr, rows, Z):
    """Whole rows of a sparse matrix (cell keys row * Z + col, ascending; ``indptr`` its row pointers), dense float32
    (len(rows), Z)."""
    out = np.zeros((len(rows), Z), dtype=np.float32)
    for i, r in enumerate(rows.tolist()):
        lo, hi = indptr[r], indptr[r + 1]
        if hi > lo:
            out[i, keys[lo:hi] - r * Z] = vals[lo:hi]
    return out


NOT_IN_SKIM_ZONE_ID = -1  # ActivitySim's zone id for "no zone" (e.g. no school location): lookups give NaN


class SkimDict:
    """``activitysim.core.skim_dictionary.SkimDict`` over a store: 2-D keys and stacked (key, period) keys, float32
    values as ActivitySim's.  (``_out`` is the one place where a subclass can widen them.)"""

    def __init__(self, store):
        self.store = store
        self.usage = set()

    def _out(self, values):
        return values

    def lookup(self, orig, dest, key):
        """ActivitySim's ``SkimDict.lookup``: zone id -1 on either side gives NaN in the skim's dtype
        (``np.where(in_skim, result, NOT_IN_SKIM_NAN).astype(dtype)``); any other zone id must be in the skims."""
        o, d = np.asarray(orig, dtype=np.int64), np.asarray(dest, dtype=np.int64)
        missing = (o == NOT_IN_SKIM_ZONE_ID) | (d == NOT_IN_SKIM_ZONE_ID)
        if not missing.any():
            return self.gather_2d(key, self.store.positions(o), self.store.positions(d))
        stand_in = self.store.labels[0]
        out = self.gather_2d(
            key,
            self.store.positions(np.where(missing, stand_in, o)),
            self.store.positions(np.where(missing, stand_in, d)),
        )
        return np.where(missing, np.nan, out).astype(out.dtype)

    def lookup_3d(self, orig, dest, dim3, key):
        """Stacked lookup: the matrix ``{key}__{dim3}`` for each element."""
        dim3 = np.asarray(dim3, dtype=object)
        return self.gather_3d(key, self.store.positions(orig), self.store.positions(dest), period_groups(dim3))

    def gather_2d(self, key, rows, cols, plan=None):
        """``lookup`` with zone positions already resolved.  A (key, period) tuple names one matrix of a
        stack, as ActivitySim's block offsets do (``od_skims['SOV_FREE_TIME', 'MD']``)."""
        self.usage.add(key)
        _touch(key)
        name = f"{key[0]}__{key[1]}" if isinstance(key, tuple) else key
        if isinstance(key, tuple) and len(key) != 2:
            raise KeyError(f"skim key {key!r}: a stacked key is (name, period)")
        if not self.store.has(name):
            raise KeyError(f"skim {key!r} not in the skims")
        return self._out(self.store.cells(name, rows, cols, plan))

    def gather_3d(self, key, rows, cols, groups, plans=None):
        """``lookup_3d`` with zone positions and period groups already resolved (``plans``: each group's ``cells``
        plan holder, by label)."""
        self.usage.add(key)
        _touch(key)
        out = np.empty(len(rows), dtype=np.float32)
        for label, idx in groups:
            name = f"{key}__{label}"
            if not self.store.has(name):
                raise KeyError(f"3d skim {name!r} not in the skims")
            out[idx] = self.store.cells(name, rows[idx], cols[idx], None if plans is None else plans.get(label))
        return self._out(out)

    def memo_key(self):
        return (type(self).__name__, self.store.memo_key())

    def wrap(self, orig_key, dest_key):
        return SkimWrapper(self, orig_key, dest_key)

    def wrap_3d(self, orig_key, dest_key, dim3_key):
        return Skim3dWrapper(self, orig_key, dest_key, dim3_key)


def period_groups(labels):
    """[(label, positions)] for an array of period labels, in order of first appearance (hash factorisation)."""
    codes, uniques = pd.factorize(np.asarray(labels, dtype=object))
    return [(label, np.flatnonzero(codes == k)) for k, label in enumerate(uniques)]


def _column_groups(column):
    """``period_groups`` of a table column; categorical columns by their codes (labels as ``astype(str)``)."""
    if isinstance(column.dtype, pd.CategoricalDtype):
        codes = column.cat.codes.to_numpy()
        if (codes < 0).any():
            raise ValueError("period column has missing values")
        u, first = np.unique(codes, return_index=True)
        cats = column.cat.categories
        return [(str(cats[c]), np.flatnonzero(codes == c)) for c in u[np.argsort(first, kind="stable")]]
    return period_groups(column.to_numpy(dtype=object))


def _zone_ids(series):
    """A key column as integer zone ids (ActivitySim casts with ``astype('int')``)."""
    return series.astype("int").to_numpy()


class SkimWrapper:
    """``skims[key]`` -> float32 Series of M[df[orig_key], df[dest_key]] (ActivitySim's ``SkimWrapper``).

    The zone positions of the target are resolved once in ``set_df`` and each skim's values are kept
    for that target; every call still returns a new Series (values cannot leak between expressions).
    """

    def __init__(self, skim_dict, orig_key, dest_key):
        self.skim_dict, self.orig_key, self.dest_key = skim_dict, orig_key, dest_key
        self.df = None

    def memo_key(self):
        """The wrapper as an input of a kept result (``memo``): its skims and its key columns."""
        return (self.skim_dict.memo_key(), self.orig_key, self.dest_key)

    def memo_columns(self):
        """The columns of the rows the wrapper reads by itself."""
        return (self.orig_key, self.dest_key)

    def set_df(self, df, shared=None):
        for k in (self.orig_key, self.dest_key):
            if k not in df:
                raise KeyError(f"skim key column {k!r} not in df")
        self.df = df
        self._o = _positions(self.skim_dict.store, df, self.orig_key, shared)
        self._d = _positions(self.skim_dict.store, df, self.dest_key, shared)
        self._cache = {}
        self._plans = {}
        return self

    def _values(self, key, reverse):
        hit = self._cache.get((key, reverse))
        if hit is None:
            rows, cols = (self._d, self._o) if reverse else (self._o, self._d)
            plan = self._plans.setdefault(reverse, [None])
            hit = self._cache[(key, reverse)] = self.skim_dict.gather_2d(key, rows, cols, plan)
        return hit

    def lookup(self, key, reverse=False):
        if self.df is None:
            raise RuntimeError("call set_df first")
        return pd.Series(self._values(key, reverse).copy(), index=self.df.index)

    def reverse(self, key):
        return self.lookup(key, reverse=True)

    def max(self, key):
        return pd.Series(np.maximum(self._values(key, True), self._values(key, False)), index=self.df.index)

    def __getitem__(self, key):
        return self.lookup(key)


class Skim3dWrapper:
    """``skims[key]`` -> float32 Series of M_{key, df[dim3_key]}[df[orig_key], df[dest_key]]."""

    # Adapted from ActivitySim 1.5.1: activitysim/core/skim_dictionary.py (BSD-3-Clause).
    def __init__(self, skim_dict, orig_key, dest_key, dim3_key):
        self.skim_dict = skim_dict
        self.orig_key, self.dest_key, self.dim3_key = orig_key, dest_key, dim3_key
        self.df = None

    def memo_key(self):
        return (self.skim_dict.memo_key(), self.orig_key, self.dest_key, self.dim3_key)

    def memo_columns(self):
        return (self.orig_key, self.dest_key, self.dim3_key)

    def set_df(self, df, shared=None):
        for k in (self.orig_key, self.dest_key, self.dim3_key):
            if k not in df:
                raise KeyError(f"skim key column {k!r} not in df")
        self.df = df
        store = self.skim_dict.store
        self._o = _positions(store, df, self.orig_key, shared)
        self._d = _positions(store, df, self.dest_key, shared)
        key = ("groups", self.dim3_key)
        if shared is not None and key in shared:
            self._groups = shared[key]
        else:
            self._groups = _column_groups(df[self.dim3_key])
            if shared is not None:
                shared[key] = self._groups
        self._cache = {}
        self._plans = None
        return self

    def __getitem__(self, key):
        if self.df is None:
            raise RuntimeError("call set_df first")
        hit = self._cache.get(key)
        if hit is None:
            if self._plans is None:
                self._plans = {label: [None] for label, _ in self._groups}
            hit = self._cache[key] = self.skim_dict.gather_3d(key, self._o, self._d, self._groups, self._plans)
        return pd.Series(hit.copy(), index=self.df.index)


def _positions(store, df, column, shared):
    """Skim positions of a key column's zone ids, computed once per table when ``shared`` is given."""
    key = ("positions", id(store), column)
    if shared is not None and key in shared:
        return shared[key]
    out = store.positions(_zone_ids(df[column]))
    if shared is not None:
        shared[key] = out
    return out


def set_skim_wrapper_targets(df, skims):
    """``activitysim.core.simulate.set_skim_wrapper_targets`` for a dict of wrappers; the wrappers share the zone
    positions and period groups of the table's columns (computed once per call)."""
    shared = {}
    for skim in skims.values() if isinstance(skims, dict) else skims:
        if isinstance(skim, (SkimWrapper, Skim3dWrapper)):
            skim.set_df(df, shared)
        elif hasattr(skim, "set_df"):
            skim.set_df(df)
