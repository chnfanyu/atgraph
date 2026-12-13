"""Results of row-separable computations kept for the rest of a shard (shared rows).

Within one shard the expected tables run the same steps again and again -- every world k, the forms check's worlds,
the second wave of #26's samples -- and most rows come back with the inputs they had before: a trip whose tour mode
differs between two worlds samples the same zones when the spec reads the tour mode only in comparisons that come out
the same for both modes.  A computation is row-separable when a row's result depends on the row's own inputs and on
the call's, never on the other rows of the call; the grid's evaluations are (element by element, and per row).  Such
a computation can keep each row's result under a key of those inputs and give it back when the key comes again.

A row's key has three parts:

* the call: what every row of the call shares -- the entry, the spec and its coefficients by content, the call's
  other inputs, the locals the expressions name (scalars by value, arrays and frames by content, other objects by
  their ``memo_key()``), the names and dtypes of the columns read; a 256-bit BLAKE2b digest of all of it;
* the row: the values of the columns the computation reads (the caller gives them: ActivitySim's
  ``drop_unused_columns``), except that a column read only in comparisons with constants (``==``, ``!=``, ``in``,
  ``isin``) enters as those comparisons' values -- the tour mode of a spec that only asks whether it is WALK or BIKE
  enters as two booleans (``column_plan``);
* the row's random stream, for a computation that draws: the seed of the row's stream and its offset at the call's
  start (two rows with these equal draw the same numbers).

Rows are compared as bytes, never by a hash: a hit is a row whose inputs are, byte for byte, those of a row computed
earlier in the shard (or earlier in the same call: such a row is computed once).  A call this module cannot key -- a
local of a kind it does not know, a channel that cannot tell its positions -- runs as it would without sharing, and
is counted (``Memo.report``).

``sharing(mode)``: ``off`` keeps nothing; ``on`` takes the rows it has and computes the others; ``verify`` does that,
then computes every row again as without sharing, raises ``Mismatch`` if any row differs in any bit (or drew another
count of random numbers) and returns the rows computed without sharing.  A run keeps one shard in ``verify``: the
standing check that the keys hold every input.
"""

from __future__ import annotations

import ast
import hashlib
import pickle
import re
import time
import types
from contextlib import contextmanager

import numpy as np
import pandas as pd

MODES = ("off", "on", "verify")
MAX_BYTES = 1 << 30  # what one store keeps at most (results and keys); beyond, calls run without sharing

_IDENTIFIER = re.compile(r"[a-zA-Z_][a-zA-Z0-9_]*")  # ActivitySim's identifiers (``drop_unused_columns``)
_COMPARISONS = {ast.Eq: "==", ast.NotEq: "!=", ast.In: "in", ast.NotIn: "notin"}
_KEY_OVERHEAD = 120  # bytes of a kept row beside its results and its key: the bytes object and its place in the index
_ACTIVE = [None]


class Unkeyable(Exception):
    """An input this module cannot put in a key: the call runs without sharing."""


class Mismatch(RuntimeError):
    """In ``verify``: a row taken from the store differs from the row computed without sharing."""


@contextmanager
def sharing(mode="on", max_bytes=MAX_BYTES):
    """Shared rows for the code run inside (one store, dropped at the end): ``mode`` one of ``MODES``."""
    if mode not in MODES:
        raise ValueError(f"memo: mode {mode!r} is not one of {MODES}")
    previous = _ACTIVE[0]
    memo = None if mode == "off" else Memo(mode, max_bytes)
    _ACTIVE[0] = memo
    try:
        yield memo
    finally:
        _ACTIVE[0] = previous


def active():
    """The store in force (``sharing``), or None."""
    return _ACTIVE[0]


# ---------------------------------------------------------------- inputs as bytes


def _hasher():
    return hashlib.blake2b(digest_size=32)


def _values(h, values):
    """A column's or an index's values into the hasher, exactly (an object column by its pickled values)."""
    dtype = getattr(values, "dtype", None)
    if isinstance(dtype, pd.CategoricalDtype):
        codes = values.cat.codes if isinstance(values, pd.Series) else values.codes
        h.update(pickle.dumps(list(dtype.categories), protocol=4))
        h.update(repr(dtype.ordered).encode())
        h.update(np.ascontiguousarray(np.asarray(codes)).tobytes())
        return
    arr = np.asarray(values)
    h.update(str(arr.dtype).encode())
    if arr.dtype.kind in "biufcmM":
        h.update(np.ascontiguousarray(arr).tobytes())
    else:
        h.update(pickle.dumps(arr.tolist(), protocol=4))


def frame_digest(obj):
    """The content of a frame, Series, Index or array: names, dtypes, index and values (32 bytes)."""
    h = _hasher()
    h.update(type(obj).__name__.encode())
    if isinstance(obj, np.ndarray):
        h.update(repr(obj.shape).encode())
        _values(h, obj.ravel())
        return h.digest()
    if isinstance(obj, pd.Index):
        h.update(pickle.dumps([repr(name) for name in obj.names], protocol=4))
        for level in range(obj.nlevels):
            _values(h, obj.get_level_values(level))
        return h.digest()
    if isinstance(obj, pd.Series):
        obj = obj.to_frame(name=("series", obj.name))
    h.update(pickle.dumps([repr(c) for c in obj.columns], protocol=4))
    h.update(frame_digest(obj.index))
    for i in range(obj.shape[1]):
        _values(h, obj.iloc[:, i])
    return h.digest()


def describe(value):
    """``value`` as bytes for a call key: scalars by value, containers element by element, arrays and frames by their
    content (``frame_digest``), modules and plain functions by name, any other object by its ``memo_key()``."""
    if value is None or isinstance(value, (bool, int, float, str, bytes)):
        return repr((type(value).__name__, value)).encode()
    if isinstance(value, np.generic):
        return b"np:" + str(value.dtype).encode() + b":" + np.asarray(value).tobytes()
    if isinstance(value, (tuple, list)):
        return b"(" + type(value).__name__.encode() + b"|" + b"|".join(describe(v) for v in value) + b")"
    if isinstance(value, (set, frozenset)):
        return b"{" + b"|".join(sorted(describe(v) for v in value)) + b"}"
    if isinstance(value, dict):
        return b"<" + b"|".join(sorted(describe(k) + b"=" + describe(v) for k, v in value.items())) + b">"
    if isinstance(value, (np.ndarray, pd.DataFrame, pd.Series, pd.Index)):
        if isinstance(value, np.ndarray) and value.dtype.kind == "O":
            raise Unkeyable("an object array among the inputs")
        return b"frame:" + frame_digest(value)
    if isinstance(value, types.ModuleType):
        return b"module:" + value.__name__.encode()
    if isinstance(value, np.ufunc):
        return b"ufunc:" + value.__name__.encode()
    if isinstance(value, (types.BuiltinFunctionType, types.FunctionType)):
        qualname = getattr(value, "__qualname__", "")
        if "<" in qualname or getattr(value, "__closure__", None):
            raise Unkeyable(f"the function {qualname}: a lambda or a closure")
        return b"function:" + f"{value.__module__}.{qualname}".encode()
    key = getattr(value, "memo_key", None)
    if callable(key):
        return type(value).__name__.encode() + b":" + describe(key())
    raise Unkeyable(f"an input of type {type(value).__name__}")


# ---------------------------------------------------------------- the columns a spec reads, and how


def expressions(spec):
    """The spec's expressions (the first level of its index, as the engine reads them)."""
    return [str(e) for e in (spec.index.get_level_values(0) if isinstance(spec.index, pd.MultiIndex) else spec.index)]


_NO = object()


def _constant(node, env):
    """The constant an AST node stands for -- a literal, a negative number, a list, tuple or set of them, or a name
    of the locals with such a value -- or ``_NO``."""
    if isinstance(node, ast.Constant) and isinstance(node.value, (str, int, float, bool)):
        return node.value
    if (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, ast.USub)
        and isinstance(node.operand, ast.Constant)
        and isinstance(node.operand.value, (int, float))
        and not isinstance(node.operand.value, bool)
    ):
        return -node.operand.value
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        values = [_constant(e, env) for e in node.elts]
        if all(v is not _NO and not isinstance(v, tuple) for v in values):
            return tuple(values)
        return _NO
    if isinstance(node, ast.Name) and env is not None and node.id in env:
        v = env[node.id]
        if isinstance(v, (np.integer, np.floating, np.bool_)):
            return v.item()
        if isinstance(v, (str, int, float, bool)):
            return v
        if isinstance(v, (list, tuple)) and all(isinstance(x, (str, int, float, bool)) for x in v):
            return tuple(v)
    return _NO


def _comparison(node, parent, grand, env):
    """The comparison with a constant that the column reference ``node`` is an operand of: (symbol, constant), or
    None when the reference is used in any other way."""
    if isinstance(parent, ast.Compare) and len(parent.ops) == 1 and type(parent.ops[0]) in _COMPARISONS:
        symbol = _COMPARISONS[type(parent.ops[0])]
        if parent.left is node:
            other = parent.comparators[0]
        elif parent.comparators[0] is node and symbol in ("==", "!="):
            other = parent.left
        else:
            return None
        value = _constant(other, env)
        if value is _NO or (symbol in ("in", "notin")) != isinstance(value, tuple):
            return None
        return (symbol, value)
    if (
        isinstance(parent, ast.Attribute)
        and parent.value is node
        and parent.attr == "isin"
        and isinstance(grand, ast.Call)
        and grand.func is parent
        and len(grand.args) == 1
        and not grand.keywords
    ):
        value = _constant(grand.args[0], env)
        if isinstance(value, tuple):
            return ("in", value)
    return None


def _parents(tree):
    parents = {}
    for p in ast.walk(tree):
        for child in ast.iter_child_nodes(p):
            parents[id(child)] = p
    return parents


def _frame_column(node, parents):
    """(the column a ``df`` name is read for, the node of that read) for ``df.c`` and ``df['c']``; else None."""
    p = parents.get(id(node))
    if isinstance(p, ast.Attribute) and p.value is node:
        return p.attr, p
    if isinstance(p, ast.Subscript) and p.value is node and isinstance(p.slice, ast.Constant):
        return p.slice.value, p
    return None


def column_plan(exprs, columns, env=None, raw=(), known=()):
    """How each of ``columns`` enters a row's key: None (its value), or the comparisons with constants it is read in
    when every reference to it in ``exprs`` is such a comparison.

    The plan errs towards the value.  A column enters by its value when: it is in ``raw`` (columns something reads
    without the expressions saying so: a skim wrapper's key columns); no expression names it; an expression that
    names it cannot be parsed, or names it other than as ``df.c`` or ``df['c']`` (a pandas row: other than as the bare
    name); ``c_chooser`` is named (the long table's name for a chooser column that an alternative also has).  And
    every column enters by its value when an '@' expression reads ``df`` other than for a column of ``columns`` or
    ``known`` (the names the frame serves besides: the alternatives' columns) -- the frame as a whole, an attribute
    that is no column."""
    columns = list(columns)
    served = set(columns) | set(known)
    found = {c: [] for c in columns}
    by_value = set(raw) & set(columns)
    for e in exprs:
        at = e.startswith("@") or (e.startswith("_") and "@" in e)
        source = (e.split("@", 1)[1] if at else e).strip()
        tokens = set(_IDENTIFIER.findall(e))
        named = [c for c in columns if c in tokens]
        by_value.update(c for c in columns if f"{c}_chooser" in tokens)
        try:
            tree = ast.parse(source, mode="eval")
        except SyntaxError:
            if at and "df" in tokens:
                return {c: None for c in columns}
            by_value.update(named)
            continue
        parents = _parents(tree)
        reads = {c: [] for c in named}
        for node in ast.walk(tree):
            if not isinstance(node, ast.Name):
                continue
            if at and node.id == "df":
                read = _frame_column(node, parents)
                if read is None or read[0] not in served:
                    return {c: None for c in columns}
                if read[0] in reads:
                    reads[read[0]].append(read[1])
            elif not at and node.id in reads:
                reads[node.id].append(node)
        for c in named:
            if not reads[c]:
                by_value.add(c)  # named, but not as a read of the column: a local, a temporary, a string
            for node in reads[c]:
                p = parents.get(id(node))
                cmp = _comparison(node, p, parents.get(id(p)) if p is not None else None, env)
                if cmp is None:
                    by_value.add(c)
                else:
                    found[c].append(cmp)
    return {c: (None if (c in by_value or not found[c]) else tuple(sorted(set(found[c]), key=repr))) for c in columns}


def _compare(series, comparisons):
    """The comparisons' values on a column, each as uint8 (pandas' ``==``, ``!=``, ``isin``)."""
    out = []
    for symbol, value in comparisons:
        if symbol == "==":
            a = series == value
        elif symbol == "!=":
            a = series != value
        elif symbol == "in":
            a = series.isin(list(value))
        else:
            a = ~series.isin(list(value))
        out.append(np.asarray(a, dtype=np.uint8))
    return out


# ---------------------------------------------------------------- the store


class _Table:
    """The rows kept under one call key: each row's key bytes -> its number; the rows' results, one array per result
    with a row per kept row; the count of random numbers each drew."""

    __slots__ = ("index", "arrays", "drawn", "size")

    def __init__(self):
        self.index, self.arrays, self.drawn, self.size = {}, None, np.zeros(0, dtype=np.int64), 0

    def append(self, keys, results, drawn):
        """Keep rows (their keys, their results, their draws); returns their numbers and the bytes they take."""
        n = len(keys)
        if self.arrays is None:
            self.arrays = [np.empty((max(64, n),) + a.shape[1:], dtype=a.dtype) for a in results]
            self.drawn = np.empty(max(64, n), dtype=np.int64)
        if len(results) != len(self.arrays) or any(
            a.dtype != kept.dtype or a.shape[1:] != kept.shape[1:] for a, kept in zip(results, self.arrays)
        ):
            raise RuntimeError("memo: one call key, results of two shapes: the call key misses an input")
        need = self.size + n
        if need > len(self.drawn):
            room = max(need, 2 * len(self.drawn))
            self.arrays = [
                np.concatenate([a, np.empty((room - len(a),) + a.shape[1:], dtype=a.dtype)]) for a in self.arrays
            ]
            self.drawn = np.concatenate([self.drawn, np.empty(room - len(self.drawn), dtype=np.int64)])
        for kept, a in zip(self.arrays, results):
            kept[self.size : need] = a
        self.drawn[self.size : need] = drawn
        numbers = np.arange(self.size, need)
        self.index.update(zip(keys, numbers.tolist()))
        self.size = need
        row_bytes = sum(a.dtype.itemsize * int(np.prod(a.shape[1:], dtype=np.int64)) for a in self.arrays) + 8
        return numbers, n * (row_bytes + _KEY_OVERHEAD) + sum(len(k) for k in keys)


class Memo:
    """One shard's store: per call key, the rows computed (``_Table``); and its counts per entry."""

    def __init__(self, mode, max_bytes=MAX_BYTES):
        self.mode = mode
        self.max_bytes = int(max_bytes)
        self.bytes_kept = 0
        self.tables = {}
        self.stats = {}
        self._plans = {}
        self._interned = {}

    def call(self, entry, n):
        """A call of ``entry`` on ``n`` rows: its rows are keyed in groups (``Call.group``), then it runs
        (``Call.run``)."""
        return Call(self, entry, int(n))

    def stat(self, entry):
        s = self.stats.get(entry)
        if s is None:
            s = self.stats[entry] = dict(
                calls=0,
                rows=0,
                hits=0,
                repeats=0,
                computed=0,
                not_shared=0,
                verified=0,
                seconds_sharing=0.0,
                seconds_computing=0.0,
                seconds_verifying=0.0,
                reasons={},
            )
        return s

    def report(self):
        """The store's numbers: per entry the calls and rows, the rows found in the store (``hits``), the rows equal
        to an earlier row of their own call (``repeats``), the rows computed, the calls that ran without sharing and
        why, the rows verified; the seconds spent on the keys and the store, on computing, on verifying."""
        entries = {}
        for entry, s in self.stats.items():
            entries[entry] = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in s.items()}
        return dict(
            mode=self.mode,
            bytes_kept=int(self.bytes_kept),
            max_bytes=self.max_bytes,
            call_keys=len(self.tables),
            entries=entries,
        )

    # -- a row's columns as bytes

    def _intern(self, values):
        """Python values as int64 numbers, one per distinct (type, value) met in this store (NaN: one per type)."""
        table = self._interned
        out = np.empty(len(values), dtype=np.int64)
        for i, v in enumerate(values):
            k = (type(v), "nan") if isinstance(v, float) and v != v else (type(v), v)
            try:
                number = table.get(k)
            except TypeError as e:
                raise Unkeyable(f"an unhashable value of type {type(v).__name__} in a column") from e
            if number is None:
                number = table[k] = len(table)
            out[i] = number
        return out

    def _column(self, series, comparisons):
        """A column's part of the rows' keys: (how it enters, for the call key; an (n, width) uint8 array)."""
        n = len(series)
        if comparisons is not None:
            parts = _compare(series, comparisons)
            return ("comparisons", comparisons), np.stack(parts, axis=1) if parts else np.zeros((n, 0), np.uint8)
        dtype = series.dtype
        if isinstance(dtype, pd.CategoricalDtype):
            names = list(dtype.categories)
            categories = self._intern(names)
            codes = np.asarray(series.cat.codes, dtype=np.int64)
            numbers = np.full(n, -1, dtype=np.int64)
            if len(categories):
                numbers = np.where(codes >= 0, categories[np.maximum(codes, 0)], -1)
            how = ("categories", bool(dtype.ordered), names)
            return how, np.ascontiguousarray(numbers.astype(np.int64)).view(np.uint8).reshape(n, 8)
        if isinstance(dtype, np.dtype) and dtype.kind in "biufcmM":
            a = np.ascontiguousarray(series.to_numpy())
            return ("bytes", str(dtype)), a.view(np.uint8).reshape(n, a.dtype.itemsize)
        if isinstance(dtype, np.dtype) and dtype.kind == "O":
            return ("objects",), self._intern(series.to_numpy(dtype=object)).view(np.uint8).reshape(n, 8)
        raise Unkeyable(f"a column of dtype {dtype}")

    def _plan(self, spec_key, exprs, columns, env, env_key, raw, known):
        k = (spec_key, tuple(columns), env_key, tuple(sorted(raw)), tuple(sorted(known)))
        plan = self._plans.get(k)
        if plan is None:
            plan = self._plans[k] = column_plan(exprs, columns, env, raw, known)
        return plan


class Call:
    """One call of an entry: its rows keyed in groups (``group``), each group under its own call key; then ``run``."""

    def __init__(self, memo, entry, n):
        self.memo, self.entry, self.n = memo, entry, n
        self.groups = []  # (positions in the call, table, keys)
        self.streams = []  # (positions in the call, channel, row ids, offsets at the call's start)
        self.covered = np.zeros(n, dtype=bool)
        self.reason = None
        self._seconds = 0.0

    def group(self, positions, parts, frame, spec=None, env=None, channel=None, ids=None, raw=(), known=()):
        """Key the rows at ``positions`` of the call.  ``frame``: the columns the computation reads of them, a row
        each in that order; ``spec``: the expressions that read the columns (its content and the locals it names
        enter the call key; ``column_plan`` with ``raw`` and ``known``); ``env``: the locals; ``parts``: the call's
        other inputs (``describe``); ``channel``, ``ids``: the random streams the rows draw from.  A local with
        ``memo_columns()`` reads those columns of the rows itself: they enter by their values.  Returns False when the
        rows cannot be keyed: the call then runs without sharing."""
        if self.reason is not None:
            return False
        t0 = time.perf_counter()
        memo = self.memo
        try:
            h = _hasher()
            h.update(describe((self.entry, tuple(parts))))
            exprs, spec_key, env_key, raw = [], b"", b"", set(raw)
            if spec is not None:
                exprs = expressions(spec)
                spec_key = frame_digest(spec)
                named = sorted({t for e in exprs for t in _IDENTIFIER.findall(e)} & set(env or {}))
                env_key = describe([(k, env[k]) for k in named])
                for k in named:
                    columns_read = getattr(env[k], "memo_columns", None)
                    if callable(columns_read):
                        raw.update(columns_read())
                h.update(spec_key)
                h.update(env_key)
            columns = sorted(frame.columns, key=repr)
            plan = memo._plan(spec_key, exprs, columns, env, env_key, raw, known)
            blocks, schema = [], []
            for c in columns:
                how, block = memo._column(frame[c], plan[c])
                schema.append((repr(c), how))
                blocks.append(block)
            h.update(describe(schema))
            positions = np.asarray(positions, dtype=np.int64)
            if channel is not None:
                if not hasattr(channel, "stream_positions"):
                    raise Unkeyable(f"the channel {type(channel).__name__} cannot tell its streams' positions")
                ids = np.asarray(ids)
                seeds, offsets = channel.stream_positions(ids)
                offsets = np.asarray(offsets, dtype=np.int64)
                h.update(describe(("streams", channel.stream_kind())))
                blocks.append(np.ascontiguousarray(np.asarray(seeds, dtype=np.int64)).view(np.uint8).reshape(-1, 8))
                blocks.append(np.ascontiguousarray(offsets).view(np.uint8).reshape(-1, 8))
                self.streams.append((positions, channel, ids, offsets))
        except Unkeyable as e:
            self.reason = str(e)
            return False
        table = memo.tables.setdefault(h.digest(), _Table())
        width = sum(b.shape[1] for b in blocks)
        if width:
            data = np.ascontiguousarray(np.concatenate(blocks, axis=1))
            keys = data.view(np.dtype((np.void, width))).ravel().tolist()
        else:
            keys = [b""] * len(positions)
        self.groups.append((positions, table, keys))
        self.covered[positions] = True
        self._seconds += time.perf_counter() - t0
        return True

    def run(self, compute):
        """The call's results, a tuple of arrays with a row per row of the call.  ``compute(positions)`` gives the
        same tuple for the rows at ``positions`` (increasing), drawing their random numbers: it is asked for the rows
        the store does not have, once per distinct key; the other rows take the kept results and move on in their
        streams as far as those results drew.  In ``verify`` every row is then computed again from the call's start
        and compared."""
        memo, n = self.memo, self.n
        s = memo.stat(self.entry)
        s["calls"] += 1
        s["rows"] += n
        everyone = np.arange(n)
        reason = self.reason or (None if self.covered.all() else "a row in no group")
        if reason is None and memo.bytes_kept > memo.max_bytes:
            reason = "the store is full"
        if reason is not None or n == 0:
            if reason is not None:
                s["not_shared"] += 1
                s["reasons"][reason] = s["reasons"].get(reason, 0) + 1
            t0 = time.perf_counter()
            out = compute(everyone)
            s["seconds_computing"] += time.perf_counter() - t0
            s["computed"] += n
            return out
        t0 = time.perf_counter()
        number = np.full(n, -1, dtype=np.int64)  # each row's number in its group's table
        firsts, repeats = [], []  # per group: (positions, keys) to compute; (position, the position it repeats)
        for positions, table, keys in self.groups:
            index, seen, first_p, first_k, again = table.index, {}, [], [], []
            for p, k in zip(positions.tolist(), keys):
                i = index.get(k)
                if i is not None:
                    number[p] = i
                    continue
                f = seen.get(k)
                if f is None:
                    seen[k] = p
                    first_p.append(p)
                    first_k.append(k)
                else:
                    again.append((p, f))
            firsts.append((np.asarray(first_p, dtype=np.int64), first_k))
            repeats.append(again)
        s["hits"] += int((number >= 0).sum())
        s["repeats"] += sum(len(again) for again in repeats)
        todo = np.sort(np.concatenate([p for p, _ in firsts])) if firsts else np.zeros(0, dtype=np.int64)
        s["computed"] += len(todo)
        t1 = time.perf_counter()
        if len(todo):
            computed = compute(todo)
            drawn = self._drawn(todo)
        t2 = time.perf_counter()
        is_computed = np.zeros(n, dtype=bool)
        is_computed[todo] = True
        out, counts = None, np.zeros(n, dtype=np.int64)
        for (positions, table, _), (first_p, first_k), again in zip(self.groups, firsts, repeats):
            if len(first_p):
                at = np.searchsorted(todo, first_p)
                numbers, taken = table.append(first_k, [np.asarray(a)[at] for a in computed], drawn[at])
                memo.bytes_kept += taken
                number[first_p] = numbers
            for p, f in again:
                number[p] = number[f]
            if out is None:
                out = [np.empty((n,) + a.shape[1:], dtype=a.dtype) for a in table.arrays]
            rows = number[positions]
            for full, kept in zip(out, table.arrays):
                full[positions] = kept[rows]
            counts[positions] = table.drawn[rows]
        self._advance(~is_computed, counts)
        s["seconds_sharing"] += self._seconds + (t1 - t0) + (time.perf_counter() - t2)
        s["seconds_computing"] += t2 - t1
        if memo.mode != "verify":
            return tuple(out)
        t3 = time.perf_counter()
        fresh = self._verified(compute, out, counts)
        s["verified"] += n
        s["seconds_verifying"] += time.perf_counter() - t3
        return fresh

    # -- random streams

    def _drawn(self, positions):
        """The count of numbers each row at ``positions`` has drawn since the call's start."""
        drawn = np.zeros(self.n, dtype=np.int64)
        for at, channel, ids, start in self.streams:
            _, now = channel.stream_positions(ids)
            drawn[at] = np.asarray(now, dtype=np.int64) - start
        return drawn[positions]

    def _advance(self, rows, counts):
        """The rows of the mask ``rows`` moved on in their streams by ``counts``, without drawing."""
        for at, channel, ids, _ in self.streams:
            move = rows[at] & (counts[at] > 0)
            if move.any():
                channel.stream_advance(ids[move], counts[at][move])

    def _verified(self, compute, shared, counts):
        """Every row computed again from the call's start; ``Mismatch`` unless each equals the shared row in every bit
        and drew as many numbers.  Returns the rows computed again."""
        for _, channel, ids, start in self.streams:
            channel.stream_set(ids, start)
        everyone = np.arange(self.n)
        fresh = compute(everyone)
        differ = counts != self._drawn(everyone)
        if len(fresh) != len(shared):
            raise Mismatch(f"memo verify ({self.entry}): {len(shared)} results shared, {len(fresh)} computed")
        for a, b in zip(shared, fresh):
            b = np.asarray(b)
            if a.shape != b.shape or a.dtype != b.dtype:
                raise Mismatch(f"memo verify ({self.entry}): shared {a.shape} {a.dtype}, computed {b.shape} {b.dtype}")
            if a.size:
                av = np.ascontiguousarray(a).view(np.uint8).reshape(self.n, -1)
                bv = np.ascontiguousarray(b).view(np.uint8).reshape(self.n, -1)
                differ |= (av != bv).any(axis=1)
        if differ.any():
            first = int(np.flatnonzero(differ)[0])
            raise Mismatch(
                f"memo verify ({self.entry}): {int(differ.sum())} of {self.n} rows taken from the store differ from "
                f"the rows computed without sharing (the first at position {first} of the call): a key misses an "
                "input.  Run without sharing and report this."
            )
        return tuple(fresh)
