"""Interaction utilities on a chooser-by-alternative grid.

ActivitySim evaluates an interaction spec on the long table of every chooser joined with every alternative
(``interaction_dataset``): each expression sees Series of n x m rows and every skim wrapper gathers
n x m single cells.  The grid evaluates the same expressions on arrays that broadcast: a chooser's column is
(n, 1), an alternative's (1, m), a skim (n, m), read as whole rows of the matrix or of its transpose
(``skims.CompactSkimStore.rows``, ``rows_t``).  Each element goes through the same operations in the same dtypes
(float32 skims; NumPy 1.x casting of an array with a scalar coefficient), and the utility is the same sequential
sum of ``(value * coefficient)`` as float64 in spec order as ActivitySim's ``eval_interaction_utilities``, so the
utilities equal the long table's bit for bit.

Covered: '@' rows and ``_name@`` temporaries over ``df.x`` / ``df['x']`` (a chooser column named like an
alternative column is ``x_chooser``, as ``interaction_dataset`` names it), the locals, 2-D and 3-D skim wrappers
with their keys on either side (a 3-D skim's period on the choosers' side), numpy functions and Python operators;
pandas rows (by ``pd.eval``: on the rows of the one side their columns are on, n or m values instead of n x m, else
on every cell, each element the same); per-cell columns ((n, m): a logsum per pair, or a sample's columns when
each chooser has its own alternatives); ``X.apply(np.f)`` with a ufunc, which pandas computes as ``np.f(X)``.
Anything else -- a pandas method on a value, a value the grid cannot shape -- raises: the grid never guesses.

Rows ``@np.where(C, X, 0)`` whose condition ``C`` is a chain of ``&`` with factors that read only chooser columns
are evaluated only for the choosers where those factors hold: elsewhere the row is 0 for every alternative (whatever
X is), its term +-0.0, and U + +-0.0 is U.

The sum skips the multiplications that cannot change it: a boolean value adds its coefficient where it is True
(False times a finite coefficient is +-0.0, and U + -0.0 is U), and a product in float32 is added as it is (the
add widens it to float64 exactly, as ``astype("float")`` does).

Definitions marked ``Adapted from ActivitySim`` are copied or adapted from its source; see ``THIRD_PARTY_NOTICES.md``.
"""

from __future__ import annotations

import ast
import io
import tokenize

import numpy as np
import pandas as pd

from . import skims as _skims
from . import speed

CHOOSER, ALTERNATIVE, CELL = "chooser", "alternative", "cell"
# cells per block of a grid computation: a block's arrays stay in the cache a worker has when every core is busy, so
# the values make few trips to memory (16 workers at once, the region's load, warm: #10 9.7 s at 2^20 cells, 5.3 at
# 2^18, 4.8 at 2^16, 6.0 at 2^15, 9.0 at 2^14 -- smaller blocks pay Python per block; #26 30.4, 26.2, 22.9, 23.7, 26.7)
BLOCK_ELEMENTS = 1 << 17


def expressions(spec):
    return [str(e) for e in (spec.index.get_level_values(0) if isinstance(spec.index, pd.MultiIndex) else spec.index)]


def covers(spec):
    """Whether the grid evaluates every row of ``spec``: '@' rows and '_name@' temporaries only."""
    return all(e.startswith("@") or (e.startswith("_") and "@" in e) for e in expressions(spec))


def _array(column):
    """A column as a 1-D array that behaves element by element as the Series does (categories as their values)."""
    dtype = column.dtype
    if isinstance(dtype, pd.CategoricalDtype):
        return column.to_numpy(dtype=object)
    if pd.api.types.is_extension_array_dtype(dtype):
        raise NotImplementedError(f"grid: column {column.name!r} has the extension dtype {dtype}")
    return column.to_numpy()


class Columns:
    """The choosers' and the alternatives' columns as arrays, named as ``interaction_dataset`` names them; ``cells``:
    columns of the alternatives that differ by chooser (name -> (n, m) array: each pair's logsum, or every column of
    a sample when each chooser has its own alternatives -- then ``alternatives`` is None and ``m`` the width).

    ``rows`` and ``take`` are views on it (a block of choosers, some choosers) that share its ``memo``: values of
    one-sided pandas rows computed once for all its blocks (``_pandas_row``); a block of ``rows`` knows its place
    (``whole``, ``start``)."""

    def __init__(self, choosers, alternatives, cells=None, m=None):
        self.alternatives = {} if alternatives is None else {c: _array(alternatives[c]) for c in alternatives.columns}
        self.cells = dict(cells or {})
        alt_names = set(self.alternatives) | set(self.cells)
        self.choosers = {(f"{c}_chooser" if c in alt_names else c): _array(choosers[c]) for c in choosers.columns}
        self.n, self.m = len(choosers), (len(alternatives) if alternatives is not None else int(m))
        self.memo, self.whole, self.start = {}, self, 0

    def rows(self, start, stop):
        """The same alternatives with choosers[start:stop]."""
        out = object.__new__(Columns)
        out.alternatives = self.alternatives
        out.cells = {k: v[start:stop] for k, v in self.cells.items()}
        out.choosers = {k: v[start:stop] for k, v in self.choosers.items()}
        out.n, out.m = max(0, min(stop, self.n) - start), self.m
        out.memo = self.memo
        out.whole, out.start = (self.whole, self.start + start) if self.whole is not None else (None, 0)
        return out

    def take(self, rows):
        """The same alternatives with the choosers at positions ``rows``; their columns taken when first read."""
        out = object.__new__(Columns)
        out.alternatives = self.alternatives
        out.cells = _Taken(self.cells, rows)
        out.choosers = _Taken(self.choosers, rows)
        out.n, out.m = len(rows), self.m
        out.memo, out.whole, out.start = self.memo, None, 0
        return out


class _Taken(dict):
    """Rows ``rows`` of the arrays of ``source``, each taken when first asked for (``get``, ``in``, ``[]``)."""

    def __init__(self, source, rows):
        super().__init__()
        self._source, self._rows = source, rows

    def get(self, key, default=None):
        if dict.__contains__(self, key):
            return dict.__getitem__(self, key)
        a = self._source.get(key)
        if a is None:
            return default
        v = a[self._rows]
        self[key] = v
        return v

    def __contains__(self, key):
        return dict.__contains__(self, key) or key in self._source

    def __getitem__(self, key):
        v = self.get(key)
        if v is None:
            raise KeyError(key)
        return v


class Grid:
    """n choosers by m alternatives: columns shaped to broadcast, the skims' zone positions of key columns."""

    def __init__(self, columns, store):
        self.columns, self.store = columns, store
        self.n, self.m = columns.n, columns.m
        self._positions = {}
        self._groups = {}

    def side(self, name):
        a = self.columns.cells.get(name)
        if a is not None:
            return CELL, a
        a = self.columns.choosers.get(name)
        if a is not None:
            return CHOOSER, a
        a = self.columns.alternatives.get(name)
        if a is not None:
            return ALTERNATIVE, a
        raise KeyError(f"grid: {name!r} is neither a chooser column nor an alternative column")

    def column(self, name):
        side, a = self.side(name)
        return a if side == CELL else (a[:, None] if side == CHOOSER else a[None, :])

    def positions(self, name):
        """(side, skim positions of the column's zone ids); zone ids cast as ActivitySim casts them
        (``astype('int')``)."""
        hit = self._positions.get(name)
        if hit is None:
            side, a = self.side(name)
            hit = self._positions[name] = (side, self.store.positions(np.asarray(a).astype("int")))
        return hit

    def groups(self, name):
        """(side, groups): the choosers' rows, or the alternatives, by period label (``period_groups``'s labels)."""
        hit = self._groups.get(name)
        if hit is None:
            side, a = self.side(name)
            if side == CELL:
                raise NotImplementedError(f"grid: 3-D skim period {name!r} per cell")
            hit = self._groups[name] = (side, _skims.period_groups(a))
        return hit


def _identity(positions, z):
    return len(positions) == z and bool((positions == np.arange(z)).all())


def _gather(store, name, origin, destination, rows=None, plan=None):
    """M[origin, destination] shaped for the grid; origin and destination are (side, positions); ``rows`` limits
    the choosers to some of their rows (a 3-D skim's period); ``plan``: a one-item list shared by the matrices read
    at the same cells (``_cells``, filled by the first)."""
    (so, po), (sd, pd_) = origin, destination
    if rows is not None:
        po = po[rows] if so in (CHOOSER, CELL) else po
        pd_ = pd_[rows] if sd in (CHOOSER, CELL) else pd_
    if so == CHOOSER and sd == ALTERNATIVE:
        block = store.rows(name, po)
        return block if _identity(pd_, store.Z) else block[:, pd_]
    if so == ALTERNATIVE and sd == CHOOSER:
        block = store.rows_t(name, pd_)  # row i: the column of chooser i's destination
        return block if _identity(po, store.Z) else block[:, po]
    if plan is None:
        plan = [None]
    if plan[0] is None:
        plan[0] = _cells((so, po), (sd, pd_), store.Z)
    shape, keys, at = plan[0]
    out = np.zeros(shape, dtype=np.float32)
    store.into(name, keys, at, out.reshape(-1))
    return out


def _cells(origin, destination, z):
    """The single cells a lookup reads (a key on the cells' side, or both keys on one side): (the shape of its value,
    the cell keys row * Z + column as int32 in ascending order, each one's position in the flat value) for
    ``CompactSkimStore.into``.  The value's shape: the cells' (n, m), (n, 1) for two chooser keys, (1, m) for two
    alternative keys."""
    (so, po), (sd, pd_) = origin, destination
    o = po[:, None] if so == CHOOSER else (po[None, :] if so == ALTERNATIVE else po)
    d = pd_[:, None] if sd == CHOOSER else (pd_[None, :] if sd == ALTERNATIVE else pd_)
    o, d = np.broadcast_arrays(o, d)
    keys = (o.astype(np.int64) * z + d).astype(np.int32).ravel()
    at = np.argsort(keys, kind="stable")
    return o.shape, keys[at], at


def _cells_at(origin, destination, rows, width, z):
    """``_cells`` of the choosers' rows ``rows`` (a 3-D skim's period) written straight into the whole value, flat in
    C order with ``width`` columns: (keys, positions in that value)."""
    (so, po), (sd, pd_) = origin, destination
    po = po[rows] if so in (CHOOSER, CELL) else po
    pd_ = pd_[rows] if sd in (CHOOSER, CELL) else pd_
    shape, keys, at = _cells((so, po), (sd, pd_), z)
    if shape != (len(rows), width):
        raise ValueError(f"grid: cells of shape {shape} for {len(rows)} rows of {width} columns")
    return keys, (rows[:, None] * width + np.arange(width)).ravel()[at]


def _readonly(a):
    a.setflags(write=False)
    return a


def _matrix(skim_dict, key):
    """``SkimDict.gather_2d``'s bookkeeping and checks: the key recorded, its matrix name."""
    skim_dict.usage.add(key)
    _skims._touch(key)
    name = f"{key[0]}__{key[1]}" if isinstance(key, tuple) else key
    if isinstance(key, tuple) and len(key) != 2:
        raise KeyError(f"skim key {key!r}: a stacked key is (name, period)")
    if not skim_dict.store.has(name):
        raise KeyError(f"skim {key!r} not in the skims")
    return name


class Skim:
    """A 2-D skim wrapper on the grid (``skims.SkimWrapper``'s lookups)."""

    def __init__(self, wrapper, grid):
        self.skim_dict, self.orig_key, self.dest_key, self.grid = (
            wrapper.skim_dict,
            wrapper.orig_key,
            wrapper.dest_key,
            grid,
        )
        self._cache = {}
        self._plans = {}

    def _values(self, key, reverse):
        hit = self._cache.get((key, reverse))
        if hit is None:
            name = _matrix(self.skim_dict, key)
            o, d = self.grid.positions(self.orig_key), self.grid.positions(self.dest_key)
            if reverse:
                o, d = d, o
            hit = self._cache[(key, reverse)] = _readonly(
                self.skim_dict._out(
                    _gather(self.skim_dict.store, name, o, d, plan=self._plans.setdefault(reverse, [None]))
                )
            )
        return hit

    def lookup(self, key, reverse=False):
        return self._values(key, reverse)

    def reverse(self, key):
        return self._values(key, True)

    def max(self, key):
        return np.maximum(self._values(key, True), self._values(key, False))

    def __getitem__(self, key):
        return self._values(key, False)


class Skim3d:
    """A 3-D skim wrapper on the grid (``skims.Skim3dWrapper``): each chooser's period picks the matrix."""

    def __init__(self, wrapper, grid):
        self.skim_dict, self.grid = wrapper.skim_dict, grid
        self.orig_key, self.dest_key, self.dim3_key = wrapper.orig_key, wrapper.dest_key, wrapper.dim3_key
        self._cache = {}
        self._plans = {}

    def __getitem__(self, key):
        hit = self._cache.get(key)
        if hit is None:
            sd, grid = self.skim_dict, self.grid
            sd.usage.add(key)
            _skims._touch(key)
            o, d = grid.positions(self.orig_key), grid.positions(self.dest_key)
            side, groups = grid.groups(self.dim3_key)
            if side == CHOOSER and (CELL in (o[0], d[0]) or o[0] == d[0] == CHOOSER):
                # single cells, the period per chooser: each label's matrix written straight into the value
                width = 1 if o[0] == d[0] == CHOOSER else grid.m
                out = np.zeros((grid.n, width), dtype=np.float32)
                flat = out.reshape(-1)
                for label, idx in groups:
                    name = f"{key}__{label}"
                    if not sd.store.has(name):
                        raise KeyError(f"3d skim {name!r} not in the skims")
                    plan = self._plans.get(label)
                    if plan is None:
                        plan = self._plans[label] = _cells_at(o, d, idx, width, sd.store.Z)
                    sd.store.into(name, plan[0], plan[1], flat)
                hit = self._cache[key] = _readonly(sd._out(out))
                return hit
            if side == CHOOSER:
                out = np.empty((grid.n, 1 if o[0] == d[0] == CHOOSER else grid.m), dtype=np.float32)
            elif o[0] == d[0] == CHOOSER:  # the period per alternative: each label's matrix at the choosers' cells
                out = np.empty((grid.n, grid.m), dtype=np.float32)
            else:
                raise NotImplementedError("grid: a 3-D skim with its period on the alternatives' side and a key there")
            for label, idx in groups:
                name = f"{key}__{label}"
                if not sd.store.has(name):
                    raise KeyError(f"3d skim {name!r} not in the skims")
                plan = self._plans.setdefault(label, [None])
                if side == CHOOSER:
                    out[idx] = _gather(sd.store, name, o, d, rows=idx, plan=plan)
                else:
                    out[:, idx] = _gather(sd.store, name, o, d, plan=plan)
            hit = self._cache[key] = _readonly(sd._out(out))
        return hit


class Frame:
    """``df`` on the grid: ``df.x`` and ``df['x']`` are the columns shaped to broadcast."""

    __slots__ = ("_grid",)

    def __init__(self, grid):
        object.__setattr__(self, "_grid", grid)

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        try:
            return self._grid.column(name)
        except KeyError as e:
            raise AttributeError(str(e)) from None

    def __getitem__(self, name):
        return self._grid.column(name)

    @property
    def columns(self):
        """The long table's column names: the choosers', the alternatives' and the per-cell ones."""
        c = self._grid.columns
        return pd.Index(list(c.choosers) + list(c.alternatives) + [k for k in c.cells if k not in c.alternatives])


def _shaped(value, grid):
    """An expression's value as an array that broadcasts to (n, m); a scalar held as pandas would hold it in the
    long table's Series (ActivitySim's ``eval_interaction_utilities``' ``to_series``)."""
    if isinstance(value, np.ndarray):
        if value.ndim == 2 and value.shape[0] in (1, grid.n) and value.shape[1] in (1, grid.m):
            return value
        if value.ndim == 0:
            return np.full((1, 1), value.item(), dtype=value.dtype)
        raise NotImplementedError(f"grid: an expression gave an array of shape {value.shape}")
    if isinstance(value, (pd.Series, pd.DataFrame, pd.Index)):
        raise NotImplementedError("grid: an expression gave a pandas object")
    if np.ndim(value) == 0:
        return np.full((1, 1), value, dtype=pd.Series([value]).dtype)
    raise NotImplementedError(f"grid: an expression gave {type(value).__name__}")


_CODE = {}
_PLAIN = {}
_PLANS = {}
_BRANCHES = {}
_KEYWORDS = frozenset({"and", "or", "not", "in", "is", "True", "False", "None"})


class _ApplyUfunc(ast.NodeTransformer):
    """``X.apply(np.f)`` with a numpy ufunc ``f`` is ``np.f(X)``: pandas' ``Series.apply`` hands a ufunc the whole
    Series (``SeriesApply.apply_standard``), so the grid applies it to the array."""

    def visit_Call(self, node):
        self.generic_visit(node)
        f, args = node.func, node.args
        if (
            isinstance(f, ast.Attribute)
            and f.attr == "apply"
            and len(args) == 1
            and not node.keywords
            and isinstance(args[0], ast.Attribute)
            and isinstance(args[0].value, ast.Name)
            and args[0].value.id == "np"
            and isinstance(getattr(np, args[0].attr, None), np.ufunc)
        ):
            return ast.copy_location(ast.Call(func=args[0], args=[f.value], keywords=[]), node)
        return node


def _plain(source):
    """``source`` compiled as it is (pandas evaluates it as ActivitySim does), once."""
    hit = _PLAIN.get(source)
    if hit is None:
        hit = _PLAIN[source] = compile(source, "<spec>", "eval")
    return hit


def _branch(expression, env):
    """The part of ``expression`` Python evaluates: through each ``X if C else Y``, C evaluated here (with ``env``)
    and the taken branch kept; the conditions compiled once."""
    hit = _BRANCHES.get(expression)
    if hit is None:
        hit = _BRANCHES[expression] = {"tree": ast.parse(expression, mode="eval").body, "tests": {}, "sources": {}}
    from . import expressions as _e

    node, path = hit["tree"], ()
    while isinstance(node, ast.IfExp):
        test = hit["tests"].get(path)
        if test is None:
            test = hit["tests"][path] = compile(ast.fix_missing_locations(ast.Expression(node.test)), "<spec>", "eval")
        taken = bool(eval(test, dict(_e._ASSIGN_GLOBALS), env))
        path = path + (taken,)
        node = node.body if taken else node.orelse
    source = hit["sources"].get(path)
    if source is None:
        source = hit["sources"][path] = ast.unparse(node)
    return source


def _code(source):
    hit = _CODE.get(source)
    if hit is None:
        tree = ast.fix_missing_locations(_ApplyUfunc().visit(ast.parse(source, mode="eval")))
        hit = _CODE[source] = compile(tree, "<spec>", "eval")
    return hit


_NAMES = {}


def _names(expr):
    """The names a pandas expression reads (no attribute names, no keywords), tokenized once."""
    hit = _NAMES.get(expr)
    if hit is None:
        hit = _NAMES[expr] = _tokenized_names(expr)
    return hit


def _tokenized_names(expr):
    out, prev = [], None
    try:
        for tok in tokenize.generate_tokens(io.StringIO(expr).readline):
            if tok.type == tokenize.ERRORTOKEN and tok.string.strip():
                raise NotImplementedError(f"grid: pandas row {expr!r}")
            if (
                tok.type == tokenize.NAME
                and tok.string not in _KEYWORDS
                and not (prev is not None and prev.string == ".")
            ):
                out.append(tok.string)
            if tok.type not in (tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT, tokenize.ENDMARKER):
                prev = tok
    except tokenize.TokenError as e:
        raise NotImplementedError(f"grid: pandas row {expr!r}") from e
    return out


def _pandas_row(expr, grid, env, fixed=None):
    """A pandas row (``DataFrame.eval`` over the long table's columns, the locals resolved first) on the grid: a
    per-cell column named alone; ``pd.eval`` over the rows of the one side its columns are on (n or m values); else
    ``pd.eval`` over every cell, each column broadcast to the grid (each element the same as in the long table).
    ``fixed``: the locals as given (``_one_side`` keeps a one-sided row that reads only them and its side's columns)."""
    columns = [k for k in dict.fromkeys(_names(expr)) if k not in env]
    if len(columns) == 1 and expr.strip() == columns[0] and grid.side(columns[0])[0] == CELL:
        return grid.columns.cells[columns[0]]
    sides = {}
    for k in columns:
        side, a = grid.side(k)
        sides.setdefault(side, {})[k] = a
    if len(sides) <= 1 and CELL not in sides:
        side, arrays = next(iter(sides.items())) if sides else (None, {})
        value = _one_side(expr, grid, env, side, arrays, fixed)
        if np.ndim(value) == 0:
            return value
        return value[:, None] if side == CHOOSER else value[None, :]
    shape = (grid.n, grid.m)
    series = {
        k: pd.Series(
            np.broadcast_to(a if side == CELL else (a[:, None] if side == CHOOSER else a[None, :]), shape).ravel()
        )
        for side, arrays in sides.items()
        for k, a in arrays.items()
    }
    value = pd.eval(expr, resolvers=(env, series))
    if np.ndim(value) == 0:
        return value
    return np.asarray(value).reshape(shape)


def _eval_side(expr, env, arrays):
    value = pd.eval(expr, resolvers=(env, {k: pd.Series(a) for k, a in arrays.items()}))
    return value if np.ndim(value) == 0 else np.asarray(value)


def _one_side(expr, grid, env, side, arrays, fixed):
    """``pd.eval`` of a one-sided pandas row over its side's rows.  A row that reads its side's columns and scalar
    locals only (each the object ``fixed`` holds) is evaluated once per grid family (``Columns.memo``): on the
    alternatives, every block's; on the choosers, over all the choosers of the whole grid, each block taking its
    slice -- each element the same as over the block's rows (pandas evaluates element by element)."""
    cols = grid.columns
    used = [k for k in dict.fromkeys(_names(expr)) if k in env]
    if side is None or fixed is None or (side == CHOOSER and cols.whole is None):
        return _eval_side(expr, env, arrays)
    consts = []
    for k in used:
        v = env[k]
        if k not in fixed or fixed[k] is not v or not isinstance(v, (bool, int, float, str, np.number)):
            return _eval_side(expr, env, arrays)
        consts.append((k, type(v).__name__, v))
    key = ("pandas row", expr, side, tuple(consts))
    hit = cols.memo.get(key)
    if hit is None:
        whole = arrays if side == ALTERNATIVE else {k: cols.whole.choosers[k] for k in arrays}
        hit = _eval_side(expr, env, whole)
        if np.ndim(hit):
            hit.setflags(write=False)
        cols.memo[key] = hit
    if side == ALTERNATIVE or np.ndim(hit) == 0:
        return hit
    return hit[cols.start : cols.start + cols.n]


def _factors(node):
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitAnd):
        return _factors(node.left) + _factors(node.right)
    return [node]


def _df_column(node):
    """The column ``df.x`` or ``df['x']`` reads, else None."""
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "df":
        return node.attr
    if (
        isinstance(node, ast.Subscript)
        and isinstance(node.value, ast.Name)
        and node.value.id == "df"
        and isinstance(node.slice, ast.Constant)
        and isinstance(node.slice.value, str)
    ):
        return node.slice.value
    return None


_SCALARS = (bool, int, float, str, np.number, np.bool_)


def _reads(node, env, allow):
    """The df columns an expression reads, or None when it reads anything but df columns, numpy, scalar locals and
    (``allow``) the methods of locals named there (``{name: {method, ...}}``)."""
    columns = set()
    skip = set()
    for sub in ast.walk(node):
        if id(sub) in skip:
            continue
        col = _df_column(sub)
        if col is not None:
            columns.add(col)
            skip.update(id(x) for x in ast.walk(sub) if x is not sub)
            continue
        if isinstance(sub, ast.Attribute):
            if isinstance(sub.value, ast.Name) and sub.value.id == "np":
                skip.add(id(sub.value))
                continue
            if isinstance(sub.value, ast.Name) and sub.attr in allow.get(sub.value.id, ()):
                skip.add(id(sub.value))
                continue
            return None
        if isinstance(sub, ast.Name):
            if sub.id == "np" or isinstance(env.get(sub.id), _SCALARS):
                continue
            return None
        if isinstance(
            sub,
            (
                ast.Subscript,
                ast.Lambda,
                ast.ListComp,
                ast.SetComp,
                ast.DictComp,
                ast.GeneratorExp,
                ast.Starred,
                ast.NamedExpr,
                ast.Await,
                ast.Yield,
                ast.YieldFrom,
            ),
        ):
            return None
    return columns


def _plan(source, env):
    """For ``np.where(C, X, 0)``: the factors of C's ``&`` chain that read df columns and nothing but numpy and
    scalar locals, each with the columns it reads; else None.  The whole row may call nothing but numpy and
    ``remaining_periods_available`` of a timetable local (elementwise in its arguments)."""
    key = (source, tuple(sorted(k for k, v in env.items() if not isinstance(v, _SCALARS))))
    if key in _PLANS:
        return _PLANS[key]
    plan = None
    tree = ast.parse(source, mode="eval").body
    if (
        isinstance(tree, ast.Call)
        and isinstance(tree.func, ast.Attribute)
        and tree.func.attr == "where"
        and isinstance(tree.func.value, ast.Name)
        and tree.func.value.id == "np"
        and len(tree.args) == 3
        and not tree.keywords
        and isinstance(tree.args[2], ast.Constant)
        and tree.args[2].value in (0, 0.0)
        and not isinstance(tree.args[2].value, bool)
    ):
        from .timetable import TimeTable

        allow = {k: {"remaining_periods_available"} for k, v in env.items() if isinstance(v, TimeTable)}
        if _reads(tree, env, allow) is not None:
            factors = [
                (ast.unparse(f), frozenset(cols))
                for f in _factors(tree.args[0])
                for cols in [_reads(f, env, {})]
                if cols
            ]
            if factors:
                plan = tuple(factors)
    _PLANS[key] = plan
    return plan


def _chooser_factors(plan, columns):
    """The plan's factors that read chooser columns only, in this grid."""
    return tuple(
        f
        for f, cols in plan
        if all(c in columns.choosers and c not in columns.cells and c not in columns.alternatives for c in cols)
    )


def _accumulate(U, v, coefficient, rows=None):
    """U += (v * coefficient) as float64, on ``rows`` of U only when given."""
    if rows is not None:
        block = U[rows]
        _accumulate(block, v, coefficient)
        U[rows] = block
        return
    if v.dtype == np.bool_ and v.shape == U.shape and np.isfinite(coefficient):
        np.add(U, coefficient, out=U, where=v)  # True * c is c; False * c is +-0.0, which leaves U alone
        return
    term = v * coefficient  # in v's dtype, as ActivitySim multiplies
    if term.dtype.kind not in "fiub":
        term = term.astype("float")
    U += term  # widened to float64 exactly, as ActivitySim's astype("float")


_PANDAS_ONLY = frozenset(
    {
        "isin",
        "map",
        "fillna",
        "between",
        "isna",
        "isnull",
        "notna",
        "notnull",
        "abs",
        "where",
        "mask",
        "eq",
        "ne",
        "lt",
        "le",
        "gt",
        "ge",
    }
)
_NEEDS_PANDAS = {}


def _needs_pandas(source):
    """Whether an expression calls a pandas method that an array lacks (``x.isin(...)``, ``x.fillna(...)``, ...; not
    ``np.``/``pd.`` functions): its one-sided parts then go to pandas (``_hoisted``)."""
    hit = _NEEDS_PANDAS.get(source)
    if hit is None:
        hit = _NEEDS_PANDAS[source] = any(
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in _PANDAS_ONLY
            and not (isinstance(node.func.value, ast.Name) and node.func.value.id in ("np", "pd"))
            for node in ast.walk(ast.parse(source, mode="eval"))
        )
    return hit


def _side_frames(columns, frame, alt_frame, locals_d):
    """side -> (env, rows) for ``_hoisted``: the choosers' rows (``frame``, the grid's rows) and the alternatives'
    (``alt_frame``) as pandas frames with the long table's column names (a chooser column named like an alternative or
    per-cell one is ``x_chooser``, as ``interaction_dataset`` names it); each env ActivitySim's '@' scope (the locals,
    ``np``, ``pd``, ``df``)."""
    sides = {}
    if frame is not None:
        if len(frame) != columns.n:
            raise ValueError("grid: the choosers' frame and the grid differ in rows")
        clash = set(columns.alternatives) | set(columns.cells)
        renamed = {c: f"{c}_chooser" for c in frame.columns if c in clash}
        f = frame.rename(columns=renamed) if renamed else frame
        sides[CHOOSER] = (dict(locals_d or {}, np=np, pd=pd, df=f), f)
    if alt_frame is not None:
        if len(alt_frame) != columns.m:
            raise ValueError("grid: the alternatives' frame and the grid differ in rows")
        sides[ALTERNATIVE] = (dict(locals_d or {}, np=np, pd=pd, df=alt_frame), alt_frame)
    return sides


def _hoisted(source, columns, grid, env, sides, temporaries):
    """An '@' expression with a pandas method an array lacks, on the grid: its largest one-sided element-wise parts
    by pandas on that side's rows (each element the same as on the long table's), the rest on the grid -- the plans of
    ``simulate_values``.  Parts that read a temporary stay on the grid; a pandas method left there raises."""
    frames = frozenset({"df"})
    names = {t: None for t in temporaries}
    env_s = next(iter(sides.values()))[0]
    frame_columns = set(sides[CHOOSER][1].columns) if CHOOSER in sides else set()
    alt_columns = set(sides[ALTERNATIVE][1].columns) if ALTERNATIVE in sides else set()

    def side_of(node):
        side = _side_of(node, frames, env_s, columns, names, frame_columns, alt_columns)
        return side if side in sides else None

    reads = _reads_of(source, frames)
    plan = _plan_of(
        source,
        reads,
        _signature(reads, env_s, columns, names, frame_columns, alt_columns),
        side_of,
        frames,
        env_s,
        names,
    )
    return _evaluate(plan, grid, dict(env, np=np, pd=pd), sides)


def _compiled_utilities():
    from .compiled import grid

    return grid.utilities


@speed.faster("compile", _compiled_utilities)
def utilities(spec, columns, store, locals_d=None, gate=0.75, frame=None, alt_frame=None, starts=None):
    """(n, m) float64 utilities of a one-column interaction spec over the grid of ``columns``: the values of
    ActivitySim's ``eval_interaction_utilities`` on the long table, reshaped one row per chooser.  ``gate``: a gated row
    (module docstring) is evaluated on its choosers alone when they are at most this share of the grid's.
    ``frame``, ``alt_frame``: the grid's choosers' and alternatives' rows as pandas frames, for the rows that call a
    pandas method (``_hoisted``).  ``starts`` (the expect package): one accumulator per start value instead of
    zeros, each term added to every accumulator as it is added to U (a list of arrays is returned): utilities that
    differ only in what a first row added, from one evaluation of the other rows."""
    if spec.shape[1] != 1:
        raise ValueError("interaction utilities take a spec with one coefficient column")
    grid = Grid(columns, store)
    env = {}
    for k, v in (locals_d or {}).items():
        if isinstance(v, _skims.Skim3dWrapper):
            v = Skim3d(v, grid)
        elif isinstance(v, _skims.SkimWrapper):
            v = Skim(v, grid)
        env[k] = v
    env["df"] = Frame(grid)
    globals_d = {"np": np, "pd": pd}
    Us = [np.zeros((grid.n, grid.m))] if starts is None else [np.full((grid.n, grid.m), float(v)) for v in starts]

    def acc(v, coefficient, rows=None):
        for U in Us:
            _accumulate(U, v, coefficient, rows)

    masks, subsets = {}, {}
    sides, temporaries = None, []

    def hoisted(source):
        nonlocal sides
        if sides is None:
            sides = _side_frames(columns, frame, alt_frame, locals_d)
        if not sides:
            raise NotImplementedError(f"grid: {source!r} calls a pandas method and the grid has no frames")
        return _shaped(_hoisted(source, columns, grid, env, sides, temporaries), grid)

    for expr, coefficient in zip(expressions(spec), spec.iloc[:, 0]):
        with np.errstate(all="ignore"):
            if expr.startswith("_"):
                at = expr.index("@")
                rhs = expr[at + 1 :]
                env[expr[:at]] = hoisted(rhs) if _needs_pandas(rhs) else _shaped(eval(_code(rhs), globals_d, env), grid)
                temporaries.append(expr[:at])
                continue
            if not expr.startswith("@"):
                acc(_shaped(_pandas_row(expr, grid, env, locals_d or {}), grid), coefficient)
                continue
            source = expr[1:]
            if _needs_pandas(source):
                acc(hoisted(source), coefficient)
                continue
            plan = _plan(source, env) if gate and np.isfinite(coefficient) else None
            factors = _chooser_factors(plan, columns) if plan is not None else ()
            if factors:
                rows = masks.get(factors)
                if rows is None:
                    keep = np.ones((grid.n, 1), dtype=bool)
                    for f in factors:
                        keep &= np.broadcast_to(np.asarray(eval(_code(f), globals_d, env)) != 0, (grid.n, 1))
                    rows = masks[factors] = np.flatnonzero(keep[:, 0])
                if len(rows) == 0:
                    continue  # 0 for every cell: the term is +-0.0 everywhere
                if len(rows) <= gate * grid.n:
                    sub = subsets.get(factors)
                    if sub is None:
                        sub = subsets[factors] = Grid(columns.take(rows), store)
                    sub_env = dict(env)
                    sub_env["df"] = Frame(sub)
                    acc(_shaped(eval(_code(source), globals_d, sub_env), sub), coefficient, rows)
                    continue
            acc(_shaped(eval(_code(source), globals_d, env), grid), coefficient)
    return Us[0] if starts is None else Us


# ---------------------------------------------------------------- mode choice on the grid (simple_simulate specs)
#
# A tour or trip mode choice evaluated for every chooser and alternative of a grid -- a person and each sampled zone,
# a trip and each sampled stop: its preprocessor (``assign``), its spec's expression values (``simulate_values``), the
# fixed-order utilities per mode (``mode_utilities``) and the nested logit's logsum per cell (``mode_logsums``).  Every
# value is the long table's: an assignment that reads only chooser columns is evaluated by pandas on the choosers' rows
# (n instead of n x m, each the same element), any other on the grid; ``X if C else Y`` takes its branch first, as
# Python does.


# Adapted from ActivitySim 1.5.1: activitysim/core/util.py (BSD-3-Clause).
def grid_reindex(series1, series2):
    """``reindex`` on the grid: series1's values at series2's keys (an array of any shape keeps its shape)."""
    if isinstance(series2, np.ndarray):
        return series1.reindex(series2.ravel()).to_numpy().reshape(series2.shape)
    result = series1.reindex(series2)
    try:
        result.index = series2.index
    except AttributeError:
        pass
    return result


def grid_reindex_i(series1, series2, dtype=np.int8):
    """``reindex_i`` on the grid."""
    if isinstance(series2, np.ndarray):
        values = pd.Series(series1.reindex(series2.ravel()).to_numpy()).fillna(0).astype(dtype)
        return values.to_numpy().reshape(series2.shape)
    return grid_reindex(series1, series2).fillna(0).astype(dtype)


def _frame_column(node, frames, env):
    """The column name an expression node reads from the chooser frame (``df.x``, ``df['x']``, ``df[NAME]`` with a
    string local), '' for ``df.columns``, None when the node is no such read; raises for other reads of the frame."""
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id in frames:
        return "" if node.attr == "columns" else node.attr
    if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and node.value.id in frames:
        key = node.slice
        if isinstance(key, ast.Constant) and isinstance(key.value, str):
            return key.value
        if isinstance(key, ast.Name) and isinstance(env.get(key.id), str):
            return env[key.id]
        raise NotImplementedError(f"grid: a computed key of the chooser frame ({ast.unparse(node)})")
    return None


def _side_of(tree, frames, env, columns, names, frame_columns, alt_columns):
    """Where an assignment can be evaluated: CHOOSER when it reads only chooser columns (by name, as the choosers'
    frame has them) and values computed per chooser; ALTERNATIVE when it reads only alternative columns and values
    computed per alternative; else None (the grid: a skim, a per-cell column, the frame's column list, the frame as a
    whole, a value computed on the grid, or both sides).  ``names``: target -> side of the values computed so far."""
    sides, reads = set(), set()
    for node in ast.walk(tree):
        col = _frame_column(node, frames, env)
        if col is None:
            continue
        if col == "" or col in columns.cells:
            return None
        if col in columns.choosers and col in frame_columns:
            sides.add(CHOOSER)
        elif col in columns.alternatives and col in alt_columns:
            sides.add(ALTERNATIVE)
        else:
            return None
        reads.add(id(node.value))
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            if node.id in frames and id(node) not in reads:
                return None
            if node.id in names:
                if names[node.id] is None:
                    return None
                sides.add(names[node.id])
            elif isinstance(env.get(node.id), (_skims.SkimWrapper, _skims.Skim3dWrapper, Skim, Skim3d)):
                return None
    if len(sides) > 1:
        return None
    return sides.pop() if sides else CHOOSER


def assign(spec, frame, columns, store, locals_d, tables, alias="df", alt_frame=None):
    """``expressions.compute_columns`` (``assign_variables``) on the grid.  ``frame``: the choosers' rows (the long
    table's chooser columns); ``alt_frame``: the alternatives' rows when the grid has alternative columns; ``columns``:
    the grid's columns.  Each assignment is evaluated where it can be (``_side_of``): by pandas on the choosers' rows
    or the alternatives' (n or m rows, each the same element as on the long table's rows), else on the grid; ``X if C
    else Y`` takes its branch first, as Python does.  Returns (the non-temporary targets computed per chooser, a
    DataFrame on ``frame``'s index, for ``apply_assigned``; the others, name -> array)."""
    from . import expressions as _e

    if any("rng.lognormal_for_df(df," in str(e) for e in spec["expression"]):
        raise NotImplementedError("assignment specs with rng.lognormal_for_df are not supported yet")
    if alias in tables:
        raise ValueError(f"DF alias {alias!r} is also a helper table")
    grid = Grid(columns, store)
    frames = frozenset({"df", alias})
    base = dict(locals_d)
    base.update(tables)
    env_c = dict(base)
    env_c[alias] = env_c["df"] = frame
    env_a = dict(base)
    if alt_frame is not None:
        env_a[alias] = env_a["df"] = alt_frame
    env_g = {}
    for k, v in base.items():
        if isinstance(v, _skims.Skim3dWrapper):
            v = Skim3d(v, grid)
        elif isinstance(v, _skims.SkimWrapper):
            v = Skim(v, grid)
        env_g[k] = v
    env_g[alias] = env_g["df"] = Frame(grid)
    env_g["reindex"], env_g["reindex_i"] = grid_reindex, grid_reindex_i
    frame_columns = set(frame.columns)
    alt_columns = set(alt_frame.columns) if alt_frame is not None else set()
    names, on_choosers, on_grid = {}, {}, {}
    envs = {CHOOSER: (env_c, frame)}
    if alt_frame is not None:
        envs[ALTERNATIVE] = (env_a, alt_frame)

    def side_of(node):
        side = _side_of(node, frames, env_c, columns, names, frame_columns, alt_columns)
        return side if side in envs else None

    def to_series(x, index):
        if np.isscalar(x):
            return pd.Series(x, index=index)
        if x is None:
            return pd.Series([x] * len(index), index=index)
        return x

    for target, expression in zip(spec["target"], spec["expression"]):
        if not isinstance(target, str):
            raise ValueError(f"target {target!r} of expression {expression!r} is not a string")
        source = _branch(expression, env_g)  # the branch first, as Python takes it
        reads = _reads_of(source, frames)
        plan = _plan_of(
            source,
            reads,
            _signature(reads, env_c, columns, names, frame_columns, alt_columns),
            side_of,
            frames,
            env_c,
            names,
        )
        side = plan[0]
        if _e._is_temp_scalar(target) or _e._is_throwaway(target):
            x = eval(_plain(source), dict(_e._ASSIGN_GLOBALS), envs[side][0] if side else env_g)
            if isinstance(x, (np.ndarray, pd.Series)) and np.ndim(x):
                raise NotImplementedError(f"grid: scalar target {target} computed an array")
            if not _e._is_throwaway(target):
                for env in (env_c, env_a, env_g):
                    env[target] = x
                names.pop(target, None)
            continue
        with np.errstate(all="ignore"):
            if side is not None:
                env, rows = envs[side]
                values = to_series(eval(_plain(source), {}, env), rows.index)
                if isinstance(values, np.ndarray) and values.shape == (len(rows.index),):
                    values = pd.Series(values, index=rows.index)  # the long table's array, row by row
                if not isinstance(values, pd.Series) or not values.index.equals(rows.index):
                    raise NotImplementedError(f"grid: {target} is not a column of the {side}s")
                env[target] = values
                env_g[target] = _array(values)[:, None] if side == CHOOSER else _array(values)[None, :]
                names[target] = side
                if not _e._is_temp(target):
                    if side == CHOOSER:
                        on_choosers[target] = values
                        on_grid.pop(target, None)
                    else:
                        on_grid[target] = env_g[target]
                        on_choosers.pop(target, None)
            else:
                values = _evaluate(plan, grid, env_g, envs)
                env_g[target] = values
                names[target] = None
                if not _e._is_temp(target):
                    on_grid[target] = values
                    on_choosers.pop(target, None)
    if not on_choosers and not on_grid:
        raise ValueError("no non-temporary variables were assigned")
    out = _e._frame_from_dict(on_choosers, frame.index) if on_choosers else pd.DataFrame(index=frame.index)
    return out, on_grid


_ELEMENTWISE_METHODS = frozenset(
    {
        "isin",
        "map",
        "astype",
        "fillna",
        "clip",
        "between",
        "isna",
        "isnull",
        "notna",
        "notnull",
        "abs",
        "round",
        "where",
        "mask",
        "eq",
        "ne",
        "lt",
        "le",
        "gt",
        "ge",
    }
)
_ELEMENTWISE_NP = frozenset({"where", "isin", "clip", "round", "select"})
_ELEMENTWISE_LOCALS = frozenset({"reindex", "reindex_i"})


def _elementwise(node):
    """Whether every call in a subtree works element by element (pandas methods that map each value, numpy ufuncs and
    a few element-wise numpy functions, ``reindex``): evaluated on the choosers' rows or on the long table's, each
    element is the same."""
    for n in ast.walk(node):
        if not isinstance(n, ast.Call):
            continue
        f = n.func
        if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and f.value.id == "np":
            if not (f.attr in _ELEMENTWISE_NP or isinstance(getattr(np, f.attr, None), np.ufunc)):
                return False
        elif isinstance(f, ast.Attribute):
            if f.attr not in _ELEMENTWISE_METHODS:
                return False
        elif isinstance(f, ast.Name):
            if f.id not in _ELEMENTWISE_LOCALS:
                return False
        else:
            return False
    return True


class _Hoist(ast.NodeTransformer):
    """Each largest subtree that reads one side's columns (or values) and works element by element becomes a name,
    to be evaluated by pandas on that side's rows; the rest stays for the grid."""

    def __init__(self, side_of, frames, env, names):
        self.side_of, self.frames, self.env, self.names = side_of, frames, env, names
        self.hoisted = {}

    def _reads(self, node):
        for n in ast.walk(node):
            col = _frame_column(n, self.frames, self.env)
            if col not in (None, ""):
                return True
            if isinstance(n, ast.Name) and n.id in self.names:
                return True
        return False

    def visit(self, node):
        if (
            isinstance(node, ast.expr)
            and not isinstance(node, (ast.Name, ast.Constant))
            and self._reads(node)
            and _elementwise(node)
        ):
            side = self.side_of(node)
            if side is not None:
                name = f"_hoisted_{len(self.hoisted)}"
                self.hoisted[name] = (side, node)
                return ast.copy_location(ast.Name(id=name, ctx=ast.Load()), node)
        return self.generic_visit(node)


_READS = {}
_EVAL_PLANS = {}
_WRAPPERS = (_skims.SkimWrapper, _skims.Skim3dWrapper)


def _reads_of(source, frames):
    """(tree, the chooser frame's columns read -- ('name', column) or ('local', the local naming it) --, the other
    names, whether the frame is read some other way) of an expression, parsed once."""
    key = (source, frames)
    hit = _READS.get(key)
    if hit is None:
        tree = ast.parse(source, mode="eval")
        cols, held, whole = [], set(), False
        for node in ast.walk(tree):
            if (
                isinstance(node, (ast.Attribute, ast.Subscript))
                and isinstance(node.value, ast.Name)
                and node.value.id in frames
            ):
                held.add(id(node.value))
                if isinstance(node, ast.Attribute):
                    cols.append(("name", node.attr))
                elif isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, str):
                    cols.append(("name", node.slice.value))
                elif isinstance(node.slice, ast.Name):
                    cols.append(("local", node.slice.id))
                else:
                    whole = True
        others = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                if node.id in frames:
                    whole = whole or id(node) not in held
                else:
                    others.append(node.id)
        hit = _READS[key] = (tree, tuple(cols), tuple(dict.fromkeys(others)), whole)
    return hit


def _signature(reads, env, columns, names, frame_columns, alt_columns):
    """What an expression's evaluation plan depends on: each column it reads with that column's side, each name with
    the side of its value (or its kind)."""
    _, cols, others, whole = reads
    out = [whole]
    for kind, v in cols:
        c = env.get(v) if kind == "local" else v
        if c == "columns" and kind == "name":
            side = "list"
        elif c in columns.cells:
            side = CELL
        elif c in columns.choosers and c in frame_columns:
            side = CHOOSER
        elif c in columns.alternatives and c in alt_columns:
            side = ALTERNATIVE
        else:
            side = "other"
        out.append((c, side))
    for n in others:
        if n in names:
            out.append((n, names[n]))
        else:
            v = env.get(n)
            out.append(
                (
                    n,
                    "skim"
                    if isinstance(v, _WRAPPERS) or isinstance(v, (Skim, Skim3d))
                    else ("scalar" if isinstance(v, _SCALARS) else "other"),
                )
            )
    return tuple(out)


def _plan_of(source, reads, signature, side_of, frames, env_c, names):
    """(the whole expression's side, the grid's code, [(name, side, code)] of its hoisted subtrees), once per
    expression and signature."""
    key = (source, frames, signature)
    hit = _EVAL_PLANS.get(key)
    if hit is None:
        import copy

        tree = copy.deepcopy(reads[0])
        whole = side_of(tree.body)
        hoist = _Hoist(side_of, frames, env_c, names)
        tree = hoist.visit(tree)
        tree = ast.fix_missing_locations(_ApplyUfunc().visit(tree))
        subs = [
            (name, side, compile(ast.fix_missing_locations(ast.Expression(node)), "<spec>", "eval"), ast.unparse(node))
            for name, (side, node) in hoist.hoisted.items()
        ]
        hit = _EVAL_PLANS[key] = (whole, compile(tree, "<spec>", "eval"), subs)
    return hit


def _evaluate(plan, grid, env_g, sides):
    """An expression on the grid by its plan (``_plan_of``): its largest one-sided element-wise subtrees first, by
    pandas on their side's rows (``sides``: side -> (env, rows)); the value shaped for the grid."""
    _, code, subs = plan
    env = env_g
    if subs:
        env = dict(env_g)
        for name, side, sub, text in subs:
            side_env, rows = sides[side]
            value = eval(sub, {}, side_env)
            if np.ndim(value) == 0:
                env[name] = value
                continue
            value = np.asarray(value)
            if value.shape != (len(rows),):
                raise NotImplementedError(f"grid: {text} is not a column of the {side}s")
            env[name] = _shaped(value[:, None] if side == CHOOSER else value[None, :], grid)
    return _shaped(eval(code, {}, env), grid)


def simulate_values(spec, columns, store, locals_d, frame=None, alt_frame=None):
    """``expressions.expression_values`` on the grid: each spec row's values as float64 arrays that broadcast to
    (n, m) ('@' rows: Python with the locals, their one-sided element-wise parts by pandas on that side's rows
    (``frame``, ``alt_frame``) when given; other rows: pandas expressions over the columns alone, as
    ``expression_values`` resolves them)."""
    return list(_values(spec, columns, store, locals_d, frame, alt_frame))


def _values(spec, columns, store, locals_d, frame=None, alt_frame=None):
    """``simulate_values``' rows one at a time (a generator: a row's values need not outlive their use)."""
    grid = Grid(columns, store)
    env, env_c, env_a = {}, dict(locals_d or {}), dict(locals_d or {})
    for k, v in (locals_d or {}).items():
        if isinstance(v, _skims.Skim3dWrapper):
            v = Skim3d(v, grid)
        elif isinstance(v, _skims.SkimWrapper):
            v = Skim(v, grid)
        env[k] = v
    env["df"] = Frame(grid)
    sides = {}
    if frame is not None:
        env_c["df"] = frame
        sides[CHOOSER] = (env_c, frame)
    if alt_frame is not None:
        env_a["df"] = alt_frame
        sides[ALTERNATIVE] = (env_a, alt_frame)
    frame_columns = set(frame.columns) if frame is not None else set()
    alt_columns = set(alt_frame.columns) if alt_frame is not None else set()

    frames = frozenset({"df"})

    def side_of(node):
        side = _side_of(node, frames, env_c, columns, {}, frame_columns, alt_columns)
        return side if side in sides else None

    for expr in expressions(spec):
        with np.errstate(all="ignore"):
            if expr.startswith("@"):
                if sides:
                    reads = _reads_of(expr[1:], frames)
                    plan = _plan_of(
                        expr[1:],
                        reads,
                        _signature(reads, env_c, columns, {}, frame_columns, alt_columns),
                        side_of,
                        frames,
                        env_c,
                        {},
                    )
                    value = _evaluate(plan, grid, env, sides)
                else:
                    value = _shaped(eval(_code(expr[1:]), {}, env), grid)
            else:
                value = _shaped(_pandas_row(expr, grid, {}, {}), grid)
        yield np.asarray(value, dtype=np.float64)  # expression_values' float64 row (bools 0/1, float32 exact)


def mode_utilities(values, coefficients, shape):
    """``expressions.utilities`` on the grid: U[a] = the sum over spec rows k, in order, of X[k] * C[k, a] (a zero
    coefficient skipped unless X[k] has a NaN or an infinity, as there)."""
    C = np.asarray(coefficients, dtype=np.float64)
    U = [np.zeros(shape) for _ in range(C.shape[1])]
    for x, row in zip(values, C):
        for a in range(len(row)) if not np.isfinite(x).all() else np.flatnonzero(row):
            U[a] += x * row[a]
    return U


def mode_choice_logsums(
    spec, columns, store, locals_d, alternatives, nests, valid=None, frame=None, alt_frame=None, elements=None
):
    """The nested logit's logsum of every cell of a mode-choice spec on the grid (``simulate_values``,
    ``mode_utilities``, ``mode_logsums``; NaN outside ``valid``), by blocks of choosers of about ``elements`` cells
    (``BLOCK_ELEMENTS``): each block's rows of values go into its utilities as they come, none kept, so the block's
    arrays stay in cache.  Each cell goes through the same operations as on the whole grid -- every operation is per
    cell and the nested logit per cell; a zero coefficient's term, added where a block's values are not all finite,
    is +-0.0 for a finite value and leaves the utility (never -0.0) as it is -- so every logsum is the same."""
    C = spec.to_numpy()
    out = np.full((columns.n, columns.m), np.nan)
    step = max(1, int(elements or BLOCK_ELEMENTS) // max(columns.m, 1))
    for a in range(0, columns.n, step):
        b = min(a + step, columns.n)
        keep = None if valid is None else valid[a:b]
        if keep is not None and not keep.any():
            continue
        block = columns.rows(a, b)
        U = mode_utilities(
            _values(spec, block, store, locals_d, None if frame is None else frame.iloc[a:b], alt_frame),
            C,
            (block.n, block.m),
        )
        out[a:b] = mode_logsums(U, alternatives, nests, keep)
    return out


def mode_logsums(U, alternatives, nests, valid=None):
    """The nested logit's root logsum of every cell (``logit.nested_logit`` on the cells as rows, in row-major order);
    cells outside ``valid`` get NaN."""
    from . import logit as _l

    shape = U[0].shape
    keep = np.ones(shape, dtype=bool) if valid is None else valid
    u = np.stack([a[keep] for a in U], axis=1)
    _, ls = _l.nested_logit(u, alternatives, nests)
    out = np.full(shape, np.nan)
    out[keep] = ls
    return out


def _updated(old, new, name):
    """``DataFrame.update`` of a column already there by new values: the new value wherever it is not missing (the
    old one where it is); the dtype must be the old one's, as ``assign_in_place`` keeps it."""
    if old.dtype != new.dtype:
        raise NotImplementedError(f"grid: {name} changes dtype from {old.dtype} to {new.dtype}")
    missing = pd.isna(new)
    return np.where(missing, old, new) if missing.any() else new


def apply_assigned(frame, columns, on_choosers, on_grid):
    """The targets of ``assign`` in place, as ActivitySim's ``assign_in_place`` puts them into the long table: those on
    the choosers' rows into ``frame`` (``assign_in_place``) and the grid's chooser columns read back from it -- or, for
    a column already per cell (an earlier leg's), into that column; those on the grid as per-cell columns (a chooser
    column of that name becomes per cell).  A column already there keeps its value where the new one is missing
    (``DataFrame.update``)."""
    from . import expressions as _e

    shape = (columns.n, columns.m)
    to_frame = [c for c in on_choosers.columns if c not in columns.cells]
    for c in on_choosers.columns:
        if c in columns.cells:
            new = np.broadcast_to(_array(on_choosers[c])[:, None], shape)
            columns.cells[c] = _updated(columns.cells[c], new, c)
    if to_frame:
        _e.assign_in_place(frame, on_choosers[to_frame])
        for c in to_frame:
            key = f"{c}_chooser" if c in columns.alternatives else c
            columns.choosers[key] = _array(frame[c])
    for name, values in on_grid.items():
        new = np.broadcast_to(values, shape)
        if name in columns.cells:
            new = _updated(columns.cells[name], new, name)
        elif name in columns.choosers:
            new = _updated(np.broadcast_to(columns.choosers.pop(name)[:, None], shape), new, name)
            frame.drop(columns=[name], inplace=True)
        columns.cells[name] = new
