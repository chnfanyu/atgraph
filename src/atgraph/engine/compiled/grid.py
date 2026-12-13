"""Interaction specs on the chooser x alternative grid, compiled.

``grid.utilities`` (trip destination's sample and simulate, the stop durations of trip departure choice, any
one-column interaction spec on the grid) evaluates each spec row on the grid's broadcast arrays and adds ``value *
coefficient`` (in the value's dtype, NumPy's way, widened to float64) into U, rows in order; temporaries (``_x@...``)
are kept for the rows after them; ``starts``: one accumulator per start value.  Here the rows in one compiled loop
over the grid's cells: each row's value from a typed tree (``rows``: the dtypes Python's own arithmetic gives on a
sample of the long table), with the grid's own pieces read as they are -- each skim key's values from the grid's
``Skim`` / ``Skim3d`` (the same gathers), the size terms by position (``SizeTermMatrix.get``), a chooser's column at
[t], an alternative's at [d], a cell's at [t, d], a categorical through canonical value indices
(``rows.codes_of``) -- and each term added to every accumulator as ``grid._accumulate`` adds it.  A row the compiler
does not cover keeps the grid's own value: the grid evaluates it alone (with the temporaries before it) and the loop
adds that term in its place.  U is ``grid.utilities``' bit for bit.

A function NumPy computes with code of its own (its float32 logarithm and exponential are vector code, not the C
library's) cannot be called from the loop with NumPy's bits; nor are sine, cosine and the absolute value among the
loop's functions.  For these the loop's own values go to NumPy: a kernel writes the call's argument for every cell
(``Itself``: the same operations as the grid's, so the same argument), NumPy's function runs on that array, and the
rows' kernels read its result as one more input.  NumPy's result for a value does not depend on where the value
sits in an array -- checked once per process for each function and dtype before it is relied on
(``layout_free``); where the check fails the row keeps the grid's own value.

A function of a size term (``np.log1p(size_terms.get(zone, purpose))``) is the same number for every cell that reads
the same entry of the size terms' table.  The loop's call is made once per entry instead -- a kernel writes the
function of the whole table, the same call on the same values -- and a cell reads its entry's result.
"""

from __future__ import annotations

import ast
import re

import numpy as np
import pandas as pd

from .. import grid as _grid
from .. import skims as _sk
from . import rows as R

MAX_ROWS = 400  # larger specs go the grid's way.  ARC's trip destination spec has ~295 rows (zero coefficients
# included, as the grid evaluates them), shared by every purpose (the coefficients are parameters: one source).
CHUNK = 32  # rows a kernel: one function of every row takes minutes to compile (superlinear in the rows: 40 -> 1.9 s,
# 80 -> 5.3, 150 -> 19.4, 295 -> 70)
_MATH = {"log": "np.log", "log1p": "np.log1p", "exp": "np.exp", "sqrt": "np.sqrt"}
# the dtypes whose NumPy loop numba matches bit for bit (AVX2 hosts): NumPy's float32 log and exp are its own SIMD
# code (of 4 million values 483,724 and 1,574,303 differ); float32 log1p, sqrt and power are libm's, as numba's
_MATH_DTYPES = {
    "log": ("float64",),
    "exp": ("float64",),
    "log1p": ("float64", "float32"),
    "sqrt": ("float64", "float32"),
}
# np.<function>: the result dtypes for which NumPy itself computes it on the loop's argument values (``Itself``)
_ITSELF = {
    "log": ("float32",),
    "exp": ("float32",),
    "sin": ("float32", "float64"),
    "cos": ("float32", "float64"),
    "absolute": ("float32", "float64"),
    "abs": ("float32", "float64"),
}
_LAYOUT_FREE = {}


def layout_free(name, dtype):
    """Whether ``np.<name>`` on ``dtype`` values gives each value the same bits wherever it sits: alone, in a
    contiguous array at any offset from a vector's start, in a strided, a reversed or a 2-d array (4,104 values, the
    special ones among them).  NumPy's vector loops treat every lane alike and their tails by masked loads, so this
    holds; it is checked, once per process, because the rows' kernels rest on it."""
    key = (name, np.dtype(dtype).name)
    hit = _LAYOUT_FREE.get(key)
    if hit is None:
        f, dt = getattr(np, name), np.dtype(dtype)
        rng = np.random.default_rng(20261127)
        x = np.concatenate(
            [
                rng.normal(size=1024) * 30,
                np.exp(rng.normal(size=1024) * 6),
                rng.random(1024) * 100,
                -np.exp(rng.normal(size=1024) * 3),
                [0.0, -0.0, 1.0, -1.0, np.inf, -np.inf, np.nan, 0.5],
            ]
        ).astype(dt)
        bits = np.uint32 if dt.itemsize == 4 else np.uint64

        def same(a, b):
            return np.array_equal(np.ascontiguousarray(a).view(bits), np.ascontiguousarray(b).view(bits))

        with np.errstate(all="ignore"):
            whole = f(x)
            hit = whole.dtype == dt
            hit = hit and same(np.array([f(x[i : i + 1])[0] for i in range(0, len(x), 7)], dtype=dt), whole[::7])
            hit = hit and all(same(f(x[k:]), whole[k:]) for k in range(1, 17))
            hit = hit and all(same(f(x[: len(x) - k]), whole[: len(x) - k]) for k in range(1, 17))
            hit = hit and same(f(x[::-1]), whole[::-1]) and same(f(x[::3]), whole[::3])
            grid, wgrid = x[:4096].reshape(64, 64), whole[:4096].reshape(64, 64)
            hit = hit and same(f(grid), wgrid) and same(f(grid.T), wgrid.T)
            hit = hit and same(f(np.broadcast_to(x[:64], (5, 64))), np.broadcast_to(whole[:64], (5, 64)))
        _LAYOUT_FREE[key] = hit = bool(hit)
    return hit


class _Mismatch(Exception):
    """A call whose inputs are not what the kernel was built for: the grid's own way for it."""


class GSkim(R.Node):
    """A skim key's values on the grid: the wrapper's name, the key, how it is read ("get", "reverse", "max")."""

    def __init__(self, wrapper, key, mode):
        self.wrapper, self.key, self.mode, self.dtype = wrapper, key, mode, np.dtype(np.float32)


class Itself(R.Node):
    """``np.<func>(arg)`` computed by NumPy itself on the loop's argument values: the function's name, the argument's
    tree, the result's dtype."""

    def __init__(self, func, arg, dtype):
        self.func, self.arg, self.dtype = func, arg, np.dtype(dtype)


class SizeGet(R.Node):
    """``obj.get(row column, col column)`` of a ``SizeTermMatrix``: the table's value at the rows' positions."""

    def __init__(self, obj, row, col, dtype):
        self.obj, self.row, self.col, self.dtype = obj, row, col, np.dtype(dtype)


class _FakeSkim:
    """A skim wrapper on the build sample: float32 values (only their dtype is read there)."""

    def __init__(self, n, index):
        self.n, self.index = n, index

    def _v(self):
        return pd.Series(np.ones(self.n, dtype=np.float32), index=self.index)

    def __getitem__(self, key):
        return self._v()

    def reverse(self, key):
        return self._v()

    def max(self, key):
        return self._v()

    def lookup(self, key, reverse=False):
        return self._v()


def _is_skim(v):
    return isinstance(v, (_sk.SkimWrapper, _sk.Skim3dWrapper))


def _is_size(v):
    return all(hasattr(v, a) for a in ("get_rows", "cols_to_indexes", "data", "get"))


def _literal(node):
    s = node.slice if not isinstance(getattr(node, "slice", None), ast.Index) else node.slice.value
    try:
        return ast.literal_eval(s)
    except ValueError:
        return None


def _column_name(node):
    """df.x / df['x'] -> 'x', else None."""
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "df":
        return node.attr
    if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and node.value.id == "df":
        k = _literal(node)
        return k if isinstance(k, str) else None
    return None


class _Hook:
    """The build's grid nodes (``rows.HOOKS``): skims, size terms, powers, math functions."""

    def __init__(self, skims, sizes, locals_d):
        self.skims, self.sizes, self.locals_d = skims, sizes, locals_d

    def __call__(self, node, sample, frame, vars_):
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and node.value.id in self.skims:
            key = _literal(node)
            if key is None or not isinstance(key, (str, tuple)):
                raise R.Unsupported("a skim key that is not a literal")
            if R.dtype_of(sample(node)) != np.float32:
                raise R.Unsupported("a skim value that is not float32")
            return GSkim(node.value.id, key, "get")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            f = node.func
            if isinstance(f.value, ast.Name) and f.value.id in self.skims and f.attr in ("reverse", "max", "lookup"):
                if (
                    not node.args
                    or not isinstance(node.args[0], ast.Constant)
                    and not isinstance(node.args[0], ast.Tuple)
                ):
                    raise R.Unsupported("a skim method's key")
                key = ast.literal_eval(node.args[0])
                mode = f.attr
                if f.attr == "lookup":
                    rev = False
                    if len(node.args) > 1:
                        rev = ast.literal_eval(node.args[1])
                    for kw in node.keywords:
                        if kw.arg == "reverse":
                            rev = ast.literal_eval(kw.value)
                    mode = "reverse" if rev else "get"
                elif node.keywords or len(node.args) != 1:
                    raise R.Unsupported("a skim method's arguments")
                if R.dtype_of(sample(node)) != np.float32:
                    raise R.Unsupported("a skim value that is not float32")
                return GSkim(f.value.id, key, mode)
            if isinstance(f.value, ast.Name) and f.value.id in self.sizes and f.attr == "get":
                if len(node.args) != 2 or node.keywords:
                    raise R.Unsupported("size terms' get arguments")
                row, col = _column_name(node.args[0]), _column_name(node.args[1])
                if row is None or col is None:
                    raise R.Unsupported("size terms' get of something other than columns")
                return SizeGet(f.value.id, row, col, np.asarray(self.locals_d[f.value.id].data).dtype)
            if (
                f.attr == "apply"
                and len(node.args) == 1
                and not node.keywords
                and isinstance(node.args[0], ast.Attribute)
                and isinstance(node.args[0].value, ast.Name)
                and node.args[0].value.id == "np"
                and node.args[0].attr in _MATH
            ):
                # X.apply(np.f) is np.f(X): pandas hands a ufunc the whole Series (grid._ApplyUfunc)
                call = ast.copy_location(ast.Call(func=node.args[0], args=[f.value], keywords=[]), node)
                return self(ast.fix_missing_locations(call), sample, frame, vars_)
            if (
                isinstance(f.value, ast.Name)
                and f.value.id == "np"
                and (f.attr in _MATH or f.attr in _ITSELF)
                and len(node.args) == 1
                and not node.keywords
            ):
                a = R.build(node.args[0], sample, frame, vars_)
                dt = R.dtype_of(sample(node))
                name = np.dtype(dt).name
                if name in _MATH_DTYPES.get(f.attr, ()) and np.dtype(a.dtype).kind in "biuf":
                    return R.Op(f.attr, [a], dt, dt)
                if (
                    name in _ITSELF.get(f.attr, ())
                    and not isinstance(a, R.Const)
                    and np.dtype(a.dtype).name in ("float32", "float64", "int8", "int16", "int32", "int64")
                    and getattr(np, f.attr)(np.ones(1, dtype=a.dtype)).dtype == dt
                    and layout_free(f.attr, dt)
                ):
                    return Itself(f.attr, a, dt)
                raise R.Unsupported(f"np.{f.attr} in {dt}")
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            if (
                not isinstance(node.right, ast.Constant)
                or isinstance(node.right.value, bool)
                or not isinstance(node.right.value, (int, float))
            ):
                raise R.Unsupported("a power with an exponent that is not a number")
            a = R.build(node.left, sample, frame, vars_)
            dt = R.dtype_of(sample(node))
            e = node.right.value
            if dt in (np.float64, np.float32) and np.dtype(a.dtype).kind in "biuf":
                return R.Op("pow", [a, R.Const(float(e))], dt, dt)
            if dt == np.int64 and np.dtype(a.dtype) == np.int64 and isinstance(e, int) and e >= 0:
                return R.Op("ipow", [a, R.Const(int(e))], dt, dt)
            raise R.Unsupported(f"a power in {dt}")
        return None


class _GGen(R.Generator):
    """Code for the grid: a chooser's column at [t], an alternative's at [d], a cell's at [t, d]; skims and size terms
    as inputs."""

    def __init__(self, sides):
        super().__init__()
        self.sides = sides
        self.gskims, self.sizes = {}, {}
        self.itself = {}  # (function, argument's dtype, the argument's text) -> (the input's name, node, lines, code)
        self.derived = {}  # (size terms' input, function, result dtype) -> (the table's name, an entry's code)

    def col(self, c):
        k = (c.name, c.codes is not None)
        if k not in self.cols:
            self.cols[k] = (f"c{len(self.cols)}", c)
        side = self.sides[c.name]
        return self.cols[k][0] + {"c": "[t]", "a": "[d]", "x": "[t, d]"}[side]

    def expr(self, n):
        if isinstance(n, GSkim):
            k = (n.wrapper, n.key, n.mode)
            if k not in self.gskims:
                self.gskims[k] = (f"g{len(self.gskims)}", n)
            return self.gskims[k][0] + "[t, d]"
        if isinstance(n, SizeGet):
            k = (n.obj, n.row, n.col)
            if k not in self.sizes:
                self.sizes[k] = (f"z{len(self.sizes)}", n)
            z = self.sizes[k][0]
            ix = {"c": "[t]", "a": "[d]", "x": "[t, d]"}
            return f"{z}_lut[{z}_r{ix[self.sides[n.row]]}, {z}_c{ix[self.sides[n.col]]}]"
        if isinstance(n, Itself):
            # the argument in its own dtype, as the grid hands it to NumPy; its lines are the argument kernel's, not
            # the row's.  The same call with the same argument (a spec's second copy of a row) is one input.
            mark = len(self.lines)
            code = self.cast(n.arg, n.arg.dtype)
            lines = self.lines[mark:]
            del self.lines[mark:]
            # the argument's text with its own locals named by their order and its constants by their values: the
            # same argument is the same text, wherever in the spec it is written
            names = {}
            text = "\n".join([*lines, code])
            text = re.sub(r"\b[vr]\d+\b", lambda m: names.setdefault(m.group(0), f"_{len(names)}"), text)
            text = re.sub(r"\bparams\[(\d+)\]", lambda m: f"<{float(self.params[int(m.group(1))])!r}>", text)
            k = (n.func, np.dtype(n.arg.dtype).name, text)
            if k not in self.itself:
                self.itself[k] = (f"p{len(self.itself)}", n, lines, code)
            return self.itself[k][0] + "[t, d]"
        return super().expr(n)

    def op(self, n):
        op, a = n.op, n.args
        dt = n.loop
        if op in ("&", "|"):
            kinds = [R.bit_kind(x) for x in a]
            if not all(k == np.bool_ for k in kinds) and not all(k is not None and k.kind in "iu" for k in kinds):
                # a boolean with a non-boolean: the grid's NumPy arrays keep the integers (True | 2 is 3, True & 10 is
                # 0 as an int8), the sample's pandas Series make a boolean of them -- the grid evaluates the row
                R.note_mixed(op, a, "fallback (grid)")
                raise R.Unsupported("& | of a boolean with a non-boolean on the grid")
        if op in _MATH:
            T = R.NUMPY_TYPE[np.dtype(dt).name]
            arg = self.cast(a[0], dt)
            if isinstance(a[0], SizeGet):
                # a function of a size term is that function of the table's entry: every entry's value is made once
                # per table by the same call (``derived``), and the cell reads it at the entry's place
                read = self.expr(a[0])
                z = read.split("_lut[", 1)[0]
                name = f"{z}_{op}_{np.dtype(dt).name}"
                self.derived[(z, op, np.dtype(dt).name)] = (name, f"{T}({_MATH[op]}({arg.replace(read, 'lut[r, c]')}))")
                return f"{T}({name}{read[len(z) + 4 :]})"
            return f"{T}({_MATH[op]}({arg}))"
        if op == "pow":
            # ndarray ** scalar: NumPy's fast_scalar_power for 2, 1, -1, 0.5 and 0, np.power for the others, in the
            # result's dtype
            T = R.NUMPY_TYPE[np.dtype(dt).name]
            x = self.let(self.cast(a[0], dt), dt)
            e = float(a[1].value)
            if e == 2.0:
                return f"{T}({x} * {x})"
            if e == 1.0:
                return f"{T}(+{x})"
            if e == -1.0:
                return f"{T}({T}(1.0) / {x})"
            if e == 0.5:
                return f"{T}(np.sqrt({x}))"
            if e == 0.0:
                return f"{T}(1.0)"
            return f"{T}(np.power({x}, {T}({self.param(e)})))"
        if op == "ipow":
            x = self.let(self.cast(a[0], np.int64), np.int64)
            e = int(a[1].value)
            if e == 0:
                return "np.int64(1)"
            return "(" + " * ".join([x] * e) + ")"
        return super().op(n)


def _sides(columns):
    sides = {}
    for name in columns.alternatives:
        sides[name] = "a"
    for name in columns.choosers:
        sides[name] = "c"
    for name in columns.cells:
        sides[name] = "x"
    return sides


def _array_dtype_key(a):
    a = np.asarray(a)
    return "category" if a.dtype == object else str(a.dtype)


def _sample_frame(columns, sides):
    """A few rows of the long table: the alternatives' columns at d, the choosers' at t, the cells' at (t, d); object
    columns (categoricals and strings) as pandas categoricals."""
    nt, md = max(1, min(columns.n, 4)), max(1, min(columns.m, 8))
    tt, dd = np.repeat(np.arange(nt), md), np.tile(np.arange(md), nt)
    data = {}
    for name, side in sides.items():
        a = (
            columns.cells[name]
            if side == "x"
            else (columns.choosers[name] if side == "c" else columns.alternatives[name])
        )
        a = np.asarray(a)
        v = a[tt, dd] if side == "x" else (a[tt] if side == "c" else a[dd])
        if v.dtype == object:
            ok = all(
                isinstance(x, str) or x is None or (isinstance(x, float) and np.isnan(x)) for x in a.ravel()[:2000]
            )
            if not ok:
                raise R.Unsupported(f"object column {name} with values that are not strings")
            v = pd.Categorical(v)
        data[name] = v
    return pd.DataFrame(data)


class CompiledGrid:
    """A one-column interaction spec as loops over the grid's cells: ``CHUNK`` rows a kernel, the kernels called in
    the rows' order."""

    def __init__(self, spec, columns, locals_d, n_acc):
        exprs = _grid.expressions(spec)
        coefs = list(spec.iloc[:, 0])
        sides = _sides(columns)
        self.sides, self.n_acc, self.exprs = sides, n_acc, exprs
        frame = _sample_frame(columns, sides)
        locals_d = locals_d or {}
        skims = {k for k, v in locals_d.items() if _is_skim(v)}
        sizes = {k for k, v in locals_d.items() if not _is_skim(v) and _is_size(v)}
        env = {}
        for k, v in locals_d.items():
            env[k] = _FakeSkim(len(frame), frame.index) if k in skims else v
        env["df"], env["np"], env["pd"] = frame, np, pd
        R.begin_build()
        hook = _Hook(skims, sizes, locals_d)
        R.HOOKS.append(hook)
        gen = _GGen(sides)
        temps, local = {}, {}  # temporary -> dtype; temporary -> its local
        gen.var_ref = lambda name: local[name] if name in local else (_ for _ in ()).throw(R.Unsupported(name))
        body = []  # per row: (pre lines, lines, the local it defines if it is a temporary)
        self.fallback = []  # (row, its temporaries' rows)
        temp_rows = []
        try:
            for k, (e, c) in enumerate(zip(exprs, coefs)):
                e = str(e)
                if e.startswith("_"):
                    at = e.index("@")
                    name, rhs = e[:at], e[at + 1 :]
                    temp_rows.append(k)
                    try:
                        tree = ast.parse(rhs.strip(), mode="eval").body
                        node = R.build(tree, R.Sampler(env), frame, dict(temps))
                        if isinstance(node, R.Const):
                            raise R.Unsupported("a constant temporary")
                        mark = len(gen.lines)
                        code = gen.cast(node, node.dtype)
                        pre = gen.lines[mark:]
                        del gen.lines[mark:]
                        lname = f"q{k}"
                        body.append((pre, [f"            {lname} = {code}"], lname))
                        local[name] = lname
                        temps[name] = node.dtype
                    except R.Unsupported:
                        local.pop(name, None)
                        temps.pop(name, None)
                    with np.errstate(all="ignore"):
                        try:
                            env[name] = eval(compile(ast.parse(rhs.strip(), mode="eval"), "<xg>", "eval"), {}, env)
                        except Exception:
                            env.pop(name, None)
                    continue
                try:
                    if e.startswith("@"):
                        tree = ast.parse(e[1:].strip(), mode="eval").body
                    else:
                        tree = R.pandas_row_tree(e, frame)
                    node = R.build(tree, R.Sampler(env), frame, dict(temps))
                    if isinstance(node, R.Const):
                        raise R.Unsupported("a constant row")
                    mark = len(gen.lines)
                    code = gen.cast(node, node.dtype)
                    pre = gen.lines[mark:]
                    del gen.lines[mark:]
                    vdt = np.dtype(node.dtype)
                    ref = gen.param(float(c))
                    if vdt == np.bool_ and np.isfinite(c):
                        lines = [f"            if {code}:"] + [f"                u{j} += {ref}" for j in range(n_acc)]
                    else:
                        tdt = (np.zeros(2, dtype=vdt) * c).dtype  # grid._accumulate: v * coefficient
                        if tdt.name not in ("float32", "float64"):
                            raise R.Unsupported(f"a term of dtype {tdt}")
                        T = R.NUMPY_TYPE[tdt.name]
                        x = f"(1.0 if {code} else 0.0)" if vdt == np.bool_ else f"{T}({code})"
                        lines = [f"            term = {T}({x} * {T}({ref}))"]
                        lines += [f"            u{j} += np.float64(term)" for j in range(n_acc)]
                    body.append((pre, lines, None))
                except R.Unsupported as why:
                    j = len(self.fallback)
                    self.fallback.append((k, list(temp_rows)))
                    self.why = getattr(self, "why", {})
                    self.why[k] = str(why)
                    body.append(([], [f"            u{a} += fb{j}[t, d]" for a in range(n_acc)], None))
        finally:
            R.HOOKS.remove(hook)
        if gen.luts:
            raise R.Unsupported("a reindexed table in a grid spec")
        self.cols = [gen.cols[k] for k in gen.cols]
        self.gskims = [gen.gskims[k] for k in gen.gskims]
        self.sizes = [gen.sizes[k] for k in gen.sizes]
        self.params = np.asarray(gen.params, dtype=np.float64)
        self.tables = [np.asarray(t, dtype=np.bool_) for t in gen.tables]
        itself = list(gen.itself.values())  # in the order they were met: one may read a temporary that reads another
        args = [a for a, _ in self.cols] + [a for a, _ in self.gskims]
        args += [x for z, _ in self.sizes for x in (f"{z}_lut", f"{z}_r", f"{z}_c")]
        args += [f"t{j}" for j in range(len(self.tables))] + [f"fb{j}" for j in range(len(self.fallback))]
        args += [name for name, _node, _lines, _code in itself]
        args += [name for name, _code in gen.derived.values()]
        self.args = args
        # A kernel reads the accumulators of a cell, adds its rows in order and writes them back (float64 in memory
        # between kernels: the same sums).  A temporary of an earlier kernel that its rows read is computed again
        # first: the same operations on the same cell, the same value.
        made = {lname: b for b, (_pre, _lines, lname) in enumerate(body) if lname is not None}

        def reads(b):
            return [made[q] for q in set(re.findall(r"\bq\d+\b", "\n".join(body[b][0] + body[b][1]))) if made[q] != b]

        accumulators = [f"U{j}" for j in range(n_acc)]
        src = ["import numpy as np", "import numba as nb", ""]
        # the arguments NumPy's own functions take: a kernel each, writing the argument of every cell (with the
        # temporaries it reads computed first, as a rows' kernel computes them)
        self.itself = []  # (the input's name, the function, the argument's dtype, the result's, its kernel, the used)
        for name, node, alines, acode in itself:
            text = "\n".join(alines + [acode])
            again, todo = set(), [made[q] for q in set(re.findall(r"\bq\d+\b", text))]
            while todo:
                b = todo.pop()
                if b not in again:
                    again.add(b)
                    todo.extend(reads(b))
            lines = []
            for b in sorted(again):
                lines.extend("    " + ln for ln in body[b][0])
                lines.extend(body[b][1])
            lines.extend("    " + ln for ln in alines)
            lines.append(f"            P[i] = {acode}")
            text = "\n".join(lines)
            used = [a for a in args if re.search(rf"\b{a}\b", text)]
            if name in used:
                raise R.Unsupported("a function's argument that reads the function's own result")
            fname = f"kself_{name}"
            self.itself.append((name, node.func, np.dtype(node.arg.dtype), node.dtype, fname, used))
            src += [
                "@nb.njit(cache=True, error_model='numpy', boundscheck=False)",
                f"def {fname}(n, m, {', '.join(used + ['params', 'P'])}):",
                "    for t in range(n):",
                "        for d in range(m):",
                "            i = t * m + d",
            ]
            src += lines
            src.append("")
        # the size terms' tables under a function: a kernel each, the function of every entry
        self.derived = []  # (the table's name, the size terms' input, the result's dtype, its kernel)
        for (z, _op, dtn), (name, code) in gen.derived.items():
            self.derived.append((name, z, np.dtype(dtn), f"ktable_{name}"))
            src += [
                "@nb.njit(cache=True, error_model='numpy', boundscheck=False)",
                f"def ktable_{name}(lut, out):",
                "    for r in range(lut.shape[0]):",
                "        for c in range(lut.shape[1]):",
                f"            out[r, c] = {code}",
                "",
            ]
        self.kernels = []
        for c0 in range(0, len(body), CHUNK):
            part = list(range(c0, min(c0 + CHUNK, len(body))))
            again, todo = set(), [b for row in part for b in reads(row) if b < c0]
            while todo:
                b = todo.pop()
                if b not in again:
                    again.add(b)
                    todo.extend(reads(b))
            lines = []
            for b in sorted(again) + part:
                lines.extend("    " + ln for ln in body[b][0])
                lines.extend(body[b][1])
            text = "\n".join(lines)
            used = [a for a in args if re.search(rf"\b{a}\b", text)]
            name = f"kgrid_{c0 // CHUNK}"
            self.kernels.append((name, used))
            src += [
                "@nb.njit(cache=True, error_model='numpy', boundscheck=False)",
                f"def {name}(n, m, {', '.join(used + ['params'] + accumulators)}):",
                "    for t in range(n):",
                "        for d in range(m):",
                "            i = t * m + d",
            ]
            src += [f"            u{j} = U{j}[i]" for j in range(n_acc)]
            src += lines
            src += [f"            U{j}[i] = u{j}" for j in range(n_acc)]
            src.append("")
        self.source = "\n".join(src) + "\n"
        self.fns = [(R.kernel(self.source, name), used) for name, used in self.kernels]
        self.itself = [
            (name, func, adt, rdt, R.kernel(self.source, fname), used)
            for name, func, adt, rdt, fname, used in self.itself
        ]
        self.derived = [(name, z, rdt, R.kernel(self.source, fname)) for name, z, rdt, fname in self.derived]
        self._tables = {}  # a derived table's name -> (its size terms' content key, the table)
        self.spec = spec

    def _derived_table(self, name, fn, obj, lut, rdt):
        """The size terms' table under a function.  Size terms that say what they hold (``memo_key``: the step makes
        its size terms anew for every call, of the same land use) have it made once for the same content; for any
        other object it is made for the call in hand."""
        key = obj.memo_key() if hasattr(obj, "memo_key") else None
        hit = self._tables.get(name)
        if key is not None and hit is not None and hit[0] == key and hit[1].shape == lut.shape:
            return hit[1]
        out = np.empty(lut.shape, dtype=rdt)
        fn(lut, out)
        if key is not None:
            self._tables[name] = (key, out)
        return out

    def run(self, columns, store, locals_d, gate, frame, alt_frame, starts):
        n, m = columns.n, columns.m
        grid = _grid.Grid(columns, store)
        values = {}
        for a, c in self.cols:
            side = self.sides[c.name]
            arr = (
                columns.cells[c.name]
                if side == "x"
                else (columns.choosers[c.name] if side == "c" else columns.alternatives[c.name])
            )
            arr = np.asarray(arr)
            if c.codes is not None:
                flat = arr.ravel()
                codes, uniques = pd.factorize(flat, use_na_sentinel=True)
                where = {v: k for k, v in enumerate(c.codes)}
                lut = np.array([where.get(v, -3) for v in uniques.tolist()], dtype=np.int64)
                out = np.full(len(flat), -1, dtype=np.int64)
                ok = codes >= 0
                if len(lut):
                    out[ok] = lut[codes[ok]]
                values[a] = out.reshape(arr.shape)
            else:
                values[a] = np.ascontiguousarray(arr.astype(c.dtype, copy=False))
        if self.gskims:
            env_g = {}
            for k, v in (locals_d or {}).items():
                if isinstance(v, _sk.Skim3dWrapper):
                    env_g[k] = _grid.Skim3d(v, grid)
                elif isinstance(v, _sk.SkimWrapper):
                    env_g[k] = _grid.Skim(v, grid)
            for a, s in self.gskims:
                w = env_g[s.wrapper]
                if s.mode == "get":
                    v = w[s.key]
                elif s.mode == "reverse":
                    v = w.reverse(s.key)
                else:
                    v = w.max(s.key)
                v = np.asarray(v)
                if v.dtype != np.float32 or v.ndim != 2:
                    raise _Mismatch(f"skim {s.key!r}: {v.dtype}, {v.ndim}-D")
                values[a] = np.broadcast_to(v, (n, m))
        for z, s in self.sizes:
            obj = locals_d[s.obj]
            for which, name in (("r", s.row), ("c", s.col)):
                side = self.sides[name]
                arr = (
                    columns.cells[name]
                    if side == "x"
                    else (columns.choosers[name] if side == "c" else columns.alternatives[name])
                )
                arr = np.asarray(arr)
                if which == "r":
                    pos = obj.get_rows(arr.ravel()).astype(np.int64)
                else:
                    pos = np.asarray(obj.get_cols(arr.ravel()), dtype=np.int64)
                values[f"{z}_{which}"] = pos.reshape(arr.shape)
            values[f"{z}_lut"] = np.ascontiguousarray(np.asarray(obj.data))
            for name, z_of, rdt, fn in self.derived:
                if z_of == z:
                    values[name] = self._derived_table(name, fn, obj, values[f"{z}_lut"], rdt)
        for j, t in enumerate(self.tables):
            values[f"t{j}"] = t
        for name, func, adt, rdt, fn, used in self.itself:  # in order: a later argument may read an earlier result
            P = np.empty(n * m, dtype=adt)
            fn(n, m, *[values[a] for a in used], self.params, P)
            with np.errstate(all="ignore"):
                result = getattr(np, func)(P)
            if result.dtype != rdt:
                raise _Mismatch(f"np.{func}: {result.dtype}")
            values[name] = result.reshape(n, m)
        for j, (k, trows) in enumerate(self.fallback):
            sub = self.spec.iloc[list(trows) + [k]]
            values[f"fb{j}"] = np.ascontiguousarray(
                _grid.utilities.plain(sub, columns, store, locals_d, gate=gate, frame=frame, alt_frame=alt_frame),
                dtype=np.float64,
            )
        Us = [np.zeros(n * m)] if starts is None else [np.full(n * m, float(v)) for v in starts]
        R.in_order([(fn, (n, m, *[values[a] for a in used], self.params, *Us)) for fn, used in self.fns])
        out = [U.reshape(n, m) for U in Us]
        return out[0] if starts is None else out


_COMPILED = {}
NOT_COMPILED = []  # why, of each spec left to the grid's own way


def _key(spec, columns, locals_d, n_acc):
    sides = _sides(columns)
    cols = []
    for name, side in sorted(sides.items()):
        a = (
            columns.cells[name]
            if side == "x"
            else (columns.choosers[name] if side == "c" else columns.alternatives[name])
        )
        cols.append((name, side, _array_dtype_key(a)))
    scal = []
    wraps = []
    for k, v in sorted((locals_d or {}).items(), key=lambda kv: kv[0]):
        if isinstance(v, (bool, int, float, str, np.integer, np.floating, np.bool_)):
            scal.append((k, repr(v)))
        elif _is_skim(v):
            wraps.append(
                (
                    k,
                    type(v).__name__,
                    getattr(v, "orig_key", None),
                    getattr(v, "dest_key", None),
                    getattr(v, "dim3_key", None),
                )
            )
        elif _is_size(v):
            wraps.append((k, "size", str(np.asarray(v.data).dtype)))
    return (
        tuple(map(str, _grid.expressions(spec))),
        tuple(repr(float(x)) for x in spec.iloc[:, 0]),
        tuple(cols),
        tuple(scal),
        tuple(wraps),
        n_acc,
    )


def utilities(spec, columns, store, locals_d=None, gate=0.75, frame=None, alt_frame=None, starts=None):
    """``grid.utilities`` with the spec compiled (``CompiledGrid``); the grid's own way where it is not."""
    if spec.shape[1] != 1 or len(spec) > MAX_ROWS or columns.n == 0 or columns.m == 0:
        return _grid.utilities.plain(
            spec, columns, store, locals_d, gate=gate, frame=frame, alt_frame=alt_frame, starts=starts
        )
    n_acc = 1 if starts is None else len(starts)
    try:
        key = _key(spec, columns, locals_d, n_acc)
    except Exception:
        key = None
    comp = _COMPILED.get(key) if key is not None else None
    if key is not None and key not in _COMPILED:
        try:
            comp = CompiledGrid(spec, columns, locals_d, n_acc)
        except Exception as why:  # Unsupported, or a row Python cannot evaluate on the sample
            NOT_COMPILED.append(f"{type(why).__name__}: {str(why)[:120]}")
            comp = None
        _COMPILED[key] = comp
    if comp is None:
        return _grid.utilities.plain(
            spec, columns, store, locals_d, gate=gate, frame=frame, alt_frame=alt_frame, starts=starts
        )
    try:
        return comp.run(columns, store, locals_d, gate, frame, alt_frame, starts)
    except _Mismatch:
        return _grid.utilities.plain(
            spec, columns, store, locals_d, gate=gate, frame=frame, alt_frame=alt_frame, starts=starts
        )
