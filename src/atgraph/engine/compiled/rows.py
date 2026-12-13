"""A spec's rows as one loop over the choosers.

The plain code evaluates a spec the way ActivitySim does: every row's expression over all choosers at once (pandas
and NumPy arithmetic, one temporary array per operation: ``expressions.expression_values``), and then the utilities,
a sum over the rows in spec order (``expressions.utilities``).  Here the rows are translated into one generated loop
over the choosers (numba) that computes each row's value for one chooser and adds it into that chooser's utilities
at once.  A row the compiler does not cover is evaluated the plain way and read by the loop.

Why the numbers are the plain code's, bit for bit.  Each operation of a covered row runs in the dtype NumPy and
pandas give it there: the dtypes are read off the row's own subexpressions, evaluated by Python on a sample of the
choosers (value-based casting of Python scalars included), and the loop casts both operands to the operation's loop
dtype first (float32 stays float32; a comparison runs in its operands' common dtype); a subtree without a column or
a skim is a constant, folded by Python itself; the minimum and maximum propagate NaN as NumPy's do; a row's value
goes into float64 as ``expression_values`` stores it; the sum adds the value times each nonzero coefficient in spec
order, and times every coefficient where the value is not finite, as ``expressions.utilities`` does.  A row that
is a finite constant altogether (an alternative's constant written as ``1``, a coefficient times a number) is a
parameter of the loop, the float64 that ``expression_values`` writes into each of its cells (``constant_row``).

Covered: '@' rows, and the pandas rows made of column names, comparisons and & | ~; ``df.x`` and ``df['x']``, the
skim wrappers' string keys, Python scalars (locals, coefficients, constants), + - * /, & |, unary - and ~, the six
comparisons, ``np.minimum``, ``np.maximum``, ``np.where``, ``astype`` between numeric dtypes, ``reindex`` of a
numeric series by an integer key, and ``isin`` of a list of constants on a categorical column.  Anything else
(another call, a column of an object or extension dtype in arithmetic, a pandas row with arithmetic) leaves its row
to the plain evaluation.

The parts, in the order of this file: the typed tree of a row (``Node`` and its kinds, ``build``); the generator of
the loop's source (``Generator``); a spec as its kernels (``Compiled``); the nested logit as one loop
(``nested_logit``); a preprocessor as one loop (``CompiledPre``); the skim values of a call gathered once
(``prefetch``); and the compiled specs kept by model, segment, dtypes and scalar values (``compiled_spec``,
``compiled_spec_after``, ``compiled_preprocessor``).  The generated source is kept as files under ``CACHE``, named by
its content, where numba keeps the machine code beside it; ``set_cache`` points it at a run's cache directory.

The first run with a model compiles its kernels (numba compiles a function when it is first called with its argument
types), later runs load them.  Every worker of a run reaches the same kernel at about the same time, so a kernel's
first call in a process is made holding the kernel's lock (``Once``): one worker compiles it, the others wait and
then load what it kept -- the compiler's seconds and memory once for the run, not once per worker.  Where several
kernels are called one after the other (``in_order``: the kernels of one spec), a worker first compiles those that
no other worker is compiling, so the workers that arrive together compile different kernels at the same time.
"""

from __future__ import annotations

import ast
import builtins
import contextlib
import hashlib
import os
import re
import sys
import time
import types
from pathlib import Path

try:
    import fcntl
except ImportError:  # no POSIX file locks on this system: a kernel's first call is then made without one
    fcntl = None

import numpy as np
import pandas as pd

from .. import expressions as _expr
from .. import speed

SKIM_NAMES = ("odt_skims", "dot_skims", "od_skims")  # the wrappers' names in ActivitySim's mode choice specs
CACHE = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "atgraph" / "compiled"
SAMPLE = 64  # choosers a spec is built on: the dtypes of its rows are read off them


def set_cache(directory):
    """Keep the generated kernels under ``directory`` (a run: beside its skim store)."""
    global CACHE
    CACHE = Path(directory)


class Unsupported(Exception):
    """What the compiler does not cover: the row, or the spec, goes the plain way."""


# ---------------------------------------------------------------- the typed tree


class Node:
    dtype = None  # np.dtype of the node's values (per chooser), or None for a folded constant


class Const(Node):
    def __init__(self, value):
        self.value = value


class Col(Node):
    def __init__(self, name, dtype, codes=None):
        self.name, self.dtype, self.codes = name, np.dtype(dtype), codes  # codes: categories of a categorical


class Skim(Node):
    def __init__(self, wrapper, key):
        self.wrapper, self.key, self.dtype = wrapper, key, np.dtype(np.float32)


class Op(Node):
    def __init__(self, op, args, dtype, loop):
        self.op, self.args, self.dtype, self.loop = (
            op,
            args,
            np.dtype(dtype),
            (None if loop is None else np.dtype(loop)),
        )


class Var(Node):
    """An earlier target of the preprocessor (its value per chooser, as assign_variables keeps it in scope)."""

    def __init__(self, name, dtype):
        self.name, self.dtype = name, np.dtype(dtype)


class Reindex(Node):
    """``reindex(table.col, key)``: the column's value at each chooser's key (a zone id), from a lookup array."""

    def __init__(self, lut, ok, key, dtype):
        self.lut, self.ok, self.key, self.dtype = lut, ok, key, np.dtype(dtype)


class IsIn(Node):
    def __init__(self, col, values, nan_in):
        self.col, self.values, self.nan_in, self.dtype = col, list(values), bool(nan_in), np.dtype(bool)


# During a build: each categorical column's canonical values -- the values the spec compares it with or tests its
# membership in, in order of first appearance.  A kernel reads a categorical as the index of its value in that list
# (-1 for NaN, -3 for any other value: ``codes_of``), so it does not depend on the categories of the frame it runs on
# (Stage 5's frames carry only the trip periods present: a kernel that read the codes of its sample's categories
# compared the wrong codes on them).
_CANON = {}


def begin_build():
    """A new build's canonical values (``_CANON``): the lists earlier builds handed their columns stay theirs."""
    global _CANON
    _CANON = {}


# & | of a boolean with a non-boolean each build met: (op, operands, what the kernel does) -- "bitwise", "as
# before" or "fallback" (the row left to the plain evaluation).  Kept for a look at a new model's specs.
MIXED = []


def bit_kind(node):
    """The dtype & | see of an operand (a constant: bool, or None -- an integer or float constant)."""
    if isinstance(node, Const):
        return np.dtype(np.bool_) if isinstance(node.value, (bool, np.bool_)) else None
    return None if node.dtype is None else np.dtype(node.dtype)


def _describe(node, depth=0):
    if depth > 3:
        return "..."
    if isinstance(node, Col):
        return f"{node.name}:{'cat' if node.codes is not None else node.dtype}"
    if isinstance(node, Const):
        return repr(node.value)
    if isinstance(node, Op):
        return f"{node.op}[{node.dtype}](" + ", ".join(_describe(x, depth + 1) for x in node.args) + ")"
    return f"{type(node).__name__}:{node.dtype}"


def note_mixed(op, args, what):
    line = (op, " ; ".join(_describe(x) for x in args), what)
    MIXED.append(line)


def codes_of(series, canon):
    """A categorical column as indices into ``canon`` (-1 NaN, -3 a value not in it)."""
    where = {v: k for k, v in enumerate(canon)}
    lut = np.array([where.get(v, -3) for v in series.cat.categories.tolist()], dtype=np.int64)
    codes = series.cat.codes.to_numpy().astype(np.int64)
    out = np.full(len(codes), -1, dtype=np.int64)
    m = codes >= 0
    if len(lut):
        out[m] = lut[codes[m]]
    return out


def _is_scalar(v):
    return not isinstance(v, (pd.Series, pd.DataFrame)) and np.ndim(v) == 0


def dtype_of(v):
    if isinstance(v, pd.Series):
        return v.dtype
    return np.asarray(v).dtype


class Sampler:
    """A row's subexpressions evaluated by Python on the sample (the dtypes the long table's arithmetic gives)."""

    def __init__(self, env):
        self.env = env
        self.memo = {}

    def __call__(self, node):
        hit = self.memo.get(id(node))
        if hit is None or hit[0] is not node:  # the node itself kept with its value: an id is never reused here
            code = compile(ast.Expression(body=node), "<a spec row>", "eval")
            with np.errstate(all="ignore"):
                hit = self.memo[id(node)] = (node, eval(code, {}, self.env))
        return hit[1]


_BIN = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/", ast.BitAnd: "&", ast.BitOr: "|"}
_CMP = {ast.Eq: "==", ast.NotEq: "!=", ast.Lt: "<", ast.LtE: "<=", ast.Gt: ">", ast.GtE: ">="}


# Hooks a caller sets for the length of a build (``compiled.grid``: the grid's skims, size terms, powers and math
# functions): each
# is called first with (node, sample, frame, vars_) and returns a node, or None to leave the node to build.
HOOKS = []


def build(node, sample, frame, vars_=None):
    vars_ = vars_ or {}
    for hook in HOOKS:
        hit = hook(node, sample, frame, vars_)
        if hit is not None:
            return hit
    if isinstance(node, ast.Name) and node.id in vars_:
        if np.dtype(vars_[node.id]).kind not in "biuf" if not isinstance(vars_[node.id], pd.CategoricalDtype) else True:
            raise Unsupported(f"earlier target {node.id} of dtype {vars_[node.id]}")
        return Var(node.id, vars_[node.id])
    v = sample(node)
    if _is_scalar(v) and not _reads(node, vars_):
        return Const(v)
    if _is_scalar(v):
        raise Unsupported("a scalar that reads a column or a skim")
    dt = dtype_of(v)
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "df":
        return _col(node.attr, frame)
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "reindex"
        and len(node.args) == 2
        and not node.keywords
    ):
        series = sample(node.args[0])
        if not isinstance(series, pd.Series) or series.dtype.kind not in "biuf" or node.args[0] is None:
            raise Unsupported("reindex of a non-numeric series")
        if np.dtype(dt) != series.dtype:
            raise Unsupported("reindex that changes the dtype (a missing key)")
        key = build(node.args[1], sample, frame, vars_)
        if np.dtype(key.dtype).kind not in "iu":
            raise Unsupported("reindex by a non-integer key")
        ids = series.index.to_numpy()
        if ids.dtype.kind not in "iu" or (len(ids) and ids.min() < 0):
            raise Unsupported("reindex on a non-integer index")
        top = int(ids.max()) + 1 if len(ids) else 1
        if top > 50_000_000 or not series.index.is_unique:
            raise Unsupported("reindex index too large or not unique")
        lut = np.zeros(top, dtype=series.dtype)
        ok = np.zeros(top, dtype=np.bool_)
        lut[ids] = series.to_numpy()
        ok[ids] = True
        return Reindex(lut, ok, key, dt)
    if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
        key = _const_key(node)
        if key is None and isinstance(node.slice, ast.Name):
            key = sample(node.slice)
        if node.value.id == "df" and isinstance(key, str):
            return _col(key, frame)
        if node.value.id in SKIM_NAMES and isinstance(key, str):
            if dt != np.float32:
                raise Unsupported(f"skim {key} of dtype {dt}")
            return Skim(node.value.id, key)
        raise Unsupported("subscript")
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN:
        a, b = build(node.left, sample, frame, vars_), build(node.right, sample, frame, vars_)
        _check_numeric(dt)
        return Op(_BIN[type(node.op)], [a, b], dt, dt)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.Invert)):
        a = build(node.operand, sample, frame, vars_)
        _check_numeric(dt)
        if isinstance(node.op, ast.Invert) and dt != np.bool_:
            raise Unsupported("~ on a non-boolean")
        return Op("neg" if isinstance(node.op, ast.USub) else "not", [a], dt, dt)
    if isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in _CMP:
        left, right = node.left, node.comparators[0]
        a, b = build(left, sample, frame, vars_), build(right, sample, frame, vars_)
        op = _CMP[type(node.ops[0])]
        for x, y in ((a, b), (b, a)):
            if isinstance(x, Col) and x.codes is not None:
                if not (isinstance(y, Const) and isinstance(y.value, str)) or op not in ("==", "!="):
                    raise Unsupported("a categorical compared otherwise than ==/!= with a string")
                if y.value not in x.codes:
                    x.codes.append(y.value)
                return Op("code" + op, [x, Const(x.codes.index(y.value))], np.bool_, None)
        sl, sr = sample(left), sample(right)
        loop = np.result_type(_operand(sl), _operand(sr))
        _check_numeric(loop)
        return Op(op, [a, b], np.bool_, loop)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        f = node.func
        if isinstance(f.value, ast.Name) and f.value.id == "np" and f.attr in ("minimum", "maximum", "where"):
            if node.keywords:
                raise Unsupported("keywords")
            args = [build(x, sample, frame, vars_) for x in node.args]
            if f.attr == "where":
                if len(args) != 3 or not (args[0].dtype == np.bool_ or isinstance(args[0], Const)):
                    raise Unsupported("np.where")
                _check_numeric(dt)
                return Op("where", args, dt, dt)
            if len(args) != 2:
                raise Unsupported("np.minimum/maximum arity")
            _check_numeric(dt)
            return Op("min" if f.attr == "minimum" else "max", args, dt, dt)
        if f.attr == "astype" and len(node.args) == 1 and not node.keywords:
            a = build(f.value, sample, frame, vars_)
            _check_numeric(dt)
            src = np.dtype(a.dtype)
            if isinstance(a, Col) and a.codes is not None:
                raise Unsupported("astype of a categorical")
            if src.kind == "f" and np.dtype(dt).kind != "f":
                raise Unsupported("astype from a float to a non-float")  # NaN and range: C casts differ
            return Op("astype", [a], dt, dt)
        if f.attr == "isin" and len(node.args) == 1 and not node.keywords:
            col = build(f.value, sample, frame, vars_)
            if not (isinstance(col, Col) and col.codes is not None):
                raise Unsupported("isin on a non-categorical")
            values = sample(node.args[0])
            if not isinstance(values, (list, tuple)):
                raise Unsupported("isin of a non-list")
            if any(not isinstance(v, (str, bool, int, float, np.integer, np.floating)) for v in values):
                raise Unsupported("isin of values that are not scalars")
            kept = [v for v in values if not (isinstance(v, (float, np.floating)) and np.isnan(v))]
            for v in kept:  # (a value no category equals -- an int against string categories -- matches nothing)
                if v not in col.codes:
                    col.codes.append(v)
            nan_in = bool(pd.Series(pd.Categorical([np.nan], categories=["_"])).isin(values).iloc[0])
            return IsIn(col, kept, nan_in)
    raise Unsupported(type(node).__name__)


def _operand(v):
    """A value as ``np.result_type`` sees it in the long table: an array's dtype, a scalar as itself (value-based)."""
    if isinstance(v, pd.Series):
        return v.dtype
    if isinstance(v, np.ndarray) and v.ndim > 0:
        return v.dtype
    return v


def _check_numeric(dt):
    dt = np.dtype(dt)
    if dt.kind not in "biuf":
        raise Unsupported(f"dtype {dt}")


def _reads(node, names=()):
    for n in ast.walk(node):
        if isinstance(n, ast.Name) and (n.id == "df" or n.id in SKIM_NAMES or n.id in names):
            return True
    return False


def constant_row(tree, value, env):
    """The float64 the plain evaluation writes into every cell of a row whose expression is a constant (``1``, a
    coefficient times a number): ``expression_values`` assigns the expression's value into a float64 row, so a
    boolean is 0 or 1 and an integer or a float32 widens.  A build is kept by the int, float, bool and str values of
    its names (``compiled_spec``), so a constant row may read only such names, modules (``np``) and builtins: a row
    that reads any other value is left to the plain evaluation, which reads it at every call; so is a value that
    is not a finite number."""
    for n in ast.walk(tree):
        if isinstance(n, ast.Name):
            if n.id in env:
                v = env[n.id]
                if not isinstance(v, (int, float, bool, str, types.ModuleType)):
                    raise Unsupported(f"a constant row that reads {n.id}")
            elif not hasattr(builtins, n.id):
                raise Unsupported(f"a constant row that reads {n.id}")
    cell = np.empty(1)
    try:
        with np.errstate(all="ignore"):
            cell[0] = value
    except (TypeError, ValueError):
        raise Unsupported("a constant row that is not a number") from None
    if not np.isfinite(cell[0]):
        raise Unsupported("a constant row that is not finite")
    return float(cell[0])


def _const_key(node):
    s = node.slice
    if isinstance(s, ast.Index):  # Python < 3.9
        s = s.value
    return s.value if isinstance(s, ast.Constant) else None


def _col(name, frame):
    if name not in frame.columns:
        raise Unsupported(f"column {name}")
    s = frame[name]
    if isinstance(s.dtype, pd.CategoricalDtype):
        if any(not isinstance(v, str) for v in s.cat.categories.tolist()):
            raise Unsupported(f"categorical {name} with categories that are not strings")
        return Col(name, np.int64, codes=_CANON.setdefault(name, []))
    if s.dtype.kind not in "biuf":
        raise Unsupported(f"column {name} of dtype {s.dtype}")
    return Col(name, s.dtype)


def pandas_row_tree(expr, frame):
    """A pandas row (no '@') as the '@' row it is when it reads only columns, comparisons and & | ~: column names
    become df.<name>; anything else is not covered."""
    tree = ast.parse(expr.strip(), mode="eval")

    class T(ast.NodeTransformer):
        def visit_Name(self, n):
            if n.id in ("True", "False"):
                return ast.copy_location(ast.Constant(n.id == "True"), n)
            if n.id not in frame.columns:
                raise Unsupported(f"pandas row name {n.id}")
            return ast.copy_location(
                ast.Attribute(value=ast.Name(id="df", ctx=ast.Load()), attr=n.id, ctx=ast.Load()), n
            )

    for n in ast.walk(tree):
        if isinstance(n, (ast.Call, ast.Subscript, ast.Attribute)):
            raise Unsupported("pandas row with a call, subscript or attribute")
    return ast.fix_missing_locations(T().visit(tree)).body


# ---------------------------------------------------------------- code generation


NUMPY_TYPE = {
    "bool": "np.bool_",
    "int8": "np.int8",
    "int16": "np.int16",
    "int32": "np.int32",
    "int64": "np.int64",
    "uint8": "np.uint8",
    "uint16": "np.uint16",
    "uint32": "np.uint32",
    "uint64": "np.uint64",
    "float32": "np.float32",
    "float64": "np.float64",
}


class Generator:
    def __init__(self):
        self.cols, self.skims, self.params, self.tables = {}, {}, [], []
        self.luts = []
        self.lines = []
        self.tmp = 0
        self.var_ref = lambda name: (_ for _ in ()).throw(Unsupported(f"variable {name}"))

    def col(self, c):
        k = (c.name, c.codes is not None)
        if k not in self.cols:
            self.cols[k] = (f"c{len(self.cols)}", c)
        return self.cols[k][0] + "[i]"

    def skim(self, s):
        k = (s.wrapper, s.key)
        if k not in self.skims:
            self.skims[k] = (f"s{len(self.skims)}", s)
        return self.skims[k][0] + "[i]"

    def param(self, v):
        self.params.append(v)
        return f"params[{len(self.params) - 1}]"

    def cast(self, node, dt):
        """Code of ``node``'s value for row i cast to dtype ``dt`` (NumPy's cast to a ufunc's loop dtype)."""
        dt = np.dtype(dt)
        if isinstance(node, Const):
            v = node.value
            if isinstance(v, (str, list, tuple)):
                raise Unsupported("a string or list constant in arithmetic")
            ref = self.param(float(v) if not isinstance(v, (bool, np.bool_)) else (1.0 if v else 0.0))
            if dt == np.bool_:
                return f"({ref} != 0.0)"
            return f"{NUMPY_TYPE[dt.name]}({ref})"
        code = self.expr(node)
        if node.dtype == dt:
            return code
        if dt == np.bool_:
            return f"({code} != 0)"
        return f"{NUMPY_TYPE[dt.name]}({code})"

    def expr(self, n):
        if isinstance(n, Col):
            return self.col(n)
        if isinstance(n, Skim):
            return self.skim(n)
        if isinstance(n, Var):
            return self.var_ref(n.name)
        if isinstance(n, Reindex):
            self.luts.append((n.lut, n.ok))
            j = len(self.luts) - 1
            key = self.cast(n.key, np.int64)
            r = f"r{self.tmp}"
            self.tmp += 1
            self.lines.append(f"        {r} = {key}")
            self.lines.append(f"        if {r} < 0 or {r} >= lut{j}.shape[0] or not ok{j}[{r}]:")
            self.lines.append("            err[0] += 1")
            self.lines.append(f"            {r} = 0")
            return f"lut{j}[{r}]"
        if isinstance(n, IsIn):
            table = np.array([v in n.values for v in n.col.codes], dtype=np.bool_)  # the canonical values so far
            self.tables.append(table)
            t = f"t{len(self.tables) - 1}"
            c = self.col(n.col)
            T = len(table)
            return f"({t}[{c}] if 0 <= {c} < {T} else ({n.nan_in} if {c} == -1 else False))"
        if isinstance(n, Op):
            return self.op(n)
        raise Unsupported("expr")

    def let(self, code, dt):
        name = f"v{self.tmp}"
        self.tmp += 1
        self.lines.append(f"        {name} = {code}")
        return name

    def op(self, n):
        op, a = n.op, n.args
        if op.startswith("code"):
            return f"({self.expr(a[0])} {op[4:]} {int(a[1].value)})"
        if op in ("==", "!=", "<", "<=", ">", ">="):
            x, y = self.cast(a[0], n.loop), self.cast(a[1], n.loop)
            return f"({x} {op} {y})"
        dt = n.loop
        if op == "neg":
            return f"(-{self.cast(a[0], dt)})"
        if op == "not":
            return f"(not {self.cast(a[0], np.bool_)})"
        if op in ("+", "-", "*", "/"):
            x, y = self.cast(a[0], dt), self.cast(a[1], dt)
            if dt == np.bool_:
                if op == "*":
                    return f"({x} and {y})"
                if op == "+":
                    return f"({x} or {y})"
                raise Unsupported("boolean - or /")
            if dt.kind in "iu" and op == "/":
                raise Unsupported("integer true division dtype")
            return f"{NUMPY_TYPE[dt.name]}({x} {op} {y})"
        if op in ("&", "|"):
            if dt != np.bool_ and dt.kind not in "iu":
                raise Unsupported("& | on floats")
            kinds = [bit_kind(x) for x in a]
            if any(k is not None and k.kind not in "biu" for k in kinds):
                note_mixed(op, a, "fallback")
                raise Unsupported("& | with a float operand")  # pandas: NaN as False, then the op; NumPy: no loop
            if dt == np.bool_ and any(k != np.bool_ for k in kinds):
                # a boolean with an integer: pandas and NumPy take & | on the integers (a boolean as 0/1) and pandas
                # makes the result a boolean after -- True & 10 is False (10's low bit), not True and 10 != 0 (met in
                # ARC's non-mandatory tour scheduling row "(df.tour_type == 'social') & (df.start<12) *
                # (...)").  For |, x | y != 0 is x != 0 or y != 0: the code below is right for it.
                if op == "&":
                    if any(k is None for k in kinds):
                        note_mixed(op, a, "fallback")
                        raise Unsupported("& of a boolean with an integer constant")
                    note_mixed(op, a, "bitwise")
                    it = np.result_type(*kinds)
                    x, y = self.cast(a[0], it), self.cast(a[1], it)
                    return f"(({x} & {y}) != 0)"
                note_mixed(op, a, "as before")
            x, y = self.cast(a[0], dt), self.cast(a[1], dt)
            return f"({x} {op} {y})"
        if op in ("min", "max"):
            x = self.let(self.cast(a[0], dt), dt)
            y = self.let(self.cast(a[1], dt), dt)
            if dt.kind == "f":
                cmp = "<=" if op == "min" else ">="
                return f"({x} if ({x} {cmp} {y} or {x} != {x}) else {y})"
            cmp = "<" if op == "min" else ">"
            return f"({x} if {x} {cmp} {y} else {y})"
        if op == "astype":
            return self.cast(a[0], dt)
        if op == "where":
            c = self.cast(a[0], np.bool_)
            x, y = self.cast(a[1], dt), self.cast(a[2], dt)
            return f"({x} if {c} else {y})"
        raise Unsupported(op)


class Compiled:
    """One segment's spec as a loop: ``value_rows`` (spec rows computed in the loop), ``fallback_rows`` (rows the
    long table evaluates, read by the loop), the kernel and its inputs' names."""

    def __init__(self, spec, frame_sample, env_sample):
        begin_build()
        exprs = [
            str(e) for e in (spec.index.get_level_values(0) if isinstance(spec.index, pd.MultiIndex) else spec.index)
        ]
        coefs = np.asarray(spec.to_numpy(), dtype=np.float64)
        A = coefs.shape[1]
        self.exprs = exprs
        gen = Generator()
        self.covered, self.fallback = [], []
        body = []
        for k, e in enumerate(exprs):
            sample = Sampler(env_sample)  # per row: its tree alive while it is built
            try:
                tree = (
                    ast.parse(e[1:].strip(), mode="eval").body
                    if e.startswith("@")
                    else pandas_row_tree(e, frame_sample)
                )
                node = build(tree, sample, frame_sample)
                if isinstance(node, Const):  # the same number in every row: a parameter of the kernel
                    body.append((k, [], gen.param(constant_row(tree, node.value, env_sample))))
                    self.covered.append(k)
                    continue
                mark = len(gen.lines)
                code = gen.cast(node, node.dtype)
                pre = gen.lines[mark:]
                del gen.lines[mark:]
                body.append((k, pre, f"np.float64({code})" if node.dtype != np.bool_ else f"(1.0 if {code} else 0.0)"))
                self.covered.append(k)
            except Unsupported as why:
                body.append((k, [], f"fb[{len(self.fallback)}, i]"))
                self.fallback.append((k, str(why)))
        self.cols = [gen.cols[k] for k in gen.cols]  # [(arg, Col)]
        self.skims = [gen.skims[k] for k in gen.skims]  # [(arg, Skim)]
        self.params = np.asarray(gen.params, dtype=np.float64)
        self.tables = [np.asarray(t, dtype=np.bool_) for t in gen.tables]
        args = [a for a, _ in self.cols] + [a for a, _ in self.skims] + [f"t{j}" for j in range(len(self.tables))]
        # the utilities in locals u0..u(A-1) while a row is summed, each row's nonzero coefficients written out (the
        # pattern is in the source: a segment with another pattern has its own kernel); a value that is not finite
        # adds into every alternative (``expressions.utilities``).  The rows go into kernels of CHUNK rows each (one
        # function of every row would take minutes to compile): a kernel reads U, adds its rows in order, writes U back
        # (float64 in memory between kernels: the same sums)
        CHUNK = 24
        src = ["import numpy as np", "import numba as nb", ""]
        names = []
        for c0 in range(0, len(body), CHUNK):
            part = body[c0 : c0 + CHUNK]
            text = "\n".join("\n".join(pre) + "\n" + code for _k, pre, code in part)
            used = [a for a in args if re.search(rf"\b{a}\b", text)]
            fname = f"kernel_{c0 // CHUNK}"
            names.append((fname, used))
            src += [
                "@nb.njit(cache=True, error_model='numpy', boundscheck=False)",
                f"def {fname}(n, {', '.join(used + ['fb', 'params', 'C', 'U'])}):",
                "    for i in range(n):",
            ]
            src.extend(f"        u{a} = U[i, {a}]" for a in range(A))
            for k, pre, code in part:
                src.extend(pre)
                src.append(f"        x = {code}")
                nz = np.flatnonzero(coefs[k]).tolist()
                src.append("        if np.isfinite(x):")
                src.extend(f"            u{a} += x * C[{k}, {a}]" for a in nz)
                if not nz:
                    src.append("            pass")
                src.append("        else:")
                src.extend(f"            u{a} += x * C[{k}, {a}]" for a in range(A))
            src.extend(f"        U[i, {a}] = u{a}" for a in range(A))
            src.append("")
        self.source = "\n".join(src) + "\n"
        self.pattern = coefs != 0
        self.kernels = names
        self.args = args
        self.kernel_fns = [(kernel(self.source, f), used) for f, used in self.kernels]

    def skim_keys(self):
        return [(sk.wrapper, sk.key) for _a, sk in self.skims]

    def reads_df_in_fallback(self):
        return any(
            _reads(ast.parse(self.exprs[k][1:] if self.exprs[k].startswith("@") else self.exprs[k], mode="eval"))
            or not self.exprs[k].startswith("@")
            for k, _w in self.fallback
        )

    def utilities(self, rows, env, C, gathered=None, extra=None):
        """The utilities (n, A) of the choosers ``rows`` (the long table's frame after the preprocessor, the skim
        wrappers pointed at it; or before it, with the preprocessor's columns in ``extra``):
        ``expressions.utilities(expression_values(...))``'s numbers."""
        n = len(rows)
        cols = []
        for _arg, c in self.cols:
            if extra is not None and c.name in extra:
                cols.append(np.ascontiguousarray(np.asarray(extra[c.name]).astype(c.dtype, copy=False)))
                continue
            s = rows[c.name]
            cols.append(
                codes_of(s, c.codes) if c.codes is not None else np.ascontiguousarray(s.to_numpy(dtype=c.dtype))
            )
        gathered = {} if gathered is None else gathered
        skims = [_gather(env, s, gathered) for _a, s in self.skims]
        fb = np.zeros((max(1, len(self.fallback)), n))
        if self.fallback:
            env2 = dict(env)
            env2["df"] = rows
            sub = [self.exprs[k] for k, _ in self.fallback]
            fake = pd.DataFrame(index=pd.Index(sub))
            fb[:] = _expr.expression_values(fake, rows, env2)
        C = np.ascontiguousarray(np.asarray(C, dtype=np.float64))
        if not np.array_equal(C != 0, self.pattern):
            raise ValueError("compiled rows: coefficients with another pattern of zeros than the kernel's")
        U = np.zeros((n, C.shape[1]))
        values = dict(zip(self.args, cols + skims + self.tables))
        in_order([(fn, (n, *[values[a] for a in used], fb, self.params, C, U)) for fn, used in self.kernel_fns])
        return U


def load(source):
    """The module of a generated source, made once per process.  The source is executed from memory -- nothing is
    imported from a file --; a file with the same text is kept under ``CACHE``, named by the text's hash, and given as
    the code's file: numba keeps the kernels' machine code beside it (``__pycache__``), so that the next process, and
    every worker, loads it instead of compiling again."""
    h = hashlib.sha256(source.encode()).hexdigest()[:16]
    name = f"atgraph_compiled_rows_{h}"
    mod = sys.modules.get(name)
    if mod is None:
        CACHE.mkdir(parents=True, exist_ok=True)
        path = CACHE / f"rows_{h}.py"
        if not path.exists():
            with _exclusive(path.with_suffix(".lock")):
                if not path.exists():  # written once: numba's kept code goes by the file's time stamp
                    tmp = path.with_suffix(f".{os.getpid()}.tmp")
                    tmp.write_text(source)
                    tmp.replace(path)
        mod = types.ModuleType(name)
        mod.__file__ = str(path)
        sys.modules[name] = mod
        try:
            exec(compile(source, str(path), "exec"), mod.__dict__)
        except BaseException:
            sys.modules.pop(name, None)  # a source that fails is tried again, not left half-loaded
            raise
    return mod


@contextlib.contextmanager
def _exclusive(path, wait=True):
    """Hold the file ``path`` exclusively while the block runs (an advisory lock: POSIX ``flock``, released by the
    system if the process ends).  The block is given whether it may go ahead: yes when it holds the lock, and yes
    where no such lock is to be had; no when another process holds the lock and ``wait`` is off."""
    handle, go = None, True
    if fcntl is not None:
        try:
            handle = open(path, "a")
            fcntl.flock(handle, fcntl.LOCK_EX if wait else fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            go = False
            handle.close()
            handle = None
        except OSError:
            if handle is not None:
                handle.close()
            handle = None
    try:
        yield go
    finally:
        if handle is not None:
            try:
                fcntl.flock(handle, fcntl.LOCK_UN)
            finally:
                handle.close()


def _types(args):
    """The types of a call's arguments as numba tells them apart: an array by its dtype, its dimensions, its layout,
    and whether it can be written and is aligned; anything else by its Python type."""
    key = []
    for a in args:
        if isinstance(a, np.ndarray):
            f = a.flags
            key.append((a.dtype, a.ndim, f.c_contiguous, f.f_contiguous, f.writeable, f.aligned))
        else:
            key.append(type(a))
    return tuple(key)


FIRST_CALLS = []  # (source, function, seconds waiting for the lock, seconds compiling or loading), of this process


class Once:
    """A compiled function whose first call with given argument types is made holding the function's lock.

    numba compiles on that call, or loads the machine code another process kept beside the source file; the lock
    makes the processes that arrive together do the first in one of them and the second in the others.  Later calls
    go straight to the function.  ``ahead`` does the compiling (or loading) without the call, and only if no other
    process is at it: ``in_order`` uses it to let processes compile different functions at the same time."""

    __slots__ = ("function", "lock", "seen")

    def __init__(self, function, lock):
        self.function = function
        self.lock = lock
        self.seen = set()

    def __call__(self, *args):
        key = _types(args)
        if key in self.seen:
            return self.function(*args)
        return self.first(args, key)

    def first(self, args, key):
        t0 = time.perf_counter()
        with _exclusive(self.lock):
            t1 = time.perf_counter()
            out = self.function(*args)
        self._done(key, t0, t1)
        return out

    def ahead(self, args, key):
        from numba import typeof

        t0 = time.perf_counter()
        with _exclusive(self.lock, wait=False) as go:
            if go:
                self.function.compile(tuple([typeof(a) for a in args]))
                self._done(key, t0, t0)

    def _done(self, key, t0, t1):
        self.seen.add(key)
        source, name = self.lock.name.split(".")[:2]
        FIRST_CALLS.append((source, name, round(t1 - t0, 3), round(time.perf_counter() - t1, 3)))


_KERNELS = {}


def kernel(source, name):
    """The compiled function ``name`` of a generated source (``load``), behind ``Once``: one per process."""
    mod = load(source)
    key = (mod.__name__, name)
    found = _KERNELS.get(key)
    if found is None:
        found = _KERNELS[key] = Once(getattr(mod, name), Path(mod.__file__).with_suffix(f".{name}.lock"))
    return found


def in_order(calls):
    """Call kernels one after the other: ``calls`` is [(kernel, its arguments)].

    Before a kernel's first call, this process compiles those of ``calls`` that it has not called yet and that no
    other process is compiling now; then each is called in turn, a first call waiting where another process is
    still compiling that kernel."""
    keys = [_types(args) for _fn, args in calls]
    new = [j for j, (fn, _args) in enumerate(calls) if keys[j] not in fn.seen]
    for j in new:
        calls[j][0].ahead(calls[j][1], keys[j])
    for (fn, args), key in zip(calls, keys):
        if key in fn.seen:
            fn.function(*args)
        else:
            fn.first(args, key)


# ---------------------------------------------------------------- the nested logit


_NL = {}


def nested_logit(U, alternatives, nest_spec):
    """``logit.nested_logit`` as one loop over the rows, generated from the nest tree: per row the same scalar
    operations in the same order (the leaves' utilities divided by their path products, each nest's sum of its
    children in order, its coefficient times the log, the exponentials; the shares with values at or below
    EXP_UTIL_MIN as zero, NaN as PROB_MIN, clipped; the leaves' products along their paths; the root's log).  NumPy's
    float64 exp and log on this processor and numba's are the C library's: the probabilities bit for bit."""
    from .. import logit as _l

    post = list(_l.each_nest(nest_spec, post_order=True))
    pre = list(_l.each_nest(nest_spec))
    col = {a: j for j, a in enumerate(alternatives)}
    if sorted(n.name for n in post if n.is_leaf) != sorted(alternatives):
        raise ValueError("nest leaves differ from the spec's alternatives")
    e = {n.name: f"e{k}" for k, n in enumerate(post)}
    params, lines = [], []
    for nd in post:
        if nd.is_leaf:
            params.append(float(nd.product_of_coefficients))
            lines.append(f"        {e[nd.name]} = np.exp(U[i, {col[nd.name]}] / params[{len(params) - 1}])")
        else:
            lines.append(f"        s = {e[nd.alternatives[0]]}")
            lines.extend(f"        s = s + {e[a]}" for a in nd.alternatives[1:])
            params.append(float(nd.coefficient))
            lines.append(f"        {e[nd.name]} = np.exp(params[{len(params) - 1}] * np.log(s))")
    sh = {}
    for nd in pre:
        if nd.is_leaf:
            continue
        ks = []
        for a in nd.alternatives:
            k = f"k{len(sh)}_{len(ks)}"
            lines.append(f"        {k} = 0.0 if {e[a]} <= {_l.EXP_UTIL_MIN!r} else {e[a]}")
            ks.append(k)
        lines.append(f"        s = {ks[0]}")
        lines.extend(f"        s = s + {k}" for k in ks[1:])
        for a, k in zip(nd.alternatives, ks):
            name = f"sh{len(sh)}"
            sh[a] = name
            lines.append(f"        p = {k} / s")
            lines.append("        if p != p:")
            lines.append(f"            p = {_l.PROB_MIN!r}")
            lines.append(f"        {name} = min(max(p, {_l.PROB_MIN!r}), {_l.PROB_MAX!r})")
    for nd in post:
        if not nd.is_leaf:
            continue
        path = nd.ancestors[1:]
        lines.append(f"        p = {sh[path[0]]}")
        lines.extend(f"        p = p * {sh[a]}" for a in path[1:])
        lines.append(f"        P[i, {col[nd.name]}] = p")
    root = post[-1]
    lines.append(f"        L[i] = np.log({e[root.name]})")
    src = (
        "\n".join(
            [
                "import numpy as np",
                "import numba as nb",
                "",
                "@nb.njit(cache=True, error_model='numpy', boundscheck=False)",
                "def nl(U, params, P, L):",
                "    for i in range(U.shape[0]):",
            ]
            + lines
        )
        + "\n"
    )
    fn = _NL.get(src)
    if fn is None:
        fn = _NL[src] = kernel(src, "nl")
    U = np.ascontiguousarray(np.asarray(U, dtype=np.float64))
    P = np.empty_like(U)
    L = np.empty(U.shape[0])
    with np.errstate(all="ignore"):
        fn(U, np.asarray(params, dtype=np.float64), P, L)
    return P, L


# ---------------------------------------------------------------- the preprocessor


class CompiledPre:
    """One preprocessor spec (``assign_variables``) as one loop: each target in order, as a local of the loop (an
    earlier target read by a later one is that local, as assign_variables keeps the earlier value in scope), the
    non-temporary targets written into arrays of their dtypes; targets the compiler does not cover are evaluated by
    pandas first (only when no covered target comes before them in what they read).  ``compute`` returns the frame
    ``compute_columns`` returns: the same columns in the same order with the same dtypes and bits.  Built on a sample
    and checked there against ``assign_variables`` itself, bit for bit."""

    def __init__(self, spec, sample_rows, env_sample):
        begin_build()
        from ..expressions import _is_temp, _is_temp_scalar, _is_throwaway

        targets = [str(t) for t in spec["target"]]
        exprs = [str(e) for e in spec["expression"]]
        self.targets, self.exprs = targets, exprs
        gen = Generator()
        env = dict(env_sample)
        dtypes = {}  # target -> dtype of its values per chooser (compiled or by pandas)
        local = {}  # compiled target -> its local name
        pandas_first = []  # (k, target) evaluated by pandas before the loop
        body = []
        compiled_names = set()
        self.scalars = {}

        latest_pa = {}  # target -> the row of its latest pandas-first assignment so far

        def ref(name):
            if name in local:
                return local[name]
            if name in latest_pa:
                return f"pa{latest_pa[name]}[i]"
            raise Unsupported(f"variable {name}")

        gen.var_ref = ref
        for k, (t, e) in enumerate(zip(targets, exprs)):
            if _is_temp_scalar(t) or _is_throwaway(t):
                from ..expressions import _ASSIGN_GLOBALS

                x = eval(e, dict(_ASSIGN_GLOBALS), env)
                if not _is_throwaway(t):
                    env[t] = x
                    self.scalars[t] = (k, e)
                continue
            sample = Sampler(env)
            tree = ast.parse(e.strip(), mode="eval").body
            reads = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
            try:
                node = build(tree, sample, sample_rows, {n: dtypes[n] for n in dtypes})
                if isinstance(node, Const):
                    raise Unsupported("a constant target")
                mark = len(gen.lines)
                code = gen.cast(node, node.dtype)
                pre = gen.lines[mark:]
                del gen.lines[mark:]
                name = f"p{k}"
                body.append((k, t, pre, f"{name} = {code}", node.dtype, not _is_temp(t)))
                local[t] = name
                dtypes[t] = node.dtype
                compiled_names.add(t)
            except Unsupported as why:
                if reads & compiled_names:
                    raise Unsupported(f"target {t} ({why}) reads a compiled target") from why
                pandas_first.append((k, t, str(why)))
                local.pop(t, None)
                latest_pa[t] = k
                compiled_names.discard(t)
            with np.errstate(all="ignore"):
                val = eval(compile(ast.Expression(body=tree), "<a preprocessor row>", "eval"), {}, env)
            if np.isscalar(val) or (isinstance(val, np.ndarray) and val.ndim == 0):
                val = pd.Series(val, index=sample_rows.index)
            env[t] = val
            if t not in compiled_names:
                dtypes[t] = dtype_of(val)
        self.pandas_first = pandas_first
        self.body = body
        outs = [(k, t, dt) for k, t, _pre, _code, dt, keep in body if keep]
        self.outs = outs
        args = [a for a, _ in gen.cols.values()] + [a for a, _ in gen.skims.values()]
        args += [f"t{j}" for j in range(len(gen.tables))]
        args += [x for j in range(len(gen.luts)) for x in (f"lut{j}", f"ok{j}")]
        text = "\n".join("\n".join(pre) + "\n" + code for _k, _t, pre, code, _dt, _keep in body)
        self.pa_used = [k for k, _t, _w in pandas_first if re.search(rf"\bpa{k}\b", text)]  # the ones a row reads
        args += [f"pa{k}" for k in self.pa_used]
        args += [f"out{j}" for j in range(len(outs))]
        src = [
            "import numpy as np",
            "import numba as nb",
            "",
            "@nb.njit(cache=True, error_model='numpy', boundscheck=False)",
            f"def pre(n, {', '.join(args + ['params', 'err'])}):",
            "    for i in range(n):",
        ]
        oj = {k: j for j, (k, _t, _dt) in enumerate(outs)}
        for k, _t, pre, code, _dt, keep in body:
            src.extend(pre)
            src.append("        " + code)
            if keep:
                src.append(f"        out{oj[k]}[i] = p{k}")
        self.source = "\n".join(src) + "\n"
        self.cols = list(gen.cols.values())
        self.skims = list(gen.skims.values())
        self.tables = [np.asarray(x, dtype=np.bool_) for x in gen.tables]
        self.luts = gen.luts
        self.params = np.asarray(gen.params, dtype=np.float64)
        self.args = args
        self.fn = kernel(self.source, "pre")
        # the check on the sample: the frame compute_columns gives, bit for bit
        ref_frame = _expr.assign_variables(spec, sample_rows, dict(env_sample))
        mine = self.compute(sample_rows, dict(env_sample), {})
        if list(ref_frame.columns) != list(mine.columns) or not all(
            ref_frame[c].dtype == mine[c].dtype and _bits_equal(ref_frame[c].to_numpy(), mine[c].to_numpy())
            for c in ref_frame.columns
        ):
            raise Unsupported("the compiled preprocessor differs from assign_variables on the sample")

    def compute(self, rows, env, gathered, as_dict=False):
        """``assign_variables(spec, rows, env)`` (``env``: the locals, the helper tables, the skim wrappers pointed at
        ``rows``): a frame of the non-temporary targets."""
        from ..expressions import _ASSIGN_GLOBALS

        n = len(rows)
        env = dict(env)
        env["df"] = rows
        for t, (_k, e) in self.scalars.items():
            env[t] = eval(e, dict(_ASSIGN_GLOBALS), env)
        pa = {}
        for k, t, _why in self.pandas_first:
            with np.errstate(all="ignore"):
                val = eval(self.exprs[k], {}, env)
            if np.isscalar(val) or (isinstance(val, np.ndarray) and val.ndim == 0):
                val = pd.Series(val, index=rows.index)
            env[t] = val
            pa[k] = val
        cols = [_col_array(rows, c) for _a, c in self.cols]
        skims = [_gather(env, s, gathered) for _a, s in self.skims]
        luts = [x for pair in self.luts for x in pair]
        pas = [np.ascontiguousarray(np.asarray(pa[k])) for k in self.pa_used]
        outs = [np.empty(n, dtype=dt) for _k, _t, dt in self.outs]
        err = np.zeros(1, dtype=np.int64)
        self.fn(n, *cols, *skims, *self.tables, *luts, *pas, *outs, self.params, err)
        if err[0]:
            raise ValueError(f"compiled rows: {int(err[0])} keys not in a reindexed table")
        final = {}  # each target's value from its last assignment, the targets in the order they first appear
        out_of = {k: o for (k, _t, _dt), o in zip(self.outs, outs)}
        kinds = {k: ("p", t) for k, t, _w in self.pandas_first}
        kinds.update({k: ("c", t) for k, t, _pre, _code, _dt, keep in self.body if keep})
        for k in sorted(kinds):
            kind, t = kinds[k]
            final[t] = out_of[k] if kind == "c" else pa[k]
        values = {}
        for t in self.targets:
            if t.startswith("_") or t == "_" or t in values:
                continue
            if t in final:
                values[t] = final[t]
        if as_dict:
            return values
        out = pd.DataFrame.from_dict(values)
        out.index = rows.index
        return out

    def skim_keys(self):
        return [(sk.wrapper, sk.key) for _a, sk in self.skims]


def _safe(name):
    return re.sub(r"\W", "_", name)


def _bits_equal(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        return False
    if a.dtype.kind == "f":
        return np.array_equal(
            a.view(np.int64 if a.dtype.itemsize == 8 else np.int32),
            b.view(np.int64 if b.dtype.itemsize == 8 else np.int32),
        )
    if a.dtype == object or b.dtype == object:
        return bool(pd.Series(a).equals(pd.Series(b)))
    return np.array_equal(a, b)


def _col_array(rows, c):
    s = rows[c.name]
    if c.codes is not None:
        return codes_of(s, c.codes)
    return np.ascontiguousarray(s.to_numpy(dtype=c.dtype))


def _gather(env, s, gathered):
    """The skim values of ``s`` (wrapper, key) for the wrapper's target rows, kept in ``gathered`` for the segment.
    Through the store with the cells in ascending order (``CompactSkimStore.plan`` / ``into``: the same float32
    values as the wrapper's lookups, read row by row of each matrix; one sort per wrapper and period shared by every
    key), where the wrapper is the engine's; else the wrapper's own lookup."""
    k = (s.wrapper, s.key)
    a = gathered.get(k)
    if a is None:
        w = env[s.wrapper]
        a = _store_gather(w, s.key, gathered)
        if a is None:
            a = np.ascontiguousarray(w[s.key].to_numpy(dtype=np.float32))
        gathered[k] = a
    return a


_GATHER = None


def _gather_many_fn():
    global _GATHER
    if _GATHER is None:
        src = (
            "\n".join(
                [
                    "import numpy as np",
                    "import numba as nb",
                    "",
                    "@nb.njit(cache=True, boundscheck=False)",
                    "def gather_one(mat, out, keys, rows):",
                    "    for j in range(keys.shape[0]):",
                    "        out[rows[j]] = mat[keys[j]]",
                ]
            )
            + "\n"
        )
        _GATHER = kernel(src, "gather_one")
    return _GATHER


def prefetch(env, skims, gathered):
    """Every key of ``skims`` [(wrapper name, key)] gathered at once per wrapper and period (``_store_gather``'s
    values: the dense matrices read together in each period's ascending cell order and written where their rows
    are; the sparse ones through the period's matrices by cell, one search per cell for all of them
    (``CompactSkimStore.into_by_cell``; with the batches off, each by itself as ``_store_gather`` reads it); the
    other kinds as there)."""
    from .. import skims as _sk

    by_w = {}
    for wname, key in skims:
        if (wname, key) not in gathered:
            by_w.setdefault(wname, []).append(key)
    by_cell = speed.on("batch")
    for wname, keys in by_w.items():
        w = env[wname]
        if type(w) is not _sk.Skim3dWrapper or w.df is None or type(w.skim_dict)._out is not _sk.SkimDict._out:
            continue
        store = w.skim_dict.store
        n = len(w._o)
        block = np.zeros((len(keys), n), dtype=np.float32)  # a row per key
        outs = {key: block[j] for j, key in enumerate(keys)}
        for key in keys:
            w.skim_dict.usage.add(key)
            _sk._touch(key)
        for label, idx in w._groups:
            pk = ("plan", id(w), label)
            plan = gathered.get(pk)
            if plan is None:
                plan = gathered[pk] = store.plan(w._o[idx], w._d[idx])
            dense, sparse = [], []
            for j, key in enumerate(keys):
                name = f"{key}__{label}"
                if not store.has(name):
                    raise KeyError(f"3d skim {name!r} not in the skims")
                kind = store.kind[name]
                if kind == "dense":
                    dense.append(key)
                elif kind == "sparse" and by_cell:
                    sparse.append(j)
                elif kind == "sparse":
                    vals = np.zeros(len(idx), dtype=np.float32)
                    store.into(name, plan[1], plan[0], vals)
                    outs[key][idx] = vals
            if dense or sparse:
                # the rows' positions computed once for the period
                rp = gathered.get(("rows", id(w), label))
                if rp is None:
                    rp = gathered[("rows", id(w), label)] = (
                        np.asarray(idx, dtype=np.int64)[plan[0]],
                        plan[1].astype(np.int64),
                    )
            if sparse:
                store.into_by_cell(label, tuple(keys[j] for j in sparse), plan[1], rp[0], sparse, block)
            if dense:
                # one key at a time (its matrix read in ascending cell order, its one output written at the rows)
                fn = _gather_many_fn()
                for key in dense:
                    fn(store._arrays(f"{key}__{label}").reshape(-1), outs[key], rp[1], rp[0])
        for key in keys:
            gathered[(wname, key)] = outs[key]


def _store_gather(w, key, gathered):
    from .. import skims as _sk

    if type(w) not in (_sk.Skim3dWrapper, _sk.SkimWrapper) or w.df is None:
        return None
    sd = w.skim_dict
    if type(sd)._out is not _sk.SkimDict._out:
        return None  # a skim dict that widens its values: its own lookups
    store = sd.store
    sd.usage.add(key)
    _sk._touch(key)
    if isinstance(w, _sk.Skim3dWrapper):
        out = np.empty(len(w._o), dtype=np.float32)
        for label, idx in w._groups:
            name = f"{key}__{label}"
            if not store.has(name):
                raise KeyError(f"3d skim {name!r} not in the skims")
            pk = ("plan", id(w), label)
            plan = gathered.get(pk)
            if plan is None:
                plan = gathered[pk] = store.plan(w._o[idx], w._d[idx])
            vals = np.zeros(len(idx), dtype=np.float32)
            store.into(name, plan[1], plan[0], vals)
            out[idx] = vals
        return out
    if not store.has(key):
        raise KeyError(f"skim {key!r} not in the skims")
    pk = ("plan", id(w), None)
    plan = gathered.get(pk)
    if plan is None:
        plan = gathered[pk] = store.plan(w._o, w._d)
    out = np.zeros(len(w._o), dtype=np.float32)
    store.into(key, plan[1], plan[0], out)
    return out


# ---------------------------------------------------------------- the compiled specs, kept


_COMPILED = {}


def dtype_key(frame, columns=None):
    """The columns' dtypes for a cache key (a categorical as such: its kernels read any categories, ``codes_of``)."""
    dts = frame.dtypes if columns is None else frame.dtypes[list(columns)]
    return tuple(
        (c, "category" if isinstance(d, pd.CategoricalDtype) else (getattr(d, "str", None) or str(d)))
        for c, d in zip(dts.index, dts.values)
    )


def _wrapper_sig(wrappers):
    return tuple(
        sorted(
            (
                k,
                type(v).__name__,
                getattr(v, "orig_key", None),
                getattr(v, "dest_key", None),
                getattr(v, "dim3_key", None),
            )
            for k, v in wrappers.items()
        )
    )


def compiled_spec(model, segment, spec, rows, env, skims, skim_dict, factory):
    """The segment's ``Compiled`` (by the spec's expressions and the coefficients' values: the dtypes of a row can
    turn on a scalar's value), built on a sample of ``rows`` with skim wrappers of its own (``factory()``)."""
    key = (
        id(model),
        str(segment),
        tuple(sorted((k, repr(v)) for k, v in env.items() if isinstance(v, (int, float, bool, str)))),
        dtype_key(rows),
        _wrapper_sig({k: env[k] for k in SKIM_NAMES if k in env}),
    )
    hit = _COMPILED.get(key)
    if hit is None:
        sample = rows.iloc[:SAMPLE].copy()
        wrappers = factory()
        _expr.set_targets(sample, wrappers)
        env_s = dict(env)
        env_s.update(wrappers)
        env_s["df"] = sample
        hit = _COMPILED[key] = Compiled(spec, sample, env_s)
    return hit


def compiled_spec_after(model, segment, spec, rows, env, pre_spec, pre_locals, helpers, skim_dict, factory):
    """The segment's ``Compiled`` built on a sample of ``rows`` (before the preprocessor) that the long table's
    preprocessor (compute_columns, assign_in_place) annotates: the dtypes the rows read are the long table's."""
    key = (
        "after_pre",
        id(model),
        id(pre_spec),
        str(segment),
        tuple(sorted((k, repr(v)) for k, v in env.items() if isinstance(v, (int, float, bool, str)))),
        dtype_key(rows),
        _wrapper_sig({k: env[k] for k in SKIM_NAMES if k in env}),
    )
    hit = _COMPILED.get(key)
    if hit is None:
        sample = rows.iloc[:SAMPLE].copy()
        make = factory
        w1 = make()
        _expr.set_targets(sample, w1)
        pl = dict(pre_locals)
        pl.update(w1)
        results = _expr.compute_columns(sample, pre_spec.copy(), helpers, pl)
        _expr.assign_in_place(sample, results)
        w2 = make()
        _expr.set_targets(sample, w2)
        env_s = dict(env)
        env_s.update(w2)
        env_s["df"] = sample
        hit = _COMPILED[key] = Compiled(spec, sample, env_s)
    return hit


_COMPILED_PRE = {}
NOT_COMPILED = []  # (segment, why) of each preprocessor left to the plain code


_SELF_READS = {}


def reads_own_targets(pre_spec):
    """Whether a row of the preprocessor reads one of its targets through ``df`` (then a later run of it on frames that
    carry an earlier run's columns reads those: its columns must be assigned in place, as ActivitySim does)."""
    k = id(pre_spec)
    hit = _SELF_READS.get(k)
    if hit is None or hit[0] is not pre_spec:
        targets = set(map(str, pre_spec["target"]))
        found = False
        for e in map(str, pre_spec["expression"]):
            refs = set(re.findall(r"df\.(\w+)", e)) | set(re.findall(r"df\[['\"](\w+)['\"]\]", e))
            if refs & targets:
                found = True
                break
        hit = _SELF_READS[k] = (pre_spec, found)
    return hit[1]


def compiled_preprocessor(model, segment, pre_spec, rows, pre_locals, helpers, skim_dict, factory):
    """The segment's ``CompiledPre`` of ``pre_spec`` (None where the compiler does not cover it: compute_columns then),
    built on a sample of ``rows`` with its own skim wrappers."""
    key = (
        id(model),
        id(pre_spec),
        str(segment),
        tuple(sorted((k, repr(v)) for k, v in pre_locals.items() if isinstance(v, (int, float, bool, str)))),
        dtype_key(rows),
        _wrapper_sig({k: pre_locals[k] for k in SKIM_NAMES if k in pre_locals}),
    )
    if key not in _COMPILED_PRE:
        sample = rows.iloc[:SAMPLE].copy()
        wrappers = factory()
        _expr.set_targets(sample, wrappers)
        env_s = dict(pre_locals)
        env_s.update(wrappers)
        env_s.update(helpers)
        env_s["df"] = sample
        try:
            _COMPILED_PRE[key] = CompiledPre(pre_spec, sample, env_s)
        except Exception as why:  # Unsupported, or a row Python cannot evaluate on the sample: the plain way
            _COMPILED_PRE[key] = None
            NOT_COMPILED.append((str(segment), f"{type(why).__name__}: {why}"))
    return _COMPILED_PRE[key]
