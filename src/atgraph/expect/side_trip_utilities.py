"""The side trips' utilities of trip departure choice (#29), compiled over the trip x stop-duration grid.

``base.side_utilities`` takes, per direction, each side trip's utility at every stop duration 0..DMAX: the step's
spec (its rows with a nonzero coefficient) on the long table of (trip, stop duration) rows (``grid.utilities``: per
row, its values times its coefficient in the values' dtype, NumPy's way, widened to float64 and added, rows in
order; two accumulators, from the invalid-alternative row's two values).  Here the same rows in one compiled loop
over trips and durations: each row's value from a typed tree (``rows``), its term in the dtype NumPy multiplies in
(``value * coefficient`` on the row's dtype: float32 values stay float32), added to both accumulators.  A boolean
value with a finite coefficient adds the coefficient where it is true (``grid._accumulate``).  A spec the compiler
does not cover in full, or a segment the plain code does not split (``_first_row_alone`` None), goes the plain way.
The utilities are the plain code's bit for bit.
"""

from __future__ import annotations

import ast
import re

import numpy as np
import pandas as pd

from atgraph.engine import interaction as _interaction
from atgraph.engine import speed
from atgraph.engine.compiled import rows as R
from atgraph.engine.steps import trip_departure_choice as _m29

from . import base as B

DMAX = B.DMAX
ALT = _m29.STOP_TIME_DURATION


class _GridGen(R.Generator):
    """Column reads of a chooser x alternative grid: a chooser's column at [t], the alternative's at [d]."""

    def __init__(self, alt_cols):
        super().__init__()
        self.alt_cols = set(alt_cols)

    def col(self, c):
        k = (c.name, c.codes is not None)
        if k not in self.cols:
            self.cols[k] = (f"c{len(self.cols)}", c)
        return self.cols[k][0] + ("[d]" if c.name in self.alt_cols else "[t]")

    def skim(self, s):
        raise R.Unsupported("a skim in #29")


class Compiled29:
    """A one-column interaction spec as loops over choosers t and alternatives d (the alternatives the same for every
    chooser: ``alt_values``), two accumulators per cell."""

    def __init__(self, spec, long_sample, alt_values):
        exprs = [
            str(e) for e in (spec.index.get_level_values(0) if isinstance(spec.index, pd.MultiIndex) else spec.index)
        ]
        coefs = [spec.iloc[k, 0] for k in range(len(exprs))]
        self.alt_values = alt_values
        R.begin_build()
        gen = _GridGen(alt_values.keys())
        env = {"df": long_sample, "np": np, "pd": pd}
        body = []
        for e, c in zip(exprs, coefs):
            if not e.startswith("@") or e.startswith("_"):
                raise R.Unsupported(f"#29 row {e!r}")
            sample = R.Sampler(env)
            node = R.build(ast.parse(e[1:].strip(), mode="eval").body, sample, long_sample)
            if isinstance(node, R.Const):
                raise R.Unsupported("a constant row")
            mark = len(gen.lines)
            code = gen.cast(node, node.dtype)
            pre = gen.lines[mark:]
            del gen.lines[mark:]
            vdt = np.dtype(node.dtype)
            ref = gen.param(float(c))
            if vdt == np.bool_ and np.isfinite(c):
                add = [f"        if {code}:", f"            u0 += {ref}", f"            u1 += {ref}"]
            else:
                tdt = (np.zeros(2, dtype=vdt) * c).dtype  # grid._accumulate: v * coefficient, NumPy's dtype
                if tdt.kind not in "f" or tdt.name not in ("float32", "float64"):
                    raise R.Unsupported(f"a term of dtype {tdt}")
                T = R.NUMPY_TYPE[tdt.name]
                x = f"(1.0 if {code} else 0.0)" if vdt == np.bool_ else f"{T}({code})"
                add = [
                    f"        term = {T}({x} * {T}({ref}))",
                    "        u0 += np.float64(term)",
                    "        u1 += np.float64(term)",
                ]
            body.append((pre, add))
        if gen.luts or gen.skims:
            raise R.Unsupported("#29: a lookup table or a skim")
        self.cols = [gen.cols[k] for k in gen.cols]
        self.params = np.asarray(gen.params, dtype=np.float64)
        self.tables = [np.asarray(t, dtype=np.bool_) for t in gen.tables]
        args = [a for a, _ in self.cols] + [f"t{j}" for j in range(len(self.tables))]
        CHUNK = 24
        src = ["import numpy as np", "import numba as nb", ""]
        self.kernels = []
        for c0 in range(0, len(body), CHUNK):
            part = body[c0 : c0 + CHUNK]
            text = "\n".join("\n".join(pre + add) for pre, add in part)
            used = [a for a in args if re.search(rf"\b{a}\b", text)]
            fname = f"kernel29_{c0 // CHUNK}"
            self.kernels.append((fname, used))
            src += [
                "@nb.njit(cache=True, error_model='numpy', boundscheck=False)",
                f"def {fname}(n, m, {', '.join(used + ['params', 'U0', 'U1'])}):",
                "    for t in range(n):",
                "        for d in range(m):",
                "            i = t * m + d",
                "            u0 = U0[i]",
                "            u1 = U1[i]",
            ]
            for pre, add in part:
                src.extend("    " + ln for ln in pre)
                src.extend("    " + ln for ln in add)
            src += ["            U0[i] = u0", "            U1[i] = u1", ""]
        self.source = "\n".join(src) + "\n"
        self.fns = [(R.kernel(self.source, f), used) for f, used in self.kernels]

    def run(self, seg, starts):
        """(U0, U1): (len(seg), m) utilities from the two start values."""
        n = len(seg)
        m = len(next(iter(self.alt_values.values())))
        values = {}
        for a, c in self.cols:
            if c.name in self.alt_values:
                values[a] = np.ascontiguousarray(np.asarray(self.alt_values[c.name]).astype(c.dtype))
            else:
                s = seg[c.name]
                values[a] = (
                    R.codes_of(s, c.codes) if c.codes is not None else np.ascontiguousarray(s.to_numpy(dtype=c.dtype))
                )
        for j, t in enumerate(self.tables):
            values[f"t{j}"] = t
        U0 = np.full(n * m, float(starts[0]))
        U1 = np.full(n * m, float(starts[1]))
        R.in_order([(fn, (n, m, *[values[a] for a in used], self.params, U0, U1)) for fn, used in self.fns])
        return U0.reshape(n, m), U1.reshape(n, m)


_COMPILED = {}
NOT_COMPILED = []  # (direction, why) of each spec left to the plain code
_SEGMENTS = {}


def _segment(model, direction, seg):
    """(the spec without its first row, the first row's coefficient, the columns the rest reads) of a direction, or
    None where the plain code does not split it (made once per model, direction and chooser columns)."""
    k = (id(model), direction, tuple(seg.columns))
    hit = _SEGMENTS.get(k)
    if hit is None:
        spec = _m29.get_spec_for_segment(model.spec, direction)
        shared = B._first_row_alone(spec)
        if shared is None:
            hit = _SEGMENTS[k] = (None, None, None, model)
        else:
            rest, c = shared
            names = list(_interaction.drop_unused_columns(seg, rest, None).columns)
            hit = _SEGMENTS[k] = (rest, c, names, model)  # the model kept: its id is never reused while cached
    return hit[:3]


def _compiled(model, direction, rest, seg, names):
    key = (
        id(model),
        direction,
        tuple(map(str, rest.index)),
        tuple(float(x) for x in rest.iloc[:, 0]),
        R.dtype_key(seg, names),
    )
    if key not in _COMPILED:
        head = seg[names].iloc[:2]
        m = DMAX + 1
        long_s = head.loc[np.repeat(head.index.to_numpy(), m)].copy()
        alts = pd.DataFrame({ALT: np.tile(np.arange(m), len(head))}, index=long_s.index)
        long_s = alts.join(long_s, rsuffix="_chooser") if len(head) else alts
        try:
            _COMPILED[key] = Compiled29(rest, long_s, {ALT: np.arange(m)})
        except R.Unsupported as why:
            NOT_COMPILED.append((direction, str(why)))
            _COMPILED[key] = None
    return _COMPILED[key]


def side_utilities(model, merged, side_ids):
    """``base.side_utilities`` with each split segment's rows from ``Compiled29``."""
    if not speed.on("batch"):  # the plain code then does not split the spec's first row off
        return B.side_utilities.plain(model, merged, side_ids)
    side_ids = np.asarray(side_ids, dtype=np.int64)
    U0 = np.empty((len(side_ids), DMAX + 1))
    Upen = np.empty((len(side_ids), DMAX + 1))
    pos = pd.Series(np.arange(len(side_ids)), index=side_ids)
    side = merged.loc[np.sort(side_ids)]
    for is_outbound, seg in side.groupby(_m29.OUTBOUND):
        direction = _m29.OUTBOUND if is_outbound else "inbound"
        at = pos[seg.index].to_numpy()
        rest, c, names = _segment(model, direction, seg)
        comp = None if rest is None else _compiled(model, direction, rest, seg, names)
        if comp is None:
            u0, u1 = B.side_utilities.plain(model, merged.loc[seg.index], seg.index.to_numpy())
            U0[at], Upen[at] = u0, u1
            continue
        first0 = float(np.float64(0.0) + np.float64(0) * np.float64(c))
        first1 = float(np.float64(0.0) + np.float64(1) * np.float64(c))
        u0, u1 = comp.run(seg, (first0, first1))
        U0[at], Upen[at] = u0, u1
    return U0, Upen
