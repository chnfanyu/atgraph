"""Two output directories in ActivitySim's format compared, end to end.

* every ``final_*.csv`` table: bytes first; if they differ, row by row and column by column.  Integer, boolean and
  text columns must be equal.  Float columns must be equal or within 1e-9 relative to max(1, |value|).
  ``final_checkpoints.csv`` is compared without its ``timestamp`` column (the time of day of each checkpoint);
* ``data_dict.csv``, ``data_dict.txt`` and ``skim_usage.txt``: byte for byte;
* every matrix of every OMX file (matched by file name): cell for cell, with the float rule.

``outputs`` gives the report.  Its verdict is PASS when every table, file and matrix file is IDENTICAL or WITHIN_1e-9;
``choices_equal`` says that no difference is in anything but a float column, so every choice the two runs made is the
same.  With ``control`` it also plants a difference (one cell of the other side's trips, set in memory to the
reference's value plus one) and requires the comparison to report it: a comparison that cannot fail proves nothing.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

RTOL = 1e-9
SKIPPED_COLUMNS = {"final_checkpoints.csv": ["timestamp"]}
BYTE_FILES = ("data_dict.csv", "data_dict.txt", "skim_usage.txt")
SAME = ("IDENTICAL", "WITHIN_1e-9")


def md5(path):
    digest = hashlib.md5()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def compare_frames(a, b):
    """Two tables with the same rows in the same order: the report of their columns."""
    rep = dict(rows=[len(a), len(b)], columns_equal=list(a.columns) == list(b.columns))
    if not rep["columns_equal"]:
        rep["only_reference"] = [c for c in a.columns if c not in b.columns]
        rep["only_other"] = [c for c in b.columns if c not in a.columns]
    if len(a) != len(b):
        rep["verdict"] = "ROWS_DIFFER"
        return rep
    diff = {}
    rows = np.zeros(len(a), dtype=bool)
    for c in [c for c in a.columns if c in b.columns]:
        x, y = a[c], b[c]
        if x.dtype.kind == "f" or y.dtype.kind == "f":
            if x.dtype.kind not in "fiub" or y.dtype.kind not in "fiub":
                diff[c] = dict(not_equal=len(a), beyond_tolerance=len(a), kinds=[x.dtype.kind, y.dtype.kind])
                rows |= True
                continue
            xv, yv = x.to_numpy(float), y.to_numpy(float)
            exact = (xv == yv) | (np.isnan(xv) & np.isnan(yv))
            if not exact.all():
                with np.errstate(invalid="ignore"):
                    close = exact | (np.abs(xv - yv) <= RTOL * np.maximum(1.0, np.abs(yv)))
                diff[c] = dict(
                    float_column=True,
                    not_equal=int((~exact).sum()),
                    beyond_tolerance=int((~close).sum()),
                    max_abs=float(np.nanmax(np.abs(xv - yv)[~exact])),
                )
                rows |= ~close
        else:
            xs, ys = x.astype(str).to_numpy(), y.astype(str).to_numpy()
            ne = xs != ys
            if ne.any():
                i = int(np.flatnonzero(ne)[0])
                diff[c] = dict(not_equal=int(ne.sum()), beyond_tolerance=int(ne.sum()), first=[i, xs[i], ys[i]])
                rows |= ne
    rep["columns_differing"] = diff
    rep["rows_beyond_tolerance"] = int(rows.sum())
    if rep["columns_equal"] and not diff:
        rep["verdict"] = "IDENTICAL"
    elif rep["columns_equal"] and not rows.any():
        rep["verdict"] = "WITHIN_1e-9"
    else:
        rep["verdict"] = "DIFFER"
    return rep


def _plant(a, b):
    """One cell of ``b`` set to a value the reference ``a`` does not have there: the reference's value plus one, so
    the planted cell differs whatever the two sides held before (a difference that was already there cannot cancel
    it)."""
    column = "destination" if "destination" in b.columns else b.columns[-1]
    row = len(b) // 2
    there = a.loc[row, column] if column in a.columns and row < len(a) else b.loc[row, column]
    if isinstance(there, (int, float, np.integer, np.floating)) and not isinstance(there, bool):
        b.loc[row, column] = there + 1
    else:
        b[column] = b[column].astype(object)
        b.loc[row, column] = f"{there} (planted)"


def compare_tables(A, B, plant=None):
    """Every ``final_*.csv`` of the two directories.  ``plant``: a table of B in which one cell is changed first."""
    A, B = Path(A), Path(B)
    out = {}
    names = sorted({p.name for p in A.glob("final_*.csv")} | {p.name for p in B.glob("final_*.csv")})
    for n in names:
        if not (A / n).exists() or not (B / n).exists():
            out[n] = dict(verdict="MISSING", in_reference=(A / n).exists(), in_other=(B / n).exists())
            continue
        skipped = SKIPPED_COLUMNS.get(n, [])
        if not skipped and plant != n and md5(A / n) == md5(B / n):
            with open(A / n, "rb") as handle:
                out[n] = dict(verdict="IDENTICAL", bytes_identical=True, rows=sum(1 for _ in handle) - 1)
            continue
        a, b = pd.read_csv(A / n, low_memory=False), pd.read_csv(B / n, low_memory=False)
        a, b = a.drop(columns=skipped, errors="ignore"), b.drop(columns=skipped, errors="ignore")
        if plant == n and len(b):
            _plant(a, b)
        out[n] = dict(compare_frames(a, b), bytes_identical=False, columns_not_compared=skipped)
    return out


def compare_files(A, B):
    """The data dictionary and the skim usage, byte for byte."""
    A, B = Path(A), Path(B)
    out = {}
    for n in BYTE_FILES:
        if not (A / n).exists() and not (B / n).exists():
            continue
        if not (A / n).exists() or not (B / n).exists():
            out[n] = dict(verdict="MISSING", in_reference=(A / n).exists(), in_other=(B / n).exists())
            continue
        same = (A / n).read_bytes() == (B / n).read_bytes()
        out[n] = dict(verdict="IDENTICAL" if same else "DIFFER")
        if not same:
            x, y = (A / n).read_text().splitlines(), (B / n).read_text().splitlines()
            out[n]["lines"] = [len(x), len(y)]
            out[n]["only_reference"] = [ln for ln in x if ln not in set(y)][:10]
            out[n]["only_other"] = [ln for ln in y if ln not in set(x)][:10]
    return out


def compare_matrices(A, B):
    """Every OMX file of the two directories, matched by file name, matrix by matrix."""
    import openmatrix as omx

    A, B = Path(A), Path(B)
    out = {}
    fa = {p.name: p for p in sorted(A.glob("*.omx"))}
    fb = {p.name: p for p in sorted(B.glob("*.omx"))}
    for n in sorted(set(fa) | set(fb)):
        if n not in fa or n not in fb:
            out[n] = dict(verdict="MISSING", in_reference=n in fa, in_other=n in fb)
            continue
        with omx.open_file(str(fa[n])) as x, omx.open_file(str(fb[n])) as y:
            ta, tb = sorted(x.list_matrices()), sorted(y.list_matrices())
            rec = dict(
                tables=[len(ta), len(tb)],
                names_equal=ta == tb,
                not_equal=0,
                beyond_tolerance=0,
                max_abs=0.0,
                total_reference=0.0,
                total_other=0.0,
            )
            for t in [t for t in ta if t in tb]:
                u, v = np.asarray(x[t]), np.asarray(y[t])
                rec["total_reference"] += float(u.sum())
                rec["total_other"] += float(v.sum())
                if u.shape != v.shape:
                    rec["beyond_tolerance"] += 1
                    continue
                ne = u != v
                if ne.any():
                    rec["not_equal"] += int(ne.sum())
                    rec["beyond_tolerance"] += int((np.abs(u - v) > RTOL * np.maximum(1.0, np.abs(v))).sum())
                    rec["max_abs"] = max(rec["max_abs"], float(np.abs(u - v).max()))
            if rec["names_equal"] and rec["not_equal"] == 0:
                rec["verdict"] = "IDENTICAL"
            elif rec["names_equal"] and rec["beyond_tolerance"] == 0:
                rec["verdict"] = "WITHIN_1e-9"
            else:
                rec["verdict"] = "DIFFER"
            out[n] = rec
    return out


def outputs(reference, other, control=False):
    """The report of ``other`` against ``reference`` (two output directories)."""
    A, B = Path(reference), Path(other)
    rep = dict(
        tolerance=RTOL,
        tables=compare_tables(A, B),
        files=compare_files(A, B),
        matrices=compare_matrices(A, B),
    )
    verdicts = [v["verdict"] for part in ("tables", "files", "matrices") for v in rep[part].values()]
    ok = bool(rep["tables"]) and all(v in SAME for v in verdicts)
    rep["verdict"] = "PASS" if ok else "FAIL"
    rep["identical"] = bool(verdicts) and all(v == "IDENTICAL" for v in verdicts)
    floats_only = all(
        all(c.get("float_column") for c in t.get("columns_differing", {}).values()) for t in rep["tables"].values()
    )
    rep["choices_equal"] = bool(ok and floats_only)
    rep["float_cells_differing"] = {
        f"{name}:{column}": dict(cells=c["not_equal"], max_abs=c["max_abs"])
        for name, t in rep["tables"].items()
        for column, c in t.get("columns_differing", {}).items()
        if c.get("float_column")
    }
    rep["matrix_count"] = int(sum(v.get("tables", [0])[0] for v in rep["matrices"].values()))
    if control:
        planted = compare_tables(A, B, plant="final_trips.csv").get("final_trips.csv", {})
        caught = planted.get("verdict") in ("DIFFER", "ROWS_DIFFER") and (
            planted.get("verdict") == "ROWS_DIFFER" or planted.get("rows_beyond_tolerance", 0) >= 1
        )
        rep["control"] = dict(
            planted="one cell of the other side's final_trips.csv, set to the reference's value plus 1",
            verdict=planted.get("verdict"),
            caught=bool(caught),
        )
    return rep
