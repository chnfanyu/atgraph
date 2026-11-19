"""Two ActivitySim-format output directories compared, end to end.

    compare_outputs.py REFERENCE_DIR OTHER_DIR REPORT.json [--control]

* every ``final_*.csv`` table: bytes first; if they differ, row by row and column by column (integers and strings
  exactly, floats exactly or within 1e-9 relative to max(1, |value|)).  ``final_checkpoints.csv`` is compared without
  its ``timestamp`` column (the wall-clock time of each checkpoint);
* ``data_dict.csv``, ``data_dict.txt`` and ``skim_usage.txt``: byte for byte;
* every matrix of every OMX file (searched below both directories, matched by file name): cell for cell, the same
  rule for floats.

Verdict PASS: every table IDENTICAL or WITHIN_1e-9, every other file and matrix file IDENTICAL or WITHIN_1e-9.
``--control`` adds the must-fail check: one cell of the other side's trips is changed in memory and the comparison
must then report a difference; a comparator that cannot fail proves nothing.  Exit status 0 only for PASS with the
control caught (when asked).
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RTOL = 1e-9
SKIPPED_COLUMNS = {"final_checkpoints.csv": ["timestamp"]}
BYTE_FILES = ("data_dict.csv", "data_dict.txt", "skim_usage.txt")


def md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def compare_frames(a, b):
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
        if x.dtype.kind in "fiub" and y.dtype.kind in "fiub":
            xv, yv = x.to_numpy(float), y.to_numpy(float)
            exact = (xv == yv) | (np.isnan(xv) & np.isnan(yv))
            if not exact.all():
                with np.errstate(invalid="ignore"):
                    close = exact | (np.abs(xv - yv) <= RTOL * np.maximum(1.0, np.abs(yv)))
                diff[c] = dict(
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


def compare_tables(A, B, plant=None):
    out = {}
    names = sorted({p.name for p in A.glob("final_*.csv")} | {p.name for p in B.glob("final_*.csv")})
    for n in names:
        if not (A / n).exists() or not (B / n).exists():
            out[n] = dict(verdict="MISSING", in_reference=(A / n).exists(), in_other=(B / n).exists())
            continue
        skipped = SKIPPED_COLUMNS.get(n, [])
        if not skipped and plant != n and md5(A / n) == md5(B / n):
            out[n] = dict(verdict="IDENTICAL", bytes_identical=True, rows=sum(1 for _ in open(A / n)) - 1)
            continue
        a, b = pd.read_csv(A / n, low_memory=False), pd.read_csv(B / n, low_memory=False)
        a, b = a.drop(columns=skipped, errors="ignore"), b.drop(columns=skipped, errors="ignore")
        if plant == n:
            col = "destination" if "destination" in b.columns else b.columns[-1]
            b.loc[len(b) // 2, col] = b.loc[len(b) // 2, col] + 1
        out[n] = dict(compare_frames(a, b), bytes_identical=False, columns_not_compared=skipped)
    return out


def compare_files(A, B):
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
    import openmatrix as omx

    out = {}
    fa = {p.name: p for p in sorted(A.rglob("*.omx"))}
    fb = {p.name: p for p in sorted(B.rglob("*.omx"))}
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


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    A, B, out = Path(argv[0]), Path(argv[1]), Path(argv[2])
    rep = dict(
        reference=str(A),
        other=str(B),
        tolerance=RTOL,
        tables=compare_tables(A, B),
        files=compare_files(A, B),
        matrices=compare_matrices(A, B),
    )
    verdicts = [v["verdict"] for part in ("tables", "files", "matrices") for v in rep[part].values()]
    ok = bool(verdicts) and all(v in ("IDENTICAL", "WITHIN_1e-9") for v in verdicts)
    rep["verdict"] = "PASS" if ok else "FAIL"
    rep["identical"] = bool(verdicts) and all(v == "IDENTICAL" for v in verdicts)
    caught = True
    if "--control" in argv:
        planted = compare_tables(A, B, plant="final_trips.csv").get("final_trips.csv", {})
        caught = planted.get("verdict") in ("DIFFER", "ROWS_DIFFER") and (
            planted.get("verdict") == "ROWS_DIFFER" or planted.get("rows_beyond_tolerance", 0) >= 1
        )
        rep["control"] = dict(
            planted="one cell of the other side's final_trips.csv, plus 1",
            verdict=planted.get("verdict"),
            caught=bool(caught),
        )
    out.write_text(json.dumps(rep, indent=1))
    brief = dict(
        verdict=rep["verdict"],
        identical=rep["identical"],
        control=rep.get("control"),
        not_identical={
            part: {k: v["verdict"] for k, v in rep[part].items() if v["verdict"] != "IDENTICAL"}
            for part in ("tables", "files", "matrices")
        },
    )
    print(json.dumps(brief, indent=1))
    return 0 if ok and caught else 1


if __name__ == "__main__":
    sys.exit(main())
