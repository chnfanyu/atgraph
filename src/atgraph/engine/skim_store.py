"""The compact skim store (``skims.CompactSkimStore``), built from the OMX files.

ActivitySim reads every skim as float32 from the OMX files.  The store keeps each matrix's cells with their exact
bits in the smallest form: ``zero`` (every cell +0.0: nothing stored), ``dense`` (more than ``dense_above`` of the
cells nonzero: raw little-endian float32, row-major) or ``sparse`` (the sorted int32 cell keys ``row * Z + col`` of
every cell whose bits are not +0.0, so -0.0 and NaN keep theirs, and their float32 values).  The manifest records
each matrix's kind, nonzero count and the SHA-256 of its raw bytes, and each OMX file's size and SHA-256.

The matrices of the files are taken in sorted file order (a later file's matrix of a name replaces an earlier
one's), the zone labels are the files' lookup (they must agree), and the names are kept in sorted order.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

FORMAT = "atgraph-skim-store-v1"


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def build(omx_paths, out_dir, *, names=None, dense_above=0.5, log=None):
    """Build the store in ``out_dir`` (which must not exist); returns its manifest."""
    import h5py

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=False)
    where, labels = {}, None
    for path in sorted(Path(p) for p in omx_paths):
        with h5py.File(path, "r") as f:
            for name in f["data"]:
                where[name] = path
            lookup = None
            for key in f.get("lookup", {}):
                lookup = np.asarray(f["lookup"][key][...])
                break
            if lookup is not None:
                if labels is None:
                    labels = lookup
                elif not np.array_equal(labels, lookup):
                    raise ValueError("the OMX files disagree on zone labels")
    if labels is None:
        raise ValueError("no zone lookup in the OMX files")
    names = sorted(where) if names is None else list(names)
    missing = [n for n in names if n not in where]
    if missing:
        raise KeyError(f"matrices not in the OMX files: {missing[:5]}")
    Z = int(len(labels))
    if Z * Z >= 2**31:
        raise ValueError("int32 cell keys need Z * Z < 2**31")
    record = {}
    for i, name in enumerate(names):
        with h5py.File(where[name], "r") as f:
            data = f["data"][name]
            if data.dtype != np.dtype("<f4") or data.shape != (Z, Z):
                raise ValueError(f"{name}: expected a square float32 matrix, got {data.dtype} {data.shape}")
            values = np.ascontiguousarray(data[...], dtype="<f4").reshape(-1)
        raw_sha = hashlib.sha256(values.tobytes()).hexdigest()
        keys = np.flatnonzero(values.view(np.uint32) != 0)
        frac = len(keys) / values.size
        row = dict(nnz=int(len(keys)), nnz_fraction=frac, source_sha256=raw_sha)
        if len(keys) == 0:
            row["kind"] = "zero"
        elif frac > dense_above:
            row["kind"] = "dense"
            (out / f"{name}.f32").write_bytes(values.tobytes())
        else:
            row["kind"] = "sparse"
            (out / f"{name}.keys.i32").write_bytes(keys.astype("<i4").tobytes())
            (out / f"{name}.vals.f32").write_bytes(values[keys].tobytes())
        record[name] = row
        if log and (i % 100 == 0 or i == len(names) - 1):
            log(f"[skim store] {i + 1}/{len(names)} {name} {row['kind']}")
    sources = {
        str(p): dict(bytes=Path(p).stat().st_size, sha256=_sha256_file(p)) for p in sorted(set(where[n] for n in names))
    }
    manifest = dict(
        format=FORMAT,
        Z=Z,
        labels=[int(z) for z in labels],
        dtype="<f4",
        order="C",
        matrices=record,
        sources=sources,
        dense_above=dense_above,
    )
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=1))
    return manifest
