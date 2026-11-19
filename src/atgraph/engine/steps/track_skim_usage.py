"""#33 track_skim_usage, following ActivitySim 1.5.1 ``activitysim.core.steps.output.track_skim_usage``.

Scope: one skim dictionary (a one-zone system).

ActivitySim writes ``skim_usage.txt``: a blank line and ``### skim_dict usage``; the keys of its one skim dictionary's
``usage`` set (every key it looked up: a 2-D name, a (name, period) tuple, the base name of a 3-D lookup) in the set's
order; then ``set(skim_info.base_keys) - set(usage)`` in that set's order, with no header of its own.

The engine's lookups are spread over processes (shards and phases).  Each process records its keys in order of first
lookup (``engine.skims.usage_record``; the runner gathers the records of each phase).  ``merge`` joins the
records in the run's step order (each record's keys not seen before appended), and ``write`` rebuilds ActivitySim's set
by adding the keys in that order: a set's order depends on its insertion history only through keys that collide, so it
is ActivitySim's where the first lookups come in ActivitySim's order.

``base_keys`` is ``SkimInfo.load_skim_info``'s: the OMX files sorted (``expand_input_file_list`` returns them
sorted), each file's ``listMatrices()``, every name split at ``__`` (a period that is not a skim time period label is
skipped), the base names in order of first appearance.
"""

from __future__ import annotations

from pathlib import Path

STEP = "track_skim_usage"


def base_keys(omx_paths, period_labels):
    """``SkimInfo.base_keys`` for these OMX files and the skim time periods' labels."""
    import openmatrix as omx

    manifest = {}  # omx key -> file (a later file's duplicate keeps the first slot)
    for path in sorted(Path(p) for p in omx_paths):
        with omx.open_file(str(path), mode="r") as f:
            for name in f.listMatrices():
                manifest[name] = path
    labels = list(period_labels) if period_labels else None
    omx_keys = {}
    for name in manifest:
        key1, sep, key2 = name.partition("__")
        if labels and sep and key2 not in labels:
            continue
        omx_keys[(key1, key2) if sep else key1] = name
    key1_subkeys = {}
    for skim_key in omx_keys:
        key1 = skim_key[0] if isinstance(skim_key, tuple) else skim_key
        key1_subkeys.setdefault(key1, {})
    return tuple(key1_subkeys)


def merge(records):
    """One sequence of first lookups from per-process records in run order (keys as str, or tuples/lists)."""
    seen, out = set(), []
    for record in records:
        for key in record:
            key = tuple(key) if isinstance(key, list) else key
            if key not in seen:
                seen.add(key)
                out.append(key)
    return out


def write(usage_sequence, base, out_dir):
    """ActivitySim's file from the merged lookups and the base keys; returns its path."""
    usage = set()
    for key in usage_sequence:
        usage.add(key)
    path = Path(out_dir) / "skim_usage.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as output_file:
        print("\n### skim_dict usage", file=output_file)
        for key in usage:
            print(key, file=output_file)
        unused = set(k for k in base) - set(k for k in usage)
        for key in unused:
            print(key, file=output_file)
    return path


def run(records, omx_paths, period_labels, out_dir):
    return write(merge(records), base_keys(omx_paths, period_labels), out_dir)
