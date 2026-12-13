"""A run's state between steps and its checkpoints.

``EngineState`` holds the run's tables (name -> DataFrame, in registration order), the completed step, the base seed
and the checkpoint history; nothing else crosses a step.  ActivitySim's random streams are seeded per table, step
name and row id from the base seed, and their offsets restart at every step (``random.Channel``), so the base seed is
the whole of the random state between steps.

The checkpoint history is what #32 write_data_dictionary and #35 write_tables read (``steps.output_tables``): one entry
per completed step with ``checkpoint_name``, ``table_order`` (the tables registered so far, in registration order),
``content_writes`` and ``last_write`` (the step that last changed each table) and, for every table, its schema
(``columns``, ``index_name``, the index and column dtypes).  A table counts as written at a step when it is new or its
content differs from the parent's (``pandas.testing.assert_frame_equal`` exact: values, dtypes, index, names,
categories); on ARC's configuration this equals the tables ActivitySim replaces at each step.

Checkpoints: one parquet file per table (pyarrow; the index kept with its name, dtypes and categories as pandas
stores them) and ``state.json`` with the step, the seed, the history and each file's size and sha256.  ``load``
checks every file before reading it.  No pickle and no attrs.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
from pathlib import Path

import pandas as pd

FORMAT = "atgraph-engine-state-v1"


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fingerprint(df):
    """A table's content hash: column names and dtypes, index name and dtype, and every value with the index
    (``pandas.util.hash_pandas_object``; float values by their bits)."""
    h = hashlib.sha256()
    h.update(
        json.dumps(
            [[str(c), str(df[c].dtype)] for c in df.columns] + [str(df.index.name), str(df.index.dtype)]
        ).encode()
    )
    h.update(pd.util.hash_pandas_object(df, index=True).to_numpy().tobytes())
    return h.hexdigest()


def schema(df):
    """The parts of a table's schema the history keeps (and #32 reads: columns and index name)."""
    dtypes = list(df.dtypes.values)  # read at once: a Series per column for its dtype costs with the columns
    out = dict(
        columns=[str(c) for c in df.columns],
        index_name=df.index.name,
        index_dtype=str(df.index.dtype),
        rows=int(len(df)),
        dtypes={str(c): str(t) for c, t in zip(df.columns, dtypes)},
    )
    cats = {
        str(c): [str(x) for x in t.categories] for c, t in zip(df.columns, dtypes) if isinstance(t, pd.CategoricalDtype)
    }
    if cats:
        out["categories"] = cats
    return out


def content_equal(a, b):
    """Exactly the same table: values, dtypes, index and its type, column labels, names and categories."""
    if a is b:
        return True
    try:
        pd.testing.assert_frame_equal(
            a,
            b,
            check_exact=True,
            check_dtype=True,
            check_index_type=True,
            check_column_type=True,
            check_names=True,
            check_categorical=True,
            check_like=False,
        )
    except AssertionError:
        return False
    return True


def advance(history, parent_step, parent_tables, step, tables):
    """The history after ``step``: ``tables`` is the child's full table map (parent's tables plus the step's writes).
    The list is new and its earlier entries are the parent's own: no code changes an entry once it is made."""
    history = list(history)
    if history and history[-1]["checkpoint_name"] != parent_step:
        raise ValueError(f"history ends at {history[-1]['checkpoint_name']!r}, not at the parent {parent_step!r}")
    missing = set(parent_tables) - set(tables)
    if missing:
        raise ValueError(f"step {step} dropped tables {sorted(missing)}")
    last = dict(history[-1]["last_write"]) if history else {}
    writes = []
    for name, frame in tables.items():
        if name not in parent_tables or not content_equal(parent_tables[name], frame):
            writes.append(name)
            last[name] = step
        if name not in last:
            raise ValueError(f"table {name} has no write")
    history.append(
        dict(
            checkpoint_name=step,
            table_order=list(tables),
            content_writes=writes,
            last_write=last,
            tables={name: dict(schema=schema(frame)) for name, frame in tables.items()},
        )
    )
    return history


@dataclasses.dataclass
class EngineState:
    tables: dict
    step: str
    base_seed: int
    history: list
    info: dict = dataclasses.field(default_factory=dict)  # run facts (roster, shard, skim usage records)

    def table(self, name):
        return self.tables[name]

    def after(self, step, writes):
        """The state after ``step`` wrote ``writes`` (name -> table); new tables are registered after the old."""
        tables = dict(self.tables)
        tables.update(writes)
        return EngineState(
            tables, step, self.base_seed, advance(self.history, self.step, self.tables, step, tables), dict(self.info)
        )

    # ---------------------------------------------------------------- checkpoints
    def save(self, path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=False)
        files = {}
        for name, df in self.tables.items():
            f = path / f"{name}.parquet"
            df.to_parquet(f, engine="pyarrow", index=True)
            files[name] = dict(file=f.name, bytes=os.path.getsize(f), sha256=_sha256(f))
        doc = dict(
            format=FORMAT,
            step=self.step,
            base_seed=int(self.base_seed),
            table_order=list(self.tables),
            files=files,
            history=self.history,
            info=self.info,
        )
        tmp = path / "state.json.tmp"
        tmp.write_text(json.dumps(doc, indent=1, default=str))
        tmp.replace(path / "state.json")
        return path / "state.json"

    @classmethod
    def load(cls, path):
        path = Path(path)
        doc = json.loads((path / "state.json").read_text())
        if doc.get("format") != FORMAT:
            raise ValueError(f"{path}: not an engine state ({doc.get('format')!r})")
        tables = {}
        for name in doc["table_order"]:
            rec = doc["files"][name]
            f = path / rec["file"]
            if os.path.getsize(f) != rec["bytes"] or _sha256(f) != rec["sha256"]:
                raise ValueError(f"{f}: size or sha256 differs from state.json")
            tables[name] = pd.read_parquet(f, engine="pyarrow")
        return cls(tables, doc["step"], int(doc["base_seed"]), doc["history"], doc.get("info") or {})
