"""#32 write_data_dictionary and #35 write_tables, following ActivitySim 1.5.1 ``activitysim.core.steps.output``.

Scope: CSV output only (no HDF5 store, no Parquet); ``output_tables.sort`` and ``recode_pipeline_columns`` off (each
refused, not ignored).

Both steps read the run's tables and its checkpoint history; neither changes a table.

The checkpoint history (``history``) is the run's record of its checkpoints, one entry per step in order: the
checkpoint's name, the order in which tables were first registered (``table_order``), the checkpoint of each table's
latest write (``last_write``) and, for each table written at that checkpoint, its schema (``tables[name]["schema"]``:
``columns`` and ``index_name``), as the runner keeps it (``meta["cli_content_history"]``).  From it:

* the checkpoint inventory (ActivitySim's ``state.checkpoint.get_inventory()``): one row per checkpoint, its name, its
  timestamp, and per table the checkpoint of its latest write ('' before the table exists).  The runner records no
  checkpoint times (its steps run in many processes), so the timestamps are missing (NaT);
* the columns each table had when it was written at a checkpoint (ActivitySim's ``state.checkpoint.load_dataframe``,
  only its column names are read).

#35 (``write_tables``): csv only (no h5 store, no parquet), ``recode_pipeline_columns`` false (the tables'
``decode_columns`` are then not applied, as ActivitySim), ``sort`` false; each table of ``output_tables`` as
ActivitySim's ``State.get_pyarrow`` converts it, the checkpoints table from the inventory, ``pyarrow.csv.write_csv``.
With ``workers`` > 1 a large table's rows are written in pieces at once (threads; pyarrow formats outside the GIL) and
the pieces joined: the same bytes as one write, since every row is formatted alone and only the first piece has the
header.

#32 (``write_data_dictionary``): the registered tables (or the settings' ``tables``) with their final columns and
dtypes; each column tagged with the first checkpoint whose table version has it, walking the inventory as ActivitySim
does; ``data_dict.csv`` and ``data_dict.txt`` written as ActivitySim writes them.

Definitions marked ``Adapted from ActivitySim`` are copied or adapted from its source; see ``THIRD_PARTY_NOTICES.md``.
"""

from __future__ import annotations

import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as pacsv

CHECKPOINT_NAME = "checkpoint_name"
TIMESTAMP = "timestamp"


# ---------------------------------------------------------------- the run's checkpoint history


def registered_tables(history, upto=None):
    """Tables in the order they were first registered, over the first ``upto`` checkpoints."""
    order = []
    for entry in history[:upto]:
        for name in entry.get("table_order") or []:
            if name not in order:
                order.append(name)
        for name in entry.get("last_write") or {}:
            if name not in order:
                order.append(name)
    return order


def inventory(history, tables):
    """ActivitySim's checkpoint inventory over ``history`` for the table columns ``tables`` (in that order)."""
    rows = []
    for entry in history:
        last = entry.get("last_write") or {}
        rows.append(
            {CHECKPOINT_NAME: entry["checkpoint_name"], TIMESTAMP: pd.NaT, **{t: last.get(t, "") for t in tables}}
        )
    frame = pd.DataFrame(rows, columns=[CHECKPOINT_NAME, TIMESTAMP] + list(tables))
    frame[TIMESTAMP] = pd.to_datetime(frame[TIMESTAMP])
    return frame


def checkpoint_columns(history, table, checkpoint):
    """The columns of ``table`` as written at ``checkpoint`` (its index first when named, as ActivitySim's
    reset_index)."""
    for entry in history:
        if entry["checkpoint_name"] != checkpoint:
            continue
        rec = (entry.get("tables") or {}).get(table)
        if rec is None:
            raise KeyError(f"no schema of {table} at {checkpoint}")
        sch = rec["schema"]
        cols = list(sch["columns"])
        name = sch.get("index_name")
        return ([name] if name and name not in cols else []) + cols
    raise KeyError(f"no checkpoint {checkpoint}")


# ---------------------------------------------------------------- #35 write_tables


# Adapted from ActivitySim 1.5.1: activitysim/core/workflow/state.py (BSD-3-Clause).
def to_arrow(df):
    """ActivitySim ``State.get_pyarrow`` on a DataFrame."""
    try:
        return pa.Table.from_pandas(df, preserve_index=True)
    except (pa.ArrowTypeError, pa.ArrowInvalid):
        df = df.copy()
        for k, dtype in df.dtypes.items():
            if dtype.kind == "O":
                df[k] = df[k].astype("str")
            elif dtype == "boolean":
                df[k] = df[k].astype("str")
        return pa.Table.from_pandas(df, preserve_index=True)


def output_tables(settings, registered):
    """(table names, prefix) of the settings' ``output_tables`` (ActivitySim's include / skip)."""
    ot = settings.get("output_tables")
    if ot is None:
        return [], "final_"
    if ot.get("h5_store") or ot.get("file_type", "csv") != "csv":
        raise NotImplementedError("write_tables: only csv output is supported yet")
    if ot.get("sort"):
        raise NotImplementedError("write_tables: output_tables.sort is not supported yet")
    action, tables = ot["action"], ot.get("tables")
    if action == "include":
        names = tables if tables is not None else registered
    elif action == "skip":
        names = [t for t in registered if t not in tables]
    else:
        raise ValueError(f"expected action '{action}' to be either 'include' or 'skip'")
    return [n if isinstance(n, str) else n["tablename"] for n in names], ot.get("prefix", "final_")


PIECE_ROWS = 500_000  # rows per piece of a table written in pieces


def _write_csv(jobs, workers):
    """``pyarrow.csv.write_csv`` of each (path, table): in pieces of about PIECE_ROWS rows written at once by
    ``workers`` threads, each table's pieces then joined in order (the first with the header)."""
    if workers <= 1:
        for path, dt in jobs:
            pacsv.write_csv(dt, str(path))
        return
    pieces = []
    for path, dt in jobs:
        k = max(1, min(workers, dt.num_rows // PIECE_ROWS))
        bounds = [dt.num_rows * i // k for i in range(k + 1)]
        pieces.append(
            (
                path,
                [(dt.slice(bounds[i], bounds[i + 1] - bounds[i]), i == 0, Path(f"{path}.piece{i}")) for i in range(k)],
            )
        )

    def write(piece):
        table, header, tmp = piece
        pacsv.write_csv(table, str(tmp), write_options=pacsv.WriteOptions(include_header=header))

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(write, [p for _, ps in pieces for p in ps]))
    for path, ps in pieces:
        with open(path, "wb") as out:
            for _, _, tmp in ps:
                with open(tmp, "rb") as f:
                    shutil.copyfileobj(f, out, 16 << 20)
                tmp.unlink()


def write_tables(settings, tables, history, out_dir, workers=1):
    """#35 on the run's tables; ``history`` holds the checkpoints before this step.  Returns the files written."""
    if settings.get("recode_pipeline_columns"):
        raise NotImplementedError("write_tables: recode_pipeline_columns is not supported yet")
    registered = [t for t in registered_tables(history) if t in tables]
    names, prefix = output_tables(settings, registered)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    jobs = []
    for name in names:
        if name == "checkpoints":
            dt = pa.Table.from_pandas(inventory(history, registered_tables(history)), preserve_index=True)
        elif name not in registered:
            continue  # ActivitySim: "Skipping '%s': Table not found."
        else:
            dt = to_arrow(tables[name])
        path = out / f"{prefix}{name}.csv"
        if path.exists():
            raise FileExistsError(path)
        jobs.append((path, dt))
    _write_csv(jobs, workers)
    return [path for path, _ in jobs]


# ---------------------------------------------------------------- #32 write_data_dictionary


# Adapted from ActivitySim 1.5.1: activitysim/core/steps/output.py (BSD-3-Clause).
def write_data_dictionary(model_settings, tables, history, out_dir):
    """#32 on the run's tables; ``history`` holds the checkpoints before this step.  Returns the files written."""
    txt_format = model_settings.get("txt_format", "data_dict.txt")
    csv_format = model_settings.get("csv_format", "data_dict.csv")
    if not (csv_format or txt_format):
        return []
    order = registered_tables(history)
    table_names = [t for t in order if t in tables]
    chosen = model_settings.get("tables", None)
    if chosen:
        table_names = [c for c in chosen if c in table_names]
    schema, final_shapes = {}, {}
    for table_name in table_names:
        df = tables[table_name]
        final_shapes[table_name] = df.shape
        if df.index.name and df.index.name not in df.columns:
            df = df.reset_index()
        info = df.dtypes.astype(str).to_frame("dtype").reset_index().rename(columns={"index": "column_name"})
        info["checkpoint"] = ""
        info.insert(loc=0, column="table_name", value=table_name)
        schema[table_name] = info
    inv = inventory(history, order)
    for _, row in inv.iterrows():
        checkpoint_name = row[CHECKPOINT_NAME]
        for table_name in table_names:
            if row.get(table_name, None) != checkpoint_name:
                continue
            columns = checkpoint_columns(history, table_name, checkpoint_name)
            info = schema.get(table_name, None)
            if info is not None:
                prev_columns = info[info.checkpoint != ""].column_name.values
                new_cols = [c for c in columns if c not in prev_columns]
                is_new = info.column_name.isin(new_cols)
                info.checkpoint = np.where(is_new, checkpoint_name, info.checkpoint)
                schema[table_name] = info
    schema_df = pd.concat(schema.values())
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    written = []
    if csv_format:
        schema_df.to_csv(out / csv_format, header=True, index=False)
        written.append(out / csv_format)
    if txt_format:
        with open(out / txt_format, "w") as output_file:
            col_width = {c: schema_df[c].str.len().max() + 2 for c in schema_df}
            for table_name in table_names:
                info = schema.get(table_name, None)
                if info is None:
                    continue
                info = info[["column_name", "dtype", "checkpoint"]].copy()
                for c in info:
                    info[c] = info[c].str.pad(col_width[c], side="right")
                info.columns = [c.ljust(col_width[c]) for c in info.columns]
                info = info.to_string(index=False)
                print(f"###\n### {table_name} {final_shapes[table_name]}\n###\n", file=output_file)
                print(f"{info}\n", file=output_file)
        written.append(out / txt_format)
    return written
