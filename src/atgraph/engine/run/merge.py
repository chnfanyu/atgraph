"""The shards' states after the last shard step, merged into the run's state in ActivitySim's row order.

ActivitySim runs the region in one process, so its tables hold every household in the order ActivitySim builds them.
The rows of a merged table come in that order:

* zone tables (land_use, accessibility, the destination size tables, the shadow prices): identical in every shard,
  taken once;
* modeled-size tables (``<model>_modeled_size``): the shards' counts added (int64);
* households in the roster's order, persons and person_windows in the persons file's order of the run's households;
* tours by category (mandatory, joint, non_mandatory, atwork), then mandatory and non-mandatory tours by person,
  joint tours by household, at-work subtours by the order of their parent mandatory tours (a stable sort: a
  person's or a household's tours keep their order);
* joint_tour_participants by their tour's merged position, then by person;
* trips by trip id (after #26, ActivitySim's trips are sorted by id).

Categorical columns whose categories differ between shards get the sorted union of their categories (unordered
categoricals only).  The checkpoint history of the merged run: per checkpoint the union of the shards' writes and
the latest write of each table over the shards; schemas are the shards' (they must agree), row counts summed.
"""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd
from pandas.api.types import union_categoricals

from .. import inputs as _inputs

SHARED_TABLES = frozenset(
    {
        "land_use",
        "accessibility",
        "school_destination_size",
        "workplace_destination_size",
        "school_shadow_prices",
        "workplace_shadow_prices",
    }
)
ZONE_COUNT_TABLES = frozenset({"school_modeled_size", "workplace_modeled_size"})
SHARDED_TABLES = frozenset({"households", "persons", "person_windows", "tours", "joint_tour_participants", "trips"})
TOUR_CATEGORIES = ("mandatory", "joint", "non_mandatory", "atwork")


def need(condition, message):
    if not condition:
        raise ValueError(message)


def _bits_equal(a, b):
    try:
        pd.testing.assert_frame_equal(
            a,
            b,
            check_exact=True,
            check_dtype=True,
            check_names=True,
            check_index_type=True,
            check_column_type=True,
            check_categorical=True,
        )
    except AssertionError:
        return False
    for c in a.columns:  # assert_frame_equal takes +0.0 for -0.0 and any NaN payload for another
        x = a[c].to_numpy()
        if x.dtype.kind in "fc" and x.tobytes() != b[c].to_numpy().tobytes():
            return False
    return True


def combine(parts, owned=False):
    """One sharded table: the non-empty parts concatenated (columns, index name and dtypes must agree; unordered
    categoricals get the sorted union of their categories).  ``owned``: the parts belong to the merge (read for it),
    so a categorical column is recoded in place instead of in a copy of every part (the region's persons and trips
    would otherwise be held three times)."""
    active = [p for p in parts if len(p)]
    first = (active or parts)[0]
    for p in parts:
        need(
            first.columns.equals(p.columns) and first.index.name == p.index.name,
            "shard tables differ in columns or index name",
        )
    if not active:
        for p in parts[1:]:
            need(_bits_equal(first, p), "empty shard tables differ")
        return first.copy(deep=True)
    normalized = list(active) if owned else [p.copy(deep=True) for p in active]
    for label in first.columns:
        dtypes = [p[label].dtype for p in normalized]
        if isinstance(dtypes[0], pd.CategoricalDtype):
            need(all(isinstance(d, pd.CategoricalDtype) for d in dtypes), f"{label}: categorical and plain mixed")
            axis, ordered = dtypes[0].categories, dtypes[0].ordered
            need(all(d.ordered == ordered for d in dtypes), f"{label}: ordered flags differ")
            if any(not axis.equals(d.categories) for d in dtypes):
                need(not ordered, f"{label}: ordered categories differ")
                axis = union_categoricals([p[label] for p in normalized], sort_categories=True).categories
            for p in normalized:
                if not p[label].cat.categories.equals(axis):
                    p[label] = p[label].cat.set_categories(axis, ordered=ordered)
        else:
            need(all(d == dtypes[0] for d in dtypes), f"{label}: dtypes differ between shards {set(map(str, dtypes))}")
    need(all(p.index.dtype == first.index.dtype for p in active), "index dtypes differ between shards")
    merged = pd.concat(normalized, axis=0, verify_integrity=True)
    need(merged.dtypes.equals(normalized[0].dtypes), "the concatenation changed a dtype")
    return merged


def sum_zone_counts(parts, name):
    first = parts[0]
    need(first.index.is_unique, f"{name}: zones repeat")
    values = np.zeros(first.shape, dtype=np.int64)
    for p in parts:
        need(
            p.index.identical(first.index)
            and p.columns.identical(first.columns)
            and all(d == np.dtype("int64") for d in p.dtypes),
            f"{name}: shards differ in zones, segments or dtype",
        )
        count = p.to_numpy(dtype=np.int64)
        need(not (count < 0).any() and not (count > np.iinfo(np.int64).max - values).any(), f"{name}: bad count")
        values += count
    return pd.DataFrame(values, index=first.index.copy(), columns=first.columns.copy())


def _rank(order, values, label):
    positions = pd.Index(order).get_indexer(values)
    need(not (positions < 0).any(), f"{label}: an id outside the order")
    return positions


def _rows_in_rank(frame, *keys):
    return frame.iloc[np.lexsort((np.arange(len(frame)), *reversed(keys)))]


def order_tours(frame, household_order, person_order):
    if frame.empty:
        return frame
    categories = _rank(TOUR_CATEGORIES, frame.tour_category, "tour category")
    ranks = np.empty(len(frame), dtype=np.int64)
    for category in ("mandatory", "non_mandatory"):
        mask = (frame.tour_category == category).to_numpy()
        ranks[mask] = _rank(person_order, frame.loc[mask, "person_id"], category)
    joint = (frame.tour_category == "joint").to_numpy()
    ranks[joint] = _rank(household_order, frame.loc[joint, "household_id"], "joint households")
    atwork = (frame.tour_category == "atwork").to_numpy()
    if atwork.any():
        mandatory = frame.loc[(frame.tour_category == "mandatory").to_numpy()]
        mandatory_order = _rows_in_rank(mandatory, _rank(person_order, mandatory.person_id, "mandatory person")).index
        ranks[atwork] = _rank(mandatory_order, frame.loc[atwork, "parent_tour_id"], "atwork parents")
    return _rows_in_rank(frame, categories, ranks)


def merge_tables(parts, household_order, person_order, after_trip_destination=True):
    """The run's tables from the shards' (``parts``: one name -> table map per shard, same names in the same order)."""
    keys = tuple(parts[0])
    need(all(tuple(p) == keys for p in parts), "the shards' states hold other tables or another table order")
    return merge_tables_from(
        keys, lambda name: [p[name] for p in parts], household_order, person_order, after_trip_destination, owned=False
    )


def merge_tables_from(keys, members_of, household_order, person_order, after_trip_destination=True, owned=True):
    """``merge_tables`` with each table's shard parts read when it is merged (``members_of(name)``: the shards' parts
    in shard order, by default new frames the merge may change), so that one sharded table's parts are in memory at
    a time.  ``keys``: the tables in their registration order (households before persons, tours before
    joint_tour_participants and trips)."""
    unknown = set(keys) - SHARED_TABLES - SHARDED_TABLES - ZONE_COUNT_TABLES
    need(not unknown, f"tables the merge has no rule for: {sorted(unknown)}")
    orders = {"households": household_order, "persons": person_order, "person_windows": person_order}
    merged = {}
    for name in keys:
        members = members_of(name)
        if name in SHARED_TABLES:
            for m in members[1:]:
                need(_bits_equal(members[0], m), f"{name} differs between shards")
            merged[name] = members[0]
        elif name in ZONE_COUNT_TABLES:
            merged[name] = sum_zone_counts(members, name)
        else:
            table = combine(members, owned=owned)
            del members
            if name in orders:
                need(
                    len(table) == len(orders[name]) and set(table.index) == set(orders[name]),
                    f"merged {name}: other ids than the order's",
                )
                table = table.loc[list(orders[name])]
            elif name == "tours":
                table = order_tours(table, household_order, person_order)
            elif name == "joint_tour_participants":
                if len(table):
                    need("tours" in merged, "joint_tour_participants before tours")
                    table = _rows_in_rank(
                        table,
                        _rank(merged["tours"].index, table.tour_id, "participant tours"),
                        _rank(person_order, table.person_id, "joint participants"),
                    )
            elif name == "trips":
                if after_trip_destination:
                    table = table.sort_index()
                else:
                    need("tours" in merged, "trips before tours")
                    table = _rows_in_rank(
                        table,
                        _rank(merged["tours"].index, table.tour_id, "trip tours"),
                        ~table.outbound.to_numpy(),
                        table.trip_num.to_numpy(),
                    )
            merged[name] = table
    return merged


def merge_histories(histories):
    """The merged run's checkpoint history: per checkpoint the shards' names and table orders (which must agree),
    the union of their writes (in table order), each table's latest write over the shards, the shards' schemas
    (which must agree in columns and index) with the row counts summed."""
    need(histories and len({len(h) for h in histories}) == 1, "the shards' histories differ in length")
    out, last, position = [], {}, {}
    for k in range(len(histories[0])):
        entries = [h[k] for h in histories]
        name, order = entries[0]["checkpoint_name"], entries[0]["table_order"]
        need(
            all(e["checkpoint_name"] == name and e["table_order"] == order for e in entries),
            f"checkpoint {k + 1}: the shards' names or table orders differ",
        )
        position[name] = k
        written = {t for e in entries for t in e["content_writes"]}
        writes = [t for t in order if t in written]
        for t in writes:
            last[t] = name
        tables = {}
        for t in order:
            schemas = [e["tables"][t]["schema"] for e in entries]
            first = schemas[0]
            need(
                all(s["columns"] == first["columns"] and s["index_name"] == first["index_name"] for s in schemas),
                f"checkpoint {name}: {t}'s columns or index differ between shards",
            )
            schema = copy.deepcopy(first)
            if t in SHARDED_TABLES:
                schema["rows"] = int(sum(s.get("rows", 0) for s in schemas))
            tables[t] = dict(schema=schema)
        out.append(
            dict(
                checkpoint_name=name,
                table_order=list(order),
                content_writes=writes,
                last_write={t: last[t] for t in order if t in last},
                tables=tables,
            )
        )
    return out


def source_person_order(settings, data_dir, household_order):
    """The persons of the run's households in the order of the persons input file, which is the order ActivitySim
    reads them in.  Only the two id columns are read (under the names the file gives them: ``rename_columns`` of the
    table's entry in settings.yaml is followed)."""
    info = _inputs.table_info(settings, "persons")
    path = _inputs.data_file_path(data_dir, info.get("filename") or settings.get("input_store"))
    raw = {new: old for old, new in (info.get("rename_columns") or {}).items()}
    columns = {raw.get(name, name): name for name in ("person_id", "household_id")}
    people = pd.read_csv(path, comment="#", usecols=list(columns)).rename(columns=columns)
    selected = people.household_id.isin(set(household_order))
    order = people.person_id[selected].astype("int64").tolist()
    need(order and len(order) == len(set(order)), "the source person order is empty or repeats")
    return order
