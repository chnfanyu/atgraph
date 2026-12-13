"""Stage 6's diagonal copies (``atgraph.expect.copies``) on small synthetic tables: the renumbering of the merged
shard, the stop frequency's diagonal, the lower copies cut from the top one, and the copies a world needs.  The whole
(the copies cut against their own phase b, the joint pass against the passes) is checked on the 36-zone example: the
nested check and ``atgraph verify``."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from atgraph.expect import copies as CP

M = 4  # trips a leg can have (prototype_arc's max_trips_per_leg)


def stop_frequency(shapes):
    """A stand-in for #24's model: its alternatives with ``out`` and ``in``."""
    labels = [f"{o}out_{i}in" for o, i in shapes]
    return SimpleNamespace(
        alternatives=pd.DataFrame({"out": [o for o, _ in shapes], "in": [i for _, i in shapes]}, index=labels)
    )


def test_a_renumbered_trip_maps_back_to_its_copy_s_own():
    rng = np.random.default_rng(0)
    tours = rng.integers(1, 10**6, 200)
    offsets = rng.integers(1, 2 * M + 1, 200)  # offset 2M: the inbound leg's last trip, the next tour's multiple
    ids = tours * 2 * M + offsets
    for n in (1, 2, 4):
        for s in range(n):
            renumbered = CP.renumber_trips(ids, s, M, n)
            t, off = CP._split(renumbered, M)
            assert np.array_equal(t, tours * n + s) and np.array_equal(off, offsets)
            assert np.array_equal(CP.source(M, n)(renumbered), ids)


def test_the_diagonal_is_read_from_the_alternatives():
    shapes = [(o, i) for o in range(4) for i in range(4)]
    d = CP.Diagonal.of(stop_frequency(shapes))
    assert d.copies == ("0out_0in", "1out_1in", "2out_2in", "3out_3in") and d.top == 3 and d.n == 4
    assert d.shape["2out_1in"] == (2, 1) and len(d.labels) == 16


def test_a_model_without_a_diagonal_alternative_is_refused():
    with pytest.raises(NotImplementedError, match="1 stops on each leg"):
        CP.Diagonal.of(stop_frequency([(0, 0), (1, 0), (0, 1), (2, 2)]))
    with pytest.raises(NotImplementedError, match="out and in"):
        CP.Diagonal.of(SimpleNamespace(alternatives=pd.DataFrame({"stops": [0, 1]}, index=["a", "b"])))


def top_copy_trips(top=3):
    """Two tours (10: home 1 -> work 50; 11: home 2 -> school 60), every leg with ``top`` stops: canonical ids, the k-th
    stop of tour t at zone 100 t + k outbound and 100 t + 50 + k inbound, the last trip of each leg to the leg's end."""
    rows = []
    for tour, home, primary in ((10, 1, 50), (11, 2, 60)):
        for outbound in (True, False):
            origin = home if outbound else primary
            for k in range(1, top + 2):
                last = k == top + 1
                dest = (primary if outbound else home) if last else 100 * tour + k + (0 if outbound else 50)
                offset = k if outbound else M + k
                rows.append(
                    dict(
                        trip_id=tour * 2 * M + offset,
                        tour_id=tour,
                        outbound=outbound,
                        trip_num=k,
                        trip_count=top + 1,
                        origin=origin,
                        destination=dest,
                        purpose=("work" if tour == 10 else "school")
                        if last and outbound
                        else ("home" if last else "shopping"),
                        destination_logsum=np.nan if last else 1.5 + k,
                    )
                )
                origin = dest
    return pd.DataFrame(rows).set_index("trip_id")


def test_a_leg_cut_to_s_stops_keeps_them_and_ends_where_the_leg_ends():
    trips = top_copy_trips(3)
    cut = CP.cut_trips(trips, 1, 3)
    assert list(cut.columns) == list(trips.columns) and dict(cut.dtypes) == dict(trips.dtypes)
    assert len(cut) == 2 * 2 * 2 and (cut["trip_count"] == 2).all()
    out10 = cut[(cut.tour_id == 10) & cut.outbound].sort_values("trip_num")
    first, last = out10.iloc[0], out10.iloc[1]
    assert first.name == 10 * 2 * M + 1 and first.destination == 1001 and first.origin == 1  # the first stop, kept
    # the leg's last trip moved up: trip 2's id and origin (the first stop), the leg's end and purpose
    assert last.name == 10 * 2 * M + 2 and last.trip_num == 2 and last.origin == 1001
    assert last.destination == 50 and last.purpose == "work" and np.isnan(last.destination_logsum)
    in11 = cut[(cut.tour_id == 11) & ~cut.outbound].sort_values("trip_num")
    assert list(in11.index) == [11 * 2 * M + M + 1, 11 * 2 * M + M + 2] and list(in11.destination) == [1151, 2]
    # copy top's order: the last trip where trip s + 1 was
    assert list(cut.index) == [i for i in trips.index if i in set(cut.index)]


def test_a_leg_cut_to_no_stop_is_one_trip_under_the_first_trip_s_id():
    trips = top_copy_trips(3)
    cut = CP.cut_trips(trips, 0, 3)
    assert len(cut) == 4 and (cut["trip_num"] == 1).all() and (cut["trip_count"] == 1).all()
    row = cut.loc[10 * 2 * M + 1]
    assert row.origin == 1 and row.destination == 50 and row.purpose == "work"
    row = cut.loc[11 * 2 * M + M + 1]
    assert row.origin == 60 and row.destination == 2 and row.purpose == "home"
    assert "destination_logsum" not in cut.columns  # every value went with the stops: #26 never wrote it there


def test_the_top_copy_is_its_own_cut_and_a_leg_of_another_count_is_refused():
    trips = top_copy_trips(3)
    assert CP.cut_trips(trips, 3, 3) is trips
    with pytest.raises(ValueError, match="without 3 stops"):
        CP.cut_trips(top_copy_trips(2), 1, 3)


def test_a_cut_state_puts_every_tour_at_its_copy_s_alternative():
    from atgraph.engine.run import state as S

    shapes = [(o, i) for o in range(4) for i in range(4)]
    d = CP.Diagonal.of(stop_frequency(shapes))
    labels = list(d.labels)
    tours = pd.DataFrame(
        {"stop_frequency": pd.Categorical(["3out_3in", "3out_3in"], categories=labels)},
        index=pd.Index([10, 11], name="tour_id"),
    )
    st = S.EngineState({"tours": tours, "trips": top_copy_trips(3)}, "x", 0, [], {})
    cut = CP.cut_state(st, 2, d)
    sf = cut.table("tours")["stop_frequency"]
    assert list(sf.astype(str)) == ["2out_2in", "2out_2in"] and list(sf.cat.categories) == labels
    assert (cut.table("trips")["trip_count"] == 3).all()
    with pytest.raises(ValueError, match="not at 3out_3in"):
        bad = tours.copy()
        bad.iloc[0, 0] = "1out_1in"
        CP.cut_state(S.EngineState({"tours": bad, "trips": top_copy_trips(3)}, "x", 0, [], {}), 2, d)


def test_a_world_needs_the_copies_of_its_configurations_with_probability():
    shapes = [(o, i) for o in range(4) for i in range(4)]
    d = CP.Diagonal.of(stop_frequency(shapes))
    p24 = pd.DataFrame(0.0, index=pd.Index([10, 11, 12], name="tour_id"), columns=list(d.labels))
    p24.loc[10, "0out_0in"], p24.loc[10, "1out_0in"] = 0.7, 0.3
    p24.loc[11, "0out_2in"] = 1.0
    p24.loc[12, "3out_3in"] = 1.0  # weighs 0 in this world: needs nothing
    keep = pd.Series([1.0, 0.5, 0.0], index=p24.index)
    assert sorted(CP.needed_copies(p24, keep, d)) == [0, 1, 2]


def a_copy(trips_after27, trips26, trips_before26):
    from atgraph.engine.run import state as S

    def state(t):
        return S.EngineState({"trips": t}, "x", 0, [], {})

    return SimpleNamespace(
        state=state(trips_after27), parent26=state(trips_before26), r26=SimpleNamespace(trips=trips26)
    )


def test_the_top_copy_is_cut_only_when_trip_destination_s_draws_stood():
    trips = top_copy_trips(3)
    assert CP.nested(a_copy(trips, trips, trips), 3)
    failed = trips.assign(failed=False)
    failed.iloc[1, failed.columns.get_loc("failed")] = True  # a stop #26 could not place: #27 redraws its leg
    assert not CP.nested(a_copy(trips, failed, trips), 3)
    redrawn = trips.copy()
    redrawn.iloc[0, redrawn.columns.get_loc("purpose")] = "escort"  # #27 changed a stop's purpose
    assert not CP.nested(a_copy(redrawn, trips, trips), 3)
    dropped = trips.drop(index=trips.index[1])  # #27's cleanup dropped a stop: the leg renumbered
    assert not CP.nested(a_copy(dropped, trips, trips), 3)
    assert not CP.nested(a_copy(trips, trips, trips), 2)  # legs of another count


# ---------------------------------------------------------------- a group's copies cut out of the world's


def _batch():
    """A #26 batch of four trips, three with a sample (2, 1 and 3 zones; trip 11 none)."""
    from atgraph.engine.steps import trip_destination as m26

    kept = pd.Index([10, 12, 13], name="trip_id")
    counts = np.array([2, 1, 3])
    sample = pd.DataFrame(
        {"dest_taz": [5, 6, 7, 5, 6, 8], "prob": [0.5, 0.5, 1.0, 0.2, 0.3, 0.5]},
        index=pd.Index([10, 10, 12, 13, 13, 13], name="trip_id"),
    )
    width = int(counts.max())
    P = np.zeros((3, width))
    P[0, :2], P[1, :1], P[2, :3] = [0.4, 0.6], [1.0], [0.1, 0.2, 0.7]
    simulate = dict(
        utilities=np.log(np.where(P > 0, P, np.nan)),
        probabilities=P,
        rands=np.array([0.1, 0.5, 0.9]),
        positions=np.array([1, 0, 2]),
        counts=counts,
        zero=np.zeros(3, dtype=bool),
    )
    return m26.Batch(
        trip_num=1,
        purpose="shopping",
        trips=pd.Index([10, 11, 12, 13], name="trip_id"),
        sample=sample,
        probabilities=None,
        rands=np.arange(6.0).reshape(3, 2),
        draws=np.arange(6).reshape(2, 3),
        kept=kept,
        simulate=simulate,
        choices=pd.Series([6, 7, 8], index=kept),
        logsums=pd.Series([1.0, 2.0, 3.0], index=kept),
    )


def test_a_batch_cut_to_some_trips_keeps_their_rows_of_every_part():
    b = CP._batch_of(_batch(), pd.Index([11, 12, 13]))
    assert list(b.trips) == [11, 12, 13] and list(b.kept) == [12, 13]
    assert list(b.sample.index) == [12, 13, 13, 13] and list(b.sample["dest_taz"]) == [7, 5, 6, 8]
    assert np.array_equal(b.simulate["counts"], [1, 3]) and np.array_equal(b.simulate["positions"], [0, 2])
    assert b.simulate["probabilities"].shape == (2, 3)  # the batch's own padded width: its values are the batch's
    assert np.array_equal(b.simulate["probabilities"][1], [0.1, 0.2, 0.7])
    assert np.array_equal(b.rands, [[2.0, 3.0], [4.0, 5.0]]) and np.array_equal(b.draws, [[1, 2], [4, 5]])
    assert list(b.choices) == [7, 8] and list(b.logsums) == [2.0, 3.0] and b.probabilities is None


def test_a_batch_array_without_one_row_per_kept_trip_is_refused():
    import dataclasses

    b = dataclasses.replace(_batch(), rands=np.zeros((4, 2)))
    with pytest.raises(ValueError, match="one row per kept trip"):
        CP._batch_of(b, pd.Index([10]))
    b = dataclasses.replace(_batch(), draws=np.zeros((2, 4)))
    with pytest.raises(ValueError, match="one column per kept trip"):
        CP._batch_of(b, pd.Index([10]))


def _copy(s=1):
    """A copy of two households (1: tour 10, trips 80-83 as in ``_batch``'s ids 10-13 renamed; 2: tour 11)."""
    from atgraph.engine.run import state as S
    from atgraph.engine.steps import trip_destination as m26

    households = pd.DataFrame({"income": [1, 2]}, index=pd.Index([1, 2], name="household_id"))
    persons = pd.DataFrame({"household_id": [1, 2]}, index=pd.Index([100, 200], name="person_id"))
    tours = pd.DataFrame({"household_id": [1, 2], "person_id": [100, 200]}, index=pd.Index([10, 11], name="tour_id"))
    trips = pd.DataFrame(
        {"household_id": [1, 1, 2, 2], "tour_id": [10, 10, 11, 11], "destination": [5, 9, 7, 9]},
        index=pd.Index([10, 11, 12, 13], name="trip_id"),
    )
    st = S.EngineState(dict(households=households, persons=persons, tours=tours, trips=trips), "x", 0, [])
    b = _batch()
    other = CP._batch_of(b, pd.Index([12, 13]))  # a batch holding household 2's trips only
    r26 = m26.Result(batches=[b, other], trips=trips.copy())
    return CP.Copy(s, st, r26, st, pd.Series([0.5, 0.25], index=tours.index), None)


def test_a_copy_of_some_households_is_the_copy_at_their_rows():
    c = CP.copy_of_households(_copy(), [1])
    for st in (c.state, c.parent26):
        assert list(st.table("households").index) == [1] and list(st.table("persons").index) == [100]
        assert list(st.table("tours").index) == [10] and list(st.table("trips").index) == [10, 11]
    assert list(c.r26.trips.index) == [10, 11] and list(c.w24.index) == [10] and c.s == 1
    assert len(c.r26.batches) == 1  # the batch with household 2's trips only is dropped
    b = c.r26.batches[0]
    assert list(b.trips) == [10, 11] and list(b.kept) == [10] and list(b.sample.index) == [10, 10]


def test_a_group_takes_the_copies_its_tours_need_from_the_world():
    shapes = [(o, i) for o in range(4) for i in range(4)]
    diagonal = CP.Diagonal.of(stop_frequency(shapes))
    labels = list(diagonal.labels)
    p24 = pd.DataFrame(0.0, index=pd.Index([10, 11], name="tour_id"), columns=labels)
    p24.loc[10, "0out_0in"], p24.loc[10, "1out_0in"] = 0.7, 0.3  # tour 10 needs copies 0 and 1
    p24.loc[11, "2out_3in"] = 1.0  # tour 11 needs copies 2 and 3
    world = [_copy(s) for s in range(4)]
    cs = CP.group_copies(world, p24, pd.Series([1.0], index=pd.Index([10], name="tour_id")), diagonal, [1])
    assert [c.s for c in cs] == [0, 1] and all(list(c.state.table("tours").index) == [10] for c in cs)
    with pytest.raises(AssertionError, match="do not have"):
        CP.group_copies(world[:1], p24, pd.Series([1.0], index=pd.Index([10], name="tour_id")), diagonal, [1])


def test_the_households_whose_legs_cannot_be_cut_are_found_one_by_one():
    c = _copy()
    for t in (c.state.table("trips"), c.r26.trips):
        t["trip_count"], t["trip_num"], t["outbound"] = 2, [1, 2, 1, 2], True
        t["purpose"] = "shopping"
    assert list(CP.households_not_nested(c, 1)) == [] and CP.nested(c, 1)
    c.r26.trips["failed"] = False
    c.r26.trips.loc[12, "failed"] = True  # a stop of household 2 that #26 failed
    assert list(CP.households_not_nested(c, 1)) == [2] and not CP.nested(c, 1)
    c.state.tables["trips"] = c.state.table("trips").drop(index=[11])  # a stop of household 1 gone after #27
    assert list(CP.households_not_nested(c, 1)) == [1, 2]


def test_two_parts_of_a_copy_join_in_the_top_copy_s_order():
    top = _copy()
    a, b = CP.copy_of_households(top, [2]), CP.copy_of_households(top, [1])
    b.state.tables["trips"] = b.state.table("trips").assign(failed=False)  # an empty flag only one part has
    u = CP._union(a, b, top)
    assert list(u.state.table("tours").index) == [10, 11] and list(u.state.table("trips").index) == [10, 11, 12, 13]
    assert "failed" not in u.state.table("trips").columns
    assert u.state.table("persons") is top.state.table("persons") and list(u.w24.index) == [10, 11]
    assert list(u.r26.trips.index) == [10, 11, 12, 13] and len(u.r26.batches) == 3
    alone = CP._union(None, CP.copy_of_households(top, [1, 2]), top)
    assert list(alone.state.table("tours").index) == [10, 11] and alone.state.table("households") is top.state.table(
        "households"
    )
    with pytest.raises(ValueError, match="top copy's tours"):
        CP._union(None, b, top)


def test_a_group_s_copies_share_one_cut_of_the_households_other_tables():
    import dataclasses

    shapes = [(o, i) for o in range(4) for i in range(4)]
    diagonal = CP.Diagonal.of(stop_frequency(shapes))
    p24 = pd.DataFrame(0.0, index=pd.Index([10, 11], name="tour_id"), columns=list(diagonal.labels))
    p24.loc[10, "0out_0in"], p24.loc[10, "1out_1in"] = 0.5, 0.5
    first = _copy(0)
    world = [first, dataclasses.replace(first, s=1)]  # copies holding one object for each table, as a world's do
    cs = CP.group_copies(world, p24, pd.Series([1.0], index=pd.Index([10], name="tour_id")), diagonal, [1])
    assert [c.s for c in cs] == [0, 1]
    persons = cs[0].state.table("persons")
    assert list(persons.index) == [100]
    assert all(st.table("persons") is persons for c in cs for st in (c.state, c.parent26))


def test_two_parts_whose_tables_differ_in_a_column_are_not_joined():
    top = _copy()
    a, b = CP.copy_of_households(top, [2]), CP.copy_of_households(top, [1])
    b.state.tables["trips"] = b.state.table("trips").assign(destination=lambda t: t["destination"].astype(float))
    with pytest.raises(CP._PartsDiffer, match="destination"):
        CP._union(a, b, top)
