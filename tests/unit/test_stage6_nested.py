"""Stage 6's nested check by leg (``stage6.nested_legs``, ``stage6.nested_verdict``) and the legs it leaves out
(``copies.legs_changed_after_26``): a leg where #26 failed a stop or #27 changed the leg is left out on the side with
more stops, as the copies leave its household to its own phase b, and must then have changed on that side too."""

import pandas as pd

from atgraph.expect import copies as CP
from atgraph.expect import stage6 as S6


def _trips(legs, end="end"):
    """Trips of legs {(tour, outbound): [(destination, purpose) of each stop]}: the stops, then the trip to the leg's
    end; trip id tour x 100 + (0 outbound, 50 inbound) + trip number."""
    rows = []
    for (tour, outbound), stops in legs.items():
        count = len(stops) + 1
        for num, (dest, purpose) in enumerate([*stops, (end, end)], start=1):
            rows.append(
                dict(
                    trip_id=tour * 100 + (0 if outbound else 50) + num,
                    tour_id=tour,
                    household_id=tour,
                    outbound=outbound,
                    trip_num=num,
                    trip_count=count,
                    destination=dest,
                    purpose=purpose,
                )
            )
    return pd.DataFrame(rows).set_index("trip_id")


def _keys(index):
    return {(int(t), bool(o)) for t, o in index}


def test_the_legs_that_26_failed_or_27_changed():
    parent = _trips(
        {
            (1, True): [(0, "a"), (0, "a")],
            (1, False): [(0, "b")],
            (2, True): [(0, "a")],
            (3, True): [(0, "a"), (0, "a")],
        }
    )
    r26 = _trips(
        {
            (1, True): [(5, "a"), (6, "a")],
            (1, False): [(7, "b")],
            (2, True): [(8, "a")],
            (3, True): [(9, "a"), (4, "a")],
        }
    )
    r26["failed"] = False
    r26.loc[102, "failed"] = True  # tour 1's second outbound stop failed at #26
    final = _trips(
        {(1, True): [(5, "a"), (3, "a")], (1, False): [(7, "b")], (2, True): [(8, "c")], (3, True): [(9, "a")]}
    )
    # tour 2's stop: #27 changed its purpose; tour 3's leg: the cleanup dropped a stop (one stop, two trips, after #27)
    final = final.rename(index={302: 303})  # the cleanup keeps the ids of the trips it keeps: the leg's end is 303
    assert _keys(CP.legs_changed_after_26(final, parent, r26)) == {(1, True), (2, True), (3, True)}
    assert _keys(CP.legs_changed_after_26(r26.drop(columns="failed"), parent, r26.assign(failed=False))) == set()


def _verdict(pass_legs, run_legs, changed_pass=(), changed_run=(), known=True):
    world, run = _trips(pass_legs), _trips(run_legs)
    tours = sorted({t for t, _ in pass_legs})
    legs = S6.nested_legs(world, run, tours)
    legs["stops"] = CP.leg_stops(world).reindex(legs.index).to_numpy()
    legs["changed"] = legs.index.isin(pd.MultiIndex.from_tuples(list(changed_pass)) if changed_pass else [])
    side = None
    if known:
        stops = CP.leg_stops(run)
        side = pd.DataFrame({"stops": stops, "changed": stops.index.isin(list(changed_run))})
    return S6.nested_verdict(legs, side)


def test_a_leg_alike_on_both_sides_is_counted():
    v = _verdict({(1, True): [(5, "a"), (6, "a")]}, {(1, True): [(5, "a")]})
    assert v["nested_stops"] == 1 and v["nested_stops_differ"] == 0 and v["nested_excused_legs"] == 0
    assert v["nested_lower_only"] == 0


def test_a_leg_that_27_changed_on_the_side_with_more_stops_is_left_out():
    v = _verdict({(1, True): [(5, "a"), (6, "a")]}, {(1, True): [(9, "a")]}, changed_pass={(1, True)})
    assert v["nested_stops_differ"] == 0 and v["nested_excused_legs"] == 1 and v["nested_excused_differ"] == 1
    v = _verdict({(1, True): [(9, "a")]}, {(1, True): [(5, "a"), (6, "a")]}, changed_run={(1, True)})
    assert v["nested_stops_differ"] == 0 and v["nested_excused_legs"] == 1 and v["nested_lower_only"] == 0


def test_a_difference_where_the_side_with_more_stops_did_not_change_counts():
    v = _verdict({(1, True): [(5, "a"), (6, "a")]}, {(1, True): [(9, "a")]})
    assert v["nested_stops_differ"] == 1 and v["nested_excused_legs"] == 0
    # the run's side unknown (its passes in another task): only the pass's side can leave a leg out
    v = _verdict({(1, True): [(9, "a")]}, {(1, True): [(5, "a"), (6, "a")]}, changed_run={(1, True)}, known=False)
    assert v["nested_stops_differ"] == 1 and v["nested_lower_only"] == 0


def test_a_change_on_the_side_with_fewer_stops_alone_fails():
    v = _verdict({(1, True): [(9, "a")]}, {(1, True): [(5, "a"), (6, "a")]}, changed_pass={(1, True)})
    assert v["nested_lower_only"] == 1 and v["nested_stops_differ"] == 1
    v = _verdict({(1, True): [(5, "a")]}, {(1, True): [(5, "a")]}, changed_run={(1, True)})
    assert v["nested_lower_only"] == 1  # equal counts: both sides changed or neither
    v = _verdict({(1, True): [(5, "a")]}, {(1, True): [(5, "a")]}, changed_pass={(1, True)}, changed_run={(1, True)})
    assert v["nested_lower_only"] == 0 and v["nested_stops_differ"] == 0


def test_the_support_check_fails_on_a_change_on_the_side_with_fewer_stops():
    check = dict(
        r4_choices_differ=0, nested_stops=10, nested_stops_differ=0, nested_lower_only=2, r2=dict(cells_beyond=0)
    )
    assert "2 legs" in S6.support_failure(check)
    check["nested_lower_only"] = 0
    assert S6.support_failure(check) is None
