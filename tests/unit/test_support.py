"""What the trip scheduling specification may look like for stage3 and stage4: one way to read a tour's stops."""

from atgraph.expect import support

FFT = ("main_leg_fft", "obib_skims['SOV_FREE_TIME', 'MD']")
ROW = "@(df['main_leg_duration'] * df['main_leg_fft'])"
OTHER = "@df['outbound_duration'] * df['num_work_stops_ob']"


def test_the_example_structure_is_accepted():
    assignments = [("tour_outbound_dist", "od_skims['SOV_FREE_DISTANCE', 'MD']"), FFT]
    assert support.scheduling_problems(assignments, [OTHER, ROW]) == []
    spaced = [("main_leg_fft", 'obib_skims[ "SOV_FREE_TIME" ,"MD" ]')]
    assert support.scheduling_problems(spaced, ["@df['main_leg_fft']*df['main_leg_duration']"]) == []


def test_another_skim_is_refused():
    problems = support.scheduling_problems([("main_leg_fft", "obib_skims['SOV_FREE_TIME', 'AM']")], [ROW])
    assert len(problems) == 1 and "main_leg_fft" in problems[0]


def test_a_second_row_reading_the_stops_is_refused():
    assignments = [("main_leg_dist", "obib_skims['SOV_FREE_DISTANCE', 'MD']"), FFT]
    problems = support.scheduling_problems(assignments, [ROW, "@df['main_leg_dist']"])
    assert len(problems) == 1 and "exactly one row" in problems[0]


def test_a_column_derived_from_the_stops_is_followed():
    assignments = [("main_leg_dist", "obib_skims['SOV_FREE_DISTANCE', 'MD']"), ("far", "main_leg_dist > 10"), FFT]
    assert support.scheduling_problems(assignments, [ROW, "@df['far']"]) != []
    assert support.scheduling_problems(assignments, [ROW, OTHER]) == []


def test_another_form_of_the_row_is_refused():
    assert support.scheduling_problems([FFT], ["@np.log1p(df['main_leg_fft'])"]) != []
    assert support.scheduling_problems([FFT], [OTHER]) != []
