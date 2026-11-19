"""A choice record must be consistent: the draw and the probabilities shown must give the choice shown."""

import pytest

from atgraph.explanation import views


def record(probabilities, chosen, draw):
    names = [f"alternative {i}" for i in range(len(probabilities))]
    return views.Choice("a_step", "persons", 1, "person 1", names, probabilities, chosen, draw)


def test_the_rule_is_the_first_alternative_that_exhausts_the_draw():
    probabilities = [0.2, 0.5, 0.3]
    assert record(probabilities, 0, 0.1999).check().label == "alternative 0"
    assert record(probabilities, 1, 0.2001).check().probability == 0.5
    assert record(probabilities, 2, 0.95).check().chosen == 2


@pytest.mark.parametrize("chosen, draw", [(0, 0.25), (2, 0.65), (1, 0.9)])
def test_an_inconsistent_record_is_refused(chosen, draw):
    with pytest.raises(ValueError):
        record([0.2, 0.5, 0.3], chosen, draw).check()


def test_a_record_that_does_not_fit_is_refused():
    with pytest.raises(ValueError):
        views.Choice("a_step", "persons", 1, "person 1", ["a", "b"], [0.2, 0.5, 0.3], 0, 0.1).check()


def test_every_choice_step_of_the_engine_has_a_view():
    from atgraph.engine.run import steps

    missing = [name for name in steps.ADAPTERS if name not in views.VIEWS and name not in views.NO_CHOICE]
    assert missing == []
