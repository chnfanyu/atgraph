"""Trip ids: the largest number of trips per leg in its four cases, and the canonical trip ids."""

import pandas as pd
import pytest

from atgraph.engine import canonical_ids


class Configs:
    """The two readers ``determine_max_trips_per_leg`` uses."""

    def __init__(self, settings, alternatives):
        self._settings, self._alternatives = settings, alternatives

    def settings(self, name):
        return dict(self._settings)

    def model_alts(self, name, set_index=None):
        if self._alternatives is None:
            raise FileNotFoundError(name)
        return self._alternatives.copy()


STOPS = pd.DataFrame({"alt": ["0out_0in", "3out_2in"], "out": [0, 3], "in": [0, 2]})
NO_STOPS = pd.DataFrame({"alt": ["0out_0in"], "out": [0], "in": [0]})


@pytest.mark.parametrize(
    "settings, alternatives, expected",
    [
        ({}, STOPS, 4),
        ({"MAX_TRIPS_PER_LEG": 6}, STOPS, 6),
        ({}, None, 4),
        ({"MAX_TRIPS_PER_LEG": 5}, None, 5),
    ],
)
def test_max_trips_per_leg(settings, alternatives, expected):
    assert canonical_ids.determine_max_trips_per_leg(Configs(settings, alternatives)) == expected


@pytest.mark.parametrize("settings", [{}, {"MAX_TRIPS_PER_LEG": 5}])
def test_alternatives_without_stops_are_refused(settings):
    with pytest.raises(NotImplementedError):
        canonical_ids.determine_max_trips_per_leg(Configs(settings, NO_STOPS))


def test_trip_index_is_canonical():
    trips = pd.DataFrame({"tour_id": [10, 10, 10], "outbound": [True, True, False], "trip_num": [1, 2, 1]})
    out = canonical_ids.set_trip_index(trips, 4)
    assert out.index.tolist() == [81, 82, 85]
    assert out.index.name == "trip_id"
