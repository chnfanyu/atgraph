"""The arrays the expectation reads for one shard, and the skim-period rule.

``Shard`` holds, for the trips of one shard in table order, what the steps behind a boundary contribute:

* #28: every alternative (outbound, main and inbound duration) of every tour with stops, and its probability
  (``p28``);
* #29: the utility of every middle trip (a trip that is neither the first nor the last of its leg; ``side``) at every
  stop duration 0..DMAX, without the availability row (``U0``) and with it (``Upen``).  The row
  (``stop_time_duration > outbound_duration``, -999) is applied per #28 alternative, with the tour's outbound
  duration on both legs as the step applies it (``timing.leg_patterns``);
* #30: the mode probabilities of every trip at every skim period its departure can reach
  (``P30[trip, period, mode]``; NaN at a period it cannot reach);
* #31: the parking distribution of every trip that has parking options if it drives, as compressed rows
  (``has_park``, ``park_ptr``, ``park_zone``, ``park_p``).  The parking utilities read no departure;
* what the run drew: the tours' start and end and, where the run has them (a complete run, or a boundary after
  #29), the departures and the leg durations.

``base.stage2`` builds a ``Shard`` from a complete run; ``front.stage1`` and ``front.stage2`` build one from a run that
stopped at a boundary.

The period rule here is the example model's: five skim periods over 48 half-hours.
``base.EngineBase.check_periods`` refuses a run whose ``network_los.yaml`` defines another.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

PERIOD_BOUNDS = np.array([0, 6, 14, 24, 32, 48])
PERIODS = ("EA", "AM", "MD", "PM", "EV")
DMAX = 48


def _period_rule(t):
    b = np.digitize(t, PERIOD_BOUNDS, right=True) - 1
    return np.where(b < 0, len(PERIODS) - 1, b)


_PERIOD_OF = _period_rule(np.arange(DMAX))  # the rule on every period of the day, for integer departures


def period_index(depart):
    """ActivitySim's skim_time_period_label as an index into PERIODS (digitize(t % 48, periods, right=True) - 1);
    integer departures read the rule's table of the 48 half-hours (the same integers, without a digitize call)."""
    d = np.asarray(depart)
    if d.dtype.kind in "iu":
        return _PERIOD_OF[d % DMAX]
    return _period_rule(d % DMAX)


@dataclass
class Shard:
    tours: pd.DataFrame  # index tour_id: start, end, number_of_participants, tour_type, ...
    durations: pd.DataFrame  # index tour_id: realised outbound/main/inbound durations (tours with stops)
    trips: pd.DataFrame  # index trip_id, table order
    depart: np.ndarray  # realised departures (trips order)
    p28: pd.DataFrame  # tour_id, outbound_duration, main_leg_duration, inbound_duration, P
    side: pd.DataFrame  # middle trips: index trip_id; tour_id, outbound, trip_num, purpose, fft, row
    U0: np.ndarray  # (middle trips, DMAX + 1): #29 utilities without the availability row
    avail: dict  # availability coefficient by direction
    alternatives: list  # #30's modes
    P30: np.ndarray  # (trips, periods, modes); NaN where the trip cannot depart in the period
    tour: np.ndarray  # trips order: tour_id, outbound, trip_num, trip_count, origin, destination, participants
    outbound: np.ndarray
    trip_num: np.ndarray
    trip_count: np.ndarray
    origin: np.ndarray
    dest: np.ndarray
    participants: np.ndarray
    has_park: np.ndarray  # bool: the trip carries a parking distribution
    park_ptr: np.ndarray  # CSR of its options (p > 0, in order)
    park_zone: np.ndarray
    park_p: np.ndarray
    p30_vs_step: dict = None  # #30 evaluated at the drawn period against the step's own rows (rows compared)
    Upen: np.ndarray = None  # (middle trips, DMAX + 1): #29 utilities with the availability row on (engine base)
    leg_row: np.ndarray = None  # each U0 row's leg (the engine base's #29 padded widths)
    zones: np.ndarray = None  # the land use's zone ids in its order: the tables' rows and columns (``cells``)

    @property
    def npark(self):
        return np.diff(self.park_ptr)
