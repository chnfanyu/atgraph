"""The law of a tour's departures under steps 28-29, one leg at a time.

#28 gives a probability to every split of the tour's time into an outbound, a main and an inbound duration.  Given a
split, each leg with middle trips draws its stop durations from #29's law: one middle trip, s in 0..D; two, (a, b)
with a + b <= D, where D is the leg's duration.  The utilities are the middle trips', with the availability row; the
row compares a stop duration with the tour's outbound duration on both legs, as the step applies it.  The departures
follow:

    outbound: first trip at start; middle trips at start + cumulative stop durations; last trip at start + outbound
    inbound:  first trip at end - inbound; middle trips at that + cumulative stop durations; last trip at end

``leg_patterns`` is the law of one leg; ``dp`` builds the trips' period marginals from it.
"""

from __future__ import annotations

import numpy as np


def leg_patterns(sh, d29, middle_rows, D, d_ob, direction, mutation=None):
    """(patterns, probabilities) of one leg's middle trips: patterns are tuples of stop durations.  ``d29`` is
    #29's law (``base.Law29``).

    mutation 'inbound_availability_by_inbound' (a deliberately wrong variant): the availability row compares with the
    leg's own duration instead of the outbound duration.
    """
    if len(middle_rows) == 0:
        return [()], np.array([1.0])
    return d29.patterns(sh, np.asarray(middle_rows), D, d_ob, direction, mutation)
