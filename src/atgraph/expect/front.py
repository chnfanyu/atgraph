"""A shard at a level's boundary: the engine's state there, with nothing behind it simulated.

``base.EngineBase`` describes a complete run: it reads the surfaces off steps that ran and drew, and checks them
against the run.  The bases here are the same base for a run that stops at a boundary:

* ``FrontBase``: after #27, the boundary of stage 2 and the later levels;
* ``LeafBase``: after #29, the boundary of stage 1 (#30 and #31 integrated at the timing the run drew).

The steps behind the boundary are evaluated for their probability surfaces with their own functions on the state at
the boundary.  Where a step's table needs a column that a step behind the boundary would have drawn, a placeholder
stands in.  After #27:

* the tours' three leg durations (#28's draw; #29 and later read the tours): ``durations``.  The outbound duration is
  set explicitly for every utility taken (``base.side_utilities``);
* the trips' departure (#29's draw): the tour's start for an outbound trip and its end for an inbound one, or
  ``depart`` for every trip.  #30 is evaluated at named departures; #31's utilities read none;
* the trips' mode and mode-choice logsum (#30's draw): unset and zero.  #31 is evaluated with every trip driving
  (``base.EngineBase.p31``).

After #29 the first two are the run's own draws, and only the third remains.

No table of a level may depend on a placeholder: ``atgraph.verification.boundary`` changes them and requires the same
tables bit for bit.  #28's surface comes from the step's own function, which also draws; that draw is not used.

Two details of the arithmetic follow the run that stops here, not a complete run (float rounding only):

* #28's patterns come in the shard's own order, padded to the shard's widest tour.  A complete run takes the
  region's order and width, which its draw needs;
* #29's patterns are padded to the leg's own count.  A complete run's step pads to its batch's widest leg.

``order`` and ``widths`` give a complete run's values instead.  With them the tables here equal the complete run's
bit for bit, which is the first test of ``atgraph.verification.boundary``.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from atgraph.engine.run import state as S
from atgraph.engine.run import steps as T
from atgraph.engine.steps import trip_departure_choice as _m29
from atgraph.engine.steps import trip_mode_choice as _m30
from atgraph.engine.steps import trip_scheduling_choice as _m28

from . import base as B
from . import cells as C
from . import dp as DP
from . import inputs as I
from . import laststop as L
from . import twostop as TS

LEVELS = ("stage1", "stage2", "stage3", "stage4")
LEAF_STEP = "trip_departure_choice"  # stage 1's boundary: the last step simulated
LEAF_PHASE = f"c_to_{LEAF_STEP}"  # the engine's name for a state that ends there (``region.Run``)


class Boundary(B.EngineBase):
    """One shard where the engine stopped.  ``state``: its state there.  ``results`` and ``parents``: the results and
    parent states of the steps in front of the boundary that a level reads.  ``cache``: a ``Context.cache`` to share
    (the models and the skim dictionary of the process that ran the front)."""

    def __init__(self, plan, state, shard="", results=None, parents=None, cache=None):
        self.run_dir, self.shard, self.plan = None, shard, plan
        self.ctx = T.Context(
            configs=tuple(plan["configs"]),
            data=plan["data"],
            skims=plan["skims"],
            sample_size=int(plan.get("sample_size", 0)),
        )
        if cache is not None:
            self.ctx.cache = cache
        self.ctx.results = dict(results or {})
        self.states = {self.last_phase: state}
        self.timing, self.checks = {}, {}
        self.parents = dict(parents or {})

    def saved(self, phase):
        if phase not in self.states:
            raise ValueError(f"a run that stops at the boundary has no state {phase!r}")
        return self.states[phase]

    def with_mode(self, trips, logsum=0.0):
        """``trips`` with the placeholders of #30's two columns: the mode unset, the mode-choice logsum ``logsum``."""
        m30 = self.model(("trip_mode_choice",), lambda: _m30.Model(self.configs()))
        for c in ("trip_mode", m30.logsum_column):
            if c in trips:
                raise ValueError(f"the state at the boundary already has {c}")
        out = trips.copy()
        out["trip_mode"] = pd.Categorical([""] * len(trips), categories=[""] + list(m30.alternatives))
        out[m30.logsum_column] = float(logsum)
        return out


class FrontBase(Boundary):
    """One shard after #27.  ``results`` and ``parents``: for stage 3 and stage 4, #26's result with its sample-stage
    probabilities and the state #26 started from."""

    last_phase = "b"

    def __init__(
        self,
        plan,
        state,
        shard="",
        results=None,
        parents=None,
        order=None,
        widths=None,
        durations=0,
        depart=None,
        cache=None,
    ):
        super().__init__(plan, state, shard, results, parents, cache)
        self.ctx.order = order
        self.widths = widths
        self.parents.update(self._behind(state, durations, depart))

    def _behind(self, st, durations, depart):
        """The parent states of #28-#31: the state after #27 with the placeholders in the columns the steps between
        would have added."""
        tours = st.table("tours").copy()
        trips = st.table("trips").copy()
        for c in (_m28.MAIN, _m28.IB, _m28.OB):
            if c in tours:
                raise ValueError(f"the state at the boundary already has {c}")
            tours[c] = np.int8(durations)
        if "depart" in trips:
            raise ValueError("the state at the boundary already has depart")
        with_depart = trips.copy()
        with_depart["depart"] = self.rule_departures(st) if depart is None else np.full(len(trips), depart, np.int64)
        with_mode = self.with_mode(with_depart)

        def after(**tables):
            return S.EngineState(dict(st.tables, **tables), None, st.base_seed, [])

        return {
            "trip_scheduling_choice": st,
            "trip_departure_choice": after(tours=tours),
            "trip_mode_choice": after(tours=tours, trips=with_depart),
            "parking_location": after(tours=tours, trips=with_mode),
        }

    @staticmethod
    def rule_departures(st):
        """ActivitySim's departures of the trips #28 and #29 cannot move (the outbound first trip at the tour's start,
        the inbound last at its end, a leg of one trip at either); for the other trips a value of the same rule."""
        tours, trips = st.table("tours"), st.table("trips")
        start = tours["start"].reindex(trips["tour_id"]).to_numpy()
        end = tours["end"].reindex(trips["tour_id"]).to_numpy()
        return np.where(trips["outbound"].to_numpy(bool), start, end).astype(np.int64)

    def p28(self):
        """#28's alternatives (``base.p28_frame``): the step's function on the state after #27."""
        model = self.model(("trip_scheduling_choice",), lambda: _m28.Model(self.configs()))
        st = self.states["b"]
        r = _m28.run(
            model,
            {t: st.table(t) for t in model.tables},
            self.skim_dict(),
            order=self.ctx.order,
            base_seed=st.base_seed,
        )
        return B.p28_frame(r)

    def law29(self, side_ids):
        """#29's law (``base.Law29``) with each leg padded to its own count, or to ``widths``."""
        U0, Upen, legs, leg_row = self.side29(side_ids)
        widths = np.zeros(len(legs), dtype=np.int64) if self.widths is None else np.asarray(self.widths, np.int64)
        if len(widths) != len(legs):
            raise ValueError("#29: one width per leg with side trips")
        return B.Law29(widths, legs), U0, Upen, leg_row


class LeafBase(Boundary):
    """One shard after #29: the trips have the departures the run drew and the tours their three leg durations.
    #30 is evaluated on that state as the step evaluates it (``p30_own``).  #31's table is the state's with #30's
    two columns as placeholders (``Boundary.with_mode``; ``logsum``: the logsum's)."""

    last_phase = LEAF_PHASE

    def __init__(self, plan, state, shard="", cache=None, logsum=0.0):
        super().__init__(plan, state, shard, cache=cache)
        tours, trips = state.table("tours"), state.table("trips")
        lacking = [c for c in (_m28.OB, _m28.MAIN, _m28.IB) if c not in tours] + ["depart"] * ("depart" not in trips)
        if state.step != LEAF_STEP or lacking:
            raise ValueError(
                f"the leaf's boundary is the state after {LEAF_STEP}; this one ends at {state.step} and lacks {lacking}"
            )
        behind = S.EngineState(dict(state.tables, trips=self.with_mode(trips, logsum)), None, state.base_seed, [])
        self.parents.update({"trip_mode_choice": state, "parking_location": behind})

    def p30_own(self):
        """#30's alternatives and every trip's probabilities at its own departure: the step's evaluation on the
        state after #29 (``trip_mode_choice.run`` without its draw), with the step's check that each row sums to
        one."""
        model = self.model(("trip_mode_choice",), lambda: _m30.Model(self.configs()))
        tables = self.parent_tables(
            "trip_mode_choice", ("trips", "tours", "persons", "households", "land_use", "accessibility")
        )
        ev = _m30.evaluate(model, _m30.choosers(model, tables), tables, self.skim_dict())
        bad = np.abs(ev.probabilities.sum(axis=1) - 1) > 0.001
        if bad.any():
            raise ValueError(f"{int(bad.sum())} trips have probabilities that do not sum to one")
        return list(ev.alternatives), ev.probabilities


def stage1(base):
    """The leaf's shard (``inputs.Shard``) at its boundary: the run's own timing (the departures and the leg
    durations it drew), every trip's #30 probabilities at its own departure, and its parking distribution if it
    drives.  ``dp.PointLaw`` on it is stage 1: #30 and #31 integrated, nothing else."""
    t0 = time.perf_counter()
    base.check_periods()
    st = base.saved(base.last_phase)
    tours = st.table("tours")[
        ["start", "end", "duration", "number_of_participants", "tour_type", "tour_category", "destination", "tour_mode"]
    ].copy()
    trips = st.table("trips")[
        ["tour_id", "outbound", "trip_num", "trip_count", "origin", "destination", "purpose"]
    ].copy()
    trips["outbound"] = trips["outbound"].astype(bool)
    depart = st.table("trips")["depart"].to_numpy(np.int64)
    durations = st.table("tours")[[_m28.OB, _m28.MAIN, _m28.IB]]
    n = len(trips)
    alternatives, Pv = base.p30_own()
    P30 = np.full((n, len(B.periods_rule(base)[0]), len(alternatives)), np.nan)
    P30[np.arange(n), I.period_index(depart)] = Pv
    t1 = time.perf_counter()
    zones, dist = base.p31()
    has, ptr, zone, prob = B.parking_options(trips.index, zones, dist)
    part = trips.tour_id.map(tours.number_of_participants).to_numpy(np.int64)
    sh = I.Shard(
        tours=tours,
        durations=durations,
        trips=trips,
        depart=depart,
        p28=None,
        side=None,
        U0=None,
        avail=None,
        alternatives=alternatives,
        P30=P30,
        tour=trips.tour_id.to_numpy(np.int64),
        outbound=trips.outbound.to_numpy(),
        trip_num=trips.trip_num.to_numpy(np.int64),
        trip_count=trips.trip_count.to_numpy(np.int64),
        origin=trips.origin.to_numpy(np.int64),
        dest=trips.destination.to_numpy(np.int64),
        participants=part,
        has_park=has,
        park_ptr=ptr,
        park_zone=zone,
        park_p=prob,
        zones=st.table("land_use").index.to_numpy(np.int64),
    )
    base.checks["parking_max_dsum"] = max((abs(float(P.sum()) - 1.0) for P in dist.values()), default=0.0)
    base.timing.update(stage1_p30=round(t1 - t0, 2), stage1_p31=round(time.perf_counter() - t1, 2))
    return sh


def _no_p28():
    """An empty #28 frame (``base.p28_frame``'s columns and dtypes)."""
    return pd.DataFrame(
        {
            "tour_id": np.zeros(0, np.int64),
            "outbound_duration": np.zeros(0, np.int64),
            "main_leg_duration": np.zeros(0, np.int64),
            "inbound_duration": np.zeros(0, np.int64),
            "U": np.zeros(0),
            "P": np.zeros(0),
        }
    )


def stage2(base, p28=True):
    """The stage-2 shard (``inputs.Shard``) at the boundary and its #29 law: every surface of #28-#31 evaluated on
    the state after #27.  ``depart`` holds the rule's departures (``FrontBase.rule_departures``) and there are no
    drawn durations: a level's tables read neither beyond the trips that cannot move.  ``p28=False``: #28 is not
    evaluated and ``p28`` is empty -- Stage 6's joint pass, whose kernel reads the #28 of its configurations only
    (``joint.p28_configs``, registered under their own keys), never the merged shard's tours'."""
    t0 = time.perf_counter()
    base.check_periods()
    st = base.saved("b")
    tours = st.table("tours")[
        ["start", "end", "duration", "number_of_participants", "tour_type", "tour_category", "destination", "tour_mode"]
    ].copy()
    trips = st.table("trips")[
        ["tour_id", "outbound", "trip_num", "trip_count", "origin", "destination", "purpose"]
    ].copy()
    trips["outbound"] = trips["outbound"].astype(bool)
    p28 = base.p28() if p28 else _no_p28()
    side = trips[(trips.trip_num != 1) & (trips.trip_num != trips.trip_count)].copy()
    side = side.sort_values(["tour_id", "outbound", "trip_num"])
    side["row"] = np.arange(len(side))
    law, U0, Upen, leg_row = base.law29(side.index.to_numpy())
    model29 = base.model(("trip_departure_choice",), lambda: _m29.Model(base.configs()))
    avail = {d: float(model29.spec[d].iloc[0]) for d in ("outbound", "inbound")}
    t1 = time.perf_counter()
    # #30: a trip #28 or #29 can move at every period its tour's window overlaps; another at its own departure
    labels, bounds, rep = B.periods_rule(base)
    n = len(trips)
    ob = trips.outbound.to_numpy()
    num, cnt = trips.trip_num.to_numpy(), trips.trip_count.to_numpy()
    variable = (cnt >= 2) & ~(ob & (num == 1)) & ~(~ob & (num == cnt))
    start = tours["start"].reindex(trips.tour_id).to_numpy()
    end = tours["end"].reindex(trips.tour_id).to_numpy()
    own = FrontBase.rule_departures(st)
    src, kk, dep = [], [], []
    for k, lab in enumerate(labels):
        lo, hi = bounds[lab]
        reach = np.flatnonzero(variable & (start <= hi) & (end >= lo))
        src.append(reach)
        kk.append(np.full(len(reach), k))
        dep.append(np.full(len(reach), rep[lab]))
    fixed = np.flatnonzero(~variable)
    src.append(fixed)
    kk.append(I.period_index(own[fixed]))
    dep.append(own[fixed])
    src, kk, dep = np.concatenate(src), np.concatenate(kk).astype(np.int64), np.concatenate(dep).astype(np.int64)
    alternatives, Pv = base.p30(trips.index.to_numpy()[src], depart=dep)
    P30 = np.full((n, len(labels), len(alternatives)), np.nan)
    P30[src, kk] = Pv
    t2 = time.perf_counter()
    # #31: every trip's distribution if it drives
    zones, dist = base.p31()
    has, ptr, zone, prob = B.parking_options(trips.index, zones, dist)
    part = trips.tour_id.map(tours.number_of_participants).to_numpy(np.int64)
    sh = I.Shard(
        tours=tours,
        durations=None,
        trips=trips,
        depart=own,
        p28=p28,
        side=side,
        U0=U0,
        avail=avail,
        alternatives=alternatives,
        P30=P30,
        tour=trips.tour_id.to_numpy(np.int64),
        outbound=ob,
        trip_num=num.astype(np.int64),
        trip_count=cnt.astype(np.int64),
        origin=trips.origin.to_numpy(np.int64),
        dest=trips.destination.to_numpy(np.int64),
        participants=part,
        has_park=has,
        park_ptr=ptr,
        park_zone=zone,
        park_p=prob,
        Upen=Upen,
        leg_row=leg_row,
        zones=st.table("land_use").index.to_numpy(np.int64),
    )
    base.timing.update(
        stage2_load=round(t1 - t0, 2), stage2_p30=round(t2 - t1, 2), stage2_p31=round(time.perf_counter() - t2, 2)
    )
    return sh, law


def level_tables(base, sh, law, leaf, level, tour_weights=None, first_stops=True):
    """One level's expected tables from the stage-2 shard of ``base`` (at a boundary, or of a complete run):
    ({table: (o, d, v)}, counts and checks of the level's inputs, the ids of the trips into the stops the level
    integrates over).  stage2: #28-#31 around the stops; stage3: each leg's last stop too, where the run kept #26's
    choice from its sample; stage4: also the first stop of a leg with two stops, where the leg is integrated
    (``base.stage4_inputs``).  ``tour_weights``: Stage 5's weights of a world (``cells.tables``); stage4 only.
    ``first_stops`` False: stage4's tables with no leg integrated at its first stop (Stage 6's law)."""
    if tour_weights is not None and level != "stage4":
        raise ValueError("a world's weights are for stage4's tables")
    if level not in LEVELS or level == "stage1":
        raise ValueError(f"not a level of the boundary after #27: {level!r}")
    none = np.zeros(0, dtype=np.int64)
    if level == "stage2":
        return DP.expected_tables(sh, DP.law_for(sh, law, "stage2"), leaf), {}, none
    samples = base.p26_samples()
    cand, p30c, p31c, zones = B.stage3_inputs(base, sh, samples)
    s3 = L.load_from(sh, cand, p30c, p31c, zones, sh.p28, B.engine_rows(base), B.coef_28(base), base.plan["skims"])
    del p30c, p31c
    info = dict(stage3_checks=s3.checks)
    last = cand["trip_id"].to_numpy(np.int64) if len(cand) else none
    if level == "stage3":
        rows = L.expansion(s3, law)
        info["rows"] = int(len(rows[0]))
        return C.tables(s3.sh, leaf, rows), info, np.sort(last)
    stops, cf, p30, p31, zones2 = B.stage4_inputs(base, s3, samples, first_stops=first_stops)
    s4 = TS.load_from(s3, stops, cf, p30, p31, zones2, B.engine_rows(base))
    del p30, p31, cf
    rows = TS.expansion(s4, law)
    info.update(stage4_checks=s4.checks, rows=int(len(rows[0])))
    first = stops.loc[~stops["failed"].to_numpy(bool), "trip_id"].to_numpy(np.int64) if len(stops) else none
    return C.tables(s4.sh, leaf, rows, tour_weights=tour_weights), info, np.sort(np.concatenate([last, first]))
