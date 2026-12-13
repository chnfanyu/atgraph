"""One shard of a complete run, as the expectation reads it.

A shard's base is the engine's run of it: the states the run saved after its phases (``atgraph.engine.run``: a after
#23, b after #27, c after #31) and the run's syncs (#24's population counts, #28's pattern order).  The steps whose
choices are integrated run again on those states with the engine's own code (``EngineBase.replay_b``, #24-#27 from
state a, #26 keeping its sample-stage probabilities; ``replay_c``, #28-#31 from state b).  Each replay must give the
run's state, table for table: the expectation is taken around the run it describes.  The probability surfaces are
read off the steps' own results or evaluated with the steps' own functions on synthetic rows:

* #26: each stop's drawn sample and the step's probabilities on it (``p26_samples``); trip 2 of a two-stop leg at
  another origin with the step's own sampling uniforms (``p26_counterfactual``);
* #28: every alternative of every tour with stops, the step's utilities and probabilities (``p28``);
* #29: the legs' law of stop durations (``Law29``): each middle trip's utility at every stop duration, with and
  without the availability row (``stop_time_duration > outbound_duration``, -999; applied with the tour's outbound
  duration on both legs, as the step applies it), and the step's own arithmetic over a leg's patterns: ActivitySim's
  order (pattern ids as strings), padded with -999 to the batch's widest leg, ``utils_to_probs``;
* #30: any trip at any origin, destination or departure (``p30``: the step's ``evaluate``);
* #31: the parking distribution of any trip if it drives (``p31``: the step itself on the trips with every
  non-driving trip set to DRIVEALONEFREE; the parking utilities read no mode).
The arithmetic of a counterfactual follows the step's.  Where the step's arithmetic depends on the rest of its batch
(the padded width of #26's and #29's choices, numpy's row sums), a counterfactual row takes the width its batch would
have had with the other rows as the run drew them: the largest of the others and its own.

Every surface is checked against the step that drew from it (``p28``'s chosen alternatives, ``law29_check``,
``p31_check``, the #30 rows in ``stage2``), and ``onehot_vs_34`` checks the tables' definition against the engine's
own matrices.  ``front`` gives the same surfaces for a run that stopped at a boundary, where nothing was drawn to
check against.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numba as nb
import numpy as np
import pandas as pd

from atgraph.engine import logit as _logit
from atgraph.engine import speed
from atgraph.engine.los import TimePeriods
from atgraph.engine.random import Channel
from atgraph.engine.run import state as S
from atgraph.engine.run import steps as T
from atgraph.engine.steps import parking_location as _m31
from atgraph.engine.steps import stop_frequency as _m24
from atgraph.engine.steps import trip_departure_choice as _m29
from atgraph.engine.steps import trip_destination as _m26
from atgraph.engine.steps import trip_mode_choice as _m30
from atgraph.engine.steps import trip_scheduling_choice as _m28
from atgraph.engine.tables import persons_merged, plain_tables, tours_merged

from . import inputs as I

PHASE_B = ("stop_frequency", "trip_purpose", "trip_destination", "trip_purpose_and_destination")
PHASE_C = ("trip_scheduling_choice", "trip_departure_choice", "trip_mode_choice", "parking_location")
DMAX = I.DMAX
PAD = -999.0


def _compiled_p30():
    from atgraph.engine.compiled import trip_mode

    return trip_mode.p30


class EngineBase:
    """One shard of an engine run as the expectation layer's base."""

    last_phase = "c"  # the run's last saved state (``front.FrontBase``: b, the level's boundary)

    def __init__(self, run_dir, shard):
        self.run_dir, self.shard = Path(run_dir), shard
        self.plan = json.loads((self.run_dir / "PLAN.json").read_text())
        self.ctx = T.Context(
            configs=tuple(self.plan["configs"]),
            data=self.plan["data"],
            skims=self.plan["skims"],
            sample_size=int(self.plan.get("sample_size", 0)),
        )
        self.ctx.results = {}
        self.ctx.population_counts = _m24.load_population_counts(str(self.run_dir / "sync" / "COUNTS.npz"))
        self.ctx.order = pd.read_parquet(self.run_dir / "sync" / "order" / f"{shard}.parquet")
        self.parents = {}  # step -> its parent state
        self.states = {}  # phase -> the run's saved state
        self.timing = {}
        self.checks = {}

    # ---------------------------------------------------------------- states and replays
    def saved(self, phase):
        if phase not in self.states:
            self.states[phase] = S.EngineState.load(self.run_dir / "shards" / self.shard / phase)
        return self.states[phase]

    def configs(self):
        return self.ctx.configs_obj()

    def skim_dict(self):
        return self.ctx.skim_dict()

    def model(self, key, factory):
        return self.ctx.model(key, factory)

    def result(self, name):
        return self.ctx.results[name]

    def parent_tables(self, step, names):
        st = self.parents[step]
        return plain_tables({t: st.table(t) for t in names})

    def _replay(self, start, names, end):
        st = self.saved(start)
        for name in names:
            self.parents[name] = st
            t0 = time.perf_counter()
            st, _ = T.run_step(self.ctx, st, name)
            self.timing[name] = round(time.perf_counter() - t0, 3)
        ref = self.saved(end)
        same = list(st.tables) == list(ref.tables) and all(
            S.content_equal(st.table(t), ref.table(t)) for t in ref.tables
        )
        self.checks[f"replay_{end}_equals_run"] = bool(same)
        if not same:
            differ = [t for t in ref.tables if t not in st.tables or not S.content_equal(st.table(t), ref.table(t))]
            raise ValueError(f"{self.shard}: the replay to {end} differs from the run's state: {differ}")
        return st

    def replay_b(self):
        """#24-#27 from state a; #26 keeps its sample-stage probabilities (no effect on its choices)."""
        m26 = self.model(("trip_destination",), lambda: _m26.Model(self.configs()))
        m26.keep_probabilities = True
        return self._replay("a", PHASE_B, "b")

    def replay_c(self):
        """#28-#31 from state b."""
        return self._replay("b", PHASE_C, "c")

    def periods(self):
        return TimePeriods.from_configs(self.configs())

    def check_periods(self):
        """The layer's period rule (``inputs``: ARC's five skim periods over 48 half-hours) must be the run's."""
        tp = self.periods()
        if (
            tuple(tp.labels) != tuple(I.PERIODS)
            or [int(x) for x in tp.periods] != [int(x) for x in I.PERIOD_BOUNDS]
            or tp.time_window // tp.period_minutes != DMAX
        ):
            raise NotImplementedError(
                "the expectation layer's period rule is ARC's (five skim periods over 48 "
                "half-hours); the run's network_los.yaml has another"
            )

    # ---------------------------------------------------------------- #28
    def p28(self):
        """Every alternative of every tour with stops in the step's order: tour_id, outbound_duration,
        main_leg_duration, inbound_duration, U, P (the step's utilities and probabilities); and the check that each
        tour's chosen alternative has the run's durations."""
        r = self.result("trip_scheduling_choice")
        out = p28_frame(r)
        if not r.batches:
            return out
        b = r.batches[0]
        sched = b.alternatives
        chosen = sched[sched[_m28.SCHEDULE_ID].isin(b.choices.to_numpy())]
        tours = self.saved("c").table("tours")
        d = tours.loc[chosen.index, [_m28.OB, _m28.MAIN, _m28.IB]].astype(np.int64).to_numpy()
        self.checks["p28_chosen_are_run_durations"] = bool(
            len(chosen) == len(b.tours) and np.array_equal(d, chosen[[_m28.OB, _m28.MAIN, _m28.IB]].to_numpy(np.int64))
        )
        return out

    # ---------------------------------------------------------------- #29
    def law29(self, side_ids):
        """#29's law of the shard (``Law29``) for the side trips ``side_ids`` (the rows of U0, in that order)."""
        U0, Upen, legs, leg_row = self.side29(side_ids)
        r = self.result("trip_departure_choice")
        leg_index = {g: i for i, g in enumerate(legs)}
        count = {g: len(r.legs[g].patterns) for g in legs if g in r.legs}
        if len(count) != len(legs):
            raise ValueError("#29: a leg with side trips has no choice in the step")
        outbound_of = {g: bool(g < 2 * _m29.MAX_TOUR_ID) for g in legs}
        width_others = np.zeros(len(legs), dtype=np.int64)
        for ob in (True, False):
            mine = [g for g in legs if outbound_of[g] == ob]
            if not mine:
                continue
            c = np.array([count[g] for g in mine])
            top = c.max()
            second = np.sort(c)[-2] if len(c) > 1 else 0
            n_top = int((c == top).sum())
            for g, cg in zip(mine, c):
                width_others[leg_index[g]] = top if (cg < top or n_top > 1) else second
        law = Law29(width_others, legs)
        return law, U0, Upen, leg_row

    def side29(self, side_ids):
        """The side trips ``side_ids`` in #29's table: their utilities at every stop duration (``side_utilities``),
        the legs they belong to (sorted leg ids) and each row's leg."""
        model = self.model(("trip_departure_choice",), lambda: _m29.Model(self.configs()))
        tables = self.parent_tables("trip_departure_choice", ("trips", "tours"))
        merged = _m29.trips_merged(model, tables, self.skim_dict())
        U0, Upen = side_utilities(model, merged, side_ids)
        side = merged.loc[side_ids]
        leg_ids = _m29.tour_leg_ids(side["tour_id"], side["outbound"])
        legs = sorted(set(int(x) for x in leg_ids))
        leg_index = {g: i for i, g in enumerate(legs)}
        leg_row = np.array([leg_index[int(g)] for g in leg_ids], dtype=np.int64)
        return U0, Upen, legs, leg_row

    def law29_check(self, law, sh):
        """Each leg at the run's durations: the patterns, utilities and probabilities of the step, bit for bit."""
        r = self.result("trip_departure_choice")
        tours = self.saved("c").table("tours")
        side = sh.side
        rows = {}
        for (t, ob), g in side.groupby(["tour_id", "outbound"], sort=False):
            rows[(int(t), bool(ob))] = g.sort_values("trip_num")["row"].to_numpy()
        same = differ = 0
        for (t, ob), rr in rows.items():
            gid = int(_m29.tour_leg_ids([t], [ob])[0])
            leg = r.legs[gid]
            d_ob = int(tours.at[t, _m28.OB])
            D = d_ob if ob else int(tours.at[t, _m28.IB])
            names, U, P = law.in_step_order(sh, rr, D, d_ob, "outbound" if ob else "inbound")
            n = len(names)
            ok = (
                list(leg.patterns) == names
                and np.array_equal(np.asarray(leg.utilities[:n]).view(np.int64), U.view(np.int64))
                and np.array_equal(np.asarray(leg.probabilities).view(np.int64), P.view(np.int64))
            )
            same += int(ok)
            differ += int(not ok)
        self.checks["law29_legs_bit_identical"] = same
        self.checks["law29_legs_differ"] = differ
        return differ == 0

    # ---------------------------------------------------------------- #30
    @speed.faster("compile", _compiled_p30)
    def p30(self, src, origin=None, destination=None, depart=None, chunk=250_000):
        """#30's probabilities (rows in order, the step's alternatives) of synthetic trips: copies of the parent
        state's trips ``src`` (trip ids) with origin, destination or departure replaced (arrays or None)."""
        model = self.model(("trip_mode_choice",), lambda: _m30.Model(self.configs()))
        tables = self.parent_tables(
            "trip_mode_choice", ("trips", "tours", "persons", "households", "land_use", "accessibility")
        )
        trips = tables["trips"]
        src = np.asarray(src, dtype=np.int64)
        n = len(src)
        P = np.empty((n, len(model.alternatives)))
        base_id = int(trips.index.max()) + 1
        for a in range(0, n, chunk):
            b = min(a + chunk, n)
            syn = trips.loc[src[a:b]].copy()
            for col, v in (("origin", origin), ("destination", destination), ("depart", depart)):
                if v is not None:
                    syn[col] = np.asarray(v[a:b]).astype(syn[col].dtype)
            syn.index = pd.Index(np.arange(base_id + a, base_id + b, dtype=np.int64), name=trips.index.name)
            tab = dict(tables, trips=syn)
            merged = _m30.choosers(model, tab)
            P[a:b] = _m30.evaluate(model, merged, tab, self.skim_dict()).probabilities
        return list(model.alternatives), P

    # ---------------------------------------------------------------- #31
    def p31(self, extra=None):
        """#31's parking distributions if the trip drives: the step on the parent state's trips (and ``extra``,
        synthetic trips on the same columns with their own ids) with every trip that does not drive set to
        DRIVEALONEFREE.  Returns (zones, {trip id: P over the zones}); a trip the preprocessor does not make eligible,
        or whose every alternative underflows, has none."""
        model = self.model(("parking_location",), lambda: _m31.Model(self.configs()))
        tables = self.parent_tables("parking_location", _m31.TABLES)
        trips = tables["trips"]
        if extra is not None and len(extra):
            trips = pd.concat([trips, extra])
        view = trips.copy()
        auto = list(model.settings["AUTO_MODES"])
        drive = view["trip_mode"].isin(auto)
        view.loc[~drive, "trip_mode"] = "DRIVEALONEFREE"
        r = _m31.run(
            model, dict(tables, trips=view), self.skim_dict(), base_seed=self.parents["parking_location"].base_seed
        )
        zones, out = None, {}
        for seg in r.segments:
            z = seg.alternatives.to_numpy(np.int64)
            if zones is None:
                zones = z
            elif not np.array_equal(zones, z):
                raise ValueError("#31: segments with different alternatives")
            P, zero = seg.simulate["probabilities"], seg.simulate["zero"]
            for i, tid in enumerate(seg.choosers.to_numpy()):
                if not zero[i]:
                    out[int(tid)] = P[i]
        return (np.zeros(0, np.int64) if zones is None else zones), out

    def p31_check(self, zones, dist):
        """The trips the step parks: their distributions in the view equal the step's own, bit for bit."""
        r = self.result("parking_location")
        same = differ = 0
        for seg in r.segments:
            P, zero = seg.simulate["probabilities"], seg.simulate["zero"]
            if not np.array_equal(seg.alternatives.to_numpy(np.int64), zones):
                differ += len(seg.choosers)
                continue
            for i, tid in enumerate(seg.choosers.to_numpy()):
                mine = dist.get(int(tid))
                ok = (
                    (mine is None)
                    if zero[i]
                    else (mine is not None and np.array_equal(mine.view(np.int64), P[i].view(np.int64)))
                )
                same += int(ok)
                differ += int(not ok)
        self.checks["p31_parked_bit_identical"] = same
        self.checks["p31_parked_differ"] = differ
        return differ == 0

    # ---------------------------------------------------------------- #26
    def p26_samples(self):
        """Each trip #26 chose (it had a sample): trip_id, trip_num, purpose, ids (the sample's zones, the step's
        order), P (the step's probabilities on them), width (the batch's padded width) and others (the widest other
        sample of the batch)."""
        r = self.result("trip_destination")
        recs = []
        for b in r.batches:
            if not len(b.kept):
                continue
            det = b.simulate
            counts = det["counts"]
            width = det["probabilities"].shape[1]
            top = counts.max()
            second = np.sort(counts)[-2] if len(counts) > 1 else 0
            n_top = int((counts == top).sum())
            ids_all = b.sample[_m26_alt(self)].to_numpy(np.int64)
            first = np.r_[0, np.cumsum(counts)[:-1]]
            for i, tid in enumerate(b.kept.to_numpy()):
                c = int(counts[i])
                recs.append(
                    dict(
                        trip_id=int(tid),
                        trip_num=int(b.trip_num),
                        purpose=b.purpose,
                        ids=ids_all[first[i] : first[i] + c],
                        P=det["probabilities"][i, :c].copy(),
                        width=int(width),
                        others=int(top if (c < top or n_top > 1) else second),
                        drawn=int(b.choices.iloc[i]),
                    )
                )
        # the columns named, so that no trip with a sample (a few households without stops) gives an empty table
        # that still has them
        return pd.DataFrame(recs, columns=["trip_id", "trip_num", "purpose", "ids", "P", "width", "others", "drawn"])

    def p26_counterfactual(self, trip2, origins, others):
        """Trip 2 of two-stop legs at other origins (#26's second wave): for each request (trip id ``trip2[i]``,
        origin ``origins[i]``, the widest other sample of its batch ``others[i]``), the sample and the step's
        probabilities on it, with the trip's own sampling uniforms (its stream from offset 0, as the step drew them)
        and the padded width max(others, own sample).  Returns lists (ids, P), None where the sample is empty."""
        model = self.model(("trip_destination",), lambda: _m26.Model(self.configs()))
        tables = self.parent_tables("trip_destination", _m26.TABLES)
        skim_dict = self.skim_dict()
        trips = tables["trips"].sort_index()
        trips["next_trip_id"] = np.roll(trips.index, -1)
        trips["next_trip_id"] = trips.next_trip_id.where(trips.trip_num < trips.trip_count, 0)
        pm = persons_merged(tables["persons"], tables["households"], tables["land_use"], tables["accessibility"])
        tours_m = tours_merged(tables["tours"], pm)[model.tours_columns]
        alternatives = _m26.tour_destination_size_terms(tables["land_use"].copy(), model.size_terms, "trip")
        size_matrix = _m26.SizeTermMatrix(alternatives)
        alternatives.index.name = model.alt_dest
        trip2 = np.asarray(trip2, dtype=np.int64)
        n = len(trip2)
        base_id = int(trips.index.max()) + 1
        syn_ids = np.arange(base_id, base_id + n, dtype=np.int64)
        nth = trips.loc[trip2].copy()
        nth["origin"] = np.asarray(origins).astype(nth["origin"].dtype)
        nth.index = pd.Index(syn_ids, name=trips.index.name)
        with _m26._expr.numexpr_threshold(model.numexpr):
            _m26._preprocess(model, nth, tables, size_matrix, skim_dict)
        # a shard of renumbered copies (Stage 6's shared legs) draws from each copy's own trip's stream
        source = getattr(self, "trip_source", None)
        sources = trip2 if source is None else np.asarray(source(trip2), dtype=np.int64)
        streams = _Streams("trips", _m26.STEP, self.parents["trip_destination"].base_seed, dict(zip(syn_ids, sources)))
        ids_out, p_out = [None] * n, [None] * n
        pos_of = pd.Series(np.arange(n), index=syn_ids)
        others = np.asarray(others, dtype=np.int64)
        for purpose, seg in nth.groupby("primary_purpose", observed=True):
            purpose = str(purpose)
            sample, _, _, _ = _m26.destination_sample(
                model, purpose, seg, alternatives, size_matrix, tables, skim_dict, streams
            )
            kept = seg[seg.index.isin(sample.index.unique())]
            if kept.empty:
                continue
            if model.mode is not None:
                with _m26._expr.numexpr_threshold(model.numexpr):
                    sample = _m26._logsums(model, purpose, kept, sample, tours_m, tables, skim_dict)
            counts = sample.groupby(level=0, sort=True).size().reindex(kept.index).to_numpy()
            width = np.maximum(others[pos_of[kept.index].to_numpy()], counts)
            for w in np.unique(width):
                ks = kept.index[width == w]
                sub_t = kept.loc[ks]
                sub_s = sample.loc[sample.index.isin(ks)]
                _, _, det = _m26.destination_simulate(
                    model, purpose, sub_t, sub_s, size_matrix, tables, skim_dict, streams, padded_count=int(w)
                )
                zs = sub_s[model.alt_dest].to_numpy(np.int64)
                first = np.r_[0, np.cumsum(det["counts"])[:-1]]
                for i, sid in enumerate(sub_t.index.to_numpy()):
                    c = int(det["counts"][i])
                    q = pos_of[sid]
                    ids_out[q] = zs[first[i] : first[i] + c]
                    p_out[q] = det["probabilities"][i, :c].copy()
        return ids_out, p_out


def p28_frame(r):
    """#28's alternatives of a step result, in the step's order: tour_id, the three durations, U and P."""
    cols = ["tour_id", "outbound_duration", "main_leg_duration", "inbound_duration", "U", "P"]
    if not r.batches:
        return pd.DataFrame(columns=cols)
    if len(r.batches) != 1:
        raise ValueError("#28: more than one batch")
    b = r.batches[0]
    det = b.simulate
    counts, U, P = det["counts"], det["utilities"], det["probabilities"]
    valid = np.arange(U.shape[1])[None, :] < counts[:, None]
    sched = b.alternatives
    if not np.array_equal(np.repeat(b.tours.to_numpy(), counts), sched.index.to_numpy()):
        raise ValueError("#28: the batch's patterns are not its tours' in order")
    return pd.DataFrame(
        {
            "tour_id": sched.index.to_numpy(np.int64),
            "outbound_duration": sched[_m28.OB].to_numpy(np.int64),
            "main_leg_duration": sched[_m28.MAIN].to_numpy(np.int64),
            "inbound_duration": sched[_m28.IB].to_numpy(np.int64),
            "U": U[valid],
            "P": P[valid],
        }
    )


def _m26_alt(base):
    return base.model(("trip_destination",), lambda: _m26.Model(base.configs())).alt_dest


class _Streams:
    """A channel whose rows draw from the streams of the rows they stand for: synthetic row ids -> source row ids,
    each synthetic row with its own offset (from zero, as its source had at the step's start)."""

    def __init__(self, name, step, base_seed, source_of):
        self._channel = Channel(name, step, base_seed)
        self._source = {int(k): int(v) for k, v in source_of.items()}
        self._offsets = {}

    def random_for_rows(self, row_ids, n=1):
        ids = [int(i) for i in np.asarray(row_ids)]
        out = np.empty((len(ids), n))
        for i, row in enumerate(ids):
            src = self._source[row]
            ch = self._channel
            ch.offsets[src] = self._offsets.get(row, 0)
            out[i] = ch.random_for_rows([src], n)[0]
            self._offsets[row] = ch.offsets[src]
        return out

    # the rows' places in their streams (``Channel``'s, for ``memo``): a row's seed is its source's

    def stream_kind(self):
        return self._channel.stream_kind()

    def stream_positions(self, row_ids):
        rows = np.asarray(row_ids, dtype=np.int64).tolist()
        seeds, _ = self._channel.stream_positions([self._source[row] for row in rows])
        return seeds, np.fromiter((self._offsets.get(row, 0) for row in rows), dtype=np.int64, count=len(rows))

    def stream_advance(self, row_ids, counts):
        for row, count in zip(np.asarray(row_ids).tolist(), np.asarray(counts).tolist()):
            if count:
                self._offsets[row] = self._offsets.get(row, 0) + count

    def stream_set(self, row_ids, offsets):
        for row, offset in zip(np.asarray(row_ids).tolist(), np.asarray(offsets).tolist()):
            if offset:
                self._offsets[row] = offset
            else:
                self._offsets.pop(row, None)


# ---------------------------------------------------------------- #29: utilities and the law


def _compiled_side_utilities():
    from . import side_trip_utilities

    return side_trip_utilities.side_utilities


@speed.faster("compile", _compiled_side_utilities)
def side_utilities(model, merged, side_ids):
    """Each side trip's #29 utility at every stop duration 0..DMAX (the step's spec of its direction, its long-table
    arithmetic: ``trip_departure_choice._long_utilities``): U0 with the availability row off (``outbound_duration`` at
    127, beyond every stop duration) and Upen with it on (-1): rows in ``side_ids`` order."""
    side_ids = np.asarray(side_ids, dtype=np.int64)
    U0 = np.empty((len(side_ids), DMAX + 1))
    Upen = np.empty((len(side_ids), DMAX + 1))
    pos = pd.Series(np.arange(len(side_ids)), index=side_ids)
    side = merged.loc[np.sort(side_ids)]
    for is_outbound, seg in side.groupby(_m29.OUTBOUND):
        direction = _m29.OUTBOUND if is_outbound else "inbound"
        spec = _m29.get_spec_for_segment(model.spec, direction)
        alts = pd.DataFrame(
            {_m29.STOP_TIME_DURATION: np.tile(np.arange(DMAX + 1), len(seg))},
            index=pd.Index(np.repeat(seg.index.to_numpy(), DMAX + 1), name=seg.index.name),
        )
        at = pos[seg.index].to_numpy()
        shared = _first_row_alone(spec) if speed.on("batch") else None
        if shared is not None:
            # only the spec's first row reads the leg's duration (the alternative is invalid when the stop is
            # longer): U0's first term is 0 * c (-0.0, which leaves the zero start +0.0) and Upen's is c, so the two
            # are the other rows accumulated from 0.0 and from c -- one evaluation of those rows, two accumulators
            rest, c = shared
            first0 = float(np.float64(0.0) + np.float64(0) * np.float64(c))
            first1 = float(np.float64(0.0) + np.float64(1) * np.float64(c))
            u0, u1 = _m29._long_utilities(rest, seg, alts, starts=(first0, first1))
            U0[at] = u0["utility"].to_numpy().reshape(len(seg), DMAX + 1)
            Upen[at] = u1["utility"].to_numpy().reshape(len(seg), DMAX + 1)
            continue
        for target, value in ((U0, 127), (Upen, -1)):
            s2 = seg.copy()
            s2[_m29.OB_DURATION] = np.asarray(value).astype(seg[_m29.OB_DURATION].dtype)
            u = _m29._long_utilities(spec, s2, alts)["utility"].to_numpy()
            target[at] = u.reshape(len(seg), DMAX + 1)
    return U0, Upen


_INVALID_ROW = "@np.where((df['stop_time_duration'] > df['outbound_duration']), 1, 0)"


def _first_row_alone(spec):
    """(the spec without its first row, the first row's coefficient) when that row is #29's invalid-alternative row
    (1 where the stop is longer than the leg, else 0) and no other row reads the leg's duration; else None."""
    exprs = list(spec.index.get_level_values(0) if isinstance(spec.index, pd.MultiIndex) else spec.index)
    if not exprs or exprs[0].strip() != _INVALID_ROW or spec.shape[1] != 1:
        return None
    if any(_m29.OB_DURATION in e for e in exprs[1:]):
        return None
    c = float(spec.iloc[0, 0])
    if not np.isfinite(c):
        return None
    return spec.iloc[1:], c


def _names(D, m):
    """A leg's pattern ids (ActivitySim's ``build_patterns``: the leg duration split into the first trip's remainder and
    the side trips' stop durations, "%0.0f" joined by "_") in the DP's order: one side trip a = 0..D; two (a, b)
    row-major with a + b <= D."""
    if m == 1:
        a = np.arange(D + 1)
        return [f"{D - x}_{x}" for x in a], a[:, None]
    aa, bb = np.nonzero((np.arange(D + 1)[:, None] + np.arange(D + 1)[None, :]) <= D)
    return [f"{D - x - y}_{x}_{y}" for x, y in zip(aa, bb)], np.stack([aa, bb], axis=1)


_BATCH_ELEMENTS = 1 << 18  # Law29.patterns_vec_batch: elements per block of rows
# ``_probs_in_place``: utilities this far below the row's maximum are raised to it before the exponentials.  Their
# exponentials, at most exp(-700) = 9.9e-305, are at or below EXP_UTIL_MIN, so the step that zeroes those zeroes them
# exactly as it zeroes the true ones (0 or subnormal): the same bits, and np.exp never takes its slow path for results
# that underflow (10 to 50 times slower per element; #29's unavailable patterns sit near -999).
_EXP_FLOOR = -700.0
assert np.exp(_EXP_FLOOR) <= _logit.EXP_UTIL_MIN


def _probs_in_place(u):
    """``logit.utils_to_probs`` (overflow protection, no zero probabilities) on a float64 array the caller owns, in
    place: the same steps on the same values (the row's maximum subtracted, exponentials, those at or below
    EXP_UTIL_MIN zeroed, the row sums, the division, NaN to PROB_MIN, the clip), without the first copy."""
    if u.dtype != np.float64 or not u.flags.c_contiguous:
        u = np.ascontiguousarray(u, dtype=np.float64)
    u -= u.max(1, keepdims=True)
    np.maximum(u, _EXP_FLOOR, out=u)  # below the floor exp is at most 9.9e-305: zeroed two steps on, as it would be
    np.exp(u, out=u)
    np.putmask(u, u <= _logit.EXP_UTIL_MIN, 0)
    s = u.sum(axis=1)
    if (s == 0.0).any():
        raise ValueError(f"{int((s == 0.0).sum())} choosers have all probabilities zero")
    if np.isinf(s).any():
        raise ValueError(f"{int(np.isinf(s).sum())} choosers have infinite exponentiated utilities")
    with np.errstate(invalid="ignore", divide="ignore"):
        np.divide(u, s.reshape(len(u), 1), out=u)
    np.putmask(u, np.isnan(u), _logit.PROB_MIN)
    np.clip(u, _logit.PROB_MIN, _logit.PROB_MAX, out=u)
    return u


@nb.njit(cache=True)
def _pick_loop(U0, Upen, width, rows, cols, refs):
    """``Law29._pick``'s gather in one pass: out[r, j] = Upen[rows[r] * width + cols[j]] if cols[j] > refs[r] else the
    same element of U0."""
    R = rows.shape[0]
    n = cols.shape[0]
    out = np.empty((R, n), U0.dtype)
    for r in range(R):
        base = rows[r] * width
        ref = refs[r]
        for j in range(n):
            c = cols[j]
            if c > ref:
                out[r, j] = Upen[base + c]
            else:
                out[r, j] = U0[base + c]
    return out


def _compiled_patterns_vec_batch():
    from . import pattern_laws

    return pattern_laws.patterns_vec_batch


class Law29:
    """#29's law of a leg's stop durations as the engine's step computes it, for any leg duration D and outbound
    duration d_ob: the side trips' utilities at their stop durations (U0, or Upen where the stop duration exceeds the
    outbound duration), summed over the leg's side trips (two terms: one rounding, in either order), in ActivitySim's
    pattern order, padded with -999 to max(the widest other leg of the batch, this leg's count), ``utils_to_probs``.
    ``sh.U0``, ``sh.Upen`` and ``sh.leg_row`` (each U0 row's leg) are the shard's; the widths the run's."""

    kind = "engine"

    def __init__(self, width_others, legs):
        self.width_others = np.asarray(width_others, dtype=np.int64)
        self.legs = legs
        self._order = {}

    def _activitysim_order(self, D, m):
        key = (D, m)
        if key not in self._order:
            names, pats = _names(D, m)
            order = np.array(sorted(range(len(names)), key=lambda i: names[i]), dtype=np.int64)
            self._order[key] = (names, pats, order)
        return self._order[key]

    def _utilities(self, sh, rows_first, rows_second, pats, ref):
        """(R, n) utilities of the patterns: rows_first (R,) the leg's first side trip, rows_second (R,) its second
        (None for one side trip)."""
        a = pats[:, 0]
        u = np.where(a[None, :] > ref, sh.Upen[rows_first][:, a], sh.U0[rows_first][:, a])
        if rows_second is not None:
            b = pats[:, 1]
            u = u + np.where(b[None, :] > ref, sh.Upen[rows_second][:, b], sh.U0[rows_second][:, b])
        return u

    def _probs(self, sh, leg, u, order):
        n = u.shape[1]
        width = max(int(self.width_others[leg]), n)
        padded = np.full((u.shape[0], width), PAD)
        padded[:, :n] = u[:, order]
        p = _logit.utils_to_probs(padded)
        return padded, p

    def in_step_order(self, sh, rows, D, d_ob, direction, mutation=None):
        """(names, utilities, probabilities) of one leg in ActivitySim's order (probabilities padded to the width)."""
        rows = np.asarray(rows, dtype=np.int64)
        ref = D if (mutation == "inbound_availability_by_inbound" and direction == "inbound") else d_ob
        names, pats, order = self._activitysim_order(int(D), len(rows))
        u = self._utilities(sh, rows[:1], rows[1:2] if len(rows) == 2 else None, pats, ref)
        padded, p = self._probs(sh, int(sh.leg_row[rows[0]]), u, order)
        return [names[i] for i in order], padded[0, : len(names)], p[0]

    def patterns(self, sh, rows, D, d_ob, direction, mutation=None):
        """(patterns as tuples, probabilities) of one leg in the DP's order (``timing.leg_patterns``)."""
        rows = np.asarray(rows, dtype=np.int64)
        if len(rows) == 0:
            return [()], np.array([1.0])
        if len(rows) > 2:
            raise ValueError("#29: a leg with more than two side trips")
        ref = D if (mutation == "inbound_availability_by_inbound" and direction == "inbound") else d_ob
        names, pats, order = self._activitysim_order(int(D), len(rows))
        u = self._utilities(sh, rows[:1], rows[1:2] if len(rows) == 2 else None, pats, ref)
        _, p = self._probs(sh, int(sh.leg_row[rows[0]]), u, order)
        P = np.empty(len(names))
        P[order] = p[0, : len(names)]
        return [tuple(int(x) for x in r) for r in pats], P

    def patterns_vec_many(self, sh, mid_rows, last_rows, keys):
        """``patterns_vec`` for several (D, d_ob) of one leg at once: [(patterns, W)] in the order of ``keys``.  Each
        key's utilities padded to its own width as ``_probs`` pads them, and the rows of all keys with the same width
        through ``utils_to_probs`` in one call: its every step works row by row (the row's maximum, exponentials,
        the row's sum along its contiguous width), so a row has the same bits stacked as alone."""
        last_rows = np.asarray(last_rows, dtype=np.int64)
        m = len(mid_rows) + 1
        R = len(last_rows)
        leg = int(sh.leg_row[last_rows[0]])
        first = None if m == 1 else np.full(R, int(mid_rows[0]), dtype=np.int64)
        prepared, groups = [], {}
        for D, ref in keys:
            names, pats, order = self._activitysim_order(int(D), m)
            u = (
                self._utilities(sh, last_rows, None, pats, ref)
                if m == 1
                else self._utilities(sh, first, last_rows, pats, ref)
            )
            n = u.shape[1]
            width = max(int(self.width_others[leg]), n)
            padded = np.full((R, width), PAD)
            padded[:, :n] = u[:, order]
            groups.setdefault(width, []).append(len(prepared))
            prepared.append((names, pats, order, padded))
        out = [None] * len(prepared)
        for members in groups.values():
            p = _logit.utils_to_probs(np.vstack([prepared[i][3] for i in members]))
            for j, i in enumerate(members):
                names, pats, order, _ = prepared[i]
                W = np.empty((R, len(names)))
                W[:, order] = p[j * R : (j + 1) * R, : len(names)]
                out[i] = (pats, W)
        return out

    def _flat(self, sh):
        """The shard's U0 and Upen as flat arrays with their row width (views, made once per shard)."""
        cache = self.__dict__.setdefault("_flats", {})
        if id(sh) not in cache:
            U0, Upen = np.ascontiguousarray(sh.U0), np.ascontiguousarray(sh.Upen)
            if len(cache) > 3:
                cache.clear()
            cache[id(sh)] = (sh, U0.reshape(-1), Upen.reshape(-1), U0.shape[1])
        return cache[id(sh)][1:]

    @staticmethod
    def _pick(flat, rows, cols, refs):
        """(R, n): Upen[row, a] where a > the row's reference duration, else U0[row, a] (``_utilities``' choice per
        element, the same values).  One compiled gather (the elements chosen as np.where chose them, no
        temporaries); with ``speed``'s batch mechanism off, np.where over two takes."""
        U0, Upen, width = flat
        if not speed.on("batch") or U0.dtype != Upen.dtype:
            idx = rows[:, None] * width + cols
            return np.where(cols > refs, Upen.take(idx), U0.take(idx))
        return _pick_loop(
            U0,
            Upen,
            int(width),
            np.ascontiguousarray(rows, dtype=np.int64).reshape(-1),
            np.ascontiguousarray(cols, dtype=np.int64).reshape(-1),
            np.ascontiguousarray(refs, dtype=np.int64).reshape(-1),
        )

    @speed.faster("compile", _compiled_patterns_vec_batch)
    def patterns_vec_batch(self, sh, requests):
        """``patterns_vec_many`` for many legs of one shard at once: [[(patterns, W)] per request,
        in the order of its keys].  The keys of all requests with the same (m, D) share one pass: the rows'
        utilities as ``_utilities`` makes them (each row with its key's reference duration), in ActivitySim's
        pattern order, padded per row to its leg's width as ``_probs`` pads them, and the rows of one width through
        ``utils_to_probs`` together.  Every step works element by element or row by row (the row's maximum,
        exponentials, the row's sum along its contiguous width), so each row has the bits it has alone."""
        out = [[None] * len(r.keys) for r in requests]
        groups = {}
        for i, r in enumerate(requests):
            last = np.asarray(r.last_rows, dtype=np.int64)
            m = len(r.mid_rows) + 1
            if m > 2:
                raise ValueError("#29: a leg with more than two side trips")
            leg = int(sh.leg_row[last[0]])
            first = int(r.mid_rows[0]) if m == 2 else -1
            for j, (D, ref) in enumerate(r.keys):
                groups.setdefault((m, int(D)), []).append((i, j, last, first, int(ref), leg))
        flat = self._flat(sh)
        for (m, D), members in groups.items():
            names, pats, order = self._activitysim_order(D, m)
            n = len(names)
            sizes = np.array([len(x[2]) for x in members], dtype=np.int64)
            rows = np.concatenate([x[2] for x in members])
            refs = np.repeat(np.array([x[4] for x in members], dtype=np.int64), sizes)
            firsts = np.repeat(np.array([x[3] for x in members], dtype=np.int64), sizes) if m == 2 else None
            legs = np.array([x[5] for x in members], dtype=np.int64)
            widths = np.repeat(np.maximum(self.width_others[legs], n), sizes)
            a = pats[order, 0][None, :]  # the utilities straight in ActivitySim's order
            b = pats[order, 1][None, :] if m == 2 else None
            W = np.empty((len(rows), n))
            step = max(1, _BATCH_ELEMENTS // n)  # blocks of rows: arrays that stay small enough to be reused
            for s0 in range(0, len(rows), step):
                sl = slice(s0, min(s0 + step, len(rows)))
                r = refs[sl, None]
                if m == 1:
                    u = self._pick(flat, rows[sl], a, r)
                else:
                    u = self._pick(flat, firsts[sl], a, r) + self._pick(flat, rows[sl], b, r)
                wd = widths[sl]
                if (wd == n).all():  # no row padded: ``_probs`` pads to the width it already has
                    P = _probs_in_place(u)
                else:
                    P = np.empty((len(u), n))
                    for width in np.unique(wd).tolist():
                        sel = np.flatnonzero(wd == width)
                        padded = np.full((len(sel), width), PAD)
                        padded[:, :n] = u[sel]
                        P[sel] = _probs_in_place(padded)[:, :n]
                W[sl][:, order] = P
            at = np.r_[0, np.cumsum(sizes)]
            for k, x in enumerate(members):
                out[x[0]][x[1]] = (pats, W[at[k] : at[k + 1]])
        return out

    def patterns_vec(self, sh, mid_rows, last_rows, D, d_ob, direction):
        """One leg for every candidate row of its last side trip at once: (patterns (n, m), W (R, n)) in the DP's
        order; ``mid_rows`` the leg's other side trips (0 or 1 rows)."""
        last_rows = np.asarray(last_rows, dtype=np.int64)
        m = len(mid_rows) + 1
        names, pats, order = self._activitysim_order(int(D), m)
        if m == 1:
            u = self._utilities(sh, last_rows, None, pats, d_ob)
        else:
            first = np.full(len(last_rows), int(mid_rows[0]), dtype=np.int64)
            u = self._utilities(sh, first, last_rows, pats, d_ob)
        _, p = self._probs(sh, int(sh.leg_row[last_rows[0]]), u, order)
        W = np.empty((len(last_rows), len(names)))
        W[:, order] = p[:, : len(names)]
        return pats, W


# ---------------------------------------------------------------- stage 2's shard


def periods_rule(base):
    """(labels, bounds {label: (first, last) departure}, representative {label: a departure inside}) of the skim
    periods (``network_los.yaml``: right-closed bins)."""
    tp = base.periods()
    labels = list(tp.labels)
    bounds = {lab: (int(tp.periods[i]) + 1, int(tp.periods[i + 1])) for i, lab in enumerate(labels)}
    rep = {lab: (lo + hi) // 2 for lab, (lo, hi) in bounds.items()}
    return labels, bounds, rep


def stage2(base):
    """The stage-2 shard (``inputs.Shard``) on the engine's run, with the #29 law and the checks of each surface
    against the step that drew from it.  Needs ``replay_c`` done (and ``replay_b`` for later stages)."""
    t0 = time.perf_counter()
    base.check_periods()
    b_state, c_state = base.saved("b"), base.saved("c")
    tours = b_state.table("tours")[
        ["start", "end", "duration", "number_of_participants", "tour_type", "tour_category", "destination", "tour_mode"]
    ].copy()
    trips = b_state.table("trips")[
        ["tour_id", "outbound", "trip_num", "trip_count", "origin", "destination", "purpose"]
    ].copy()
    trips["outbound"] = trips["outbound"].astype(bool)
    after = c_state.table("trips")
    if not after.index.equals(trips.index):
        raise ValueError("trips of the states after 27 and after 31 differ")
    depart = after["depart"].to_numpy(np.int64)
    durations = c_state.table("tours")[["outbound_duration", "main_leg_duration", "inbound_duration"]]
    p28 = base.p28()
    # side trips (middle trips) and #29
    side = trips[(trips.trip_num != 1) & (trips.trip_num != trips.trip_count)].copy()
    side = side.sort_values(["tour_id", "outbound", "trip_num"])
    side["row"] = np.arange(len(side))
    law, U0, Upen, leg_row = base.law29(side.index.to_numpy())
    model29 = base.model(("trip_departure_choice",), lambda: _m29.Model(base.configs()))
    merged29 = _m29.trips_merged(
        model29, base.parent_tables("trip_departure_choice", ("trips", "tours")), base.skim_dict()
    )
    side["fft"] = merged29.loc[side.index, "tripFFT"].to_numpy(np.float64) if "tripFFT" in merged29 else np.nan
    spec29 = model29.spec
    avail = {d: float(spec29[d].iloc[0]) for d in ("outbound", "inbound")}
    t1 = time.perf_counter()
    # #30 at every reachable period
    labels, bounds, rep = periods_rule(base)
    n = len(trips)
    ob = trips.outbound.to_numpy()
    num, cnt = trips.trip_num.to_numpy(), trips.trip_count.to_numpy()
    variable = (cnt >= 2) & ~(ob & (num == 1)) & ~(~ob & (num == cnt))
    start = tours["start"].reindex(trips.tour_id).to_numpy()
    end = tours["end"].reindex(trips.tour_id).to_numpy()
    src, kk, dep = [], [], []
    for k, lab in enumerate(labels):
        lo, hi = bounds[lab]
        reach = np.flatnonzero(variable & (start <= hi) & (end >= lo))
        src.append(reach)
        kk.append(np.full(len(reach), k))
        dep.append(np.full(len(reach), rep[lab]))
    src, kk, dep = np.concatenate(src), np.concatenate(kk), np.concatenate(dep)
    alternatives, Pv = base.p30(trips.index.to_numpy()[src], depart=dep)
    r30 = base.result("trip_mode_choice")
    if list(r30.evaluation.alternatives) != alternatives:
        raise ValueError("#30: the step's alternatives differ from the model's")
    P30 = np.full((n, len(labels), len(alternatives)), np.nan)
    P30[src, kk] = Pv
    rk = I.period_index(depart)
    Pstep = r30.evaluation.probabilities
    if not base.parent_tables("trip_mode_choice", ("trips",))["trips"].index.equals(trips.index):
        raise ValueError("#30's trips are not the shard's in order")
    both = ~np.isnan(P30[np.arange(n), rk, 0])
    probe = P30[np.arange(n)[both], rk[both]]
    base.checks["p30_vs_step_rows"] = int(both.sum())
    base.checks["p30_vs_step_bit_identical"] = bool(np.array_equal(probe.view(np.int64), Pstep[both].view(np.int64)))
    P30[np.arange(n), rk] = Pstep
    t2 = time.perf_counter()
    # #31: every trip's distribution if it drives
    zones, dist = base.p31()
    base.p31_check(zones, dist)
    has, ptr, zone, prob = parking_options(trips.index, zones, dist)
    part = trips.tour_id.map(tours.number_of_participants).to_numpy(np.int64)
    sh = I.Shard(
        tours=tours,
        durations=durations,
        trips=trips,
        depart=depart,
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
        p30_vs_step=dict(compared=int(both.sum())),
        Upen=Upen,
        leg_row=leg_row,
        zones=b_state.table("land_use").index.to_numpy(np.int64),
    )
    base.law29_check(law, sh)
    base.timing.update(
        stage2_load=round(t1 - t0, 2), stage2_p30=round(t2 - t1, 2), stage2_p31=round(time.perf_counter() - t2, 2)
    )
    return sh, law


def parking_options(index, zones, dist):
    """#31's distributions (``EngineBase.p31``) as the shard's parking options: (has, ptr, zone, p) over the trips
    ``index`` in order, each trip's zones with p > 0 in the step's order; ``has``: the trip has an option."""
    n = len(index)
    opts = [None] * n
    pos_of = pd.Series(np.arange(n), index=index)
    for tid, P in dist.items():
        opts[pos_of[tid]] = (zones[P > 0], P[P > 0])
    count = np.array([0 if o is None else len(o[0]) for o in opts], dtype=np.int64)
    ptr = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(count, out=ptr[1:])
    zone = np.concatenate([o[0] for o in opts if o is not None] or [np.zeros(0, np.int64)]).astype(np.int64)
    prob = np.concatenate([o[1] for o in opts if o is not None] or [np.zeros(0)]).astype(np.float64)
    return count > 0, ptr, zone, prob


# ---------------------------------------------------------------- side trips at other stops; #28's coefficient


def engine_rows(base):
    """The engine base's #29 rows of side trips at other stops (``u_rows`` of ``laststop.load_from`` and
    ``twostop.load_from``): copies of the trips with the origin and destination given, the step's preprocessor run on
    them (its tripFFT reads the pair), their utilities at every stop duration -> (U0 rows, Upen rows)."""
    model = base.model(("trip_departure_choice",), lambda: _m29.Model(base.configs()))
    tables = base.parent_tables("trip_departure_choice", ("trips", "tours"))
    trips = tables["trips"]
    base_id = int(trips.index.max()) + 1

    def u_rows(tids, origins, destinations):
        tids = np.asarray(tids, dtype=np.int64)
        syn = trips.loc[tids].copy()
        syn["origin"] = np.asarray(origins).astype(syn["origin"].dtype)
        syn["destination"] = np.asarray(destinations).astype(syn["destination"].dtype)
        ids = np.arange(base_id, base_id + len(tids), dtype=np.int64)
        syn.index = pd.Index(ids, name=trips.index.name)
        merged = _m29.trips_merged(model, {"trips": syn, "tours": tables["tours"]}, base.skim_dict())
        return side_utilities(model, merged, ids)

    return u_rows


def coef_28(base):
    """The coefficient of #28's one spec row that reads main_leg_fft (times main_leg_duration): stage 3's adjusted
    formula U(a | stops) = U(a) + c * main(a) * (fft(stops) - fft(drawn))."""
    model = base.model(("trip_scheduling_choice",), lambda: _m28.Model(base.configs()))
    spec = model.spec
    rows = [i for i, e in enumerate(spec.index.astype(str)) if "main_leg_fft" in e]
    if len(rows) != 1 or "main_leg_duration" not in str(spec.index[rows[0]]):
        raise ValueError(f"#28: not one spec row main_leg_fft x main_leg_duration: {list(spec.index[rows])}")
    return float(spec.iloc[rows[0], 0])


# ---------------------------------------------------------------- trips at the periods they can reach


def expand_periods(base, sh, src_pos):
    """Trips at real positions ``src_pos`` (repeats allowed) at every period they can depart in: a trip whose
    departure #28 or #29 can move (a leg with stops, not the outbound first trip, not the inbound last) at every period
    its tour's window overlaps, at the period's representative departure (#30 reads a departure only through its
    period: ``stage2``'s check); another at its own departure.  Returns (index into src_pos, period, departure)."""
    labels, bounds, rep = periods_rule(base)
    src_pos = np.asarray(src_pos, dtype=np.int64)
    ob, num, cnt = sh.outbound[src_pos], sh.trip_num[src_pos], sh.trip_count[src_pos]
    t = sh.tour[src_pos]
    start = sh.tours["start"].reindex(t).to_numpy()
    end = sh.tours["end"].reindex(t).to_numpy()
    own = sh.depart[src_pos]
    variable = (cnt >= 2) & ~(ob & (num == 1)) & ~(~ob & (num == cnt))
    idx, kk, dep = [], [], []
    for k, lab in enumerate(labels):
        lo, hi = bounds[lab]
        r = np.flatnonzero(variable & (start <= hi) & (end >= lo))
        idx.append(r)
        kk.append(np.full(len(r), k))
        dep.append(np.full(len(r), rep[lab]))
    fixed = np.flatnonzero(~variable)
    idx.append(fixed)
    kk.append(I.period_index(own[fixed]))
    dep.append(own[fixed])
    return np.concatenate(idx), np.concatenate(kk).astype(np.int64), np.concatenate(dep).astype(np.int64)


def _p30_rows(base, sh, src_pos, origin, destination):
    """#30 of synthetic trips (copies of the real trips at ``src_pos`` with ``origin`` / ``destination``) at every
    period each can reach: (index into src_pos, period labels, P rows)."""
    labels = periods_rule(base)[0]
    idx, kk, dep = expand_periods(base, sh, src_pos)
    tid = sh.trips.index.to_numpy()[np.asarray(src_pos)[idx]]
    _, P = base.p30(tid, origin=np.asarray(origin)[idx], destination=np.asarray(destination)[idx], depart=dep)
    return idx, np.asarray(labels, dtype=object)[kk], P


def _p31_rows(base, sh, src_pos, origin, destination):
    """#31 of synthetic trips (as ``_p30_rows``) if they drive: (zones, list of P or None per row)."""
    tables = base.parent_tables("parking_location", ("trips",))
    trips = tables["trips"]
    src_ids = sh.trips.index.to_numpy()[np.asarray(src_pos)]
    syn = trips.loc[src_ids].copy()
    syn["origin"] = np.asarray(origin).astype(syn["origin"].dtype)
    syn["destination"] = np.asarray(destination).astype(syn["destination"].dtype)
    base_id = int(trips.index.max()) + 1
    ids = np.arange(base_id, base_id + len(syn), dtype=np.int64)
    syn.index = pd.Index(ids, name=trips.index.name)
    zones, dist = base.p31(extra=syn)
    return zones, [dist.get(int(i)) for i in ids]


# ---------------------------------------------------------------- stage 3's inputs


def stage3_inputs(base, sh, samples):
    """Stage 3's inputs on the engine's run (``laststop.load_from``): (cand, p30c, p31c, alts31).  A last stop's
    candidates are #26's drawn sample of the trip into it and the step's probabilities on it, where the run kept #26's
    choice (a trip #26 failed and #27 chose again has none: a point mass on its stop); #30 and #31 of the trip into
    the stop (destination j) and of the trip out of it (origin j) at every candidate j, at every period each can
    reach."""
    trips = sh.trips
    n = len(trips)
    is_last = (sh.trip_count >= 2) & (sh.trip_num == sh.trip_count - 1)
    stop_pos = np.flatnonzero(is_last)
    smp = samples.set_index("trip_id")
    b_dest = trips["destination"]
    recs = []
    if smp.index.is_unique:  # each stop's sample by its row in the samples' arrays (a pandas .loc per stop otherwise)
        tid_all, dest_all = trips.index.to_numpy(), b_dest.to_numpy()
        at = smp.index.get_indexer(tid_all[stop_pos])
        ids_col, p_col, drawn_col = smp["ids"].to_numpy(), smp["P"].to_numpy(), smp["drawn"].to_numpy()
        for p, a in zip(stop_pos.tolist(), at.tolist()):
            if a < 0:
                continue
            d = int(dest_all[p])
            ids = ids_col[a]
            if int(drawn_col[a]) != d or (np.asarray(ids) == d).sum() != 1:
                continue
            recs.append(
                dict(trip_id=int(tid_all[p]), ids=np.asarray(ids, np.int64), P=np.asarray(p_col[a], np.float64))
            )
    else:  # a trip id with two samples: the stops' .loc as before (its own error where such a trip ends at a stop)
        for p in stop_pos:
            tid = int(trips.index[p])
            if tid not in smp.index:
                continue
            row = smp.loc[tid]
            if int(row.drawn) != int(b_dest.iloc[p]) or (np.asarray(row.ids) == int(b_dest.iloc[p])).sum() != 1:
                continue
            recs.append(dict(trip_id=tid, ids=np.asarray(row.ids, np.int64), P=np.asarray(row.P, np.float64)))
    cand = pd.DataFrame(recs)
    base.checks["stage3_stops"] = int(len(stop_pos))
    base.checks["stage3_stops_with_candidates"] = int(len(cand))
    if cand.empty:  # no last stop with candidates (a small shard, or a Stage 5 world on a few households)
        base.checks["stage3_p30c_rows"] = base.checks["stage3_p31c_rows"] = 0
        none, objects = np.zeros(0, dtype=np.int64), np.zeros(0, dtype=object)
        return (
            pd.DataFrame(dict(trip_id=none, ids=objects, P=objects)),
            pd.DataFrame(dict(stop=none, rank=none, side=objects, period=objects, P=objects)),
            pd.DataFrame(dict(stop=none, rank=none, side=objects, P=objects)),
            none,
        )
    pos_of = pd.Series(np.arange(n), index=trips.index)
    sp = pos_of[cand.trip_id].to_numpy()
    counts = np.array([len(a) for a in cand.ids])
    rank = np.concatenate([np.arange(c) for c in counts])
    stop_tid = np.repeat(cand.trip_id.to_numpy(), counts)
    zone = np.concatenate(list(cand.ids))
    in_pos = np.repeat(sp, counts)
    out_pos = in_pos + 1
    # #30: in rows then out rows
    src = np.r_[in_pos, out_pos]
    org = np.r_[sh.origin[in_pos], zone]
    dst = np.r_[zone, sh.dest[out_pos]]
    side = np.r_[np.full(len(in_pos), "in", dtype=object), np.full(len(out_pos), "out", dtype=object)]
    idx, per, P = _p30_rows(base, sh, src, org, dst)
    p30c = pd.DataFrame(
        {
            "stop": np.r_[stop_tid, stop_tid][idx],
            "rank": np.r_[rank, rank][idx],
            "side": side[idx],
            "period": per,
            "P": list(P),
        }
    )
    # #31
    zones, dist = _p31_rows(base, sh, src, org, dst)
    keep = [i for i, d in enumerate(dist) if d is not None]
    p31c = pd.DataFrame(
        {
            "stop": np.r_[stop_tid, stop_tid][keep],
            "rank": np.r_[rank, rank][keep],
            "side": side[keep],
            "P": [dist[i] for i in keep],
        }
    )
    base.checks["stage3_p30c_rows"] = int(len(p30c))
    base.checks["stage3_p31c_rows"] = int(len(p31c))
    return cand, p30c, p31c, zones


# ---------------------------------------------------------------- stage 4's inputs


def stage4_inputs(base, s3, samples, first_stops=True):
    """Stage 4's inputs on the engine's run (``twostop.load_from``): (stops, cf, p30, p31).  Legs with two stops whose
    two stops #26 drew and the run kept; the first stop's candidates (its drawn sample and the step's probabilities);
    trip 2 at every candidate z1 with the step's own sampling uniforms (``p26_counterfactual``); #30 and #31 of trip 1
    into z1, trip 2 from z1 to each z2 of its sample at z1, and trip 3 out of each such z2 that is not in the drawn
    sample (stage 3 has those), at every period each can reach.

    A leg whose trip 2 has, at some candidate z1, an empty sample or a sample whose choice probabilities are all zero
    is not integrated: ActivitySim fails trip 2 there and #27 draws the tour's purposes and destinations again, a law
    that is not integrated here.  Such a leg stays at stage 3 (its first stop as drawn; ``failed`` in the stops, no
    counterfactual rows).  Whether a leg stays depends on its first stop's sample and on trip 2's own uniforms, never on
    the first stop drawn, so the tables remain an exact conditional expectation of ActivitySim's.

    ``first_stops`` False: no leg is integrated at its first stop (Stage 6's law:
    every leg's last stop integrated, the stops before it as drawn): given no sample, the function finds no leg and
    returns its own empty inputs -- the branch of a shard without two-stop legs -- and ``twostop.load_from`` holds stage
    3's law in stage 4's form."""
    if not first_stops:
        out = stage4_inputs(base, s3, samples.iloc[:0])
        if len(out[0]) or base.checks.get("stage4_legs_integrated"):
            raise AssertionError("stage4_inputs: a two-stop leg was integrated at its first stop")
        return out
    sh = s3.sh
    trips = sh.trips
    n = s3.n
    smp = samples.set_index("trip_id")
    b_dest = trips["destination"].to_numpy()
    tid = trips.index.to_numpy()
    first_pos = np.flatnonzero((sh.trip_count[:n] == 3) & (sh.trip_num[:n] == 1))

    def kept(p):
        t = int(tid[p])
        return (
            t in smp.index
            and int(smp.at[t, "drawn"]) == int(b_dest[p])
            and (np.asarray(smp.at[t, "ids"]) == int(b_dest[p])).sum() == 1
        )

    legs = [
        p
        for p in first_pos
        if kept(p)
        and kept(p + 1)
        and (p + 1) in s3.stop_of
        and len(s3.ids[s3.stop_of[p + 1]]) == len(smp.at[int(tid[p + 1]), "ids"])
    ]
    base.checks["stage4_two_stop_legs"] = int(len(first_pos))
    base.checks["stage4_legs_integrated"] = int(len(legs))
    if not legs:  # no leg to integrate (a small shard, or a Stage 5 world on a few households): stage 3's law
        for name in (
            "counterfactual_samples",
            "counterfactual_empty",
            "counterfactual_zero_rows",
            "legs_failure_path",
            "counterfactual_failed_integrated",
            "p30_rows",
            "p31_rows",
        ):
            base.checks[f"stage4_{name}"] = 0
        base.checks["stage4_failure_path_trips"] = []
        base.checks["stage4_counterfactual_max_dsum"] = base.checks["stage4_first_max_dsum"] = 0.0
        none, objects = np.zeros(0, dtype=np.int64), np.zeros(0, dtype=object)
        return (
            pd.DataFrame(dict(trip_id=none, kind=objects, ids=objects, P=objects, failed=np.zeros(0, dtype=bool))),
            pd.DataFrame(dict(trip_id=none, origin=none, ids=objects, P=objects)),
            pd.DataFrame(dict(leg=none, kind=none, z1=none, z2=none, period=objects, P=objects)),
            pd.DataFrame(dict(leg=none, kind=none, z1=none, z2=none, P=objects)),
            none,
        )
    stops = pd.DataFrame(
        dict(
            trip_id=[int(tid[p]) for p in legs],
            kind="first",
            ids=[np.asarray(smp.at[int(tid[p]), "ids"], np.int64) for p in legs],
            P=[np.asarray(smp.at[int(tid[p]), "P"], np.float64) for p in legs],
        )
    )
    # counterfactual samples of trip 2 at every z1
    req_t2, req_z1, req_others = [], [], []
    for p, ids1 in zip(legs, stops.ids):
        t2 = int(tid[p + 1])
        for z1 in ids1:
            req_t2.append(t2)
            req_z1.append(int(z1))
            req_others.append(int(smp.at[t2, "others"]))
    t0 = time.perf_counter()
    ids_cf, p_cf = base.p26_counterfactual(req_t2, req_z1, req_others)
    base.timing["stage4_counterfactual"] = round(time.perf_counter() - t0, 2)
    empty = [i for i, x in enumerate(ids_cf) if x is None]
    zero = [i for i, (x, q) in enumerate(zip(ids_cf, p_cf)) if x is not None and not np.asarray(q).sum() > 0]
    base.checks["stage4_counterfactual_samples"] = len(ids_cf)
    base.checks["stage4_counterfactual_empty"] = len(empty)
    base.checks["stage4_counterfactual_zero_rows"] = len(zero)
    fail = {req_t2[i] for i in empty + zero}  # trip 2 of the legs that stay at stage 3
    stops["failed"] = [int(tid[p + 1]) in fail for p in legs]
    keep = np.array([t not in fail for t in req_t2], dtype=bool)
    cf = pd.DataFrame(dict(trip_id=req_t2, origin=req_z1, ids=ids_cf, P=p_cf))[keep].reset_index(drop=True)
    base.checks["stage4_legs_failure_path"] = len(fail)
    base.checks["stage4_failure_path_trips"] = sorted(int(t) for t in fail)[:50]
    base.checks["stage4_legs_integrated"] = int(len(legs) - len(fail))
    base.checks["stage4_counterfactual_failed_integrated"] = int(
        sum(x is None or not np.asarray(q).sum() > 0 for x, q in zip(cf.ids, cf.P))
    )
    base.checks["stage4_counterfactual_max_dsum"] = max(
        (abs(float(np.asarray(q).sum()) - 1.0) for q in cf.P if q is not None), default=0.0
    )
    base.checks["stage4_first_max_dsum"] = max((abs(float(np.asarray(q).sum()) - 1.0) for q in stops.P), default=0.0)
    # the new rows of #30 and #31: (leg, kind, z1, z2) as twostop.load_from asks for them
    keys, src, org, dst = [], [], [], []
    for p, ids1, failed in zip(legs, stops.ids, stops.failed):
        if failed:
            continue
        t2 = int(tid[p + 1])
        k = s3.stop_of[p + 1]
        drawn_set = set(int(z) for z in s3.ids[k])
        d1 = int(b_dest[p])
        g = cf[cf.trip_id == t2]
        at = {int(o): np.asarray(i, np.int64) for o, i in zip(g.origin, g.ids)}
        end = int(sh.dest[p + 2])
        shared3 = set()
        for z1 in ids1:
            z1 = int(z1)
            if z1 == d1:
                continue
            keys.append((t2, 1, z1, -1))
            src.append(p)
            org.append(int(sh.origin[p]))
            dst.append(z1)
            for z2 in at[z1]:
                z2 = int(z2)
                keys.append((t2, 2, z1, z2))
                src.append(p + 1)
                org.append(z1)
                dst.append(z2)
                if z2 not in drawn_set and z2 not in shared3:
                    shared3.add(z2)
                    keys.append((t2, 3, -1, z2))
                    src.append(p + 2)
                    org.append(z2)
                    dst.append(end)
    keys = np.asarray(keys, dtype=np.int64).reshape(-1, 4)
    src = np.asarray(src, dtype=np.int64)
    t0 = time.perf_counter()
    idx, per, P = _p30_rows(base, sh, src, org, dst)
    base.timing["stage4_p30"] = round(time.perf_counter() - t0, 2)
    p30 = pd.DataFrame(
        {"leg": keys[idx, 0], "kind": keys[idx, 1], "z1": keys[idx, 2], "z2": keys[idx, 3], "period": per, "P": list(P)}
    )
    t0 = time.perf_counter()
    zones, dist = _p31_rows(base, sh, src, org, dst)
    base.timing["stage4_p31"] = round(time.perf_counter() - t0, 2)
    keep = [i for i, d in enumerate(dist) if d is not None]
    p31 = pd.DataFrame(
        {
            "leg": keys[keep, 0],
            "kind": keys[keep, 1],
            "z1": keys[keep, 2],
            "z2": keys[keep, 3],
            "P": [dist[i] for i in keep],
        }
    )
    base.checks["stage4_p30_rows"] = int(len(p30))
    base.checks["stage4_p31_rows"] = int(len(p31))
    return stops, cf, p30, p31, zones


# ---------------------------------------------------------------- the shard's #34 sums (the one-hot test)


def shard_matrices(base):
    """The engine's #34 sums of the shard's run (``write_trip_matrices``: annotate, project parking, group sums; the
    fields before the division by the sample rate): {data field: Series over (origin, destination)}."""
    from atgraph.engine.steps import write_trip_matrices as m34

    model = m34.Model(base.configs())
    st = base.saved("c")
    tables = {t: st.table(t) for t in st.tables}
    df = m34.annotate_trips(model, tables, base.skim_dict())
    if model.parking is not None and model.parking[0] in df:
        df = m34.project_parking(df, *model.parking)
    agg = m34.aggregate(df, model.hh_weight_col)
    return model, agg


def one_hot(sh, base):
    """The shard with every trip's drawn mode at its drawn period (P30 one-hot) and its drawn parking zone (a point
    mass; none where it did not park): the DP at the drawn departures gives #34's sums."""
    import dataclasses

    c = base.saved("c").table("trips")
    mode = c["trip_mode"].astype(str).to_numpy()
    k = I.period_index(sh.depart)
    n = len(sh.tour)
    P30 = np.full(sh.P30.shape, np.nan)
    P30[np.arange(n), k] = 0.0
    col = np.array([sh.alternatives.index(m) for m in mode])
    P30[np.arange(n), k, col] = 1.0
    model31 = base.model(("parking_location",), lambda: _m31.Model(base.configs()))
    pz = c[model31.alt_dest].to_numpy(np.int64)
    has = pz > 0
    ptr = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(has.astype(np.int64), out=ptr[1:])
    return dataclasses.replace(
        sh, P30=P30, has_park=has, park_ptr=ptr, park_zone=pz[has].astype(np.int64), park_p=np.ones(int(has.sum()))
    )


# ---------------------------------------------------------------- the leaf; saved inputs; a shard from them


def _kept_leaf_for():
    from . import kept

    return kept.leaf_for


@speed.faster("share", _kept_leaf_for)
def leaf_for(base):
    """The tables of the run (``leaf.Leaf.from_engine``: read off the engine's #34)."""
    from .leaf import Leaf

    model = base.model(("trip_mode_choice",), lambda: _m30.Model(base.configs()))
    return Leaf.from_engine(
        base.configs(),
        base.skim_dict(),
        base.saved(base.last_phase).table("land_use"),
        list(model.alternatives),
        I.period_index,
    )


def onehot_vs_34(tabs, model34, agg, zones):
    """The DP's one-hot tables (``one_hot``) against #34's sums of the shard (``shard_matrices``): every table's cells
    (#34's nonzero ones) and values, the largest relative difference; ok within 1e-12.  ``zones``: the land use's
    ids in its order (the shard's ``zones``)."""
    from .cells import zone_positions

    fields = {
        t["name"]: t["data_field"] for m in model34.matrices if not m.get("is_tap") for t in m.get("tables") or []
    }
    Z = len(zones)
    o = zone_positions(zones, agg.index.get_level_values("origin").to_numpy(np.int64))
    d = zone_positions(zones, agg.index.get_level_values("destination").to_numpy(np.int64))
    key = o * Z + d
    worst, cells_same, tables, differ = 0.0, True, 0, []
    for name, field in fields.items():
        v = agg[field].to_numpy(np.float64)
        nz = v != 0
        ref_k, ref_v = key[nz], v[nz]
        srt = np.argsort(ref_k)
        ref_k, ref_v = ref_k[srt], ref_v[srt]
        if name not in tabs:
            if len(ref_k):
                cells_same = False
                differ.append(name)
            continue
        tables += 1
        mk = np.asarray(tabs[name][0], np.int64) * Z + np.asarray(tabs[name][1], np.int64)
        mv = np.asarray(tabs[name][2], np.float64)
        if not np.array_equal(mk, ref_k):
            cells_same = False
            differ.append(name)
            continue
        den = np.maximum(np.abs(mv), np.abs(ref_v))
        worst = max(worst, float((np.abs(mv - ref_v) / np.where(den > 0, den, 1.0)).max(initial=0.0)))
    return dict(
        tables=tables,
        cells_same=cells_same,
        differing=differ[:10],
        max_rel=worst,
        ok=bool(cells_same and worst <= 1e-12),
    )
