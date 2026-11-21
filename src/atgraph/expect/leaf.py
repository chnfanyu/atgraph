"""What the trip matrices count: step 34 (``write_trip_matrices``) as the engine computes it.

#34 sums, per (origin, destination), the data fields its preprocessor computes on every trip (in the example model
one field per mode and period, ``(trip_mode == M) & is_P) * tour_participants [/ OCC]``), with the origins and
destinations replaced by the parking zones (``project_parking``: an auto trip's origin is the previous trip's
parking zone).  The expected tables are the expected values of those sums, so the computation needs, per table, the
mode, the departures it counts and the weight of a trip.  ``Leaf.from_engine`` reads them off the engine's own #34:
its preprocessor is evaluated on one synthetic trip per (mode, departure, participants), and each field's values give
  * the departures a table counts, as the skim periods they cover.  A table must count whole skim periods, because
    departures are integrated by period.  The example's EV field counts every departure
    (``(depart >= first) | (depart <= last)``) and is read as it evaluates;
  * the weight: participants, divided by one of the preprocessor's constants for the shared modes (the same
    division, so the same bits);
and the modes #34 projects parking for (``parking_location_choice.yaml``'s AUTO_MODES).  A field that does not have
this form (another mode's trips, a weight that is not participants over a constant) is an error.
``base.onehot_vs_34`` checks the reading on a complete run: every trip's drawn mode, parking zone and departure as
point masses must give the engine's #34 sums of the shard.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Leaf:
    PERIODS: tuple  # the tables' period labels, in the matrix files' order
    MATRIX_MODES: tuple  # #30's modes with tables, in #30's order
    AUTO: tuple  # the modes #34 projects parking for
    OCC: dict  # mode -> the constant its participants are divided by
    covers: dict  # table period -> tuple of skim-period indices whose departures it counts
    departures: tuple  # the departures read (the time window's periods)
    flags: dict  # table period -> tuple of bools over ``departures``

    def period_flags(self, depart):
        """{period: bool array}: whether each departure counts in the period's tables (#34's flags)."""
        d = np.asarray(depart, dtype=np.int64)
        lo = self.departures[0]
        out = {}
        for p in self.PERIODS:
            f = np.asarray(self.flags[p], dtype=bool)
            idx = d - lo
            if (idx < 0).any() or (idx >= len(f)).any():
                raise ValueError("period_flags: a departure outside the time window")
            out[p] = f[idx]
        return out

    def covers_matrix(self, skim_labels):
        """(table periods x skim periods) bool: table period p counts departures of skim period k."""
        m = np.zeros((len(self.PERIODS), len(skim_labels)), dtype=bool)
        for i, p in enumerate(self.PERIODS):
            m[i, list(self.covers[p])] = True
        return m

    @classmethod
    def from_engine(cls, configs, skim_dict, land_use, modes, period_index):
        """Read the tables off the engine's #34: ``modes`` are #30's alternatives, ``period_index`` maps departures to
        skim-period indices (``inputs.period_index``)."""
        from atgraph.engine.steps import write_trip_matrices as m34

        model = m34.Model(configs)
        if model.parking is None:
            raise ValueError("the run has no parking_location step: the expected tables assume one")
        auto = tuple(model.parking[1])
        tables = []
        for matrix in model.matrices:
            if matrix.get("is_tap"):
                continue
            for t in matrix.get("tables") or []:
                tables.append((t["name"], t["data_field"]))
        periods, by_name = [], {}
        for name, field in tables:
            mode = next((m for m in sorted(modes, key=len, reverse=True) if name.startswith(m + "_")), None)
            if mode is None:
                raise ValueError(f"#34 table {name}: no mode of #30 is its prefix")
            per = name[len(mode) + 1 :]
            if per not in periods:
                periods.append(per)
            by_name[name] = (mode, per, field)
        n_dep = model.periods.time_window // model.periods.period_minutes
        departures = tuple(range(1, n_dep + 1))
        zone = int(land_use.index[0])
        parts = (1, 2, 3)
        rows = [(m, d, p) for m in modes for d in departures for p in parts]
        trips = pd.DataFrame(
            dict(
                trip_mode=[r[0] for r in rows],
                depart=np.array([r[1] for r in rows], np.int64),
                tour_id=np.array([r[2] for r in rows], np.int64),
                household_id=np.ones(len(rows), np.int64),
                person_id=np.ones(len(rows), np.int64),
                origin=np.full(len(rows), zone, np.int64),
                destination=np.full(len(rows), zone, np.int64),
            ),
            index=pd.Index(np.arange(1, len(rows) + 1, dtype=np.int64), name="trip_id"),
        )
        tours = pd.DataFrame(
            dict(number_of_participants=np.array(parts, np.int64)),
            index=pd.Index(np.array(parts, np.int64), name="tour_id"),
        )
        households = pd.DataFrame({model.hh_weight_col: [1.0]}, index=pd.Index([1], name="household_id"))
        df = m34.annotate_trips(
            model, {"trips": trips, "tours": tours, "households": households, "land_use": land_use}, skim_dict
        )
        mode_of, dep_of, part_of = (np.array([r[i] for r in rows]) for i in range(3))
        consts = {k: v for k, v in model.constants.items() if isinstance(v, (int, float))}
        occ, flags, matrix_modes = {}, {}, []
        for _name, (mode, per, field) in by_name.items():
            v = df[field].to_numpy(dtype=np.float64)
            if (v[mode_of != mode] != 0).any():
                raise ValueError(f"#34 field {field} counts trips of other modes")
            mine = mode_of == mode
            f = {}
            for d in departures:
                vals = v[mine & (dep_of == d)]
                f[d] = bool(vals[0] != 0)
                if f[d]:
                    w1 = vals[0]
                    if w1 == 1.0 and all(vals[i] == parts[i] for i in range(len(parts))):
                        c = None
                    else:
                        cands = [
                            k
                            for k, c_ in consts.items()
                            if all(vals[i] == parts[i] / float(c_) for i in range(len(parts)))
                        ]
                        if not cands:
                            raise ValueError(f"#34 field {field}: weight {w1} is not participants over a constant")
                        c = float(consts[cands[0]])
                    prev = occ.get(mode, "unset")
                    if prev != "unset" and prev != c:
                        raise ValueError(f"#34 mode {mode}: two different weights")
                    occ[mode] = c
                elif (vals != 0).any():
                    raise ValueError(f"#34 field {field}: zero for one participant count, not for another")
            flags.setdefault(per, {})[mode] = tuple(f[d] for d in departures)
            if mode not in matrix_modes:
                matrix_modes.append(mode)
        # one set of departures per period, whatever the mode; whole skim periods
        per_flags, covers = {}, {}
        k_of = np.asarray(period_index(np.asarray(departures, dtype=np.int64)))
        for per in periods:
            sets = set(flags[per].values())
            if len(sets) != 1:
                raise ValueError(f"#34 period {per}: the modes' fields count different departures")
            fl = np.asarray(next(iter(sets)), dtype=bool)
            ks = tuple(sorted(set(k_of[fl].tolist())))
            if not np.array_equal(fl, np.isin(k_of, ks)):
                raise ValueError(f"#34 period {per}: its departures are not whole skim periods")
            per_flags[per] = tuple(bool(x) for x in fl)
            covers[per] = ks
        matrix_modes = tuple(m for m in modes if m in matrix_modes)
        return cls(
            PERIODS=tuple(periods),
            MATRIX_MODES=matrix_modes,
            AUTO=auto,
            OCC={m: c for m, c in occ.items() if c is not None},
            covers=covers,
            departures=departures,
            flags=per_flags,
        )
