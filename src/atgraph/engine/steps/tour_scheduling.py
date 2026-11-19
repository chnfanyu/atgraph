"""The tour scheduling steps, following ActivitySim 1.5.1 ``mandatory_scheduling``, ``joint_tour_scheduling``,
``non_mandatory_scheduling``, ``atwork_subtour_scheduling``, ``util.tour_scheduling`` and
``util.vectorize_tour_scheduling``: #10 mandatory, #15 joint, #18 non-mandatory, #22 at-work subtours.

Scope: one-zone systems, no tdd segments file (logsums deduped on out period, in period and duration), no
estimation, no tracing, no explicit chunking, no ``annotate_*`` tables (each refused, not ignored).

The steps differ where ActivitySim's do:
* #10 has segmented specs (TOUR_SPEC_SEGMENTS), the alternatives preprocessor and logsums; #15, #18 and #22 one spec
  and no logsums (ActivitySim has none for them).
* #10 and #18 (ActivitySim's ``run_tour_scheduling``) cut ``persons_merged`` to their chooser columns; #15 keeps every
  column but only the persons of households with joint tours; #22 keeps it whole.
* The preprocessor on the chooser tours (ActivitySim's ``annotate_preprocessors``) has locals ``tt`` (the persons'
  timetable) and the model constants for #10 and #18, ``timetable`` and the constants for #15, the constants and
  ``od_skims`` (origin to destination, pointed at the tours) for #22; ``compute_columns`` adds the helper tables, the
  tours under their alias and as ``df``, and ``skim_dict``.
* The window and the owner of the previous tour: the person for #10 and #18; for #15 the tour itself (a timetable per
  tour number with a window per joint tour, the OR of its participants' windows, then each participant's window
  assigned the choice) and the household; for #22 the parent tour (a timetable with a window per parent tour, masked
  to the parent's footprint; the persons' windows are not touched).
The steps below are #10's; the others run them without segments, alternatives preprocessor or logsums.

1. The mandatory tours; ``mandatory_tour_seg``: the tour type, "univ" for a school tour of a university student.
2. ``persons_merged`` cut to the tour mode choice's LOGSUM_CHOOSER_COLUMNS then SIMULATE_CHOOSER_COLUMNS (those it
   has, in that order); the specs per SPEC_SEGMENTS (coefficients float32).
3. The timetable from the state's ``person_windows``; every person's previous tour the first tdd alternative.
4. For each tour number in order, each tour segment in TOUR_SPEC_SEGMENTS order (an empty one skipped before
   anything else): the alternatives preprocessor of the segment's spec, which REPLACES the alternatives (ActivitySim's
   RUN_ALTS_PREPROCESSOR_BEFORE_MERGE: its columns stay for later segments); then, for the segment's tours in index
   order:
   - the tours merged with persons_merged (suffixes "", "_y");
   - every tdd alternative for every tour, kept where the person's window has room (``tour_available``); column
     ``tdd`` the alternative's id;
   - the tour mode choice logsum of each kept alternative: periods (the skim periods of start and end) and duration,
     deduplicated per tour on the three, computed once (home zone to the purpose's destination column; the logsum
     preprocessor; the purpose's coefficients and nests), then spread back;
   - the previous tour's start and end; locals ``tt`` and the model constants;
   - ``interaction_sample_simulate`` (choice column ``tdd``, one uniform per tour from the tours channel);
   - each person's previous tour and window updated.
   Here on the tour-by-alternative grid (``_schedule``): the windows' room for every pair at once, the logsums once
   per tour and what they read (without duration when they cannot read it, ``_reads_duration``), the utilities of
   the available pairs and the choice (``sampling.simulate_grid``).
5. The choices with the alternatives' start, end and duration assigned to the tours; ``person_windows`` replaced by
   the timetable.

Portions adapted from ActivitySim (BSD-3-Clause); see ``THIRD_PARTY_NOTICES.md``.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .. import config as _config
from .. import expressions as _expr
from .. import grid as _grid
from .. import sampling as _sampling
from .. import timetable as _tt
from ..random import Channel
from ..tables import persons_merged, plain, plain_tables
from . import tour_mode_choice as _tmc

TDD = "tdd"
SEGMENT_COLUMN = "mandatory_tour_seg"
STEPS = {
    10: ("mandatory_tour_scheduling", "mandatory_tour_scheduling.yaml", "mandatory"),
    15: ("joint_tour_scheduling", "joint_tour_scheduling.yaml", "joint"),
    18: ("non_mandatory_tour_scheduling", "non_mandatory_tour_scheduling.yaml", "non_mandatory"),
    22: ("atwork_subtour_scheduling", "tour_scheduling_atwork.yaml", "atwork"),
}
TABLES = ("tours", "persons", "households", "land_use", "accessibility")
STEP_TABLES = {
    10: ("person_windows",),
    15: ("person_windows", "joint_tour_participants"),
    18: ("person_windows",),
    22: (),
}
_REFUSED = ("explicit_chunk", "annotate_tours", "annotate_persons", "annotate_households")


class Model:
    """The configuration of one scheduling step, read once."""

    def __init__(self, configs, ordinal=10):
        self.step, settings_file, self.category = STEPS[ordinal]
        self.ordinal = ordinal
        s = dict(configs.settings(settings_file))
        for key in _REFUSED:
            if s.get(key):
                raise NotImplementedError(f"{settings_file}: {key} is not supported yet")
        self.segmented = bool(s.get("TOUR_SPEC_SEGMENTS"))
        if self.segmented and (not s.get("SPEC_SEGMENTS") or s.get("SPEC")):
            raise _config.ConfigError(f"{settings_file}: TOUR_SPEC_SEGMENTS needs SPEC_SEGMENTS and no SPEC")
        if not self.segmented and (s.get("SPEC_SEGMENTS") or not s.get("SPEC")):
            raise _config.ConfigError(f"{settings_file}: an unsegmented spec needs SPEC and no SPEC_SEGMENTS")
        if not self.segmented and s.get("LOGSUM_SETTINGS"):
            raise _config.ConfigError(f"{settings_file}: ActivitySim has no logsums for an unsegmented spec")
        self.settings = s
        pre = s.get("preprocessor") or []
        pre = pre if isinstance(pre, list) else [pre]
        self.preprocessors = [
            (configs.assignment_spec(p["SPEC"]), list(p.get("TABLES") or []), p.get("DF", "df")) for p in pre
        ]
        self.tables = tuple(
            dict.fromkeys(TABLES + STEP_TABLES[ordinal] + tuple(t for _, ts, _ in self.preprocessors for t in ts))
        )
        self.filter_choosers = ordinal in (10, 18)  # ActivitySim's run_tour_scheduling
        self.constants = dict(s.get("CONSTANTS") or {})
        self.mode = _tmc.Model(configs, s["LOGSUM_SETTINGS"]) if s.get("LOGSUM_SETTINGS") else None
        logsum_columns = list(self.mode.settings.get("LOGSUM_CHOOSER_COLUMNS") or []) if self.mode else []
        model_columns = list(s.get("SIMULATE_CHOOSER_COLUMNS") or [])
        self.chooser_columns = logsum_columns + [c for c in model_columns if c not in logsum_columns]
        self.logsum_preprocessors = (
            self.mode.preprocessors_named(s.get("LOGSUM_PREPROCESSOR", "preprocessor")) if self.mode else []
        )
        dest = s.get("DESTINATION_FOR_TOUR_PURPOSE")
        self.destination = dest if isinstance(dest, dict) else ({} if dest is None else dest)
        self.specs = {}
        if self.segmented:
            for name, spec_settings in s["SPEC_SEGMENTS"].items():
                spec = configs.model_spec(spec_settings["SPEC"])
                coefficients = configs.model_coefficients(spec_settings)
                self.specs[name] = _config.eval_coefficients(spec, coefficients)
            self.tour_segments = dict(s["TOUR_SPEC_SEGMENTS"])
        else:
            self.specs[None] = _config.eval_coefficients(configs.model_spec(s["SPEC"]), configs.model_coefficients(s))
            self.tour_segments = {}
        alts_pre = s.get("ALTS_PREPROCESSOR") or {}
        if alts_pre and "SPEC" in alts_pre:  # one unsegmented preprocessor
            alts_pre = {None: alts_pre}
        self.alts_preprocessors = {
            k: (configs.assignment_spec(v["SPEC"]), list(v.get("TABLES") or []), v.get("DF", "df"))
            for k, v in alts_pre.items()
        }
        self.alts = _tt.tdd_alts(configs)
        self.global_constants = configs.global_constants()
        self.numexpr = _expr.NUMPY  # the reference runs' arithmetic: numpy
        # the logsums once per tour and what they read: a tour-by-periods grid when the key has no duration
        self.logsum_key = (
            ("out_period", "in_period")
            if self.mode is not None and not _reads_duration(self.mode, self.logsum_preprocessors)
            else ("out_period", "in_period", "duration")
        )

    def destination_column(self, purpose):
        if isinstance(self.destination, str):
            return self.destination
        if purpose not in self.destination:
            raise _config.ConfigError(f"no DESTINATION_FOR_TOUR_PURPOSE for {purpose}")
        return self.destination[purpose]


_FRAME_WIDE = frozenset(
    {
        "values",
        "iloc",
        "loc",
        "at",
        "iat",
        "T",
        "items",
        "iteritems",
        "iterrows",
        "itertuples",
        "to_numpy",
        "to_dict",
        "to_records",
        "eval",
        "query",
        "filter",
        "apply",
        "sum",
        "mean",
        "max",
        "min",
        "sort_index",
        "sort_values",
        "reset_index",
        "set_index",
        "drop",
        "copy",
    }
)
_FRAME_KEYS = frozenset({"dest_col_name", "orig_col_name"})


def _frame_reads(text, frames=("df",)):
    """The columns an expression reads from the chooser frame (``df`` or its alias) by name, or None when it reads the
    frame any other way (whole, by a computed key other than the origin and destination column names, through a
    frame-wide attribute)."""
    import io
    import tokenize

    try:
        toks = [
            t
            for t in tokenize.generate_tokens(io.StringIO(text).readline)
            if t.type not in (tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT, tokenize.ENDMARKER)
        ]
    except (tokenize.TokenError, IndentationError):
        return None
    out = set()
    for i, t in enumerate(toks):
        if t.type != tokenize.NAME or t.string not in frames or (i and toks[i - 1].string == "."):
            continue
        nxt = toks[i + 1] if i + 1 < len(toks) else None
        if nxt is not None and nxt.string == "." and i + 2 < len(toks) and toks[i + 2].type == tokenize.NAME:
            name = toks[i + 2].string
            after = toks[i + 3].string if i + 3 < len(toks) else ""
            if name == "columns" or (name not in _FRAME_WIDE and after != "("):
                out.add(name)
                continue
            return None
        if nxt is not None and nxt.string == "[" and i + 3 < len(toks) and toks[i + 3].string == "]":
            key = toks[i + 2]
            if key.type == tokenize.STRING:
                out.add(eval(key.string))
                continue
            if key.type == tokenize.NAME and key.string in _FRAME_KEYS:
                continue
        return None
    return out


def _reads_duration(mode, preprocessors):
    """Whether the tour mode choice logsum can depend on a row's duration: its spec or a logsum preprocessor names
    ``duration`` anywhere, or reads ``df`` other than by named columns (``_frame_reads``).  When it cannot, rows that
    differ only in duration have the same logsum to the bit (every operation is per row), so the scheduling steps
    compute it once per tour and periods (ActivitySim: once per tour, periods and duration)."""
    texts = [(e, ("df",)) for e in _grid.expressions(mode.spec)]
    for pre_spec, _, alias in preprocessors:
        texts += [(str(e), ("df", alias)) for e in list(pre_spec["expression"]) + list(pre_spec["target"])]
    for t, frames in texts:
        if re.search(r"(?<![A-Za-z0-9_])duration(?![A-Za-z0-9_])", t) or _frame_reads(t, frames) is None:
            return True
    return False


@dataclass
class Batch:
    """One tour number and segment: what the referees compare.  ``state``: the call's window ids and owners, their
    windows and previous tdd before it, their windows after it (#15 adds the participants' person windows)."""

    tour_num: int
    segment: str
    tours: pd.Index
    alternatives: pd.DataFrame  # alt_tdd: the kept alternatives with their logsums (index: tour id)
    simulate: dict
    choices: pd.Series
    state: dict = field(default_factory=dict)


@dataclass
class Result:
    batches: list
    tours: pd.DataFrame
    person_windows: pd.DataFrame  # None for #22, which leaves the persons' windows alone
    offsets: dict
    timing: dict = field(default_factory=dict)
    extra: dict = field(default_factory=dict)  # #22: the parent tours and their masked windows


def _alts_preprocess(model, alts, spec_segment, tables):
    pre = model.alts_preprocessors.get(spec_segment, model.alts_preprocessors.get(None))
    if pre is None:
        return alts
    spec, table_names, alias = pre
    alts = alts.copy()
    env = dict(_expr.local_utilities(model.global_constants))
    helpers = {t: plain(tables[t]) for t in table_names}
    results = _expr.compute_columns(alts, spec.copy(), helpers, env, df_alias=alias)
    _expr.assign_in_place(alts, results)
    return alts


def _previous(tours_owner, previous_tour, alts):
    """ActivitySim's ``get_previous_tour_by_tourid``: start and end of each owner's previous tour."""
    prev = previous_tour.loc[tours_owner]
    out = alts.loc[prev.to_numpy(), ["start", "end"]]
    out.index = tours_owner.index
    out.columns = ["start_previous", "end_previous"]
    return out


def _schedule(
    model,
    tours,
    pm,
    alts,
    spec,
    purpose,
    timetable,
    previous,
    channel,
    tables,
    skim_dict,
    timing,
    window_col="person_id",
    owner_col="person_id",
):
    """ActivitySim's ``schedule_tours`` / ``_schedule_tours`` for one call; ``window_col`` None: the tour's own id, as
    an explicit column named as the index (ActivitySim)."""
    tours = tours.sort_index()
    merged = pd.merge(tours, pm, left_on="person_id", right_index=True, suffixes=("", "_y"))
    if window_col is None:
        window_col = merged.index.name
        merged[window_col] = merged.index
    if merged[window_col].duplicated().any():
        raise ValueError("schedule_tours: one tour per window per call")
    state = dict(
        window_ids=merged[window_col].to_numpy(np.int64),
        owners=merged[owner_col].to_numpy(np.int64),
        windows_before=timetable.slice_windows_by_row_id(merged[window_col]).copy(),
        previous_before=previous.loc[merged[owner_col].to_numpy()].to_numpy(np.int64),
    )
    return _schedule_grid(
        model,
        merged,
        alts,
        spec,
        purpose,
        timetable,
        previous,
        channel,
        tables,
        skim_dict,
        timing,
        window_col,
        owner_col,
        state,
    )


def _schedule_grid(
    model,
    merged,
    alts,
    spec,
    purpose,
    timetable,
    previous,
    channel,
    tables,
    skim_dict,
    timing,
    window_col,
    owner_col,
    state,
):
    """``_schedule`` on the tour-by-alternative grid: the tours' availability for every alternative at once
    (``TimeTable.available_grid``, ActivitySim's ``tour_available`` on every pair); the logsums of the available pairs
    (``_logsum_cells``); the utilities on the grid of the available pairs and the choice as
    ``interaction_sample_simulate`` makes them (``sampling.simulate_grid``).  The alternatives carry what ActivitySim's
    ``alt_tdd`` carries: their columns, ``tdd``, with logsums ``out_period``, ``in_period`` and ``duration``, and
    ``mode_choice_logsum`` (per pair; 0 without logsums)."""
    t0 = time.perf_counter()
    available = timetable.available_grid(merged[window_col], alts)
    timing["dataset"] += time.perf_counter() - t0
    alternatives = alts.copy()
    alternatives[TDD] = alternatives.index.to_numpy().astype(np.int64)
    cells = None
    t0 = time.perf_counter()
    if purpose is not None and model.mode is not None:
        periods = model.mode.periods
        alternatives["out_period"] = periods.label(alternatives["start"], as_cat=True)
        alternatives["in_period"] = periods.label(alternatives["end"], as_cat=True)
        alternatives["duration"] = alternatives["end"] - alternatives["start"]
        cells = {
            "mode_choice_logsum": _logsum_cells(model, merged, alternatives, available, purpose, tables, skim_dict)
        }
    else:
        alternatives["mode_choice_logsum"] = 0
    timing["logsums"] += time.perf_counter() - t0
    merged = merged.join(_previous(merged[owner_col], previous, alts))
    locals_d = {"tt": timetable}
    locals_d.update(model.constants)
    t0 = time.perf_counter()
    with _expr.numexpr_threshold(model.numexpr):
        choices, _, details = _sampling.simulate_grid(
            merged, alternatives, available, spec, TDD, channel, locals_d=locals_d, cells=cells
        )
    timing["simulate"] += time.perf_counter() - t0
    previous.loc[merged[owner_col].to_numpy()] = choices.to_numpy()
    timetable.assign(merged[window_col], choices)
    state["windows_after"] = timetable.slice_windows_by_row_id(merged[window_col]).copy()
    return merged.index, None, details, choices, state


def _logsum_cells(model, tours, alternatives, available, purpose, tables, skim_dict):
    """``_logsums`` on the grid: the logsum of every available (tour, alternative) pair, computed once per tour and
    distinct ``model.logsum_key`` among its available alternatives (ActivitySim dedupes on periods and duration; without
    duration when the logsum cannot read it, ``_reads_duration``), each row as ActivitySim builds it (the key columns,
    then the tour's columns joined, ``rsuffix='_chooser'``); (tours, alternatives) float64, NaN where unavailable."""
    o = alternatives["out_period"].cat.codes.to_numpy().astype(np.int64)
    i = alternatives["in_period"].cat.codes.to_numpy().astype(np.int64)
    P = len(alternatives["out_period"].cat.categories)
    key = o * P + i
    if "duration" in model.logsum_key:
        d = alternatives["duration"].to_numpy().astype(np.int64)
        d0 = d.min()
        key = key * (d.max() - d0 + 1) + (d - d0)
    K = int(key.max()) + 1
    rr, cc = np.nonzero(available)  # tours in order, each tour's alternatives in order
    if "duration" not in model.logsum_key:
        return _logsum_grid(model, tours, alternatives, available, key, P, purpose, tables, skim_dict)
    _, first = np.unique(rr.astype(np.int64) * K + key[cc], return_index=True)
    sel_r, sel_c = rr[first], cc[first]
    rows = alternatives[["out_period", "in_period", "duration"]].iloc[sel_c]
    rows.index = pd.Index(tours.index.to_numpy()[sel_r], name=tours.index.name)
    choosers = rows.join(tours, how="left", rsuffix="_chooser")
    with _expr.numexpr_threshold(model.numexpr):
        logsums = _tmc.period_logsums(
            model.mode,
            choosers,
            purpose,
            "home_zone_id",
            model.destination_column(purpose),
            tables,
            skim_dict,
            preprocessors=model.logsum_preprocessors,
        )
    table = np.full((len(tours), K), np.nan)
    table[sel_r, key[sel_c]] = np.asarray(logsums, dtype=np.float64)
    return table[:, key]


def _logsum_grid(model, tours, alternatives, available, key, P, purpose, tables, skim_dict):
    """``_logsum_cells`` on a tour-by-periods grid (``tour_mode_choice.period_logsums_grid``): the alternatives are
    the P x P (out period, in period) pairs, the cells each tour needs (its available alternatives' pairs) valid.  A
    row's duration is never read (``_reads_duration``): every pair carries the duration of the first alternative with
    those periods, as the columns of ActivitySim's rows are there."""
    first_of = np.full(P * P, -1)
    seen = np.unique(key, return_index=True)
    first_of[seen[0]] = seen[1]
    present = first_of >= 0
    periods = alternatives.iloc[first_of[present]][["out_period", "in_period", "duration"]].reset_index(drop=True)
    column = np.full(P * P, -1)
    column[present] = np.arange(int(present.sum()))
    rr, cc = np.nonzero(available)
    valid = np.zeros((len(tours), len(periods)), dtype=bool)
    valid[rr, column[key[cc]]] = True
    frame = tours.copy()
    grid_columns = _grid.Columns(frame, periods, None)
    with _expr.numexpr_threshold(model.numexpr):
        L = _tmc.period_logsums_grid(
            model.mode,
            frame,
            grid_columns,
            valid,
            purpose,
            "home_zone_id",
            model.destination_column(purpose),
            tables,
            skim_dict,
            preprocessors=model.logsum_preprocessors,
            alt_frame=periods,
        )
    return L[:, column[key]]


def _preprocess(model, tours, tables, skim_dict, persons_tt, timing):
    """ActivitySim's ``annotate_preprocessors`` on the chooser tours, with each step's locals (module docstring)."""
    if not model.preprocessors:
        return
    t0 = time.perf_counter()
    env = dict(_expr.local_utilities(model.global_constants))
    if model.ordinal in (10, 18):
        env["tt"] = persons_tt
    elif model.ordinal == 15:
        env["timetable"] = persons_tt
    env.update(model.constants)
    if model.ordinal == 22:
        skims = {"od_skims": skim_dict.wrap("origin", "destination")}
        _expr.set_targets(tours, skims)
        env.update(skims)
    env["skim_dict"] = skim_dict
    with _expr.numexpr_threshold(model.numexpr):
        for pre_spec, table_names, alias in model.preprocessors:
            helpers = {t: plain(tables[t]) for t in table_names}
            results = _expr.compute_columns(tours, pre_spec.copy(), helpers, env, df_alias=alias)
            _expr.assign_in_place(tours, results)
    timing["preprocessor"] += time.perf_counter() - t0


def _person_rounds(model, tours, pm, timetable, channel, tables, skim_dict, timing):
    """#10 and #18 (ActivitySim's ``vectorize_tour_scheduling``): window and owner the person."""
    previous = pd.Series(model.alts.index[0], index=tours.person_id.unique())
    alts = model.alts
    batches, parts = [], []
    for tour_num, nth in tours.groupby("tour_num", sort=True):
        if model.segmented:
            for segment, spec_segment in model.tour_segments.items():
                seg = nth[nth[SEGMENT_COLUMN] == segment]
                if seg.empty:
                    continue
                alts = _alts_preprocess(model, alts, spec_segment, tables)
                ids, alt_tdd, details, choices, state = _schedule(
                    model,
                    seg,
                    pm,
                    alts,
                    model.specs[spec_segment],
                    segment,
                    timetable,
                    previous,
                    channel,
                    tables,
                    skim_dict,
                    timing,
                )
                batches.append(Batch(int(tour_num), segment, ids, alt_tdd, details, choices, state))
                parts.append(choices)
        else:
            ids, alt_tdd, details, choices, state = _schedule(
                model, nth, pm, alts, model.specs[None], None, timetable, previous, channel, tables, skim_dict, timing
            )
            batches.append(Batch(int(tour_num), "all", ids, alt_tdd, details, choices, state))
            parts.append(choices)
    return batches, parts


def _joint_rounds(model, tours, pm, persons_tt, channel, tables, skim_dict, timing):
    """#15 (ActivitySim's ``vectorize_joint_tour_scheduling``): per tour number, a timetable with a window per joint
    tour, the OR of its participants' windows by participant number (``build_joint_tour_timetables``); the tours
    scheduled on it (window: the tour; owner: the household); then each participant's window assigned the tour's
    choice."""
    alts = model.alts
    jtp = tables["joint_tour_participants"]
    previous = pd.Series(alts.index[0], index=tours.household_id.unique())
    batches, parts = [], []
    for tour_num, nth in tours.groupby("tour_num", sort=True):
        if nth.household_id.duplicated().any():
            raise ValueError("joint_tour_scheduling: one joint tour per household per tour number")
        participants = jtp[jtp.tour_id.isin(nth.index)]
        joint_tt = _tt.TimeTable(_tt.create_timetable_windows(nth, alts), alts)
        for _, nthp in participants.groupby("participant_num", sort=True):
            joint_tt.assign_footprints(nthp.tour_id, persons_tt.slice_windows_by_row_id(nthp.person_id))
        person_before = persons_tt.slice_windows_by_row_id(participants.person_id).copy()
        ids, alt_tdd, details, choices, state = _schedule(
            model,
            nth,
            pm,
            alts,
            model.specs[None],
            None,
            joint_tt,
            previous,
            channel,
            tables,
            skim_dict,
            timing,
            window_col=None,
            owner_col="household_id",
        )
        persons_tt.assign(participants.person_id, _expr.reindex(choices, participants.tour_id))
        state.update(
            participants=participants.copy(),
            person_windows_before=person_before,
            person_windows_after=persons_tt.slice_windows_by_row_id(participants.person_id).copy(),
        )
        batches.append(Batch(int(tour_num), "all", ids, alt_tdd, details, choices, state))
        parts.append(choices)
    return batches, parts


def _subtour_rounds(model, subtours, tours_all, pm, channel, tables, skim_dict, timing):
    """#22 (ActivitySim's ``atwork_subtour_scheduling`` and ``vectorize_subtour_scheduling``): the parent tours (in the
    order the subtours first name them) with their tdd; a timetable with a window per parent tour masked to the parent's
    footprint (``assign_subtour_mask``); per tour number, the subtours scheduled on it (window and owner: the parent
    tour)."""
    alts = model.alts
    parent_ids = subtours.parent_tour_id.astype(np.int64).unique()
    parents = pd.DataFrame({"tour_id": parent_ids}, index=parent_ids)
    parents = parents.merge(tours_all[["tdd"]], left_index=True, right_index=True)
    timetable = _tt.TimeTable(_tt.create_timetable_windows(parents, alts), alts)
    timetable.assign_subtour_mask(parents.tour_id, parents.tdd)
    extra = dict(parents=parents.copy(), masked_windows=timetable.windows.copy())
    previous = pd.Series(alts.index[0], index=subtours["parent_tour_id"].unique())
    batches, parts = [], []
    for tour_num, nth in subtours.groupby("tour_num", sort=True):
        if nth.parent_tour_id.duplicated().any():
            raise ValueError("atwork_subtour_scheduling: one subtour per parent tour per tour number")
        ids, alt_tdd, details, choices, state = _schedule(
            model,
            nth,
            pm,
            alts,
            model.specs[None],
            None,
            timetable,
            previous,
            channel,
            tables,
            skim_dict,
            timing,
            window_col="parent_tour_id",
            owner_col="parent_tour_id",
        )
        batches.append(Batch(int(tour_num), "all", ids, alt_tdd, details, choices, state))
        parts.append(choices)
    return batches, parts, extra


def run(model, tables, skim_dict, base_seed=0):
    t_start = time.perf_counter()
    timing = dict(preprocessor=0.0, logsums=0.0, simulate=0.0, dataset=0.0)
    tables = plain_tables(tables)
    tours_all = tables["tours"].copy()
    pm_full = persons_merged(tables["persons"], tables["households"], tables["land_use"], tables["accessibility"])
    tours = tours_all[tours_all.tour_category == model.category].copy()
    persons_tt = (
        _tt.TimeTable(tables["person_windows"], model.alts, "person_windows")
        if "person_windows" in model.tables
        else None
    )
    if tours.empty:
        if model.ordinal in (15, 22):  # ActivitySim: no tours, no results
            timing["step"] = time.perf_counter() - t_start
            return Result([], tours_all, persons_tt.get_windows_df() if persons_tt is not None else None, {}, timing)
        raise ValueError(f"{model.step}: no tours to schedule")
    if model.ordinal == 10:  # ActivitySim's mandatory_tour_scheduling: university students' school tours
        is_univ = (tours.tour_type == "school") & _expr.reindex(pm_full.is_university, tours.person_id)
        tours[SEGMENT_COLUMN] = tours.tour_type.where(~is_univ, "univ")
    if model.ordinal == 15:  # ActivitySim's joint_tour_scheduling: persons of households with joint tours
        pm = pm_full[pm_full.num_hh_joint_tours > 0]
    elif model.filter_choosers:
        pm = pm_full[[c for c in model.chooser_columns if c in pm_full.columns]]
    else:
        pm = pm_full
    _preprocess(model, tours, tables, skim_dict, persons_tt, timing)
    channel = Channel("tours", model.step, base_seed)
    extra = {}
    if model.ordinal == 15:
        batches, parts = _joint_rounds(model, tours, pm, persons_tt, channel, tables, skim_dict, timing)
    elif model.ordinal == 22:
        batches, parts, extra = _subtour_rounds(model, tours, tours_all, pm, channel, tables, skim_dict, timing)
    else:
        batches, parts = _person_rounds(model, tours, pm, persons_tt, channel, tables, skim_dict, timing)
    choices = pd.concat(parts)
    chosen = pd.merge(choices.to_frame(TDD), model.alts, left_on=[TDD], right_index=True, how="left")
    _expr.assign_in_place(tours_all, chosen)
    timing["step"] = time.perf_counter() - t_start
    return Result(
        batches,
        tours_all,
        persons_tt.get_windows_df() if persons_tt is not None else None,
        dict(channel.offsets),
        timing,
        extra,
    )
