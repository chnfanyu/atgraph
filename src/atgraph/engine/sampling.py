"""Sampling of alternatives and the choice among a sample, following ActivitySim 1.5.1 ``interaction_sample`` and
``interaction_sample_simulate`` (sharrow off, one zone system, no estimation, no tracing, as ARC runs them).

``interaction_sample``, per chooser:

1. the utilities of every alternative (ActivitySim: ``interaction_dataset`` of the chooser with all alternatives, the
   skim wrappers targeted at its rows, ``eval_interaction_utilities``); probabilities by ``utils_to_probs`` with
   overflow protection (zero probabilities are not allowed);
2. ``sample_size`` uniforms from the chooser's stream (the sample size is at most the number of alternatives,
   ActivitySim's cap before chunking);
3. ActivitySim's ``_sample_choices_maker_preserve_ordering``: the uniforms in increasing order against the running sum
   of the probabilities (float64, alternatives in their order), each uniform taking the first alternative at which the
   running sum exceeds it; uniforms the sum never exceeds (rounding) take the last alternative whose probability is
   at least 1e-30.  The chosen alternatives are int32 when the alternatives are integers (ActivitySim's numba output
   array), the probability of the chosen alternative float32;
4. one row per distinct alternative, in order of first draw, with its pick count; then the rows sorted by alternative
   within each chooser (ActivitySim's ``sort_values(alt).sort_index(kind="mergesort")``); ``prob`` float32,
   ``pick_count`` uint32.

Choosers whose used columns (``drop_unused_columns``) are equal have equal utilities over the alternatives, so they
are evaluated once: the expressions see only those columns, the alternatives and the locals.  ActivitySim evaluates
every chooser; the values are the same rows of the same arithmetic.

The utilities are those expressions on a chooser-by-alternative grid (``grid``, bit for bit ActivitySim's long table):
the keys go in chunks of ``GRID_ELEMENTS`` cells, each chunk's probabilities are drawn from at once and dropped; the
whole probability array is kept only when asked (``keep_probabilities``).

``interaction_sample_simulate``, per chooser: the utilities of its sampled alternatives (ActivitySim: the sample joined
with the chooser's columns, ``alternatives.join(choosers, rsuffix="_chooser")``), padded with -999 after each
chooser's last alternative up to ``padded_count`` columns, probabilities by ``utils_to_probs`` (with the logsums when
asked), one uniform, the chosen alternative: ``simulate_cells`` when each chooser has its own sample (the padded
grid, each cell a row of ActivitySim's long table), ``simulate_grid`` when the choosers share one table of alternatives,
each with its own available subset.  ActivitySim pads to the largest sample of the call (``padded_count`` None).  The
padding can change the order of the row sums (numpy sums eight lanes over the first multiple of eight columns, then
the rest in order), so each step pads by a fixed rule: tour destinations to SAMPLE_SIZE, location
choice to each segment's largest sample, trip destination to each batch's largest sample.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import grid as _grid
from . import logit as _logit
from . import memo as _memo
from .interaction import drop_unused_columns

PAD_UTILITY = -999.0
_PROB_FLOOR = 1e-30
GRID_ELEMENTS = SIMULATE_ELEMENTS = _grid.BLOCK_ELEMENTS  # chooser x alternative cells per chunk of a grid


def sample_choices(probs, rands, alts):
    """ActivitySim's ``sample_choices_maker_preserve_ordering``: (choices, probabilities), each (sample size, choosers),
    in the order of the uniforms; choices int32 for integer alternatives (else the alternatives' own values)."""
    probs = np.asarray(probs)
    rands = np.asarray(rands, dtype=np.float64)
    alts = np.asarray(alts)
    n, size = rands.shape
    if probs.shape[0] != n:
        raise ValueError("sample_choices: one row of probabilities per chooser")
    cum = np.cumsum(probs.astype(np.float64), axis=1)  # running sums in alternative order (sequential)
    pos = np.empty((n, size), dtype=np.int64)
    last = probs.shape[1] - 1
    for c in range(n):
        p = np.searchsorted(cum[c], rands[c], side="right")  # first alternative whose running sum exceeds u
        over = p > last
        if over.any():
            a = last
            while probs[c, a] < _PROB_FLOOR and a > 0:
                a -= 1
            p[over] = a
        pos[c] = p
    chosen_probs = np.take_along_axis(probs, pos, axis=1).astype(np.float32).T
    if alts.dtype.kind == "i":
        choices = alts[pos].astype(np.int32).T
    else:
        choices = alts[pos].T
    return choices, chosen_probs


def _unique_rows(df):
    """Codes 0..k-1 of the distinct rows of ``df`` (numbered in order of first appearance) and each code's first
    row position."""
    if df.shape[1] == 0:
        return np.zeros(len(df), dtype=np.int64), np.zeros(1 if len(df) else 0, dtype=np.int64)
    codes = df.groupby(list(df.columns), sort=False, dropna=False, observed=True).ngroup().to_numpy()
    _, first = np.unique(codes, return_index=True)
    return codes, first


def _draws(
    used,
    ids,
    alternatives,
    alt_values,
    spec,
    sample_size,
    channel,
    locals_d,
    store,
    allow_zero_probs,
    keep_probabilities,
):
    """The sample draws of some choosers of a call (``used``: the columns the spec reads of them; ``ids``: the rows
    their streams belong to), a row per chooser: kept (False: every probability zero, nothing drawn, the other
    results zero), uniforms, draws, draw probabilities, probabilities (or None).  Choosers whose used columns are
    equal are evaluated once; the keys go in chunks of ``GRID_ELEMENTS`` cells and each chunk's choosers draw from its
    probabilities at once (each chooser's uniforms come from its own stream, whatever the order)."""
    codes, first = _unique_rows(used)
    keys = used.iloc[first]
    columns = _grid.Columns(keys, alternatives)
    n_keys, m, n = columns.n, columns.m, len(used)
    by_key = np.argsort(codes, kind="stable")
    bounds = np.searchsorted(codes[by_key], np.arange(n_keys + 1))
    kept = np.ones(n, dtype=bool)
    rands = np.zeros((n, sample_size))
    draws = np.zeros((n, sample_size), dtype=np.int32 if alt_values.dtype.kind == "i" else alt_values.dtype)
    draw_probs = np.zeros((n, sample_size), dtype=np.float32)
    probs = np.empty((n, m)) if keep_probabilities else None
    step = max(1, GRID_ELEMENTS // max(m, 1))
    for a in range(0, n_keys, step):
        b = min(a + step, n_keys)
        p_keys = _logit.utils_to_probs(
            _grid.utilities(spec, columns.rows(a, b), store, locals_d, frame=keys.iloc[a:b], alt_frame=alternatives),
            allow_zero_probs=allow_zero_probs,
        )
        rows = np.sort(by_key[bounds[a] : bounds[b]])
        p = p_keys[codes[rows] - a]
        if allow_zero_probs:
            nonzero = p.sum(axis=1) != 0
            kept[rows[~nonzero]] = False
            rows, p = rows[nonzero], p[nonzero]
        if len(rows):
            r = channel.random_for_rows(ids[rows], sample_size)
            c, cp = sample_choices(p, r, alt_values)
            rands[rows], draws[rows], draw_probs[rows] = r, c.T, cp.T
            if probs is not None:
                probs[rows] = p
    return kept, rands, draws, draw_probs, probs


def _grid_draws(
    choosers, alternatives, spec, sample_size, channel, locals_d, skims, allow_zero_probs, keep_probabilities
):
    """The grid's sample draws: (kept choosers, probabilities or None, uniforms, draws, draw probabilities), as
    ActivitySim's long table gives them (``_draws``).

    A chooser's draws depend on the columns the spec reads of it, on the call's inputs and on its stream, not on the
    call's other choosers.  Where results are shared (``memo``), a chooser whose draws were made earlier in the shard
    under the same inputs takes them and moves on in its stream as far; the others are drawn here.  Not when the
    whole probability array is asked for: it is too large to keep."""
    if skims is None:
        raise ValueError("interaction_sample: the grid needs the skim wrappers")
    store = next(iter(skims.values() if isinstance(skims, dict) else skims)).skim_dict.store
    alternatives = alternatives.copy()
    if alternatives.index.name not in alternatives:
        alternatives[alternatives.index.name] = alternatives.index
    used = drop_unused_columns(choosers, spec, locals_d)
    alternatives = drop_unused_columns(alternatives, spec, locals_d, additional_columns=["tdd"])
    ids, alt_values = choosers.index.to_numpy(), alternatives.index.to_numpy()

    def draws_of(rows):
        return _draws(
            used.iloc[rows],
            ids[rows],
            alternatives,
            alt_values,
            spec,
            sample_size,
            channel,
            locals_d,
            store,
            allow_zero_probs,
            keep_probabilities,
        )

    everyone = np.arange(len(choosers))
    memo = _memo.active()
    if memo is None or keep_probabilities:
        kept, rands, draws, draw_probs, probs = draws_of(everyone)
    else:
        call = memo.call("sample grid", len(choosers))
        call.group(
            everyone,
            (alternatives, int(sample_size), bool(allow_zero_probs)),
            used,
            spec=spec,
            env=locals_d,
            channel=channel,
            ids=ids,
            known=[*alternatives.columns, *(f"{c}_chooser" for c in used.columns)],
        )
        kept, rands, draws, draw_probs = call.run(lambda rows: draws_of(rows)[:4])
        probs = None
    keep = np.flatnonzero(kept)
    return (choosers.iloc[keep], None if probs is None else probs[keep], rands[keep], draws[keep].T, draw_probs[keep].T)


def interaction_sample(
    choosers,
    alternatives,
    spec,
    sample_size,
    alt_col_name,
    channel,
    locals_d=None,
    skims=None,
    allow_zero_probs=False,
    keep_probabilities=True,
):
    """ActivitySim's ``interaction_sample``: the sample (indexed by chooser) with ``alt_col_name``, ``prob`` (float32)
    and ``pick_count`` (uint32); also the probabilities (None unless ``keep_probabilities``), uniforms and draws that
    made it.  With ``allow_zero_probs`` (no shift before exponentiation) choosers whose probabilities are all zero
    get no rows and draw nothing; the probabilities, uniforms and draws returned are those of the other choosers, in
    order."""
    if not choosers.index.is_monotonic_increasing:
        raise ValueError("interaction_sample: choosers must be in increasing index order")
    sample_size = min(int(sample_size), len(alternatives.index))
    choosers, probs, rands, draws, draw_probs = _grid_draws(
        choosers, alternatives, spec, sample_size, channel, locals_d, skims, allow_zero_probs, keep_probabilities
    )
    if allow_zero_probs and len(choosers) == 0:
        empty = pd.DataFrame(
            {
                alt_col_name: np.empty(0, dtype=np.int32),
                "prob": np.empty(0, dtype=np.float32),
                "pick_count": np.empty(0, dtype=np.uint32),
            },
            index=pd.Index(np.empty(0, dtype=np.asarray(choosers.index).dtype), name=choosers.index.name),
        )
        return empty, probs, np.empty((0, sample_size)), np.empty((sample_size, 0), dtype=np.int32)
    name = choosers.index.name
    df = pd.DataFrame(
        {
            alt_col_name: draws.flatten(order="F"),
            "prob": draw_probs.flatten(order="F"),
            name: np.repeat(np.asanyarray(choosers.index), sample_size),
        }
    )
    group = df.groupby([name, alt_col_name])
    df["pick_count"] = group.cumcount(ascending=True)
    dup = df["pick_count"].to_numpy() > 0
    df["pick_count"] += group.cumcount(ascending=False) + 1
    df = df[~dup].set_index(name)
    df["prob"] = df["prob"].astype(np.float32)
    df["pick_count"] = df["pick_count"].astype(np.uint32)
    df = df.sort_values(by=alt_col_name).sort_index(kind="mergesort")
    return df, probs, rands, draws


def simulate_grid(
    choosers,
    alternatives,
    available,
    spec,
    choice_column,
    channel,
    locals_d=None,
    store=None,
    cells=None,
    want_logsums=False,
    padded_count=None,
    allow_zero_probs=False,
    zero_prob_choice_val=None,
    elements=None,
):
    """``interaction_sample_simulate`` for choosers that share one table of alternatives, each with its own available
    subset (``available``: choosers by alternatives, bool).  The long table ActivitySim evaluates -- each chooser's
    available alternatives in the alternatives' order, joined with the chooser -- is the grid's available cells, so
    the utilities are the grid's (``grid``, bit for bit); then padded with -999 after each chooser's last
    alternative, and probabilities, the uniform and the choice as ``interaction_sample_simulate`` makes them.
    ``cells``: columns of the alternatives that differ by chooser (name -> (n, m) array).  Returns what it returns."""
    if len(spec.columns) > 1:
        raise ValueError("interaction_sample_simulate: spec must have only one column")
    if not choosers.index.is_monotonic_increasing:
        raise ValueError("interaction_sample_simulate: choosers and alternatives must be in index order")
    available = np.asarray(available, dtype=bool)
    n, m = len(choosers), len(alternatives)
    counts = available.sum(axis=1)
    if (counts == 0).any():
        raise ValueError("interaction_sample_simulate: every chooser needs alternatives, in the choosers' order")
    used_choosers = drop_unused_columns(choosers, spec, locals_d)
    used_alts = drop_unused_columns(alternatives, spec, locals_d, additional_columns=["tdd"])
    columns = _grid.Columns(used_choosers, used_alts, cells)
    width = int(counts.max()) if padded_count is None else int(padded_count)
    if counts.max() > width:
        raise ValueError(f"interaction_sample_simulate: a sample of {int(counts.max())} exceeds {width} columns")
    padded = np.full((n, width), PAD_UTILITY)
    position = np.cumsum(available, axis=1) - 1
    step = max(1, (elements or SIMULATE_ELEMENTS) // max(m, 1))
    for a in range(0, n, step):
        b = min(a + step, n)
        U = _grid.utilities(
            spec, columns.rows(a, b), store, locals_d, frame=used_choosers.iloc[a:b], alt_frame=used_alts
        )
        rr, cc = np.nonzero(available[a:b])
        padded[rr + a, position[a:b][rr, cc]] = U[rr, cc]
    if want_logsums:
        probs, logsums = _logit.utils_to_probs_logsums(padded, allow_zero_probs=allow_zero_probs)
    else:
        probs, logsums = _logit.utils_to_probs(padded, allow_zero_probs=allow_zero_probs), None
    zero = np.zeros(len(probs), dtype=bool)
    if allow_zero_probs:
        zero = probs.sum(axis=1) == 0
        if zero.any():
            probs[zero, 0] = 1.0  # ActivitySim: the first column, so the draw is made and then overridden
    rands = channel.random_for_rows(choosers.index.to_numpy(), 1)[:, 0]
    positions = _logit.make_choices(probs, rands)
    if (positions >= counts).any():
        raise ValueError("interaction_sample_simulate: a padded column was chosen")
    chosen = np.argmax(available & (position == positions[:, None]), axis=1)
    choices = pd.Series(alternatives[choice_column].to_numpy()[chosen], index=choosers.index)
    if allow_zero_probs and zero.any() and zero_prob_choice_val is not None:
        choices.loc[zero] = zero_prob_choice_val
    details = dict(
        utilities=padded,
        probabilities=probs,
        rands=rands,
        positions=positions,
        counts=counts,
        zero=zero,
        available=available,
    )
    return choices, (pd.Series(logsums, index=choosers.index) if want_logsums else None), details


def pad_sample(sample, width=None, cells=True):
    """A sample -- rows grouped by chooser, the choosers in order -- as the cells of a padded grid: (the chooser ids,
    {column: (n, width) array} or None when not ``cells``, valid cells, each chooser's first row and count).  The
    cells after a chooser's last repeat its last row; ``width`` (default: the largest sample) must hold every
    chooser's sample."""
    ids = sample.index.to_numpy()
    uniq, first, counts = np.unique(ids, return_index=True, return_counts=True)
    if len(ids) and not (np.diff(ids) >= 0).all():
        raise ValueError("pad_sample: the sample's rows are not grouped by chooser in order")
    w = int(counts.max()) if width is None else int(width)
    if len(counts) and counts.max() > w:
        raise ValueError(f"interaction_sample_simulate: a sample of {int(counts.max())} exceeds {w} columns")
    j = np.arange(w)
    valid = j[None, :] < counts[:, None]
    out = None
    if cells:
        source = first[:, None] + np.minimum(j[None, :], counts[:, None] - 1)
        out = {c: _grid._array(sample[c])[source] for c in sample.columns}
    return uniq, out, valid, first, counts


def simulate_cells(
    choosers,
    sample,
    spec,
    choice_column,
    channel,
    locals_d=None,
    skims=None,
    want_logsums=False,
    padded_count=None,
    allow_zero_probs=False,
    zero_prob_choice_val=None,
    long_rows=False,
):
    """``interaction_sample_simulate`` on the padded grid: chooser i's sampled alternatives are the cells (i, 0) ..
    (i, c_i - 1) of an n x width grid, the sample's columns per cell and the choosers' per row, so each cell is a row
    of ActivitySim's long table (``alternatives.join(choosers, rsuffix="_chooser")``) and its utility that row's
    (``grid``).  The cells after a chooser's last repeat its last row (their utilities are dropped for -999,
    ActivitySim's padding).  ``long_rows``: the utilities on the long table's rows alone (a grid of one column, each
    chooser's columns repeated on its rows), for samples that fill a small share of the padded width (#28: about 4% of
    1,176 columns); each row the same value.  Probabilities, the uniform and the choice as
    ``interaction_sample_simulate`` makes them; returns what it returns."""
    if len(spec.columns) > 1:
        raise ValueError("interaction_sample_simulate: spec must have only one column")
    if not (choosers.index.is_monotonic_increasing and sample.index.is_monotonic_increasing):
        raise ValueError("interaction_sample_simulate: choosers and alternatives must be in index order")
    last_repeat = sample.index != np.roll(sample.index, -1)
    if not (len(choosers) == 1 or choosers.index.equals(sample.index[last_repeat])):
        raise ValueError("interaction_sample_simulate: every chooser needs alternatives, in the choosers' order")
    if skims is None:
        raise ValueError("simulate_cells: the grid needs the skim wrappers")
    skim_list = list(skims.values()) if isinstance(skims, dict) else list(skims)
    store = skim_list[0].skim_dict.store
    used_choosers = drop_unused_columns(choosers, spec, locals_d)
    used_sample = drop_unused_columns(sample, spec, locals_d, additional_columns=["tdd"])
    _, cells, valid, first, counts = pad_sample(used_sample, width=padded_count, cells=not long_rows)
    width = valid.shape[1]
    n = len(choosers)
    if long_rows:
        owner = np.repeat(np.arange(n), counts)  # the long table's rows: each chooser's, in order
        long_choosers = used_choosers.iloc[owner]
        columns = _grid.Columns(
            long_choosers, None, {c: _grid._array(used_sample[c])[:, None] for c in used_sample.columns}, m=1
        )
        u = np.empty(len(owner))
        for a in range(0, len(owner), GRID_ELEMENTS):
            b = min(a + GRID_ELEMENTS, len(owner))
            u[a:b] = _grid.utilities(spec, columns.rows(a, b), store, locals_d, frame=long_choosers.iloc[a:b])[:, 0]
        padded = np.full((n, width), PAD_UTILITY)
        padded[valid] = u  # valid's cells in row order are the long rows
    else:
        columns = _grid.Columns(used_choosers, None, cells, m=width)
        U = np.empty((n, width))
        step = max(1, GRID_ELEMENTS // max(width, 1))
        for a in range(0, n, step):
            b = min(a + step, n)
            U[a:b] = _grid.utilities(spec, columns.rows(a, b), store, locals_d, frame=used_choosers.iloc[a:b])
        padded = np.where(valid, U, PAD_UTILITY)
    if want_logsums:
        probs, logsums = _logit.utils_to_probs_logsums(padded, allow_zero_probs=allow_zero_probs)
    else:
        probs, logsums = _logit.utils_to_probs(padded, allow_zero_probs=allow_zero_probs), None
    zero = np.zeros(len(probs), dtype=bool)
    if allow_zero_probs:
        zero = probs.sum(axis=1) == 0
        if zero.any():
            probs[zero, 0] = 1.0  # ActivitySim: the first column, so the draw is made and then overridden
    rands = channel.random_for_rows(choosers.index.to_numpy(), 1)[:, 0]
    positions = _logit.make_choices(probs, rands)
    if (positions >= counts).any():
        raise ValueError("interaction_sample_simulate: a padded column was chosen")
    choices = pd.Series(sample[choice_column].to_numpy()[positions + first], index=choosers.index)
    if allow_zero_probs and zero.any() and zero_prob_choice_val is not None:
        choices.loc[zero] = zero_prob_choice_val
    details = dict(utilities=padded, probabilities=probs, rands=rands, positions=positions, counts=counts, zero=zero)
    return choices, (pd.Series(logsums, index=choosers.index) if want_logsums else None), details
