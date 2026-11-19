"""The run's tail: #32-#35 once on the merged state, as ActivitySim runs them after its last step.

* #32 write_data_dictionary on the history through checkpoint 31;
* #33 track_skim_usage: the engine's lookups of every step (the per-process records of the run's jobs, joined in step
  order) and the skim files' base keys;
* #34 write_trip_matrices, its files beside the tables, where ActivitySim writes them;
* #35 write_tables on the history through checkpoint 34.

None of them changes a table; each adds its checkpoint to the history, as ActivitySim's checkpoints do.
"""

from __future__ import annotations

from pathlib import Path

from ..steps import output_tables as _ot
from ..steps import track_skim_usage as _tsu
from ..steps import write_trip_matrices as _wtm


def run_tail(ctx, state, out_dir, usage_records, omx_paths, period_labels, log=None, workers=1):
    """The tail on ``state`` (the merged state after #31); returns the final state and the files written.
    ``workers``: #34's files and #35's table pieces written at once (the same bytes)."""
    out_dir = Path(out_dir)
    log = [] if log is None else log
    configs = ctx.configs_obj()
    if state.step != "parking_location" or len(state.history) != 31:
        raise ValueError(f"the tail follows step 31, not {state.step} ({len(state.history)} checkpoints)")
    files = list(
        _ot.write_data_dictionary(
            configs.settings("write_data_dictionary.yaml", mandatory=False), state.tables, state.history[:31], out_dir
        )
    )
    state = state.after("write_data_dictionary", {})
    files.append(_tsu.run(usage_records, omx_paths, period_labels, out_dir))
    state = state.after("track_skim_usage", {})
    model = ctx.model(("write_trip_matrices",), lambda: _wtm.Model(configs))
    matrices, _ = _wtm.run(model, state.tables, ctx.skim_dict(), out_dir, log, workers=workers)
    files += list(matrices)
    state = state.after("write_trip_matrices", {})
    files += list(
        _ot.write_tables(configs.settings("settings.yaml"), state.tables, state.history[:34], out_dir, workers=workers)
    )
    state = state.after("write_tables", {})
    return state, files
