"""What of a model ATGraph runs: its steps, its settings and the expectation levels, read from its configuration.

``atgraph doctor -c CONFIGS`` prints this for the user's own model, before any run:

* every step of the model's list, and whether the engine has it;
* whether the steps are in an order the runner can shard (the order of the prototype_arc model);
* for every expectation level, whether the model can run at it, and if not why (``atgraph.expect.support``);
* every key of settings.yaml: used, ignored (with the reason), or not examined.

"Ignored" means the key steers how ActivitySim executes a run (processes, chunks, checkpoints, logs) and has no
part in a result; ATGraph has its own execution.  "Not examined" means ATGraph does not know the key: it may matter
to the model, so it is listed for the user to look at.
"""

from __future__ import annotations

import re
from pathlib import Path

# settings.yaml keys ATGraph reads, and what for
USED = {
    "models": "the steps to run",
    "input_table_list": "the input tables",
    "households_sample_size": "must be 0 or at least the number of households (every household is run)",
    "hh_ids": "the households to run",
    "rng_base_seed": "the base seed",
    "use_shadow_pricing": "shadow pricing of the location models",
    "output_tables": "the tables written",
    "trace_hh_id": "read where the household sample is one household",
    "recode_pipeline_columns": "must be off",
    "input_store": "refused: tables are read from CSV files",
    "create_input_store": "refused",
    "inherit_settings": "the layering of configuration directories",
}
# settings.yaml keys that steer ActivitySim's execution only
IGNORED = {
    "multiprocess": "ATGraph runs shards in worker processes of its own (--workers)",
    "multiprocess_steps": "ATGraph runs shards in worker processes of its own (--workers)",
    "num_processes": "ATGraph runs shards in worker processes of its own (--workers)",
    "fail_fast": "ATGraph runs shards in worker processes of its own (--workers)",
    "chunk_size": "ATGraph does not chunk; a shard is its unit of memory",
    "chunk_training_mode": "ATGraph does not chunk; a shard is its unit of memory",
    "chunk_method": "ATGraph does not chunk; a shard is its unit of memory",
    "min_available_chunk_ratio": "ATGraph does not chunk; a shard is its unit of memory",
    "default_initial_rows_per_chunk": "ATGraph does not chunk; a shard is its unit of memory",
    "keep_chunk_logs": "ATGraph does not chunk; a shard is its unit of memory",
    "checkpoints": "ATGraph keeps its own states per shard and phase",
    "resume_after": "an interrupted run continues with --resume",
    "cleanup_pipeline_after_run": "ATGraph keeps its own states per shard and phase",
    "pipeline_complib": "ATGraph keeps its own states per shard and phase",
    "check_model_settings": "ActivitySim's check of its settings files",
    "sharrow": "an ActivitySim compute engine; ATGraph gives the results ActivitySim gives with it off",
    "memory_profile": "an ActivitySim diagnostic",
    "instrument": "an ActivitySim diagnostic",
    "keep_mem_logs": "an ActivitySim diagnostic",
    "benchmarking": "an ActivitySim diagnostic",
    "treat_warnings_as_errors": "an ActivitySim diagnostic",
    "log_alt_losers": "an ActivitySim diagnostic",
    "want_dest_choice_sample_tables": "an ActivitySim diagnostic",
    "trace_od": "ActivitySim's tracing; see `atgraph explain`",
    "source_file_paths": "ActivitySim's bookkeeping of its settings files",
}
# how each step's configuration is read: its module in ``atgraph.engine.steps`` and what its ``Model`` takes besides
# the configuration ("data": the data directory; a number: the step's place among the steps sharing the module)
MODELS = {
    "initialize_landuse": ("initialize_landuse", "data"),
    "initialize_households": ("initialize_households", "data"),
    "compute_accessibility": ("compute_accessibility", None),
    "school_location": ("location_choice", 4),
    "workplace_location": ("location_choice", 5),
    "auto_ownership_simulate": ("auto_ownership", None),
    "free_parking": ("free_parking", None),
    "cdap_simulate": ("cdap", None),
    "mandatory_tour_frequency": ("mandatory_tour_frequency", None),
    "mandatory_tour_scheduling": ("tour_scheduling", 10),
    "joint_tour_frequency": ("joint_tour_frequency", None),
    "joint_tour_composition": ("joint_tour_composition", None),
    "joint_tour_participation": ("joint_tour_participation", None),
    "joint_tour_destination": ("tour_destination", 14),
    "joint_tour_scheduling": ("tour_scheduling", 15),
    "non_mandatory_tour_frequency": ("non_mandatory_tour_frequency", None),
    "non_mandatory_tour_destination": ("tour_destination", 17),
    "non_mandatory_tour_scheduling": ("tour_scheduling", 18),
    "tour_mode_choice_simulate": ("tour_mode_choice", None),
    "atwork_subtour_frequency": ("atwork_subtour_frequency", None),
    "atwork_subtour_destination": ("tour_destination", 21),
    "atwork_subtour_scheduling": ("tour_scheduling", 22),
    "atwork_subtour_mode_choice": ("tour_mode_choice", None),
    "stop_frequency": ("stop_frequency", None),
    "trip_purpose": ("trip_purpose", None),
    "trip_destination": ("trip_destination", None),
    "trip_purpose_and_destination": ("trip_purpose_and_destination", None),
    "trip_scheduling_choice": ("trip_scheduling_choice", None),
    "trip_departure_choice": ("trip_departure_choice", None),
    "trip_mode_choice": ("trip_mode_choice", None),
    "parking_location": ("parking_location", None),
    "write_trip_matrices": ("write_trip_matrices", None),
}
SETTING_CALL = re.compile(r"""setting\(\s*['"]{1,2}([A-Za-z_][A-Za-z_0-9]*)['"]{1,2}\s*\)""")


def _settings_in_expressions(directories):
    """The settings.yaml keys the model's expression files read with ``setting('name')``."""
    found = set()
    for directory in directories:
        for path in Path(directory).rglob("*.csv"):
            try:
                found |= set(SETTING_CALL.findall(path.read_text(errors="replace")))
            except OSError:
                continue
    return found


def _configuration(name, configs, data):
    """How the engine reads the configuration of the step ``name``: None when it reads it, else the reason it
    refuses it (a setting it does not have, a file it cannot read as ActivitySim does)."""
    from .engine import steps as _package
    from .engine.steps import (  # noqa: F401  (the modules ``MODELS`` names, loaded for the lookup below)
        atwork_subtour_frequency,
        auto_ownership,
        cdap,
        compute_accessibility,
        free_parking,
        initialize_households,
        initialize_landuse,
        joint_tour_composition,
        joint_tour_frequency,
        joint_tour_participation,
        location_choice,
        mandatory_tour_frequency,
        non_mandatory_tour_frequency,
        parking_location,
        stop_frequency,
        tour_destination,
        tour_mode_choice,
        tour_scheduling,
        trip_departure_choice,
        trip_destination,
        trip_mode_choice,
        trip_purpose,
        trip_purpose_and_destination,
        trip_scheduling_choice,
        write_trip_matrices,
    )

    if name not in MODELS:
        return None
    module, extra = MODELS[name]
    if extra == "data" and data is None:
        return None
    model = getattr(_package, module).Model
    try:
        model(configs) if extra is None else model(configs, data if extra == "data" else extra)
    except Exception as error:
        return f"{type(error).__name__}: {error}"
    return None


def step_problems(models, configs, data=None):
    """{step: why its configuration cannot be read} for the supported steps among ``models``; empty when every
    step's configuration is read as the engine reads it in a run.  ``configs``: the configuration directories."""
    from .engine import config as _config
    from .engine.run import steps as _steps

    loaded = _config.Configs([str(Path(c)) for c in configs])
    problems = {}
    for name in models:
        if _steps.supported(name):
            reason = _configuration(name, loaded, None if data is None else str(data))
            if reason is not None:
                problems[name] = reason
    return problems


def report(configs, data=None):
    """The report of the model in the configuration directories ``configs`` (in precedence order).  With ``data``
    (the data directory) the steps that read input tables are checked too."""
    from .engine import config as _config
    from .engine.run import steps as _steps
    from .expect import support as _support

    directories = [str(Path(c)) for c in configs]
    loaded = _config.Configs(directories)
    settings = loaded.settings("settings.yaml")
    models = list(settings.get("models") or [])
    steps = []
    for name in models:
        step = {"name": name, "supported": _steps.supported(name), "problem": None}
        if step["supported"]:
            step["problem"] = _configuration(name, loaded, None if data is None else str(data))
            step["supported"] = step["problem"] is None
        else:
            step["problem"] = "ATGraph does not have this step yet"
        steps.append(step)
    order = None
    if all(step["supported"] for step in steps):
        try:
            _steps.phases(models, {"school": 1, "workplace": 1})
        except ValueError as error:
            order = str(error)
    levels = {}
    for level in _support.F.LEVELS:
        if order is not None or not all(step["supported"] for step in steps):
            levels[level] = ["the model cannot be run yet (see the steps)"]
            continue
        try:
            levels[level] = _support.problems(directories, level)
        except Exception as error:  # a settings file the level needs cannot be read
            levels[level] = [f"{type(error).__name__}: {error}"]
    in_expressions = _settings_in_expressions(directories)
    keys = {"used": {}, "ignored": {}, "not_examined": []}
    for key in settings:
        if key in USED:
            keys["used"][key] = USED[key]
        elif key in in_expressions:
            keys["used"][key] = "read by the model's expressions"
        elif key in IGNORED:
            keys["ignored"][key] = IGNORED[key]
        else:
            keys["not_examined"].append(key)
    return {
        "steps": steps,
        "steps_supported": sum(step["supported"] for step in steps),
        "order": order,
        "runs": order is None and all(step["supported"] for step in steps) and bool(steps),
        "levels": levels,
        "settings": keys,
    }
