<!-- Written by tools/make_compatibility.py from the source. Do not edit: run the tool. -->

### Keys of settings.yaml

| Key | | What ATGraph does with it |
|---|---|---|
| `models` | used | the steps to run |
| `input_table_list` | used | the input tables |
| `households_sample_size` | used | must be 0 or at least the number of households (every household is run) |
| `hh_ids` | used | the households to run |
| `rng_base_seed` | used | the base seed |
| `use_shadow_pricing` | used | shadow pricing of the location models |
| `output_tables` | used | the tables written |
| `trace_hh_id` | used | read where the household sample is one household |
| `recode_pipeline_columns` | used | must be off |
| `input_store` | used | refused: tables are read from CSV files |
| `create_input_store` | used | refused |
| `inherit_settings` | used | the layering of configuration directories |
| `multiprocess` | ignored | ATGraph runs shards in worker processes of its own (--workers) |
| `multiprocess_steps` | ignored | ATGraph runs shards in worker processes of its own (--workers) |
| `num_processes` | ignored | ATGraph runs shards in worker processes of its own (--workers) |
| `fail_fast` | ignored | ATGraph runs shards in worker processes of its own (--workers) |
| `chunk_size` | ignored | ATGraph does not chunk; a shard is its unit of memory |
| `chunk_training_mode` | ignored | ATGraph does not chunk; a shard is its unit of memory |
| `chunk_method` | ignored | ATGraph does not chunk; a shard is its unit of memory |
| `min_available_chunk_ratio` | ignored | ATGraph does not chunk; a shard is its unit of memory |
| `default_initial_rows_per_chunk` | ignored | ATGraph does not chunk; a shard is its unit of memory |
| `keep_chunk_logs` | ignored | ATGraph does not chunk; a shard is its unit of memory |
| `checkpoints` | ignored | ATGraph keeps its own states per shard and phase |
| `resume_after` | ignored | an interrupted run continues with --resume |
| `cleanup_pipeline_after_run` | ignored | ATGraph keeps its own states per shard and phase |
| `pipeline_complib` | ignored | ATGraph keeps its own states per shard and phase |
| `check_model_settings` | ignored | ActivitySim's check of its settings files |
| `sharrow` | ignored | an ActivitySim compute engine; ATGraph gives the results ActivitySim gives with it off |
| `memory_profile` | ignored | an ActivitySim diagnostic |
| `instrument` | ignored | an ActivitySim diagnostic |
| `keep_mem_logs` | ignored | an ActivitySim diagnostic |
| `benchmarking` | ignored | an ActivitySim diagnostic |
| `treat_warnings_as_errors` | ignored | an ActivitySim diagnostic |
| `log_alt_losers` | ignored | an ActivitySim diagnostic |
| `want_dest_choice_sample_tables` | ignored | an ActivitySim diagnostic |
| `trace_od` | ignored | ActivitySim's tracing; see `atgraph explain` |
| `source_file_paths` | ignored | ActivitySim's bookkeeping of its settings files |

### The steps and their limits

| Step | Limits, as the step's own documentation states them |
|---|---|
| `initialize_landuse` | input tables in CSV files; a precomputed accessibility table among the inputs is not offered; the downcasting settings must be off (each refused, not ignored). |
| `initialize_households` | every household of the input table, or the households that `hh_ids` names; random household sampling and a precomputed disaggregate accessibility table are not offered; the downcasting settings must be off (each refused, not ignored). |
| `compute_accessibility` | one-zone systems; the downcasting settings must be off (each refused, not ignored); `network_los` is in the expressions' scope as a name only. |
| `school_location`, `workplace_location` | one-zone systems (no presampling), ctramp shadow prices, no estimation, no tracing, no sample tables, no preprocessors on the sample or simulate side, IN_PERIOD and OUT_PERIOD as numbers (each refused, not ignored). |
| `auto_ownership_simulate` | no estimation and no tracing; a `preprocessor` or `annotate_households` in the settings is refused (ARC's settings have neither), not ignored. |
| `free_parking` | no estimation and no tracing; a `preprocessor` or `annotate_persons` in the settings is refused (ARC's settings have neither), not ignored. |
| `cdap_simulate` | no estimation, no tracing, one chunk; `ADD_JOINT_TOUR_UTILITY` and a `preprocessor` are refused, not ignored (ARC sets neither). |
| `mandatory_tour_frequency` | no estimation and no tracing; a `preprocessor` in the settings, or no person with a mandatory day pattern (ActivitySim's `add_null_results`), is refused, not ignored; the tours table must not exist yet (ActivitySim extends it; at this step it is created). |
| `mandatory_tour_scheduling`, `joint_tour_scheduling`, `non_mandatory_tour_scheduling`, `atwork_subtour_scheduling` | one-zone systems, no tdd segments file (logsums deduped on out period, in period and duration), no estimation, no tracing, no explicit chunking, no `annotate_*` tables (each refused, not ignored). |
| `joint_tour_frequency` | no estimation and no tracing; table annotations in the settings are refused, not ignored (ARC has none). |
| `joint_tour_composition` | no estimation and no tracing; no joint tour (ActivitySim's `add_null_results`) and table annotations in the settings are refused, not ignored (ARC has joint tours on every shard and no annotation); the tours table must not hold a `composition` column yet. |
| `joint_tour_participation` | no estimation, no tracing, MNL only; `FORCE_PARTICIPATION` and a step without joint tours (ActivitySim's `add_null_results`) are refused, not ignored (ARC forces nothing and has joint tours on every shard). |
| `joint_tour_destination`, `non_mandatory_tour_destination`, `atwork_subtour_destination` | one-zone systems (no presampling), no school-escort tours, no estimation, no tracing, no sample tables, no preprocessors on the sample or simulate side (each is refused, not ignored). |
| `non_mandatory_tour_frequency` | no estimation and no tracing; an `alts_preprocessor` and table annotations other than `annotate_persons` are refused, not ignored (ARC has neither); school escort tours (whose presence makes ActivitySim recompute the tour counts) are not supported: the step is run on states without them. |
| `tour_mode_choice_simulate`, `atwork_subtour_mode_choice` | one-zone systems, no transit virtual path builder, no school-escort tours, no estimation, no tracing, no trip-mode-choice logsums for tours (`COMPUTE_TRIP_MODE_CHOICE_LOGSUMS`) and no `annotate_tours` (each is refused, not ignored). |
| `atwork_subtour_frequency` | no estimation and no tracing; table annotations in the settings are refused, not ignored (ARC has none); the tours table must not hold subtours or an `atwork_subtour_frequency` column yet. No work tour (a few households, as Stage 5's worlds take them): ActivitySim's `add_null_results`, the column all NaN and no subtour. |
| `stop_frequency` | no estimation and no tracing; table annotations in the settings are refused, not ignored (ARC has none); school escort trips (whose presence makes ActivitySim merge them into the trips) are not supported: the step is run on states without them. |
| `trip_purpose` | no school-escort trips (ARC has no school escort model: refused if the table is given), no estimation, no tracing, no explicit chunking. |
| `trip_destination` | one-zone systems (no presampling), no school-escort trips, no estimation, no tracing, no sample table, no alternatives preprocessors, CLEANUP off (each is refused, not ignored). |
| `trip_purpose_and_destination` | no destination sample tables (ARC does not want them), no estimation, no testing switch. |
| `trip_scheduling_choice` | no `alts_preprocessor` (refused, not ignored); no estimation and no tracing; the tours choose in one chunk, as ActivitySim's do with chunking disabled. |
| `trip_departure_choice` | no `alts_preprocessor` and no `annotate_trips` or `annotate_tours` (each refused, not ignored); no estimation and no tracing; the side trips are one chunk. |
| `trip_mode_choice` | one-zone systems, no transit virtual path builder, no school-escort tours, no estimation, no tracing, no `CHOOSER_COLS_TO_KEEP` and no `annotate_trips` (each is refused, not ignored). |
| `parking_location` | one-zone systems, no alternatives preprocessor, no sample tables, no explicit chunking, no estimation, no tracing, no `annotate_*` tables (each refused, not ignored). |
| `write_trip_matrices` | one-zone systems (tap matrices are skipped there, as ActivitySim's); `SAVE_TRIPS_TABLE` false (refused if true); no `output_file_prefix`. |
| `write_data_dictionary`, `write_tables` | CSV output only (no HDF5 store, no Parquet); `output_tables.sort` and `recode_pipeline_columns` off (each refused, not ignored). |
| `track_skim_usage` | one skim dictionary (a one-zone system). |
