# Outputs

A run writes into its output directory what ActivitySim writes there, under the same names:

| File | Content |
|---|---|
| `final_*.csv` | The model's tables, as `output_tables` in the settings names them. |
| `*.omx` | The trip matrices, as `write_trip_matrices.yaml` names them. Trips with `--expect off`, expected trips with a level. |
| `data_dict.csv`, `data_dict.txt` | The data dictionary. |
| `skim_usage.txt` | The skims the run looked up. |
| `run_manifest.json` | What ran. See [](../reference/run-manifest.md). |
| `atgraph/` | The run's working records: the plan, the runner's record, what was synchronized across shards, the log. |

With `--expect off` the tables, the data dictionary, the skim usage and every matrix are ActivitySim's, value for
value; see [](../validation/index.md). One column differs by design: the `timestamp` of `final_checkpoints.csv`
is empty, because a run's steps happen in many processes at once and a checkpoint has no single time.

With a level on, the tables end at the level's boundary; see [](expectation-levels.md).

`atgraph/` is what `atgraph explain` and `--resume` read. Its large files (every shard's state after every phase,
and the level's tables before they are written as matrices) are removed when the run completes unless
`--keep-states` is given. It records the locations of the inputs on your machine; `run_manifest.json` does not,
and is the file to share.
