# Run manifest

Every run writes `run_manifest.json` beside its outputs. It says what ran, on what, with which software, and
what came out, and it holds no path, user name or machine name: it can be published with the results.

The format is `atgraph-run-manifest-v1`. Its keys are part of the public interface: a key is not removed or given
another meaning without a new format name.

| Key | Content |
|---|---|
| `format` | `"atgraph-run-manifest-v1"` |
| `atgraph_version` | the version of ATGraph that made the run |
| `status` | `"completed"`; a run that did not complete writes no manifest |
| `started`, `finished` | local times with their offset from UTC |
| `wall_clock_seconds` | from `started` to `finished`, by the system clock |
| `command` | `expect`, `workers`, `shards`, `seed`, as they were in force (defaults filled in) |
| `model` | `steps` (the model's list), `households`, `use_shadow_pricing` |
| `expectation` | see below |
| `inputs` | see below |
| `outputs` | every file of the output directory: `bytes` and `sha256`, or `content_sha256` for a matrix file |
| `environment` | see below |
| `timing` | seconds by the system clock: `phases` (each phase of the run), `outputs` (writing them), and with a level `expectation_in_workers` (the level's work, summed over the workers) |

## expectation

| Key | Content |
|---|---|
| `level` | `"off"` or `"stage1"` .. `"stage6"` |
| `integrated` | what was computed as probabilities, in words; empty for `off` |
| `simulated_through` | the last step that was simulated |
| `integrated_stops` | the stops integrated over at `stage3` and `stage4`; 0 at the other levels (`stage5` and `stage6` integrate stops inside each of their worlds) |
| `tables`, `cells` | the number of expected tables that have cells, and the number of their cells (the origin-destination pairs that received a term) |
| `expected_total` | the sum of all expected tables, before the division by the sample rate |

## inputs

| Key | Content |
|---|---|
| `configs` | per configuration directory, in order of precedence: its name, the number of files, and one SHA-256 over the names and contents of all its files |
| `tables` | per input table file: `bytes`, `sha256` |
| `skims` | per skim file: `bytes`, `sha256` |

Two runs with equal `inputs`, `command.seed` and `command.shards` are runs of the same plan.

## environment

| Key | Content |
|---|---|
| `python`, `implementation` | the interpreter |
| `packages` | the versions of the numerical libraries |
| `platform`, `libc`, `processor`, `logical_cpus` | the machine, without its name |
| `numerical_settings` | the settings in force: threads, processor features, hash seed |
| `faster_paths` | which of the faster ways of computing the same numbers were on: `compile`, `batch`, `share` (all on unless `--plain`) |
| `verified_environment` | whether the versions are those the results were verified with |

## Matrix files

An OMX file is an HDF5 file, and its bytes hold the time it was written. The manifest therefore records a
SHA-256 of the file's content: every matrix in name order (its name, shape, type and values), then every zone
mapping. Two runs with equal matrices have equal `content_sha256`.
