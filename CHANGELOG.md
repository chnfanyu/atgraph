# Changelog

All notable changes to ATGraph are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html). While the version is below 1.0, the
command line, the Python interface and the file formats may still change between minor versions;
every such change is listed under "Changed", and a change of any result is listed under "Results".

## [Unreleased]

## [0.1.0] - 2026-12-13

The first release.

### Added

- `atgraph run`: the 35 steps of ActivitySim 1.5.1's prototype_arc model, run in shards by worker
  processes, with ActivitySim's arguments, output files and file names.
- Expectation levels `stage1` to `stage4` (`--expect`): the steps behind a boundary computed as
  probabilities, and the trip matrices written as expected trips.
- Expectation levels `stage5` and `stage6`: the mode of every tour and at-work subtour and, at `stage6`, the
  stop frequency of every tour, integrated by worlds (every tour through each value in turn, the steps
  between run again, weighed by the value's probability), with a boundary level inside each world (`stage4`'s
  at `stage5`, `stage3`'s at `stage6`). The first shard of every run checks what the method assumes about the
  model on the run's own data and stops the run if the model fails it.
- `atgraph explain`: one household of a finished run, every choice with its alternatives, their
  probabilities and the random number drawn.
- `atgraph verify`: the simulation against ActivitySim 1.5.1, every level against a second
  computation (for `stage5` and `stage6`, the level computed again by passes with its checks on every
  shard), each comparison with a planted difference it must report.
- `atgraph doctor`: the environment, and what of a model ATGraph runs.
- `atgraph example`: the public prototype_arc examples, assembled from ActivitySim's published files.
- The Python interface: `atgraph.run`, `atgraph.open_run`, `atgraph.verify`, `atgraph.explain`.
- The run manifest (`atgraph-run-manifest-v1`) and the verification report
  (`atgraph-verify-report-v1`).
- Faster paths beside the plain code: a specification's rows as one compiled loop, the expected tables'
  small evaluations in batches, and results computed once and shared within a shard. Every one gives the
  plain code's numbers bit for bit; `atgraph run --plain` (or `ATGRAPH_FASTER_PATHS=off`) runs the plain code
  alone, and the run manifest records the setting. The first run with a model compiles its loops and
  later runs load them.
- A policy compared with the base model: `examples/walk_time_policy.py` prepares one, the scripts in
  `tools/demonstration` make the runs at several seeds and measure the policy's effect and its scatter
  between seeds, simulated and at each level.
