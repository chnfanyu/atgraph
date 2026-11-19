# Changelog

All notable changes to ATGraph are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html). While the version is below 1.0, the
command line, the Python interface and the file formats may still change between minor versions;
every such change is listed under "Changed", and a change of any result is listed under "Results".

## [Unreleased]

The first version.

### Added

- `atgraph run`: the 35 steps of ActivitySim 1.5.1's prototype_arc model, run in shards by worker
  processes, with ActivitySim's arguments, output files and file names.
- Expectation levels `stage1` to `stage4` (`--expect`): the steps behind a boundary computed as
  probabilities, and the trip matrices written as expected trips.
- `atgraph explain`: one household of a finished run, every choice with its alternatives, their
  probabilities and the random number drawn.
- `atgraph verify`: the simulation against ActivitySim 1.5.1, every level against a second
  computation, each comparison with a planted difference it must report.
- `atgraph doctor`: the environment, and what of a model ATGraph runs.
- `atgraph example`: the public prototype_arc examples, assembled from ActivitySim's published files.
- The Python interface: `atgraph.run`, `atgraph.open_run`, `atgraph.verify`, `atgraph.explain`.
- The run manifest (`atgraph-run-manifest-v1`) and the verification report
  (`atgraph-verify-report-v1`).
- A policy compared with the base model: `examples/walk_time_policy.py` prepares one, the scripts in
  `tools/demonstration` make the runs at several seeds and measure the policy's effect and its scatter
  between seeds, simulated and at each level.
