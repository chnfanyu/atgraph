# Quickstart: the 36-zone example

The smallest public example of the prototype_arc model has {{ arc36_zones }} zones and {{ arc36_households }}
households. A run of it takes about a minute on a laptop.

## Fetch the example

```text
$ atgraph example fetch arc-36 arc36
```

This puts the model's configuration (`arc36/configs`), its data (`arc36/data`) and three small settings files
(`arc36/overlay`) into `arc36/`, from an installed ActivitySim 1.5.1 or from ActivitySim's repository, and checks
every file against its published checksum.

## Run it

```text
$ atgraph run -c arc36/overlay -c arc36/configs -d arc36/data -o out
```

The arguments are ActivitySim's: configuration directories in order of precedence, the data directory, the output
directory. The default expectation level is `stage3`. When the run ends, `out/` holds the model's tables
(`final_*.csv`), its trip matrices (`trips_*.omx`) with expected trips, and `run_manifest.json`.

For a plain simulation of every step:

```text
$ atgraph run -c arc36/overlay -c arc36/configs -d arc36/data -o out_off --expect off
```

## Look at one household

```text
$ atgraph explain out --household 45921
$ atgraph explain out --household 45921 --step tour_mode_choice_simulate
```

The first command lists every choice the household made, with its probability and the random number drawn; the
second shows every alternative of one step.

## Check it

```text
$ atgraph verify -c arc36/overlay -c arc36/configs -d arc36/data -w work
```

runs the model at every level, computes the levels a second way, compares, and prints PASS or FAIL. It makes
several runs and takes correspondingly longer: {{ arc36_verify_plain_time }} with {{ arc36_verify_workers }} worker
processes on the workstation of [](../user-guide/performance.md). [](../user-guide/verifying.md) says what it does
and what it costs.
