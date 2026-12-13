# Python interface

```python
import atgraph
```

The interface is small on purpose: what the command line does, callable from a program, and a reader for a
finished run. Everything else in the package is internal and may change between versions.

`run`, `verify` and `explain` start the command line in a process of its own. A result therefore never depends on
what your program has loaded: the numerical libraries are used the way the command line sets them up, whatever
threads or settings your own copies have.

## atgraph.run

```python
atgraph.run(configs, data, output, expect="stage3", *, workers=None, shards=None, seed=None,
            cache_dir=None, cpus=None, keep_states=False, resume=False, plain=False,
            quiet=False) -> atgraph.Run
```

Runs a model as `atgraph run` does and returns the finished run. `configs` is a configuration directory or a list
of them in order of precedence. `cpus` is a string such as `"0-15"` or a list of CPU numbers. `plain` runs the
plain code alone, as `--plain` does ([](../how-it-works/speed.md)). The command's progress goes to standard output
unless `quiet`. Raises `atgraph.Error` when the run fails.

```python
run = atgraph.run(["arc36/overlay", "arc36/configs"], "arc36/data", "out", expect="stage3", workers=8)
```

## atgraph.open_run

```python
atgraph.open_run(output) -> atgraph.Run
```

A finished run, read from its output directory.

## atgraph.Run

| | |
|---|---|
| `run.path` | the output directory |
| `run.manifest` | the content of `run_manifest.json`, a dictionary ([](run-manifest.md)) |
| `run.level` | `"off"` or `"stage1"` .. `"stage6"` |
| `run.files` | the names of the output files |
| `run.table(name)` | an output table as a pandas DataFrame; `run.table("trips")` reads `final_trips.csv` |
| `run.matrices(file)` | the matrices of a matrix file: `{name: array}`, each zones by zones, rows the origins |
| `run.zones(file)` | the zone ids of the rows and columns of that file's matrices |

With a level on, the tables hold what was simulated and the matrices hold expected trips; see
[](../user-guide/expectation-levels.md).

```python
run = atgraph.open_run("out")
am = run.matrices("trips_am.omx")
zones = run.zones("trips_am.omx")
drive_alone = am["DRIVEALONEFREE_AM"]  # expected trips, origin by destination
print(drive_alone.sum(), zones[drive_alone.sum(axis=1).argmax()])
```

## atgraph.verify

```python
atgraph.verify(configs, data, work, *, levels=None, activitysim=False, reference=None,
               skip_boundary=False, workers=None, shards=None, seed=None, cache_dir=None,
               cpus=None, quiet=False) -> dict
```

Verifies a model as `atgraph verify` does and returns the report, the content of `verify_report.json`. Its
`"verdict"` is `"PASS"`, `"FAIL"` or `"INVALID"`; none of the three raises. `atgraph.Error` is raised when the
verification could not be made.

## atgraph.explain

```python
atgraph.explain(output, household) -> dict
```

One household of a finished run, as `atgraph explain --json` prints it:

| Key | |
|---|---|
| `household`, `persons`, `home_zone`, `seed`, `level` | the household and the run |
| `choices` | a list, in the model's order: `step`, `who`, `alternatives`, `utilities`, `probabilities`, `draw`, `chosen` (an index into `alternatives`), `note` |
| `behind` | for a run with a level: per trip the probabilities of its departure periods and modes, the stops integrated over with their zones, and the household's share of the expected matrices |
| `replay_equals_run` | per table, whether the replay's rows of the household are the run's |

## atgraph.Error

Raised by the functions above when a command could not do what was asked. The message is the command's own last
line.

## atgraph.\_\_version\_\_

The version of the package, a string.
