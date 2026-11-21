# ATGraph

ATGraph runs an ActivitySim model with every choice step as an explicit probability model: simulate
it, or switch on an expectation level and get expected trip tables in one run.

```text
$ atgraph example fetch arc-36 arc36
$ atgraph run -c arc36/overlay -c arc36/configs -d arc36/data -o out
$ atgraph explain out --household 45921
$ atgraph verify -c arc36/overlay -c arc36/configs -d arc36/data -w work
```

It takes the configuration directories, input tables and skims of an ActivitySim model as they are,
and writes the tables and trip matrices that ActivitySim writes, under the same names.

![One trip of the 36-zone example, counted two ways: simulated, the random number falls on one mode; expected, the trip is counted in every mode by its probability](docs/_static/front-choice.svg)

> **Status: pre-release.** Version 0.1 runs the 35 steps of ActivitySim 1.5.1's prototype_arc model.
> The command line and the file formats may still change.

## Three things you can see

**Expectation levels.** One switch, `--expect`. The steps in front of the level's boundary are
simulated once; the steps behind it are computed as probabilities instead of drawn, and the trip
matrices hold expected trips: the mean of what simulating those steps would give, without their noise.

![The model's steps at every expectation level, simulated or computed as probabilities: the long-term and day-pattern steps are simulated at every level; stage1 computes trip mode and parking, stage2 adds trip scheduling and departure, stage3 (the default) the last stop of each tour leg, stage4 the first stop of each leg with two stops; the right column shows how much of the noise in a policy's effect each level leaves, on the Fulton subset of the Atlanta region](docs/_static/front-levels.svg)

Half of a run's choices are made in the steps of stops and trips (<!--n:arc36_trip_level_share-->49%<!--/n--> on the 36-zone example);
`stage3` computes <!--n:arc36_stage3_computed_share-->33%<!--/n--> of all of them as probabilities instead of drawing them.

What that buys shows when a policy is compared with the base model, both run with the same seed. Simulated,
the comparison is a count of the trips that happened to change; at a level it is a difference of probabilities,
with the same mean.

![A policy's effect on the walk trips that start in each zone of the Atlanta region, as one pair of runs shows it, against the best estimate: simulated, the dots scatter widely; at stage3 they lie close to the diagonal](docs/_static/policy-cells.svg)

Each dot is a zone of the Atlanta region. Simulated, one pair of runs is off the best estimate by
<!--n:policy_region_cells_sim_rms-->3.5<!--/n--> walk trips starting in a zone, root mean square; at `stage3`, by
<!--n:policy_region_cells_stage3_rms-->1.7<!--/n-->. [Comparing a policy with the base model](docs/user-guide/comparing-a-policy.md)
has the measurements and the scripts to compute them again.

**Explain a household.** For any household of a finished run, every choice it made: the alternatives,
their probabilities, the random number drawn and the alternative it selects.

```text
$ atgraph explain out --household 45921 --step tour_mode_choice_simulate --top 4

household 45921   3 persons, home zone 106   seed 0, expectation stage3

tour_mode_choice_simulate   tour 5030485 (school)
  a nested logit: the probabilities follow the nests, so they are not a plain function of the utilities shown
  alternative     utility  probability  cumulative
  SHARED2FREE     -1.0369     0.232451    0.232451
  SHARED3FREE     -0.7028     0.405681    0.638132   <- draw 0.357789
  WALK            -4.3037     0.013151    0.651283
  SCHOOL_BUS      -1.0362     0.348405    1.000000
  ... 11 more alternatives (use --top 0 for all)
```

**Verify it yourself.** One command reruns the comparisons on your machine and prints PASS or FAIL.
Every comparison is also given a planted difference that it must report; a comparison that misses
its plant counts as no evidence.

## Verified

Against ActivitySim 1.5.1 itself, on its three public prototype_arc examples:

| Example | Households | Result |
|---|---|---|
| 36 zones | <!--n:arc36_households-->24,061<!--/n--> | every choice equal; <!--n:arc36_float_cells-->221<!--/n--> reported logsums differ in their last bits (at most <!--n:arc36_float_max-->5.3e-15<!--/n-->); all <!--n:matrices-->70<!--/n--> trip matrices identical |
| Fulton County, every eighth household | <!--n:fulton_subset_households-->51,919<!--/n--> | every table and all <!--n:matrices-->70<!--/n--> trip matrices identical |
| The Atlanta region | <!--n:full_households-->2,123,743<!--/n--> | every choice of <!--n:full_tours-->6,592,528<!--/n--> tours and <!--n:full_trips-->18,718,825<!--/n--> trips equal; reported logsums differ in their last bits (at most <!--n:full_float_max-->7.1e-15<!--/n-->); all <!--n:matrices-->70<!--/n--> trip matrices identical |

Each expectation level is verified against a second, independent computation of the same expected
tables: every cell agrees to about fifteen digits. What was compared, how, and what was not verified is
in [the validation page](docs/validation/index.md).

## Performance

ARC's model of the Atlanta region at three sizes, each run by ActivitySim and by ATGraph with the same number of
processes, every step simulated:

![Wall time of the same model run by ActivitySim 1.5.1 and by ATGraph with the same number of processes, on the three examples](docs/_static/front-speed.svg)

<sub>Wall-clock runtime per run. All benchmarks were conducted on the same workstation (<!--n:hardware_cpu-->Intel Core i9-13900KS, 32 logical CPUs<!--/n-->,
<!--n:hardware_windows_memory-->128 GiB<!--/n--> RAM). For the full region, ActivitySim ran natively on Windows with chunked processing, memory-mapped skims,
and default library threading. All other runs used Linux (WSL2, <!--n:hardware_linux_memory-->108 GiB<!--/n--> RAM) with one thread per process.
ATGraph read skims from a persistent store built on an earlier run. Outputs are compared in [Verified](#verified).</sub>

With <!--n:full_workers-->16<!--/n--> worker processes the region takes, by the system clock:

| `--expect` | Wall time |
|---|---|
| `off` | <!--n:full_simulation_time-->26 min 1 s<!--/n--> |
| `stage1` | <!--n:full_stage1_time-->26 min 27 s<!--/n--> |
| `stage2` | <!--n:full_stage2_time-->34 min 33 s<!--/n--> |
| `stage3` | <!--n:full_stage3_time-->53 min 14 s<!--/n--> |

At its peak the simulation had <!--n:full_simulation_memory-->41 GiB<!--/n--> of memory in use and the `stage3` run <!--n:full_stage3_phases_memory-->47 GiB<!--/n-->.
[Performance and hardware](docs/user-guide/performance.md) has the rest: memory by phase, disk, `stage4`.

## How it works

Every step of the model is a module that returns what it computed: for each chooser the utilities and
probabilities of its alternatives, the random number it drew, and its choice. Simulation draws from
the probabilities, exactly as ActivitySim does, with ActivitySim's random numbers. An expectation
level uses the same probabilities without drawing. `explain` prints them. The households are run in
shards by worker processes; a household's choices do not depend on its shard.

[Architecture](docs/how-it-works/architecture.md) is the page to start with if you want to read the
code.

## Scope

ATGraph 0.1 has the steps and settings the prototype_arc model uses, for one-zone systems, and gives
ActivitySim 1.5.1's results. A step, a setting or a model structure it does not have is refused by
name; nothing is skipped or approximated. `atgraph doctor -c CONFIGS` says what of your model it runs.
See [Compatibility](docs/user-guide/compatibility.md).

## Install

Linux x86-64 (including WSL2), Python 3.11 or 3.10.

```text
$ python3.11 -m venv atgraph-env && . atgraph-env/bin/activate
$ pip install -r requirements/py311.txt
$ pip install --no-deps .
$ atgraph doctor
```

`requirements/py311.txt` (and `py310.txt` for Python 3.10) pins the library versions the results were
verified with; `atgraph doctor` tells you whether your environment is one of them.

## Documentation

In `docs/`: [getting started](docs/getting-started/quickstart.md), the
[user guide](docs/user-guide/index.md), [how it works](docs/how-it-works/index.md),
[validation](docs/validation/index.md), [contributing](docs/contributing/index.md) and the
[reference](docs/reference/index.md). Build the site with `pip install '.[docs]'` and
`python -m sphinx docs docs/_build/html`.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). The first rule: a change must not change a result unless that
is its stated purpose, and the tests hold fingerprints of the outputs to keep it so.

## License

ATGraph is released under the BSD 3-Clause License. Copyright (c) 2026, Fan Yu. See [LICENSE](LICENSE),
and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for third-party material and its licenses.

## Citation

If you use ATGraph in your work, please cite it using [CITATION.cff](CITATION.cff), which also gives
the reference for ActivitySim.

## Acknowledgements

ATGraph reads [ActivitySim](https://github.com/ActivitySim/activitysim) model configurations and is
verified against ActivitySim 1.5.1, its reference implementation. Its engine reimplements ActivitySim's
model steps and includes functions adapted from ActivitySim's source code (BSD 3-Clause, Copyright (c)
Zephyr Foundation), listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). All examples, validation
runs and benchmarks use the Atlanta Regional Commission's (ARC) model of the Atlanta region and its data,
as published in ActivitySim's `prototype_arc` examples.

ATGraph is an independent project and is not affiliated with or endorsed by the ActivitySim consortium,
the Zephyr Foundation, or ARC.
