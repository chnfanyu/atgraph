<picture>
  <source media="(max-width: 680px)" srcset="docs/_static/atgraph-studio/cover-mobile.png">
  <img alt="ATGraph. ATGraph represents each choice step in an activity-based travel model as an explicit probability model. Simulate choices from the model&#x27;s own probabilities, or select an expectation level to compute expected trip tables in one run." src="docs/_static/atgraph-studio/cover.png" width="100%">
</picture>

[Install](#install) &middot; [How it works](#how-it-works) &middot; [Documentation](#documentation)

```text
$ atgraph example fetch arc-36 arc36
$ atgraph run -c arc36/overlay -c arc36/configs -d arc36/data -o out
$ atgraph explain out --household 45921
$ atgraph verify -c arc36/overlay -c arc36/configs -d arc36/data -w work
```

It takes the model's configuration directories, input tables and skims as they are, and writes its
output tables and trip matrices under their usual names.

> **Status: 0.1.0, the first release.** It runs the 35 steps of [ActivitySim's `prototype_arc`](https://github.com/ActivitySim/activitysim/tree/v1.5.1/activitysim/examples/prototype_arc) model.
> Below version 1.0, commands and file formats may still change.

## Speed comparison

ARC's model of the Atlanta region at three sizes, each run by ActivitySim and by ATGraph with the same number of
processes, every step simulated:

![Full Atlanta region, six processes each: ActivitySim 1.5.1 10 h 15 min, ATGraph 39 min 5 s, 15.7 times faster; Fulton County, one process each: ActivitySim 1.5.1 19 min 8 s, ATGraph 3 min 39 s, 5.2 times faster; 36 zones, one process each: ActivitySim 1.5.1 5 min 58 s, ATGraph 1 min 16 s, 4.7 times faster](docs/_static/atgraph-studio/speed-comparison.svg)

<sub>Wall-clock runtime per run. All benchmarks were conducted on the same workstation
(<!--n:hardware_cpu-->Intel Core i9-13900KS, 32 logical CPUs<!--/n-->, <!--n:hardware_windows_memory-->128 GiB<!--/n--> RAM).
For the full region, ActivitySim ran natively on Windows with Sharrow disabled, using chunked processing, memory-mapped skims,
and default library threading. All other runs used Linux (WSL2, <!--n:hardware_linux_memory-->108 GiB<!--/n--> RAM) with one thread per process.
ATGraph read skims from a persistent store built on an earlier run. Outputs are compared in <a href="#verifying-the-results">Verifying the results</a>.</sub>

## One trip, counted two ways

ATGraph uses the model's mode choice probabilities to compute each trip's expected contribution to regional trip tables, eliminating noise from the mode choice draw.

![Draw one mode. Count the whole trip in that mode. Draw 0.774 selects SHARED3FREE. Split the trip count across modes according to their probabilities.](docs/_static/atgraph-studio/one-trip.svg)

## Expectation level design

Use `--expect` to select an expectation level. ATGraph simulates the steps up to that level&rsquo;s
boundary once, then computes expected trip counts from the probabilities of the remaining choices.
Each matrix cell holds the mean count you would get by repeatedly simulating those later choices,
without their sampling noise.
`stage5` and `stage6` reach further back: every tour takes each of its modes in turn, and at `stage6`
each of its stop counts, and the trips behind each are weighed by its probability.

![The model's steps at every expectation level: simulated, or computed as exact expectations, and how much of the noise in a policy's effect each level leaves](docs/_static/atgraph-studio/expectation-levels.svg)

In the 36-zone example, `stage3` computes expected trip counts directly from choice probabilities,
so <!--n:arc36_stage3_computed_share-->33%<!--/n--> of all model choices require no random draw.

ATGraph runs of the full Atlanta region:

| `--expect` | Workers | Wall time |
| --- | --- | --- |
| `off` | <!--n:full_workers-->16<!--/n--> | <!--n:full_simulation_time-->26 min 1 s<!--/n--> |
| `stage1` | <!--n:full_workers-->16<!--/n--> | <!--n:full_stage1_time-->26 min 27 s<!--/n--> |
| `stage2` | <!--n:full_workers-->16<!--/n--> | <!--n:full_stage2_time-->34 min 33 s<!--/n--> |
| `stage3` | <!--n:full_workers-->16<!--/n--> | <!--n:full_stage3_time-->53 min 14 s<!--/n--> |
| `stage5` | <!--n:server_workers-->120<!--/n--> <sup>1</sup> | <!--n:server_stage5_time-->1 h 5 min<!--/n--> |
| `stage6` | <!--n:server_workers-->120<!--/n--> <sup>1</sup> | <!--n:server_stage6_time-->2 h 36 min<!--/n--> |

<sub><sup>1</sup> On a server with <!--n:server_cores-->128<!--/n--> cores; the other rows on the workstation above.</sub>

At its peak the simulation had <!--n:full_simulation_memory-->41 GiB<!--/n--> of memory in use and the `stage3` run <!--n:full_stage3_phases_memory-->47 GiB<!--/n-->.
On the same workstation, ActivitySim 1.5.1 ran out of memory on the full region with <!--n:speed_region_activitysim_oom_processes-->10<!--/n--> processes, and with <!--n:speed_region_processes-->6<!--/n--> at a chunk size of <!--n:speed_region_activitysim_oom_chunk-->40 GB<!--/n-->; it finished with <!--n:speed_region_processes-->6<!--/n--> at <!--n:speed_region_activitysim_chunk-->20 GB<!--/n-->.
[Performance and hardware](docs/user-guide/performance.md) has the rest: every level on the workstation, memory by phase, disk.

## Computing expected trip counts with dynamic programming

By merging paths that reach the same timing state, ATGraph computes exact expected trip counts
without enumerating every combination of choices on a tour.

![One tour of four trips: simulated, the run follows one path through the periods its trips depart in; expected, every path is summed, through the states they share](docs/_static/atgraph-studio/trip-timing.svg)

Consider a tour with several stops. Choice models describe how the traveler divides time across
the tour, how long each stop lasts, which mode they use for each trip, and where they park if they drive.
The combinations multiply with each trip. Exhaustive enumeration would evaluate them all.

ATGraph avoids exhaustive enumeration. When different schedules give the remaining steps the same inputs,
it computes their shared contribution once and weights it by their combined probability.
The expected trip counts remain exact.
[How it is computed](docs/how-it-works/boundary-and-levels.md#how-the-expectation-is-computed).

<a name="utility-evaluations"></a>

<picture>
  <source media="(max-width: 650px)" srcset="docs/_static/atgraph-studio/utility-evaluations-mobile.svg">
  <img src="docs/_static/atgraph-studio/utility-evaluations.svg" alt="Median utility evaluations by number of trips. At 7 trips per tour, exhaustive enumeration requires 5,935,000,000 and dynamic programming requires 4,298. Both series use the same logarithmic axis.">
</picture>

## Policy effects with less simulation noise

Suppose a new policy gives walking time less weight in trip mode choice. Each dot represents one zone. The y-axis shows the change in walk trips starting there for a pair of base and policy runs with the same seed. The x-axis shows the average change across other seeds.

![The policy's effect on the walk trips that start in each zone, as one pair of runs shows it, against the mean of the other stage3 pairs. Simulated, the dots scatter widely around the diagonal; at stage3 they lie close to it.](docs/_static/atgraph-studio/policy-comparison.svg)

Across zones, the root mean square error is <!--n:policy_region_cells_sim_rms-->3.5<!--/n--> walk trips for one simulated pair of runs and <!--n:policy_region_cells_stage3_rms-->1.7<!--/n--> for one `stage3` pair. [Policy comparison and measurements](docs/user-guide/comparing-a-policy.md)

## Tracing a household's choices

`atgraph explain` reports the alternatives, probabilities, random draw and selected alternative
for a simulated household choice. This example traces the mode choice for a school tour.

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

## Verifying the results

`atgraph verify` reruns the comparisons on your machine and prints PASS or FAIL.
Every comparison is also given a planted difference that it must report; a comparison that misses
its plant counts as no evidence.

Against ActivitySim 1.5.1 itself, on its three public prototype_arc examples:

| Example | Households | Result |
| --- | --- | --- |
| 36 zones | <!--n:arc36_households-->24,061<!--/n--> | every choice equal; <!--n:arc36_float_cells-->221<!--/n--> reported logsums differ in their last bits (at most <!--n:arc36_float_max-->5.3e-15<!--/n-->); all <!--n:matrices-->70<!--/n--> trip matrices identical |
| Fulton County | <!--n:fulton_subset_households-->51,919<!--/n--> | every table and all <!--n:matrices-->70<!--/n--> trip matrices identical |
| Full Atlanta region | <!--n:full_households-->2,123,743<!--/n--> | every choice of <!--n:full_tours-->6,592,528<!--/n--> tours and <!--n:full_trips-->18,718,825<!--/n--> trips equal; reported logsums differ in their last bits (at most <!--n:full_float_max-->7.1e-15<!--/n-->); all <!--n:matrices-->70<!--/n--> trip matrices identical |

Each expectation level is verified against a second, independent computation of the same expected
tables: every cell agrees to about fifteen digits. What was compared, how, and what was not verified is
in [the validation page](docs/validation/index.md).

## How it works

Every step of the model is a module that returns what it computed: for each chooser the utilities and
probabilities of its alternatives, the random number it drew, and its choice. Simulation draws from
these probabilities with the same random numbers as the reference implementation. An expectation
level uses the same probabilities without drawing. `explain` prints them. The households are run in
shards by worker processes; a household's choices do not depend on its shard.

[Architecture](docs/how-it-works/architecture.md) is the page to start with if you want to read the
code.

## Scope

ATGraph 0.1 has the steps and settings the prototype_arc model uses, for one-zone systems. A step, a
setting or a model structure it does not have is refused by name; nothing is skipped or approximated.
`atgraph doctor -c CONFIGS` says what of your model it runs.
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

Online at <https://chnfanyu.github.io/atgraph/>. The same pages are in `docs/`:
[getting started](docs/getting-started/quickstart.md), the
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

If you use ATGraph in your work, please cite it using [CITATION.cff](CITATION.cff).

## Acknowledgements

ATGraph reads [ActivitySim](https://github.com/ActivitySim/activitysim) model configurations and is
verified against ActivitySim 1.5.1, its reference implementation. Its engine reimplements ActivitySim's
model steps and includes functions adapted from its source code (BSD 3-Clause, Copyright (c)
Zephyr Foundation), listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). All examples, validation
runs and benchmarks use the Atlanta Regional Commission's (ARC) model of the Atlanta region and its data,
as published in ActivitySim's `prototype_arc` examples. ATGraph is an independent project and is not
affiliated with or endorsed by the ActivitySim consortium, the Zephyr Foundation, or ARC.

The author thanks Dr. Xuesong Zhou (Arizona State University) for his guidance and for the AGLite
prototype that started this project.
