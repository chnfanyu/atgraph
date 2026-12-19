# ATGraph

:::{container} at-lede

ATGraph runs an ActivitySim model with every choice step as an explicit probability model: simulate it, or
switch on an expectation level and get expected trip tables in one run.

:::

```{include} _front-choice.md
```

It takes the model's configuration directories, input tables and skims as they are, and writes its output
tables and trip matrices under their usual names.

```text
$ atgraph example fetch arc-36 arc36
$ atgraph run -c arc36/overlay -c arc36/configs -d arc36/data -o out
$ atgraph explain out --household 45921
$ atgraph verify -c arc36/overlay -c arc36/configs -d arc36/data -w work
```

[Start with the 36-zone example](getting-started/quickstart.md).

## Speed

ARC's model of the Atlanta region at three sizes, each run by ActivitySim and by ATGraph with the same number of
processes, every step simulated.

```{include} _front-speed.md
```

:::{container} at-note

Wall-clock runtime per run. All benchmarks were conducted on the same workstation ({{ hardware_cpu }},
{{ hardware_windows_memory }} RAM). For the full region, ActivitySim ran natively on Windows with chunked processing,
memory-mapped skims, and default library threading. All other runs used Linux (WSL2, {{ hardware_linux_memory }} RAM)
with one thread per process. ATGraph read skims from a persistent store built on an earlier run. Outputs are
compared in [Verify it yourself](#verify-it-yourself).

:::

## Expectation levels

One switch, `--expect`. The steps in front of a level's boundary are simulated once, exactly as without the
switch. The steps behind it are computed as probabilities instead of drawn, and the trip matrices hold expected
trips: the mean of what simulating those steps would give, without their noise. `stage5` and `stage6` reach
further back: every tour takes each of its modes in turn, and at `stage6` each of its stop counts, and the trips
behind each are weighed by its probability.

```{include} _front-levels.md
```

The two blocks hold the steps in front of the stops (the blue end of the second one: the tour and subtour modes that
`stage5` and `stage6` integrate); each square after them is one step of the stops and trips,
where half of a run's choices are made ({{ arc36_trip_level_share }} of the {{ arc36_choices }} choices of a run of the
36-zone example). `stage3` computes {{ arc36_stage3_computed_share }} of all of them as probabilities instead of drawing
them. The right column is how much of the variance between seeds a policy's effect on the trips that start and that
end in each zone keeps at each level, measured on the Fulton subset of the Atlanta region ({{ fulton_policy_seeds }}
seeds). `stage6` is still under development: the hatched parts of its row are what a coming level is to integrate,
the tours' destinations and times, the trips' purposes, and the first stop of each leg with two stops, which
`stage4` and `stage5` compute. Point at a block for its steps.
[More about the levels](user-guide/expectation-levels.md).

What that buys shows when a policy is compared with the base model. Simulated, the comparison is a count of the
trips that happened to change; at a level it is a difference of probabilities, with the same mean.

```{include} _policy-cells.md
```

Simulated, one pair of runs is off the best estimate by {{ policy_region_cells_sim_rms }} walk trips starting in a
zone, root mean square; at `stage3`, by {{ policy_region_cells_stage3_rms }}.
[Comparing a policy with the base model](user-guide/comparing-a-policy.md) has the measurements and the scripts.

## Explain a household

For any household of a finished run: every choice it made, with the alternatives, their probabilities, the random
number drawn and the alternative it selects.

```text
$ atgraph explain out --household 45921 --step tour_mode_choice_simulate --top 4

tour_mode_choice_simulate   tour 5030485 (school)
  a nested logit: the probabilities follow the nests, so they are not a plain function of the utilities shown
  alternative     utility  probability  cumulative
  SHARED2FREE     -1.0369     0.232451    0.232451
  SHARED3FREE     -0.7028     0.405681    0.638132   <- draw 0.357789
  WALK            -4.3037     0.013151    0.651283
  SCHOOL_BUS      -1.0362     0.348405    1.000000
  ... 11 more alternatives (use --top 0 for all)
```

[More about explaining](user-guide/explaining.md).

## Verify it yourself

One command reruns the comparisons on your machine and prints PASS or FAIL. Every comparison is also given a
planted difference that it must report; a comparison that misses its plant counts as no evidence.

| Against ActivitySim 1.5.1, on its public examples | Households | Result |
|---|---|---|
| 36 zones | {{ arc36_households }} | every choice equal; all {{ matrices }} trip matrices identical |
| Fulton County | {{ fulton_subset_households }} | every table and all {{ matrices }} trip matrices identical |
| Full Atlanta region | {{ full_households }} | every choice of {{ full_tours }} tours and {{ full_trips }} trips equal; all {{ matrices }} trip matrices identical |

[How to run it](user-guide/verifying.md), and [what was verified and what was not](validation/index.md).

## Acknowledgements

ATGraph reads [ActivitySim](https://github.com/ActivitySim/activitysim) model configurations and is
verified against ActivitySim 1.5.1, its reference implementation. Its engine reimplements ActivitySim's
model steps and includes functions adapted from its source code (BSD 3-Clause, Copyright (c)
Zephyr Foundation), listed in the [third-party notices](reference/third-party-notices.md). All examples,
validation runs and benchmarks use the Atlanta Regional Commission's (ARC) model of the Atlanta region and
its data, as published in ActivitySim's `prototype_arc` examples. ATGraph is an independent project and is
not affiliated with or endorsed by the ActivitySim consortium, the Zephyr Foundation, or ARC.

The author thanks Dr. Xuesong Zhou (Arizona State University) for his guidance and for the AGLite
prototype that started this project.

```{toctree}
:hidden:

getting-started/index
user-guide/index
how-it-works/index
validation/index
contributing/index
reference/index
```
