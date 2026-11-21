# Comparing a policy with the base model

A policy is the model with something changed: a coefficient, a cost, a network. The question is what the change
does to the trips. This page shows how to ask it, and what an expectation level does to the answer.

## Two runs with the same seed

Put the changed files into a directory of their own and name it first:

```text
$ atgraph run -c arc36/overlay -c arc36/configs -d arc36/data -o base --seed 1
$ atgraph run -c arc36/overlay_walk_time \
      -c arc36/overlay -c arc36/configs -d arc36/data -o policy --seed 1
```

A configuration directory named first has precedence, so the second run is the first with those files replaced.
`examples/walk_time_policy.py` writes the directory used on this page: the model's `trip_mode_choice_coeffs.csv`
with its two walking-time coefficients multiplied by 0.9, so that a minute of walking counts 10% less when the
mode of a trip is chosen.

Give both runs the same seed. The random number a household, person, tour or trip draws in a step is a function
of the seed, the step and who draws ([](../how-it-works/determinism.md)). With the same seed every traveller
therefore has the same random numbers in both runs: where the policy leaves a probability as it was, the choice is
the same, and the difference between the two outputs is what the policy changed and what follows from it.

## What a level does to the difference

Simulated, a trip either keeps its mode or changes it. The policy's effect on a cell of a trip matrix is a count
of trips whose random numbers happen to lie where the probabilities moved. Another seed gives another count: the
effect carries the noise of every step the policy reaches.

With an expectation level, both runs hold expected trips behind the boundary. There the difference between the
two is a difference of probabilities, and no draw is in it. What still varies from seed to seed is what was
simulated in front of the boundary: which tours there are and where they go, and so to whom the policy applies.

The same comparison made at a level is therefore less noisy, by the noise of the steps behind the boundary, and
its mean is the mean of the simulated comparison, because an expected matrix is the mean of the simulated ones.
Both are measured below.

## Measured on the Atlanta region

The policy and the base model were run on the full region ({{ full_households }} households, {{ full_zones }}
zones) at {{ policy_region_seeds }} seeds, simulated and at `stage3`: four runs a seed. Trips are counted as the
model's trip matrices count them, and the shared-ride matrices count vehicles. Each trip is counted once, in the
evening matrices: in this model they hold every trip of the day, because their filter,
`depart >= 33 | depart <= 48` (in `write_trip_matrices_annotate_trips_preprocessor.csv`), holds for every
departure. Summed over the five periods, most trips would be counted twice.

```{include} ../_policy-cells.md
```

Each dot is a zone, and the trips are the walk trips that start in it. Simulated, the pair of runs at seed 1 is off
the best estimate by {{ policy_region_cells_sim_rms }} trips, as the root mean square over the
{{ policy_region_cells }} zones the policy touches; at `stage3` by {{ policy_region_cells_stage3_rms }}. Over all
the trip ends the policy changes ({{ policy_region_end_cells }} counts of trips starting or ending in a zone, by group
of modes) and all seeds, the variance between seeds of the effect at `stage3` is {{ policy_region_left_ends }} of
the simulation's: one `stage3` pair of runs has the scatter of the mean of about {{ policy_region_pairs_ends }}
simulated pairs. Over the flows between the region's counties it is {{ policy_region_left_county }}.

```{include} ../_policy-seeds.md
```

For a mode's total the difference is larger. The policy adds {{ policy_region_walk_effect }} walk trips. Simulated
pairs of runs said between {{ policy_region_walk_sim_low }} and {{ policy_region_walk_sim_high }}, a standard
deviation of {{ policy_region_walk_sim_sd }}; `stage3` pairs between {{ policy_region_walk_stage3_low }} and
{{ policy_region_walk_stage3_high }}, a standard deviation of {{ policy_region_walk_stage3_sd }}. For the totals of
the three large modes the variance at `stage3` is {{ policy_region_left_totals }} of the simulation's.

A small effect is where the difference decides. The policy's effect on the walk-to-transit trips is
{{ policy_region_transit_effect }} trips. Simulated pairs said between {{ policy_region_transit_sim_low }} and
{{ policy_region_transit_sim_high }}; `stage3` pairs between {{ policy_region_transit_stage3_low }} and
{{ policy_region_transit_stage3_high }}.

**The mean is the same.** Seed by seed, a simulated effect and the `stage3` effect have the same simulated front,
so their difference is the noise of the steps behind the boundary alone, and its mean over the seeds must be zero
within its own scatter. Summed over the trip ends, the squared gaps between the two means are
{{ policy_region_means_ratio }} times what equal means give with that scatter, and no mode's total differs by more
than {{ policy_region_means_t }} of its standard errors.

On the Fulton subset, at {{ fulton_policy_seeds }} seeds and every level, the squared gaps over the trip ends by
zone are {{ fulton_policy_means_ratio_low }} to {{ fulton_policy_means_ratio_high }} times what equal means give
([every level, with its cost](expectation-levels.md#what-a-level-buys-and-costs)). One mode total stands out
there: drive alone, by {{ fulton_policy_drive_t }} standard errors. Those eight simulated pairs happened to lie
close together, so their spread understates the error of their mean. At {{ fulton_policy_more_seeds }} seeds the
gap is {{ fulton_policy_more_drive_gap }} trips with a standard error of {{ fulton_policy_more_drive_se }}. With a
few seeds, check a gap that looks large on more seeds before reading it as a difference.

## A larger change

On the 36-zone example the comparison was also made with the two coefficients multiplied by 1.5 instead of 0.9,
at {{ policy36_strong_seeds }} seeds. With 0.9 the effect on the walk trips there is {{ policy36_walk_effect }};
with 1.5 it is {{ policy36_strong_walk_effect }}, with a standard deviation between seeds of
{{ policy36_strong_walk_sim_sd }} simulated and {{ policy36_strong_walk_stage3_sd }} at `stage3`. Over the flows
between zones the variance at `stage3` is {{ policy36_strong_left_flows }} of the simulation's with 1.5, and
{{ policy36_stage3_left_flows }} with 0.9.

The effect is more than three times as large, and the simulation's scatter is not. As a share of the effect on
the walk trips, the simulated standard deviation is {{ policy36_strong_walk_sim_relative }} with the larger change
and {{ policy36_walk_sim_relative }} with the smaller one; at `stage3` it is
{{ policy36_strong_walk_stage3_relative }} with the larger and {{ policy36_walk_stage3_relative }} with the smaller.
The smaller the change a policy makes, the more of a simulated answer is noise.

## Where the policy acts

A level removes the noise of the steps behind its boundary, and only of those. The policy of this page acts on
the mode choice of trips and, through its logsum, on the destinations of stops: steps that `stage3` computes as
probabilities, except for the stops it still simulates. A policy that acts in front of the boundary, on car
ownership or on the destinations and modes of tours, changes what is simulated in both runs. With the same seed
the comparison still has every traveller's random numbers in common, and the noise of those steps is in it at
every level.

The tables of a run hold what was simulated, at every level. A comparison of trip tables is a comparison of
simulated trips; the expected trips are in the matrices.

## Compute it again

The numbers and figures of this page come from three scripts of the repository. The region's runs need a
workstation; they were made two at a time, with 12 worker processes each, and with shadow pricing on, as the
[performance page](performance.md) measures the region:

```text
$ atgraph example fetch arc-full arc_full
$ mkdir arc_full/overlay_shadow_pricing
$ printf 'inherit_settings: True\nuse_shadow_pricing: True\n' > arc_full/overlay_shadow_pricing/settings.yaml
$ python examples/walk_time_policy.py arc_full
$ python tools/demonstration/runs.py work -c arc_full/overlay_shadow_pricing -c arc_full/overlay \
      -c arc_full/configs -d arc_full/data --policy arc_full/overlay_walk_time --seeds 1-8 \
      --levels off,stage3 --ends zone_id --by county --by areatype --workers 12 --jobs 2
$ python tools/demonstration/policy_effect.py work/flows report.json --ends zone_id --periods EV
```

`runs.py` makes the runs and keeps of each one its trip matrices summed over groups of zones (`aggregate.py`):
here every zone's trip ends, and the flows between counties and between area types. `policy_effect.py` reads
those and writes the effect at every seed, the scatter between seeds, and the comparison of the two means;
`--periods EV` counts every trip once, as above. `tools/make_policy_figure.py --from work/flows` draws the two
figures from the same files.

The 36-zone example runs on a laptop and shows the same:

```text
$ atgraph example fetch arc-36 arc36
$ python examples/walk_time_policy.py arc36
$ python tools/demonstration/runs.py work36 -c arc36/overlay -c arc36/configs -d arc36/data \
      --policy arc36/overlay_walk_time --seeds 1-8 --levels off,stage3 --by zone_id --ends zone_id
$ python tools/demonstration/policy_effect.py work36/flows report36.json --by zone_id --periods EV
```

There, at {{ policy_seeds }} seeds, the policy adds {{ policy36_walk_effect }} walk trips, with a standard deviation
between seeds of {{ policy36_walk_sim_sd }} simulated and {{ policy36_walk_stage3_sd }} at `stage3`; over the flows
between zones the variance at `stage3` is {{ policy36_stage3_left_flows }} of the simulation's, and over the totals
of the three large modes {{ policy36_stage3_left_totals }}.
