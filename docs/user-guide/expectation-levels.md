# Expectation levels

An expectation level moves a boundary into the model's list of steps. The steps in front of the boundary are
simulated, once, exactly as with `--expect off`. The steps behind it are not simulated: for every tour and trip,
their probabilities are computed, and the trip matrices are filled with expected trips.

| `--expect` | Simulated through | Computed as probabilities |
|---|---|---|
| `off` | every step | nothing |
| `stage1` | trip departure | trip mode choice, parking location |
| `stage2` | trip purpose and destination | and trip scheduling and trip departure |
| `stage3` (default) | trip purpose and destination | and the last stop of each tour leg, over the zones sampled for it |
| `stage4` | trip purpose and destination | and the first stop of each leg with two stops |
| `stage5` | trip purpose and destination, in every world | as `stage4`, and the mode of every tour and at-work subtour, by worlds |
| `stage6` | trip purpose and destination, in every world | as `stage3`, and the mode of every tour and subtour and the stops of every tour leg, by worlds |

`stage5` and `stage6` reach back to choices that decide what the trips are: the mode of each tour and, at `stage6`,
the number of stops on each of its legs. A run takes every tour through each of its modes (and, at `stage6`, each of
its stop counts) in turn, in *worlds*: the steps between run again in each world, with the run's own random numbers,
and the world's tables are weighted by the probabilities of the choices it gave each tour. [](../how-it-works/worlds.md)
has the method.

## What the matrices mean

With a level on, a cell of a trip matrix is the expected number of trips: the mean, over everything the steps
behind the boundary could have drawn, of the trips a simulation would have counted there, given what was
simulated in front of the boundary. It is computed exactly, not sampled. At `stage5` and `stage6` it is the mean over
the choices the worlds integrate as well, given every other random number of the run.

A simulated matrix is one draw; it has the noise of a draw in every cell. An expected matrix has none of the noise
of the steps behind the boundary. The deeper the level, the more of the noise is gone, and the longer the run.

## What the tables hold

The output tables hold what was simulated. With a level on, the trips have their purposes and destinations (and,
at `stage1`, their departures), and no mode or parking zone: no mode was drawn. At `stage5` and `stage6` the tables are
those of the run's own draw of the integrated choices, before the worlds. At `stage3` and `stage4` the trips
table has two more columns:

- `destination_expected`: the trip's destination is a stop the level integrated over. The table shows the zone
  that was drawn; the matrices spread the trip over the zones that were sampled for the stop, by their
  probabilities.
- `origin_expected`: the trip starts at such a stop.

## What a level buys and costs

Measured on the Fulton subset ({{ fulton_subset_households }} households, 8 worker processes), with the policy of
[Comparing a policy with the base model](comparing-a-policy.md) run against the base model at
{{ fulton_policy_seeds }} seeds:

| `--expect` | Wall time | Memory in use at its peak | Noise left in the policy's effect |
|---|---|---|---|
| `off` | {{ fulton_simulation_time }} | {{ fulton_simulation_memory }} | 100% |
| `stage1` | {{ fulton_stage1_time }} | {{ fulton_stage1_memory }} | {{ fulton_policy_stage1_left }} |
| `stage2` | {{ fulton_stage2_time }} | {{ fulton_stage2_memory }} | {{ fulton_policy_stage2_left }} |
| `stage3` | {{ fulton_stage3_time }} | {{ fulton_stage3_memory }} | {{ fulton_policy_stage3_left }} |
| `stage4` | {{ fulton_stage4_time }} | {{ fulton_stage4_memory }} | {{ fulton_policy_stage4_left }} |
| `stage5` | {{ fulton_stage5_time }} | {{ fulton_stage5_memory }} | {{ fulton_policy_stage5_left }} |
| `stage6` | {{ fulton_stage6_time }} | {{ fulton_stage6_memory }} | {{ fulton_policy_stage6_left }} |

The noise left is the variance between seeds of the policy's effect on the trips that start and that end in each
zone, by group of modes ({{ fulton_policy_cells }} such counts that the policy changes), as a share of the
simulation's. `stage2` leaves as much as `stage1` here because the counts are of the whole day: trip timing moves
trips between the periods of the day, and its noise shows in matrices of one period.

## Which level

- `off` when you need the model's own tables complete, with a mode for every trip.
- `stage3` for trip matrices: it removes the noise of the timing, the mode, the parking and the last stop.
- `stage1` when the run time of a simulation is the limit: on the examples measured it costs about what the
  simulation costs.
- `stage4` when the first stops matter too.
- `stage5` when the tours' modes matter: the matrices hold every mode of every tour by its probability, with the
  trips of each mode behind it.
- `stage6` when the number of stops matters too: every stop count of every tour leg by its probability. It takes the
  longest, and it is still under development: a coming level is to integrate more of what it simulates.

## What a level requires of the model

The levels are computed for the structure of the prototype_arc model, and a model that departs from it in a way
the computation cannot represent exactly is refused before the run starts, with the reason. `atgraph doctor -c
CONFIGS` says for every level whether a model can run at it.
