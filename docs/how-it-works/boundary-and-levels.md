# The boundary and the levels

## The quantity

Let the model's steps be split at a boundary. Write $F$ for everything the steps in front of it have drawn: the
tables as they stand at the boundary. The steps behind the boundary would go on to draw the rest, and the last
step would count trips into matrices. Let $N_c$ be the count in one cell $c$ of one matrix: a mode, a period, an
origin and a destination.

An expectation level computes, for every cell,

$$
\mathbb{E}\,[\,N_c \mid F\,] \;=\; \sum_{t} \; \sum_{x} \; P(x \mid F)\; w_t(x)\; \mathbf{1}[\,t \text{ under } x \text{ counts in } c\,],
$$

the sum running over the trips $t$ that exist at the boundary and over the outcomes $x$ of the choices that still
concern trip $t$, with the weight $w_t$ the model's matrix specification gives the trip. Every probability in it
is a product of probabilities the model's own steps define. Nothing is sampled, and nothing is left out or
approximated: the level is an exact conditional expectation, and verification treats it as an identity.

Two properties follow.

- **The front is a simulation.** Everything in front of the boundary is the run you would get with
  `--expect off`, bit for bit. The level changes nothing there.
- **The matrices are means.** Simulate the steps behind the boundary many times from the same front, and the
  average of the matrices converges to the level's matrices. The level gives the limit in one pass.

## Where the boundaries are

```text
 ... stop frequency | trip purpose | trip destination | purpose and destination (retries)
                                                                |
     stage2 to stage6:        boundary here --------------------+
                                                                |
     trip scheduling | trip departure | trip mode choice | parking location | write trip matrices
                                    |
     stage1:  boundary here --------+
```

| Level | Behind the boundary | Also integrated |
|---|---|---|
| `stage1` | trip mode choice, parking location | |
| `stage2` | trip scheduling, trip departure, trip mode choice, parking location | |
| `stage3` | the same | the destination of the last stop of each tour leg |
| `stage4` | the same | and of the first stop of each leg with two stops |
| `stage5` | the same | as `stage4`, and the mode of every tour and of every at-work subtour, by worlds |
| `stage6` | the same | as `stage3`, and the mode of every tour and subtour and the stop frequency of every tour, by worlds |

`stage3` and `stage4` keep the boundary of `stage2` and reach back across it for one decision each: a stop's
destination was drawn in front of the boundary, and the level replaces that draw by the distribution it was drawn
from.

`stage5` and `stage6` keep the same boundary and reach further back, to choices that decide what the trips are:
the mode of every tour (step 19) and of every at-work subtour (step 23), and at `stage6` the number of stops on
each leg (step 24). The steps between those choices and the boundary run again in *worlds*, one for each value of
the choices, and each tour's tables are weighted by the probability of the value its world gave it. Their quantity
is the expectation over those choices given every other random number of the run, with a boundary level inside
each world: `stage4`'s at `stage5`, `stage3`'s at `stage6`. [](worlds.md) has the method, its checks and what it
assumes about the model.

## How the expectation is computed

**The leaf: mode and parking.** For a trip with a given origin, destination and departure period, the trip mode
choice step gives a probability for every mode, and the parking location step a probability for every parking
zone of a trip that drives into a zone with parking. The model's matrix step says in which matrices a trip with a
given mode and departure counts and with which weight, and it moves an auto trip's ends to where the car is
parked: the trip ends at its parking zone, and the next trip starts there. `atgraph.expect.leaf` reads all of
this off the model's own `write_trip_matrices` specification. `stage1` is this leaf evaluated at the departures
that were drawn.

**Timing.** Behind the boundary of `stage2` a trip has no departure yet. Trip scheduling splits each tour's
duration into an outbound part, a main leg and an inbound part; trip departure splits each part over the leg's
stops. Each is a logit over all the splits. From the two, `atgraph.expect.dp` computes for every trip the
probability of each skim period of its departure. A trip's mode probabilities depend on its own period, and an
expectation of counts is linear, so that is all the timing most cells need. The exception is an auto trip that
starts where the previous trip parked: its cells need the joint probabilities of the two trips' periods, and get
them.

**A stop's destination.** The destination of an intermediate stop was chosen among zones sampled for it, with a
probability for each. A level that integrates over the stop evaluates everything that depends on it once for
every sampled zone: the trip into the stop and the trip out of it get another destination and another origin,
hence other mode and parking probabilities; and the tour's timing changes, because trip scheduling and trip
departure both read the stop. The last stop of a leg is the one no other stop's choice depends on, which is why
`stage3` takes it first. The stop before it (`stage4`, on legs with two stops) is the origin of the trip to the
last stop, so the last stop's own choice is evaluated again for every zone the first stop can be at.

The sampling belongs to the front. A level integrates over the zones that were sampled for a stop, with the
probabilities the step gave them, not over all zones. Where `stage4` moves the first stop, the last stop's sample
is the one the step draws from there with the random numbers it used.

## What the tables show

The output tables hold the front. Columns the steps behind the boundary would have written are absent: the trips
of a `stage2` run have no `depart`, no `trip_mode` and no `parking_zone_id`.

A stop that a level integrates over still has, in the trips table, the destination that was drawn: the tables
are a simulation and stay one. Two columns mark those trips:

- `destination_expected`: the trip ends at an integrated stop. The matrices spread it over the zones sampled for
  the stop.
- `origin_expected`: the trip starts at one.

## The two forms of the computation

The same tables are computed in two ways, and the two are compared.

**One pass** (`atgraph.expect.level`, what `atgraph run --expect` does). The run stops at the boundary. In the
same worker, on the shard's live state, the steps behind the boundary are evaluated with their own functions, as
probabilities.

**Two passes** (`atgraph.expect.replay`, what verification uses as the reference). A complete simulation is run
first and its states are kept. The tables are then computed on the state at the boundary, and because the
simulation went on to draw every choice behind it, each probability can be compared with the row of the step
that drew from it: the same chooser, the same alternatives, the same values.

The one-pass form has to evaluate a step before the steps in front of it, in the model's order, have written
their columns: trip mode choice before any departure exists. Where a step's code needs such a column to be
present, the level puts a placeholder there and evaluates the step for every value the column can take.
Verification changes the placeholders and requires the tables to stay the same, bit for bit
(`atgraph.verification.boundary`).

The two forms give the same cells with the same values up to the last bits (the largest relative difference on
the 36-zone example is {{ arc36_stage2_diff }}): they evaluate the same sums in batches of different widths; see
[](floating-point.md).

## Tests the levels carry with them

- **Every probability against the step that drew from it** (two passes), for every chooser of every shard.
- **Point masses.** With every integrated choice replaced by certainty about the value that was drawn, `stage3`
  must give `stage2`'s tables and `stage4` must give `stage3`'s, bit for bit.
- **The drawn choices through the same code.** With the simulation's own draws as certainties, the expectation
  code must write the simulation's matrices.
- **Controls.** Wrong variants of the computation (a dependency left out, origins and destinations swapped, one
  probability doubled) must be rejected by these tests, and are.

## What a level assumes about the model

The steps in front of the boundary can be anything the engine runs. The steps behind it are computed by code that
knows their structure, so a level states what it relies on and checks it before a run
(`atgraph.expect.support`): the steps from stop frequency to parking location in the prototype_arc order, that
model's skim periods, and for `stage3` and `stage4` the one term through which trip scheduling reads a tour's
stops. A model outside these is refused at that level; it still runs as a simulation.
