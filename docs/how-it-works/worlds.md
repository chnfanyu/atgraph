# Worlds: `stage5` and `stage6`

`stage1` to `stage4` integrate over choices behind a boundary that sits after the trips exist. `stage5` and `stage6`
reach further back, to choices that decide what the trips are: the mode of every tour (step 19, tour mode choice)
and of every at-work subtour (step 23), and at `stage6` also the number of stops on each leg of a tour (step 24,
stop frequency). Changing one of them changes the steps after it, so they are not integrated by formula but by
running those steps again in *worlds*.

## The quantity

A world gives every tour one value of each integrated choice. Between and after those choices, the model's steps
(20 to 22, 24 or 25 to 27) run again in the world, with the run's own random numbers, and the world's trips get the
expected tables of a level inside it: `stage4`'s at `stage5`, `stage3`'s at `stage6` (below). Each tour's tables are
weighted by the probability of the values the world gave it. Summed over the worlds, every tour's tables are
weighted by the probabilities of all its values, each value once:

$$
T \;=\; \sum_{t} \; \sum_{m} \; P_t(m) \; T_t^{\text{inside}}(m),
$$

with $m$ running over the values of tour $t$'s integrated choices (its mode, its subtours' modes, its stop counts)
and $T_t^{\text{inside}}(m)$ the expected tables of the tour's trips when it takes $m$, every other draw at the run's
random numbers. This is the expectation over the integrated choices given every other random number of the run.
Unlike the first four levels it is not the expectation given the front alone: the steps between the integrated
choices are simulated once per world, not integrated. It is still unbiased for the simulation's mean, and it removes
the noise of the choices it integrates.

## The worlds

A world $(k, j)$ at `stage5`: every tour takes the $k$-th of the modes that have a probability above zero at step
19, and every at-work subtour the $j$-th of its own at step 23 (in the order of the step's alternatives). A tour
with fewer than $k$ such modes keeps its drawn mode and weighs 0. A primary tour weighs its step-19 probability
when $j$ is 1 and 0 otherwise; a subtour weighs its step-23 probability times its parent's step-19 probability.
Over all worlds, each tour weighs each of its modes once.

All tours of a world take their $k$-th modes at the same time. That is exact because a tour's tables depend on its
own choices only: the steps after step 19 make a tour's trips from the tour alone, and where a step reads a whole
household it does not read the other tours' values of the integrated choices (prototype_arc's stop frequency counts
the household's tours by purpose and reads its own tour's mode). The levels rely on this; the last section lists
what they assume.

`stage6` adds a third index: in world $(k, j, f)$ every tour takes the $f$-th of its stop-frequency alternatives
with a probability above zero, and weighs that probability on top of its world weight.

## The fast run

`atgraph run --expect stage5` and `--expect stage6` compute the same tables with less work.

- **The drawn pass.** A tour's trips in the world of its drawn modes are the run's own trips, so that world's
  contribution is computed once per shard, from the run's own state, and the tour weighs 0 in the worlds.
- **Only what weighs.** Steps 19 to 27 are separable by household, so world $k$ runs only on the households with a
  tour that has $k$ modes with probability above zero; the steps after step 23 run only on the households of the
  tours that weigh, and the tables are made for those tours only. The worlds of $k$ end at the first $j$ where no
  subtour weighs.
- **Subtour forms.** An at-work subtour depends on its parent's mode only through a few of the mode's traits (in the
  prototype_arc model: drive alone, bike, other). Over its parent's worlds a subtour takes one or two forms; it is
  computed once per form, weighted by its parent's probabilities over the form. A check on the first shard computes
  that shard's worlds again with every subtour in every world and stops the run if the tables move by more than 1e-9
  of the largest cell.

## `stage6`: the stops of a tour

Stop frequency (step 24) chooses for each tour a configuration $c = (s_o, s_i)$: $s_o$ stops on the outbound leg
and $s_i$ on the inbound leg (0 to 3 each in the prototype_arc model: 16 alternatives). Inside each configuration
the tables are `stage3`'s: every leg's last stop integrated over the zones sampled for it, the stops before it as
the model drew them. (`stage4` would integrate a two-stop leg's first stop as well; at `stage6` that costs most of
the time and removes little of the noise, so it is drawn.)

The tables are computed in one of two arrangements of the same sums.

**By passes** (the checks run). Every world runs once per $f$: stop frequency puts each tour at its $f$-th
alternative with a probability above zero, steps 25 to 27 run, and the tables are made with the world weight times
that probability. Simple, and slow: steps 25 to 27 and the tables run up to 16 times per world.

**By copies and a joint pass** (the fast run). Two facts make the configurations of a tour cheap once a few of them
are known.

1. *A leg's stops do not depend on how many it has.* The $i$-th stop of a leg has the same trip id whatever the
   leg's count, hence the same random numbers, and steps 25 to 27 draw it from the same rows. So the diagonal
   configuration $(s, s)$ with the most stops the households need is simulated once (the *top copy*), and the copies
   with fewer stops are cut from it: every leg keeps its first $s$ stops and is closed by a trip from the $s$-th stop
   (or the leg's start) to the leg's end, under the id of the top copy's trip $s + 1$. Where that fails for a leg --
   trip purpose and destination retried a failed stop, or the cleanup dropped one -- that household's lower copies
   run their own steps instead, and the other households are still cut (`copies.households_not_nested`). The copies
   are made once for the whole world; the rest of the pass runs on groups of households (its memory grows with
   them), each taking its households' rows of the world's copies (`copies.group_copies`).
2. *A configuration is two legs.* Configuration $(s_o, s_i)$ is the outbound leg of copy $s_o$ and the inbound leg
   of copy $s_i$. The copies are merged into one shard (tour $t$ of copy $s$ becomes tour $n\,t + s$), and every
   configuration of every tour becomes a synthetic tour of that shard: its two legs' trips, its own trip scheduling
   alternatives (step 28 reads the whole tour), weighted by the world weight times its stop-frequency probability.

The expected tables' inputs (the candidate stops, the mode and parking probabilities of the candidate trips, the
laws of the legs' stop durations) are made once, on the merged shard. Then each tour's configurations go through one
expansion (`joint.tour_joint_g`): per configuration, trip scheduling's probabilities and each leg's weights over
them; per leg variant (a leg of one copy, shared by the configurations that use it), its laws asked once and
contracted once with the weights of all those configurations; and the rows of every trip.

### One tour

A tour from home to work and back in a world where it weighs $w$. Stop frequency gives it, say:

| Configuration | $P_{24}$ |
|---|---|
| 0 out, 0 in | 0.60 |
| 1 out, 0 in | 0.25 |
| 0 out, 1 in | 0.10 |
| 1 out, 1 in | 0.05 |

and 0 to the other twelve. If no tour of its households needs more than one stop a leg, copy 1 is the top copy:
stop frequency at "1 out, 1 in" for every tour, then trip purpose, destination and the cleanup, once. The tour has
four trips there: home to a stop, the stop to work, work to a stop, the stop to home. Copy 0 is cut from it: two
trips, home to work and work to home, under the ids of copy 1's first trip of each leg.

The four configurations are four synthetic tours: (0, 0) is copy 0's two legs; (1, 0) copy 1's outbound leg and
copy 0's inbound leg; (0, 1) the reverse; (1, 1) copy 1's two legs. Each gets its trip scheduling alternatives from
its own trips. The outbound leg of copy 1 appears in (1, 0) and (1, 1), so its law and its marginals are computed
once, from the weights $0.25\,w$ and $0.05\,w$ of the two configurations added together. Its one stop is the leg's
last, so the trip to it and the trip from it spread over the zones sampled for that stop. The tour contributes

$$
w\,\big(0.60\,T(0,0) + 0.25\,T(1,0) + 0.10\,T(0,1) + 0.05\,T(1,1)\big).
$$

A configuration of probability 0 is skipped, and a copy that no configuration of the households needs is not
made.

## The tests the levels carry

- **The totals check.** With every tour weighed 1 at its drawn modes and its drawn stop frequency (the point
  weights), the worlds add up to the run's own tables at the level inside them: `stage4`'s for `stage5`, `stage3`'s
  for `stage6`, every cell within 1e-9 of the larger of 1 and the cell ([](floating-point.md)). A shard beyond it stops the run. The checks run checks it on
  every world; `stage6`'s fast run can check it on its drawn pass (`drawn_checks`).
- **The rows check** (the checks run). A tour at its drawn modes and drawn stop frequency has the run's trips, row
  for row, in every pass. In that pass the other tours of its household sit at their own $k$-th modes (and $f$-th
  stop frequencies), not at their drawn ones, so the rows check, with the totals check, tests the assumption below on
  every tour: a tour's rows do not move with the other tours' choices.
- **The nested check** (`stage6`'s checks run). In every pass, a tour at its drawn modes has the run's destination
  and purpose on every stop its legs share with the run's: the fact the copies are cut by. A leg is left out where
  trip purpose and destination retried a failed stop of it, or the cleanup dropped one, on the side with more stops:
  the copies leave such a household to its own steps. Where the side with more stops did not, the side with fewer
  must not have either.
- **The second computation.** `atgraph verify` runs each of the two levels a second time by passes, with the
  checks above on every shard, and requires the fast run's tables to have the same cells and values within 1e-9
  ([](../validation/index.md)).
- **The subtour forms check** (above).
- **The support check** (the fast run's first shard). The shard's worlds once more as the checks run makes them,
  every tour at its $k$-th mode (and $f$-th stop frequency) at once, on the households of the tours that take their
  drawn modes in the world (a tour does in one world), with the rows check, the totals check and, for `stage6`, the
  nested check: the
  assumption below tested on a run's own data, which the fast run alone does not test. A model that fails is outside
  the method: the run stops and says which check failed and why. The shard's tables stay the fast run's; the check's
  record is in `LEVEL.json` (`support_check`).

## What `stage5` and `stage6` assume about the model

What `stage3` and `stage4` assume, and: step 19 and step 23 in phase a with step 23 last; no step after step 19
reading another tour's mode, subtour mode or stop frequency (true of prototype_arc's specifications; tested by the
rows and totals checks in the checks run, and on the first shard of every fast run by the support check); and stop frequency's
alternatives as stop counts with a diagonal $(s, s)$ for every count up to the largest (read from the alternatives'
`out` and `in` columns; refused otherwise).
