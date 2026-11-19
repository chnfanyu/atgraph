# Steps as probability models

A choice step of an activity-based model does four things for each of its choosers: it computes a utility for
every alternative, turns the utilities into probabilities, draws a random number, and selects the alternative the
number falls on. ATGraph keeps all four as data.

## What a step returns

Every module in `atgraph.engine.steps` has a function `run(model, tables, ...)` that returns a `Result`. For a
simple step the result holds:

| | |
|---|---|
| the choosers | the households, persons, tours or trips that choose, in the step's order |
| `utilities` | one row per chooser, one column per alternative |
| `probabilities` | the same shape; each row sums to one |
| `rands` | the random number of each chooser |
| `choices` | the alternative selected for each chooser |
| the tables | what the step writes into the model's tables |

Nothing in the result is recomputed for display or for an expectation level: these are the arrays the choice was
made from.

The rule from a row of probabilities and a random number to a choice is ActivitySim's
(`atgraph.engine.logit.make_choices`): subtract the probabilities from the number in the order of the
alternatives; the first alternative that brings it to zero or below is chosen.

## The kinds of step

The 28 choice steps of the prototype_arc model are of a few kinds. The modules' docstrings give each step's own
list of operations.

**One logit over a fixed list of alternatives.** Auto ownership, free parking, the tour frequency steps, joint
tour composition, stop frequency, the mode choices. Multinomial or nested; for a nested logit the probabilities
follow the nest structure, and the result holds the leaves' probabilities.

**A choice among sampled zones.** The location and destination steps first sample zones for every chooser, with
replacement, from a simpler logit over all zones; they then compute a logsum for each sampled zone and choose
among the sample, with a correction for how often each zone was drawn. The result holds both stages: the sampling
probabilities and draws, and the final probabilities over the sample. An expectation level that integrates over a
stop uses the second stage as it is: it integrates over the zones that were sampled for that stop.

**A choice among time windows.** Tour scheduling chooses a start and an end among the windows still free in the
person's day, one tour after another, so each choice changes the alternatives of the next.

**A choice for a whole household.** The coordinated daily activity pattern chooses one joint pattern for up to
five members of a household at once.

**A repeated draw.** Joint tour participation draws for every candidate, and draws again for the tours that came
out without a valid party. Trip purpose and destination chooses again for the trips whose destination failed. The
result holds every round.

**A choice among patterns.** Trip scheduling and trip departure choose, for a tour or a tour leg, one split of
its duration over its stops; the alternatives are all the splits.

## What the rest of ATGraph does with a result

- `atgraph explain` picks one household's rows out of every result and shows them
  (`atgraph.explanation.views` has one view per step).
- An expectation level takes the probabilities of the steps behind its boundary and combines them into expected
  trips, without the draw ([](boundary-and-levels.md)).
- Verification compares the probabilities an expectation level computes with the rows of the result of the step
  that drew from them, value for value.

## What is not a probability model

Seven of the 35 steps choose nothing: the three that prepare the tables (land use, households, accessibility) and
the four that write (data dictionary, skim usage, trip matrices, tables).
