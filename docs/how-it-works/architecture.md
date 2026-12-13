# Architecture

This page is for someone who is going to read or change the code. It says what the parts are, what each one
promises to the others, and where the difficult things live.

## The idea in one paragraph

An activity-based model is a list of steps. Each step looks at households, persons, tours or trips, computes a
probability for every alternative of every chooser, draws a random number, and writes the chosen alternative into
a table that the next step reads. ATGraph keeps that structure and makes the probabilities first-class: every step
returns its utilities, its probabilities, its random numbers and its choices as data. Simulation uses the
probabilities to draw, exactly as ActivitySim does. An expectation level uses them without drawing. Explaining a
household prints them.

## The parts

```text
 configuration, input tables, skims            (an ActivitySim model, as it is)
              |
              v
 +--------------------------------------------------------------+
 |  engine     the steps of the model, one module per step      |
 |             a step = Model (its settings, read once)         |
 |                    + run(...) -> Result                      |
 |                      (utilities, probabilities, draws,       |
 |                       choices, the tables it writes)         |
 |                                                              |
 |  engine.run the runner: plan, shards, phases, the three      |
 |             whole-population synchronizations, states        |
 +--------------------------------------------------------------+
        |  interface 1: a step's Result          |  interface 2: a shard's state
        v                                        v
 +-------------------+   +----------------+   +------------------------------+
 | expect            |   | explanation    |   | verification                 |
 | the steps behind  |   | one household: |   | simulation = ActivitySim     |
 | a boundary as     |   | its part of    |   | levels = second computation  |
 | probabilities ->  |   | every Result   |   | controls must fail           |
 | expected matrices |   |                |   |                              |
 +-------------------+   +----------------+   +------------------------------+
              |
              v
 output tables, trip matrices, run_manifest.json   (ActivitySim's files, same names)
```

Two interfaces carry everything:

1. **A step's `Result`.** What the step computed: for every chooser the alternatives' utilities and probabilities,
   the random numbers it drew, its choices, and the tables it writes. `expect` reads probabilities from it,
   `explanation` shows it, `verification` compares it.
2. **A shard's state.** The tables of one shard of the households after a phase of the run, with a SHA-256 per
   table. The runner writes states; a run with a level stops at one; verification compares them.

## The package

| Module | What it is |
|---|---|
| `atgraph.cli` | The command line. Imports nothing numerical before the numerical settings are in force. |
| `atgraph.api` | The Python interface: `run`, `open_run`, `verify`, `explain`. Each starts the command line in a process of its own. |
| `atgraph.execution` | A run as `atgraph run` makes it: plan, run, outputs, manifest. |
| `atgraph.manifest` | `run_manifest.json`: inputs, level, versions, output hashes, times. |
| `atgraph.engine` | The steps and what they share (configuration, expressions, logit, random numbers, skims). |
| `atgraph.engine.steps` | One module per ActivitySim component. |
| `atgraph.engine.run` | The runner: `plan`, `region`, `steps`, `sync`, `state`, `merge`, `tail`. |
| `atgraph.expect` | The expectation levels. |
| `atgraph.explanation` | One household of a finished run: what `atgraph explain` shows. |
| `atgraph.verification` | The comparisons behind `atgraph verify`, and the launcher of the ActivitySim reference. |
| `atgraph.examples` | The public examples: where their files are, and their checksums. |
| `atgraph.doctor`, `atgraph.model_report` | The environment report, and what of a model ATGraph runs. |

**The import wall.** `atgraph.engine` imports the standard library, its numerical libraries and itself. It never
imports the rest of ATGraph, and nothing in ATGraph imports ActivitySim; the one exception is
`atgraph.verification.reference`, which runs ActivitySim in a process of its own as the reference of a comparison. A
test enforces all of this (`tests/unit/test_import_wall.py`).

## The engine

### A step

Every module in `atgraph.engine.steps` has the same shape:

- `Model(configs)` reads the step's settings file, its specification and coefficient files once, and refuses what
  the engine does not have (an unknown setting, an option it does not implement). A refused setting is an error
  with the setting's name, never a silent default.
- `run(model, tables, ...)` computes the step on the tables of one shard and returns a `Result`.

The module's docstring names the ActivitySim function it follows and lists, in order, what the step does. The
order matters: the same expressions evaluated in the same order with the same floating-point operations is what
makes the choices the same ones.

### Same choices, by construction

ATGraph makes ActivitySim's choices row for row because four things are the same:

- **The inputs to every expression.** Configuration files, expression files and tables are read the way
  ActivitySim reads them (`engine.config`, `engine.inputs`, `engine.expressions`).
- **The arithmetic.** Utilities are sums in the specification's row order; probabilities come from the same
  exponentials and the same normalization (`engine.logit`). Where the result of an operation depends on how it is
  batched (a padded width, a row sum), the engine reproduces the batch.
- **The random numbers.** Every chooser has its own stream, seeded from the base seed, the table and the
  chooser's id, and every step starts at its own offset (`engine.random`). A chooser's draw does not depend on
  which other choosers are in the process.
- **The rule from draw to choice.** The probabilities are subtracted from the draw in order; the first
  alternative that brings it to zero or below is chosen (`engine.logit.make_choices`).

The last two are why a run can be split into shards at all: a household's choices are the same in any shard.

### The runner

`engine.run.plan` turns a model's inputs into a plan: the households in the order ActivitySim reads them, cut into
shards, and the seed. `engine.run.region.Run` runs the plan in worker processes (`engine.run.workers`): each has
a pipe of its own to the parent, so a worker that the system ends is seen at once and ends the run with its reason.

A shard goes through **phases**; a phase is a run of consecutive steps:

| Phase | Steps | Then |
|---|---|---|
| `a0` | land use, households, accessibility | |
| `s1`..`sK` | school location, one shadow-pricing iteration each | prices updated from every shard |
| `w1`..`wK` | workplace location, one iteration each | prices updated from every shard |
| `a` | auto ownership through at-work subtour mode choice | population counts gathered |
| `b` | stop frequency through trip purpose and destination | the order of the scheduling patterns fixed |
| `c` | trip scheduling, departure, mode choice, parking | |
| tail | data dictionary, skim usage, trip matrices, tables | in the parent process, on the merged state |

Three steps see more than one household, so between phases the runner **synchronizes** over all shards
(`engine.run.sync`): the shadow prices of the location models, the population counts stop frequency reads, and the
order of the trip scheduling patterns. Everything else is local to a shard.

After each phase the shard's tables are saved as a **state** (`engine.run.state`): one Parquet file per table and
a SHA-256 of each. A run that is restarted finds the states and continues. The tail merges the last states into
the model's tables in ActivitySim's row order (`engine.run.merge`) and writes the outputs.

The number of shards is part of the plan and its default depends only on the number of households, so the default
plan of a model is the same on every machine. The number of worker processes changes speed only.

## The expectation levels

A level has a **boundary**: a step after which nothing more is drawn. `expect.level` asks the runner to stop every
shard there and, in the same worker, on the shard's live state, evaluates the steps behind the boundary with
their own functions (`expect.front`). What comes out are probability surfaces: for every tour and trip, the
probabilities of the alternatives of each remaining step. `expect.dp`, `expect.laststop` and `expect.twostop`
combine them into the expected value of every cell of every trip matrix (`expect.cells`), and `expect.level`
writes the matrices in the files the model's `write_trip_matrices` step names.

| Level | Simulated through | Computed as expectation |
|---|---|---|
| `stage1` | trip departure | trip mode choice, parking location |
| `stage2` | trip purpose and destination | and trip scheduling, trip departure |
| `stage3` | trip purpose and destination | and the last stop of each tour leg, over the zones sampled for it |
| `stage4` | trip purpose and destination | and the first stop of each leg with two stops |
| `stage5` | trip purpose and destination, in every world | as `stage4`, and the mode of every tour and at-work subtour, by worlds |
| `stage6` | trip purpose and destination, in every world | as `stage3`, and the mode of every tour and subtour and its stop frequency, by worlds |

The expectation is conditional: given everything simulated in front of the boundary, the matrices are the
expected value of what the simulated steps behind it would have produced. `expect.stage5` and `expect.stage6`
integrate choices in front of the boundary as well, by running the steps between them and the boundary again in
worlds ([](worlds.md)). Nothing is approximated. Where the
expectation code cannot represent a model's structure exactly it refuses the level before the run starts
(`expect.support`).

`expect.replay` computes the same tables a second way: on the saved states of a complete simulation, where every
step behind the boundary did draw, so every probability surface can be compared with the step that drew from it.
Verification uses it as the reference for the levels.

More in [](boundary-and-levels.md).

## Outputs

A run writes what ActivitySim writes, where ActivitySim writes it: `final_*.csv`, the trip matrix files, the data
dictionary and the skim usage. With a level on, the tables hold what was simulated (the columns of the steps
behind the boundary are absent) and the matrices hold expected trips. `run_manifest.json` records the run; see
[](../reference/run-manifest.md).

## Explain and verify

`explain` runs the shard of one household again in the calling process with the run's own synchronizations
(`engine.run.region.replay_shard`), keeps the household's part of every step's `Result` (`explanation.views`), and
checks that the replay's tables are the run's.

`verify` runs the model with every step simulated and at every level, computes the levels a second way, and
compares everything; every comparison also has a control, a planted difference that it must report
(`verification.run`). See [](../validation/index.md).

## What is public

The public interface is the command line, the names exported by `atgraph`, and the formats of the output
directory, of `run_manifest.json` and of `verify_report.json`. Everything else, including every module named on
this page, is internal: documented for contributors, free to change between versions.

## Rules the code follows

- **Refuse, do not guess.** A setting, a step or a model structure the code does not handle is an error that
  names it. There is no approximate mode.
- **A result changes only on purpose.** The end-to-end tests hold fingerprints of the 36-zone example's outputs,
  simulated and at every expectation level.
- **One clock.** Run times are measured with the system clock and recorded in the manifest.
- **One source for a number.** Every measured number in the documentation comes from `docs/numbers.json`.
