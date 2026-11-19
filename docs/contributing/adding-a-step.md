# Adding a step

ATGraph has the 35 steps of the prototype_arc model. A model that uses another ActivitySim component needs that
component as a step. This is the path a new step takes; `atgraph/engine/steps/auto_ownership.py` is the smallest
complete example to read first.

## 1. Read the component

Find the component in ActivitySim 1.5.1 and write down, in order, everything it does to its choosers: which tables
it merges, which preprocessors it runs, how it segments, which function evaluates the utilities, which makes the
choice, and what it writes back. That list becomes the module's docstring. Note every setting the component reads.

## 2. Write the module

`atgraph/engine/steps/<name>.py` with:

- `Model(configs)`: reads the settings file and the specification once. Every setting the component knows is
  either used or refused by name; an unknown setting is refused.
- `Result`: a dataclass holding the choosers, the utilities and probabilities of their alternatives, the random
  numbers drawn, the choices, and the tables the step writes.
- `run(model, tables, ..., base_seed)`: the list from step 1, in the same order, with the helpers the other steps
  use (`engine.expressions` for expression files, `engine.logit` for probabilities and choices, `engine.random`
  for the draws, `engine.sampling` and `engine.grid` for choices among sampled alternatives).

The step must not import ActivitySim, and must not import anything of ATGraph outside `atgraph.engine`.

## 3. Register it

In `atgraph/engine/run/steps.py`: an adapter that takes the tables from the state, calls `run`, keeps the result
(`_keep`) and returns the tables written; and an entry in `ADAPTERS`. If the step reads something of the whole
population (as the shadow prices are), it also needs a synchronization in `engine.run.sync` and a phase boundary
in `phases`; most steps do not.

Add the step to `MODELS` in `atgraph/model_report.py`, so `atgraph doctor -c` checks a model's configuration of
it, and a view to `atgraph/explanation/views.py`, so `atgraph explain` can show its choices. A unit test fails until
every step of the engine has both.

## 4. Verify it

Compare with ActivitySim on a model that uses the step:

```text
$ atgraph verify -c CONFIGS -d DATA -w work --activitysim --levels stage1
```

The first line of the result has to say that every choice is equal. When it does not, compare the two output
tables of the step's phase: the first row that differs names the chooser, and `atgraph explain` shows the
utilities ATGraph computed for it.

If the new step lies behind the boundary of an expectation level, the level also has to learn it; see
[](adding-a-level.md).
