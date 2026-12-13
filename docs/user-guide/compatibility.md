# Compatibility

ATGraph 0.1 runs models written for ActivitySim 1.5.1, as that version computes them. It was built on the
prototype_arc model (the Atlanta Regional Commission's model as ActivitySim publishes it, "ARC" below) and has
what that model uses. This page says where the edges are.

Ask ATGraph about your own model before reading on:

```text
$ atgraph doctor -c CONFIGS [-c MORE ...] -d DATA
```

lists every step of the model as supported or not, every key of `settings.yaml` as used, ignored or not examined,
whether each step's configuration is read without complaint, and whether each expectation level can run.

## The principle

A step, a setting or a model structure that ATGraph does not have is **refused**, with its name, before or at
the point where it would matter. Nothing is skipped silently and nothing is approximated. A run that completes is
a run in which every step did what ActivitySim's step does.

The exception is a short list of settings that steer how ActivitySim executes a run (processes, chunks,
checkpoints, diagnostics). They are **ignored**, and listed: ATGraph has its own execution, and they have no part
in a result.

## What a model needs

- **The steps** of the table below, in the order the prototype_arc model has them. Another component (school
  escorting, vehicle type choice, telecommuting and the like) is not there yet; see
  [](../contributing/adding-a-step.md).
- **A one-zone system**: zones only, skims in OMX files.
- **Input tables in CSV files**, named by `input_table_list`.
- **Every household is run.** `households_sample_size` must be 0; a subset is named with `hh_ids`.
- **Results are ActivitySim's with chunking disabled.** ATGraph does not chunk; `chunk_size` and
  `chunk_training_mode` are ignored.

## Tables from the source

The two tables below are written from the code by `tools/make_compatibility.py`: the settings from the lists
behind `atgraph doctor`, the limits from each step's own documentation.

```{include} _compatibility-tables.md
```

## The expectation levels

A level computes the steps behind its boundary as probabilities, and that code is written for a model structure:

- the steps from stop frequency to parking location are the prototype_arc model's, in its order;
- the skim time periods are EA, AM, MD, PM, EV with that model's bounds;
- at `stage3` to `stage6`, trip scheduling reads a tour's stops through one term only, the free-flow time
  between the last outbound and the first inbound stop;
- at `stage5` and `stage6`, tour mode choice and at-work subtour mode choice come in that order in the tour steps,
  no step after tour mode choice reads another tour's mode, subtour mode or stop frequency, and stop frequency's
  alternatives are stop counts with every diagonal count up to the largest (the first shard of every run checks the
  first two on the run's own data and stops the run if the model fails them).

A model that departs from this is refused at that level, with the reason, before the run starts
(`atgraph doctor -c` shows the same). Simulation (`--expect off`) does not depend on any of it.

## Platforms and versions

| | |
|---|---|
| Operating system | Linux x86-64, including WSL2 |
| Python | 3.11 and 3.10 |
| Numerical libraries | the versions pinned in `requirements/` are the verified ones; `atgraph doctor` compares |
| ActivitySim | not needed to run; version 1.5.1 for `atgraph verify --activitysim` |

Not verified: macOS, Windows without WSL, Python 3.12 and later, NumPy 2. ActivitySim 1.5.1 requires a NumPy
older than 1.26, which has no build for Python 3.12; the verified environments therefore stay where both can be
installed together.
