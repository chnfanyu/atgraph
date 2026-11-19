# Determinism and random numbers

A run is a function of the model's files, the seed and the plan of shards. This page says why, and what "the
same result" covers.

## Random numbers

ATGraph uses ActivitySim's random numbers, bit for bit (`atgraph.engine.random`). Every row of a table has a
stream of its own in every step:

```text
seed   = (base seed + hash32(table) + hash32(step) + row id)  mod 2**32
stream = numpy.random.RandomState(seed), advanced by the numbers the row has drawn so far in the step
```

`hash32` is the low 32 bits of an MD5. A person's random number in the free parking step is therefore a function
of the base seed, the words "persons" and "free_parking", and the person's id. It does not depend on which other
persons are in the process, on the order of the rows, or on how many random numbers anybody else drew.

That is what lets the households be run in shards: a household's draws are the same in any shard.

The base seed is the settings' `rng_base_seed` (0 when it is absent), or `--seed`.

## What is shared across shards

Three steps of the prototype_arc model look at more than one household. The runner computes what they need over
all shards and hands it to each (`atgraph.engine.run.sync`):

| Step | What is synchronized |
|---|---|
| school and workplace location | The shadow prices. Each pricing iteration is run in every shard; the prices for the next are computed from all shards' choices. |
| stop frequency | Counts over the whole population that the step's table types follow. |
| trip scheduling | The order of the alternatives, which the step takes over all tours at once. |

Everything else a step reads belongs to the household, its persons, their tours and trips, or to the zones.

## The plan

The plan is the list of households in the order of the input table, cut into shards, and the seed. The default
number of shards depends only on the number of households (about 6,600 per shard), so the default plan of a model
is the same on every machine. The number of worker processes is not part of the plan.

In every comparison made so far, no choice differed between plans or from ActivitySim's run of the model in one
process: the 36-zone example in 3 and in 4 shards, Fulton in 8, the full region in 320. Two things can differ
between plans in their last bits: a logsum that a model writes into its tables, and a cell of an expected matrix,
which is a sum over shards. See [](floating-point.md).

## The same result twice

Two runs of the same model with the same seed and plan, in the same environment, write the same files: every
table, the data dictionary, the skim usage, and the content of every matrix. With a level on, the expected
matrices are the same bits too: the full region at `stage1` and at `stage3` was run twice, and every cell of every
matrix was equal.

One file follows the Python version: `skim_usage.txt` lists the skims a run read in the order of a Python set,
as ActivitySim writes it, and the order of a set of names is not the same in Python 3.10 and 3.11. Its lines are
the same; under each version the file is the one ActivitySim writes under that version with the same hash seed.

Two things are compared by content and not by file bytes:

- a matrix file's bytes hold timestamps of the HDF5 library; `run_manifest.json` records a SHA-256 over the
  matrices themselves;
- `run_manifest.json` holds the times of the run.

"The same environment" means the Python and library versions `atgraph doctor` lists, and the numerical settings
the command line puts in force by itself: one thread per process, the AVX-512 code paths of the libraries off, a
fixed hash seed. On two machines with the same environment the 36-zone example's files have the same SHA-256;
the end-to-end tests check exactly that.

## Resuming

A run saves every shard's tables after every phase. A run that is continued (`--resume`) reads them and goes on;
its result is the result of an uninterrupted run, because a phase's input is the saved tables and nothing else.
