# Running a model

```text
$ atgraph run -c CONFIGS [-c MORE ...] -d DATA -o OUTPUT [--expect LEVEL]
```

| Argument | Meaning |
|---|---|
| `-c DIR` | A configuration directory. Repeat it to layer several; the first has precedence, as in ActivitySim. |
| `-d DIR` | The data directory: the input tables and the skim files. |
| `-o DIR` | The output directory. It is created, and must be empty unless `--resume` is given. |
| `--expect` | `off`, `stage1`, `stage2`, `stage3` (the default), `stage4`, `stage5` or `stage6`. See [](expectation-levels.md). |
| `--workers N` | Worker processes. Default: half the logical CPUs. Changes speed, never a result. |
| `--shards N` | Shards of the household list. Default: about 6,600 households each. |
| `--seed N` | The base seed. Default: the settings' `rng_base_seed`. |
| `--cache-dir DIR` | Where the skim store is kept. Default: a directory in the user cache. |
| `--cpus LIST` | Pin the workers to these CPUs, for example `0-15`. |
| `--keep-states` | Keep the large working files. |
| `--resume` | Continue an interrupted run in the same output directory. |

## Shards and workers

The households are cut into shards in the order of the input table, and each shard runs through the model in a
worker process. A household's choices do not depend on the shard it is in. The default number of shards depends
only on the number of households, so the default plan of a model is the same on every machine; a logsum can
differ in its last bits between two plans, a choice cannot.

Memory is used per worker: one shard's tables and, with a level, the probabilities of the steps behind its
boundary for that shard. Fewer workers need less memory and more time; [](performance.md) has what was measured.

## The skim store

On the first run with a set of skim files, ATGraph reads the OMX files once into a store of its own and keeps
it in the cache directory; later runs with the same files reuse it. The store holds every matrix's values bit for
bit, as the 32-bit floats ActivitySim reads, in files that the workers map into memory instead of loading.

One cache directory holds the stores of any number of models: each store is named after its OMX files (their
names, sizes and modification times), so a changed file gets a new store. A store is about as large as the
matrices it holds, uncompressed; delete a store you no longer need, and it is built again when it is needed.

## An interrupted run

Every shard's tables are saved after every phase of the run. `--resume` with the same arguments finds them and
continues from the first phase that is not complete.

### When memory runs out

When a machine runs out of memory, the operating system ends the process that holds the most, which is usually
one of the workers. ATGraph notices at once that a worker is gone and stops:

```text
atgraph run: a worker process was ended by signal 9 (SIGKILL), which is what the system does to the process
that holds the most memory when memory runs out, before its task was finished.
The run stopped. If memory ran out, use fewer workers (--workers): every worker holds a shard of the households
in memory, and the higher expectation levels hold the most.
The phases that were completed are kept: the same command with --resume continues.
```

Nothing is wrong with what was saved. Run the same command again with `--resume` and a smaller `--workers`; the
number of workers can change between the two, because it is not part of the plan.

## What ATGraph does not read

Settings that steer how ActivitySim executes a run (processes, chunks, checkpoints, tracing) are ignored; ATGraph
has its own execution. `atgraph doctor -c CONFIGS` lists each of them, and every setting it does not know.
