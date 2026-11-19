# Running a model

```text
$ atgraph run -c CONFIGS [-c MORE ...] -d DATA -o OUTPUT [--expect LEVEL]
```

| Argument | Meaning |
|---|---|
| `-c DIR` | A configuration directory. Repeat it to layer several; the first has precedence, as in ActivitySim. |
| `-d DIR` | The data directory: the input tables and the skim files. |
| `-o DIR` | The output directory. It is created, and must be empty unless `--resume` is given. |
| `--expect` | `off`, `stage1`, `stage2`, `stage3` (the default) or `stage4`. See [](expectation-levels.md). |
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

Memory is used per worker: one shard's tables and the skims it reads. Fewer workers need less memory and more
time.

## The skim store

On the first run with a set of skim files, ATGraph reads the OMX files once into a store of its own and keeps
it in the cache directory; later runs with the same files reuse it. The store holds every matrix's values bit for
bit, as the 32-bit floats ActivitySim reads, in files that the workers map into memory instead of loading.

## An interrupted run

Every shard's tables are saved after every phase of the run. `--resume` with the same arguments finds them and
continues from the first phase that is not complete.

## What ATGraph does not read

Settings that steer how ActivitySim executes a run (processes, chunks, checkpoints, tracing) are ignored; ATGraph
has its own execution. `atgraph doctor -c CONFIGS` lists each of them, and every setting it does not know.
