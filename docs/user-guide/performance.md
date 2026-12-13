# Performance and hardware

Every time on this page was measured on one machine, with the system clock, with nothing else running (except
the paragraph headed *On a larger machine*):

> {{ hardware }}

Your times will differ with your processor, your disk and the number of worker processes. The front page compares
the simulation with ActivitySim's runs of the same models, with the same number of processes on both sides
([Speed](../index.md#speed)).

## Measured run times

The full region: {{ full_households }} households, {{ full_zones }} zones, {{ full_shards }} shards,
{{ full_workers }} worker processes, shadow pricing on.

| `--expect` | Wall time | What the matrices hold |
|---|---|---|
| `off` | {{ full_simulation_time }} | simulated trips |
| `stage1` | {{ full_stage1_time }} | expected trips: mode and parking integrated |
| `stage2` | {{ full_stage2_time }} | and trip timing |
| `stage3` | {{ full_stage3_time }} | and the last stop of each tour leg |
| `stage4` | {{ full_stage4_time }}, with {{ full_stage4_workers }} worker processes | and the first stop of each leg with two stops |
| `stage5` | {{ full_stage5_time }}, with {{ full_worlds_shards }} shards | as `stage4`, and the mode of every tour and subtour |
| `stage6` | {{ full_stage6_time }}, with {{ full_worlds_shards }} shards | as `stage3`, and the modes and the stop frequency of every tour |

**On a larger machine** ({{ server_hardware }}), with {{ server_workers }} worker processes and the same
{{ full_worlds_shards }} shards, the full region's `stage5` took {{ server_stage5_time }} and its `stage6`
{{ server_stage6_time }}, with about {{ server_stage5_worker_memory }} and {{ server_stage6_worker_memory }} of memory
in use per worker at the peak (the whole machine's memory in use, sampled every 30 seconds, divided by its
workers). Every cell of their tables matches this machine's to a relative difference of {{ server_diff }} at most,
with zeros and missing values in the same places: more workers change the time and the memory, not the result.

Fulton County, every eighth household: {{ fulton_subset_households }} households, {{ fulton_zones }} zones,
8 shards, 8 worker processes, shadow pricing on.

| `--expect` | Wall time | Memory in use at its peak |
|---|---|---|
| `off` | {{ fulton_simulation_time }} | {{ fulton_simulation_memory }} |
| `stage1` | {{ fulton_stage1_time }} | {{ fulton_stage1_memory }} |
| `stage2` | {{ fulton_stage2_time }} | {{ fulton_stage2_memory }} |
| `stage3` | {{ fulton_stage3_time }} | {{ fulton_stage3_memory }} |
| `stage4` | {{ fulton_stage4_time }} | {{ fulton_stage4_memory }} |
| `stage5` | {{ fulton_stage5_time }} | {{ fulton_stage5_memory }} |
| `stage6` | {{ fulton_stage6_time }} | {{ fulton_stage6_memory }} |

A run with a level does not run the steps behind the boundary as simulation, so `stage1` costs about what the
simulation costs. The deeper levels add the work of integrating: every stop a level integrates over multiplies
the trips whose probabilities have to be computed, in time and in memory. The memory is the system's own count of
what is in use, sampled every ten seconds; [Workers, shards and memory](#workers-shards-and-memory) has the full
region's.

The first run with a set of skim files also builds the skim store, once.

## Workers, shards and memory

- **Workers** (`--workers`, default half the logical CPUs) decide the speed and the memory, never a result. Each
  worker holds one shard's tables and maps the skim store; the store's pages are shared between the workers by
  the operating system.
- **Shards** (`--shards`, default about 6,600 households each) decide how much one worker holds at a time. The
  default plan of a model is the same on every machine.
- The parent process holds the merged tables of all households while it writes the outputs.

With a level, a worker also holds the probabilities of the steps behind the boundary for its shard, and every
stop a level integrates over multiplies them: `stage3` needs more memory per worker than `stage2`, and `stage4`
several times more.

Measured on the full region, as the memory in use by the system's own count (GiB: 2^30 bytes):

| `--expect` | Workers | While the phases run | While the outputs are written |
|---|---|---|---|
| `off` | {{ full_workers }} | {{ full_simulation_phases_memory }} | {{ full_simulation_memory }} |
| `stage1` | {{ full_workers }} | {{ full_stage1_phases_memory }} | {{ full_stage1_memory }} |
| `stage2` | {{ full_workers }} | {{ full_stage2_phases_memory }} | {{ full_stage2_memory }} |
| `stage3` | {{ full_workers }} | {{ full_stage3_phases_memory }} | {{ full_stage3_memory }} |
| `stage4` | {{ full_stage4_workers }} | {{ full_stage4_phases_memory }} | {{ full_stage4_memory }} |

While the outputs are written the workers are gone, and the parent process alone holds every household's tables.

`stage4` with {{ full_workers }} workers did not fit into this machine's 108 GiB: the system ended a worker, and
the run stopped and said so (see [When memory runs out](running.md#when-memory-runs-out)). With
{{ full_stage4_workers }} workers it ran in {{ full_stage4_time }}.

## Disk

Sizes are in GB (10^9 bytes).

- **The skim store.** For the full region: {{ full_store_size }}, read from {{ full_omx_size }} of OMX files in
  {{ full_store_time }} on the first run. A store holds every matrix uncompressed.
- **A run's working files.** While a run is under way, its output directory holds every shard's tables after
  every phase and, with a level, the level's tables per shard: at `stage3` on the full region
  {{ full_stage3_disk }} at its largest. They are removed when the run completes, unless `--keep-states` is given.
- **The outputs** of a full-region run are {{ full_output_size }}.

## Pinning

`--cpus 0-15` pins the workers to those logical CPUs, for example to the performance cores of a processor that
has two kinds of cores.

## Timing a run yourself

`run_manifest.json` records the wall time of the run and of each of its phases, taken from the system clock at
the start and the end, together with the processor, the number of workers and the versions of the libraries.
`atgraph doctor` checks that the machine's clocks agree with each other before you rely on a timing.
