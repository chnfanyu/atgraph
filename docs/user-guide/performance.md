# Performance and hardware

Every time on this page was measured on one machine, with the system clock, with nothing else running:

> {{ hardware }}

Your times will differ with your processor, your disk and the number of worker processes.

## Measured run times

The full region: {{ full_households }} households, {{ full_zones }} zones, {{ full_shards }} shards,
{{ full_workers }} worker processes, shadow pricing on.

| `--expect` | Wall time | What the matrices hold |
|---|---|---|
| `off` | {{ full_simulation_time }} | simulated trips |
| `stage1` | {{ full_stage1_time }} | expected trips: mode and parking integrated |
| `stage2` | {{ full_stage2_time }} | and trip timing |
| `stage3` | {{ full_stage3_time }} | and the last stop of each tour leg |
| `stage4` | {{ full_stage4_time }} | and the first stop of each leg with two stops |

Fulton County, every eighth household: {{ fulton_subset_households }} households, {{ fulton_zones }} zones,
8 shards, 8 worker processes, shadow pricing on.

| `--expect` | Wall time |
|---|---|
| `off` | {{ fulton_simulation_time }} |
| `stage1` | {{ fulton_stage1_time }} |
| `stage2` | {{ fulton_stage2_time }} |
| `stage3` | {{ fulton_stage3_time }} |
| `stage4` | {{ fulton_stage4_time }} |

A run with a level does not run the steps behind the boundary as simulation, so `stage1` costs about what the
simulation costs. The deeper levels add the work of integrating: every stop a level integrates over multiplies
the trips whose probabilities have to be computed.

The first run with a set of skim files also builds the skim store, once.

## Workers, shards and memory

- **Workers** (`--workers`, default half the logical CPUs) decide the speed and the memory, never a result. Each
  worker holds one shard's tables and maps the skim store; the store's pages are shared between the workers by
  the operating system.
- **Shards** (`--shards`, default about 6,600 households each) decide how much one worker holds at a time. The
  default plan of a model is the same on every machine.
- The parent process holds the merged tables while it writes the outputs.

Peak memory on the full region with {{ full_workers }} workers: {{ full_memory }}.

## Pinning

`--cpus 0-15` pins the workers to those logical CPUs, for example to the performance cores of a processor that
has two kinds of cores.

## Timing a run yourself

`run_manifest.json` records the wall time of the run and of each of its phases, taken from the system clock at
the start and the end, together with the processor, the number of workers and the versions of the libraries.
`atgraph doctor` checks that the machine's clocks agree with each other before you rely on a timing.
