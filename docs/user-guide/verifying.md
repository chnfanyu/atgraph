# Verifying a run

```text
$ atgraph verify -c CONFIGS [-c MORE ...] -d DATA -w WORK [--activitysim | --reference DIR]
```

`verify` answers one question on your machine, for your model: are the results what they are said to be? It runs
the model, compares, and prints PASS or FAIL.

## What it does

1. **Runs the model with every step simulated**, keeping every shard's state after every phase.
2. **Computes each level's expected tables a second way**, on those states. Behind the boundary the simulation
   drew every choice, so each probability of the second computation is compared with the step that drew from it.
3. **Runs the model at each level**, and compares: everything in front of the boundary with the simulation, the
   expected tables with the second computation, the matrix files with the tables.
4. With `--activitysim`, **runs ActivitySim 1.5.1 itself** on the same inputs and compares the simulation's
   outputs with it: every table, the data dictionary, the skim usage and every matrix. With `--reference DIR`, an
   ActivitySim output directory you already have is compared instead.
5. **Plants a difference into every comparison** and requires the comparison to report it.

[The validation page](../validation/index.md) says exactly what each comparison compares.

## The result

```{literalinclude} verify-sample.txt
:language: text
```

| Exit status | Meaning |
|---|---|
| 0 | PASS: every comparison passed and every planted difference was caught |
| 1 | FAIL: a comparison found a difference |
| 2 | the verification could not be made (an argument, a missing reference, a run that failed) |
| 3 | INVALID: a planted difference was not caught, so the comparisons prove nothing |

The full record is `WORK/verify_report.json`: every check with its numbers, the planted differences, the model,
the inputs by SHA-256, the environment and the times. `WORK/reports/` holds the detail of each comparison.

## Arguments

| Argument | Meaning |
|---|---|
| `-c`, `-d` | The model, as for `atgraph run`. |
| `-w DIR` | The working directory. Everything is written there; an interrupted verification continues there. |
| `--levels LIST` | The levels to verify, for example `stage1,stage3`. Default: `stage1` to `stage4`; `stage5` and `stage6` when named (their second computation runs every world one at a time and takes many times as long). |
| `--activitysim` | Also run ActivitySim 1.5.1 and compare. Needs ActivitySim 1.5.1: `pip install activitysim==1.5.1`. |
| `--reference DIR` | Compare with this ActivitySim output directory instead of running ActivitySim. |
| `--skip-boundary` | Leave out the check of the boundary's placeholders. |
| `--workers`, `--shards`, `--seed`, `--cache-dir`, `--cpus` | As for `atgraph run`. |

## What it costs

The verification makes one simulation, the second computation, one run per level, and the comparisons. On the
36-zone example with {{ arc36_verify_workers }} worker processes the whole command took
{{ arc36_verify_plain_time }} and left {{ arc36_verify_plain_disk }} of working files: the outputs of the runs and
the simulation's states. With `--activitysim` it took {{ arc36_verify_time }} and left {{ arc36_verify_disk }}. On
a large model the states are the bulk. Delete `WORK` when you are done, or `WORK/simulation/atgraph/shards` to
keep the reports and outputs.

ActivitySim's run is part of the second time. It is a single process that holds the whole model: run alone on the
same machine, it takes {{ arc36_activitysim_time }} and {{ arc36_activitysim_memory }} of memory at its peak on the
36-zone example, and {{ fulton_activitysim_time }} and {{ fulton_activitysim_memory }} on the Fulton example with
every eighth household ({{ fulton_subset_households }} households). If the machine cannot give that, the
verification says so and keeps everything else; run it again without `--activitysim` for the other comparisons.

A working directory belongs to one model, one seed and one plan of shards. To verify something else, use another
directory.

## What it does not show

`verify` shows that two computations agree on your machine: ATGraph's simulation and ActivitySim's, and the
levels' one-pass and two-pass forms. It does not show that the model is a good model, and it covers the model you
gave it, not another.
