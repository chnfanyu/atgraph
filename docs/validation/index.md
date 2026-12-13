# Validation

What was verified, against what, with which result, and how to run it again.

Two claims are made, and each has its own evidence:

1. **Simulation.** With `--expect off`, ATGraph makes the choices ActivitySim 1.5.1 makes, row for row.
2. **Expectation levels.** With a level on, everything in front of the boundary is the simulation, and the trip
   matrices are the expected value of what the steps behind the boundary would have produced.

Every comparison below can fail, and each is shown to: it is also given a planted difference that it has to
report (a control). A comparison that passes its own control and the real data is what counts here as PASS.

## Run it yourself

```text
$ atgraph example fetch arc-36 arc36
$ pip install activitysim==1.5.1
$ atgraph verify -c arc36/overlay -c arc36/configs -d arc36/data -w work --activitysim
```

`verify` runs the model with every step simulated and at each level, computes the levels a second way, runs
ActivitySim itself on the same inputs, compares everything, and prints one line per comparison and a result.
It verifies `stage1` to `stage4` unless told otherwise; `--levels stage5,stage6` (or any list) adds the two levels
that integrate by worlds, whose second computation runs every world one at a time and takes many times as long as
the levels themselves. The
exit status is 0 for PASS, 1 for FAIL, and 3 when a control was not caught (the verification itself cannot be
trusted). The full record is `work/verify_report.json`. Without `--activitysim` the comparison with ActivitySim is
left out and nothing but ATGraph needs to be installed.

## The reference

The reference for claim 1 is ActivitySim 1.5.1 as installed from the Python package index, run in a single
process on the same configuration and data.

One keyword argument is added to it in memory. The trip scheduling component of that version looks for its tour
preprocessor under the setting name `preprocessor`, and its settings file names it `PREPROCESSOR`; the
specification of the prototype_arc model needs the columns that preprocessor makes. The launcher
(`atgraph.verification.reference`) reads the component's source, adds `preprocessor_setting_name="PREPROCESSOR"` to the
one call that lacks it, and loads the result in place of the module. Nothing on disk is changed, and the change is
refused unless the source has exactly that one call.

The examples are the prototype_arc model at three sizes, with the model's own configuration files and three small
settings files layered over them (`atgraph example fetch` puts them in `overlay/` and says what each line is for).
The Fulton County example was run with every eighth household of its input table, named with ActivitySim's
`hh_ids` setting so that both programs run the same households; `examples/fulton_every_eighth.py` prepares that
run.
ATGraph runs trip scheduling as one chunk, so its results are those of ActivitySim with chunking disabled, which
is the setting of the examples.

## What "the same" means

The comparison of two output directories (`atgraph.verification.compare`):

- every `final_*.csv`: the same rows in the same order; every integer, boolean and text column equal; every float
  column equal, or within 1e-9 relative with the differing cells counted and reported. One column is left out:
  the time of day in `final_checkpoints.csv`, which ATGraph leaves empty (its steps run in many processes at
  once);
- the data dictionary and the skim usage file: byte for byte;
- every matrix of every trip matrix file: cell for cell, with the float rule.

Every choice a model makes is an integer or a text value (a zone, a mode, a time period, a count), so "every
choice equal" is an exact statement. The float columns are logsums, and the zones' accessibility measures, which
are logarithms of sums as well. A logsum can differ in its last bits where ATGraph evaluates a batch of choosers
of another size than ActivitySim does: a sum of the same terms, taken in another grouping. The tables below count
those cells.

## Results: simulation against ActivitySim

| Example | Size | Result |
|---|---|---|
| arc-36 | {{ arc36_zones }} zones, {{ arc36_households }} households | every choice equal; {{ arc36_float_cells }} logsum cells of the tours differ, by at most {{ arc36_float_max }}; every other table byte-identical; all {{ matrices }} matrices identical |
| arc-fulton, every eighth household | {{ fulton_zones }} zones, {{ fulton_subset_households }} households | every table of households, persons, tours, trips, joint tour participants, land use and accessibility byte-identical ({{ fulton_subset_persons }} persons, {{ fulton_subset_tours }} tours, {{ fulton_subset_trips }} trips); all {{ matrices }} matrices identical |
| arc-full | {{ full_zones }} zones, {{ full_households }} households | every choice equal; logsum cells differing by at most {{ full_float_max }}: {{ full_tours_float_cells }} of {{ full_tours }} tours, {{ full_trips_destination_cells }} and {{ full_trips_mode_cells }} of {{ full_trips }} trips (destination and mode choice logsum), and one cell of the accessibility table by {{ full_accessibility_float_max }}; households, persons, joint tour participants and land use byte-identical; all {{ matrices }} matrices identical |

Shadow pricing of the location models was off and on for arc-36 (two comparisons), on for arc-fulton and off
for arc-full.

The reference run of the full region was made on a cluster with ActivitySim's adaptive chunking, under which
trip scheduling takes its tours in two chunks. ATGraph's own rule is one chunk, so the run that was compared
with this reference was given the same two chunks, through an option of the engine that the command line does
not offer (`tools/validation/` has the script). The references of the two smaller examples were made without
chunking, by `atgraph verify --activitysim`'s own launcher.

## Results: the expectation levels

For a level, three things are compared (`atgraph.verification.levels`):

- **In front of the boundary.** Every table of every shard after every phase has the SHA-256 it has in the
  simulation, and the output tables have the simulation's rows and values in every column they share.
- **The expected tables.** Every cell of every table equals the second computation's
  (`atgraph.expect.replay`), which works on the simulation's saved states and checks each probability against the
  step that drew from it. The two computations pad some batches differently, so a cell can differ in its last
  bits; the largest relative difference is reported.
- **The matrix files.** Every matrix equals its table divided by the sample rate, cell for cell, in the
  simulation's files, tables and zone order.

Two more tests need no level. The simulation's own draws, put through the expectation code as probabilities of
one, must give the simulation's matrices (`atgraph.verification.levels.drawn`); this fixes the orientation and the
units of everything a level writes. And a level's tables must not depend on the placeholder values that stand in
for what the steps behind the boundary would have drawn (`atgraph.verification.boundary`).

| Largest relative difference of a cell | stage1 | stage2 | stage3 | stage4 |
|---|---|---|---|---|
| arc-36 | 0 | {{ arc36_stage2_diff }} | {{ arc36_stage3_diff }} | {{ arc36_stage4_diff }} |
| arc-fulton, every eighth household | 0 | {{ fulton_stage2_diff }} | {{ fulton_stage3_diff }} | {{ fulton_stage4_diff }} |
| arc-full | 0 | {{ full_stage2_diff }} | {{ full_stage3_diff }} | {{ full_stage4_diff }} |

The arc-36 row is this release's. The other two rows were measured in November 2026 with an earlier build; since
then the order of some sums at `stage3` and `stage4` changed, and a run of this release can give other last digits
in those two columns.

In every one of these runs the states in front of the boundary were the simulation's (on the full region
{{ full_level_states }} states of 320 shards, none differing), every matrix file held its table cell for cell, and
the planted difference was caught. On arc-36, `stage3` integrates over {{ arc36_stage3_stops }} stops and `stage4`
over {{ arc36_stage4_stops }}.

The second computation also checks itself on every shard: with every integrated choice replaced by a point mass
on the value drawn, stage3 must equal stage2 and stage4 must equal stage3, bit for bit.

**`stage5` and `stage6`.** Their second computation is the level computed again by passes: every world one at a
time, instead of the fast run's grouping of the same sums, with the level's own checks on every shard (a tour at its
drawn modes keeps the run's trips row for row; with point weights the worlds add up to the run's own `stage4` or
`stage3` tables; at `stage6`, a tour's stops do not depend on how many its leg has). The fast run's tables are
compared with it as the other levels' are with theirs, and the rest of the comparison is the same.

| Largest relative difference of a cell | stage5 | stage6 |
|---|---|---|
| arc-36 | {{ arc36_stage5_diff }} | {{ arc36_stage6_diff }} |

## The controls

| Comparison | Planted difference |
|---|---|
| Two output directories | one cell of the trips table, plus one |
| A level's tables | origins and destinations swapped |
| The boundary | the mode probabilities of one trip doubled |
| The reference launcher | refused unless the source has exactly one call to change |
| The repository's hygiene check | one violation of every rule |

## Environments

Results are checked in the environments pinned in `requirements/` (`atgraph doctor` says whether the current one
is among them): Python 3.10 and Python 3.11 on Linux x86-64, with the same versions of the numerical libraries.
In such an environment the outputs of arc-36 are the same files on different machines; the end-to-end tests hold
their SHA-256 values.

The comparisons on this page were made under Python 3.10. Under Python 3.11, `atgraph verify --activitysim` was
run on arc-36 and on the Fulton subset, with ActivitySim itself running under Python 3.11: the same result, line
for line. The full region was simulated under Python 3.11 and compared with the run under Python 3.10: every
table and every matrix file is the same.

Between the two Python versions one output differs. `skim_usage.txt` lists the skims in the order of a Python
set, as ActivitySim writes it, and that order follows the Python version: the lines are the same, their order is
not. Under each version the file is ActivitySim's of that version. Every other output of arc-36 and of the
Fulton subset is the same file under both versions, at every level.

ATGraph sets the numerical environment itself before the numerical libraries are loaded: one thread per process,
the AVX-512 code paths of the libraries off, a fixed hash seed. The settings in force are recorded in every run
manifest.

## What was not verified

- **Other models.** ATGraph 0.1 runs the 35 steps of the prototype_arc model and refuses a step, a setting or a
  model structure it does not have. `atgraph doctor -c CONFIGS` says what of a given model it runs.
- **Shadow pricing on, at the scale of the full region, against ActivitySim.** It was compared on arc-36.
- **Other platforms and newer library versions.** macOS, Windows without WSL, Python 3.12 and later, NumPy 2.
- **Statistical properties of a level, beyond the policy comparisons.** The comparisons above are exact identities
  between two computations of the same expectation; that the expectation is the mean of many simulations follows
  from them. By sampling it is measured only where a policy is compared with the base model: over the seeds, the
  mean of a level's effect equals the simulations' mean within its scatter
  ([Comparing a policy](../user-guide/comparing-a-policy.md)).
