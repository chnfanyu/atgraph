"""Expected trip matrices: the steps behind a boundary computed as probabilities instead of drawn.

A run with an expectation level simulates the steps in front of the level's boundary once, as a run without a level
does, and replaces the draws of the steps behind it by their probabilities.  The trip matrices it writes are the
expected value of the matrices those steps would have produced, given everything drawn in front of the boundary.

    level    boundary        computed as an expectation
    stage1   after step 29   trip mode choice (30) and parking location (31)
    stage2   after step 27   and trip scheduling (28) and trip departure (29)
    stage3   after step 27   and the last stop of every tour leg, over the sample step 26 drew for it
    stage4   after step 27   and the first stop of every leg with two stops

Modules:

    level               a run with a level on, in one pass
    replay              the same tables computed a second way, on the saved states of a complete run
    front               a shard at a boundary: the probability surfaces of the steps behind it
    base                a shard of a complete run: the same surfaces, each checked against the step that drew from it
    inputs              the arrays the computation reads for one shard, and the skim-period rule
    timing, dp          steps 28-29: the law of a tour's departures and its period marginals
    laststop, twostop   stages 3 and 4: the stops integrated over
    cells               expansion rows to table cells
    leaf                what the trip matrices count, read from the engine's write_trip_matrices step

A probability surface is a step's probabilities over its alternatives for given rows.  Step numbers (#28) are the
positions in the model list, as ``atgraph.engine.steps`` lists them.
"""
