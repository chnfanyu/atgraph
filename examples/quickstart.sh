#!/usr/bin/env bash
# The 36-zone example, start to finish.  Run it in an empty directory:
#
#     bash quickstart.sh
#
# It fetches the example (about 12 MB), runs it at the default expectation level and as a plain simulation,
# explains one household, and verifies the model on this machine.
set -euo pipefail

atgraph doctor || true
atgraph example fetch arc-36 arc36

MODEL=(-c arc36/overlay -c arc36/configs -d arc36/data)

# The default level, stage3: simulated through trip destination; expected trips in the matrices.
atgraph run "${MODEL[@]}" -o out

# Every step simulated: ActivitySim's tables and matrices.
atgraph run "${MODEL[@]}" -o out_off --expect off

# One household: every choice, and what stands behind the boundary.
atgraph explain out --household 45921
atgraph explain out --household 45921 --step tour_mode_choice_simulate

# The verification: the simulation, the four levels, the second computation, every comparison with its control.
# Add --activitysim to compare the simulation with ActivitySim 1.5.1 itself (pip install activitysim==1.5.1).
atgraph verify "${MODEL[@]}" -w work
