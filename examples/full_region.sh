#!/usr/bin/env bash
# The Atlanta region: 5,922 zones, 2.1 million households.  Run it in a directory with room for the example
# (the skim files alone are several gigabytes) and for the runs:
#
#     bash full_region.sh [WORKERS]
#
# The documentation's performance page has the measured run times and the machine they were measured on.
set -euo pipefail

WORKERS=${1:-16}

atgraph doctor || true
atgraph example fetch arc-full arc_full

# Shadow pricing of the school and workplace location models, as the performance page measures the region (the
# example's own default is off): two settings layered over the example.
mkdir -p arc_full/overlay_shadow_pricing
printf 'inherit_settings: True\nuse_shadow_pricing: True\n' > arc_full/overlay_shadow_pricing/settings.yaml

MODEL=(-c arc_full/overlay_shadow_pricing -c arc_full/overlay -c arc_full/configs -d arc_full/data)

# Every step simulated.
atgraph run "${MODEL[@]}" -o out_off --expect off --workers "$WORKERS"

# The default level: expected trip matrices.
atgraph run "${MODEL[@]}" -o out_stage3 --workers "$WORKERS"
