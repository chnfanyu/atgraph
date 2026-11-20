# Third-party notices

ATGraph is licensed under the BSD 3-Clause License (see `LICENSE`). It includes portions of the
third-party work listed here; the rest of ATGraph is original work.

## ActivitySim

- Name: ActivitySim, version 1.5.1
- Source: https://github.com/ActivitySim/activitysim
- License: BSD 3-Clause, Copyright (c) Zephyr Foundation (full text below)

ATGraph's engine (`atgraph/engine/`) reimplements the model steps of ActivitySim 1.5.1 so that it makes
the same choices. It was written with reference to ActivitySim's source code, and the definitions listed
below are copied or adapted from that source; each is marked in ATGraph's source with the file it comes
from. The rest of the engine is ATGraph's own code. The settings in `atgraph/examples/overlay/` are
derived from ActivitySim's `prototype_arc` example configuration.

<!-- BEGIN ADAPTED LIST -->
- `atgraph/engine/canonical_ids.py`, from `activitysim/abm/models/util/canonical_ids.py`: the module
- `atgraph/engine/config.py`, from `activitysim/core/assign.py`: constant `_ASSIGNMENT_NA`,
  `evaluate_constants`
- `atgraph/engine/config.py`, from `activitysim/core/simulate.py`: `Configs.model_spec`,
  `Configs.model_alts`, `_uniquify_spec_index`, `eval_coefficients`
- `atgraph/engine/expressions.py`, from `activitysim/core/assign.py`: `_is_throwaway`, `_is_temp_scalar`,
  `_is_temp`, `assign_variables`
- `atgraph/engine/expressions.py`, from `activitysim/core/fast_eval.py`: `column_resolvers`
- `atgraph/engine/expressions.py`, from `activitysim/core/util.py`: `reindex`, `reindex_i`, `other_than`,
  `assign_in_place`
- `atgraph/engine/grid.py`, from `activitysim/core/util.py`: `grid_reindex`
- `atgraph/engine/inputs.py`, from `activitysim/abm/models/util/canonical_ids.py`: constant
  `CANONICAL_TABLE_INDEX_NAMES`
- `atgraph/engine/inputs.py`, from `activitysim/core/input.py`: `read_input_table`
- `atgraph/engine/interaction.py`, from `activitysim/core/util.py`: `drop_unused_columns`
- `atgraph/engine/logit.py`, from `activitysim/core/logit.py`: class `Nest`, `utils_to_probs`,
  `utils_to_probs_logsums`
- `atgraph/engine/overlap.py`, from `activitysim/abm/models/util/overlap.py`: the module
- `atgraph/engine/skims.py`, from `activitysim/core/skim_dictionary.py`: `Skim3dWrapper.__init__`
- `atgraph/engine/steps/cdap.py`, from `activitysim/abm/models/util/cdap.py`: `add_pn`,
  `preprocess_interaction_coefficients`, `build_cdap_spec`, `assign_cdap_rank`, `add_interaction_column`,
  `hh_choosers`, `unpack_cdap_indiv_activity_choices`
- `atgraph/engine/steps/cdap.py`, from `activitysim/core/simulate.py`: `eval_variables`
- `atgraph/engine/steps/joint_tour_frequency.py`, from `activitysim/abm/models/joint_tour_frequency.py`:
  `point_persons`
- `atgraph/engine/steps/joint_tour_participation.py`, from
  `activitysim/abm/models/joint_tour_participation.py`: `candidates_table`, `get_tour_satisfaction`,
  `participants_chooser`
- `atgraph/engine/steps/location_choice.py`, from `activitysim/abm/models/location_choice.py`: `_locals`
- `atgraph/engine/steps/non_mandatory_tour_frequency.py`, from
  `activitysim/abm/models/non_mandatory_tour_frequency.py`: `extend_tour_counts`
- `atgraph/engine/steps/output_tables.py`, from `activitysim/core/steps/output.py`:
  `write_data_dictionary`
- `atgraph/engine/steps/output_tables.py`, from `activitysim/core/workflow/state.py`: `to_arrow`
- `atgraph/engine/steps/parking_location.py`, from `activitysim/abm/models/parking_location_choice.py`:
  `wrap_skims`
- `atgraph/engine/steps/tour_destination.py`, from `activitysim/abm/models/util/tour_destination.py`:
  `_locals`
- `atgraph/engine/steps/tour_destination.py`, from `activitysim/abm/tables/size_terms.py`:
  `tour_destination_size_terms`
- `atgraph/engine/steps/trip_departure_choice.py`, from
  `activitysim/abm/models/trip_departure_choice.py`: constants `MAIN_LEG_DURATION` to `MAX_TOUR_ID`,
  `get_tour_legs`, `generate_alternatives`, `build_patterns`, `get_spec_for_segment`,
  `choose_tour_leg_pattern`, `apply_stage_two_model`
- `atgraph/engine/steps/trip_departure_choice.py`, from `activitysim/abm/models/util/trip.py`:
  `get_time_windows`
- `atgraph/engine/steps/trip_destination.py`, from `activitysim/abm/models/trip_destination.py`:
  `_sample_skims`, `_logsum_skims`
- `atgraph/engine/steps/trip_destination.py`, from `activitysim/core/skim_dictionary.py`: class
  `SizeTermMatrix`
- `atgraph/engine/steps/trip_purpose.py`, from `activitysim/abm/models/trip_purpose.py`:
  `choose_intermediate_trip_purpose`, `run_trip_purpose`
- `atgraph/engine/steps/trip_purpose_and_destination.py`, from `activitysim/abm/models/util/trip.py`:
  `failed_trip_cohorts`, `flag_failed_trip_leg_mates`, `cleanup_failed_trips`
- `atgraph/engine/steps/trip_scheduling_choice.py`, from
  `activitysim/abm/models/trip_scheduling_choice.py`: `_pattern_index_and_arrays`,
  `generate_schedule_alternatives`
- `atgraph/engine/steps/trip_scheduling_choice.py`, from `activitysim/abm/models/util/trip.py`:
  `generate_alternative_sizes`, `get_time_windows`
- `atgraph/engine/steps/write_trip_matrices.py`, from `activitysim/abm/models/trip_matrices.py`:
  `project_parking`, `aggregate`
- `atgraph/engine/tables.py`, from `activitysim/abm/tables/util.py`: `simple_table_join`
- `atgraph/engine/tables.py`, from `activitysim/core/workflow/state.py`: `extend_table`
- `atgraph/engine/timetable.py`, from `activitysim/abm/tables/time_windows.py`: `tdd_alts`
- `atgraph/engine/timetable.py`, from `activitysim/core/timetable.py`: constants `I_EMPTY` to
  `COLLISION_ARRAY`, `TimeTable.assign`, `TimeTable.assign_subtour_mask`, `TimeTable.pairwise_available`,
  `TimeTable.individually_available`, `TimeTable.adjacent_window_before`,
  `TimeTable.adjacent_window_after`, `TimeTable.window_periods_in_states`,
  `TimeTable.previous_tour_ends`, `TimeTable.previous_tour_begins`
- `atgraph/engine/tour_frequency.py`, from `activitysim/abm/models/util/tour_frequency.py`: the module
- `atgraph/engine/trip.py`, from `activitysim/abm/models/util/trip.py`: the module
<!-- END ADAPTED LIST -->

ActivitySim is distributed under the following license.

```text
BSD 3-Clause License

Copyright (c) Zephyr Foundation

All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its
   contributors may be used to endorse or promote products derived from
   this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

## Example models and data

Not distributed with ATGraph. `atgraph example fetch` obtains the `prototype_arc`,
`prototype_arc_fulton` and `prototype_arc_full` examples from an installed ActivitySim 1.5.1 or from
the ActivitySim project's repositories, and verifies each file against the SHA-256 recorded in
`src/atgraph/examples/arc.json`. The examples are the Atlanta Regional Commission's (ARC) model of the
Atlanta region and its data, as published by the ActivitySim project; the files remain subject to their
publishers' terms. Results reported in ATGraph's documentation are measurements of the software on these
examples, not forecasts by ARC.

## Overpass

- Source: https://github.com/RedHatOfficial/Overpass
- License: SIL Open Font License 1.1, Copyright 2021 The Overpass Project Authors; the text is in
  `docs/_static/fonts/OFL.txt`
- Use: the documentation's typefaces (subsets, in `docs/_static/fonts/`); not part of the installed
  package.

## No affiliation

ATGraph is an independent project. It is not affiliated with, sponsored by, or endorsed by the
ActivitySim consortium, the Zephyr Foundation, or the Atlanta Regional Commission. Their names are used
only to identify the software, model and data that ATGraph works with.
