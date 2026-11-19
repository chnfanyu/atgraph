"""One module per ActivitySim component; each names the ActivitySim 1.5.1 function it follows.

The docstrings refer to a step by its position in the ``models`` list of the ``prototype_arc`` model
as well as by its name:

     #1 initialize_landuse              #19 tour_mode_choice_simulate
     #2 initialize_households           #20 atwork_subtour_frequency
     #3 compute_accessibility           #21 atwork_subtour_destination
     #4 school_location                 #22 atwork_subtour_scheduling
     #5 workplace_location              #23 atwork_subtour_mode_choice
     #6 auto_ownership_simulate         #24 stop_frequency
     #7 free_parking                    #25 trip_purpose
     #8 cdap_simulate                   #26 trip_destination
     #9 mandatory_tour_frequency        #27 trip_purpose_and_destination
    #10 mandatory_tour_scheduling       #28 trip_scheduling_choice
    #11 joint_tour_frequency            #29 trip_departure_choice
    #12 joint_tour_composition          #30 trip_mode_choice
    #13 joint_tour_participation        #31 parking_location
    #14 joint_tour_destination          #32 write_data_dictionary
    #15 joint_tour_scheduling           #33 track_skim_usage
    #16 non_mandatory_tour_frequency    #34 write_trip_matrices
    #17 non_mandatory_tour_destination  #35 write_tables
    #18 non_mandatory_tour_scheduling

Every step module has the same shape: a ``Model`` (the step's settings and specification, read once),
and ``run(model, tables, ...)``, which returns a result object holding what the step computed (the
utilities and probabilities of its alternatives, the random numbers it drew, its choices) and the
tables it writes.  The steps make ActivitySim's choices row for row; the expectation levels and
``atgraph explain`` read the probabilities off the same results.
"""
