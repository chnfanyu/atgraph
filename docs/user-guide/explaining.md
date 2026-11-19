# Explaining a household

```text
$ atgraph explain OUTPUT --household ID [--step NAME] [--top N] [--json]
```

`OUTPUT` is the output directory of a finished run. The command runs the shard that holds the household again,
with the same seed and with what the run synchronized across its shards, and shows the household's part of every
step. It needs the model's inputs where they were for the run, and takes the time of one shard.

## Every choice of a household

This is household 45921 of the 36-zone example, from a run at the default level (lines are left out at the dots,
and the long lines at the end are wrapped):

```text
$ atgraph explain out --household 45921

household 45921   3 persons, home zone 106   seed 0, expectation stage3

 step                            who                    chosen                   p    draw
 school_location                 person 3               zone 106            0.6426  0.8830
 workplace_location              person 1               zone 106            0.7631  0.4137
 workplace_location              person 2               zone 106            0.6168  0.6924
 auto_ownership_simulate         household              car2                0.8599  0.3776
 free_parking                    person 1               free                0.4403  0.3829
 free_parking                    person 2               pay                 0.5597  0.4697
 cdap_simulate                   household              NHM                 0.0459  0.6337
 mandatory_tour_frequency        person 3               school1             0.9823  0.1216
 mandatory_tour_scheduling       tour 5030485 (school)  periods 9-26        0.0447  0.2738
 joint_tour_frequency            household              0_tours             0.8508  0.7420
 non_mandatory_tour_frequency    person 2               2 escort, 1 eatout  0.0114  0.9369
 ...
 tour_mode_choice_simulate       tour 5030485 (school)  SHARED3FREE         0.4057  0.3578
 ...
 stop_frequency                  tour 5030485 (school)  0out_1in            0.4941  0.1536
 ...
 trip_purpose                    trip 40243885          school              0.0909  0.0721
 trip_destination                trip 40243885          zone 104            0.2461  0.1700
 ---- behind the boundary: probabilities, no draw ------------------------------
 ...
 trip 40243881  zone 106 to 106   departs: AM 1.00
      mode: SHARED3FREE 0.74, SHARED2FREE 0.19, WALK 0.07
 trip 40243885  zone 106 to 104   departs: MD 0.19, PM 0.81
      mode: SHARED3FREE 0.76, SHARED2FREE 0.20, WALK 0.04
 trip 40243886  zone 104 to 106   departs: PM 1.00
      mode: SHARED3FREE 0.76, SHARED2FREE 0.20, WALK 0.04
 trip 40243885  its destination is the last stop of its leg: integrated over 7 sampled zones
      (zone 106 0.46, zone 104 0.25, zone 102 0.13, zone 107 0.07, zone 111 0.06, ...);
      the table shows the zone drawn, 104
 expected trips, by matrix (124 cells): DRIVEALONEFREE_EV 1.801, SHARED3FREE_EV 1.369,
      SHARED2FREE_EV 1.166, DRIVEALONEFREE_PM 0.703, SHARED3FREE_PM 0.582, SHARED2FREE_PM 0.511,
      and 10 more matrices

this replay is the run: households 1 row, joint_tour_participants 0 rows, persons 3 rows, tours 4 rows,
trips 9 rows: identical to the output tables
```

`p` is the probability of the alternative that was chosen and `draw` is the random number of that choice.

Below the line is what the run did not draw. At `stage3` the household's trips have no departure and no mode: each
has a probability for every departure period and every mode, and the destination of trip 40243885, the last stop
of its leg, is spread over the seven zones sampled for it. The last line of that part is the household's own share
of the expected trip matrices. The matrices are the ones the model's `write_trip_matrices` step defines, by its
own expressions for periods, modes and occupancy; a trip counts in every matrix whose expression holds for it.

## Every alternative of a step

```text
$ atgraph explain out --household 45921 --step tour_mode_choice_simulate

tour_mode_choice_simulate   tour 5030485 (school)
  a nested logit: the probabilities follow the nests, so they are not a plain function of the utilities shown
  alternative        utility  probability  cumulative
  DRIVEALONEFREE   -999.0716     0.000000    0.000000
  DRIVEALONEPAY   -1998.0000     0.000000    0.000000
  SHARED2FREE        -1.0369     0.232451    0.232451
  SHARED2PAY       -999.9653     0.000000    0.232451
  SHARED3FREE        -0.7028     0.405681    0.638132   <- draw 0.357789
  SHARED3PAY       -999.6312     0.000000    0.638132
  WALK               -4.3037     0.013151    0.651283
  BIKE               -6.5485     0.000312    0.651595
  WALK_ALLTRN     -1003.9415     0.000000    0.651595
  WALK_PRMTRN     -1003.7092     0.000000    0.651595
  PNR_ALLTRN      -1122.5357     0.000000    0.651595
  SCHOOL_BUS         -1.0362     0.348405    1.000000
  ... 3 more alternatives (use --top 0 for all)
```

The rule from the draw to the choice is ActivitySim's: the probabilities are subtracted from the draw in the order
of the alternatives, and the first alternative that brings it to zero or below is chosen. In the table that is the
first row whose cumulative probability reaches the draw.

## A stop that was drawn again

When a stop of a tour finds no destination, the `trip_purpose_and_destination` step gives the tour's stops a new
purpose and a new destination, as ActivitySim does. Those draws are choices like any other, shown under that
step with their round:

```text
$ atgraph explain out --household 45487 --step trip_purpose_and_destination

trip_purpose_and_destination   trip 39804429
  drawn again (round 1) after a stop of the tour found no destination
  alternative     utility  probability  cumulative
  work                        0.153900    0.153900
  univ                        0.059300    0.213200
  school                      0.000000    0.213200
  escort                      0.070600    0.283800
  shopping                    0.204400    0.488200   <- draw 0.379737
  othmaint                    0.260100    0.748300
  eatout                      0.114600    0.862900
  social                      0.059000    0.921900
  othdiscr                    0.078100    1.000000

trip_purpose_and_destination   trip 39804429
  drawn again (round 1) after a stop of the tour found no destination
  alternative     utility  probability  cumulative  times sampled
  zone 104       -10.9871     0.000000    0.000000              1
  zone 105         4.5083     0.780970    0.780970              1   <- draw 0.448201
  zone 106        -6.4979     0.000013    0.780983              4
  zone 107        -3.2209     0.000343    0.781327              4
  zone 111        -2.4019     0.000779    0.782106              3
  zone 112         3.2206     0.215481    0.997586              5
  zone 113        -1.3221     0.002294    0.999880              6
  zone 114        -4.2716     0.000120    1.000000              6
```

A purpose has no utility: its probabilities are shares looked up by the tour's purpose, direction and time. A
destination is drawn from the zones sampled for the stop; a zone sampled several times is one alternative.

## What is checked

Every record is checked before it is printed: the draw and the probabilities shown must give the choice shown.
The last line of the output compares the replay with the run: the household's rows of the tables the replay ends
with must be the rows of the run's output files. If they are not, the command says so and exits with status 1;
the usual reason is that the inputs changed since the run.

## Other forms

`--json` prints the whole record as one JSON document (format `atgraph-explain-v1`): every choice with all its
alternatives, and for a run with a level everything behind the boundary. With `--step`, `--top N` shows the N
likeliest alternatives and the chosen one (the default is 12; 0 shows all).
