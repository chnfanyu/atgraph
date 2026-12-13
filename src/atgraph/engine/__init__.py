"""The engine: the steps of an ActivitySim model, run by ATGraph's own code.

It runs ActivitySim 1.5.1 configurations: it reads the same configuration files, evaluates the same
expression files with the same Python and pandas semantics, draws the same random numbers and makes
the same choices, so every choice is the one ActivitySim makes, row for row.

Import wall (enforced by ``tests/unit/test_import_wall.py``): modules here import only the standard
library, numpy, pandas, pyarrow, pyyaml, h5py, openmatrix, numba and this package (relative imports).
ActivitySim itself is never imported.  No absolute paths, no user or machine names.  The rest of
ATGraph (``expect``, ``verification``, ``explanation``, ``cli``) may import the engine; the engine never imports
them.

Layout:

    config         the configuration files, read as ActivitySim reads them
    inputs         the input tables, read as ActivitySim reads them
    los            skim time periods
    skims          the skim store and ActivitySim's skim wrappers (odt/dot/od)
    skim_store     the skim store built from the OMX files
    tables         ActivitySim's table joins (persons_merged, tours_merged)
    expressions    assignment (preprocessor) and utility expressions
    logit          nested and multinomial logit, choices
    random         ActivitySim's random-number channels
    interaction    choices among alternatives joined to each chooser
    sampling       sampling of alternatives and the choice among a sample
    grid           interaction utilities on a chooser-by-alternative grid
    speed          the faster paths of the plain code (compile, batch, share) and the one switch that turns them off
    compiled/      specs compiled into loops: the compiler and the steps' compiled twins
    memo           rows of a computation shared within one task of the pool
    kept           evaluations of tour mode choice kept between calls
    timetable      person time windows
    overlap        time-window overlaps
    canonical_ids  canonical tour ids
    tour_frequency tours from tour-frequency choices
    trip           trips from tours
    steps/         one module per ActivitySim component
    run/           the runner: plan, shards, phases, synchronization, states, outputs

The docstrings name a step by its position in the ``prototype_arc`` model as well as by its name
(``#26 trip_destination``); ``steps/__init__.py`` has the list.
"""
