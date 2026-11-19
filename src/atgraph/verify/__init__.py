"""Verification: the comparisons behind ``atgraph verify``.

    run         what the command runs, and its report
    compare     two output directories in ActivitySim's format, end to end
    levels      a run with a level on against the simulation and the second computation
    boundary    the tables computed at a boundary against a complete run's, on one shard
    reference   ActivitySim itself, started in its own process as the reference of a comparison

Every comparison has a control: a difference planted on purpose that it must report.
"""
