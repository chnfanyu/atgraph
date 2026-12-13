# Faster paths

Several computations exist twice in ATGraph: as plain code, written to read like the step it implements, and as a
faster twin that gives the same numbers with less work. The plain code is the definition. Everything a run
computes can be computed by the plain code alone, and one switch turns every twin off.

## Three mechanisms

**compile.** The plain code evaluates a specification the way ActivitySim does: each row's expression over all
choosers at once, with one temporary array per operation, and then the utilities as a sum over the rows. The twin
translates the rows into one loop over the choosers, compiled by numba, that computes a chooser's rows and adds
them into its utilities at once. It covers tour mode choice, stop frequency, the mode choice logsums of trip
destination and the interaction utilities of a sample of alternatives; for the expected tables, the mode
probabilities of candidate trips, in trip departure choice the side trips' utilities and the laws of a leg's
stop durations, and a tour's rows: trip scheduling's probabilities over the candidate stops, the weights of its
alternatives, the legs' marginals and the rows trip by trip, in a few compiled calls per tour instead of some fifty
small NumPy operations; and the sum of a shard's table files, in one zones-by-zones array kept from table to table,
the cells added in the order NumPy's bincount adds them and only the cells touched read back. A row the compiler does not cover (a call it does not know, a column of a type it does not
handle) is evaluated the plain way and read by the loop. Some functions NumPy computes with code of its own: its
single-precision logarithm and exponential are vector code, not the C library's. A loop that called the library
would differ from NumPy in the last bit. For these, and for sine, cosine and the absolute value, the loop writes
the function's argument for every cell, NumPy computes the function on that array, and the loop reads the result.
A function of a size term, such as the logarithm of a zone's size for a purpose, is the same number for every
cell that reads the same entry of the size terms' table. The loop's call is made once per entry of the table, and a
cell reads the result at its entry. The probabilities of a block of utilities, which the plain code makes in some
ten passes over the block, are made row by row in one loop: the row's maximum, the exponentials, the row's sum in
NumPy's order, the division.

**batch.** The expected tables ask for many small evaluations of one kind, such as the law of a tour leg's stop
durations for each duration the leg can have. With batching on they are collected and evaluated in one pass, each
padded to the width it has alone, so that every sum runs over the same terms in the same order.

The skims are read in batches too. A mode choice specification asks about a hundred matrices of one period for the
same cell, a chooser's origin and destination. The store keeps each sparse matrix by itself (the matrix's nonzero
cells in order), so reading them one by one is one search per cell and matrix. With batching on, a period's sparse
matrices are read through the same stored cells arranged by cell (for each cell, the matrices that have a value
there and those values): one search per cell answers every matrix asked. That arrangement is built from the store
the first time a period is read, next to the store (`<store>.cells`), and each matrix is read back from it and
compared before it is used. The values are the stored float32 bits either way.

The cells of the expected tables are sums, one for each table, origin and destination, kept in a hash table. A trip
adds for every auto mode at the same pairs of zones: each zone it may start from by each zone it may park in.
With batching on, a pair of zones is looked up once and holds the sums of all the auto modes side by side, and the
table is sized to the cells it holds. Each cell's sum still gets the same terms in the same order.

**share.** Some results are computed more than once from the same inputs. The expected tables of `stage5` run
tour mode choice once per world on the same tours, and a trip samples the same destinations in every world in
which the specification's comparisons of its tour mode come out the same. A shared result is computed once and
handed to the places that would compute it again. Between the tasks of one shard that is explicit: the evaluation
of tour mode choice and the state after the at-work subtours are kept by one task and taken by the next. For the
rows of a sample it is by content: a row's result is kept under a key of everything the computation reads (the
specification and its coefficients, the row's columns, the row's random stream) and used again when a later row
has the same key, byte for byte.

## The same numbers

A twin runs the plain code's operations in the plain code's order: each operation in the type NumPy and pandas
give it, each sum in the same order, exponentials and logarithms from the same library, or from NumPy itself where
NumPy has its own ([](floating-point.md)). Its results are the plain code's bit for bit, and so is every output
file of a run.
Where the plain code sums with NumPy, the twin adds the terms as NumPy adds them: pairwise where NumPy's sum is
pairwise, one after the other where it is. NumPy's order for an einsum depends on the layout of its operands; where
that order is one a loop would not repeat on every processor (an operand in column order, a single alternative),
the twin hands the operation to NumPy.

This is checked in three ways.

- Unit tests compare each compiled loop with the plain evaluation, bit for bit, on specifications that mix kinds
  of rows and types of columns, the shared rows with the same rows computed without sharing, and the skims read by
  cell with the skims read matrix by matrix.
- A run that shares rows keeps its first shard in a mode in which each shared row is computed again without
  sharing and compared in every bit, the random numbers it drew included. A difference stops the run.
- Before a change to a twin is accepted, the 36-zone example is run with every mechanism on, with each one off
  alone and with all of them off, in both ways the work can be handed to the workers, and every output file is
  compared byte for byte.

## How a twin is declared

A function with a faster twin says so where its plain code is:

```python
def _compiled_evaluate():
    from ..compiled import tour_mode

    return tour_mode.evaluate


@speed.faster("compile", _compiled_evaluate)
def evaluate(model, merged, tables, skim_dict, ordinal): ...
```

While the mechanism is on, a call of `evaluate` goes to the twin. `evaluate.plain` is the plain code whatever the
switch says; a twin calls it for what it does not cover, and the tests compare the twin with it.
`atgraph.engine.speed.pairs()` lists every plain function with its twin.

## The switch

`atgraph run --plain` runs the plain code alone. The environment variable `ATGRAPH_FASTER_PATHS` does the same for a
program that calls ATGraph, and it can turn off one mechanism:

| `ATGRAPH_FASTER_PATHS` | What runs |
|---|---|
| `on` (the default) | every mechanism |
| `off` | the plain code alone |
| `off:compile` | that mechanism off, the others on; several as `off:compile,share` |

The run manifest records the setting under `environment.faster_paths`.

## The first run compiles

numba compiles a loop when it is first called. The first run with a model on a machine spends time and memory
compiling, and says so when it starts; later runs load the compiled loops, which are kept in the cache directory
beside the skim store (`compiled/`). When a specification changes, its loop is compiled again and the others are
loaded.

The workers of a run reach the same loops at about the same time. A loop's first call in a process holds that
loop's lock, so one worker compiles it and the others load what it kept. A specification is several loops, called
one after the other; a worker that finds one of them being compiled compiles the next meanwhile, so the workers
share the compiling instead of waiting for one another.

A run with `--plain` compiles nothing.
