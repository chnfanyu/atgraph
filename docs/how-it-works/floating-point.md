# Floating point

A choice is a comparison: a random number against a running sum of probabilities. Two computations of the same
probabilities that differ in the sixteenth digit make the same choice unless the random number falls into the gap
between them, which happens about once in 10^15 choices per unit of difference. ATGraph does not rely on that
being rare. It computes the probabilities with the same operations in the same order as ActivitySim does, so that
there is no gap. This page lists where that takes care, and what is left.

## Where the result depends on how it is computed

**The order of a sum.** A utility is a sum of terms in the order of the specification's rows; a probability is an
exponential divided by a row sum. The engine adds in the same order. Where NumPy sums a row in blocks whose
layout depends on the row's length, and the length is the padded width of a batch, the engine pads to the width
the batch has in ActivitySim.

**Single and double precision.** ActivitySim reads skims as 32-bit floats, and several steps keep coefficients
or intermediate columns in 32 bits. The engine keeps every value in the type it has there; a 32-bit value widened
at another point of an expression rounds differently.

**Which library evaluates an expression.** pandas hands arithmetic on large columns to another library than on
small ones, and the two can round a mixed-precision expression differently. The size of a column depends on how
the choosers are batched, so the engine fixes the library: NumPy, in every batch.

**Elementary functions and the processor.** NumPy has several implementations of functions such as `exp` and
`log` and selects one by the processor's instruction set. ATGraph switches the AVX-512 implementations off before
NumPy loads, so that a processor with AVX-512 and one without round the same way. It also runs every numerical
library with one thread.

**The C library.** Accessibilities end in the C library's `log1p`. Against a reference run made on another
system, one accessibility value of the full region differed in its last bit.

## What is left

With all of this, the choices are ActivitySim's on every example compared. What still differs in places is a
**reported logsum**: a column such as `destination_logsum` that a step writes into a table for the analyst.
ATGraph evaluates some of these in batches of another width than an unsharded run has; the sum is the same sum of
the same terms, taken in another grouping, and its last bits can differ. On the full region that is
{{ full_tours_float_cells }} of {{ full_tours }} tours, by at most {{ full_float_max }}. Verification counts
these cells and reports them; it does not pass them silently.

The expected tables of a level are sums of very many products, and their two computations (see
[](boundary-and-levels.md)) group the terms differently; they agree to about fifteen digits
({{ arc36_stage3_diff }} at the worst cell of the 36-zone example at `stage3`).

## Outside a verified environment

Other versions of NumPy, pandas or numexpr may order an operation differently or round a function differently.
A run still works there, and its results are a valid simulation of the model; they may not be the same bits, and
in rare cases not the same choice, as in a verified environment. `atgraph doctor` says whether the environment is
a verified one, and the run manifest records the versions.
